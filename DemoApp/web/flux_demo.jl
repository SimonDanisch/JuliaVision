module FluxWebDemo

using Bonito, ElectronCall, Mantle, PNGFiles, ColorTypes, Random
using DNNKernels: call, eulerstep!, toback
import FluxKleinRunner as Flux

include("capture.jl")

const SIZE = 256
const STEPS = 4
const PROMPT = "A red fox sitting in a snowy forest at sunrise, soft warm light, watercolor illustration"

mutable struct WeightPack
    directory::String
    url::String
    file::Union{Nothing,IOStream}
    part::Int
end

function (pack::WeightPack)(bytes)
    if pack.file === nothing || position(pack.file) + length(bytes) >= 2 << 30
        pack.file === nothing || close(pack.file)
        pack.part += 1
        pack.file = open(joinpath(pack.directory, packname(pack)), "w")
    end
    start = position(pack.file)
    write(pack.file, bytes)
    return (; url=pack.url * packname(pack), start, size=length(bytes))
end

packname(part::Int) = "fluxklein-int8-v1-weights-$part.bin"
packname(pack::WeightPack) = packname(pack.part)
Base.close(pack::WeightPack) = pack.file === nothing ? nothing : close(pack.file)

function flux_input!(capture, device, key, data)
    buffer = Mantle.Buffer(device, eltype(data), size(data))
    command = upload_step!(capture, device, Mantle.storage(buffer), data)
    command["data"] = merge(command["data"], (; prompt=key))
    return buffer
end

function output!(capture, result, key)
    output = Array(only(result))
    last(capture.steps).name == "readBuffer" || error("Expected a FLUX output read")
    push!(capture.steps, (; name="fluxOutput", args=key))
    return output
end

function status!(capture, message)
    push!(capture.steps, (; name="fluxStatus", args=message))
end

function capture_generation(capture, device, a, quantcache)
    n = SIZE ÷ 16
    encoder = Flux.FluxEncoder(a; backend=device, quantize=true,
                               quantcache=joinpath(quantcache, "encoder"))
    hidden, vocab = size(encoder.embed)
    rows_per_block = 256
    embedding = [asset(capture, reinterpret(UInt8, vec(view(encoder.embed, :, i:min(vocab, i+rows_per_block-1)))), "bin")
                 for i in 1:rows_per_block:vocab]
    tokenizer_json = JSON3.read(read(joinpath(a.snapshot, "tokenizer", "tokenizer.json")))
    tokenizer = asset(capture, codeunits(JSON3.write((; tokenizer_json.model,
        tokenizer_json.added_tokens, legacy_split=true))), "json")
    embeds, mask = Flux.promptinputs(encoder, PROMPT)
    embedded = flux_input!(capture, device, "tokens", embeds)
    masked = flux_input!(capture, device, "mask", mask)
    status!(capture, "Encoding prompt…")
    condition = output!(capture, call(encoder.model, "fluxklein_encoder", embedded,
        toback(device, encoder.cos), toback(device, encoder.sin), masked; dims=(;)), "condition")
    Flux.release!(encoder.model)
    Mantle.free!(embedded)
    Mantle.free!(masked)

    vae = Flux.FluxVAE(a; backend=device)
    tr = Flux.FluxTransformer(a; backend=device, quantize=true,
                              quantcache=joinpath(quantcache, "transformer"))
    cos, sin = Flux.fluxrope(Flux.TEXT_TOKENS, [(0, n, n)]; axes=tr.axes, theta=tr.theta)
    dc = flux_input!(capture, device, "condition", condition)
    dcos, dsin = toback(device, cos), toback(device, sin)
    schedule = Flux.fluxschedule(n*n, STEPS).sigmas
    noise = Float16.(randn(Xoshiro(42), Float32, tr.channels, n*n, 1))
    latents = copy(noise)
    x = flux_input!(capture, device, "latent", latents)
    t = toback(device, Flux.timestepproj(first(schedule)))
    for k in 1:STEPS
        status!(capture, "Denoising · $k of $STEPS")
        if k > 1
            command = upload_step!(capture, device, Mantle.storage(x), latents)
            command["data"] = merge(command["data"], (; prompt="latent"))
            copyto!(Mantle.storage(t), Flux.timestepproj(schedule[k]))
        end
        v = output!(capture, call(tr.model, "fluxklein_transformer", x, dc, t, dcos, dsin;
                                 dims=(i=n*n, t=Flux.TEXT_TOKENS)), "velocity")
        eulerstep!(latents, v, schedule[k], schedule[k+1])
    end
    Flux.release!(tr.model)
    foreach(Mantle.free!, (x, t, dc, dcos, dsin))

    status!(capture, "Decoding image…")
    grid = flux_input!(capture, device, "grid", Flux.latentgrid(vae, latents, n, n))
    pixels = output!(capture, call(vae.model, "fluxklein_vae_decoder", grid; dims=(h=2n, w=2n)), "image")
    Flux.release!(vae.model)
    Mantle.free!(grid)
    img = permutedims(map(RGB{Float32}, (clamp.(selectdim(pixels, 3, c)[:, :, 1] .* 0.5f0 .+ 0.5f0, 0f0, 1f0) for c in 1:3)...))
    all(isfinite, pixels) && length(Set(img)) > 16 || error("FLUX export produced an invalid image")
    PNGFiles.save(joinpath(capture.root, "flux-klein.png"), img)
    config = (; tokenizer, embedding, rows_per_block, vocab, hidden, text_tokens=Flux.TEXT_TOKENS,
        pad_token=Flux.PAD_TOKEN, schedule, noise=asset(capture, reinterpret(UInt8, vec(noise)), "bin"),
        size=SIZE, channels=tr.channels, mean=vae.mean, std=vae.std)
    insert!(capture.steps, 2, (; name="fluxConfig", args=config))
    return nothing
end

function export_flux(root, checkpoint, graphs, quantcache; weights_url="./")
    mkpath(joinpath(root, "store"))
    pack = WeightPack(root, rstrip(weights_url, '/') * "/", nothing, 0)
    capture = Capture(root; external_buffer=pack)
    extension = Base.get_extension(Mantle, :MantleWebGPUExt)
    cp(joinpath(dirname(pathof(extension)), "executor.js"), joinpath(root, "mantle-executor.js"); force=true)
    a = Flux.assets("4B"; snapshot=checkpoint, graphs)
    device = nothing
    try
        device = Mantle.webgpudevice(; memory=6<<30, max_heap_size=1536<<20, portable_compute=true,
                                    record_call=capture)
        capture_generation(capture, device, a, quantcache)
        save_capture(capture, device, "flux-klein.json")
    finally
        close(pack)
        device === nothing || Mantle.retire!(device)
    end
    return root
end

function use_downloadable_weights!(root, downloads)
    path = joinpath(root, "flux-klein.json")
    manifest = JSON3.read(read(path), Dict{String,Any})
    config = only(step["args"] for step in manifest["steps"] if step["name"] == "fluxConfig")
    config["weight_downloads"] = [Dict("name" => name, "size" => filesize(joinpath(root, name)),
        "url" => rstrip(downloads, '/') * "/" * name)
        for name in sort(readdir(root)) if occursin(r"^fluxklein-int8-v1-weights-\d+\.bin$", name)]
    isempty(config["weight_downloads"]) && error("The FLUX weight pack is missing")
    open(path, "w") do io
        JSON3.write(io, manifest)
    end
    return root
end

end
