using ColorTypes, Random
using DNNKernels: call, eulerstep!, toback
import FluxKleinRunner as Flux

const FLUX_SIZE = 256
const FLUX_STEPS = 4
const FLUX_EMBEDDING_ROWS = 256
const FLUX_PROMPT = "A red fox sitting in a snowy forest at sunrise, soft warm light, watercolor illustration"

function flux_input!(capture, device, key, data, buffer=Mantle.Buffer(device, eltype(data), size(data)))
    command = upload_step!(capture, device, Mantle.storage(buffer), data)
    command["data"] = merge(command["data"], (; prompt=key))
    return buffer
end

function flux_output!(capture, result, key)
    output = Array(only(result))
    last(capture.steps).name == "readBuffer" || error("Expected a FLUX output read")
    push!(capture.steps, (; name="fluxOutput", args=key))
    return output
end

function flux_status!(capture, message)
    push!(capture.steps, (; name="fluxStatus", args=message))
end

function capture_image(capture, device, a, encoder; vae=nothing, tr=nothing, buffers=nothing)
    n = FLUX_SIZE ÷ 16
    staged = buffers === nothing
    function input(key, data)
        staged && return flux_input!(capture, device, key, data)
        buffer = get!(() -> Mantle.Buffer(device, eltype(data), size(data)), buffers, key)
        return flux_input!(capture, device, key, data, buffer)
    end
    constant(key, data) = staged ? toback(device, data) : get!(() -> toback(device, data), buffers, key)
    embeds, mask = Flux.promptinputs(encoder, FLUX_PROMPT)
    embedded = input("tokens", embeds)
    masked = input("mask", mask)
    ecos, esin = constant("encoder cos", encoder.cos), constant("encoder sin", encoder.sin)
    flux_status!(capture, "Encoding prompt…")
    condition = flux_output!(capture, call(encoder.model, "fluxklein_encoder", embedded,
        ecos, esin, masked; dims=(;)), "condition")
    if staged
        Flux.release!(encoder.model)
        foreach(Mantle.free!, (embedded, masked, ecos, esin))
    end

    if staged
        vae = Flux.FluxVAE(a; backend=device)
        tr = Flux.FluxTransformer(a; backend=device)
    end
    cos, sin = Flux.fluxrope(Flux.TEXT_TOKENS, [(0, n, n)]; axes=tr.axes, theta=tr.theta)
    dc = input("condition", condition)
    dcos, dsin = constant("denoiser cos", cos), constant("denoiser sin", sin)
    schedule = Flux.fluxschedule(n*n, FLUX_STEPS).sigmas
    noise = Float16.(randn(Xoshiro(42), Float32, tr.channels, n*n, 1))
    latents = copy(noise)
    x = input("latent", latents)
    time = Flux.timestepproj(first(schedule))
    t = constant("timestep", time)
    staged || copyto!(Mantle.storage(t), time)
    for k in 1:FLUX_STEPS
        flux_status!(capture, "Denoising · $k of $FLUX_STEPS")
        if k > 1
            command = upload_step!(capture, device, Mantle.storage(x), latents)
            command["data"] = merge(command["data"], (; prompt="latent"))
            copyto!(Mantle.storage(t), Flux.timestepproj(schedule[k]))
        end
        v = flux_output!(capture, call(tr.model, "fluxklein_transformer", x, dc, t, dcos, dsin;
                                 dims=(i=n*n, t=Flux.TEXT_TOKENS)), "velocity")
        eulerstep!(latents, v, schedule[k], schedule[k+1])
    end
    if staged
        Flux.release!(tr.model)
        foreach(Mantle.free!, (x, t, dc, dcos, dsin))
    end

    flux_status!(capture, "Decoding image…")
    grid = input("grid", Flux.latentgrid(vae, latents, n, n))
    pixels = flux_output!(capture, call(vae.model, "fluxklein_vae_decoder", grid; dims=(h=2n, w=2n)), "image")
    if staged
        Flux.release!(vae.model)
        Mantle.free!(grid)
    end
    return pixels, (; schedule, noise, channels=tr.channels, mean=vae.mean, std=vae.std)
end

function capture_generation(capture, device, a; resident=false)
    encoder = Flux.FluxEncoder(a; backend=device)
    vae = resident ? Flux.FluxVAE(a; backend=device) : nothing
    tr = resident ? Flux.FluxTransformer(a; backend=device) : nothing
    hidden, vocab = size(encoder.embed)
    rows_per_block = FLUX_EMBEDDING_ROWS
    embedding = [asset(capture, reinterpret(UInt8, vec(view(encoder.embed, :, i:min(vocab, i+rows_per_block-1)))), "bin")
                 for i in 1:rows_per_block:vocab]
    tokenizer_json = JSON3.read(read(joinpath(a.snapshot, "tokenizer", "tokenizer.json")))
    tokenizer = asset(capture, codeunits(JSON3.write((; tokenizer_json.model,
        tokenizer_json.added_tokens, legacy_split=true))), "json")
    buffers = resident ? Dict{String,Any}() : nothing
    pixels, (; schedule, noise, channels, mean, std) = capture_image(capture, device, a, encoder; vae, tr, buffers)
    if resident
        push!(capture.steps, (; name="fluxNext", args=nothing))
        repeat_pixels, _ = capture_image(capture, device, a, encoder; vae, tr, buffers)
        pixels == repeat_pixels || error("Resident FLUX replay changed the reference image")
        push!(capture.steps, (; name="fluxNext", args=nothing))
    end
    img = permutedims(map(RGB{Float32}, (clamp.(selectdim(pixels, 3, c)[:, :, 1] .* 0.5f0 .+ 0.5f0, 0f0, 1f0) for c in 1:3)...))
    all(isfinite, pixels) && length(Set(img)) > 16 || error("FLUX export produced an invalid image")
    PNGFiles.save(joinpath(capture.root, "flux-klein.png"), img)
    config = (; tokenizer, embedding, rows_per_block, vocab, hidden, text_tokens=Flux.TEXT_TOKENS,
        pad_token=Flux.PAD_TOKEN, schedule, noise=asset(capture, reinterpret(UInt8, vec(noise)), "bin"),
        size=FLUX_SIZE, channels, mean, std)
    insert!(capture.steps, 2, (; name="fluxConfig", args=config))
    return nothing
end

function flux_weight_ranges(a, sources, chunk)
    ranges = Dict{String,NamedTuple}()
    for component in ("text_encoder", "transformer", "vae")
        info = JSON3.read(read(joinpath(a.snapshot, component, "model.json")))
        for weight in values(info.weights), entry in weight.arrays
            data = reinterpret(UInt8, vec(Flux.packedarray(a, entry)))
            url, metadata = sources[entry.part]
            index_byte_ranges!(ranges, data, url, entry.offset, chunk; metadata...)
        end
        if haskey(info, :embedding)
            entry = info.embedding
            data = reinterpret(UInt8, vec(Flux.packedarray(a, entry)))
            block = FLUX_EMBEDDING_ROWS * Int(entry.shape[1]) * sizeof(UInt16)
            url, metadata = sources[entry.part]
            index_byte_ranges!(ranges, data, url, entry.offset, block; metadata...)
        end
    end
    return ranges
end

function flux_weight_sources(root, a::Flux.PackedAssets)
    bindings = joinpath(pkgdir(Flux), "Artifacts.toml")
    return map(a.parts) do src
        filename = basename(src)
        name = splitext(filename)[1]
        meta = Flux.artifact_meta(name, bindings)
        downloads = get(meta, "download", [])
        if isempty(downloads)
            destination = joinpath(root, filename)
            islink(destination) && readlink(destination) == abspath(src) || symlink(abspath(src), destination)
            return ("./" * filename, (;))
        end
        download = first(downloads)
        archive = (; member=filename, member_size=filesize(src), sha256=download["sha256"],
                   download_size=get(download, "size", nothing))
        return (download["url"], (; archive))
    end
end

function export_flux(root, a::Flux.PackedAssets=Flux.assets("4B"; precision=:int8); resident=false)
    mkpath(root)
    ext = Base.get_extension(Mantle, :MantleWebGPUExt)
    weight_ranges = flux_weight_ranges(a, flux_weight_sources(root, a), ext.UPLOAD_CHUNK)
    filename = resident ? "flux-klein-resident.json" : "flux-klein.json"
    memory = (resident ? 9 : 6) << 30
    compile_runner(root, filename; memory, max_heap_size=1536<<20, weight_ranges) do capture, device
        capture_generation(capture, device, a; resident)
    end
end
