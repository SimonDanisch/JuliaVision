using ColorTypes, Random
using DNNKernels: call, eulerstep!, toback
import FluxKleinRunner as Flux

const FLUX_SIZE = 256
const FLUX_STEPS = 4
const FLUX_EMBEDDING_ROWS = 256
const FLUX_PROMPT = "A red fox sitting in a snowy forest at sunrise, soft warm light, watercolor illustration"

function flux_input!(capture, device, key, data)
    buffer = Mantle.Buffer(device, eltype(data), size(data))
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

function capture_generation(capture, device, a)
    n = FLUX_SIZE ÷ 16
    encoder = Flux.FluxEncoder(a; backend=device)
    hidden, vocab = size(encoder.embed)
    rows_per_block = FLUX_EMBEDDING_ROWS
    embedding = [asset(capture, reinterpret(UInt8, vec(view(encoder.embed, :, i:min(vocab, i+rows_per_block-1)))), "bin")
                 for i in 1:rows_per_block:vocab]
    tokenizer_json = JSON3.read(read(joinpath(a.snapshot, "tokenizer", "tokenizer.json")))
    tokenizer = asset(capture, codeunits(JSON3.write((; tokenizer_json.model,
        tokenizer_json.added_tokens, legacy_split=true))), "json")
    embeds, mask = Flux.promptinputs(encoder, FLUX_PROMPT)
    embedded = flux_input!(capture, device, "tokens", embeds)
    masked = flux_input!(capture, device, "mask", mask)
    flux_status!(capture, "Encoding prompt…")
    condition = flux_output!(capture, call(encoder.model, "fluxklein_encoder", embedded,
        toback(device, encoder.cos), toback(device, encoder.sin), masked; dims=(;)), "condition")
    Flux.release!(encoder.model)
    Mantle.free!(embedded)
    Mantle.free!(masked)

    vae = Flux.FluxVAE(a; backend=device)
    tr = Flux.FluxTransformer(a; backend=device)
    cos, sin = Flux.fluxrope(Flux.TEXT_TOKENS, [(0, n, n)]; axes=tr.axes, theta=tr.theta)
    dc = flux_input!(capture, device, "condition", condition)
    dcos, dsin = toback(device, cos), toback(device, sin)
    schedule = Flux.fluxschedule(n*n, FLUX_STEPS).sigmas
    noise = Float16.(randn(Xoshiro(42), Float32, tr.channels, n*n, 1))
    latents = copy(noise)
    x = flux_input!(capture, device, "latent", latents)
    t = toback(device, Flux.timestepproj(first(schedule)))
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
    Flux.release!(tr.model)
    foreach(Mantle.free!, (x, t, dc, dcos, dsin))

    flux_status!(capture, "Decoding image…")
    grid = flux_input!(capture, device, "grid", Flux.latentgrid(vae, latents, n, n))
    pixels = flux_output!(capture, call(vae.model, "fluxklein_vae_decoder", grid; dims=(h=2n, w=2n)), "image")
    Flux.release!(vae.model)
    Mantle.free!(grid)
    img = permutedims(map(RGB{Float32}, (clamp.(selectdim(pixels, 3, c)[:, :, 1] .* 0.5f0 .+ 0.5f0, 0f0, 1f0) for c in 1:3)...))
    all(isfinite, pixels) && length(Set(img)) > 16 || error("FLUX export produced an invalid image")
    PNGFiles.save(joinpath(capture.root, "flux-klein.png"), img)
    config = (; tokenizer, embedding, rows_per_block, vocab, hidden, text_tokens=Flux.TEXT_TOKENS,
        pad_token=Flux.PAD_TOKEN, schedule, noise=asset(capture, reinterpret(UInt8, vec(noise)), "bin"),
        size=FLUX_SIZE, channels=tr.channels, mean=vae.mean, std=vae.std)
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
            symlink(abspath(src), joinpath(root, filename))
            return ("./" * filename, (;))
        end
        download = first(downloads)
        archive = (; member=filename, member_size=filesize(src), sha256=download["sha256"],
                   download_size=get(download, "size", nothing))
        return (download["url"], (; archive))
    end
end

function export_flux(root, a::Flux.PackedAssets=Flux.assets("4B"; precision=:int8))
    mkpath(root)
    ext = Base.get_extension(Mantle, :MantleWebGPUExt)
    weight_ranges = flux_weight_ranges(a, flux_weight_sources(root, a), ext.UPLOAD_CHUNK)
    compile_runner(root, "flux-klein.json"; memory=6<<30, max_heap_size=1536<<20, weight_ranges) do capture, device
        capture_generation(capture, device, a)
    end
end
