struct PackedAssets <: AbstractAssets
    snapshot::String
    parts::Vector{String}
end

function packedartifact(name)
    return @artifact_str("$(name)")
end

function int8assets(variant)
    variant == "4B" || throw(ArgumentError("The FLUX INT8 artifact is available for the 4B variant"))
    root = packedartifact("fluxklein4b-int8")
    manifest = JSON3.read(read(joinpath(root, "checkpoint.json")))
    manifest.version == 1 || error("Unsupported FLUX checkpoint format")
    parts = [joinpath(packedartifact("fluxklein4b-int8-p$i"), "fluxklein4b-int8-p$i.bin")
             for i in 1:Int(manifest.parts)]
    return PackedAssets(root, parts)
end

const PACKED_DTYPES = Dict(string(T) => T for T in values(DNNKernels.DTYPES))

function packedarray(a::PackedAssets, entry)
    T = PACKED_DTYPES[String(entry.dtype)]
    dims = Tuple(Int.(entry.shape))
    isempty_array = any(iszero, dims)
    isempty_array && return Array{T}(undef, dims)
    return open(a.parts[Int(entry.part)], "r") do io
        mmap(io, Array{T,length(dims)}, dims, Int(entry.offset))
    end
end

function packedweight(a, entry)
    arrays = map(item -> packedarray(a, item), entry.arrays)
    return haskey(entry, :rows) ? DNNKernels.QInt8Matrix(arrays..., Int(entry.rows)) : only(arrays)
end

function packedmodel(a::PackedAssets, component, backend)
    dir = joinpath(a.snapshot, component)
    info = JSON3.read(read(joinpath(dir, "model.json")))
    graphs = Dict(String(name) => loadgraph(joinpath(dir, "$name.json")) for name in info.graphs)
    weights = Dict{String,Any}(String(key) => packedweight(a, entry) for (key, entry) in pairs(info.weights))
    return DNNKernels.preparedmodel(graphs, weights; backend), info
end

function FluxEncoder(a::PackedAssets; backend=Mantle.defaultbackend(), quantize=false, quantcache=nothing)
    quantcache === nothing || throw(ArgumentError("The INT8 checkpoint is already packed"))
    cfg = config(a, "text_encoder")
    cos, sin = qwen3rope(TEXT_TOKENS, Int(cfg.head_dim), Float64(cfg.rope_theta))
    tokenizer = QwenTokenizer(joinpath(a.snapshot, "tokenizer"))
    model, info = packedmodel(a, "text_encoder", backend)
    embed = packedarray(a, info.embedding)
    return FluxEncoder(model, tokenizer, embed, cos, sin, backend)
end

function FluxTransformer(a::PackedAssets; backend=Mantle.defaultbackend(), quantize=false, quantcache=nothing)
    quantcache === nothing || throw(ArgumentError("The INT8 checkpoint is already packed"))
    cfg = config(a, "transformer")
    model, _ = packedmodel(a, "transformer", backend)
    return FluxTransformer(model, Int(cfg.in_channels), Tuple(Int.(cfg.axes_dims_rope)), Float64(cfg.rope_theta), backend)
end

function FluxVAE(a::PackedAssets; backend=Mantle.defaultbackend())
    cfg = config(a, "vae")
    model, info = packedmodel(a, "vae", backend)
    return FluxVAE(model, Float32.(info.mean), Float32.(info.std), Int(cfg.latent_channels), backend)
end
