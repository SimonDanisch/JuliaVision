module PackFluxKlein

import DNNKernels as DNN
import FluxKleinRunner as Flux
import JSON3
import Mantle
using Pkg.Artifacts: create_artifact, archive_artifact, bind_artifact!

const NAME = "fluxklein4b-int8"
const PART_LIMIT = 1900 << 20

mutable struct Parts
    root::String
    index::Int
    stream::Union{Nothing,IOStream}
end

function packarray!(pack, x)
    data = x isa Array ? x : Array(x)
    size = sizeof(data)
    size <= PART_LIMIT || error("FLUX tensor exceeds the artifact shard limit")
    offset = pack.stream === nothing ? 0 : position(pack.stream)
    padding = mod(-offset, 8)
    if pack.stream === nothing || offset + padding + size > PART_LIMIT
        pack.stream === nothing || close(pack.stream)
        pack.index += 1
        name = "$NAME-p$(pack.index)"
        dir = mkdir(joinpath(pack.root, name))
        pack.stream = open(joinpath(dir, "$name.bin"), "w")
        offset = padding = 0
    end
    write(pack.stream, zeros(UInt8, padding))
    write(pack.stream, data)
    return (; part=pack.index, offset=offset+padding, dtype=string(eltype(data)), shape=Base.size(data))
end

function packweights!(pack, graphs, weights, device; quantize)
    quantized = quantize ? DNN.quantkeys(graphs) : Set{String}()
    index = Dict{String,Any}()
    for key in sort!(collect(keys(weights)))
        weight = pop!(weights, key)
        if key in quantized && ndims(weight) == 2 && eltype(weight) <: AbstractFloat
            src = DNN.toback(device, weight)
            owned = Dict{String,Any}("source" => src)
            try
                q = DNN.quantizeint8(device, src)
                owned["packed"] = q
                index[key] = (; rows=q.m, arrays=map(DNN.cachearrays(q)) do a
                    packarray!(pack, Array(Mantle.storage(a)))
                end)
            finally
                DNN.releaseweights!(owned)
            end
        else
            index[key] = (; arrays=(packarray!(pack, weight),))
        end
    end
    return index
end

function packcomponent!(pack, root, source, device, part, graphnames, weights;
                        quantize, halfconvs=false, extras=(;))
    dir = mkdir(joinpath(root, part))
    cp(joinpath(source.snapshot, part, "config.json"), joinpath(dir, "config.json"))
    graphs = Dict("fluxklein_$name" => DNN.loadgraph(Flux.graphpath(source, name)) for name in graphnames)
    prepared, weights, _ = DNN.preparemodel(graphs, weights; halfconvs)
    for (name, graph) in prepared
        DNN.writepreparedgraph(joinpath(dir, "$name.json"), graph)
    end
    index = packweights!(pack, prepared, weights, device; quantize)
    open(joinpath(dir, "model.json"), "w") do io
        JSON3.write(io, (; graphs=sort!(collect(keys(prepared))), weights=index, extras...))
    end
    Flux.trimpool!(device)
end

"""Pack the FLUX 4B graphs, tokenizer, and mixed-precision weights into lazy artifact trees."""
function pack_fluxklein(output, source::Flux.Assets=Flux.assets("4B"); device=Mantle.Device(), license)
    source.variant == "4B" || throw(ArgumentError("Only FLUX 4B is packed by this tool"))
    mkpath(output)
    isempty(readdir(output)) || throw(ArgumentError("Pack output must be empty"))
    root = mkdir(joinpath(output, NAME))
    tokenizer = mkdir(joinpath(root, "tokenizer"))
    for file in ("vocab.json", "merges.txt", "added_tokens.json", "tokenizer.json")
        cp(joinpath(source.snapshot, "tokenizer", file), joinpath(tokenizer, file))
    end
    cp(license, joinpath(root, "LICENSE.md"))
    pack = Parts(output, 0, nothing)
    try
        weights = Flux.checkpoint(source, "text_encoder", Float16)
        embedding = packarray!(pack, pop!(weights, "model.embed_tokens.weight").bits)
        filter!(kv -> startswith(first(kv), "model.layers."), weights)
        packcomponent!(pack, root, source, device, "text_encoder", ("encoder",), weights;
                       quantize=true, extras=(; embedding))

        weights = Flux.checkpoint(source, "transformer", Float16; rename=k -> "model." * k)
        packcomponent!(pack, root, source, device, "transformer", ("transformer",), weights; quantize=true)

        weights = Flux.checkpoint(source, "vae", Float32; rename=k -> "vae." * k)
        mean = Float32.(weights["vae.bn.running_mean"])
        std = sqrt.(Float32.(weights["vae.bn.running_var"]) .+
                    Float32(Flux.config(source, "vae").batch_norm_eps))
        packcomponent!(pack, root, source, device, "vae", ("vae_decoder", "vae_encoder"), weights;
                       quantize=false, halfconvs=true, extras=(; mean, std))
        open(joinpath(root, "checkpoint.json"), "w") do io
            JSON3.write(io, (; version=1, parts=pack.index))
        end
    finally
        pack.stream === nothing || close(pack.stream)
    end
    return output
end

"""Install packed trees and bind them as lazy Julia artifacts, with optional download archives."""
function bind_fluxklein(trees; toml=joinpath(dirname(pathof(Flux)), "..", "Artifacts.toml"),
                        archive_dir=nothing, download_base=nothing)
    (archive_dir === nothing) == (download_base === nothing) ||
        throw(ArgumentError("Supply both an archive directory and a download base URL"))
    info = JSON3.read(read(joinpath(trees, NAME, "checkpoint.json")))
    names = [NAME; ["$NAME-p$i" for i in 1:Int(info.parts)]]
    license = joinpath(trees, NAME, "LICENSE.md")
    archive_dir === nothing || mkpath(archive_dir)
    return map(names) do name
        hash = create_artifact() do dir
            for entry in readdir(joinpath(trees, name))
                cp(joinpath(trees, name, entry), joinpath(dir, entry))
            end
            isfile(joinpath(dir, "LICENSE.md")) || cp(license, joinpath(dir, "LICENSE.md"))
        end
        file = archive_dir === nothing ? nothing : joinpath(archive_dir, "$name.tar.gz")
        downloads = if file === nothing
            Tuple{String,String}[]
        else
            [(rstrip(download_base, '/') * "/" * basename(file), archive_artifact(hash, file))]
        end
        bind_artifact!(toml, name, hash; lazy=true, force=true, download_info=downloads)
        return (; name, hash, file)
    end
end

end
