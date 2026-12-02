using JSON3, SHA

struct Capture{F}
    root::String
    steps::Vector{NamedTuple}
    lock::ReentrantLock
    features::Set{String}
    weight_ranges::Dict{String,NamedTuple}
    external_buffer::F
end

Capture(root; weight_ranges=Dict{String,NamedTuple}(), external_buffer=nothing) =
    Capture(root, NamedTuple[], ReentrantLock(), Set{String}(), weight_ranges, external_buffer)

mutable struct WeightPack
    directory::String
    url::String
    prefix::String
    file::Union{Nothing,IOStream}
    part::Int
end

function (pack::WeightPack)(bytes)
    if pack.file === nothing || position(pack.file) + length(bytes) >= 2 << 30
        close(pack)
        pack.part += 1
        pack.file = open(joinpath(pack.directory, packname(pack)), "w")
    end
    start = position(pack.file)
    write(pack.file, bytes)
    return (; url=pack.url * packname(pack), start, size=length(bytes))
end

packname(pack::WeightPack) = "$(pack.prefix)-weights-$(pack.part).bin"
Base.close(pack::WeightPack) = pack.file === nothing ? nothing : close(pack.file)

"""
    compile_runner(run, root, filename; memory, max_heap_size, weight_ranges, weights_url)

Run a normal Julia workload on a recording WebGPU device and write its replay
manifest. The workload takes `(capture, device)` and returns adapter requirements
or `nothing`. Content-matched uploads may reference byte ranges of existing
hosted files. With `weights_url`, other large uploads go into range-addressable
packs emitted by this build.
"""
function compile_runner(run, root, filename; memory, max_heap_size=128<<20,
                        portable_compute=true, weight_ranges=Dict{String,NamedTuple}(),
                        weights_url=nothing, browser_session=nothing, match_subgroup=false)
    mkpath(joinpath(root, "store"))
    ext = Base.get_extension(Mantle, :MantleWebGPUExt)
    ext === nothing && error("The Mantle checkout must provide the Bonito WebGPU extension")
    executor = joinpath(root, "mantle-executor.js")
    isfile(executor) || cp(joinpath(dirname(pathof(ext)), "executor.js"), executor)
    pack = isnothing(weights_url) ? nothing :
        WeightPack(root, rstrip(weights_url, '/') * "/", first(splitext(filename)), nothing, 0)
    capture = Capture(root; weight_ranges, external_buffer=pack)
    device = nothing
    try
        options = (; memory, max_heap_size, portable_compute, record_call=capture)
        device = isnothing(browser_session) ? Mantle.webgpudevice(; options...) :
            Mantle.webgpudevice(browser_session; options...)
        requirements = run(capture, device)
        if match_subgroup
            width = Mantle.caps(device).subgroup
            width > 0 || error("This graph export requires WebGPU subgroups")
            requirements = merge(something(requirements, (;)), (; subgroup=width))
        end
        Mantle.waitidle(device)
        save_capture(capture, device, filename; requirements, portable_compute)
        @info "Compiled WebGPU runner" filename calls=length(capture.steps) adapter=Mantle.devicename(device)
        return root
    finally
        try
            pack === nothing || close(pack)
        finally
            device === nothing || Mantle.retire!(device)
        end
    end
end

function index_byte_ranges!(ranges, bytes, url, offset, chunk; source...)
    for start in 0:chunk:length(bytes)-1
        size = min(chunk, length(bytes) - start)
        digest = bytes2hex(sha256(view(bytes, start+1:start+size)))
        ranges[digest * ".bin"] = (; url, start=offset + start, size, source...)
    end
    return ranges
end

function asset(c::Capture, bytes::AbstractVector{UInt8}, extension)
    name = bytes2hex(sha256(bytes)) * "." * extension
    relative = "store/" * name
    if extension == "bin" && c.external_buffer !== nothing && length(bytes) >= 1 << 16
        get!(() -> c.external_buffer(bytes), c.weight_ranges, name)
    end
    if extension == "bin" && haskey(c.weight_ranges, name)
        return (; file=relative, encoding=extension, range=c.weight_ranges[name])
    end
    file = joinpath(c.root, relative)
    if isfile(file * ".gz")
        return (; file=relative * ".gz", encoding=extension, gzip=true)
    end
    if !isfile(file)
        if length(bytes) >= 4096
            compressed = transcode(Bonito.GzipCompressor, bytes)
            if length(compressed) < 0.85 * length(bytes)
                write(file * ".gz", compressed)
                return (; file=relative * ".gz", encoding=extension, gzip=true)
            end
        end
        write(file, bytes)
    end
    return (; file=relative, encoding=extension)
end

function shader(c, source::AbstractString)
    occursin(r"(?m)^\s*enable\s+f16\s*;", source) && push!(c.features, "shader-f16")
    occursin(r"(?m)^\s*enable\s+subgroups\s*;", source) && push!(c.features, "subgroups")
    return asset(c, codeunits(source), "wgsl")
end

encode(c::Capture, bytes::Vector{UInt8}) = asset(c, bytes, "bin")
encode(c::Capture, values::Union{AbstractVector,Tuple}) = map(x -> encode(c, x), collect(values))
encode(c::Capture, values::NamedTuple) = map(x -> encode(c, x), values)
encode(c::Capture, values::AbstractDict) = Dict(k => encode(c, v) for (k,v) in values)
encode(::Capture, value) = value

function command(c, name, args)
    if name == "createPipeline"
        id, source, entry = args
        return (id, shader(c, source), entry)
    elseif name == "createComputePipelines"
        return ([(id, digest, shader(c, source)) for (id, digest, source) in only(args)],)
    elseif name == "createRenderPipeline"
        id, vertex, fragment, options... = args
        return (id, shader(c, vertex), shader(c, fragment), options...)
    end
    return args
end

function (c::Capture)(name, args)
    name == "close" && return nothing
    lock(c.lock) do
        # Mantle addresses each executor call to the device opened at build time.
        # Replay supplies the visitor's own device ID.
        fields = command(c, name, Base.tail(args))
        push!(c.steps, (; name, args=encode(c, fields)))
    end
    return nothing
end

image_size(image, xfirst) = xfirst ? reverse(size(image)) : size(image)

function frame!(c, pixels; channels, samples=nothing, xfirst=false, display=nothing)
    image = Array(pixels)
    last(c.steps).name == "readBuffer" || error("Expected a final heap read for the image")
    height, width = image_size(image, xfirst)
    bytes_per_channel = sizeof(eltype(image)) ÷ channels
    bytes_per_channel in (2, 4) || error("Expected Float16 or Float32 image channels")
    push!(c.steps, (; name="frame", args=(; width, height, channels, bytes_per_channel, samples, xfirst, display)))
    return xfirst ? permutedims(image) : image
end

function upload_step!(c, device, destination, data)
    Mantle.flush!(device)
    before = length(c.steps)
    copyto!(destination, data)
    length(c.steps) == before + 1 || error("The input upload did not fit in one submission")
    step = last(c.steps)
    step.name == "submit" || error("Expected an image upload submission")
    upload = only(first(step.args))
    upload["op"] == "write" || error("Expected a buffer upload")
    return upload
end

function prompt_reset_steps(capture, session_start)
    # Session construction initializes mutable state after the model has uploaded its weights.
    # The browser can replay just those submissions using the existing pipeline and buffers.
    return [i - 1 for i in session_start:length(capture.steps) if capture.steps[i].name == "submit"]
end

function input!(c, device, destination, image; channels=3, xfirst=false)
    upload = upload_step!(c, device, destination, image)
    height, width = image_size(image, xfirst)
    upload["data"] = merge(upload["data"], (; input=(; width, height, channels, xfirst)))
    return destination
end

has_gate(x, counted) = false
has_gate(x::Union{Tuple,AbstractVector}, counted) = any(y -> has_gate(y, counted), x)
has_gate(x::AbstractDict, counted) =
    (haskey(x, "gate") && haskey(x, "counter") == counted) || any(y -> has_gate(y, counted), values(x))

function save_capture(c, device, filename; requirements=nothing, portable_compute=isnothing(requirements))
    heap_index = findfirst(s -> s.name == "createHeaps", c.steps)
    heap_step = c.steps[heap_index]
    heap_count = length(heap_step.args[1])
    extension = Base.get_extension(Mantle, :MantleWebGPUExt)
    sources = Dict{String,Any}()
    for (key, counted) in (("predicate", false), ("counted", true))
        if any(step -> has_gate(step.args, counted), c.steps)
            wgsl = extension.call(device.session, "gateShaderSource", heap_count, counted;
                                  executor=extension.device_executor(device))
            sources[key] = shader(c, wgsl)
        end
    end
    c.steps[heap_index] = merge(heap_step, (; args=(heap_step.args..., sources)))
    open(joinpath(c.root, filename), "w") do io
        JSON3.write(io, (; version=1, features=sort!(collect(c.features)), requirements, portable_compute, steps=c.steps))
    end
    return filename
end
