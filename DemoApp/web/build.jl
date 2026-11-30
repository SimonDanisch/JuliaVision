module WebDemos

using Bonito, ElectronCall, GeometryBasics, Mantle, PNGFiles
include("page.jl")
using .WebDemoPage: DEMO_CATALOG, HIKARI_GLTF_SCENES, HIKARI_RESOLUTION, export_page

include("capture.jl")
include("demos.jl")
include("hikari_gltf.jl")
include("hikari_blackhole.jl")
include("hikari_breeze.jl")
include("hikari_maelstrom.jl")
include("sam2_demo.jl")

function capture_demo(output, demo)
    capture = Capture(output)
    device = Mantle.webgpudevice(; memory=demo.memory, max_heap_size=128<<20, portable_compute=true,
                                record_call=capture)
    try
        image = demo.run(capture, device)
        length(Set(image)) > 16 || error("$(demo.id) produced a flat image")
        Mantle.waitidle(device)
        poster = demo.id * ".png"
        isfile(joinpath(output, poster)) || PNGFiles.save(joinpath(output, poster), image)
        save_capture(capture, device, demo.id * ".json")
        @info "Captured WebGPU demo" demo=demo.id calls=length(capture.steps) adapter=Mantle.devicename(device)
        return nothing
    finally
        Mantle.retire!(device)
    end
end

function build(output; selected=nothing, sam2_export=nothing, gltf_scenes=nothing,
               blackhole_film=nothing, blackhole_snapshot=nothing,
               breeze_volume=nothing, maelstrom_frame=nothing, maelstrom_mesher=nothing,
               qwen_checkpoint=nothing, bonsai=false)
    root = abspath(output)
    specs = DEMOS
    if sam2_export !== nothing
        sam2_spec = (; last(DEMO_CATALOG)..., run=(c, d) -> sam2(c, d, sam2_export), memory=336<<20)
        specs = (DEMOS..., sam2_spec)
    end
    available = map(d -> d.id, specs)
    qwen_checkpoint === nothing || (available = (available..., "qwen"))
    bonsai && (available = (available..., "bonsai"))
    selected === nothing && (selected = available)
    all(in(available), selected) ||
        throw(ArgumentError("Unknown demo name. Use --sam2-export for SAM 2, --qwen-checkpoint for Qwen or --bonsai for Bonsai."))
    isempty(selected) && error("Select at least one demo")
    (blackhole_film === nothing) == (blackhole_snapshot === nothing) ||
        throw(ArgumentError("Supply both --blackhole-film and --blackhole-snapshot"))
    (maelstrom_frame === nothing) == (maelstrom_mesher === nothing) ||
        throw(ArgumentError("Supply both --maelstrom-frame and --maelstrom-mesher"))
    gltf_specs = if gltf_scenes !== nothing && "hikari" in selected
        map(preset -> gltf_demo(preset, gltf_scenes), HIKARI_GLTF_SCENES)
    else
        ()
    end
    extension = Base.get_extension(Mantle, :MantleWebGPUExt)
    extension === nothing && error("The Mantle checkout must provide the Bonito WebGPU extension")
    (isdir(root) && !isempty(readdir(root))) && throw(ArgumentError("Export directory must be empty: $root"))
    mkpath(joinpath(root, "store"))
    cp(joinpath(dirname(pathof(extension)), "executor.js"), joinpath(root, "mantle-executor.js"); force=true)
    blackhole_specs = if blackhole_film !== nothing && "hikari" in selected
        (blackhole_demo(abspath(blackhole_film), abspath(blackhole_snapshot)),)
    else
        ()
    end
    breeze_specs = breeze_volume !== nothing && "hikari" in selected ?
        (breeze_demo(abspath(breeze_volume)),) : ()
    maelstrom_specs = maelstrom_frame !== nothing && "hikari" in selected ?
        (maelstrom_demo(abspath(maelstrom_frame), abspath(maelstrom_mesher)),) : ()
    for demo in (filter(d -> d.id in selected, specs)..., gltf_specs..., blackhole_specs...,
                 breeze_specs..., maelstrom_specs...)
        Base.invokelatest(capture_demo, root, demo)
    end
    if "qwen" in selected
        isdefined(@__MODULE__, :capture_qwen) || include(joinpath(@__DIR__, "qwen_demo.jl"))
        Base.invokelatest(capture_qwen, root, abspath(qwen_checkpoint))
    end
    if "bonsai" in selected
        isdefined(@__MODULE__, :export_bonsai) || include(joinpath(@__DIR__, "bonsai_demo.jl"))
        Base.invokelatest(export_bonsai, root)
    end
    return export_page(root; selected)
end

function main(args)
    sam2_export = nothing
    gltf_scenes = nothing
    blackhole_film = nothing
    blackhole_snapshot = nothing
    breeze_volume = nothing
    maelstrom_frame = nothing
    maelstrom_mesher = nothing
    qwen_checkpoint = nothing
    bonsai = false
    while !isempty(args) && startswith(first(args), "--")
        flag = popfirst!(args)
        if flag == "--bonsai"
            bonsai = true
            continue
        end
        isempty(args) && error("Missing directory for $flag")
        if flag == "--sam2-export"
            sam2_export = popfirst!(args)
        elseif flag == "--gltf-scenes"
            gltf_scenes = popfirst!(args)
        elseif flag == "--blackhole-film"
            blackhole_film = popfirst!(args)
        elseif flag == "--blackhole-snapshot"
            blackhole_snapshot = popfirst!(args)
        elseif flag == "--breeze-volume"
            breeze_volume = popfirst!(args)
        elseif flag == "--maelstrom-frame"
            maelstrom_frame = popfirst!(args)
        elseif flag == "--maelstrom-mesher"
            maelstrom_mesher = popfirst!(args)
        elseif flag == "--qwen-checkpoint"
            qwen_checkpoint = popfirst!(args)
        else
            error("Unknown option $flag")
        end
    end
    isempty(args) && error("Usage: julia --project=. DemoApp/web/build.jl [OPTIONS] OUTPUT [DEMO...]")
    output = popfirst!(args)
    build(output; selected=isempty(args) ? nothing : args, sam2_export, gltf_scenes,
          blackhole_film, blackhole_snapshot, breeze_volume, maelstrom_frame, maelstrom_mesher,
          qwen_checkpoint, bonsai)
end

end

if abspath(PROGRAM_FILE) == @__FILE__
    WebDemos.main(copy(ARGS))
end
