module WebDemos

using Bonito, ElectronCall, GeometryBasics, Mantle, PNGFiles
include("page.jl")
using .WebDemoPage: DEMO_CATALOG, HIKARI_GLTF_SCENES, HIKARI_RESOLUTION, HIKARI_MOTION_RESOLUTION, export_page

include("capture.jl")
include("demos.jl")
include("hikari_gltf.jl")
include("hikari_blackhole.jl")
include("hikari_breeze.jl")
include("hikari_maelstrom.jl")
include("sam2_demo.jl")

function capture_demo(output, demo; weights_url=nothing, filename=demo.id * ".json",
                      browser_session=nothing, max_heap_size=128<<20)
    compile_runner(output, filename; memory=demo.memory, max_heap_size, weights_url, browser_session,
                   match_subgroup=demo.id == "sam2") do capture, device
        image = demo.run(capture, device)
        length(Set(image)) > 16 || error("$(demo.id) produced a flat image")
        poster = demo.id * ".png"
        isfile(joinpath(output, poster)) || PNGFiles.save(joinpath(output, poster), image)
        return nothing
    end
end

function build(output; selected=nothing, sam2_export=nothing, gltf_scenes=nothing,
               blackhole_film=nothing, blackhole_snapshot=nothing,
               breeze_volume=nothing, maelstrom_frame=nothing, maelstrom_chop=nothing,
               qwen_checkpoint=nothing, bonsai=false, weights_url=nothing)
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
    all(in((available..., "bonsai", "flux-klein")), selected) ||
        throw(ArgumentError("Unknown demo name. Use --sam2-export for SAM 2 or --qwen-checkpoint for Qwen."))
    isempty(selected) && error("Select at least one demo")
    (blackhole_film === nothing) == (blackhole_snapshot === nothing) ||
        throw(ArgumentError("Supply both --blackhole-film and --blackhole-snapshot"))
    (maelstrom_frame === nothing) == (maelstrom_chop === nothing) ||
        throw(ArgumentError("Supply both --maelstrom-frame and --maelstrom-chop"))
    gltf_specs = if gltf_scenes !== nothing && "hikari" in selected
        map(preset -> gltf_demo(preset, gltf_scenes), HIKARI_GLTF_SCENES)
    else
        ()
    end
    (isdir(root) && !isempty(readdir(root))) && throw(ArgumentError("Export directory must be empty: $root"))
    blackhole_specs = if blackhole_film !== nothing && "hikari" in selected
        (blackhole_demo(abspath(blackhole_film), abspath(blackhole_snapshot)),)
    else
        ()
    end
    breeze_specs = breeze_volume !== nothing && "hikari" in selected ?
        (breeze_demo(abspath(breeze_volume)),) : ()
    maelstrom_specs = maelstrom_frame !== nothing && "hikari" in selected ?
        (maelstrom_demo(abspath(maelstrom_frame), abspath(maelstrom_chop)),) : ()
    for demo in (filter(d -> d.id in selected, specs)..., gltf_specs..., blackhole_specs...,
                 breeze_specs..., maelstrom_specs...)
        Base.invokelatest(capture_demo, root, demo; weights_url)
    end
    if "qwen" in selected
        isdefined(@__MODULE__, :capture_qwen) || include(joinpath(@__DIR__, "qwen_demo.jl"))
        Base.invokelatest(capture_qwen, root, abspath(qwen_checkpoint); weights_url)
    end
    if "bonsai" in selected
        isdefined(@__MODULE__, :export_bonsai) || include(joinpath(@__DIR__, "bonsai_demo.jl"))
        Base.invokelatest(export_bonsai, root; weights_url)
    end
    if "flux-klein" in selected
        isdefined(@__MODULE__, :export_flux) || include(joinpath(@__DIR__, "flux_demo.jl"))
        Base.invokelatest(() -> export_flux(root))
        Base.invokelatest(() -> export_flux(root; resident=true))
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
    maelstrom_chop = nothing
    qwen_checkpoint = nothing
    bonsai = false
    weights_url = nothing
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
        elseif flag == "--maelstrom-chop"
            maelstrom_chop = popfirst!(args)
        elseif flag == "--qwen-checkpoint"
            qwen_checkpoint = popfirst!(args)
        elseif flag == "--weights-url"
            weights_url = popfirst!(args)
        else
            error("Unknown option $flag")
        end
    end
    isempty(args) && error("Usage: julia --project=. DemoApp/web/build.jl [OPTIONS] OUTPUT [DEMO...]")
    output = popfirst!(args)
    build(output; selected=isempty(args) ? nothing : args, sam2_export, gltf_scenes,
          blackhole_film, blackhole_snapshot, breeze_volume, maelstrom_frame, maelstrom_chop,
          qwen_checkpoint, bonsai, weights_url)
end

end

if abspath(PROGRAM_FILE) == @__FILE__
    WebDemos.main(copy(ARGS))
end
