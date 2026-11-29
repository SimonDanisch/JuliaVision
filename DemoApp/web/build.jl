module WebDemos

using Bonito, ElectronCall, Mantle, PNGFiles
include("page.jl")
using .WebDemoPage: DEMO_CATALOG, export_page

include("capture.jl")
include("demos.jl")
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

function build(output; selected=nothing, sam2_export=nothing)
    root = abspath(output)
    specs = DEMOS
    if sam2_export !== nothing
        sam2_spec = (; last(DEMO_CATALOG)..., run=(c, d) -> sam2(c, d, sam2_export), memory=336<<20)
        specs = (DEMOS..., sam2_spec)
    end
    selected === nothing && (selected = map(d -> d.id, specs))
    all(id -> any(d -> d.id == id, specs), selected) ||
        throw(ArgumentError("Unknown demo name. Building SAM 2 requires --sam2-export."))
    isempty(selected) && error("Select at least one demo")
    extension = Base.get_extension(Mantle, :MantleWebGPUExt)
    extension === nothing && error("The Mantle checkout must provide the Bonito WebGPU extension")
    (isdir(root) && !isempty(readdir(root))) && throw(ArgumentError("Export directory must be empty: $root"))
    mkpath(joinpath(root, "store"))
    cp(joinpath(dirname(pathof(extension)), "executor.js"), joinpath(root, "mantle-executor.js"); force=true)
    for demo in specs
        demo.id in selected && capture_demo(root, demo)
    end
    return export_page(root; selected)
end

end

if abspath(PROGRAM_FILE) == @__FILE__
    args = copy(ARGS)
    sam2_export = nothing
    if !isempty(args) && first(args) == "--sam2-export"
        popfirst!(args)
        sam2_export = popfirst!(args)
    end
    isempty(args) && error("Usage: julia --project=. DemoApp/web/build.jl [--sam2-export PATH] OUTPUT [DEMO...]")
    output = popfirst!(args)
    WebDemos.build(output; selected=isempty(args) ? nothing : args, sam2_export)
end
