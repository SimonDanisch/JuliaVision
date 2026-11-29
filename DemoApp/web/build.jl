module WebDemos

using Bonito, ElectronCall, Mantle, PNGFiles
include("page.jl")
using .WebDemoPage: DEMO_CATALOG, export_page

include("capture.jl")
include("demos.jl")

function capture_demo(output, demo)
    capture = Capture(output)
    device = Mantle.webgpudevice(; memory=demo.memory, max_heap_size=128<<20, record_call=capture)
    try
        image = demo.run(capture, device)
        length(Set(image)) > 16 || error("$(demo.id) produced a flat image")
        Mantle.waitidle(device)
        poster = demo.id * ".png"
        PNGFiles.save(joinpath(output, poster), image)
        save_capture(capture, device, demo.id * ".json")
        @info "Captured WebGPU demo" demo=demo.id calls=length(capture.steps) adapter=Mantle.devicename(device)
        return nothing
    finally
        Mantle.retire!(device)
    end
end

function build(output; selected=map(d -> d.id, DEMOS))
    root = abspath(output)
    all(id -> any(d -> d.id == id, DEMOS), selected) || throw(ArgumentError("Unknown demo name"))
    isempty(selected) && error("Select at least one demo")
    extension = Base.get_extension(Mantle, :MantleWebGPUExt)
    extension === nothing && error("The Mantle checkout must provide the Bonito WebGPU extension")
    (isdir(root) && !isempty(readdir(root))) && throw(ArgumentError("Export directory must be empty: $root"))
    mkpath(joinpath(root, "store"))
    cp(joinpath(dirname(pathof(extension)), "executor.js"), joinpath(root, "mantle-executor.js"); force=true)
    for demo in DEMOS
        demo.id in selected && capture_demo(root, demo)
    end
    return export_page(root; selected)
end

end

if abspath(PROGRAM_FILE) == @__FILE__
    isempty(ARGS) && error("Usage: julia --project=. DemoApp/web/build.jl OUTPUT [DEMO...]")
    isempty(ARGS[2:end]) ? WebDemos.build(ARGS[1]) : WebDemos.build(ARGS[1]; selected=ARGS[2:end])
end
