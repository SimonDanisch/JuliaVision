module WebDemos

using Bonito, ElectronCall, Mantle, PNGFiles
const D = Bonito.DOM

include("capture.jl")
include("demos.jl")

function card(demo)
    upload = demo.image_input ? D.label("Your image", D.input(; type="file", accept="image/*"), class="upload") : nothing
    return D.article(
        D.header(D.h2(demo.title), D.p(demo.detail)),
        D.div(D.img(; src=demo.poster, alt="$(demo.title) preview"),
              D.canvas(; hidden=true, Symbol("aria-label") => "$(demo.title) output"); class="image"),
        D.div(D.button("Start"; type="button", Symbol("data-start") => ""),
              D.button("Stop"; type="button", Symbol("data-stop") => "", disabled=true), upload; class="controls"),
        D.p("Ready"; role="status", class="status");
        class="demo", Symbol("data-manifest") => demo.manifest)
end

function page(demos)
    return Bonito.App(; title="JuliaVision · WebGPU demos") do session
        script = Bonito.url(session, Bonito.Asset(joinpath(@__DIR__, "player.js")))
        style = Bonito.url(session, Bonito.Asset(joinpath(@__DIR__, "style.css")))
        return D.main(
            D.link(; rel="stylesheet", href=style),
            D.nav(D.a("JuliaVision on GitHub"; href="https://github.com/SimonDanisch/JuliaVision")),
            D.header(D.h1("JuliaVision on WebGPU"),
                     D.p("Run Julia’s image models and path tracer on your device.")),
            D.section(map(card, demos)...; class="demos", Symbol("aria-label") => "WebGPU demos"),
            D.script(""; type="module", src=script))
    end
end

function capture_demo(output, demo)
    capture = Capture(output)
    device = Mantle.webgpudevice(; memory=demo.memory, max_heap_size=128<<20, record_call=capture)
    try
        image = demo.run(capture, device)
        length(Set(image)) > 16 || error("$(demo.id) produced a flat image")
        Mantle.waitidle(device)
        poster = demo.id * ".png"
        PNGFiles.save(joinpath(output, poster), image)
        manifest = save_capture(capture, device, demo.id * ".json")
        @info "Captured WebGPU demo" demo=demo.id calls=length(capture.steps) adapter=Mantle.devicename(device)
        return (; demo.title, demo.detail, demo.image_input, poster, manifest)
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
    demos = [capture_demo(root, demo) for demo in DEMOS if demo.id in selected]
    Bonito.export_static(joinpath(root, "index.html"), page(demos); asset_server=Bonito.AssetFolder(root, root))
    return root
end

end

if abspath(PROGRAM_FILE) == @__FILE__
    isempty(ARGS) && error("Usage: julia --project=. DemoApp/web/build.jl OUTPUT [DEMO...]")
    isempty(ARGS[2:end]) ? WebDemos.build(ARGS[1]) : WebDemos.build(ARGS[1]; selected=ARGS[2:end])
end
