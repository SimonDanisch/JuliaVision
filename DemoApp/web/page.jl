module WebDemoPage

using Bonito
using JSON3
using SHA: sha256
const D = Bonito.DOM

const HIKARI_GLTF_SCENES = (
    (; id="hikari-lantern", model="Lantern", title="Street lantern",
        eye=(3.0f0, -9.4f0, 4.2f0), target=(0f0, 0f0, 1.8f0)),
    (; id="hikari-avocado", model="Avocado", title="Avocado",
        eye=(1.8f0, -8.0f0, 3.7f0), target=(0f0, 0f0, 1.75f0)),
)

const HIKARI_SCENES = (
    (; id="hikari-blackhole", title="Black hole · GRMHD plasma",
        source="https://github.com/SimonDanisch/Makie4Science/tree/9b908f83963f8cf8882dc9ed88c270ad997443f7/Blackhole"),
    (merge(s, (; source="https://github.com/KhronosGroup/glTF-Sample-Assets/tree/main/Models/$(s.model)"))
     for s in HIKARI_GLTF_SCENES)...,
)

const DEMO_CATALOG = (
    (; id="hikari", title="Hikari", detail="Progressive path tracing with OIDN", image_input=false),
    (; id="neurallut", title="Neural LUT", detail="Image-adaptive color grading", image_input=true),
    (; id="depth", title="Depth Anything V2", detail="Depth from a single image", image_input=true),
    (; id="oidn", title="Open Image Denoise", detail="Denoise a four-sample path-traced render", image_input=false),
    (; id="uvdoc", title="UVDoc", detail="Flatten a curved document", image_input=true),
    (; id="sam2", title="SAM 2.1", detail="Click an object, then choose a mask", image_input=true),
)

function card(demo)
    upload = demo.image_input ? D.label("Your image", D.input(; type="file", accept="image/*"), class="upload") : nothing
    camera = demo.id == "hikari"
    reset = camera ? D.button("Reset camera"; type="button", disabled=true, Symbol("data-camera-reset") => "") : nothing
    scenes = isempty(demo.scenes) ? nothing : D.label("Scene ", D.select(
        D.option("Studio logo"; value=demo.manifest, Symbol("data-poster") => demo.poster),
        (D.option(s.title; value=s.manifest, Symbol("data-poster") => s.poster,
                  Symbol("data-source") => s.source)
         for s in demo.scenes)...;
        Symbol("data-hikari-scene") => ""); class="scene-picker")
    source = isempty(demo.scenes) ? nothing : D.a("Scene source"; hidden=true, Symbol("data-model-source") => "")
    segmentation = demo.id == "sam2"
    compare = demo.id in ("hikari", "sam2") ? nothing :
        D.button("Show input"; type="button", hidden=true, Symbol("data-compare") => "")
    choices = segmentation ? D.label("Mask ", D.select(
        (D.option(string(i); value=string(i - 1)) for i in 1:3)...;
        disabled=true, Symbol("data-mask") => "");
        hidden=true, class="mask-picker") : nothing
    prompts = segmentation ? D.div(
        D.label(D.input(; type="checkbox", Symbol("data-negative-point") => ""), "Exclude"),
        D.button("Undo point"; type="button", Symbol("data-undo-point") => ""),
        D.button("Clear points"; type="button", Symbol("data-clear-points") => "");
        class="controls prompt-controls", hidden=true, Symbol("data-points") => "") : nothing
    return D.article(
        D.header(D.h2(demo.title), D.p(demo.detail)),
        D.div(D.img(; src=demo.poster, alt="$(demo.title) preview"),
              D.canvas(; hidden=true, Symbol("aria-label") => "$(demo.title) output");
              class=segmentation ? "image segmentation" : "image"),
        D.div(D.button("Start"; type="button", Symbol("data-toggle") => "",
                       Symbol("data-running") => "false"),
              reset, scenes, source, upload, compare, choices; class="controls"),
        prompts,
        camera ? D.p("Drag to orbit · Right-drag or Shift-drag to pan · Scroll or pinch to zoom"; class="camera-help") : nothing,
        D.div(D.span(; class="spinner", hidden=true, Symbol("aria-hidden") => "true"),
              D.p("Ready"; role="status"); class="status");
        class="demo", Symbol("data-manifest") => demo.manifest)
end

function page(demos, executor_file, features)
    return Bonito.App(; title="JuliaVision · WebGPU demos") do session
        script = Bonito.url(session, Bonito.Asset(joinpath(@__DIR__, "player.js")))
        style = Bonito.url(session, Bonito.Asset(joinpath(@__DIR__, "style.css")))
        executor = Bonito.url(session, Bonito.Asset(executor_file))
        return D.main(
            D.link(; rel="stylesheet", href=style),
            D.nav(D.a("JuliaVision on GitHub"; href="https://github.com/SimonDanisch/JuliaVision")),
            D.header(D.h1("JuliaVision on WebGPU"),
                     D.p("Run Julia’s image models and path tracer on your device.")),
            D.section(map(card, demos)...; class="demos", Symbol("aria-label") => "WebGPU demos"),
            D.script(""; type="module", src=script);
            Symbol("data-executor") => executor, Symbol("data-features") => join(features, ' '))
    end
end

function capture_files(root, id)
    poster, manifest = id * ".png", id * ".json"
    for file in (poster, manifest)
        isfile(joinpath(root, file)) || error("Missing WebGPU capture file: $file")
    end
    fingerprint = first(bytes2hex(open(sha256, joinpath(root, poster))), 12)
    return (; poster="$poster?v=$fingerprint", manifest)
end

function export_page(output; selected=map(d -> d.id, DEMO_CATALOG))
    root = abspath(output)
    isempty(selected) && throw(ArgumentError("Select at least one demo"))
    all(id -> any(d -> d.id == id, DEMO_CATALOG), selected) ||
        throw(ArgumentError("Unknown demo name"))
    executor_file = joinpath(root, "mantle-executor.js")
    isfile(executor_file) || error("Missing Mantle WebGPU executor")
    isdir(joinpath(root, "store")) || error("Missing WebGPU capture store")
    demos = map(filter(d -> d.id in selected, DEMO_CATALOG)) do demo
        scenes = if demo.id == "hikari"
            [merge(s, capture_files(root, s.id)) for s in HIKARI_SCENES
             if isfile(joinpath(root, s.id * ".json"))]
        else
            ()
        end
        return (; demo..., capture_files(root, demo.id)..., scenes)
    end
    manifests = [asset.manifest for demo in demos for asset in (demo, demo.scenes...)]
    features = sort!(unique!([String(feature) for file in manifests
                             for feature in JSON3.read(read(joinpath(root, file))).features]))
    Bonito.export_static(joinpath(root, "index.html"), page(demos, executor_file, features);
        asset_server=Bonito.AssetFolder(root, root))
    return root
end

end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 1 || error("Usage: julia --project=. DemoApp/web/page.jl CAPTURE_DIRECTORY")
    WebDemoPage.export_page(only(ARGS))
end
