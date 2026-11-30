module WebDemoPage

using Bonito
using JSON3
using SHA: sha256
const D = Bonito.DOM

const HIKARI_GLTF_SCENES = (
    (; id="hikari-lantern", model="Lantern", title="Street lantern",
        detail="Path trace a textured lantern under studio lighting.",
        eye=(3.0f0, -9.4f0, 4.2f0), target=(0f0, 0f0, 1.8f0)),
    (; id="hikari-avocado", model="Avocado", title="Avocado",
        detail="Path trace a textured avocado under studio lighting.",
        eye=(1.8f0, -8.0f0, 3.7f0), target=(0f0, 0f0, 1.75f0)),
)

const HIKARI_SCENES = (
    (; id="hikari-blackhole", title="Black hole · GRMHD plasma",
        detail="A custom Julia medium bends light through simulated plasma using the Schwarzschild metric.",
        source="https://github.com/SimonDanisch/Makie4Science/tree/9b908f83963f8cf8882dc9ed88c270ad997443f7/Blackhole"),
    (; id="hikari-breeze", title="Breeze · BOMEX clouds",
        detail="Path trace sunlight scattering through a cloud field from the BOMEX atmospheric simulation.",
        source="https://github.com/SimonDanisch/RayDemo/blob/ffd4d1fc99014306138ef3102e307a6329fc69f1/Volumes/cloud_bomex.jl"),
    (merge(s, (; source="https://github.com/KhronosGroup/glTF-Sample-Assets/tree/main/Models/$(s.model)"))
     for s in HIKARI_GLTF_SCENES)...,
)

const DEMO_CATALOG = (
    (; id="hikari", title="Hikari", detail="Path trace procedural glass, metal, and neon with OIDN denoising.", image_input=false),
    (; id="neurallut", title="Neural LUT", detail="Predict a color grade from the image.", image_input=true),
    (; id="depth", title="Depth Anything V2", detail="Estimate relative depth from a single photo.", image_input=true),
    (; id="oidn", title="Open Image Denoise", detail="Denoise a four-sample path-traced render.", image_input=false),
    (; id="uvdoc", title="UVDoc", detail="Straighten a photo of a curved page.", image_input=true),
    (; id="sam2", title="SAM 2.1", detail="Use points to refine a mask around an object.", image_input=true),
)
const QWEN_DEMO = (; id="qwen", title="Qwen3.5 · 0.8B",
    detail="Generate text on your GPU with the quantized Qwen3.5 model.", image_input=false)

function scene_option(scene, title; source="")
    return D.option(title; value=scene.manifest, Symbol("data-poster") => scene.poster,
                    Symbol("data-source") => source, Symbol("data-detail") => scene.detail,
                    Symbol("data-resources") => scene.resources)
end

function card(demo)
    text = demo.id == "qwen"
    upload = demo.image_input ? D.label("Your image", D.input(; type="file", accept="image/*"), class="upload") : nothing
    camera = demo.id == "hikari"
    reset = camera ? D.button("Reset camera"; type="button", disabled=true, Symbol("data-camera-reset") => "") : nothing
    scenes = isempty(demo.scenes) ? nothing : D.label("Scene ", D.select(
        scene_option(demo, "Studio logo"),
        (scene_option(s, s.title; s.source) for s in demo.scenes)...;
        Symbol("data-hikari-scene") => ""); class="scene-picker")
    source = if text
        D.a("Model license"; href="qwen-license.txt", Symbol("data-model-source") => "")
    elseif !isempty(demo.scenes)
        D.a("Scene source"; hidden=true, Symbol("data-model-source") => "")
    end
    segmentation = demo.id == "sam2"
    compare = text || demo.id in ("hikari", "sam2") ? nothing :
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
    content = if text
        D.div(D.label("Prompt", D.textarea("Why does the Moon look bigger near the horizon?";
            maxlength=512, rows=3, Symbol("data-text-prompt") => "")),
            D.pre(; Symbol("data-text-output") => "", hidden=true); class="text-demo")
    else
        D.div(D.img(; src=demo.poster, alt="$(demo.title) preview"),
              D.canvas(; hidden=true, Symbol("aria-label") => "$(demo.title) output");
              class=segmentation ? "image segmentation" : "image")
    end
    return D.article(
        D.header(D.h2(demo.title), D.p(demo.detail; Symbol("data-detail") => "")),
        content,
        D.p(demo.resources; class="resources", Symbol("data-resources") => ""),
        D.div(D.button("Start"; type="button", Symbol("data-toggle") => "",
                       Symbol("data-running") => "false"),
              reset, scenes, source, upload, compare, choices; class="controls"),
        prompts,
        camera ? D.p("Drag to orbit · Right-drag or Shift-drag to pan · Scroll or pinch to zoom"; class="camera-help") : nothing,
        D.div(D.span(; class="spinner", hidden=true, Symbol("aria-hidden") => "true"),
              D.p("Ready"; role="status"); class="status");
        class="demo", id=demo.id, Symbol("data-manifest") => demo.manifest)
end

function maelstrom_card(still)
    return D.article(
        D.header(D.h2("Maelstrom"), D.p("A Hikari still from a Maelstrom.jl simulation of a whirlpool, with water and foam.")),
        D.a(D.img(; src=still, alt="Path-traced turquoise whirlpool with white foam", loading="lazy");
            class="image", href=still),
        class="demo")
end

function page(demos, executor_file, features, still)
    return Bonito.App(; title="JuliaVision · WebGPU demos") do session
        script = Bonito.url(session, Bonito.Asset(joinpath(@__DIR__, "player.js")))
        style = Bonito.url(session, Bonito.Asset(joinpath(@__DIR__, "style.css")))
        executor = Bonito.url(session, Bonito.Asset(executor_file))
        tokenizer = any(d -> d.id == "qwen", demos) ?
            Bonito.url(session, Bonito.Asset(joinpath(@__DIR__, "qwen-tokenizer.js"))) : ""
        cards = collect(map(card, demos))
        still === nothing || insert!(cards, 2, maelstrom_card(still))
        return D.main(
            D.link(; rel="stylesheet", href=style),
            D.nav(D.a("JuliaVision on GitHub"; href="https://github.com/SimonDanisch/JuliaVision")),
            D.header(D.h1("JuliaVision on WebGPU"),
                     D.p("Run Julia’s models and path tracer on your device.")),
            D.section(cards...; class="demos", Symbol("aria-label") => "JuliaVision demos"),
            D.script(""; type="module", src=script);
            Symbol("data-executor") => executor, Symbol("data-features") => join(features, ' '),
            Symbol("data-tokenizer") => tokenizer)
    end
end

function collect_assets!(assets, value::JSON3.Object)
    if haskey(value, :file) && haskey(value, :encoding)
        # The player fills prompt inputs locally rather than fetching their captured bytes.
        haskey(value, :prompt) || (assets[String(value.file)] = value)
    else
        foreach(child -> collect_assets!(assets, child), values(value))
    end
    return
end
collect_assets!(assets, values::JSON3.Array) = foreach(child -> collect_assets!(assets, child), values)
collect_assets!(assets, value) = nothing

function resource_summary(root, manifest, steps)
    assets = Dict{String,JSON3.Object}()
    collect_assets!(assets, steps)
    download = filesize(joinpath(root, manifest))
    lines = 0
    for (file, asset) in assets
        path = joinpath(root, file)
        download += filesize(path)
        asset.encoding == "wgsl" || continue
        lines += if get(asset, :gzip, false)
            open(path) do io
                countlines(Bonito.GzipDecompressorStream(io))
            end
        else
            countlines(path)
        end
    end
    heap = sum(length(step.args[1]) * Int(step.args[2]) for step in steps if step.name == "createHeaps"; init=0)
    mib = 1 << 20
    size = download < mib ? "$(ceil(Int, download / 1024)) KiB" : "$(round(Int, download / mib)) MiB"
    shader_lines = lines < 1000 ? string(lines) : "$(round(Int, lines / 1000))k"
    return "≈ $size first-run download · $shader_lines WGSL lines · $(round(Int, heap / mib)) MiB GPU heap"
end

function capture_files(root, id)
    poster, manifest = id * ".png", id * ".json"
    for file in (id == "qwen" ? (manifest, "qwen-license.txt") : (poster, manifest))
        isfile(joinpath(root, file)) || error("Missing WebGPU capture file: $file")
    end
    preview = id == "qwen" ? nothing : "$poster?v=" * first(bytes2hex(open(sha256, joinpath(root, poster))), 12)
    capture = JSON3.read(read(joinpath(root, manifest)))
    resources = resource_summary(root, manifest, capture.steps)
    return (; poster=preview, manifest, resources, features=String.(capture.features))
end

function export_page(output; selected=nothing)
    root = abspath(output)
    catalog = isfile(joinpath(root, "qwen.json")) ? (DEMO_CATALOG..., QWEN_DEMO) : DEMO_CATALOG
    selected === nothing && (selected = map(d -> d.id, catalog))
    isempty(selected) && throw(ArgumentError("Select at least one demo"))
    all(id -> any(d -> d.id == id, catalog), selected) ||
        throw(ArgumentError("Unknown demo name"))
    executor_file = joinpath(root, "mantle-executor.js")
    isfile(executor_file) || error("Missing Mantle WebGPU executor")
    isdir(joinpath(root, "store")) || error("Missing WebGPU capture store")
    demos = map(filter(d -> d.id in selected, catalog)) do demo
        scenes = if demo.id == "hikari"
            [merge(s, capture_files(root, s.id)) for s in HIKARI_SCENES
             if isfile(joinpath(root, s.id * ".json"))]
        else
            ()
        end
        return (; demo..., capture_files(root, demo.id)..., scenes)
    end
    features = sort!(unique!([feature for demo in demos for asset in (demo, demo.scenes...)
                             for feature in asset.features]))
    still_path = joinpath(root, "maelstrom.png")
    still = if "hikari" in selected && isfile(still_path)
        "maelstrom.png?v=" * first(bytes2hex(open(sha256, still_path)), 12)
    end
    Bonito.export_static(joinpath(root, "index.html"), page(demos, executor_file, features, still);
        asset_server=Bonito.AssetFolder(root, root))
    return root
end

end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 1 || error("Usage: julia --project=. DemoApp/web/page.jl CAPTURE_DIRECTORY")
    WebDemoPage.export_page(only(ARGS))
end
