module WebDemoPage

using Bonito
using JSON3
using SHA: sha256
const D = Bonito.DOM
const HIKARI_RESOLUTION = 512
const HIKARI_MOTION_RESOLUTION = 128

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
    (; id="hikari-maelstrom", title="Maelstrom",
        detail="Path trace a Maelstrom.jl simulation frame directly from its NanoVDB water surface.",
        source=""),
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
const TEXT_MODELS = (
    (; id="qwen", title="Qwen3.5 · 0.8B", detail="Generate text with a compact Q4_K model.",
        source="qwen-license.txt"),
    (; id="bonsai", title="Bonsai 2 · 27B",
        detail="Generate text with Prism’s packed ternary model. Requires a high-memory WebGPU adapter.",
        source="https://huggingface.co/prism-ml/Ternary-Bonsai-2-27B-gguf/blob/839bd57023c1558945afea70a74fa83c054f35f9/LICENSE"),
)
const FLUX_EXAMPLE = (; id="flux-klein", title="FLUX.2-klein 4B",
    detail="Generate a 256 × 256 image from text in four denoising steps with INT8 matrix weights.",
    image_input=false)

function scene_option(scene, title; source="")
    return D.option(title; value=scene.manifest, Symbol("data-poster") => scene.poster,
                    Symbol("data-source") => source, Symbol("data-detail") => scene.detail,
                    Symbol("data-resources") => scene.resources)
end

function card(demo; docs_assistant=false)
    text = !isempty(demo.models)
    flux = demo.id == FLUX_EXAMPLE.id
    generate = text || flux ?
        D.button("Generate"; type="button", hidden=true, disabled=true, Symbol("data-generate") => "") : nothing
    upload = demo.image_input ? D.label("Your image", D.input(; type="file", accept="image/*"), class="upload") : nothing
    camera = demo.id == "hikari"
    reset = camera ? D.button("Reset camera"; type="button", disabled=true, Symbol("data-camera-reset") => "") : nothing
    scenes = isempty(demo.scenes) ? nothing : D.label("Scene ", D.select(
        scene_option(demo, "Studio logo"),
        (scene_option(s, s.title; s.source) for s in demo.scenes)...;
        Symbol("data-hikari-scene") => ""); class="scene-picker")
    models = text ? D.label("Model ", D.select(
        (scene_option(model, model.title; model.source) for model in demo.models)...;
        Symbol("data-text-model") => ""); class="model-picker") : nothing
    source = if text
        D.a("Model license"; href=first(demo.models).source, Symbol("data-model-source") => "")
    elseif !isempty(demo.scenes)
        D.a("Scene source"; hidden=true, Symbol("data-model-source") => "")
    elseif demo.id == FLUX_EXAMPLE.id
        D.a("Model license"; href="https://huggingface.co/black-forest-labs/FLUX.2-klein-4B/blob/e7b7dc27f91d/LICENSE.md",
            Symbol("data-model-source") => "")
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
        D.div(D.label(docs_assistant ? "Makie question" : "Prompt",
            D.textarea(docs_assistant ? "Which Makie backend should I use for a static vector graphic, and which displays interactive plots in a web browser?" :
                "Why does the Moon look bigger near the horizon?";
            maxlength=512, rows=3, Symbol("data-text-prompt") => "")),
            D.div(; Symbol("data-text-output") => "", hidden=true),
            docs_assistant ? D.div(; Symbol("data-docs-sources") => "") : nothing; class="text-demo")
    else
        D.div(D.img(; src=demo.poster, alt="$(demo.title) preview"),
              D.canvas(; hidden=true, Symbol("aria-label") => "$(demo.title) output");
              class=camera ? "image hikari-image" : segmentation ? "image segmentation" : "image")
    end
    return D.article(
        D.header(docs_assistant ? nothing : D.h2(demo.title),
                 D.p(demo.detail; Symbol("data-detail") => "")),
        demo.id == FLUX_EXAMPLE.id ? D.div(D.label("Image prompt",
            D.textarea("A red fox sitting in a snowy forest at sunrise, soft warm light, watercolor illustration";
                maxlength=1024, rows=3, Symbol("data-text-prompt") => "")); class="text-demo") : nothing,
        content,
        D.p(demo.resources; class="resources", Symbol("data-resources") => ""),
        D.div(D.button("Start"; type="button", Symbol("data-toggle") => "",
                       Symbol("data-running") => "false"),
              generate, reset, scenes, models, source, upload, compare, choices; class="controls"),
        prompts,
        camera ? D.p("Drag to orbit · Right-drag or Shift-drag to pan · Scroll or pinch to zoom"; class="camera-help") : nothing,
        D.div(D.span(; class="spinner", hidden=true, Symbol("aria-hidden") => "true"),
              D.p("Ready"; role="status"); class="status");
        class="demo", id=demo.id, Symbol("data-manifest") => demo.manifest,
        Symbol("data-resident-manifest") => get(demo, :resident_manifest, ""))
end

function page(demos, executor_file, features, compiler_checks; docs_index=nothing)
    docs_assistant = docs_index !== nothing
    title = docs_assistant ? "Ask the Makie docs" : "MantleToolbox on WebGPU"
    return Bonito.App(; title=docs_assistant ? title : "MantleToolbox · WebGPU demos") do session
        script = Bonito.url(session, Bonito.Asset(joinpath(@__DIR__, "player.js")))
        style = Bonito.url(session, Bonito.Asset(joinpath(@__DIR__, "style.css")))
        executor = Bonito.url(session, Bonito.Asset(executor_file))
        flux = any(d -> d.id == FLUX_EXAMPLE.id, demos)
        tokenizer = any(d -> d.id in ("qwen", FLUX_EXAMPLE.id), demos) ?
            Bonito.url(session, Bonito.Asset(joinpath(@__DIR__, "qwen-tokenizer.js"))) : ""
        flux_module = flux ? Bonito.url(session, Bonito.Asset(joinpath(@__DIR__, "flux-demo.js"))) : ""
        docs_search = docs_assistant ? Bonito.url(session, Bonito.Asset(joinpath(@__DIR__, "docs-search.js"))) : ""
        docs_asset = docs_assistant ? Bonito.url(session, Bonito.Asset(docs_index)) : ""
        return D.main(
            D.link(; rel="stylesheet", href=style),
            D.nav(docs_assistant ? D.a("Makie documentation"; href="https://docs.makie.org/stable/") :
                D.a("MantleToolbox on GitHub"; href="https://github.com/SimonDanisch/MantleToolbox.jl")),
            D.header(D.h1(title), D.p(docs_assistant ?
                "Search the documentation and generate an answer on your device." :
                "Run Julia’s models and path tracer on your device.")),
            D.section((card(demo; docs_assistant) for demo in demos)...;
                class=docs_assistant ? "demos docs-assistant" : "demos", Symbol("aria-label") => title),
            D.script(""; type="module", src=script);
            Symbol("data-executor") => executor, Symbol("data-features") => join(features, ' '),
            Symbol("data-compiler-checks") => JSON3.write(compiler_checks),
            Symbol("data-tokenizer") => tokenizer, Symbol("data-flux-module") => flux_module,
            Symbol("data-docs-search") => docs_search, Symbol("data-docs-index") => docs_asset)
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

heap_mib(steps) = round(Int, sum(length(step.args[1]) * Int(step.args[2])
    for step in steps if step.name == "createHeaps"; init=0) / (1 << 20))

function resource_summary(root, manifest, steps)
    assets = Dict{String,JSON3.Object}()
    collect_assets!(assets, steps)
    download = filesize(joinpath(root, manifest))
    lines = 0
    archives = Dict{String,Int}()
    for (file, asset) in assets
        path = joinpath(root, file)
        if haskey(asset, :range)
            archive = get(asset.range, :archive, nothing)
            archive_bytes = archive === nothing ? nothing : get(archive, :download_size, nothing)
            if archive_bytes === nothing
                download += Int(asset.range.size)
            else
                archives[String(asset.range.url)] = Int(archive_bytes)
            end
        else
            download += filesize(path)
        end
        asset.encoding == "wgsl" || continue
        lines += if get(asset, :gzip, false)
            open(path) do io
                countlines(Bonito.GzipDecompressorStream(io))
            end
        else
            countlines(path)
        end
    end
    download += sum(values(archives); init=0)
    mib = 1 << 20
    size = if download >= 1024mib
        "$(round(download / 1e9; digits=2)) GB"
    elseif download >= mib
        "$(round(Int, download / mib)) MiB"
    else
        "$(ceil(Int, download / 1024)) KiB"
    end
    shader_lines = lines < 1000 ? string(lines) : "$(round(Int, lines / 1000))k"
    return "≈ $size first-run download · $shader_lines WGSL lines · $(heap_mib(steps)) MiB GPU heap"
end

function compiler_check(root, steps)
    # WebGPU exposes no feature flag for compiling compare-and-exchange.
    # Pick a small pipeline from the capture so replay can reuse it.
    candidates = NamedTuple[]
    for step in steps
        if step.name == "createPipeline"
            push!(candidates, (; step.name, step.args, shader=step.args[2]))
        elseif step.name == "createComputePipelines"
            for pipeline in only(step.args)
                push!(candidates, (; step.name, args=([pipeline],), shader=pipeline[3]))
            end
        end
    end
    sort!(candidates; by=entry -> filesize(joinpath(root, entry.shader.file)))
    for (; name, args, shader) in candidates
        source = open(joinpath(root, shader.file)) do io
            read(get(shader, :gzip, false) ? Bonito.GzipDecompressorStream(io) : io, String)
        end
        occursin("atomicCompareExchangeWeak(", source) && return (; name, args)
    end
    return nothing
end

function capture_files(root, id, compiler_checks; text=false)
    poster, manifest = id * ".png", id * ".json"
    for file in (id == "qwen" ? (manifest, "qwen-license.txt") : text ? (manifest,) : (poster, manifest))
        isfile(joinpath(root, file)) || error("Missing WebGPU capture file: $file")
    end
    preview = text ? "" : "$poster?v=" * first(bytes2hex(open(sha256, joinpath(root, poster))), 12)
    capture = JSON3.read(read(joinpath(root, manifest)))
    compiler_checks[manifest] = compiler_check(root, capture.steps)
    features = String[capture.features...]
    for spec in get(capture, :adapter_variants, ())
        filename = spec.file
        basename(filename) == filename || error("Invalid WebGPU graph variant path: $filename")
        variant = JSON3.read(read(joinpath(root, filename)))
        compiler_checks[filename] = compiler_check(root, variant.steps)
        if haskey(spec, :subgroup)
            get(variant.requirements, :subgroup, nothing) == spec.subgroup ||
                error("$filename must target $(spec.subgroup)-lane subgroups")
        end
        append!(features, String.(variant.features))
    end
    if id == "hikari" || startswith(id, "hikari-")
        camera = findfirst(step -> step.name == "camera", capture.steps)
        motion = camera === nothing ? nothing : get(capture.steps[camera].args, :motion, nothing)
        for (index, step) in enumerate(capture.steps)
            step.name == "frame" || continue
            dimension = motion !== nothing && motion.reset < index <= motion.last ?
                HIKARI_MOTION_RESOLUTION : HIKARI_RESOLUTION
            step.args.width == step.args.height == dimension ||
                error("$id frame $index must be $dimension × $dimension")
        end
    end
    resources = resource_summary(root, manifest, capture.steps)
    return (; poster=preview, manifest, resources, features=unique!(features))
end

function export_page(output; selected=nothing, docs_index=nothing, model_catalog=TEXT_MODELS)
    root = abspath(output)
    models = filter(model -> isfile(joinpath(root, model.id * ".json")), model_catalog)
    flux = isfile(joinpath(root, FLUX_EXAMPLE.id * ".json"))
    catalog = flux ? (DEMO_CATALOG..., models..., FLUX_EXAMPLE) : (DEMO_CATALOG..., models...)
    selected === nothing && (selected = map(d -> d.id, catalog))
    isempty(selected) && throw(ArgumentError("Select at least one demo"))
    all(id -> any(d -> d.id == id, catalog), selected) ||
        throw(ArgumentError("Unknown demo name"))
    executor_source = joinpath(root, "mantle-executor.js")
    isfile(executor_source) || error("Missing Mantle WebGPU executor")
    isdir(joinpath(root, "store")) || error("Missing WebGPU capture store")
    demos = NamedTuple[]
    compiler_checks = Dict{String,Any}()
    for demo in DEMO_CATALOG
        demo.id in selected || continue
        scenes = if demo.id == "hikari"
            [merge(s, capture_files(root, s.id, compiler_checks)) for s in HIKARI_SCENES
             if isfile(joinpath(root, s.id * ".json"))]
        else
            ()
        end
        push!(demos, (; demo..., capture_files(root, demo.id, compiler_checks)..., scenes, models=()))
    end
    text_models = [merge(model, capture_files(root, model.id, compiler_checks; text=true))
                   for model in models if model.id in selected]
    if !isempty(text_models)
        text = first(text_models)
        title = docs_index === nothing ? "Text generation" : "Documentation assistant"
        detail = docs_index === nothing ? text.detail : "Answers use passages from this documentation snapshot."
        push!(demos, merge(text, (; id="qwen", title, detail, image_input=false,
            scenes=(), models=text_models)))
    end
    if FLUX_EXAMPLE.id in selected
        files = capture_files(root, FLUX_EXAMPLE.id, compiler_checks)
        capture = JSON3.read(read(joinpath(root, files.manifest)))
        config = only(step.args for step in capture.steps if step.name == "fluxConfig")
        haskey(config, :weight_downloads) && error("Rebuild the FLUX capture with a browser-readable weight URL")
        resident_manifest = isfile(joinpath(root, "flux-klein-resident.json")) ? "flux-klein-resident.json" : ""
        if !isempty(resident_manifest)
            resident = JSON3.read(read(joinpath(root, resident_manifest)))
            compiler_checks[resident_manifest] = compiler_check(root, resident.steps)
            staged_heap = heap_mib(capture.steps)
            resident_heap = heap_mib(resident.steps)
            files = merge(files, (; resources=replace(files.resources, "$staged_heap MiB GPU heap" =>
                                              "$(staged_heap)–$resident_heap MiB GPU heap")))
        end
        push!(demos, (; FLUX_EXAMPLE..., files..., scenes=(), models=(), resident_manifest))
    end
    features = sort!(unique!([feature for demo in demos for asset in (demo, demo.scenes..., demo.models...)
                             for feature in asset.features]))
    # The player and executor must come from the same build, even if the
    # browser still has the preceding deployment's executor cached.
    digest = first(bytes2hex(open(sha256, executor_source)), 16)
    executor_file = joinpath(root, "mantle-executor-$digest.js")
    isfile(executor_file) || cp(executor_source, executor_file)
    Bonito.export_static(joinpath(root, "index.html"), page(demos, executor_file, features, compiler_checks; docs_index);
        asset_server=Bonito.AssetFolder(root, root))
    return root
end

end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 1 || error("Usage: julia --project=. DemoApp/web/page.jl CAPTURE_DIRECTORY")
    WebDemoPage.export_page(only(ARGS))
end
