# MantleToolbox WebGPU demos

The Bonito export runs the Hikari studio logo scene, Neural LUT, Depth Anything
V2, Open Image Denoise, UVDoc, and SAM 2.1 in the browser. The image demos show
the input before processing. All Hikari scenes render at 512 × 512. Drag to orbit,
right-drag or Shift-drag to pan, and scroll or pinch to zoom. Reset camera or
double-click to restore the studio view. Moving the camera restarts sampling.
Hikari displays the first sample while setting up OIDN. Once the view settles,
OIDN filters the four-sample frame and updates every ten more samples until Stop.
Each demo has one Start/Stop button. Starting another demo keeps the current
output visible and releases the previous demo's GPU allocations. Text and image
generation offer Generate for another prompt while that model is active.
Stopping and starting again creates a fresh session. The page shares one WebGPU device and Mantle's
bounded pipeline cache across runs. It displays separate indicators for
downloading files, compiling pipelines, and setting up the scene or model.

Start SAM 2.1, click the image, and choose among three mask proposals. Add up to
four points to refine the mask. Turn on Exclude or Shift-click for a negative
point. Undo removes the last point and Clear starts a fresh selection. All
prompts reuse the current image embedding.

The text generation card accepts one prompt and streams up to 128 generated
tokens within a 256-token context. Qwen3.5 0.8B uses Q4_K projections and a tied
Q6_K embedding and head. The optional Bonsai 2 27B export uses Prism's packed
PTQ1 weights. The model picker shows the download and GPU memory requirements
before Start.

The Hikari scene picker includes the Blackhole film's Schwarzschild medium.
The camera traces through a real GRMHD snapshot, including light bending and
Doppler shifts. The default camera stays outside the plasma volume.
The Breeze scene traces the BOMEX cloud field. The Maelstrom scene replays
frame 144 of a whirlpool simulation, including foam, bubbles, and spray.
Studio uses a single 512 MiB storage buffer when the adapter supports it.
This keeps the scene and materials the same and renders the glass sphere
correctly in Chrome on Apple GPUs.

## Build and preview

Use the active Julia project with the MantleToolbox runners, Hikari, Bonito,
ElectronCall, MeshIO, RayMakie, ImageFiltering, and WebGPU checkouts of Mantle
and Lava. Mantle needs the `record_call` and `max_heap_size` options to export
the commands. For Breeze and Maelstrom, use Hikari's `sd/webgpu-pages` branch
with support for `below_horizon=:horizon`.

```sh
julia --project=. /path/to/MantleToolbox.jl/DemoApp/web/build.jl /tmp/mantle-toolbox-pages
python3 -m http.server --bind 127.0.0.1 --directory /tmp/mantle-toolbox-pages 8000
```

Open `http://127.0.0.1:8000/` in a WebGPU browser. To export a subset, append any
of `hikari neurallut depth oidn uvdoc sam2` to the build command. Depth Anything
and SAM 2.1 require `shader-f16` and `subgroups` on the visitor's adapter.

To include the Hikari glTF presets, download `Lantern.glb` and `Avocado.glb` into
one directory and pass `--gltf-scenes DIR` before the output directory.
The capture puts each model under studio lighting and caps texture dimensions
at 1024 pixels for browser memory. [Lantern](https://github.com/KhronosGroup/glTF-Sample-Assets/tree/main/Models/Lantern) ·
[Avocado](https://github.com/KhronosGroup/glTF-Sample-Assets/tree/main/Models/Avocado)

To capture the black hole, install GRMHDSnapshots 0.2 in the capture project
and pass `--blackhole-film DIR --blackhole-snapshot FILE`. Use the
Blackhole project's `film` directory for `DIR` and its Illinois MAD snapshot
`torus.out0.05000.h5` for `FILE`. The capture uses the film's plasma and
Schwarzschild transport with a black background.

For Breeze, pass `--breeze-volume FILE` with RayDemo's
`Volumes/bomex_1024.nanovdb`. The capture preserves the original cloud density
and camera position.

For Maelstrom, pass `--maelstrom-frame DIR --maelstrom-chop FILE` with the
four NanoVDB fields and `ready.json` from one saved simulation frame. Use the
film project's `tools/chop.jl`. The capture traces frame 144’s original water
level set directly and bakes the film's ripple texture and seafloor. It
averages the whitewater fields to 5 cm voxels. It combines scattering
fields before capture. The portable export uses 384-pixel OIDN tiles. Adapters
that can bind a single 896 MiB storage buffer can use a full-frame OIDN pass.

The shared Hikari player denoises every accumulated sample when the export uses
one tile, and every ten samples when it uses overlapping tiles. The first Start
prepares one pipeline library for every available Hikari scene on the selected
adapter. Staying in Hikari retains the library across Stop and scene switches.
Each switch releases the old scene buffers and loads the new scene's data and
Mantle graph. Opening a different demo releases the Hikari library.

To include Qwen, pass `--qwen-checkpoint DIR` with the checkpoint, its
safetensors index, `config.json`, `tokenizer.json`, and `LICENSE` from
[Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17).
The build quantizes the weights on the native Mantle device and records the
portable decode plan and browser assets.

Select `bonsai` to build Bonsai 2 27B, or pass `--bonsai` to include it in the
full export. The exporter loads BonsaiRunner's checkpoint artifacts and emits the
Mantle decode plan for the build adapter's subgroup width. SAM 2, Qwen, and
Bonsai record this width in their manifests. The page selects an
`adapter_variants` entry by subgroup width or device limits. The same stored
weights can serve both widths. Bonsai also needs 512-invocation workgroups and enough
memory for the 7 GiB heap. The browser fetches checksum-verified byte ranges
from Prism's pinned GGUF and can cache them for later runs.

All demos use `compile_runner` to run a Julia workload on a recording WebGPU
device. Call the runner with that device and let it resolve its own artifacts.
The exporter writes the WGSL and GPU upload manifest. Uploads that match
bytes in a hosted checkpoint can reference those ranges directly, as Bonsai
does. The exporter can also pack derived upload bytes for the same range
loader. The browser verifies the checksum and caches the result on first use.

FLUX.2-klein 4B takes a text prompt and generates a 256 × 256 image in four
steps. The browser replays the Mantle text encoder, denoiser, and VAE and uses
the same noise seed for each prompt. The export needs a Chromium WebGPU adapter
with Float16 shaders and 1.5 GiB storage bindings. FLUX tries a 9 GiB layout
that keeps all three models on the GPU between prompts. If that allocation
fails, FLUX uses a 6 GiB layout that loads the models in sequence. Both use the
same weights and precision. The packed weight files stay outside the Git
repository and Pages archive.

The build selects the same lazy 4B INT8 artifacts as
`FluxKleinRunner.generate(prompt; precision=:int8)`. Those artifacts include
the graphs, tokenizer, VAE, and packed encoder and denoiser matrices.

```sh
julia --project=. DemoApp/web/build.jl /tmp/mantle-toolbox-pages flux-klein
```

The exporter uses the archive URLs in `FluxKleinRunner/Artifacts.toml`. When
you click Start, the browser streams the archives into local storage, verifies
the weight ranges it uses, and reuses the unpacked files on later runs. Allow
about 7.6 GB of browser storage. A locally bound checkpoint with empty download
entries uses its installed files directly and needs a preview server with
HTTP byte ranges.

## Live GLB uploads

The live viewer accepts self-contained glTF 2.0 binary files up to 32 MiB. It
sends the file to the Julia session, imports the mesh and its materials with
MeshIO and RayMakie, and traces it with WebGPU in the browser. Choose **Stop**
to release the scene and open another file. The static Pages demo uses
prebuilt scene captures.

```julia
include("DemoApp/web/live_gltf.jl")
LiveGLTF.app()
```

In a Bonito session, return the app as the result. To open it from a Julia REPL,
serve it with `Bonito.Server(LiveGLTF.app(), "127.0.0.1", 8080)`.

SAM 2.1 uses the Tiny checkpoint at 512 pixels. Export it from the MantleToolbox
checkout, then supply the graph directory to the capture build.

```sh
curl -fL https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt \
  -o /tmp/sam2.1_hiera_tiny.pt
uv run tools/export_sam2.py --size tiny --resolution 512 --exact-points 4 --image-predictor \
  --checkpoint /tmp/sam2.1_hiera_tiny.pt --out /tmp/sam2-tiny-web
julia --project=. /path/to/MantleToolbox.jl/DemoApp/web/build.jl \
  --sam2-export /tmp/sam2-tiny-web /tmp/mantle-toolbox-pages
```

Julia loads the usual artifacts and emits all WGSL on the build machine. The
browser creates pipelines for its GPU and prepares the exported Mantle plans.
The page calls those plans through Mantle's WebGPU executor, which also accepts
calls from Wasm. A runner with host decisions that depend on GPU readbacks needs
those decisions implemented in the browser before taking variable inputs.

GitHub release artifact downloads lack the CORS headers needed for browser
fetches. The export stores the actual GPU upload bytes and WGSL as content-addressed
files, compressed where it reduces transfer size. The browser fetches them on
Start and reuses them through Cache Storage.

## Publish

The **WebGPU demo** workflow builds the Bonito page and deploys it through
GitHub Actions on pushes to `sd/webgpu-pages` and `main` that change the demo.
The workflow verifies and unpacks the GPU captures listed in `capture.sha256`
in order. A model-only archive can extend an existing site capture.
Git tracks the exporter and page source. The model data, WGSL, and command
recordings are release assets.

Page changes are published by CI. To update the GPU captures, run the build
above on an adapter with the required features, then use a new archive name.
GitHub's hosted software adapter lacks the Float16 support used by Depth
Anything.

```sh
capture=juliavision-webgpu-capture-v3.tar.gz
tar -C /tmp/mantle-toolbox-pages --exclude='./index.html' --exclude='./bonito' \
  -czf "/tmp/$capture" .
gh release upload assets-v1 "/tmp/$capture" --repo SimonDanisch/MantleToolbox.jl
(cd /tmp && sha256sum "$capture") > DemoApp/web/capture.sha256
```

Push the updated checksum with the corresponding source changes to publish the
new captures.
