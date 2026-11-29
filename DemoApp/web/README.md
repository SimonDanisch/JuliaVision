# JuliaVision WebGPU demos

The Bonito export runs Hikari, Neural LUT, Depth Anything V2, Open Image
Denoise, and UVDoc in the browser. Neural LUT, Depth Anything, and UVDoc take a
sample or a local image. Hikari renders a fixed scene and shows the result at
1, 10, and 20 samples per pixel. Stop cancels the active run and releases its GPU
buffers.

## Build and preview

Use the active Julia project with the JuliaVision runners, Hikari, Bonito,
ElectronCall, and WebGPU checkouts of Mantle and Lava. Mantle needs the
`record_call` and `max_heap_size` options to export the commands.

```sh
julia --project=. /path/to/JuliaVision/DemoApp/web/build.jl /tmp/juliavision-pages
python3 -m http.server --bind 127.0.0.1 --directory /tmp/juliavision-pages 8000
```

Open `http://127.0.0.1:8000/` in a WebGPU browser. To export a subset, append any
of `hikari neurallut depth oidn uvdoc` to the build command. Depth Anything requires
`shader-f16` and `subgroups` on the visitor's adapter.

Julia loads the usual artifacts and emits all WGSL on the build machine. The
browser creates pipelines for its own GPU and replays the captured commands.
The page needs no Julia server or Wasm. A runner with host decisions that depend
on GPU readbacks needs those decisions implemented in the browser before taking
variable inputs.

GitHub release artifact downloads lack the CORS headers needed for browser
fetches. The export stores the actual GPU upload bytes and WGSL as content-addressed
files, compressed where it reduces transfer size. The browser fetches them on
Start and reuses them through Cache Storage.

## Publish

The **WebGPU demo** workflow builds the Bonito page and deploys it through
GitHub Actions on pushes to `sd/webgpu-pages` and `main` that change the demo.
The workflow verifies and unpacks the GPU capture listed in `capture.sha256`.
Git tracks the exporter and page source. The model data, WGSL, and command
recordings are release assets.

Page changes are published by CI. To update the GPU captures, run the build
above on an adapter with the required features, then use a new archive name.
GitHub's hosted software adapter lacks the Float16 support used by Depth
Anything.

```sh
capture=juliavision-webgpu-capture-v2.tar.gz
tar -C /tmp/juliavision-pages --exclude='./index.html' --exclude='./bonito' \
  -czf "/tmp/$capture" .
gh release upload assets-v1 "/tmp/$capture" --repo SimonDanisch/JuliaVision
(cd /tmp && sha256sum "$capture") > DemoApp/web/capture.sha256
```

Push the updated checksum with the corresponding source changes to publish the
new captures.
