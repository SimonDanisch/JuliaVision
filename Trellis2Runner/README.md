# Trellis2Runner

[TRELLIS.2](https://github.com/microsoft/TRELLIS.2) image to textured 3D on
Mantle. The pipeline uses DINOv3 conditioning, a dense flow over a 16³ latent decoded to 64³
occupancy, sparse shape and texture flows, two sparse decoders, then cumesh's
mesh post-processing (dual grid, hole filling, narrow-band remesh, simplify),
UV charting and a PBR texture bake. The `512` and `1024_cascade` variants.

`generate(p, rgba; noise, texture, decimation)` takes a `(4, W, H)` `UInt8`
picture and returns a mesh with one PBR material (base colour and
metallic-roughness). The stages are public too: `sparsestructure`, `shapeslat`,
`texslat`, `decode`, `remesh`, `fillholes`, `simplify`, `texturedmesh`.

## Model artifacts

`Trellis2()` downloads the graphs and weights it needs on first use. Use
`Trellis2(cascade = false)` for the 512 variant, which downloads only the
components it uses. The package tests exercise the sparse decoder on a small GPU fixture.
