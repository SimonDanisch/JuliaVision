# FluxKleinRunner

Generate and edit images with FLUX.2-klein through Mantle.

```julia
using FluxKleinRunner

image = generate("A red fox in a snowy forest";
    variant="4B", precision=:int8, width=256, height=256)
```

`:int8` selects the lazy 4B artifacts. They contain the packed encoder and
denoiser matrices, the other weights, the VAE, tokenizer, and prepared graphs.
The WebGPU exporter uses the same shards. `:original` is the default and
uses the original checkpoint at its existing precision. That mode also
supports `quantize=true` to quantize the original weights when loading them.

Julia and the WebGPU demo download the same pinned INT8 archives from
[Hugging Face](https://huggingface.co/SimSimDanDan/flux2-klein-4b-int8-mantletoolbox).
Maintainers can generate and bind the artifact trees with
`tools/pack_fluxklein.jl`.
