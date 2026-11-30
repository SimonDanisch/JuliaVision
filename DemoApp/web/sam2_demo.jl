import DNNKernels, GPUFiltering, SAM2Runner

function sam2(c, device, export_dir)
    res = 512
    decoders = ["sam2_decoder"]
    while isfile(joinpath(export_dir, "sam2_decoder_$(length(decoders) + 1).json"))
        push!(decoders, "sam2_decoder_$(length(decoders) + 1)")
    end
    graphs = Dict(name => DNNKernels.loadgraph(joinpath(export_dir, name * ".json"))
                  for name in ("sam2_encoder", decoders...))
    weights = DNNKernels.readsafetensors(joinpath(export_dir, "weights.safetensors"))
    model = SAM2Runner.SAM2(graphs, weights; device, res, maxpoints=1)
    photo = sample_photo("fox", res)
    PNGFiles.save(joinpath(c.root, "sam2.png"), photo)
    host = permutedims(photo)
    image = KA.allocate(device, RGB{Float32}, size(host))
    tensor = KA.allocate(device, Float32, res, res, 3, 1)
    input!(c, device, image, host; xfirst=true)
    GPUFiltering.resizeplanar!(tensor, image)
    features = SAM2Runner.encode(model, tensor)

    dims = (; res)
    # Keep one encoder and one model weight cache. Each decoder gets the same
    # embedding and has exactly as many tokens as the visitor's prompt.
    plans = map(decoders) do name
        plan = DNNKernels.recordedplan(model.model, name; dims, clampattn=true)
        for (input, feature) in zip(plan.inputs[1:3], features)
            copyto!(input, feature)
        end
        quality = similar(plan.outputs[2], Float32)
        name, plan.inputs, quality
    end
    Mantle.waitidle(device)
    prompt_index = length(c.steps) + 1
    variants = Int[]
    push!(c.steps, (; name="prompt", args=(; res, points=length(plans), variants)))
    single = nothing
    for (points, (name, inputs, quality_buffer)) in enumerate(plans)
        push!(variants, length(c.steps))
        coordinates = repeat(reshape(Float32[0.53f0 * res, 0.50f0 * res], 2, 1, 1), 1, points, 1)
        labels = fill(Int32(1), points, 1)
        for (target, data, prompt) in ((inputs[4], coordinates, "coordinates"), (inputs[5], labels, "labels"))
            upload = upload_step!(c, device, target, data)
            upload["data"] = merge(upload["data"], (; prompt))
        end
        masks, scores = DNNKernels.call(model.model, name, inputs...; dims, clampattn=true)
        # Whole words keep a three-element score readback aligned.
        quality_buffer .= scores
        quality = Array(quality_buffer)
        push!(c.steps, (; name="scores", args=(; bytes_per_channel=sizeof(eltype(quality)))))
        logits = Array(masks)
        w, h, count, _ = size(logits)
        push!(c.steps, (; name="masks", args=(; width=w, height=h, count,
                                             bytes_per_channel=sizeof(eltype(logits)))))
        points == 1 && (single = view(logits, :, :, argmax(vec(quality)), 1))
    end
    push!(c.steps, (; name="repeat", args=(; start=prompt_index - 1, samples=0)))
    return single
end
