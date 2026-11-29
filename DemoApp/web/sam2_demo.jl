import DNNKernels, GPUFiltering, SAM2Runner

function sam2(c, device, export_dir)
    res, points = 512, 16
    graphs = Dict(name => DNNKernels.loadgraph(joinpath(export_dir, name * ".json"))
                  for name in ("sam2_encoder", "sam2_decoder"))
    weights = DNNKernels.readsafetensors(joinpath(export_dir, "weights.safetensors"))
    model = SAM2Runner.SAM2(graphs, weights; device, res, maxpoints=points)
    photo = sample_photo("fox", res)
    PNGFiles.save(joinpath(c.root, "sam2.png"), photo)
    host = permutedims(photo)
    image = KA.allocate(device, RGB{Float32}, size(host))
    tensor = KA.allocate(device, Float32, res, res, 3, 1)
    input!(c, device, image, host; xfirst=true)
    GPUFiltering.resizeplanar!(tensor, image)
    features = SAM2Runner.encode(model, tensor)

    # Compile the decoder recording once. The browser keeps the embedding and
    # replays the same decoder with the visitor's prompt bytes.
    pt, lb = SAM2Runner.prompt(model, [(0.53, 0.50)], [true])
    _, scores = SAM2Runner.decode(model, features, pt, lb)
    # Each score occupies a whole WebGPU copy word, so the browser can read
    # exactly the three scores even if the model's Float16 view is unaligned.
    quality_buffer = similar(scores, Float32)
    quality_buffer .= scores
    Mantle.waitidle(device)
    start = length(c.steps)
    width, height = size(host)
    push!(c.steps, (; name="prompt", args=(; res, points, width, height)))
    coordinates = zeros(Float32, 2, points, 1)
    coordinates[:, 1, 1] .= (0.53f0 * res, 0.50f0 * res)
    labels = fill(Int32(-1), points, 1)
    labels[1] = Int32(1)
    for (target, data, prompt) in ((pt, coordinates, "coordinates"), (lb, labels, "labels"))
        upload = upload_step!(c, device, target, data)
        upload["data"] = merge(upload["data"], (; prompt))
    end
    masks, scores = SAM2Runner.decode(model, features, pt, lb)
    quality_buffer .= scores
    quality = Array(quality_buffer)
    push!(c.steps, (; name="scores", args=(; bytes_per_channel=sizeof(eltype(quality)))))
    logits = Array(masks)
    w, h, count, _ = size(logits)
    push!(c.steps, (; name="masks", args=(; width=w, height=h, count,
                                         bytes_per_channel=sizeof(eltype(logits)))))
    push!(c.steps, (; name="repeat", args=(; start, samples=0)))
    return view(logits, :, :, argmax(vec(quality)), 1)
end
