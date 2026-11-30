import BonsaiRunner, DNNKernels

function bonsai_ranges(file, url, upload_chunk)
    ranges = Dict{String,NamedTuple}()
    for tensor in values(file.tensors)
        tensor.typeid in (DNNKernels.GGML_TYPE_PTQ1_0, DNNKernels.GGML_TYPE_BF16) || continue
        bytes = DNNKernels.ggufbytes(file, tensor)
        offset = Int(file.data_offset + tensor.offset)
        for start in 0:upload_chunk:length(bytes)-1
            size = min(upload_chunk, length(bytes) - start)
            digest = bytes2hex(sha256(view(bytes, start+1:start+size)))
            ranges[digest * ".bin"] = (; url, start=offset + start, size)
        end
    end
    return ranges
end

function export_bonsai(root)
    source = "https://huggingface.co/prism-ml/Ternary-Bonsai-2-27B-gguf/resolve/839bd57023c1558945afea70a74fa83c054f35f9/Ternary-Bonsai-2-27B-PTQ1_0.gguf"
    checkpoint = DNNKernels.readgguf(BonsaiRunner.checkpointpath())
    extension = Base.get_extension(Mantle, :MantleWebGPUExt)
    capture = Capture(root; weight_ranges=bonsai_ranges(checkpoint, source, extension.UPLOAD_CHUNK))
    context = 256
    # One gated delta workgroup processes a complete 128-column head.
    group = 128 * DNNKernels.GDN_LANES
    device = Mantle.webgpudevice(; memory=7<<30, record_call=capture)
    try
        model = BonsaiRunner.Bonsai2(checkpoint.path; device, context)
        try
            session = BonsaiRunner.session(model)
            try
                Mantle.flush!(device)
                mark = length(capture.steps) + 1
                push!(capture.steps, (; name="text", args=nothing))
                start = length(capture.steps)
                prompt_token = only(BonsaiRunner.encode(model.tokenizer, "Hello"))
                upload_step!(capture, device, Mantle.storage(session.tokenref), Int32[prompt_token])
                position = length(capture.steps)
                upload_step!(capture, device, Mantle.storage(session.positionref), Int32[0])
                Mantle.run!(session.plan)
                token = only(Array(session.best))
                @assert 0 <= token < length(model.tokenizer.tokentostr)
                @assert last(capture.steps).name == "readBuffer"
                metadata = checkpoint.metadata
                tokenizer = (;
                    model=(; vocab=model.tokenizer.strtotoken, merges=metadata["tokenizer.ggml.merges"]),
                    added_tokens=[(; content, id, special=true) for (content, id) in model.tokenizer.special],
                    normalize=false)
                capture.steps[mark] = (; name="text", args=(;
                    start, position, last=length(capture.steps), context, eos=model.tokenizer.eos,
                    tokenizer=asset(capture, codeunits(JSON3.write(tokenizer)), "json")))
                requirements = (; maxComputeInvocationsPerWorkgroup=group, maxComputeWorkgroupSizeX=group)
                save_capture(capture, device, "bonsai.json"; requirements=(;
                    limits=requirements, subgroup=Int(model.caps.subgroup)))
                @info "Captured Bonsai text generation" token steps=length(capture.steps)
            finally
                close(session)
            end
        finally
            close(model)
        end
    finally
        Mantle.retire!(device)
    end
end
