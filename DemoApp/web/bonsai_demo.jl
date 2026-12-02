import BonsaiRunner, DNNKernels

function bonsai_ranges(file, url, upload_chunk)
    ranges = Dict{String,NamedTuple}()
    for tensor in values(file.tensors)
        tensor.typeid in (DNNKernels.GGML_TYPE_PTQ1_0, DNNKernels.GGML_TYPE_BF16) || continue
        bytes = DNNKernels.ggufbytes(file, tensor)
        index_byte_ranges!(ranges, bytes, url, Int(file.data_offset + tensor.offset), upload_chunk)
    end
    return ranges
end

function export_bonsai(root; weights_url=nothing, filename="bonsai.json", browser_session=nothing)
    checkpoint = DNNKernels.readgguf(BonsaiRunner.checkpointpath())
    extension = Base.get_extension(Mantle, :MantleWebGPUExt)
    weight_ranges = bonsai_ranges(checkpoint, BonsaiRunner.CHECKPOINT_URL, extension.UPLOAD_CHUNK)
    context = 256
    # One gated delta workgroup processes a complete 128-column head.
    group = 128 * DNNKernels.GDN_LANES
    compile_runner(root, filename; memory=7<<30, max_heap_size=2<<30, portable_compute=false,
                   weight_ranges, weights_url, browser_session, match_subgroup=true) do capture, device
        model = BonsaiRunner.Bonsai2(checkpoint.path; device, context)
        try
            Mantle.flush!(device)
            session_start = length(capture.steps) + 1
            session = BonsaiRunner.session(model)
            try
                Mantle.flush!(device)
                reset = prompt_reset_steps(capture, session_start)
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
                    start, position, reset, last=length(capture.steps), context, eos=model.tokenizer.eos,
                    tokenizer=asset(capture, codeunits(JSON3.write(tokenizer)), "json")))
                requirements = (; maxComputeInvocationsPerWorkgroup=group, maxComputeWorkgroupSizeX=group)
                return (; limits=requirements)
            finally
                close(session)
            end
        finally
            close(model)
        end
    end
end
