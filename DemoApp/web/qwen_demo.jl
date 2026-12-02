include("../../tools/small_llm/qwen35.jl")
import DNNKernels

const QWEN_CONTEXT = 256
const QWEN_MEMORY = 640 << 20

function qwen_web_weights(native, device)
    Q = Qwen35Experiment
    D = DNNKernels
    model = Q.Model(device, native.config, Dict{String,Any}(), Any[], native.quantize)
    upload(buffer) = begin
        resident = Mantle.Buffer(device, Array(buffer))
        push!(model.owned, resident)
        resident
    end
    try
        # Put the large projection planes in the heaps first. Reuse them for
        # the tied embedding, which otherwise needs a gigabyte in Float32.
        head = native.weights["lm_head"]
        quantized = D.Q6KMatrix(map(upload, D.kqarrays(head))..., head.m, head.k)
        model.weights["lm_head"] = model.weights["embed_tokens.weight"] = quantized
        for name in sort!(collect(keys(native.weights)))
            haskey(model.weights, name) && continue
            weight = native.weights[name]
            model.weights[name] = if weight isa D.Q4KMatrix
                D.Q4KMatrix(upload(weight.q), weight.m, weight.k)
            elseif weight isa Q.DenseWeight
                Q.DenseWeight(upload(weight.data), weight.m, weight.k)
            else
                upload(weight)
            end
        end
        return model
    catch
        close(model)
        rethrow()
    end
end

function capture_qwen(root, checkpoint; weights_url=nothing, filename="qwen.json", browser_session=nothing)
    Q = Qwen35Experiment
    # The source checkpoint is read and quantized at build time.
    native = Q.loadmodel(checkpoint; quantize=:q4k, device=Mantle.Device())
    try
        compile_runner(root, filename; memory=QWEN_MEMORY, weights_url, browser_session,
                       match_subgroup=true) do capture, device
            model = qwen_web_weights(native, device)
            close(native)
            try
                Mantle.flush!(device)
                session_start = length(capture.steps) + 1
                session = Q.session(model; capacity=QWEN_CONTEXT)
                try
                    Mantle.flush!(device)
                    reset = prompt_reset_steps(capture, session_start)
                    mark = length(capture.steps) + 1
                    push!(capture.steps, (; name="text", args=nothing))
                    start = length(capture.steps)
                    upload_step!(capture, device, Mantle.storage(session.token), Int32[32])
                    Mantle.run!(session.plan)
                    token = only(Array(session.best))
                    @assert 0 <= token < model.config.vocab_size
                    @assert last(capture.steps).name == "readBuffer"
                    capture.steps[mark] = (; name="text", args=(;
                        start, reset, last=length(capture.steps), context=QWEN_CONTEXT,
                        eos=Int(model.config.eos_token_id),
                        tokenizer=asset(capture, read(joinpath(checkpoint, "tokenizer.json")), "json")))
                    cp(joinpath(checkpoint, "LICENSE"), joinpath(root, "qwen-license.txt"); force=true)
                    return nothing
                finally
                    close(session)
                end
            finally
                close(model)
            end
        end
    finally
        close(native)
    end
end
