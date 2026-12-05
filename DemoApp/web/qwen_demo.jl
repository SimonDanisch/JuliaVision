include("../../tools/small_llm/qwen35.jl")
include("../../tools/small_llm/qwen_text.jl")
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

function qwen_system_prefix(model, checkpoint, system_prompt, context)
    Q = Qwen35Experiment
    tokenizer = QwenText.Tokenizer(checkpoint)
    ids = QwenText.encode(tokenizer, "<|im_start|>system\n" * strip(system_prompt) * "<|im_end|>\n")
    length(ids) < context || throw(ArgumentError("The fixed system prompt exceeds the session capacity"))
    # Use the same tied packed embedding for prefill and for WebGPU decode.
    model.weights["embed_tokens.weight"] = model.weights["lm_head"]
    session = Q.session(model; capacity=context, kv_type=Float16, attention=:flash)
    try
        seconds = @elapsed begin
            Q.prefill!(session, ids; chunk=128)
            Mantle.waitidle(model.device)
        end
        @info "Prefilled Qwen system prompt" tokens=length(ids) seconds
        return (;
            tokens=length(ids),
            kv=Dict(layer => map(Array, pair) for (layer, pair) in session.kv),
            recurrent=Dict(layer => map(Array, pair) for (layer, pair) in session.recurrent),
        )
    finally
        close(session)
    end
end

function install_qwen_prefix!(capture, device, session, prefix)
    for layer in sort!(collect(keys(prefix.kv)))
        for (buffer, contents) in zip(session.kv[layer], prefix.kv[layer])
            copyto!(buffer, contents)
        end
    end
    # Suffix tokens overwrite their KV rows. Only the recurrent state is reset
    # between questions, using a GPU copy from its saved state.
    backups = [(buffer, Mantle.Buffer(device, contents))
               for layer in sort!(collect(keys(prefix.recurrent)))
               for (buffer, contents) in zip(session.recurrent[layer], prefix.recurrent[layer])]
    append!(session.owned, last.(backups))
    Mantle.flush!(device)
    reset_start = length(capture.steps) + 1
    for (buffer, backup) in backups
        copyto!(Mantle.storage(buffer), Mantle.storage(backup))
    end
    Mantle.update!(session.posref, Int32(prefix.tokens))
    Mantle.flush!(device)
    return prompt_reset_steps(capture, reset_start)
end

function capture_qwen_step!(capture, device, session, plan, input, tokens, position)
    Mantle.update!(session.posref, Int32(position))
    Mantle.flush!(device)
    start = length(capture.steps)
    upload_step!(capture, device, input, tokens)
    Mantle.run!(plan)
    token = only(Array(session.best))
    @assert 0 <= token < session.model.config.vocab_size
    @assert last(capture.steps).name == "readBuffer"
    steps = splice!(capture.steps, start+1:length(capture.steps))
    # A plan can re-record or patch its packed arguments on its first run.
    # Replay must do that setup once, before the prompt loop starts.
    setup = ("createBuffer", "destroyBuffer", "writeBuffer", "record", "forget",
             "createPipeline", "createComputePipelines")
    append!(capture.steps, filter(step -> step.name in setup, steps))
    return filter(step -> !(step.name in setup), steps)
end

function append_qwen_step!(capture, steps)
    start = length(capture.steps)
    append!(capture.steps, steps)
    return (; start, last=length(capture.steps))
end

function capture_qwen(root, checkpoint; weights_url=nothing, filename="qwen.json",
                      browser_session=nothing, context=QWEN_CONTEXT, memory=QWEN_MEMORY,
                      max_heap_size=128<<20, system_prompt=nothing)
    Q = Qwen35Experiment
    # The source checkpoint is read and quantized at build time.
    native = Q.loadmodel(checkpoint; quantize=:q4k, device=Mantle.Device())
    try
        prefix = isnothing(system_prompt) ? nothing : qwen_system_prefix(native, checkpoint, system_prompt, context)
        compile_runner(root, filename; memory, max_heap_size, weights_url, browser_session,
                       match_subgroup=true) do capture, device
            model = qwen_web_weights(native, device)
            close(native)
            try
                Mantle.flush!(device)
                session_start = length(capture.steps) + 1
                session = isnothing(prefix) ? Q.session(model; capacity=context, record=false) :
                    Q.session(model; capacity=context, kv_type=Float16, attention=:flash, record=false)
                try
                    Mantle.flush!(device)
                    reset = isnothing(prefix) ? prompt_reset_steps(capture, session_start) :
                        install_qwen_prefix!(capture, device, session, prefix)
                    prefix_tokens = isnothing(prefix) ? 0 : prefix.tokens
                    # Wide plans can ingest a partial tile. Small tails use
                    # exact plans to avoid padding the matrix products.
                    widths = filter(n -> n < context - prefix_tokens, ((128:-16:32)..., (16:-1:2)...))
                    supports_padding = Mantle.caps(device).subgroup in (32, 64, 128)
                    padded(n) = n >= 32 && supports_padding
                    for n in widths
                        session.prefills[n] = Q.record_prefill(session, n; record=false, padded=padded(n))
                    end
                    # The plans can grow a shared scratch allocation. Record
                    # addresses after all the plans have been placed.
                    Mantle.record!(session.plan)
                    for n in widths
                        Mantle.record!(session.prefills[n].plan)
                    end
                    Mantle.flush!(device)
                    decode = capture_qwen_step!(capture, device, session, session.plan,
                                               Mantle.storage(session.token), Int32[32], prefix_tokens)
                    batches = map(widths) do n
                        exec = session.prefills[n]
                        input = fill(Int32(32), n)
                        padded(n) && push!(input, Int32(n))
                        return capture_qwen_step!(capture, device, session, exec.plan,
                                                  Mantle.storage(exec.tokens), input, prefix_tokens)
                    end
                    mark = length(capture.steps) + 1
                    push!(capture.steps, (; name="text", args=nothing))
                    step = append_qwen_step!(capture, decode)
                    prefill = map(widths, batches) do n, batch
                        (; tokens=n, padded=padded(n), append_qwen_step!(capture, batch)...)
                    end
                    capture.steps[mark] = (; name="text", args=(;
                        step..., reset, prefill, context, prefix_tokens,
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
