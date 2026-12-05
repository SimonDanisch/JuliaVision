"""
Lowering an ATen graph into a Mantle graph.

The exported graph is at torch's granularity: one op per `aten::` call, tensors
with shapes, views declared as buffers naming their parent. A Mantle graph is at
KERNEL granularity: one pass per dependent stage, a dispatch per launch, and
every byte a resource the placer owns. This file is the lowering between them,
and it is why this package has no allocator of its own.

Nothing here executes. `emitgraph` walks the ops declaring what each one will do,
`Plan` then runs all seven of Mantle's phases — `Dag`, `Schedule`, `Liveness`,
`Place`, `Aliasing`, `Barriers`, `Pipelines` — and `run!` walks or replays the
result. An op's body says `dispatch!(p, kernel, args, ndrange)` rather than
launching a kernel itself, which is the whole of what the 88 `emitop!` methods
are.

Three things follow from declaring rather than allocating:

  * the intermediates are laid out by `Liveness`/`Place`/`Aliasing`, which see
    the whole graph before a single byte is touched.
  * op-internal scratch appears in no ATen graph (the export is at torch
    granularity and a transposed copy of `q` is our kernel's business, not the
    model's), so lowering is where it becomes a declaration: a transient like
    any other, aliased against the rest of the graph and not only within its op.
  * a declared view is a `Mantle.ResourceView`, the descriptor of parent, offset
    and strides, and not a Julia wrapper something has to walk back down to
    recover them from.
"""

"""
What an op declares into, and what it declares against.

`res` maps an ATen buffer id to its Mantle resource — a `Transient.Buffer` for an
intermediate, a `Buffer` for anything that outlives the plan, a plain value for a
host scalar. A multi-output op's results are keyed `"\$(id)#\$(i)"`, since the
graph gives the op one output id and the tuple elements need one resource each.
"""
struct EmitCtx{G,D}
    aten::Graph
    g::G                            # the Mantle graph being built
    dev::D
    dims::NamedTuple
    res::Dict{String,Any}
    esc::Set{String}
    # Which op is emitting, so `dest` can answer without being passed the op.
    outid::Base.RefValue{String}
    # Every `Mantle.Buffer` `make` allocated here, so `freeowned!` can give them
    # back. A transient belongs to the plan and `Mantle.free!(plan)` returns it;
    # an OWNED buffer belongs to nobody, and `Mantle.free!(::Buffer)` is
    # "explicit, and still never called for you: skipping it is a leak the pool
    # can report" — one escaping buffer per emit. Recorded rather than recovered
    # by scanning `res` for the type: `res` also holds the caller's resident
    # weights and host scalars, and
    # the emit knows what it allocated.
    owned::Vector{Any}
    # Destinations declared WIDER than the buffer they stand for: the packed
    # int8 GEMM runs at a padded column count, and columns `1..N` of an
    # `Mm x NP` buffer are its first `Mm*N` elements, so the op's result is a
    # dense view of one of these rather than a copy out of it. Keyed by the
    # buffer id, filled by `declare!`, read by `gemm!` — which needs the padded
    # extent, while everything downstream reads `res` and sees the real one.
    padded::Dict{String,Any}
    activations::ActivationPrep{G}
end

# Preserve the constructor used by kernel tests and handwritten declarations.
EmitCtx(aten,g,dev,dims,res,esc,outid,owned,padded) =
    EmitCtx(aten,g,dev,dims,res,esc,outid,owned,padded,ActivationPrep(g;enabled=false))

const SHARE_ACTIVATIONS = Ref(true)
const FUSE_ACTIVATION_Q8 = Ref(true)

# Host scalar attributes are commonly decoded as Float64, while some GPU
# targets (Metal in particular) have no Float64 instructions.  Lower only those
# literal values that become kernel constants; buffers keep their declared
# dtype and still fail clearly if a graph genuinely asks for a Float64 tensor.
kernelnumber(ctx::EmitCtx, x::Float64) =
    KI.supports_float64(ctx.dev) ? x : Float32(x)
kernelnumber(::EmitCtx, x) = x

kernelcallable(ctx::EmitCtx, f::Base.Fix1) =
    Base.Fix1(f.f, kernelnumber(ctx, f.x))
kernelcallable(ctx::EmitCtx, f::Base.Fix2) =
    Base.Fix2(f.f, kernelnumber(ctx, f.x))
kernelcallable(::EmitCtx, f) = f
kernelcallable(ctx::EmitCtx, r::Rounded{T}) where {T} =
    Rounded(T, kernelcallable(ctx, r.f))
kernelcallable(ctx::EmitCtx, k::Konst) = Konst(kernelnumber(ctx, k.v))
kernelcallable(ctx::EmitCtx, xs::Tuple) = map(x -> kernelcallable(ctx, x), xs)
kernelcallable(ctx::EmitCtx, f::FusedOp) =
    FusedOp(kernelcallable(ctx, f.funcs), kernelcallable(ctx, f.args))

"""
    emitgraph(dev, aten, weights, dims; keepall = false, skip = (), noise = RandomNoise())

Declare `aten` into a fresh Mantle graph. Runs nothing.

`keepall` gives EVERY buffer storage of its own instead of a transient the placer
may alias, which is what layer-by-layer verification needs: an intermediate's
value after the whole plan has run is not its value at its own op unless nothing
else was allowed to reuse those bytes. It costs the sum of every buffer rather
than the placer's peak (5.68 GiB against ~1 for SAM 2's encoder at 1024x1024),
so it is for `verifygraph` and not for running a model.

`skip` names ops NOT to emit, for the same caller: `verifygraph` pins a buffer
whose predicate flipped to the reference value and re-runs, so the layers
downstream are still checked strictly instead of drowning in the consequence. A
skipped op's output buffer still exists — `declare!` made it — and the caller
writes it before the run.
"""
function emitgraph(dev, aten::Graph, weights::AbstractDict, dims::NamedTuple;
                   keepall::Bool = false, skip = (), noise::NoiseSource = RandomNoise(),
                   before = nothing, after = nothing)
    g = M.Graph(dev)
    live = consumedids(aten; all = keepall)
    # Standalone, the graph's inputs and outputs are its own persistent buffers:
    # the caller copies into the one and reads the other after the run.
    esc = keepall ? live : union!(escaping(aten), externals(aten))
    emitctx = emitinto!(g, aten, weights, dims, live, esc, Dict{String,Any}();
                        skip, noise, before, after)
    return g, emitctx
end

"""
    emitgraph!(g, aten, weights, dims; inputs, outputs = Dict(), noise) -> Dict{String,Any}
    emitgraph!(g, model, name; dims, inputs, outputs = Dict(), noise) -> Dict{String,Any}

Declare `aten` INTO the caller's graph `g`, wired by resource. Runs nothing.

Every graph input is one of the caller's resources, `inputs[id]`: a `Buffer`, a
transient of `g`, or a view of either, of exactly the declared shape and element
type (there is no copy in between to convert). An output is written into
`outputs[id]` when the caller names one, and is otherwise a transient of `g`,
which the caller's own passes declared after this read like any other. The
result maps every output id to the resource that holds it.

`inputs` may also bind an operation's intermediate result. For a multi-output
operation, bind its producer id to a tuple of resources (and `nothing` for
unused results); its ordinary `getitem` views then name those resources without
copies. Shape and type checks apply to every tuple element before it is bound.

This is what lets one call be one graph: several modules, the caller's passes
between them and the loop around them are declared into `g`, and Mantle
schedules, places and partitions the whole of it. Nothing escapes a composed
module, so nothing it declares is persistent except what the caller bound.
"""
function emitgraph!(g::M.Graph, aten::Graph, weights::AbstractDict, dims::NamedTuple;
                    inputs::AbstractDict, outputs::AbstractDict = Dict{String,Any}(),
                    noise::NoiseSource = RandomNoise())
    unbound = [id for id in aten.inputs if !haskey(inputs, id)]
    isempty(unbound) || throw(ArgumentError(
        "emitgraph!: $(aten.name) has inputs $(join(unbound, ", ")) that the caller " *
        "did not bind. A composed module reads the caller's resources; give each " *
        "one in `inputs`."))
    for id in keys(outputs)
        id in aten.outputs || throw(ArgumentError(
            "emitgraph!: `$id` is not an output of $(aten.name) " *
            "(outputs: $(join(aten.outputs, ", ")))."))
    end
    bound = Dict{String,Any}()
    merge!(bound, inputs)
    # A bound output that the graph declares as a VIEW is not written by an op of
    # its own; it is copied into the caller's resource after the ops instead.
    for (id, r) in outputs
        aten.buffers[id].kind === :view || (bound[id] = r)
    end
    live = consumedids(aten)
    emitctx = emitinto!(g, aten, residentweights(g.dev, aten, weights), dims, live,
                        Set{String}(), bound; noise)
    result = Dict{String,Any}()
    for id in aten.outputs
        src = operand(emitctx, id)
        dst = get(outputs, id, nothing)
        if dst === nothing || dst === src
            result[id] = src
        else
            copyinto!(emitctx, dst, src)
            result[id] = dst
        end
    end
    return result
end

"""A pass copying `src` into the caller's `dst`, element for element in its own
type: the one place a composed module's result is not written where it lives."""
function copyinto!(emitctx::EmitCtx, dst, src)
    size(dst) == size(src) || throw(ArgumentError(
        "emitgraph!: an output of $(emitctx.aten.name) is $(size(src)) and the caller " *
        "bound a $(size(dst)) resource."))
    od = size(dst)
    ewdispatch!(emitctx, dst, od, (src,), (bcstrides(od, od),), identity;
                name = "$(emitctx.aten.name).out")
    return dst
end

"""The ids the caller writes: a standalone graph's persistent inputs."""
externals(aten::Graph) = Set{String}(id for (id, b) in aten.buffers if b.kind === :external)

"""
    emitinto!(g, aten, weights, dims, live, esc, bound; skip, noise, before, after) -> EmitCtx

The one emit both [`emitgraph`](@ref) and [`emitgraph!`](@ref) are: `live` is what
gets storage, `esc` what must be persistent, and `bound` the ids whose resource
the caller already has.
"""
function emitinto!(g, aten::Graph, weights::AbstractDict, dims::NamedTuple,
                   live::Set{String}, esc::Set{String}, bound::AbstractDict;
                   skip = (), noise::NoiseSource = RandomNoise(),
                   before = nothing, after = nothing)
    dev = g.dev
    emitctx = EmitCtx(aten, g, dev, dims, Dict{String,Any}(), esc, Ref(""), Any[],
                      Dict{String,Any}())
    # Graph-owned values are SSA: no op rewrites one. A caller-bound result can
    # alias an input or hold several versions of in-place state, so every write
    # to bound storage drops the representations prepared from it (below).
    emitctx.activations.enabled = SHARE_ACTIVATIONS[]
    shapes = resultshapes(aten)
    gateups = Dict{String,Op}()
    if Q8GATEUP[] && !Q8SINGLE[] && before === nothing && after === nothing
        for i in 1:(length(aten.ops) - 1)
            mm, sw = aten.ops[i], aten.ops[i + 1]
            (mm.out in skip || sw.out in skip) && continue
            q8gateupmatch(aten, mm, sw, weights, dims, esc, bound) || continue
            gateups[mm.id] = sw
        end
    end
    folded = Set(sw.id for sw in values(gateups))
    live = setdiff(live, Set(mm.out for mm in aten.ops if haskey(gateups, mm.id)))
    # Which op makes each buffer, so `declare!` can ask what is about to be
    # emitted into one. Built once here rather than scanned per buffer.
    producers = Dict{String,Op}(op.out => op for op in aten.ops)
    # A REFUSAL must not leak what it had already allocated. `declare!` gives
    # every escaping buffer storage before the first op is emitted, so an op
    # without an `emitop!` -- the refusal this path exists to give -- throws with
    # the whole graph's owned buffers already allocated and no context in the
    # caller's hands to free them from. Rethrown unchanged: the error is the
    # answer, and only the cleanup is added.
    try
        for id in aten.order
            r = get(bound, id, nothing)
            r === nothing ? declare!(emitctx, aten.buffers[id], weights, live, shapes, producers) :
                            bind!(emitctx, aten.buffers[id], r, shapes)
        end
        # A runner's own work, in this graph rather than beside it. Before the
        # ops, because a pass that fills an input has to be declared before the
        # ops that read it -- Mantle derives the ordering from the declaration,
        # and a pass declared after its reader is a race it would order the wrong
        # way round. See [`recordedplan`](@ref) for what this is for.
        before === nothing || before(emitctx)
        for op in aten.ops
            op.out in skip && continue
            op.id in folded && continue
            # Reuse only across a consecutive run of pure matrix products.
            # Every other op is conservatively a version boundary, including
            # cache updates, aliases and unknown/custom operations.
            op.aten in ("mm.default","addmm.default") || invalidate_q8!(emitctx.activations)
            prepared = collect(keys(emitctx.activations.entries))
            emitctx.outid[] = op.out
            if emit_mapped_activation!(emitctx,op,weights)
                # The scalar producer and its Q8 representation are one pass.
            elseif haskey(gateups, op.id)
                emitq8gateup!(emitctx, op, gateups[op.id])
            elseif op.aten in NOISEOPS
                # ZeroNoise is a deterministic fill. RandomNoise gets a small
                # persistent device state whose advance dispatch is part of the
                # recorded plan, so replay draws again instead of freezing the
                # host values captured on the first run.
                noise isa ZeroNoise ? emitfill!(emitctx, op, 0) :
                    emitnoise!(emitctx, op, noise)
            else
                emitop!(emitctx, op, op.tag)
            end
            invalidate_bound_q8!(emitctx, op, bound, prepared)
        end
    catch
        freeowned!(emitctx)
        rethrow()
    end
    # An OUTPUT that is a view is resolved by nobody else.
    #
    # A view is materialised on demand, by the op that reads it -- and the
    # caller's read is not an op. SAM 2's decoder returns `slice_2` and
    # `slice_3`, two windows onto the mask stack that nothing inside the graph
    # touches, so `planfor` looked them up in `res` and got a `KeyError`.
    # Resolved here, a shape-only output view costs a descriptor and a
    # materialised one gets its fill pass like any other.
    try
        for id in aten.outputs
            operand(emitctx, id)
        end
        # …and after the ops, which is where a pass that READS an output goes,
        # for the mirror-image reason. It runs after the output views above are
        # resolved, so `resource` answers for an output that is one.
        after === nothing || after(emitctx)
    catch
        freeowned!(emitctx)
        rethrow()
    end
    return emitctx
end

# An op that writes caller storage may overwrite a prepared activation's source.
# Only representations prepared before the op are stale: one the op made from
# its own result (a fused expression and its Q8) describes the new contents.
function invalidate_bound_q8!(ctx::EmitCtx, op::Op, bound::AbstractDict, prepared)
    r = get(bound, op.out, nothing)
    for x in (r isa Tuple ? r : (r,))
        x === nothing || invalidate_q8!(ctx.activations, x; among = prepared)
    end
    nothing
end

"""Select a dense expression -> Q8 producer by semantics and capabilities.

Only exact, direct matrix readers are accepted. Views/broadcasts, unknown
readers and prompt GEMMs are left to their ordinary lowerings. The float output
is still written, so graph outputs and verification remain observable.
"""
function emit_mapped_activation!(ctx,op,weights)
    FUSE_ACTIVATION_Q8[] && ctx.activations.enabled || return false
    M.caps(ctx.dev).subgroup>=64 || return false
    b=get(ctx.aten.buffers,op.out,nothing)
    b===nothing && return false
    dims=evalshape(b.shape,ctx.dims)
    length(dims)==2 || return false
    k,n=dims
    k>0 && k%QK_K==0 && 0<n<=Q4K_GEMV_FALLBACK || return false
    inputs=op.ins
    f = if op.aten=="fused.elementwise"
        op.attrs["fused"]
    elseif fusable(ctx.aten,op)
        ff,ii=recipe(ctx.aten,Op[op]);inputs=ii;ff
    else
        return false
    end
    isempty(inputs) && return false
    all(id->evalshape(ctx.aten.buffers[id].shape,ctx.dims)==dims,inputs) || return false
    readers=[o for o in ctx.aten.ops if op.out in o.ins]
    isempty(readers) && return false
    for reader in readers
        reader.aten=="mm.default" && reader.ins[1]==op.out || return false
        wb=ctx.aten.buffers[reader.ins[2]]
        wb.kind===:weight || return false
        # A caller-bound weight tensor is not in the table and is not packed.
        a=get(weights,wb.key,nothing)
        a isa KQuantMatrix && size(a,2)==k || return false
        n<=Q4K_GEMV_COLUMNS[] ||
            kqgemm_tile(M.caps(ctx.dev),ctx.aten.buffers[reader.out].dtype,
                size(a,1),k,q8gemm_columns(n))===nothing || return false
    end
    out=dest(ctx)
    declare_mapped_q8!(ctx.activations,out,out,kernelcallable(ctx,f),
        Tuple(operand(ctx,id) for id in inputs);name="$(op.id).mapped_q8")
    true
end

"""
    bind!(emitctx, buffer, resource)

Give a graph buffer the caller's resource instead of storage of its own, after
checking it is that buffer: same shape, same element type. Multi-output buffers
accept a tuple and bind their `id#i` resources, using the same authoritative
getitem shapes as ordinary tuple allocation.
"""
function bind!(emitctx::EmitCtx, b::Buffer, r,
               result_shapes::Dict{String,Any}=resultshapes(emitctx.aten))
    if haskey(b.attrs,"shapes")
        shapes=b.attrs["shapes"];types=b.attrs["dtypes"]
        r isa Tuple && length(r)==length(shapes)==length(types) || throw(ArgumentError(
            "emitgraph!: multi-output `$(b.id)` requires a tuple with $(length(shapes)) elements"))
        # Check the complete binding before installing any of its elements.
        for (i,(shape,T)) in enumerate(zip(shapes,types))
            if shape===nothing || T===nothing
                r[i]===nothing || throw(ArgumentError("emitgraph!: unused result $(b.id)#$(i-1) must be nothing"))
                continue
            end
            want=evalshape(resultshape(result_shapes,"$(b.id)#$(i-1)",shape),emitctx.dims)
            r[i]!==nothing && size(r[i])==want && eltype(r[i])===T || throw(ArgumentError(
                "emitgraph!: result $(b.id)#$(i-1) requires $T $want"))
        end
        for i in eachindex(r)
            r[i]===nothing || (emitctx.res["$(b.id)#$(i-1)"]=r[i])
        end
        return nothing
    end
    want = evalshape(b.shape, emitctx.dims)
    size(r) == want || throw(ArgumentError(
        "emitgraph!: `$(b.id)` of $(emitctx.aten.name) is declared $(want) and the " *
        "caller bound a $(size(r)) resource."))
    eltype(r) === b.dtype || throw(ArgumentError(
        "emitgraph!: `$(b.id)` of $(emitctx.aten.name) is $(b.dtype) and the caller " *
        "bound a $(eltype(r)) resource. A composed module reads the resource as it " *
        "is; convert it with a pass of your own."))
    emitctx.res[b.id] = r
    return nothing
end

"""
    resultshapes(aten) -> Dict{String,Any}

The shape of each element of a multi-output result, taken from the `getitem`
view that reads it.

A `getitem` is the identity on the bytes it names, so a view and the element it
names are the same tensor and their two shapes are one fact written twice. They
disagree in one direction only, and both Kokoro exports do it in 119 buffers
between them, against 1317 that agree across every other model. The VIEW is
symbolic and the op's `shapes` metadata holds that symbol evaluated at the trace.
`[1, "t", 512]` against `[1, 30, 512]`, `[1, 128, "120*f + 1"]` against
`[1, 128, 11761]`. It is not one op's quirk either: in those two graphs it is
every `native_layer_norm`, every `_native_batch_norm_legit`, every sdpa and
every `lstm.input`.

The view is the shape that survives because it is the more general statement and
because it is what every consumer indexes with: `viewfor` answers a `getitem`
with the PARENT's resource, so a resource that does not match the view is one
nothing can read correctly. Declared from the metadata instead, kokorotext plans
30 columns for whatever `t` it is called with, and silently: the extents are
concrete, so nothing downstream has a symbol left to disagree with.

Two views of one element that disagree are refused rather than ordered. So is a
view whose RANK differs from the metadata's, which is a disagreement about what
the tensor IS rather than about how long one axis is.
"""
function resultshapes(aten::Graph)
    out = Dict{String,Any}()
    for (_, b) in aten.buffers
        (b.kind === :view && occursin("getitem", b.viewop)) || continue
        key = "$(b.of)#$(Int(b.attrs["arg1"]))"
        prev = get(out, key, nothing)
        prev === nothing || collect(prev) == collect(b.shape) || error(
            "DNNKernels: two `getitem` views of `$key` give it different " *
            "shapes, $(prev) and $(b.shape). They name the same bytes, so one " *
            "is wrong and nothing here can tell which.")
        out[key] = b.shape
    end
    return out
end

"""The shape to declare element `key` with: its reader's, checked against the
export's own metadata for rank."""
function resultshape(shapes::Dict{String,Any}, key::AbstractString, meta)
    s = get(shapes, key, nothing)
    s === nothing && return meta
    length(s) == length(meta) || error(
        "DNNKernels: `$key` is declared $(collect(meta)) by the op that " *
        "produces it and read as $(collect(s)) by its `getitem`. Those are " *
        "different ranks, so they are not the same tensor described twice.")
    return s
end

"""
One buffer's resource.

The kinds are the export's, and the decision each one makes is Mantle's:

  * `:weight` and `:host` are values that already exist — the safetensor on the
    device, and a scalar evaluated from `dims`.
  * `:external` is written by the caller and `:view` is resolved on demand
    (`viewfor`), through the parent it names.
  * everything else is an intermediate, and an intermediate is a TRANSIENT unless
    it escapes. An escaping buffer is read after the plan has run — by the next
    graph, or by the caller reading an output — so it cannot be memory the placer
    may hand to something else at its last use.
"""
function declare!(emitctx::EmitCtx, b::Buffer, weights::AbstractDict,
                  live::Set{String}, shapes::Dict{String,Any},
                  producers::AbstractDict = Dict{String,Op}())
    b.kind === :view && return                      # `viewfor`, on demand
    if b.kind === :weight
        haskey(weights, b.key) || error("missing weight $(b.key)")
        emitctx.res[b.id] = weights[b.key]
        return
    end
    if b.kind === :host
        emitctx.res[b.id] = evalexpr(String(b.attrs["expr"]), emitctx.dims)
        return
    end
    # A multi-output op declares `shapes`/`dtypes` instead of `shape`/`dtype`;
    # each element gets its own resource, and an element the runtime never reads
    # (sdpa's philox seed and offset) has `nothing` for a dtype and gets none.
    if haskey(b.attrs, "shapes")
        for (i, (shape, T)) in enumerate(zip(b.attrs["shapes"], b.attrs["dtypes"]))
            (shape === nothing || T === nothing) && continue
            key = "$(b.id)#$(i - 1)"
            key in live || continue
            emitctx.res[key] = make(emitctx, b.id, T,
                                    evalshape(resultshape(shapes, key, shape),
                                              emitctx.dims))
        end
        return
    end
    b.id in live || return
    dims = evalshape(b.shape, emitctx.dims)
    np = paddedcolumns(emitctx, b, dims, weights, producers)
    if np !== nothing
        # The wide one is what the GEMM writes; `res` is the view every reader
        # sees. Both are this buffer — the padding is arithmetic nobody asked
        # for, not a second value.
        wide = make(emitctx, b.id, b.dtype, (dims[1], np))
        emitctx.padded[b.id] = wide
        emitctx.res[b.id] = M.viewof(wide, dims)
        return
    end
    emitctx.res[b.id] = make(emitctx, b.id, b.dtype, dims)
end

"""
    paddedcolumns(emitctx, b, dims, weights, producers) -> np | nothing

The column count to declare `b` at when the op that writes it is a packed int8
product whose own column count is padded — see `q8gemm_columns`.

Declaring it wide is what turns the discard of those columns into a rename. The
alternative is a copy of the real columns into a second buffer, which at
Qwen-Image 2.1's widest product is 202 MB read and written per layer.

`nothing` for everything else, and deliberately for a buffer that ESCAPES: an
output's storage is the caller's, handed back by `planfor`, and handing back a
view of something wider is a different promise than the one the graph makes.
"""
function paddedcolumns(emitctx::EmitCtx, b::Buffer, dims::Dims,
                       weights::AbstractDict, producers::AbstractDict)
    length(dims) == 2 || return nothing
    (b.id in emitctx.esc || b.id in emitctx.aten.outputs) && return nothing
    op = get(producers, b.id, nothing)
    op === nothing && return nothing
    op.aten in ("mm.default", "addmm.default", "fused.swiglumm") || return nothing
    # `mm(a, b)` is `b * a` reversed, so the MATRIX operand is the last input,
    # and `fused.swiglumm` keeps it there.
    # Read from the weight table and not from `res`: declarations run in the
    # graph's order and the weight need not have been declared yet.
    wb = get(emitctx.aten.buffers, last(op.ins), nothing)
    (wb === nothing || wb.kind !== :weight) && return nothing
    w = get(weights, wb.key, nothing)
    (w isa QInt8Matrix || w isa ConvRotQInt8Matrix) || return nothing
    Mm, K = size(w)
    Mm == dims[1] || return nothing
    q8small_applicable(Mm, K, dims[2]) && return nothing
    np = q8gemm_columns(dims[2])
    np == dims[2] && return nothing
    q8gemm_tiling(M.caps(emitctx.dev), b.dtype, Mm, K, np) === nothing ? nothing : np
end

"""
    consumedids(aten; all = false) -> Set{String}

Every buffer, and every element of a multi-output buffer, that something in the
graph consumes: an op's input, a view's parent, or a declared output.

`all = true` answers every id instead, which is `emitgraph`'s `keepall`: the same
set in the same shape (the `"\$(id)#\$(i)"` keys included), so one function
decides what a buffer is called in both modes.

A declaration needs this and an interpreted run did not. torch's schema returns
four values from flash attention and two from `max_pool2d_with_indices`, and a
graph reads one of each — so the export declares buffers nothing touches, and
running lazily meant an unread one simply never got allocated. Declared, a
transient is placed from its USE, so one with none has nothing to place and
Mantle refuses it by name (measured: 102 of SAM 2's encoder's 1301).

`dropdead` prunes dead OPS and cannot see this: the op is live, one of its
results is not.

An `:external` buffer is always consumed — it is an input, and a graph that
ignores one still has to be handed it.
"""
function consumedids(g::Graph; all::Bool = false)
    live = Set{String}(g.outputs)
    for o in g.ops, i in o.ins
        push!(live, i)
    end
    for (_, b) in g.buffers
        all && push!(live, b.id)
        b.kind === :external && push!(live, b.id)
        if all && haskey(b.attrs, "shapes")
            for i in eachindex(b.attrs["shapes"])
                push!(live, "$(b.id)#$(i - 1)")
            end
        end
        b.kind === :view || continue
        push!(live, b.of)
        # A `getitem` names ONE element of a tuple, which is the only way an
        # element is read; the bare id would be the whole tuple and nothing takes
        # that.
        occursin("getitem", b.viewop) &&
            push!(live, "$(b.of)#$(Int(b.attrs["arg1"]))")
    end
    # An op whose RESULT IS ONE OF ITS INPUTS declares no storage of its own —
    # the emit registers the input under the output's id. Declaring a buffer as
    # well would leave it unread, which `Liveness` refuses, and copying into it
    # would leave the caller's bytes unwritten.
    for o in g.ops
        isaliasing(o) && delete!(live, o.out)
    end
    return live
end

"""
    isaliasing(op) -> Bool

Whether this op's result IS one of its inputs rather than a new value.

Three shapes. Two come from `foldcacheupdate`, which rewrites a KV cache update
once it has proved the cache slice is a view of a graph input nothing reads
first:

  * an `index_put` marked `inplace`, which writes THROUGH its `self`;
  * an `alias.default` OP, which is what the `cat` it folded becomes — the
    stack is the identity on the tensor the puts wrote.

`alias.default` is also a VIEW op (`SHAPEONLY_VIEWS`), and that is the same
statement from the buffer side rather than a second rule: a view of a buffer and
an op that returns its input both name bytes someone else owns.

The third is `fused.ropecache`: its fused rotary transform writes through the
cache operand and returns that same storage.
"""
isaliasing(op::Op) =
    op.aten == "alias.default" ||
    op.aten == "fused.ropecache" ||
    (op.aten == "index_put.default" &&
     get(op.attrs, "inplace", false) === true)

"""
    residentweights(dev, aten, weights) -> Dict{String,Any}

The weights this graph names, on `dev`.

`emitgraph` puts a weight straight into `res` as a kernel operand, so a host
array reaches the compiler as a non-bitstype argument: "Argument 4 to your kernel
function is of type `Tuple{Matrix{Float32}, …}`, which is not a bitstype". Every
caller has to upload, so the rule is here rather than repeated: `hoistconstants`
did not and `verifygraph` did, in its own words.

Only what THIS graph names, which is the selectivity `verifygraph` needs —
checking a two-block prefix of a 2.4 GB encoder must not upload the other thirty
blocks. Every `:weight` buffer rather than only the ones an op reads: a
buffer whose only reader is a VIEW still needs its resource, and `declare!` walks
`aten.order`, so it asks for all of them.

`toback` is the identity on something already resident, so this is a no-op on a
`Model`'s own dict.
"""
function residentweights(dev, aten::Graph, weights::AbstractDict)
    out = Dict{String,Any}()
    be = dev
    for (_, b) in aten.buffers
        (b.kind === :weight && !isempty(b.key)) || continue
        haskey(out, b.key) && continue
        haskey(weights, b.key) || continue     # `declare!` names the missing one
        out[b.key] = toback(be, weights[b.key])
    end
    return out
end

"""A resource of this shape: transient unless the id escapes or is written from
outside.

An EMPTY buffer is never a transient. A transient is memory the placer manages
and there is nothing here to manage — nothing can read an element of it and no
pass can be launched over it, so `Liveness` would refuse it as unused. torch
produces empty tensors legitimately (SAM 2's decoder concatenates a `(1, 0,
256)` on the branch with no boxes) and the emits skip the pass, so the
declaration still has to answer something: a zero-byte buffer of its own.
"""
function make(emitctx::EmitCtx, id::AbstractString, ::Type{T}, dims::Dims) where {T}
    b = emitctx.aten.buffers[id]
    isowned = prod(dims) == 0 || id in emitctx.esc
    isowned || return M.Transient.Buffer(emitctx.g, T, dims)
    buf = M.Buffer(emitctx.dev, T, dims)
    push!(emitctx.owned, buf)
    return buf
end

"""
    freeowned!(emitctx) -> Int

Give every buffer this emit allocated back to the pool, and return how many.

`Mantle.free!(::Buffer)` is explicit by design and nothing finalises a `Buffer`,
so a caller that emits a graph and drops it leaks one region per escaping
buffer. Under `keepall` that is EVERY buffer in the graph, which is what
`declaredvalues` asks for: measured on a churn of 256 MB per round, a pool that
is freed grows 258 MB over twelve rounds and one that is not grows 6.2 GB over
twenty-four, every byte of it unreachable and unreclaimable. Repeated over a
parity sweep it reached 114 GB of system memory and the kernel killed the
desktop.

Idempotent by emptying the list, because a caller that frees and is then freed
again by a `finally` must not retire a region twice: `retire!` appends to the
pool's pending list and a second append releases bytes that already belong to
somebody else.

The transients are NOT here; they belong to the plan and `Mantle.free!(plan)`
returns them.
"""
function freeowned!(emitctx::EmitCtx)
    n = length(emitctx.owned)
    for b in emitctx.owned
        M.free!(b)
    end
    empty!(emitctx.owned)
    return n
end

"""
    viewfor(ctx, id) -> ResourceView

A view buffer as a descriptor over the resource that owns its bytes.

Cached in `res`, because a `ResourceView` has to be ONE object per buffer: `use`
interns by identity, and two descriptors for the same window would be two
resources with no hazard between them.

Only the shape-only views are handled by construction — `view`, `_unsafe_view`,
`unsqueeze`, `squeeze` — which reinterpret extents over the parent's bytes
starting at its first element. Anything else (a `slice`, a `permute`, a `select`)
changes where the elements are, so it needs its own storage and a pass to fill
it; `materialisedview` in `plan.jl` is the predicate that says which, and those
are declared as ordinary transients by the op that produces them. Throwing here
rather than guessing is deliberate: a wrong offset is silent.
"""
function viewfor(emitctx::EmitCtx, id::AbstractString)
    haskey(emitctx.res, id) && return emitctx.res[id]
    b = emitctx.aten.buffers[id]
    b.kind === :view || error("buffer $id is not a view")
    # A `getitem` is not a window onto anything: it names one element of a
    # multi-output result under the `"$(id)#$(i)"` key. So this is a lookup,
    # where `makeview` had to index the tuple the op had already returned.
    #
    # The parent is resolved FIRST when the key is not there yet, because a
    # multi-output result comes from two places: `declare!` makes the keys for an
    # OP's results from the export's `shapes`, and `splitview!` makes them for a
    # `split_with_sizes`, which is a VIEW and so is resolved on demand. A bare
    # lookup found MatAnyone's `readout_query` split absent — nothing had asked
    # for the split itself, only for its pieces.
    if occursin("getitem", b.viewop)
        key = "$(b.of)#$(Int(b.attrs["arg1"]))"
        haskey(emitctx.res, key) || viewfor(emitctx, b.of)
        haskey(emitctx.res, key) || error(
            "DNNKernels: `$(b.viewop)` ($(id)) names element " *
            "$(Int(b.attrs["arg1"])) of `$(b.of)`, which declared no resource " *
            "for it. A multi-output op declares one per entry of its `shapes`, " *
            "and an entry the export left as `nothing` gets none.")
        return (emitctx.res[id] = emitctx.res[key])
    end
    b.viewop == "split_with_sizes.default" &&
        return splitview!(emitctx, id, b, operand(emitctx, b.of))
    # The whole chain as one descriptor, asked BEFORE the parent is resolved,
    # because resolving it is what materialises every level in between.
    #
    # Two answers come out of it and they are the same question. A chain whose
    # composed strides are the CONTIGUOUS ones names a run of its root's memory,
    # so it is a `ResourceView` and costs nothing — that covers a shape-only
    # view, a trailing-axis `select.int` and anything else that happens to land
    # dense. This is what makes an in-place `index_put` possible: the KV cache
    # reaches it as `select.int(self_k, 0, i)`, torch's dim 0 is Julia's LAST, so
    # the window is a run and a write through it lands in the caller's cache.
    #
    # Anything else MOVES its elements and needs storage of its own, filled in
    # ONE pass off that root.
    s = stridedoperand(emitctx, id)
    if s !== nothing
        if isdenserun(s.dims, s.strides)
            v = M.viewof(s.parent, s.dims; offset = s.offset)
            emitctx.res[id] = v
            return v
        end
        return materialise(emitctx, id, b, s)
    end
    parent = operand(emitctx, b.of)
    # A SHAPE-ONLY view of a parent whose own chain could not be described: the
    # parent is dense storage by the time it is resolved, so this is a
    # descriptor over it.
    if b.viewop in SHAPEONLY_VIEWS
        v = M.viewof(parent, evalshape(b.shape, emitctx.dims))
        emitctx.res[id] = v
        return v
    end
    # Anything else MOVES its elements, so it needs storage of its own and one
    # pass that fills it. `contiguous` did the permute case with `permutedims!`
    # at run time and left the rest as lazy Julia wrappers; a wrapper is not
    # something a kernel can be handed, and a resource is what the placer can
    # alias.
    #
    # Through `make`, so a view that ESCAPES is owned and not a transient, on the
    # same rule every other buffer is. `Transient.Buffer` unconditionally is what
    # was here, and SAM 2's decoder returns two materialised views (`slice_2` and
    # `slice_3`) that nothing inside the graph reads: two transients with no use
    # between them, which the placer correctly overlapped, so the mask's first
    # three elements came back holding the IoU scores. Silent -- the shapes and
    # dtypes were right and 196,605 of 196,608 elements were too.
    od = evalshape(b.shape, emitctx.dims)
    ast, off = viewstrides(emitctx, b, parent, od)
    out = make(emitctx, id, eltype(parent), od)
    stridedcopydispatch!(emitctx, out, od, parent, ast, off;
                         name = "$(id).$(first(split(b.viewop, '.')))")
    emitctx.res[id] = out
    return out
end

"""
    biasact(f) -> function of (accumulator, bias)

Add the bias and apply `f`, as ONE closure with a concretely typed capture.

`actfn`'s answer is a small union of function types, and a closure that captures
a union-typed local gets a `Core.Box`. A boxed capture is a `Core.isdefined` on
the box inside the kernel, which `Mantle`'s usage walk refuses by name — it
cannot say what the kernel does to its arguments through one — and the refusal
lands at `record!`, on whichever model first folds an activation into a 1x1
convolution's bias. MatAnyone does; SAM 2 has none, so it passed.

`f` as an ARGUMENT is concrete in each specialisation, which is what makes the
capture a value rather than a box.
"""
biasact(::typeof(identity)) = +
biasact(f) = (c, b) -> f(c + b)

function transposecastshape(od::Dims, st, off::Integer)
    off == 0 || return nothing
    # Find the non-trivial axis that is contiguous in the source but not in the
    # dense destination. Axes before it form M; it forms N; axes after it are
    # independent batch planes.
    j = findfirst(k -> od[k] > 1 && st[k] == 1, eachindex(od))
    (j === nothing || j == 1) && return nothing
    mrows = prod(od[1:j-1])
    ncols = od[j]
    nbatch = prod(od[j+1:end]; init = 1)
    for k in 1:j-1
        st[k] == ncols * prod(od[1:k-1]; init = 1) || return nothing
    end
    for k in j+1:length(od)
        st[k] == prod(od[1:k-1]; init = 1) || return nothing
    end
    max(mrows, ncols, mrows * ncols * nbatch) <= typemax(Int32) || return nothing
    return (mrows, ncols, nbatch)
end

"""Recognise `(M, spatial..., B)` read from dense `(spatial..., M, B)` storage."""
function fronttransposeshape(od::Dims, st)
    length(od) >= 3 || return nothing
    mrows = od[1]
    ncols = prod(od[2:end-1])
    nbatch = od[end]
    st[1] == ncols || return nothing
    for k in 2:length(od)-1
        st[k] == prod(od[2:k-1]; init = 1) || return nothing
    end
    st[end] == mrows * ncols || return nothing
    max(mrows, ncols, mrows * ncols * nbatch) <= typemax(Int32) || return nothing
    return (mrows, ncols, nbatch)
end

"""Whether `st` is contiguous for `od`, ignoring strides of singleton axes."""
densestrides(od::Dims, st) = begin
    dense = colstrides(od)
    all(k -> od[k] == 1 || st[k] == dense[k], eachindex(od))
end

"""
    walkstreams(pd, st) -> Int

How many separate places a walk in order `pd` touches before it comes back near
where it started, on the side whose strides are `st`.

The walk runs the first axis innermost. While `st[j]` is exactly the product of
the extents before it the addresses simply continue, and that side is linear; at
the first axis where it is not, the walk starts cycling through `pd[j]` places
that are far apart and keeps cycling. That count, not the size of each piece, is
what a copy between two layouts pays: a 256-byte write every 8 KB across 4096
open streams is three times slower than the same write across 32.

`1` means the side never breaks. A singleton axis moves nothing and is skipped.
"""
function walkstreams(pd::Dims, st::Dims)
    r = 1
    for j in eachindex(pd)
        pd[j] == 1 && continue
        # A broadcast axis re-reads one address, which is the best locality
        # there is: it neither breaks the run nor extends it.
        st[j] == 0 && continue
        st[j] == r || return pd[j]
        r *= pd[j]
    end
    return 1
end

"""Streams the worse side of a walk order leaves open; lower is better."""
function walkcost(od::Dims, ast::Dims, ost::Dims, perm)
    pd = ntuple(j -> od[perm[j]], length(od))
    max(walkstreams(pd, ntuple(j -> ast[perm[j]], length(od))),
        walkstreams(pd, ntuple(j -> ost[perm[j]], length(od))))
end

"""
    stridedcopydispatch!(ctx, out, od, src, ast, off; name)

Declare the copy that fills `out` from a strided read of `src`.

[`stridedcopy32!`](@ref) wherever the largest index it forms fits `Int32`, which
is every copy in the models here and is worth the whole division chain; the
64-bit [`stridedcopy!`](@ref) for anything past that. One place, so the two
cannot be reached by different callers under different rules.
"""
function stridedcopydispatch!(emitctx::EmitCtx, out, od::Dims, src,
                              ast::Dims, off::Int; name::AbstractString)
    if eltype(out) === eltype(src) && eltype(out) in (Float16, Float32)
        tshape = transposecastshape(od, ast, off)
        if tshape !== nothing
            mrows, ncols, nbatch = tshape
            M.dispatch!(emitctx.g, transposecopykernel(eltype(out)),
                        (out, src, Int32(mrows), Int32(ncols)),
                        (32 * cld(ncols, 32), 4 * cld(mrows, 32), nbatch);
                        group = (32, 4, 1), name)
            return out
        end
    end
    n = prod(od)
    hi = off + sum((od[k] - 1) * ast[k] for k in eachindex(od); init = 0)
    # Which ORDER to walk the elements in. `stridedcopy32!` walks the
    # destination, so a copy whose source strides do not ascend with the
    # destination's axes reads scattered and writes sequentially, and a
    # scattered read is the expensive one: Qwen-Image 2.1's `(E, H, L) -> (E, L,
    # H)` attention operands measured 21 GB/s that way and 115 the other. A
    # singleton axis has no order to contribute, so it does not vote.
    #
    # But the source's own order is not always the right one, and the same model
    # has the counterexample: the attention OUTPUT is the inverse permutation,
    # `(E, L, H) -> (E, H, L)`, and walking the source in order there measured
    # **46 GB/s against 122** for its mirror image. Both orders leave one side
    # perfectly linear and the other in 256-byte chunks, so chunk size is not
    # what separates them — [`walkstreams`](@ref) is. Decide between the two
    # candidates on it rather than assuming.
    #
    # Only ever a fallback TO the destination order, which is what this function
    # did before the source-order branch existed, so a copy the branch was right
    # about keeps it. In the 20B denoiser the two attention-output permutes a
    # layer go **1.474 ms to 0.552** each, the model's permutes 99.6 ms to 68.5,
    # and the step's serialised total 4839.4 to 4808.9 with bit-identical
    # output.
    ost = colstrides(od)
    ident = collect(eachindex(od))
    perm = sortperm(ident; by = k -> (od[k] == 1 ? typemax(Int) : ast[k]))
    if perm != ident && walkcost(od, ast, ost, perm) > walkcost(od, ast, ost, ident)
        perm = ident
    end
    if perm != ident && n <= typemax(Int32) && hi + 1 <= typemax(Int32)
        ost = colstrides(od)
        pd  = ntuple(j -> od[perm[j]], length(od))
        pas = ntuple(j -> Int32(ast[perm[j]]), length(od))
        pos = ntuple(j -> Int32(ost[perm[j]]), length(od))
        gsz = min(256, M.caps(emitctx.dev).workgrouplimit)
        # The two are ORTHOGONAL and compose: the order decides which side reads
        # sequentially, `V` decides how many elements one `cart32` chain serves. Walking
        # in source order and still paying the chain per element left 3.6 ms of SAM 2.1's
        # `clone` passes on the table.
        V = runvecwidth(pd[1])
        if V === nothing
            M.dispatch!(emitctx.g, stridedcopy32perm!,
                        (out, M.broadcastextents(pd), pos, src, pas,
                         Int32(off), Int32(n)), n; group = gsz, name)
        else
            M.dispatch!(emitctx.g, stridedcopy32permrun!,
                        (out, M.broadcastextents(pd), pos, src, pas,
                         Int32(off), Int32(n ÷ V), Val(V)), n ÷ V;
                        group = gsz, name)
        end
        return out
    end
    if n <= typemax(Int32) && hi + 1 <= typemax(Int32)
        # Lava's unconstrained occupancy chooser selects 1024 here.  These
        # rank-4/6 copies carry a FastDiv32 coordinate chain, and four waves per
        # workgroup keep more independent groups resident on gfx1151: across
        # 200 interleaved whole-SAM runs, 256 saved 0.29 ms mean / 0.68 ms p50.
        gsz = min(256, M.caps(emitctx.dev).workgrouplimit)
        V = stridedrunwidth(od, ast)
        if V === nothing
            M.dispatch!(emitctx.g, stridedcopy32!,
                        (out, M.broadcastextents(od), src, map(Int32, ast),
                         Int32(off), Int32(n)), n; group = gsz, name)
        else
            # The innermost axis is a contiguous run in BOTH operands, so one address
            # computation serves `V` elements — see `stridedcopyrun32!` for the
            # measurement. 98 of SAM 2.1's 104 strided copies take this.
            M.dispatch!(emitctx.g, stridedcopyrun32!,
                        (out, M.broadcastextents(od), src, map(Int32, ast),
                         Int32(off), Int32(n ÷ V), Val(V)), n ÷ V;
                        group = gsz, name)
        end
    else
        M.dispatch!(emitctx.g, stridedcopy!, (out, od, src, ast, off), n; name)
    end
    return out
end

"""
    contiguousslab(od, pd, off) -> offset | nothing

Where a `pd`-shaped part sits in an `od`-shaped destination when it sits on ONE
run of it, and `nothing` when it does not.

Contiguous means: full extents below the axis the part does not span, nothing
above it, and an offset on that axis alone. A part that is narrow on a LOW axis
is a stride, not a run, however small the gap.
"""
function contiguousslab(od::Dims{N}, pd::Dims{N}, off::NTuple{N,Int}) where {N}
    d = 0
    for k in N:-1:1
        if pd[k] != od[k]
            d = k
            break
        end
    end
    d == 0 && return all(iszero, off) ? 0 : nothing
    all(k -> od[k] == 1, (d + 1):N) || return nothing
    all(k -> pd[k] == od[k], 1:(d - 1)) || return nothing
    all(k -> k == d || off[k] == 0, 1:N) || return nothing
    off[d] * prod(ntuple(k -> od[k], d - 1); init = 1)
end

"""
    blockcopydispatch!(ctx, out, od, part, pd, off; name)

Declare one part's copy into its box of `out`, as a run where it is one.

See [`slabcopy!`](@ref) for the measurement: `blockcopy!`'s coordinate
arithmetic is 9x the cost of the bytes it moves, and a `cat` on its outermost
axis never needed it.
"""
function blockcopydispatch!(emitctx::EmitCtx, out, od::Dims{N}, part, pd::Dims{N},
                            off::NTuple{N,Int}; name::AbstractString) where {N}
    n = length(part)
    o = contiguousslab(od, pd, off)
    if o !== nothing && n <= typemax(Int32) && o + n <= typemax(Int32)
        M.dispatch!(emitctx.g, slabcopy!, (out, part, Int32(o), Int32(n)), n; name)
        return out
    end
    # Not one run, so `slabcopy!` cannot have it -- but that is no reason to pay 64-bit
    # coordinate arithmetic, which is what the only other route used to mean. Same
    # `cart32` chain and same run-vectorisation as the strided copies beside it.
    ost = colstrides(od)
    hi = sum((pd[k] - 1 + off[k]) * ost[k] for k in eachindex(od); init = 0)
    if n <= typemax(Int32) && hi + 1 <= typemax(Int32)
        gsz = min(256, M.caps(emitctx.dev).workgrouplimit)
        V = runvecwidth(pd[1])
        if V === nothing
            M.dispatch!(emitctx.g, blockcopy32!,
                        (out, M.broadcastextents(pd), map(Int32, ost), part,
                         map(Int32, off), Int32(n)), n; group = gsz, name)
        else
            M.dispatch!(emitctx.g, blockcopy32run!,
                        (out, M.broadcastextents(pd), map(Int32, ost), part,
                         map(Int32, off), Int32(n ÷ V), Val(V)), n ÷ V;
                        group = gsz, name)
        end
    else
        M.dispatch!(emitctx.g, blockcopy!, (out, od, part, pd, off), n; name)
    end
    return out
end

"""
    materialise(ctx, id) -> resource

View `id` with storage of its own, in ONE pass wherever the chain allows it.

`viewstrides` reads a view against its PARENT, so materialising a chain that way
materialises every level of it: `permute(permute(x))` is two copies of the same
elements. `s` is the chain composed into one descriptor by
[`stridedoperand`](@ref), and this is one pass off its root. 161 of SAM 2's
encoder copies were intermediate levels of a chain whose top could not be
described.
"""
function materialise(emitctx::EmitCtx, id::AbstractString, b, s::StridedOperand)
    out = make(emitctx, id, eltype(s.parent), s.dims)
    stridedcopydispatch!(emitctx, out, s.dims, s.parent, s.strides, s.offset;
                         name = "$(id).$(first(split(b.viewop, '.')))")
    emitctx.res[id] = out
    return out
end

"""
    splitview!(emitctx, id, b, parent) -> Tuple

`split_with_sizes`, which is a VIEW in the export and several resources here: one
per piece, registered under `"\$(id)#\$(i)"` so the `getitem` above is a lookup
like any other multi-output result.

The pieces are consecutive boxes along one axis, so each is a `stridedcopy!` from
the parent at that piece's offset — the same pass a `slice` gets, which is what a
piece IS. Except along the LAST axis, where consecutive boxes are consecutive
bytes and a piece is a `viewof` with an offset and no pass at all; that is the
case MatAnyone's `readout_query` has.

Registering all the pieces at once, rather than one per `getitem`, is what makes
the offsets add up: each piece's offset is the sum of the extents before it, and
a lazy per-piece path would have to recompute that from the piece's own index.
"""
function splitview!(emitctx::EmitCtx, id::AbstractString, b::Buffer, parent)
    n = ndims(parent)
    d = jdim(Int(get(b.attrs, "arg2", 0)), n)
    # The piece sizes from the DECLARED piece shapes, which carry the symbols
    # themselves (`[1, "t", 32]`), and from `arg1` only for a graph that has no
    # `shapes`. `arg1` is the export's list of sizes, and a symbolic size there
    # is a `"$sym_size_int_44"` reference to a host scalar; that scalar is a
    # host buffer nothing lists as an input, so `consumedids` never declares it
    # and the reference dangles. FLUX.2-klein's double-stream attention splits
    # its joint sequence back into text and image by exactly such a pair.
    # `intlist` and not `ints` on the fallback: a split size can be SYMBOLIC
    # (MatAnyone's `readout_query`), and `Int("n")` is a `MethodError` about
    # `Int64` several frames from the split.
    sizes = haskey(b.attrs, "shapes") ?
        Int[evalshape(shape, emitctx.dims)[d] for shape in b.attrs["shapes"]] :
        intlist(emitctx.dims, emitctx.res, b.attrs["arg1"])
    ast = colstrides(ntuple(k -> size(parent, k), n))
    sum(sizes) == size(parent, d) || error(
        "DNNKernels: `split_with_sizes` ($(id)) splits axis $d of $(size(parent)) " *
        "into $(sizes), which sums to $(sum(sizes)).")
    pieces = Any[]
    off = 0
    for (i, len) in enumerate(sizes)
        od = ntuple(k -> k == d ? len : size(parent, k), n)
        key = "$(id)#$(i - 1)"
        piece = if d == n
            # Contiguous: the pieces partition the trailing axis, so this is a
            # window over the parent's bytes and costs a descriptor.
            M.viewof(parent, od; offset = off * ast[d])
        else
            dst = make(emitctx, id, eltype(parent), od)
            # Through the DISPATCHER, not straight at the 64-bit kernel. A piece
            # is a slice and gets a slice's pass, which means it also gets the
            # 32-bit index chain, the run width and the walk order that
            # `stridedcopydispatch!` picks — its docstring says there is one
            # place so the two cannot be reached under different rules, and this
            # was the second place. Every split took six emulated 64-bit
            # divisions per element however small its indices: 80 of
            # BasicVSR++'s copies, 0.462 ms each against 0.105 for the 32-bit
            # path beside them.
            stridedcopydispatch!(emitctx, dst, od, parent, ast, off * ast[d];
                                 name = "$(id).split$(i)")
            dst
        end
        emitctx.res[key] = piece
        push!(pieces, piece)
        off += len
    end
    out = Tuple(pieces)
    emitctx.res[id] = out
    return out
end

"""
    fromend(i, extent, id, op) -> i

A torch index, normalised: NEGATIVE counts from the end, as everywhere in
Python.

`select.int(0, -1)` is "the last element" and it is what MatAnyone's three
graphs use to read the last entry of an `arange`. Taken literally the offset is
`-1 * stride`, which puts `stridedcopy!` one element BEFORE the parent — it read
whatever was next to it in the pool, so the value was garbage that changed
between runs and between graphs (-4.29e37 in `readout_query`, 1.49e-5 in
`encode_mask_shallow`) and nothing failed. The interpreted path never had this:
Julia's `view` is handed `end`-relative indices already resolved by `makeview`.

Refuses rather than clamping an index still outside after normalising. A view
that starts outside its parent cannot be what the graph meant, and reading
adjacent memory is the failure this exists to stop.
"""
function fromend(i::Int, extent::Int, id, op)
    j = i < 0 ? i + extent : i
    0 <= j <= extent || error(
        "DNNKernels: view $(id) is a `$op` indexing $(i) into an axis of " *
        "extent $(extent), which is $(j) counted from the start. A view that " *
        "begins outside its parent would read whatever is next to it.")
    return j
end

"""
    viewstrides(emitctx, b, parent, od) -> (strides, offset)
    viewstrides(emitctx, b, ps, pst, od) -> (strides, offset)

How view `b` reads its parent: one parent stride per axis of the view's own
shape, and where the view starts.

Torch indexes the UN-REVERSED shape, so its axis `d` is Julia axis `n - d`
(`jdim`) and its indices are 0-based. Every conversion below is that one fact
applied to a different attribute, which is why they are together rather than one
per op.

`pst` is the parent's own strides. A materialising view reads a dense parent and
passes `colstrides(size(parent))`; [`stridedoperand`](@ref) composes a chain of
views by passing the strides it has already accumulated, which is the same
arithmetic over a parent that is itself strided.
"""
viewstrides(emitctx::EmitCtx, b, parent, od::Dims) =
    viewstrides(emitctx, b, size(parent), colstrides(size(parent)), od)

function viewstrides(emitctx::EmitCtx, b, ps::Dims, pst::Dims, od::Dims)
    n = length(ps)
    op = b.viewop
    if op == "permute.default"
        perm = ints(b.attrs["arg1"])
        length(perm) == n || error(
            "DNNKernels: view $(b.id) permutes $(length(perm)) axes of a " *
            "$(n)-d parent.")
        # Julia output axis `jo` is torch axis `n - jo`, whose parent axis is
        # `perm[n - jo + 1]`, which is Julia parent axis `n - perm[...]`.
        return (ntuple(jo -> pst[n - perm[n - jo + 1]], n), 0)
    elseif op == "expand.default"
        # A repeated axis has stride 0, which is exactly what a broadcast is.
        # Read off the SHAPES, so this one form needs the parent dense.
        pst == colstrides(ps) || error(
            "DNNKernels: view $(b.id) expands a parent that is itself strided, " *
            "which `bcstrides` cannot describe. Materialise the parent first.")
        return (bcstrides(od, ps), 0)
    elseif op == "slice.Tensor"
        jd = jdim(Int(something(get(b.attrs, "arg1", nothing), 0)), n)
        # Optional torch arguments are represented as JSON `null`, not merely
        # omitted.  `get` therefore can return `nothing`; apply the schema
        # defaults in both cases, as the interpreted view path does.
        #
        # Through `intattr`, NOT `Int`: a bound that depends on a graph symbol
        # arrives as `"$sym_size_int_844"` rather than as a number, and is only
        # knowable once `dims` has bound the symbol. `x[:, n:]` with a literal
        # `n` carries `arg2 = 22`; the same slice with `n` symbolic carries the
        # reference. See `tools/export_graphs.py` for the export half and
        # `test_dynamic_slice.jl` for what reading it as 0 did.
        start = fromend(intattr(emitctx.dims, emitctx.res,
                                something(get(b.attrs, "arg2", nothing), 0)),
                        ps[jd], b.id, op)
        step = intattr(emitctx.dims, emitctx.res,
                       something(get(b.attrs, "arg4", nothing), 1))
        return (ntuple(k -> k == jd ? pst[k] * step : pst[k], n), start * pst[jd])
    elseif op == "select.int"
        jd = jdim(Int(b.attrs["arg1"]), n)
        i = fromend(intattr(emitctx.dims, emitctx.res, b.attrs["arg2"]), ps[jd], b.id, op)
        # The axis is DROPPED, so the view has rank n-1 and the axis's
        # contribution is a constant offset.
        keep = Tuple(k for k in 1:n if k != jd)
        return (ntuple(j -> pst[keep[j]], n - 1), i * pst[jd])
    end
    error("DNNKernels: view $(b.id) is a `$op`, which has no declared form. " *
          "A view that moves its elements needs its parent strides and offset " *
          "in `viewstrides`; a view that only reinterprets the shape belongs in " *
          "`SHAPEONLY_VIEWS`.")
end

"""
    isdenserun(dims, st) -> Bool

Whether `dims` at strides `st` names one CONTIGUOUS run of memory.

Not `st == colstrides(dims)`: an axis of extent 1 is never indexed past 0, so
its stride is free and a reshape is entitled to answer anything for it. What
makes a view a descriptor rather than a copy is the run, which is this.
"""
function isdenserun(dims::Dims, st::Dims)
    e = 1
    for k in eachindex(dims)
        dims[k] == 1 && continue
        st[k] == e || return false
        e *= dims[k]
    end
    return true
end

"""
    reshapestrides(ps, pst, od) -> strides or nothing

`od`'s strides when it is `ps` reshaped, or `nothing` when that reshape moves
elements.

A reshape is free exactly when every output axis is a run of the parent's memory:
an axis of extent 1 anywhere (which is what `squeeze` and `unsqueeze` are, and
contributes nothing to an address), a parent axis SPLIT into several whose
extents multiply back, or several parent axes MERGED — and merging needs their
strides to be contiguous, `pst[k+1] == pst[k] * ps[k]`, or the merged axis has no
single stride. A dense parent satisfies that for every reshape, which is why
this answers `colstrides(od)` there.

The rank-4 and rank-6 permutes SAM 2's encoder feeds its `addmm`s are the case
this exists for: without it a reshape of a permuted view is the copy, and with
it the chain composes to the matrix the GEMM reads.
"""
function reshapestrides(ps::Dims, pst::Dims, od::Dims)
    prod(ps) == prod(od) || return nothing
    st = Int[]
    i = 1                       # parent axis
    n, sp = 0, 0                # the parent axis being consumed, and its stride
    taken = true                # whether `n`/`sp` need refilling
    for j in eachindex(od)
        if od[j] == 1
            # Never indexed past 0, so the stride is free.
            push!(st, taken ? (i <= length(pst) ? pst[i] : 1) : sp)
            continue
        end
        if taken
            while i <= length(ps) && ps[i] == 1
                i += 1
            end
            i <= length(ps) || return nothing
            n, sp = ps[i], pst[i]
            i += 1
            taken = false
        end
        # MERGE: pull in the next parent axis when this one is too short, which
        # is only the same elements in the same order if the two are contiguous.
        while n < od[j]
            while i <= length(ps) && ps[i] == 1
                i += 1
            end
            i <= length(ps) || return nothing
            pst[i] == sp * n || return nothing
            n *= ps[i]
            i += 1
        end
        push!(st, sp)
        if n == od[j]
            taken = true
        else
            # SPLIT: the rest of this parent axis feeds the output axes above.
            n % od[j] == 0 || return nothing
            n ÷= od[j]
            sp *= od[j]
        end
    end
    # Whatever is left has to be extent 1, or the shapes do not line up this way.
    taken || n == 1 || return nothing
    while i <= length(ps)
        ps[i] == 1 || return nothing
        i += 1
    end
    return Tuple(st)
end

"""
The views whose mapping is an offset and a per-axis stride, so a kernel that
takes strides can read them in place. Anything else moves elements and is
materialised — see [`viewfor`](@ref).
"""
const STRIDEDVIEWS = ("permute.default", "slice.Tensor", "select.int",
                      "expand.default")

# `expand.default` is here because a repeated axis IS a zero stride, which is
# what `bcstrides` already builds for every broadcast operand — `viewstrides`
# has answered for it all along and nothing asked.
#
# What it cost: the Qwen-Image 2.1 VAE broadcasts a `(1, 1, 1, H, W)` plane
# across channels before dividing by it, 43 times. Materialising that is 639 ms
# of a 4.9 s decode — `expand_37` alone writes 1.2 GB from 4 MB and takes 169
# ms — while the `div` that reads it is 4 ms. With the view described rather
# than built, the consumer reads the one plane over and over out of cache and
# the pass does not exist.
#
# Safe because `strideview` is only consulted by emits whose kernel takes
# per-axis strides, and a zero is a stride like any other to them. Anything
# that needs a RESOURCE still materialises, through the same `stridedcopy` it
# used before. The recorded decode goes **4915 ms to 4308** and the `div` that
# reads them gets faster too (145 ms to 121), reading one cached plane instead
# of a gigabyte. Against the interpreted decode the image is unchanged where it
# matters: 3.4e-4 rms of a [-1, 1] range, 53 pixels of 4.2 M past 3.8 levels of
# 8-bit.

"""
    stridedoperand(ctx, id) -> StridedOperand or nothing

`id` as a strided read of a resource, or `nothing` when some level of its view
chain cannot be described that way.

Composed level by level, each one through [`viewstrides`](@ref) over the strides
the level below already accumulated, so `permute(slice(qkv))` is one descriptor
and no pass. A SHAPE-ONLY level re-derives its strides from the new shape, which
is only the same elements in the same order when what it reshapes is dense.

`nothing` for a view already materialised (`res` has it, so that resource is the
answer) and for a parent this cannot describe — materialising the PARENT to
stride over it could copy more than the level being saved, so that decision
stays with `viewfor`.
"""
function stridedoperand(emitctx::EmitCtx, id::AbstractString)
    haskey(emitctx.res, id) && return nothing
    b = get(emitctx.aten.buffers, id, nothing)
    (b === nothing || b.kind !== :view) && return nothing
    (b.viewop in STRIDEDVIEWS || b.viewop in SHAPEONLY_VIEWS) || return nothing
    pb = get(emitctx.aten.buffers, b.of, nothing)
    pb === nothing && return nothing
    od = evalshape(b.shape, emitctx.dims)
    pd = pb.kind === :view ? stridedoperand(emitctx, b.of) : nothing
    if pd === nothing
        # A parent that is a view this cannot describe, and is not already
        # materialised, is where the chain stops. A `getitem` is not that: it
        # LOOKS UP one element of a multi-output result, so it answers with a
        # resource that is already there and dense, and is a root like an op's
        # own output. 99 of SAM 2's encoder copies are a permute over one.
        (pb.kind === :view && !haskey(emitctx.res, b.of) &&
         !occursin("getitem", pb.viewop)) && return nothing
        parent = operand(emitctx, b.of)
        isresource(parent) || return nothing
        root, ps, pst, poff = parent, size(parent), colstrides(size(parent)), 0
    else
        root, ps, pst, poff = pd.parent, pd.dims, pd.strides, pd.offset
    end
    if b.viewop in SHAPEONLY_VIEWS
        st = reshapestrides(ps, pst, od)
        st === nothing && return nothing
        return StridedOperand(root, od, st, poff)
    end
    # `viewstrides` reads an expand off the SHAPES, so it needs the level below
    # it dense; a composed chain need not be. Decline rather than let it throw.
    b.viewop == "expand.default" && pst != colstrides(ps) && return nothing
    st, off = viewstrides(emitctx, b, ps, pst, od)
    return StridedOperand(root, od, st, poff + off)
end

"""
    operand(ctx, id)

What an op reads for input `id`: a resource, a view of one, or a host value.
"""
function operand(emitctx::EmitCtx, id::AbstractString)
    haskey(emitctx.res, id) && return emitctx.res[id]
    b = get(emitctx.aten.buffers, id, nothing)
    b === nothing && error("unknown buffer $id")
    b.kind === :view && return viewfor(emitctx, id)
    error("buffer $id of kind $(b.kind) was never declared")
end

"""
One operand of an op by POSITION, which is not the same as by index into `ins`.

torch folds a scalar operand into the schema, so it arrives in `attrs` under its
positional slot and `ins` holds only the tensors, consumed in order. Either side
can be the scalar: `1 - sigmoid(x)` exports as
`sub.Tensor(ins = [sigmoid], arg0 = 1)`.

Indexing `op.ins` directly works only while every op reaching it has tensors on
both sides, and is a `BoundsError` the first time one does not. Same rule as
`runop!`'s `operand(ctx, op, pos)`, and `ARGKEY` is shared with it.
"""
function operand(emitctx::EmitCtx, op::Op, pos::Int)
    key = argkey(pos)
    haskey(op.attrs, key) && return numattr(emitctx.dims, op.attrs[key])
    idx = pos - count(p -> haskey(op.attrs, argkey(p)), 1:(pos - 1))
    idx <= length(op.ins) || error(
        "DNNKernels: `$(op.aten)` (op $(op.id)) has no operand at position $pos")
    return operand(emitctx, op.ins[idx])
end

"""    dest(ctx) -> resource

Where the op being emitted writes. `dest(ctx, i)` for element `i` of a
multi-output op, zero-based as the export numbers them.

Refuses by NAME when the buffer has no resource, because a bare `KeyError` on an
op id says nothing about why. Only one thing causes it: `declare!` gives storage
to the buffers something CONSUMES (`consumedids`), so an op writing one nothing
reads has no destination — and such an op is dead. `dropdead` removes those, and
the driver runs it before planning; a graph reaching here with one has not been
through that pass.
"""
function dest(emitctx::EmitCtx, i::Union{Nothing,Integer} = nothing)
    key = i === nothing ? emitctx.outid[] : "$(emitctx.outid[])#$(i)"
    haskey(emitctx.res, key) || error(
        "DNNKernels: op `$(emitctx.outid[])` writes `$key`, which nothing in " *
        "the graph consumes, so it has no destination. That op is dead and " *
        "`dropdead` is the pass that removes it.")
    return emitctx.res[key]
end

"""Every declared element of a multi-output op's result, in order."""
dests(emitctx::EmitCtx, n::Integer) = ntuple(i -> dest(emitctx, i - 1), n)

"""
    maybedest(emitctx, i) -> resource or nothing

Element `i` of a multi-output op's result where the export declared one.

torch returns four values from flash attention and two from
`max_pool2d_with_indices`, and a graph that reads only the first declares only
the first — `declare!` gives a resource to each buffer the graph HAS. The
interpreted path fabricated the others with `similar(out, 0)`, which is a real
allocation standing in for something nothing reads; `nothing` says the same
thing and costs nothing.
"""
maybedest(emitctx::EmitCtx, i::Integer) =
    get(emitctx.res, "$(emitctx.outid[])#$(i)", nothing)

"""
    destor(emitctx, i, T, dims) -> resource

Element `i` of a multi-output op's result, or a TRANSIENT of that shape where the
export declared none.

A kernel that writes a result needs somewhere to put it whether or not the graph
reads it: `layernorm_kernel!` always writes the mean and the reciprocal standard
deviation, and `bnstats!` always writes both of its. `maybedest` is for the
results an emit can simply not produce; this is for the ones a kernel produces
anyway, and then they are scratch the placer aliases like any other transient.

Written out rather than as `something(maybedest(...), scratch(...))`, because
`something` evaluates BOTH arguments: the scratch was declared even when the
export had a destination, and a transient nothing then passes to a pass is one
`Liveness` refuses by name. It took `verifygraph`'s `keepall` to fire -- there,
every result has a destination -- but the leak was not conditional on that: any
graph that reads a layer norm's mean would have hit it.
"""
function destor(emitctx::EmitCtx, i::Integer, ::Type{T}, dims::Dims) where {T}
    d = maybedest(emitctx, i)
    d === nothing || return d
    return scratch(emitctx, T, dims...)
end

"""
    scratch(ctx, T, dims...) -> TransientBuffer

An op's own working buffer, declared into the graph.

Scratch appears in no ATen graph: the export is at torch granularity, and a
split-K accumulator or a transposed copy of `q` is a property of our kernels.
Declared here, its liveness is whatever its uses say, so the placer aliases it
against the whole graph like any other transient rather than only within the op
that asked for it.
"""
scratch(emitctx::EmitCtx, ::Type{T}, dims::Integer...) where {T} =
    M.Transient.Buffer(emitctx.g, T, map(Int, dims))

"""
A SwiGLU nobody computed: the two strided halves of the stacked up projection,
which the first ConvRot pass reads in place of the product. `H` is the type the
product would have had, and so the type the SwiGLU rounds to.
"""
struct SwiGLUHalves{H,P,Q}
    gate::P
    up::Q
    # 1-based offsets into the flat parents, and the stride between columns.
    gb::Int64
    ub::Int64
    gcol::Int64
    ucol::Int64
    dims::Tuple{Int,Int}
end

Base.size(h::SwiGLUHalves) = h.dims
Base.size(h::SwiGLUHalves, d::Integer) = h.dims[d]
Base.length(h::SwiGLUHalves) = prod(h.dims)
Base.eltype(::SwiGLUHalves{H}) where {H} = H

"""Declare the radix-4 regular-Hadamard ConvRot transform — see
[`convrot_pass_kernel!`](@ref) for why it is two passes and not one per stage."""
function convrot(emitctx::EmitCtx, input, group_size::Integer; name::AbstractString="convrot",
                 out = scratch(emitctx, eltype(input), size(input)...))
    # `out` may be LONGER than `input`: a `K x NP` buffer whose first `N`
    # columns take the result, which is the same linear index a `K x N` one
    # would give them. The passes only touch `length(input)` elements.
    strides, sets, ndrange = convrot_passes(input, group_size)
    n = Int64(length(input))
    src = input
    for (i, S) in enumerate(strides)
        convrotpass!(emitctx, out, src, Val(S), sets, group_size, n, ndrange, "$name.$i")
        src = out
    end
    out
end

convrotpass!(emitctx::EmitCtx, out, src, ::Val{S}, sets, G, n, ndrange, name) where {S} =
    M.dispatch!(emitctx.g, convrot_pass_kernel!, (out, src, Val(S), Val(sets), Val(Int(G)), n),
                ndrange; group = 256, name)

# A SwiGLU is only ever the source of the FIRST pass, which is the stride-1 one.
function convrotpass!(emitctx::EmitCtx, out, src::SwiGLUHalves{H}, ::Val{1}, sets, G, n, ndrange,
                      name) where {H}
    # The kernel indexes in Int32 (see `convrot_swiglu_kernel!`), so the last
    # element either half reads has to be addressable in one.
    K, N = size(src)
    last = max(n, src.gb + (K - 1) + (N - 1) * src.gcol, src.ub + (K - 1) + (N - 1) * src.ucol)
    last <= typemax(Int32) || throw(ArgumentError(
        "ConvRot SwiGLU: index $last does not fit the kernel's Int32 addressing"))
    M.dispatch!(emitctx.g, convrot_swiglu_kernel!,
                (out, src.gate, src.up, Int32(src.gb), Int32(src.ub), Int32(src.gcol),
                 Int32(src.ucol), Val(H), Val(K), Val(sets), Val(Int(G)), Int32(n)),
                ndrange; group = 256, name)
end

"""
    swigluhalves(emitctx, op, H, K) -> SwiGLUHalves | nothing

The `K x N` SwiGLU of `op`'s first two inputs, uncomputed. `nothing` unless
both halves are strided windows whose first axis is a run of exactly `K`
elements, with at most one further non-singleton axis.
"""
function swigluhalves(emitctx::EmitCtx, op::Op, ::Type{H}, K::Integer) where {H}
    sg = stridedoperand(emitctx, op.ins[1])
    su = stridedoperand(emitctx, op.ins[2])
    (sg === nothing || su === nothing || sg.dims != su.dims) && return nothing
    d = sg.dims
    (length(d) >= 2 && d[1] == K && sg.strides[1] == 1 && su.strides[1] == 1) || return nothing
    all(==(1), d[3:end]) || return nothing
    SwiGLUHalves{H,typeof(swiglustridedflat(sg.parent)),typeof(swiglustridedflat(su.parent))}(
        swiglustridedflat(sg.parent), swiglustridedflat(su.parent),
        Int64(sg.offset + 1), Int64(su.offset + 1),
        Int64(sg.strides[2]), Int64(su.strides[2]), (Int(K), Int(d[2])))
end

"""
    convrotinput(emitctx, op, caps, out, A, B, bias) -> (rotated, padded)

`B` rotated for the packed product of `A`, and the `K x NP` buffer it was
rotated into when that product pads its columns (`nothing` when it does not).
`B` is an operand or a [`SwiGLUHalves`](@ref).

The rotation goes straight into the padded buffer, where there is one: a
separate `padB` pass re-read and re-wrote all of it, 0.43 ms a product at
Qwen-Image 2.1's `4096 x 4118` and 1.29 at the `12288 x 4118` down projection,
four products a layer. Its pad columns are never written. Output column `j`
reads column `j` of `B` and nothing else, and the output's own pad columns are
discarded (see `paddedcolumns`), so whatever the pad holds cannot reach a
result; zeroing it was 128 more dispatches a step.
"""
function convrotinput(emitctx::EmitCtx, op::Op, caps, out, A::ConvRotQInt8Matrix, B, bias)
    K, N = size(B, 1), size(B, 2)
    NP = q8gemm_columns(N)
    if N > 1 && !q8small_applicable(size(A, 1), K, N) && NP != N &&
       bias === nothing && eltype(B) === Float16 &&
       (q8gemm_pipelined_tile(caps, eltype(out), size(A, 1), K, NP) !== nothing ||
        q8gemm_tiling(caps, eltype(out), size(A, 1), K, NP) !== nothing)
        padded = scratch(emitctx, Float16, K, NP)
        convrot(emitctx, B, A.group_size; name = "$(op.id).convrot", out = padded)
        return M.viewof(padded, (K, N)), padded
    end
    convrot(emitctx, B, A.group_size; name = "$(op.id).convrot"), nothing
end

"""
The draws `emitgraph` declares itself, instead of dispatching to [`emitop!`](@ref).

They need the `NoiseSource` the caller passed, and `emitop!` takes an op and a
tag and nothing else. Named once because [`coverage`](@ref) has to agree about
them: an op handled here has no `emitop!` arm and is covered all the same, and a
`coverage` that did not know that would report the declared path as incomplete
for every graph with a stochastic node in it.
"""
const NOISEOPS = ("rand.default", "randn.default", "rand_like.default",
                  "randn_like.default")

"""Declare a fresh uniform or normal draw that remains fresh under replay."""
function emitnoise!(emitctx::EmitCtx, op::Op, noise::RandomNoise)
    out = dest(emitctx)
    # The state belongs to the recorded plan, just like its input/output
    # buffers. It cannot be transient: a transient's bytes may alias another
    # value between this op and the next replay.
    state = M.Buffer(emitctx.dev, rand(noise.rng, UInt32, 1))
    push!(emitctx.owned, state)
    M.dispatch!(emitctx.g, rngadvance_kernel!, (state,), 1;
                group = 1, name = "$(op.id)/advance")
    normal = op.aten in ("randn.default", "randn_like.default")
    M.dispatch!(emitctx.g, randomfill_kernel!, (out, state, Val(normal)), length(out);
                name = op.id)
    return out
end

"""The fallback, so an unported op says which one it is rather than failing four
frames down in `dispatch!`."""
emitop!(emitctx::EmitCtx, op::Op, ::Val{A}) where {A} = error(
    "DNNKernels.emitop!: no emit method for `$(op.aten)` (op $(op.id)). The op " *
    "declares its dispatches instead of launching them; see `emit.jl` for the " *
    "patterns and `runop!` for the host-side reference.")

# ── elementwise, as a dispatch ────────────────────────────────────────────────
#
# `runop!` wrote these as `emit(ctx, Base.broadcasted(f, xs...))`, which returned
# the `Broadcasted` itself when `fuse.jl` said the value was consumed exactly once
# — so the fused kernel was generated at the CONSUMER's launch, pairwise, by
# GPUArrays' broadcast machinery. That is why SAM 2's encoder showed one
# `fused.elementwise` op and 1014 broadcast dispatches.
#
# The fusion DECISION was always static (`fuseops` at model build). What was at
# run time was the codegen. Declared, there is nothing to defer: the group is
# known, so it emits one dispatch.
#
# The kernel is `ew!` from `kernels/elementwise.jl`: macro-free, ONE method over
# a tuple of operands, taking the output shape and each operand's effective
# strides as plain arguments. So broadcast is not GPUArrays' either: it is
# `bcindex` over strides computed at emit time from shapes the
# graph already states, which is what lets NeuralLUT's `(1, 1, 1, 1, 3)` factor
# meet its `(33, 33, 33, 3, 3)` LUT with no materialised copy and no second
# dispatch.

"""
    elementwise!(ctx, op, f, ins...) -> resource

One pass, one dispatch: `dest(ctx) .= f.(ins...)`.

`f` is an argument rather than a type parameter of a wrapper, so a closure over
scalars, leaky ReLU's slope or an epsilon, needs no operand of its own.

Nothing here says what it touches. `ew!` stores through its first argument and
reads through the operand tuple, and that is read off the kernel body by
`Mantle.argument_usage` — so the destination is written, the operands are only
read, and two ops that read the same weight do not serialise against each other.
"""
function elementwise!(emitctx::EmitCtx, op::Op, f, ins...)
    out = dest(emitctx)
    od = size(out)
    length(out) == 0 && return out      # see `mapbody!`
    ops, sts = operandtuples(od, ins)
    return ewdispatch!(emitctx, out, od, ops, sts, f; name = op.id)
end

"""
    ewdispatch!(ctx, out, od, ops, sts, f; name) -> out

Declare one elementwise pass: `out .= f.(ops...)` read through `sts`.

[`ew32!`](@ref) wherever every index it forms fits `Int32`, which is the whole
point of it, and the 64-bit [`ew!`](@ref) past that. EVERY elementwise dispatch
goes through here — the bias and activation the GEMM path peels off, the
`self`-copy `slice_scatter` and `index_put` start from, the batch-norm
reciprocal — so the choice cannot differ by caller.

Strides are non-negative here (`bcstrides` and `stridedwindow` both give 0 for a
broadcast axis and nothing negative), so the largest index is the one the last
element reads.
"""
function ewdispatch!(emitctx::EmitCtx, out, od::Dims, ops::Tuple, sts::Tuple, f;
                     name::AbstractString)
    n = prod(od)
    if n <= typemax(Int32) && length(ops) == 2
        dense1, dense2 = densestrides(od, sts[1]), densestrides(od, sts[2])
        function biasaxis(st)
            axes = [k for k in eachindex(od) if od[k] > 1 && st[k] != 0]
            length(axes) == 1 && st[only(axes)] == 1 ? only(axes) : nothing
        end
        d1, d2 = biasaxis(sts[1]), biasaxis(sts[2])
        if dense1 && d2 !== nothing
            M.dispatch!(emitctx.g, axisbias!,
                        (out, ops[1], ops[2], f, Val(false),
                         Val(prod(od[1:d2-1]; init=1)), Val(od[d2]), Int32(n)), n; name)
            return out
        elseif dense2 && d1 !== nothing
            M.dispatch!(emitctx.g, axisbias!,
                        (out, ops[2], ops[1], f, Val(true),
                         Val(prod(od[1:d1-1]; init=1)), Val(od[d1]), Int32(n)), n; name)
            return out
        end
    end
    if n <= typemax(Int32) && all(st -> densestrides(od, st), sts)
        M.dispatch!(emitctx.g, denseew!, (out, ops, f, Int32(n)), n; name)
        return out
    end
    hi(st) = 1 + sum((od[k] - 1) * st[k] for k in eachindex(od); init = 0)
    if n <= typemax(Int32) && all(st -> hi(st) <= typemax(Int32), sts)
        M.dispatch!(emitctx.g, ew32!,
                    (out, M.broadcastextents(od), ops,
                     map(st -> map(Int32, st), sts), f, Int32(n)), n; name)
    else
        M.dispatch!(emitctx.g, ew!, (out, od, ops, sts, f), n; name)
    end
    return out
end

"""
The operands and their effective strides, as the two tuples [`ew!`](@ref) walks
in step.

One kernel over any number of operands, rather than one per arity. What that
needs from core is a `::Tuple` method on `resolve` and `storage`, so a nested
tuple of resources reaches the kernel resolved, and `devicepointeroffsets` not
counting a tuple as a level of nesting, so a `resize!` under a recorded plan
finds the operands' addresses (`Mantle.nestinglevels`).
"""
operandtuples(od::Dims, ::Tuple{}) = ((), ())
function operandtuples(od::Dims, ins::Tuple)
    x = first(ins)
    isresource(x) || error(
        "DNNKernels: elementwise operand of type $(typeof(x)) has no bytes to " *
        "index. A host scalar belongs in the function, as `Base.Fix2(f, x)`, " *
        "rather than in the operand list; `binary!` is where that is decided.")
    ops, sts = operandtuples(od, Base.tail(ins))
    if x isa StridedOperand
        w = stridedwindow(x, od)
        w === nothing || return ((w[1], ops...), (w[2], sts...))
        error("DNNKernels: a strided operand of $(x.dims) cannot be read at an " *
              "output shape of $(od). `strideview(ctx, op, pos, od)` returns " *
              "one only where `stridedwindow` accepts it, so this is a caller " *
              "that asked without the output shape.")
    end
    return ((x, ops...), (bcstrides(od, size(x)), sts...))
end

"""
    stridedwindow(s, od) -> (resource, strides) or nothing

`s` as something [`ew!`](@ref) can index, and the strides to read it with.

`ew!` addresses each operand as `operand[bcindex(lin, od, strides)]` — a linear
index built from the OUTPUT coordinates — so an operand needs no shape of its
own, only a base and one stride per output axis. The base is a ONE-DIMENSIONAL
window over the root, which is what folds the descriptor's offset in without the
kernel taking an offset at all.

Broadcast exactly as `bcstrides` does it for a dense operand, because `ew!`
cannot tell the two apart: leading-aligned, stride 0 on an axis of extent 1
against a wider output and on an axis past the operand's rank. `nothing` where
the operand outranks the output, where an extent neither matches nor is 1, or
where the window would reach past the root, which is where the caller takes the
dense operand instead.
"""
function stridedwindow(s::StridedOperand, od::Dims)
    length(od) >= length(s.dims) || return nothing
    st = ntuple(length(od)) do k
        k > length(s.dims) ? 0 :
            s.dims[k] == od[k] ? s.strides[k] : s.dims[k] == 1 ? 0 : -1
    end
    any(<(0), st) && return nothing
    span = 1 + sum((od[k] - 1) * st[k] for k in eachindex(od); init = 0)
    s.offset + span <= length(s.parent) || return nothing
    return (M.viewof(s.parent, (span,); offset = s.offset), st)
end

"""
Whether an operand is MEMORY, as opposed to a host scalar.

Three things qualify and the third is easy to miss: a `Buffer` or a
`Transient.Buffer`, a `ResourceView` of one, and a plain device array, which is
what a WEIGHT is. `Model` uploads weights with `KA.allocate`, so they are not
Mantle resources; `use` interns them all the same, which is Mantle fencing bytes
it did not place.

Asking only about `Resource`/`ResourceView` said no to every weight, and the
consequence was not an error: `binary!` read that as "host scalar", bound a
3x3x33x33x33 LUT into a closure with `Fix2`, and the kernel failed to compile
with `unsupported call to jl_alloc_genericmemory_unchecked` — a broadcast inside
the kernel, four frames from anything naming a weight.
"""
isresource(x) = x isa M.Resource || x isa M.ResourceView || x isa AbstractArray
# A [`StridedOperand`](@ref) is memory too: a root, an offset into it and a
# stride per axis. `operandtuples` turns it into the window `ew!` indexes.
isresource(::StridedOperand) = true

"""
    binary!(ctx, op, f) -> resource

A two-operand op, with a scalar side bound into `f` if it has one.

`mul.Tensor` can be given a tensor and a number, and a kernel argument has to
have bytes to index, so the number goes into the function rather than into the
operand list. `Fix1`/`Fix2` put it in the closure's TYPE, so it costs no
argument and no memory.
"""
function binary!(emitctx::EmitCtx, op::Op, f0)
    # Strided where the operand is a view `ew!` can index in place: a residual
    # add reads a permute of its producer, and materialising that is a pass over
    # every element to read every element once.
    od = size(dest(emitctx))
    sa = strideview(emitctx, op, 1, od)
    sb = strideview(emitctx, op, 2, od)
    a = sa === nothing ? operand(emitctx, op, 1) : sa
    b = sb === nothing ? operand(emitctx, op, 2) : sb
    # The FOLDED ACTIVATION, composed into the same closure so it stays one pass.
    #
    # `foldrelu` folds a relu into `convolution.default` **or `add.Tensor`**, and
    # only the convolution and `addmm` emits read `act`. So every relu folded
    # into an add was dropped: the result was finite, the right shape and dtype,
    # and differed from the reference only where the sum was negative. Found by
    # `tools/two_route_parity.jl` on MatAnyone's `add_94` -- interpreted min 0.0
    # against declared min -2.68 -- and `foldrelu`'s own note says which adds
    # those are: "a residual block ends `add(conv, skip) -> relu`, so the relus
    # on the largest feature maps follow an *add*", 36 of them.
    #
    # Composed and not a second dispatch, because that is what folding bought.
    g = actfn(Symbol(get(op.attrs, "act", "none")))
    f = g === identity ? f0 : (x, y) -> g(f0(x, y))
    # A strict tiled route for the positional-embedding add: two equally
    # transposed planes, fp16 + fp32 -> fp32.  The windows incorporate view
    # offsets, while `transposecastshape` proves that each remaining plane is
    # dense and that the same M/N decomposition describes both operands.
    if f0 === (+) && g === identity && eltype(dest(emitctx)) === Float32 &&
       a isa StridedOperand && b isa StridedOperand &&
       ((eltype(a) === Float16 && eltype(b) === Float32) ||
        (eltype(a) === Float32 && eltype(b) === Float16))
        wa, wb = stridedwindow(a, od), stridedwindow(b, od)
        if wa !== nothing && wb !== nothing
            ta = fronttransposeshape(od, wa[2])
            tb = fronttransposeshape(od, wb[2])
            if ta !== nothing && ta == tb
                mrows, ncols, nbatch = ta
                ah, bh = eltype(a) === Float16 ? (wa[1], wb[1]) : (wb[1], wa[1])
                out = dest(emitctx)
                M.dispatch!(emitctx.g, transposeadd_f16_f32_f32!,
                            (out, ah, bh, Int32(mrows), Int32(ncols)),
                            (32 * cld(ncols, 32), 4 * cld(mrows, 32), nbatch);
                            group = (32, 4, 1), name = op.id)
                return out
            end
        end
    end
    # One transposed feature plane plus one plane already in destination order.
    # Both are fp16 and the sum rounds once, exactly like the generic add.
    if f0 === (+) && g === identity && eltype(dest(emitctx)) === Float16 &&
       isresource(a) && isresource(b) &&
       eltype(a) === Float16 && eltype(b) === Float16 &&
       (a isa StridedOperand || b isa StridedOperand)
        wa = a isa StridedOperand ? stridedwindow(a, od) : (a, bcstrides(od, size(a)))
        wb = b isa StridedOperand ? stridedwindow(b, od) : (b, bcstrides(od, size(b)))
        if wa !== nothing && wb !== nothing
            ta, tb = fronttransposeshape(od, wa[2]), fronttransposeshape(od, wb[2])
            chosen = ta !== nothing && densestrides(od, wb[2]) ? (ta, wa[1], wb[1]) :
                     tb !== nothing && densestrides(od, wa[2]) ? (tb, wb[1], wa[1]) : nothing
            if chosen !== nothing
                shape, transposed, dense = chosen
                mrows, ncols, nbatch = shape
                out = dest(emitctx)
                M.dispatch!(emitctx.g, transposeadd_f16_dense_f16!,
                            (out, transposed, dense, Int32(mrows), Int32(ncols)),
                            (32 * cld(ncols, 32), 4 * cld(mrows, 32), nbatch);
                            group = (32, 4, 1), name = op.id)
                return out
            end
        end
    end
    isresource(a) && isresource(b) && return elementwise!(emitctx, op, f, a, b)
    isresource(a) && return elementwise!(emitctx, op,
        Base.Fix2(f, kernelnumber(emitctx, b)), a)
    isresource(b) && return elementwise!(emitctx, op,
        Base.Fix1(f, kernelnumber(emitctx, a)), b)
    error("DNNKernels: `$(op.aten)` (op $(op.id)) has a host scalar on both " *
          "sides, so it is a constant and `constfold` should have removed it.")
end

# ── the ops ──────────────────────────────────────────────────────────────────

emitop!(emitctx::EmitCtx, op::Op, ::Val{Symbol("mul.Tensor")}) = binary!(emitctx, op, *)
emitop!(emitctx::EmitCtx, op::Op, ::Val{Symbol("mul.Scalar")}) = binary!(emitctx, op, *)
# `x + 1` with the 1 in the schema: FLUX.2's `(1 + scale) * norm(x)` modulation.
emitop!(emitctx::EmitCtx, op::Op, ::Val{Symbol("add.Scalar")}) = binary!(emitctx, op, +)
emitop!(emitctx::EmitCtx, op::Op, ::Val{Symbol("div.Tensor")}) = binary!(emitctx, op, /)

"""
    bufferuses(aten, id) -> Int

How many times `id` is READ in this graph: once per op that names it as an input,
once per view declared over it, and once for being a graph output.

A view is the reason this counts more than `ins`. `permute_37` is a permuted view
of `add_398` and `_to_copy_55` reads the view, so `add_398` never appears in that
op's `ins` at all — and a fusion that asked only about `ins` concluded it had one
reader when it had three. Same three terms `foldconvpad` counts, for the same
reason: a rewrite that drops or moves a buffer's producer has to know about every
read, not every direct one.
"""
function bufferuses(aten::Graph, id::AbstractString)
    n = 0
    for op in aten.ops, i in op.ins
        i == id && (n += 1)
    end
    for (_, b) in aten.buffers
        b.of == id && (n += 1)
    end
    for o in aten.outputs
        o == id && (n += 1)
    end
    return n
end

"""
    deferrednorm(aten, op) -> Op | Nothing

The `native_layer_norm` an `add.Tensor` may be deferred into, or `nothing`.

Two conditions, and the second is the one that was missing. The norm must read the
sum as its own first input, and it must be the sum's ONLY reader — counted by
[`bufferuses`](@ref), so a view counts and so does being a graph output.

The fused kernel does store the sum, but it stores it where the NORM sits in the
order. MatAnyone's `readout_query` has `add_398` read by `add_403` at pass 147 and,
through the view `permute_37`, by `_to_copy_55` at 160, while the norm that would
have computed it is pass 197. Those two read a buffer nothing had written. Zeros
make that look like an answer, which is why it survived: it is invisible until the
memory holds something else, and on Metal -- where the placer had given those bytes
to another transient -- MatAnyone's whole matte came back NaN.

A predicate of its own rather than two clauses in the emit so a test can ask it of
the shipped graphs without a device.
"""
function deferrednorm(aten::Graph, op::Op)
    norms = [x for x in aten.ops
             if x.aten == "native_layer_norm.default" && !isempty(x.ins) &&
                x.ins[1] == op.out]
    length(norms) == 1 || return nothing
    bufferuses(aten, op.out) == 1 || return nothing
    return only(norms)
end

function emitop!(emitctx::EmitCtx, op::Op, ::Val{Symbol("add.Tensor")})
    # Fuse only a direct add -> norm edge.  Extending this through view aliases
    # catches the 91 transformer residuals, but those sums must still be stored
    # for the later skip and then read by the norm's variance/output passes: it
    # removes a dispatch, not a memory stream.  On the recorded Lava plan that
    # version was 1.00 ms slower over 80 alternating runs.  Timing the two old
    # passes as separate recordings falsely made it look faster by charging the
    # old path an extra submit and synchronize.
    #
    # And only when that norm is the sum's ONLY reader. The fused kernel does store
    # the sum, but it stores it where the NORM is in the order, which can be a long
    # way after another reader: MatAnyone's `readout_query` has `add_398` read by
    # `add_403` at pass 147 and by `_to_copy_55` at 160 — through the view
    # `permute_37`, which is how they hid from a check on `ins` alone — and the norm
    # that computes it is pass 197. Those two read a buffer nothing had written yet.
    # Zeros make that look like an answer, so it is invisible until the memory holds
    # something else: on Metal, where the placer had given those bytes to another
    # transient, MatAnyone's whole matte came back NaN.
    #
    # Counted the way `foldconvpad` counts a sole reader — every op input, every
    # VIEW declared over the buffer, and the graph's own outputs — because all three
    # are reads the deferral would be wrong about.
    norm = deferrednorm(emitctx.aten, op)
    if norm !== nothing
        n = prod(ints(norm.attrs["arg1"]))
        sg = M.caps(emitctx.dev).subgroup
        rowsg = layernormwg(n)
        if sg > 0 && rowsg <= sg && sg % rowsg == 0
            a, b = operand(emitctx, op, 1), operand(emitctx, op, 2)
            out = dest(emitctx)
            if isresource(a) && isresource(b) && size(a) == size(out) && size(b) == size(out)
                emitctx.res["#deferred-add#$(op.out)"] = (out, a, b)
                return out
            end
        end
    end
    binary!(emitctx, op, +)
end

"""
`aten::clone`, which is a copy.

ONE pass, from wherever the elements are: a clone of a permuted view is a
`stridedcopy!` off the root, where materialising the view first and copying that
is two passes over the same bytes. SAM 2's encoder has 90 of these pairs.

Otherwise `identity` over one operand, which is the same dispatch as any other
elementwise op.
"""
function emitclone!(emitctx::EmitCtx, op::Op)
    get(emitctx.res, "#fused-window-clone#$(op.id)", false) === true &&
        return dest(emitctx)
    s = strideview(emitctx, op, 1)
    out = dest(emitctx)
    (s === nothing || size(s) != size(out)) &&
        return elementwise!(emitctx, op, identity, operand(emitctx, op, 1))
    stridedcopydispatch!(emitctx, out, size(out), s.parent, s.strides, s.offset;
                         name = op.id)
    return out
end

emitop!(emitctx::EmitCtx, op::Op, ::Val{Symbol("clone.default")}) =
    emitclone!(emitctx, op)

function emitop!(emitctx::EmitCtx, op::Op, ::Val{Symbol("leaky_relu.default")})
    x = operand(emitctx, op, 1)
    s = eltype(dest(emitctx))(something(get(op.attrs, "arg1", nothing), 0.01))
    # The slope is captured, so it travels in the closure and not as an operand.
    elementwise!(emitctx, op, v -> v >= zero(v) ? v : s * v, x)
end

# ── one function of one operand ──────────────────────────────────────────────
#
"""
The one operand of a unary op, strided where [`ew!`](@ref) can index it in place.
"""
function unaryoperand(emitctx::EmitCtx, op::Op)
    s = strideview(emitctx, op, 1, size(dest(emitctx)))
    return s === nothing ? operand(emitctx, op, 1) : s
end

# From `UNARY_FUSED`, the same table `runop!` generated its methods from and
# `fusedfunc` reads to build a `FusedOp`. Read a third time here rather than
# listed again: two lists for one fact took about an hour to diverge the first
# time, when a fusion emitting `x -> inv(sqrt(x))` was not the `rsqrt.default`
# anybody had tested.
for (name, f) in UNARY_FUSED
    # `infloat`: a float-valued entry in that table promotes an INTEGER operand
    # through `float(x)`, and `float(::Int64)` is `Float64` — a kernel argument no
    # GPU here wants and one Metal cannot compile at all. It computes in the
    # destination's own float type instead, which is the dtype torch gives the op.
    @eval function emitop!(emitctx::EmitCtx, op::Op, ::Val{Symbol($name)})
        x = unaryoperand(emitctx, op)
        elementwise!(emitctx, op, infloat($f, eltype(dest(emitctx)), eltype(x)), x)
    end
end

"""
`aten::sub.Tensor(a, b, alpha)`, which is `a - alpha * b`.

`alpha` defaults to 1, and when it is 1 the multiply is not emitted at all --
the closure is `-` itself, so the kernel is the same one `add.Tensor` compiles.
"""
function emitop!(emitctx::EmitCtx, op::Op, ::Val{Symbol("sub.Tensor")})
    k = alpha(op)
    return k == 1 ? binary!(emitctx, op, -) :
                    binary!(emitctx, op, (x, y) -> x - k * y)
end

emitop!(emitctx::EmitCtx, op::Op, ::Val{Symbol("eq.Scalar")}) = binary!(emitctx, op, ==)
# `ge`/`le` in both spellings and `bitwise_and`, which is `logical_and` on a
# `Bool` tensor and the same kernel either way. `binary!` picks the arity: a host
# scalar on one side becomes a `Fix1`/`Fix2` in the closure and not an operand.
emitop!(emitctx::EmitCtx, op::Op, ::Val{Symbol("ge.Tensor")}) = binary!(emitctx, op, >=)
emitop!(emitctx::EmitCtx, op::Op, ::Val{Symbol("ge.Scalar")}) = binary!(emitctx, op, >=)
emitop!(emitctx::EmitCtx, op::Op, ::Val{Symbol("le.Tensor")}) = binary!(emitctx, op, <=)
emitop!(emitctx::EmitCtx, op::Op, ::Val{Symbol("le.Scalar")}) = binary!(emitctx, op, <=)
emitop!(emitctx::EmitCtx, op::Op, ::Val{Symbol("bitwise_and.Tensor")}) =
    binary!(emitctx, op, &)
# `gt`/`lt` against a scalar. `binary!` reads the operand positionally, so the
# scalar arrives from `attrs` and travels in the closure, not as an operand.
emitop!(emitctx::EmitCtx, op::Op, ::Val{Symbol("gt.Scalar")}) = binary!(emitctx, op, >)
emitop!(emitctx::EmitCtx, op::Op, ::Val{Symbol("lt.Scalar")}) = binary!(emitctx, op, <)
emitop!(emitctx::EmitCtx, op::Op, ::Val{Symbol("gt.Tensor")}) = binary!(emitctx, op, >)
emitop!(emitctx::EmitCtx, op::Op, ::Val{Symbol("lt.Tensor")}) = binary!(emitctx, op, <)
emitop!(emitctx::EmitCtx, op::Op, ::Val{Symbol("logical_and.default")}) =
    binary!(emitctx, op, &)

"""
`aten::_to_copy`, a dtype conversion as one elementwise pass.

Which conversion is `castfn`'s. Both routes ask that one function, so neither
can round, truncate or saturate differently from the other.
"""
function emitop!(emitctx::EmitCtx, op::Op, ::Val{Symbol("_to_copy.default")})
    # A cast already walks every output element, so let that walk address a
    # view directly. Materialising a permute first is a complete extra pass over
    # the same bytes; SAM 2's `permute_22 -> _to_copy_598` moved 37.7 MiB twice.
    # `strideview(..., od)` proves that ew32 can express the window and falls
    # back to the ordinary dense operand for every view it cannot.
    out = dest(emitctx)
    s = strideview(emitctx, op, 1, size(out))
    if s !== nothing && eltype(s.parent) === Float32 && eltype(out) === Float16
        tshape = transposecastshape(size(out), strides(s), s.offset)
        if tshape !== nothing
            mrows, ncols, nbatch = tshape
            M.dispatch!(emitctx.g, transposecast_f32_f16!,
                        (out, s.parent, Int32(mrows), Int32(ncols)),
                        (32 * cld(ncols, 32), 4 * cld(mrows, 32), nbatch);
                        group = (32, 4, 1), name = op.id)
            return out
        end
    end
    s === nothing || return elementwise!(emitctx, op,
        castfn(eltype(out), eltype(s.parent)), s)
    a = operand(emitctx, op, 1)
    return elementwise!(emitctx, op, castfn(eltype(out), eltype(a)), a)
end

"""
`aten::clamp` with either bound optional, and either bound possibly symbolic --
the iSTFT clamps an index against the frame count, so a bound becomes a function
of the sequence length once the graph is length-generic.

The bounds travel in the CLOSURE and not as operands: they are host scalars, and
a kernel argument has to have bytes to index. `clampbounds` keeps them in the
operand's own type when that type is an integer, because a `Float32` bound
promotes the result and storing that into an integer destination is a `convert`
with an `InexactError` path -- a throw inside a kernel, whose exception
allocation is a hostcall on AMDGPU and dead code the compiler still emits
everywhere else.
"""
function emitop!(emitctx::EmitCtx, op::Op, ::Val{Symbol("clamp.default")})
    x = operand(emitctx, op, 1)
    l, h = clampbounds(eltype(x), emitctx.dims, get(op.attrs, "arg1", nothing),
                       get(op.attrs, "arg2", nothing))
    return elementwise!(emitctx, op, v -> clamp(v, l, h), x)
end

"""
`aten::where.self(cond, a, b)`, as one three-operand pass.

A zero VALUE is captured and not the type: a closure capturing `T` has a
`Type{Float32}` field, which is not isbits, and a kernel cannot take a
non-bitstype argument. Either branch may also be a host scalar, which `binary!`
handles for two operands and this does for three.
"""
function emitop!(emitctx::EmitCtx, op::Op, ::Val{Symbol("where.self")})
    c = operand(emitctx, op, 1)
    a = operand(emitctx, op, 2)
    b = operand(emitctx, op, 3)
    z = zero(eltype(dest(emitctx)))
    isresource(a) && isresource(b) &&
        return elementwise!(emitctx, op, (p, x, y) -> ifelse(p, oftype(z, x), oftype(z, y)),
                            c, a, b)
    isresource(a) && return elementwise!(emitctx, op,
        (p, x) -> ifelse(p, oftype(z, x), oftype(z, b)), c, a)
    isresource(b) && return elementwise!(emitctx, op,
        (p, y) -> ifelse(p, oftype(z, a), oftype(z, y)), c, b)
    return elementwise!(emitctx, op, p -> ifelse(p, oftype(z, a), oftype(z, b)), c)
end

"""
`full`, `full_like` and `empty.memory_format`: a constant into the declared
buffer.

`empty` leaves the contents undefined in torch, so zeroing is a legal
implementation and the only one under which a graph that wrongly reads the
result fails the same way twice instead of intermittently. SAM 2's decoder uses
it for the `(1, 0, 256)` tensor concatenated onto the sparse embeddings when
there are no boxes, where there is nothing to fill either way.

The VALUE can be symbolic, not just the shape: a graph that materialises its own
sequence length writes `full((1,), t)`.
"""
function emitfill!(emitctx::EmitCtx, op::Op, v; name = op.id)
    out = dest(emitctx)
    # See `mapbody!`: an empty result needs no pass, and `empty.memory_format`
    # is where they come from.
    length(out) == 0 && return out
    M.dispatch!(emitctx.g, M.fill_kernel!, (out, convert(eltype(out), v)), length(out);
                name)
    return out
end

emitop!(emitctx::EmitCtx, op::Op, ::Val{Symbol("full.default")}) =
    emitfill!(emitctx, op, numattr(emitctx.dims, op.attrs["arg1"]))
emitop!(emitctx::EmitCtx, op::Op, ::Val{Symbol("full_like.default")}) =
    emitfill!(emitctx, op, numattr(emitctx.dims, op.attrs["arg1"]))
emitop!(emitctx::EmitCtx, op::Op, ::Val{Symbol("empty.memory_format")}) =
    emitfill!(emitctx, op, 0)
# A 0-d tensor holding one number, which is the same fill over one element.
emitop!(emitctx::EmitCtx, op::Op, ::Val{Symbol("scalar_tensor.default")}) =
    emitfill!(emitctx, op, numattr(emitctx.dims, op.attrs["arg0"]))

"""Torch remainder takes the divisor's sign (`mod`, not Julia's `rem`)."""
emitop!(emitctx::EmitCtx, op::Op, ::Val{Symbol("remainder.Scalar")}) =
    elementwise!(emitctx, op,
                 Base.Fix2(mod, numattr(emitctx.dims, op.attrs["arg1"])),
                 operand(emitctx, op, 1))

"""Complex phase, using the quadrant-correct two-argument arctangent."""
emitop!(emitctx::EmitCtx, op::Op, ::Val{Symbol("angle.default")}) =
    elementwise!(emitctx, op, z -> atan(imag(z), real(z)),
                 operand(emitctx, op, 1))

"""`aten::pow.Scalar`: a scalar base to the power of each element, as in a
sinusoidal position encoding's `temperature ** (2i / d)`."""
emitop!(emitctx::EmitCtx, op::Op, ::Val{Symbol("pow.Scalar")}) =
    elementwise!(emitctx, op, Base.Fix1(^, kernelnumber(emitctx, operand(emitctx, op, 1))), operand(emitctx, op, 2))

"""
`aten::pow.Tensor_Scalar`, with the small integer exponents written out.

`x^2` as a multiply rather than a call to `pow` is not a micro-optimisation on a
GPU: `pow` is a library call with a branchy implementation, and the exponent is
a host scalar so the specialisation is free. Anything else goes through `^`.
"""
function emitop!(emitctx::EmitCtx, op::Op, ::Val{Symbol("pow.Tensor_Scalar")})
    a = operand(emitctx, op, 1)
    e = operand(emitctx, op, 2)
    if e isa Real && isinteger(e)
        n = Int(e)
        n == 1 && return elementwise!(emitctx, op, identity, a)
        n == 2 && return elementwise!(emitctx, op, x -> x * x, a)
        n == 3 && return elementwise!(emitctx, op, x -> x * x * x, a)
        n == -1 && return elementwise!(emitctx, op, inv, a)
        return elementwise!(emitctx, op, x -> intpow(x, n), a)
    end
    return elementwise!(emitctx, op, Base.Fix2(^, kernelnumber(emitctx, e)), a)
end

"""
`aten::gelu`, in whichever formulation the export asked for.

`approximate = "tanh"` selects the cheap one and torch's default is exact. Read
through `atenarg` because `approximate` is a keyword in almost every PyTorch
source that writes it, and picking the wrong formulation is a silent accuracy
change rather than an error. Both evaluate in `accum(T)` and round once, which is
what PyTorch does for a half tensor.
"""
function emitop!(emitctx::EmitCtx, op::Op, ::Val{Symbol("gelu.default")})
    f = String(atenarg(op, 1, "approximate", "none")) == "tanh" ? gelutanh : geluexact
    return elementwise!(emitctx, op, f, operand(emitctx, op, 1))
end

"""`aten::copy_`'s functional form: the SOURCE is what lands in the
destination, and the first argument is only there to give the shape."""
emitop!(emitctx::EmitCtx, op::Op, ::Val{Symbol("copy.default")}) =
    elementwise!(emitctx, op, identity, operand(emitctx, op, 2))

"""
`fused.elementwise` — the group [`fuseops`](@ref) collapses a chain of
elementwise ops into.

Its `FusedOp` is a plain callable, so it needs no kernel of its own: it is the
`f` of one `ew!` dispatch over the group's operands. Passing it as an argument is
the function barrier that keeps the per-element call static -- it comes out of a
`Dict{String,Any}`, so a body that read it inline would dispatch dynamically once
per element.
"""
emitop!(emitctx::EmitCtx, op::Op, ::Val{Symbol("fused.elementwise")}) =
    elementwise!(emitctx, op, kernelcallable(emitctx, op.attrs["fused"]),
                 map(i -> operand(emitctx, i), op.ins)...)

# ── repeat, and a reduction ──────────────────────────────────────────────────

"""
`aten::repeat`, as one gather into the planned buffer.

The source is padded with trailing singleton axes to the output's rank, which is
the declaration-time form of the `reshape` loop `runop!` ran: torch prepends
singleton dims when the repeat spec is longer than the rank, and a prepend in
torch's order is an append in the reversed one.
"""
function emitop!(emitctx::EmitCtx, op::Op, ::Val{Symbol("repeat.default")})
    a = operand(emitctx, op.ins[1])
    out = dest(emitctx)
    od = size(out)
    id = ntuple(k -> k <= ndims(a) ? size(a, k) : 1, length(od))
    M.dispatch!(emitctx.g, tilecopy!, (out, od, a, id), prod(od); name = op.id)
    return out
end

"""Materialise torch's overlapping sliding-window view as one declared pass."""
function emitop!(emitctx::EmitCtx, op::Op, ::Val{Symbol("unfold.default")})
    a = operand(emitctx, op, 1)
    out = dest(emitctx)
    d = jdim(Int(op.attrs["arg1"]), ndims(a))
    sz = Int(op.attrs["arg2"])
    step = Int(op.attrs["arg3"])
    size(out, 1) == sz || error(
        "DNNKernels: `unfold.default` (op $(op.id)) declares window $sz " *
        "but its leading output extent is $(size(out, 1)).")
    M.dispatch!(emitctx.g, unfoldcopy!,
                (out, size(out), a, size(a), Val(d), Val(step)), length(out);
                name = op.id)
    return out
end

# ── FFT ──────────────────────────────────────────────────────────────────────

"""Torch's FFT-normalisation enum as the scale fused into the final FFT pass."""
function fftscale(mode::Integer, n::Integer)
    mode == 0 && return 1f0
    mode == 1 && return inv(sqrt(Float32(n)))
    mode == 2 && return inv(Float32(n))
    error("DNNKernels: unknown torch FFT normalization mode $mode")
end

"""Declare torch's contiguous-axis, one-sided real FFT through Mantle."""
function emitop!(emitctx::EmitCtx, op::Op, ::Val{Symbol("_fft_r2c.default")})
    a = operand(emitctx, op, 1)
    out = dest(emitctx)
    dims = ints(op.attrs["arg1"])
    length(dims) == 1 || error(
        "DNNKernels: `_fft_r2c.default` (op $(op.id)) supports one transform axis")
    d = jdim(dims[1], ndims(a))
    d == 1 || error(
        "DNNKernels: `_fft_r2c.default` (op $(op.id)) requires the contiguous axis")
    Bool(get(op.attrs, "arg3", true)) || error(
        "DNNKernels: `_fft_r2c.default` (op $(op.id)) has no two-sided declared form")
    N = size(a, 1)
    iseven(N) || error(
        "DNNKernels: `_fft_r2c.default` (op $(op.id)) requires an even length, got $N")
    pdims = (N ÷ 2, Base.tail(size(a))...)
    packed = scratch(emitctx, ComplexF32, pdims...)
    spectrum = scratch(emitctx, ComplexF32, pdims...)
    M.rfft_dispatch!(emitctx.g, out, a, packed, spectrum;
                     scale = fftscale(Int(get(op.attrs, "arg2", 0)), N),
                     name = op.id)
    return out
end

"""Declare torch's inverse real FFT, including Hermitian extension."""
function emitop!(emitctx::EmitCtx, op::Op, ::Val{Symbol("_fft_c2r.default")})
    a = operand(emitctx, op, 1)
    out = dest(emitctx)
    dims = ints(op.attrs["arg1"])
    length(dims) == 1 || error(
        "DNNKernels: `_fft_c2r.default` (op $(op.id)) supports one transform axis")
    d = jdim(dims[1], ndims(a))
    d == 1 || error(
        "DNNKernels: `_fft_c2r.default` (op $(op.id)) requires the contiguous axis")
    N = Int(op.attrs["arg3"])
    size(out, 1) == N || error(
        "DNNKernels: `_fft_c2r.default` (op $(op.id)) declares length $N " *
        "but its output has leading extent $(size(out, 1))")
    fdims = (N, Base.tail(size(a))...)
    full = scratch(emitctx, ComplexF32, fdims...)
    transformed = scratch(emitctx, ComplexF32, fdims...)
    M.irfft_dispatch!(emitctx.g, out, a, full, transformed;
                      scale = fftscale(Int(get(op.attrs, "arg2", 0)), N),
                      name = op.id)
    return out
end

"""
    folddims(emitctx, op, dims, combine, init; pre = identity, post = identity) -> out

One reduction over `dims`, as one dispatch over the output.

`od` carries the reduction: the input's shape with a `1` on each reduced axis.
The output resource may have those axes dropped (`keepdim = false`), which
changes its shape and not its bytes, so the kernel indexes both linearly.

`combine` and `init` are what separate `sum` from `prod` from `any`. They are
arguments of `folddims!` rather than four kernels, because the index arithmetic
is the whole of what those ops have in common and all of what they do.

**`init` decides the accumulator's type** — see `folddims!`. For a float
reduction that is `accum(eltype(a))` and not `eltype(a)`, and `foldincasts`
depends on it.

`pre` and `post` are the op's OWN map steps, the one on each side of the fold: a
p-norm is `sum(abs2)` followed by a `sqrt`, and `mean` is a sum followed by a
division. Both happen inside the reduction kernel, so neither costs a pass.
`pre` composes with whatever `foldpremap` folded in, and in that order,
because the folded map is a step of the value the graph fed this op. No
graph reaches that composition today, because `PREMAPPABLE` lists the three
plain reductions and not the norm; the rule is here rather than there because
which ops a pass folds into is not something this function may assume.
"""
function folddims(emitctx::EmitCtx, op::Op, dims, combine, init;
                  pre = identity, post = identity)
    a = operand(emitctx, op.ins[1])
    out = dest(emitctx)
    id = size(a)
    od = ntuple(k -> k in dims ? 1 : id[k], length(id))
    prod(od) == length(out) ||
        error("DNNKernels: `$(op.aten)` (op $(op.id)) reduces $(id) over " *
              "$(dims) to $(prod(od)) elements, and its output buffer holds " *
              "$(length(out)).")
    # `foldpremap` folds a map step into the reduction; `identity` is the
    # unfolded case, so there is one kernel rather than two.
    folded = something(premap(op), identity)
    f = folded === identity ? pre : pre === identity ? folded : pre ∘ folded
    # The leading axes reduced, and a long run each: a workgroup per output,
    # see `segreduce_kernel!`. Global pools are this case.
    n = prod(id[k] for k in dims; init = 1)
    if sort(collect(dims)) == collect(1:length(dims)) && n >= 4 * SEGREDUCE_WG
        M.dispatch!(emitctx.g, segreduce_kernel!,
                    (out, a, f, combine, init, post, Val(SEGREDUCE_WG), n),
                    SEGREDUCE_WG * length(out); group = SEGREDUCE_WG, name = op.id)
        return out
    end
    M.dispatch!(emitctx.g, folddims!, (out, od, a, id, f, combine, init, post),
                prod(od); name = op.id)
    return out
end

"""The axes an `arg1`-style reduction names, in Julia's order."""
reduceddims(op::Op, n::Int) =
    Tuple(jdim(d, n) for d in ints(op.attrs["arg1"]))

"""`aten::sum.dim_IntList`."""
function emitop!(emitctx::EmitCtx, op::Op, ::Val{Symbol("sum.dim_IntList")})
    a = operand(emitctx, op.ins[1])
    A = accum(eltype(a))
    return folddims(emitctx, op, reduceddims(op, ndims(a)), +, zero(A))
end

"""
`aten::prod.dim_int`, which is `sum` with the other operator and the other
identity.

The accumulator is `accum(eltype(a))` for the same reason a sum's is: a product
over a long axis leaves `Float16`'s range far sooner than a sum does, and it does
so silently.
"""
function emitop!(emitctx::EmitCtx, op::Op, ::Val{Symbol("prod.dim_int")})
    a = operand(emitctx, op.ins[1])
    A = accum(eltype(a))
    return folddims(emitctx, op, (jdim(Int(op.attrs["arg1"]), ndims(a)),), *, one(A))
end

"""
`aten::any.dim`: `|` over `Bool`, so the accumulator is `false` and NOT
`accum(eltype(a))`.

The operand may be any type — torch's `any` is "nonzero somewhere" — so the map
step is the test and the fold is the or. Written as `!iszero` rather than
`x -> x != 0`, which needs a zero of the operand's type in the closure and so a
non-isbits `Type` field.
"""
function emitop!(emitctx::EmitCtx, op::Op, ::Val{Symbol("any.dim")})
    a = operand(emitctx, op.ins[1])
    return folddims(emitctx, op, (jdim(Int(op.attrs["arg1"]), ndims(a)),), |, false)
end

"""`aten::any.dims`: `any.dim` over several axes, or over all of them when the
graph names none."""
function emitop!(emitctx::EmitCtx, op::Op, ::Val{Symbol("any.dims")})
    a = operand(emitctx, op.ins[1])
    axes = get(op.attrs, "arg1", nothing) === nothing ? Tuple(1:ndims(a)) : reduceddims(op, ndims(a))
    return folddims(emitctx, op, axes, |, false)
end

"""`aten::all.dim`, `any.dim`'s mirror: `&` from `true`."""
function emitop!(emitctx::EmitCtx, op::Op, ::Val{Symbol("all.dim")})
    a = operand(emitctx, op.ins[1])
    return folddims(emitctx, op, (jdim(Int(op.attrs["arg1"]), ndims(a)),), &, true)
end

"""
`aten::linalg_vector_norm(ord, dims, keepdim)`: the fold with a map on each side
of it.

Order 2 is `sqrt(sum(abs2))` and the general one is `sum(abs(x)^p)^(1/p)`, so
both are `folddims` with a `pre` and a `post` and neither is a reduction of its
own. `ord == 2` is spelled separately because `sqrt` is not `^(1/2)` on a GPU:
it is one instruction against a `log`/`exp` pair, and every graph here asks for
2.

A non-finite or non-positive order is REFUSED rather than run. `p = Inf` is the
maximum absolute value and `p = 0` counts the nonzeros; both are different
reductions, and `acc^(1/Inf)` is `acc^0`, which is 1 for every input. The
interpreted path computes exactly that and returns ones.

The dims are `nothing` for torch's "over everything", which is every axis.
"""
function emitop!(emitctx::EmitCtx, op::Op,
                 ::Val{Symbol("linalg_vector_norm.default")})
    a = operand(emitctx, op.ins[1])
    A = accum(eltype(a))
    ord = Float64(something(get(op.attrs, "arg1", nothing), 2))
    isfinite(ord) && ord > 0 || error(
        "DNNKernels: `linalg_vector_norm` (op $(op.id)) asks for order $(ord). " *
        "Only a finite positive order is a sum of powers; `Inf` is a maximum " *
        "and `0` is a count, and each is its own reduction.")
    spec = get(op.attrs, "arg2", nothing)
    dims = spec === nothing ? ntuple(identity, ndims(a)) :
           Tuple(jdim(d, ndims(a)) for d in ints(spec))
    ord == 2 && return folddims(emitctx, op, dims, +, zero(A);
                                pre = abs2, post = sqrt)
    p, invp = A(ord), A(1 / ord)
    return folddims(emitctx, op, dims, +, zero(A);
                    pre = x -> abs(x)^p, post = acc -> acc^invp)
end

"""
`aten::arange.start_step(start, end, step)`, as one dispatch.

The three scalars may be **fractional** — DINOv3's rotary embedding asks for
`arange(0.5, 32, 1)`, the patch centres — so they are read with `numattr` and
not `intattr`.

The length is aten's own `ceil((end - start) / step)` and not a Julia range's.
Those disagree whenever the step is not 1: `arange(0, 5, 2)` is `[0, 2, 4]` to
torch, three elements, where `0:2:5` is also three but `0:2:4` and `0:2:5` are
not the same range to reason about. `test_arange.jl` pins both, and the length is
checked against the declared buffer rather than allocated to fit — a declared
graph has already placed those bytes.

`end` may be a host value the graph computed rather than an attribute, which is
why `op.ins` is consulted first.
"""
function emitop!(emitctx::EmitCtx, op::Op, ::Val{Symbol("arange.start_step")})
    # NOT the positional accessor: that assumes every position is either an
    # attribute or an `ins` entry, and `start`/`step` here may be neither --
    # torch defaults them. Same three reads `runop!` made.
    start = numattr(emitctx.dims, something(get(op.attrs, "arg0", nothing), 0))
    stop  = length(op.ins) >= 1 ? operand(emitctx, op.ins[1]) :
                                  numattr(emitctx.dims, op.attrs["arg1"])
    step  = numattr(emitctx.dims, something(get(op.attrs, "arg2", nothing), 1))
    out = dest(emitctx)
    n = max(0, ceil(Int, (Float64(stop) - Float64(start)) / Float64(step)))
    n == length(out) || error(
        "DNNKernels: `arange.start_step` (op $(op.id)) is $start:$step:$stop, " *
        "which is $n elements, and its output buffer holds $(length(out)).")
    T = eltype(out)
    M.dispatch!(emitctx.g, arange!, (out, n, T(start), T(step)), n; name = op.id)
    return out
end

"""
`aten::index.Tensor` — torch's advanced indexing, as one gather.

Torch indexes the UN-REVERSED shape, so entry `k` of `arg1` addresses Julia
dimension `ndims - k + 1`, and the values are 0-based. They stay 0-based: a
0-based value is the source coordinate the kernel adds to an offset, so no
`.+ 1` pass over the index is needed.

Two shapes, and telling them apart is the part that is easy to get silently
wrong, because Julia spells the other thing the same way. `x[i, j]` with two
vectors selects `length(i) * length(j)` elements; torch broadcasts `i` against
`j` and selects `length(i)` of them, one per position. `indexseparable` is when
the two agree — each index tensor varying along its own broadcast axis — which is
SAM 2's position-embedding interpolation, sixteen times.

Both are a gather and both keep their index on the device, so neither needs a
host round trip (`collect(vec(x))[vec(lin)]`), which could not be recorded.
"""
function emitop!(emitctx::EmitCtx, op::Op, ::Val{Symbol("index.Tensor")})
    x = operand(emitctx, op, 1)
    spec = op.attrs["arg1"]
    n = ndims(x)
    dims, idxs = Int[], Any[]
    for (k, e) in enumerate(spec)
        e === nothing && continue
        jd = n - k + 1
        1 <= jd <= n || error(
            "DNNKernels: `index.Tensor` (op $(op.id)) indexes dim $k of a " *
            "$(n)-d input.")
        push!(dims, jd)
        push!(idxs, operand(emitctx, String(e)[2:end]))   # attrs store "\$name"
    end
    out = dest(emitctx)
    isempty(dims) && return elementwise!(emitctx, op, identity, x)
    # Ascending Julia dimension. `spec` is in torch order, so reversing each
    # entry's axis walks the Julia dims backwards; `indexgather!` pairs the j-th
    # indexed dimension with the j-th index tensor, and unsorted that is
    # transposed.
    p = sortperm(dims)
    dims, idxs = dims[p], Tuple(idxs[p])
    od = size(out)
    if length(dims) == 1 || indexseparable(dims, idxs)
        size(x) isa NTuple{length(od),Int} || error(
            "DNNKernels: `index.Tensor` (op $(op.id)) is separable, so its " *
            "output has the input's rank $(ndims(x)) and holds $(length(od)).")
        prod(od) <= typemax(UInt32) || error(
            "DNNKernels: `index.Tensor` (op $(op.id)) writes $(prod(od)) elements, " *
            "past the 32-bit flat index `indexgather!` decomposes.")
        I = length(x) <= typemax(Int32) ? Int32 : Int
        M.dispatch!(emitctx.g, indexgather!,
                    (out, map(M.FastDiv32, od), prod(od), x, map(I, colstrides(size(x))),
                     idxs, Tuple(dims)),
                    prod(od); name = op.id)
    else
        length(dims) == n || error(
            "DNNKernels: `index.Tensor` (op $(op.id)) pairs $(length(dims)) " *
            "index tensors over a $(n)-d input. Mixing paired and sliced axes " *
            "is where torch also has to decide WHERE the gathered axis goes, " *
            "and the separable half of that is handled above.")
        sts = Tuple(bcstrides(od, size(i)) for i in idxs)
        M.dispatch!(emitctx.g, indexpaired!, (out, od, x, size(x), idxs, sts),
                    prod(od); name = op.id)
    end
    return out
end

"""
    mapbody!(emitctx, op, body, out, args...) -> out

Declare `body(I, args...)` at every index of `out`, as one dispatch.

The kernel is `ndmap_flat!`, which is the one `launch!` picks for a
linearly-indexable destination, and the body is the same function the
interpreted path passed it. So the index arithmetic and the arithmetic are
literally that code -- an op declared through this differs from the op that ran
in when it is submitted and in nothing else. `Mantle.FastDiv32` is why the flat
variant is the fast one: the coordinate decomposition is a magic-number multiply
rather than N-1 real divisions.
"""
function mapbody!(emitctx::EmitCtx, op::Op, body, out, args...; name = op.id)
    n = length(out)
    # An EMPTY result needs no pass, and `Mantle.dispatch!` refuses one rather
    # than carrying a dispatch that does nothing. torch produces empty tensors
    # legitimately -- SAM 2's decoder concatenates a `(1, 0, 256)` on the branch
    # with no boxes -- so the skip belongs here, where the shape is known, and
    # the refusal belongs there, where a zero ndrange would otherwise become a
    # `DivideError` inside `KernelAbstractions.partition`.
    n == 0 && return out
    M.dispatch!(emitctx.g, ndmap_flat!,
                (body, out, map(M.FastDiv32, size(out)), n, args...), n; name)
    return out
end

"""
`aten::gather(dim, index)`: `out[c] = a[c with c[dim] = index[c]]`.

The index has the result's shape and names the coordinate on ONE axis. That is
a different gather from `index.Tensor`'s, where an index array is a coordinate
list for a whole axis and several of them form an outer product. So it is
`gatherdim!` and not `indexgather!`, and the distinction is in those two
docstrings.

Torch requires the index to be no larger than the source on every axis it does
not name; checked, because reading past the source is the failure the check
exists to stop and the two extents come from different buffers.

`runop!` restricted this to the case where every axis but `dim` is a singleton,
which is Kokoro's, and ran it on the HOST. The general form is one dispatch.
"""
function emitop!(emitctx::EmitCtx, op::Op, ::Val{Symbol("gather.default")})
    # `ins`, not positions: torch's schema is `gather(self, dim, index)`, so the
    # index is the second TENSOR and the third argument, and `dim` is the scalar
    # in `attrs["arg1"]` below.
    a = operand(emitctx, op.ins[1])
    idx = operand(emitctx, op.ins[2])
    out = dest(emitctx)
    n = ndims(a)
    ndims(idx) == n || error(
        "DNNKernels: `gather` (op $(op.id)) indexes a $(n)-d source with a " *
        "$(ndims(idx))-d index. torch gives the index the source's rank.")
    d = jdim(Int(op.attrs["arg1"]), n)
    1 <= d <= n || error(
        "DNNKernels: `gather` (op $(op.id)) names torch dim " *
        "$(Int(op.attrs["arg1"])) of a $(n)-d source.")
    od = size(idx)
    all(k -> k == d || od[k] <= size(a, k), 1:n) || error(
        "DNNKernels: `gather` (op $(op.id)) has an index of $(od) over a " *
        "source of $(size(a)), which is larger than the source on an axis it " *
        "does not gather. Every such axis passes its coordinate straight " *
        "through, so the read would leave the source.")
    prod(od) == length(out) || error(
        "DNNKernels: `gather` (op $(op.id)) gathers $(prod(od)) elements and " *
        "its output buffer holds $(length(out)).")
    M.dispatch!(emitctx.g, gatherdim!, (out, od, a, size(a), idx, d), prod(od);
                name = op.id)
    return out
end

"""`aten::upsample_nearest2d`, as one gather at the output's resolution."""
function emitop!(emitctx::EmitCtx, op::Op, ::Val{Symbol("upsample_nearest2d.vec")})
    x = operand(emitctx, op, 1)
    out = dest(emitctx)
    return mapbody!(emitctx, op, upsample_nearest, out, x,
                    Float32(size(x, 1) / size(out, 1)),
                    Float32(size(x, 2) / size(out, 2)))
end

"""
`aten::upsample_bilinear2d`, the same gather one interpolation wider.

`align_corners` is read and not assumed. torch exposes both conventions and the
exported graphs use both — BasicVSR++'s SPyNet upsamples flow with `true` and its
pyramid with `false` — and implementing one silently rescales by roughly
`(n-1)/n`, which is invisible on a big tensor and enough to move an optical-flow
field by a pixel.

`sx`/`sy` carry the convention so the kernel needs no output extents; the two
expressions are `upsample_bilinear2d!`'s, which is the immediate form of this
same launch.
"""
function emitop!(emitctx::EmitCtx, op::Op, ::Val{Symbol("upsample_bilinear2d.vec")})
    x = operand(emitctx, op, 1)
    out = dest(emitctx)
    align = Bool(something(get(op.attrs, "arg2", nothing), false))
    sx = align ? (size(out, 1) > 1 ?
                  Float32((size(out, 1) - 1) / max(size(x, 1) - 1, 1)) : 1.0f0) :
                 Float32(size(out, 1) / size(x, 1))
    sy = align ? (size(out, 2) > 1 ?
                  Float32((size(out, 2) - 1) / max(size(x, 2) - 1, 1)) : 1.0f0) :
                 Float32(size(out, 2) / size(x, 2))
    return mapbody!(emitctx, op, upsample_bilinear, out, x, sx, sy, Val(align))
end

"""
`aten::_adaptive_avg_pool2d`, one thread per output element.

The output extents travel as `Val`s so the window arithmetic folds where the
ratio is exact, which it is on every path in these graphs. torch gives the target
as `(H, W)` and the reversed layout reads it as `(y, x)`, so the two `ins` are the
output's second and first extents — but they are also its declared shape, and
that is what this reads: a graph that disagreed with its own buffer would be a
shape error and not something to resolve here.
"""
function emitop!(emitctx::EmitCtx, op::Op, ::Val{Symbol("_adaptive_avg_pool2d.default")})
    x = operand(emitctx, op, 1)
    out = dest(emitctx)
    return mapbody!(emitctx, op, adaptive_avg_pool, out, x,
                    Val(size(out, 1)), Val(size(out, 2)))
end

"""
`aten::slice_scatter(self, src, dim, start, end, step)`: `self` with one slice
replaced.

Two passes, and the first is the whole of `self`. That copy is not avoidable by
aliasing the output onto the input: the graph may read `self` after this op, so
writing into its bytes would change a value something else still wants. Where it
does NOT — `self` dead after here — `Aliasing` is what notices, because the copy
declares a read of `self` and a write of `out` and their intervals then do not
overlap.

The slice write is `blockcopy!`, which is already "one part into the box of the
output that starts at `off`": a `cat` part, a scattered slice and a pad's
interior are the same write with three reasons. `step` is refused rather than
folded in, since `blockcopy!` walks the output contiguously along each axis and a
step would make that a stride — `runop!` ignored the argument entirely, which is
worse.
"""
function emitop!(emitctx::EmitCtx, op::Op, ::Val{Symbol("slice_scatter.default")})
    a = operand(emitctx, op, 1)
    src = operand(emitctx, op, 2)
    out = dest(emitctx)
    n = ndims(out)
    d = jdim(Int(get(op.attrs, "arg2", 0)), n)
    lo = Int(get(op.attrs, "arg3", 0))
    step = Int(something(get(op.attrs, "arg5", nothing), 1))
    step == 1 || error(
        "DNNKernels: `slice_scatter` (op $(op.id)) has step $(step), and only " *
        "the unit step is declared -- `blockcopy!` walks the output contiguously " *
        "along the scattered axis. A strided form needs a kernel of its own.")
    od = size(out)
    od == size(a) || error(
        "DNNKernels: `slice_scatter` (op $(op.id)) writes $(od) but its `self` " *
        "is $(size(a)); the result is `self` with a slice replaced, so they are " *
        "the same shape.")
    ewdispatch!(emitctx, out, od, (a,), (bcstrides(od, size(a)),), identity;
                name = "$(op.id).self")
    length(src) == 0 && return out
    blockcopydispatch!(emitctx, out, od, src, size(src),
                       ntuple(k -> k == d ? lo : 0, n); name = op.id)
    return out
end

"""
`aten::constant_pad_nd`: a fill, then the operand into the interior.

`arg1` is `(lo, hi)` per torch dimension counting from the LAST, so torch's
`-k` is Julia's `k` and the pairs are read in order without reversing. Only the
low pads move the operand; the high ones only make the output bigger, which its
declared shape already says.

Two passes and not one: the border and the interior are disjoint writes, and a
single kernel over the output would branch per element on whether it is inside.
The fill is `fill_kernel!` over the whole output rather than the border only,
because the border is not a box — it is the complement of one.

Into the planned buffer, which is the point. Wan's VAE decoder pads before each
of its 116 3-D convolutions, and at 256x256x9 those temporaries are hundreds of
MB apiece; allocating them outside the plan is what took its decode from a 1.2 GB
slab to a 14.8 GB peak.
"""
function emitop!(emitctx::EmitCtx, op::Op, ::Val{Symbol("constant_pad_nd.default")})
    a = operand(emitctx, op, 1)
    out = dest(emitctx)
    n = ndims(out)
    # `intlist` and not `ints`: a pad can be SYMBOLIC. MatAnyone's
    # `readout_query` pads by an extent the graph carries as a symbol, and
    # `Int("n")` is a `MethodError` about `Int64` several frames from the pad.
    # Same rule the interpreted path read it with, asked with this path's tables.
    pad = intlist(emitctx.dims, emitctx.res, op.attrs["arg1"])
    los = ntuple(k -> 2k <= length(pad) ? pad[2k - 1] : 0, n)
    his = ntuple(k -> 2k <= length(pad) ? pad[2k] : 0, n)
    for k in 1:n
        size(a, k) + los[k] + his[k] == size(out, k) || error(
            "DNNKernels: `constant_pad_nd` (op $(op.id)) pads axis $k of " *
            "$(size(a)) by ($(los[k]), $(his[k])), which is " *
            "$(size(a, k) + los[k] + his[k]) and its output holds $(size(out, k)).")
    end
    emitfill!(emitctx, op, numattr(emitctx.dims,
                                   something(get(op.attrs, "arg2", nothing), 0));
              name = "$(op.id).border")
    length(a) == 0 && return out
    blockcopydispatch!(emitctx, out, size(out), a, ntuple(k -> size(a, k), n),
                       los; name = "$(op.id).inner")
    return out
end

"""
`aten::max.dim`, which returns the maximum and WHERE it was.

Two dispatches of one body, `Val(WANTIDX)` choosing which result it stores. Two
rather than one because a kernel writes one element per thread and these are two
tensors; the scan is repeated, which is the same trade `runop!` made and is one
extra read of the reduced axis.

The index is torch's, so 0-based, and it is stored in whatever the indices buffer
holds: int64 where the graph declares torch's, the values' element type where it
declares none. `destor` for the indices, because a graph that reads only the
maximum declares no buffer for them and the kernel writes them anyway.
"""
emitop!(emitctx::EmitCtx, op::Op, ::Val{Symbol("max.dim")}) = extremedim!(emitctx, op, maxdim_body)

"""`aten::min.dim`, `max.dim`'s mirror: the minimum and where it was."""
emitop!(emitctx::EmitCtx, op::Op, ::Val{Symbol("min.dim")}) = extremedim!(emitctx, op, mindim_body)

function extremedim!(emitctx::EmitCtx, op::Op, body)
    a = operand(emitctx, op, 1)
    vals = dest(emitctx, 0)
    d = jdim(Int(op.attrs["arg1"]), ndims(a))
    sz = ntuple(k -> k == d ? 1 : size(a, k), ndims(a))
    inds = destor(emitctx, 1, eltype(vals), sz)
    # `maxdim_body` reads the input at the OUTPUT's coordinates with the reduced
    # one replaced, so it needs the output at the input's rank. Without
    # `keepdim` torch drops the reduced axis, and a rank-2 output of a rank-3
    # input then indexed the input with two coordinates: every slice read the
    # first one. PP-OCRv6's recogniser takes `max(dim=2)` of `(1, T, 18710)`
    # and got the blank class at every time step. Dropping a length-1 axis does
    # not move an element, so the keepdim shape is a view and costs nothing.
    atrank(r) = ndims(r) == ndims(a) ? r : M.viewof(r, sz)
    mapbody!(emitctx, op, body, atrank(vals), a, Val(d), Val(false);
             name = "$(op.id).values")
    mapbody!(emitctx, op, body, atrank(inds), a, Val(d), Val(true);
             name = "$(op.id).indices")
    return (vals, inds)
end

"""
`aten::_softmax` along one axis, as ONE dispatch: one workgroup per slice,
reducing through workgroup memory.

`softmax_kernel!` indexes `a` linearly over a `(pre, n, post)` view, so the
operand has to be dense in that order. A declared operand always is —
`hoistpermutes` resolved the permutes at build and a materialised view is its own
transient — which is why the `materialize` call `runop!` needed here is not
present: there is no wrapper left to collapse.
"""
function emitop!(emitctx::EmitCtx, op::Op, ::Val{Symbol("_softmax.default")})
    a = operand(emitctx, op, 1)
    out = dest(emitctx)
    d = jdim(Int(op.attrs["arg1"]), ndims(a))
    pre = prod(ntuple(k -> size(a, k), d - 1); init = 1)
    n = size(a, d)
    post = length(a) ÷ (pre * n)
    M.dispatch!(emitctx.g, softmax_kernel!, (out, a, Val(SOFTMAX_WG), pre, n),
                SOFTMAX_WG * pre * post; group = SOFTMAX_WG, name = op.id)
    return out
end

"""
`aten::cumsum` along one axis, one thread per output element.

Each thread walks the axis from its start, so the work is quadratic in the
scanned extent rather than a parallel scan's linear cost. Deliberate, and the
reason is in `cumsum_body`: the only `cumsum` in any graph here builds SAM 2's
dense positional encoding from a constant 64x64 tensor, 262k adds once per
decoder call. A work-efficient scan belongs here the moment something scans a
long axis, and until then it would be untested code.
"""
function emitop!(emitctx::EmitCtx, op::Op, ::Val{Symbol("cumsum.default")})
    a = operand(emitctx, op, 1)
    out = dest(emitctx)
    d = jdim(Int(op.attrs["arg1"]), ndims(a))
    return mapbody!(emitctx, op, cumsum_body, out, a, Val(Int(d)))
end

"""
`aten::max_pool2d_with_indices`, whose second result nothing reads.

torch returns `(values, indices)` and every graph here uses only the first, so
the indices are declared as the empty buffer the export gives them. The window,
stride and padding are `Val`-parameters: they are host constants, and in the
kernel's type they make its bounds arithmetic compile-time.
"""
function emitop!(emitctx::EmitCtx, op::Op, ::Val{Symbol("max_pool2d_with_indices.default")})
    k = reverse(ints(op.attrs["arg1"]))
    st = haskey(op.attrs, "arg2") ? reverse(ints(op.attrs["arg2"])) : k
    pd = haskey(op.attrs, "arg3") ? reverse(ints(op.attrs["arg3"])) : [0, 0]
    out = dest(emitctx, 0)
    # Pool straight from a permuted/sliced producer when its view chain is an
    # offset plus strides. Materialising that view is otherwise a complete
    # extra memory pass; SAM 2 has three such NCHW permutes feeding this op.
    s = strideview(emitctx, op, 1)
    if s !== nothing && ndims(s) == 4
        xd, od, sst = size(s), size(out), strides(s)
        tiled = eltype(s.parent) === eltype(out) && eltype(out) in (Float16, Float32) &&
                k == [2, 2] && st == [2, 2] && pd == [0, 0] &&
                xd == (2od[1], 2od[2], od[3], od[4]) &&
                sst[1] >= od[3] && sst[2] == sst[1] * xd[1] && sst[3] == 1 &&
                0 <= s.offset <= typemax(Int32) &&
                all(x -> 0 < x <= typemax(Int32), sst) && prod(od) <= typemax(Int32)
        if tiled
            ow, oh, channels, batches = od
            M.dispatch!(emitctx.g, maxpool2transposekernel(eltype(out)),
                        (out, s.parent, Int32(s.offset), Int32(sst[4]),
                         Int32(sst[1]), Int32(sst[2]), Int32(ow), Int32(oh),
                         Int32(channels)),
                        (32 * cld(channels, 32), 4 * cld(ow * oh, 32), batches);
                        group = (32, 4, 1), name = op.id)
            return (out, maybedest(emitctx, 1))
        end
        mapbody!(emitctx, op, maxpool_strided, out, s.parent, Val(size(s)),
                 Val(strides(s)), Val(s.offset), Val(k[1]), Val(k[2]),
                 Val(st[1]), Val(st[2]), Val(pd[1]), Val(pd[2]))
    else
        x = operand(emitctx, op, 1)
        mapbody!(emitctx, op, maxpool, out, x, Val(k[1]), Val(k[2]),
                 Val(st[1]), Val(st[2]), Val(pd[1]), Val(pd[2]))
    end
    return (out, maybedest(emitctx, 1))
end

"""
`aten::mean.dim`, which is `sum.dim_IntList` with the count folded into the
store.

Not a second pass to divide: the count is a host scalar the emit already knows,
so it goes in as `folddims!`'s `post` and multiplies once, inside the
accumulator's type. A pass to scale by a constant is a whole round trip of the
result through memory.
"""
function emitop!(emitctx::EmitCtx, op::Op, ::Val{Symbol("mean.dim")})
    a = operand(emitctx, op, 1)
    dims = reduceddims(op, ndims(a))
    n = prod(size(a, k) for k in dims)
    A = accum(eltype(dest(emitctx)))
    s = A(1 // n)
    return folddims(emitctx, op, dims, +, zero(A); post = acc -> acc * s)
end

"""
`aten::cat`, as one dispatch per input into its slice of the output.

Each input writes a disjoint region, so nothing orders them against each other:
the walk reports `out` written by each and `Barriers` finds no hazard. An empty
input is skipped rather than dispatched over zero elements -- SAM 2's decoder
concatenates a `(1, 0, 256)` onto the sparse embeddings on the branch with no
boxes.
"""
function emitop!(emitctx::EmitCtx, op::Op, ::Val{Symbol("cat.default")})
    parts = [operand(emitctx, i) for i in op.ins]
    out = dest(emitctx)
    od = size(out)
    n = length(od)
    d = jdim(Int(get(op.attrs, "arg1", 0)), n)
    total = sum(size(p, d) for p in parts)
    total == od[d] ||
        error("DNNKernels: `cat` (op $(op.id)) joins $(total) along axis $d and " *
              "its output holds $(od[d]).")
    # The interleave, as one dispatch. See `interleave2!`: on the innermost
    # axis the per-part block copy writes every other element, which is half of
    # every cache line twice.
    if d == 1 && n >= 1 && od[1] == 2 && length(parts) == 2 &&
       all(p -> size(p, 1) == 1, parts) &&
       length(parts[1]) == length(parts[2]) &&
       length(out) == 2 * length(parts[1]) &&
       eltype(out) === eltype(parts[1]) === eltype(parts[2])
        M.dispatch!(emitctx.g, interleave2!,
                    (out, parts[1], parts[2], length(parts[1])),
                    length(parts[1]); name = "$(op.id).ilv")
        return out
    end
    off = 0
    for (j, p) in enumerate(parts)
        len = size(p, d)
        len == 0 && continue
        blockcopydispatch!(emitctx, out, od, p, ntuple(k -> size(p, k), n),
                           ntuple(k -> k == d ? off : 0, n); name = "$(op.id).$j")
        off += len
    end
    return out
end

"""Find the sole narrowing window clone of a layer-norm result, if present."""
function layernormwindowclone(emitctx::EmitCtx, op::Op, out)
    function fromout0(id)
        chain = viewchain(emitctx.aten, id)
        last(chain) == op.id || return false
        length(chain) >= 2 || return false
        tupleindex(emitctx.aten.buffers[chain[end - 1]]) == 0
    end
    candidates = Op[]
    for x in emitctx.aten.ops
        x.aten == "clone.default" && length(x.ins) == 1 || continue
        fromout0(x.ins[1]) || continue
        push!(candidates, x)
    end
    length(candidates) == 1 || return nothing
    clone = only(candidates)
    readers = [(x.id, id) for x in emitctx.aten.ops for id in x.ins if fromout0(id)]
    fullwide = readers != [(clone.id, clone.ins[1])] ||
               any(fromout0, emitctx.aten.outputs) || "$(op.id)#0" in emitctx.esc
    haskey(emitctx.res, clone.id) || return nothing
    cloneout = emitctx.res[clone.id]
    s = stridedoperand(emitctx, clone.ins[1])
    (s === nothing || s.parent !== out || s.offset != 0 || length(s.dims) != 6 ||
     size(cloneout) != s.dims) && return nothing
    C, iw, ih, nx, ny, B = s.dims
    size(out) == (C, iw * nx, ih * ny, B) || return nothing
    want = (1, C, C * iw * nx, C * iw,
            C * iw * nx * ih, C * iw * nx * ih * ny)
    all(k -> s.dims[k] == 1 || s.strides[k] == want[k], eachindex(s.dims)) ||
        return nothing
    return (clone, cloneout, iw, ih, nx, ny, fullwide)
end

"""
`aten::native_layer_norm`, as ONE dispatch.

One workgroup per normalised group, two reduction passes inside the kernel. The
fallback the interpreted path carried -- six broadcast passes for a non-dense or
host operand -- is not here: this path requires the normalised axes to be
leading and dense, which is what the reversed layout gives (torch normalises
over trailing dims, we see them leading), and a graph that violates it gets a
refusal naming the shape rather than a silently slower answer. SAM 2's 96 layer
norms are all this form.

`γ` and `β` are optional and the kernel takes a PLACEHOLDER for a missing one,
with `Val(has)` deciding. Declared, that costs nothing: the walk specialises on
the `Val`, so the branch reading an absent `γ` folds away and the placeholder
comes out `NOTOUCH` rather than declared read.

All three of torch's results are declared -- the output, the mean and the
reciprocal standard deviation. The last two are what a backward pass reads, and
a graph that never reads them still has them placed, which keeps the op's shape
honest for `2 * groups` floats.
"""
function emitop!(emitctx::EmitCtx, op::Op, ::Val{Symbol("native_layer_norm.default")})
    normsource = op.ins[1]
    deferred = get(emitctx.res, "#deferred-add#$normsource", nothing)
    a = deferred === nothing ? operand(emitctx, op, 1) : deferred[1]
    nshape = ints(op.attrs["arg1"])
    eps = Float32(op.attrs["arg4"])
    n = prod(size(a, i) for i in 1:length(nshape))
    γ = length(op.ins) >= 2 ? operand(emitctx, op.ins[2]) : nothing
    β = length(op.ins) >= 3 ? operand(emitctx, op.ins[3]) : nothing
    length(a) % n == 0 || error(
        "DNNKernels: `native_layer_norm` (op $(op.id)) normalises $n elements " *
        "of a $(size(a)) operand, which does not divide it. The normalised axes " *
        "have to be leading and dense here; `hoistpermutes` is what makes them so.")
    out = dest(emitctx, 0)
    groups = length(a) ÷ n
    rowsg = layernormwg(n)
    sg = M.caps(emitctx.dev).subgroup
    usesg = sg > 0 && rowsg <= sg && sg % rowsg == 0
    wg = usesg ? sg : rowsg
    # The mean and the reciprocal standard deviation are what a backward pass
    # reads, and SAM 2 reads neither -- but the kernel writes them, so they get
    # a destination either way. See `destor`.
    μ = destor(emitctx, 1, Float32, (groups,))
    r = destor(emitctx, 2, Float32, (groups,))
    # The placeholder for an absent operand, and it must be a RESOURCE: the
    # kernel indexes it whether or not the `Val` lets it, so a `nothing` would
    # not compile. `a` is always present and already declared read.
    dummy = γ === nothing ? (β === nothing ? a : β) : γ
    if usesg
        rowspergroup = sg ÷ rowsg
        wc = layernormwindowclone(emitctx, op, out)
        if wc === nothing && deferred !== nothing
            sumout, adda, addb = deferred
            M.dispatch!(emitctx.g, add_layernorm_shfl_kernel!,
                        (out, sumout, μ, r, adda, addb,
                         γ === nothing ? dummy : γ, β === nothing ? dummy : β,
                         Int32(n), Int32(groups), eps, Val(sg), Val(rowsg),
                         Val(γ !== nothing), Val(β !== nothing)),
                        cld(groups, rowspergroup) * sg; group = sg, name = op.id)
        elseif wc === nothing
            M.dispatch!(emitctx.g, layernorm_shfl_kernel!,
                        (out, μ, r, a,
                         γ === nothing ? dummy : γ, β === nothing ? dummy : β,
                         Int32(n), Int32(groups), eps, Val(sg), Val(rowsg),
                         Val(γ !== nothing), Val(β !== nothing)),
                        cld(groups, rowspergroup) * sg; group = sg, name = op.id)
        elseif deferred !== nothing
            clone, cloneout, iw, ih, nx, ny, fullwide = wc
            sumout, adda, addb = deferred
            M.dispatch!(emitctx.g, layernorm_shfl_window4_add_kernel!,
                        (cloneout, out, sumout, μ, r, adda, addb,
                         γ === nothing ? dummy : γ, β === nothing ? dummy : β,
                         Int32(n), Int32(groups), eps, Val(sg), Val(rowsg),
                         Val(iw), Val(ih), Val(nx), Val(ny), Val(true),
                         Val(fullwide), Val(γ !== nothing), Val(β !== nothing)),
                        cld(groups, rowspergroup) * sg; group = sg, name = op.id)
            emitctx.res["#fused-window-clone#$(clone.id)"] = true
        else
            clone, cloneout, iw, ih, nx, ny, fullwide = wc
            M.dispatch!(emitctx.g, layernorm_shfl_window4_add_kernel!,
                        (cloneout, out, out, μ, r, a, a,
                         γ === nothing ? dummy : γ, β === nothing ? dummy : β,
                         Int32(n), Int32(groups), eps, Val(sg), Val(rowsg),
                         Val(iw), Val(ih), Val(nx), Val(ny),
                         Val(false), Val(fullwide),
                         Val(γ !== nothing), Val(β !== nothing)),
                        cld(groups, rowspergroup) * sg; group = sg, name = op.id)
            emitctx.res["#fused-window-clone#$(clone.id)"] = true
        end
    else
        M.dispatch!(emitctx.g, layernorm_kernel!,
                    (out, μ, r, a,
                     γ === nothing ? dummy : γ, β === nothing ? dummy : β,
                     Int32(n), eps, Val(wg), Val(γ !== nothing), Val(β !== nothing)),
                    groups * wg; group = wg, name = op.id)
    end
    return (out, μ, r)
end

# ── batch norm, in training mode ─────────────────────────────────────────────

"""
`aten::_native_batch_norm_legit.no_stats`, as two passes.

Two dispatches, and a dispatch is a pass: the second reads what the first writes,
and a pass is the unit that may run concurrently, so the dependency between them
is a dependency between passes. Nothing here orders it — `bnstats!` writes `mean`
and `invstd`, `bnapply!` reads them, `argument_usage` reads that off both bodies
and `Barriers` derives the wait.

All three of torch's results are declared: the normalised output, the mean and
the inverse standard deviation. The last two are what the backward pass reads,
and a graph that never reads them still has them placed, which costs `2C`
floats and keeps the op's shape honest.
"""
function emitop!(emitctx::EmitCtx, op::Op,
                 ::Val{Symbol("_native_batch_norm_legit.no_stats")})
    x = operand(emitctx, op.ins[1])
    gamma = operand(emitctx, op.ins[2])
    beta = operand(emitctx, op.ins[3])
    out = dest(emitctx, 0)
    eps = Float32(op.attrs["arg5"])
    id = size(x)
    # torch's channel dim is 1, which in the reversed shape is `ndims - 1`.
    c = length(id) - 1
    C = id[c]
    cstride = prod(ntuple(k -> id[k], c - 1); init = 1)
    nouter = prod(ntuple(k -> id[c + k], length(id) - c); init = 1)
    # `bnstats!` writes both statistics whether or not the graph reads them.
    mean = destor(emitctx, 1, Float32, (C,))
    invstd = destor(emitctx, 2, Float32, (C,))
    M.dispatch!(emitctx.g, bnstats!, (mean, invstd, x, cstride, C, nouter, eps), C;
                name = "$(op.id).stats")
    M.dispatch!(emitctx.g, bnapply!,
                (out, x, mean, invstd, gamma, beta, length(out), cstride, C),
                length(out); name = op.id)
    return (out, mean, invstd)
end

"""
`aten::_native_batch_norm_legit_no_training`, which is inference-mode batch norm:
the statistics are the RUNNING ones, so there is nothing to reduce.

One pass, sharing `bnapply!` with the training form above — the only difference
between them is where `mean` and `invstd` come from, and here they are weights.
`bnapply!` wants the inverse standard deviation while torch stores the variance,
so the reciprocal square root is folded into a `(C,)` scratch by an `ew!` rather
than into the apply kernel: that keeps one kernel for both forms, and `C` is a
few hundred elements.

The driver folds this op into the preceding convolution (`foldbatchnorm`) and so
never asks for it, which is why it had no emit. It is declared anyway: which
passes have run is not something an emit gets to assume, and MatAnyone's graphs
contain it as exported.
"""
function emitop!(emitctx::EmitCtx, op::Op,
                 ::Val{Symbol("_native_batch_norm_legit_no_training.default")})
    x = operand(emitctx, op.ins[1])
    gamma = operand(emitctx, op.ins[2])
    beta = operand(emitctx, op.ins[3])
    rmean = operand(emitctx, op.ins[4])
    rvar = operand(emitctx, op.ins[5])
    out = dest(emitctx, 0)
    eps = Float32(op.attrs["arg6"])
    id = size(x)
    # torch's channel dim is 1, which in the reversed shape is `ndims - 1`.
    c = length(id) - 1
    C = id[c]
    cstride = prod(ntuple(k -> id[k], c - 1); init = 1)
    invstd = scratch(emitctx, Float32, C)
    ewdispatch!(emitctx, invstd, (C,), (rvar,), (bcstrides((C,), (C,)),),
                v -> inv(sqrt(Float32(v) + eps)); name = "$(op.id).invstd")
    M.dispatch!(emitctx.g, bnapply!,
                (out, x, rmean, invstd, gamma, beta, length(out), cstride, C),
                length(out); name = op.id)
    # The running statistics are returned in place of the batch ones: torch's
    # no-training form declares the two results empty, and the graph reads
    # neither.
    return (out, rmean, invstd)
end

# ── group norm ───────────────────────────────────────────────────────────────

"""
`aten::native_group_norm(input, weight, bias, N, C, HxW, group, eps)`, as two
dispatches.

A group is `C ÷ group` channels of one sample over the whole plane. In the
reversed layout `(W, H, C, N)` those elements are CONTIGUOUS -- `W * H * C ÷ group`
of them, `group * N` such runs -- which is exactly the form `native_layer_norm`'s
kernel takes: a normalisation group of `n` leading dense elements, `groups` of
them, and a mean and a reciprocal standard deviation per run, in the order torch
returns them (`(N, group)`, reversed). So the statistics and the normalisation
are the layer-norm kernel with no affine, and the per-CHANNEL affine torch
applies afterwards is one elementwise pass with `γ` and `β` broadcast along the
channel axis. `HxW` is not read from the attrs: it is symbolic (`h*w`) for a
decoder whose plane is a graph symbol, and the operand's size already says it.

FLUX.2-klein's VAE is where this arrives: 32 groups over 128 to 512 channels,
in Float32 (`force_upcast`), on planes up to the full picture.
"""
function emitop!(emitctx::EmitCtx, op::Op, ::Val{Symbol("native_group_norm.default")})
    x = operand(emitctx, op, 1)
    γ = length(op.ins) >= 2 ? operand(emitctx, op.ins[2]) : nothing
    β = length(op.ins) >= 3 ? operand(emitctx, op.ins[3]) : nothing
    N, C, G = Int(op.attrs["arg3"]), Int(op.attrs["arg4"]), Int(op.attrs["arg6"])
    eps = Float32(op.attrs["arg7"])
    od = size(x)
    # torch's channel dim is 1, which in the reversed shape is `ndims - 1`.
    c = length(od) - 1
    od[c] == C || error(
        "DNNKernels: `native_group_norm` (op $(op.id)) declares $C channels but " *
        "its operand is $od.")
    C % G == 0 || error(
        "DNNKernels: `native_group_norm` (op $(op.id)): $C channels do not split " *
        "into $G groups.")
    groups = G * N
    n = length(x) ÷ groups
    out = dest(emitctx, 0)
    μ = destor(emitctx, 1, Float32, (groups,))
    r = destor(emitctx, 2, Float32, (groups,))
    # Past 32k values a group, one workgroup each cannot fill the device (32 groups
    # of a VAE plane are 32 workgroups): split the statistics, see `groupnormsplit!`.
    n > 32768 && return groupnormsplit!(emitctx, op, out, μ, r, x, γ, β, N, C, G, eps)
    rowsg = layernormwg(n)
    sg = M.caps(emitctx.dev).subgroup
    usesg = sg > 0 && rowsg <= sg && sg % rowsg == 0
    # `x` stands in for the absent γ and β: the kernel indexes its placeholders
    # whether or not the `Val`s let it read them (see `native_layer_norm`).
    if usesg
        rowspergroup = sg ÷ rowsg
        M.dispatch!(emitctx.g, layernorm_shfl_kernel!,
                    (out, μ, r, x, x, x, Int32(n), Int32(groups), eps, Val(sg), Val(rowsg),
                     Val(false), Val(false)),
                    cld(groups, rowspergroup) * sg; group = sg, name = "$(op.id).norm")
    else
        M.dispatch!(emitctx.g, layernorm_kernel!,
                    (out, μ, r, x, x, x, Int32(n), eps, Val(rowsg), Val(false), Val(false)),
                    groups * rowsg; group = rowsg, name = "$(op.id).norm")
    end
    if γ !== nothing || β !== nothing
        chan = ntuple(k -> k == c ? C : 1, length(od))
        dense = bcstrides(od, od)
        along = bcstrides(od, chan)
        if γ !== nothing && β !== nothing
            ewdispatch!(emitctx, out, od, (out, γ, β), (dense, along, along),
                        (t, g, b) -> t * g + b; name = op.id)
        elseif γ !== nothing
            ewdispatch!(emitctx, out, od, (out, γ), (dense, along), (t, g) -> t * g; name = op.id)
        else
            ewdispatch!(emitctx, out, od, (out, β), (dense, along), (t, b) -> t + b; name = op.id)
        end
    end
    return (out, μ, r)
end

"""
    groupnormsplit!(emitctx, op, out, μ, r, x, γ, β, N, C, G, eps)

`native_group_norm` over long groups, as three dispatches: each group's chunks'
statistics (`groupnorm_partial_kernel!`, 8192 values a workgroup), their merge
(`groupnorm_finalize_kernel!`), and one elementwise pass that normalises and
applies the per-channel affine. The tensor is read as `(S, C ÷ G, G, N)` — a
group's channels are adjacent in the reversed layout — so `μ` and `r` broadcast
along the first two axes and `γ`, `β` along the plane and the batch.
"""
function groupnormsplit!(emitctx::EmitCtx, op::Op, out, μ, r, x, γ, β, N::Int, C::Int, G::Int, eps::Float32)
    groups = G * N
    n = length(x) ÷ groups
    wg = 256
    chunk = 8192
    nchunks = cld(n, chunk)
    part = scratch(emitctx, Float32, 3 * nchunks * groups)
    M.dispatch!(emitctx.g, groupnorm_partial_kernel!,
                (part, x, Int32(n), Int32(chunk), Int32(nchunks), Val(wg)),
                nchunks * groups * wg; group = wg, name = "$(op.id).stats")
    M.dispatch!(emitctx.g, groupnorm_finalize_kernel!,
                (μ, r, part, Int32(nchunks), Int32(groups), eps),
                cld(groups, 64) * 64; group = 64, name = "$(op.id).merge")
    od = (n ÷ (C ÷ G), C ÷ G, G, N)
    dense = bcstrides(od, od)
    stat = bcstrides(od, (1, 1, G, N))
    chan = bcstrides(od, (1, C ÷ G, G, 1))
    if γ !== nothing && β !== nothing
        ewdispatch!(emitctx, out, od, (x, μ, r, γ, β), (dense, stat, stat, chan, chan),
                    (t, m, s, g, b) -> (Float32(t) - m) * s * Float32(g) + Float32(b); name = op.id)
    elseif γ !== nothing
        ewdispatch!(emitctx, out, od, (x, μ, r, γ), (dense, stat, stat, chan),
                    (t, m, s, g) -> (Float32(t) - m) * s * Float32(g); name = op.id)
    elseif β !== nothing
        ewdispatch!(emitctx, out, od, (x, μ, r, β), (dense, stat, stat, chan),
                    (t, m, s, b) -> (Float32(t) - m) * s + Float32(b); name = op.id)
    else
        ewdispatch!(emitctx, out, od, (x, μ, r), (dense, stat, stat),
                    (t, m, s) -> (Float32(t) - m) * s; name = op.id)
    end
    return (out, μ, r)
end

"""
`aten::embedding(weight, indices)`: a column gather.

The reversed layout puts the embedding dimension FIRST — `weight` is
`(dim, vocab)` and the result is `(dim, indices...)` — so this gathers columns,
and the indices are torch's 0-based ones. `embedding_kernel!` does that
arithmetic and takes the index tensor flattened, since only its linear order
matters.

One dispatch, and the index tensor is an ordinary read operand: nothing comes to
the host. That is what makes an embedding replayable — the interpreted path's
`value` had already kept it on the device, and this keeps it in the plan.
"""
function emitop!(emitctx::EmitCtx, op::Op, ::Val{Symbol("embedding.default")})
    w = operand(emitctx, op, 1)
    idx = operand(emitctx, op, 2)
    out = dest(emitctx)
    length(out) == 0 && return out
    M.dispatch!(emitctx.g, embedding_kernel!,
                (out, w, M.viewof(idx, (length(idx),)), Int32(length(out))),
                length(out); name = op.id)
    return out
end

"""
`aten::flip` along one or more axes, as one strided read.

The axes are `Val`-parameterised so the per-axis reversal folds; `flip_kernel!`
walks the output flat and `coords4` decomposes it, which is the same shape as
every other rank-4 gather here.
"""
function emitop!(emitctx::EmitCtx, op::Op, ::Val{Symbol("flip.default")})
    x = operand(emitctx, op, 1)
    out = dest(emitctx)
    length(out) == 0 && return out
    d = ints(op.attrs["arg1"])
    jd = Tuple(jdim(Int(k), ndims(x)) for k in (d isa Integer ? [d] : d))
    nd, W4, H4, C4 = flat4(x)
    M.dispatch!(emitctx.g, flip_kernel!, (out, x, Val(jd), W4, H4, C4), nd;
                group = launchgroup(nd), name = op.id)
    return out
end

"""
`aten::avg_pool2d`: a fixed window and stride, where `_adaptive_avg_pool2d`
derives the window from the output size.

torch orders the window and stride `(H, W)` and Julia's first axis is `W`, so
each pair is read from its ends. The output extents come from the declared
buffer rather than being recomputed — a graph that disagreed with its own shape
is a shape error, not something to resolve here.

`count_include_pad` is not modelled, exactly as in `avg_pool2d!`: every call in
the graphs pools with no padding, where the two agree, and a padded one needs
the divisor to switch between the window area and the in-bounds count. Refused
rather than guessed.
"""
function emitop!(emitctx::EmitCtx, op::Op, ::Val{Symbol("avg_pool2d.default")})
    x = operand(emitctx, op, 1)
    out = dest(emitctx)
    length(out) == 0 && return out
    pair(v, dflt) = (u = ints(get(op.attrs, v, dflt));
                     u isa Integer ? (u, u) : Tuple(u))
    kk = pair("arg1", nothing)
    ss = let u = get(op.attrs, "arg2", nothing)
        u === nothing || isempty(ints(u)) ? kk : pair("arg2", nothing)
    end
    pp = pair("arg3", [0, 0])
    all(==(0), pp) || error(
        "DNNKernels: `avg_pool2d` (op $(op.id)) pads by $(pp), and the divisor " *
        "then depends on `count_include_pad`, which `avg_pool2d_kernel!` does " *
        "not model. Every call in the graphs pools without padding.")
    nd, W4, H4, C4 = flat4(out)
    M.dispatch!(emitctx.g, avg_pool2d_kernel!,
                (out, x, Int32(kk[end]), Int32(kk[1]), Int32(ss[end]), Int32(ss[1]),
                 Int32(pp[end]), Int32(pp[1]), W4, H4, C4),
                nd; group = launchgroup(nd), name = op.id)
    return out
end

"""
`aten::grid_sampler_2d`: bilinear resampling at coordinates the graph computed,
which is how every optical-flow warp reaches the device.

`grid` is `(2, W, H, N)` after reversal — coordinates first — and the output
takes its spatial extents from the grid and its channels from `x`, which is what
the declared buffer already says.

Both of torch's conventions are read and neither assumed. `align_corners`
changes the coordinate mapping, and `padding_mode` decides what a sample outside
the image is: 0 zeros, 1 border, 2 reflection. BasicVSR++ uses 0 and 1, and
treating border as zeros leaves a dark rim the next warp amplifies. Reflection
is refused rather than approximated by either of the other two.
"""
function emitop!(emitctx::EmitCtx, op::Op, ::Val{Symbol("grid_sampler_2d.default")})
    x = operand(emitctx, op, 1)
    grid = operand(emitctx, op, 2)
    out = dest(emitctx)
    length(out) == 0 && return out
    align = Bool(something(get(op.attrs, "arg4", nothing), true))
    mode = Int(something(get(op.attrs, "arg3", nothing), 0))
    mode in (0, 1) || error(
        "DNNKernels: `grid_sampler_2d` (op $(op.id)) has padding_mode $(mode), " *
        "and only zeros (0) and border (1) are declared. Reflection is a " *
        "different coordinate fold, not one of these two with a different " *
        "constant.")
    pad = mode == 1 ? :border : :zeros
    nd, W4, H4, C4 = flat4(out)
    M.dispatch!(emitctx.g, grid_sample2d_kernel!,
                (out, x, grid, Val(align), Val(pad), W4, H4, C4, samplingprecision(emitctx.dev)), nd;
                group = launchgroup(nd), name = op.id)
    return out
end

"""
`torchvision.deform_conv2d`: modulated deformable convolution v2, which is what
BasicVSR++'s `SecondOrderDeformableAlignment` runs 16 times a clip.

Not an ATen op — it survives `run_decompositions` because it is a registered
custom operator, which is what we want: one graph node instead of a scatter of
index arithmetic to re-fuse.

torch orders the stride, padding and dilation `(h, w)` and Julia's first axis is
`w`, so each pair is read in that order from `arg5` onward. The mask is optional
and a `Val` decides, with the offset standing in for it when absent — a kernel
cannot be handed `nothing` for an array it indexes.
"""
const DEFORM_IM2COL = Ref(true)

function emitop!(emitctx::EmitCtx, op::Op,
                 ::Val{Symbol("torchvision.deform_conv2d.default")})
    x = operand(emitctx, op.ins[1])
    w = operand(emitctx, op.ins[2])
    offset = operand(emitctx, op.ins[3])
    mask = length(op.ins) >= 4 ? operand(emitctx, op.ins[4]) : nothing
    bias = length(op.ins) >= 5 ? operand(emitctx, op.ins[5]) : nothing
    out = dest(emitctx)
    length(out) == 0 && return out
    a(k, d) = Int(something(get(op.attrs, k, nothing), d))

    # im2col + GEMM, when the weights are one group.
    #
    # Nothing in the gather depends on the OUTPUT channel, so the direct kernel below
    # re-reads every bilinear sample `Cout` times — sixty-four times, on BasicVSR++,
    # where these sixteen ops were 840 ms of a 969 ms frame at 0.0115 TFLOP/s. Built
    # once into `(W*H*N, KW*KH*Cin)` the product is an ordinary GEMM, which on a
    # backend with a library one is the library.
    #
    # `groups == 1` only: with several weight groups the product is one GEMM per
    # group over its own slice of the columns, and the direct kernel already handles
    # it. `arg11` is the weight groups and `arg12` the DEFORM groups, which are a
    # partition of the input channels and cost nothing here.
    KW, KH, Cin, Cout = size(w)
    npix = length(out) ÷ Cout
    if a("arg11", 1) == 1 && length(out) > 0 && DEFORM_IM2COL[]
        col = scratch(emitctx, eltype(out), npix, KW * KH * Cin)
        M.dispatch!(emitctx.g, deform_im2col_kernel!,
                    (col, x, offset, mask === nothing ? offset : mask,
                     Int32(a("arg5", 1)), Int32(a("arg6", 1)),
                     Int32(a("arg7", 0)), Int32(a("arg8", 0)),
                     Int32(a("arg9", 1)), Int32(a("arg10", 1)),
                     Int32(a("arg12", 1)), Val(mask !== nothing),
                     Int32(KW), Int32(KH), Int32(size(out, 1)), Int32(size(out, 2)),
                     Int32(npix), samplingprecision(emitctx.dev)),
                    length(col); group = launchgroup((length(col),)),
                    name = "$(op.id).im2col")
        # `out` is `(W, H, Cout, N)` and its memory is `(W*H*N, Cout)`; `w` is
        # `(KW, KH, Cin, Cout)` and its memory is `(KW*KH*Cin, Cout)`. Both reshapes
        # are free, and the column order the kernel wrote is `w`'s own.
        gemm!(emitctx, op, M.viewof(out, (npix, Cout)), col,
              M.viewof(w, (KW * KH * Cin, Cout)))
        # The bias afterwards rather than as the GEMM's, because it is one value per
        # OUTPUT CHANNEL — axis 3 of `(W, H, Cout, N)` — and not per row of the
        # product. One elementwise pass, the same one the convolution path emits.
        if bias !== nothing
            od = size(out)
            bd = ntuple(k -> k == 3 ? length(bias) : 1, length(od))
            ewdispatch!(emitctx, out, od, (out, bias),
                        (bcstrides(od, od), bcstrides(od, bd)), +;
                        name = "$(op.id).bias")
        end
        return out
    end

    nd, W4, H4, C4 = flat4(out)
    M.dispatch!(emitctx.g, deform_conv2d_kernel!,
                (out, x, offset, mask === nothing ? offset : mask, w, bias,
                 Int32(a("arg5", 1)), Int32(a("arg6", 1)),
                 Int32(a("arg7", 0)), Int32(a("arg8", 0)),
                 Int32(a("arg9", 1)), Int32(a("arg10", 1)),
                 Int32(a("arg12", 1)), Int32(a("arg11", 1)),
                 Val(mask !== nothing), W4, H4, C4, samplingprecision(emitctx.dev)),
                nd; group = launchgroup(nd), name = op.id)
    return out
end

"""
`aten::_fused_rms_norm`, as ONE dispatch: one workgroup per group, reducing
through workgroup memory.

The normalised axes have to be leading and dense, which is what the reversed
layout gives and what a declared operand always is — `hoistpermutes` resolved
the permutes at build and a materialised view is its own transient. So the
six-pass fallback `runop!` carries for a permuted view has nothing to do here,
and with it goes the `sqaccum` subtlety that fallback needed: the kernel
accumulates in fp32 by construction.

Both results are declared. The reciprocal standard deviation is what a backward
pass reads and the kernel writes it either way; `destor` gives it scratch when
the graph declares none.
"""
function emitop!(emitctx::EmitCtx, op::Op, ::Val{Symbol("_fused_rms_norm.default")})
    a = operand(emitctx, op.ins[1])
    γ = length(op.ins) >= 2 ? operand(emitctx, op.ins[2]) : nothing
    out = dest(emitctx, 0)
    nshape = ints(op.attrs["arg1"])
    C = prod(size(a, i) for i in 1:length(nshape))
    length(a) % C == 0 || error(
        "DNNKernels: `_fused_rms_norm` (op $(op.id)) normalises $(C) elements " *
        "of a $(size(a)) operand, which does not divide it. The normalised axes " *
        "have to be leading and dense here; `hoistpermutes` is what makes them " *
        "so.")
    groups = length(a) ÷ C
    ε = Float32(something(get(op.attrs, "arg3", nothing), eps(float(eltype(a)))))
    rstd = destor(emitctx, 1, Float32, (groups,))
    # One subgroup per group where the width allows it, exactly as
    # `native_layer_norm` above decides it. RMS norm normalises the HEAD WIDTH,
    # which is small — 128 in Hunyuan3D's DiT — so the portable kernel was
    # launching `LN_WG` threads to reduce `C` elements and paying `log2(LN_WG)`
    # barriers for the privilege.
    rowsg = layernormwg(C)
    sg = M.caps(emitctx.dev).subgroup
    if sg > 0 && rowsg <= sg && sg % rowsg == 0
        M.dispatch!(emitctx.g, rmsnorm_shfl_kernel!,
                    (out, rstd, a, γ === nothing ? a : γ, Int32(C), Int32(groups), ε,
                     Val(sg), Val(rowsg), Val(γ !== nothing)),
                    cld(groups, sg ÷ rowsg) * sg; group = sg, name = op.id)
    else
        M.dispatch!(emitctx.g, rmsnorm_kernel!,
                    (out, rstd, a, γ === nothing ? a : γ, Int32(C), ε,
                     Val(γ !== nothing)),
                    groups * LN_WG; group = LN_WG, name = op.id)
    end
    return (out, rstd)
end

"""
The grouped RMS norm produced by `fusegroupedrms`, as one declared dispatch.

This is the recorded counterpart of the backend-independent `runop!` route in
`ops.jl`: it declares the same KernelAbstractions kernel into Mantle's graph.
There is deliberately no Lava- or ROCm-specific implementation here.
"""
function emitop!(emitctx::EmitCtx, op::Op, ::Val{Symbol("fused.groupedrms")})
    a = operand(emitctx, op.ins[1])
    γ = operand(emitctx, op.ins[2])
    out = dest(emitctx)
    C = Int(op.attrs["C"])
    NG = Int(op.attrs["ng"])
    ε = Float32(op.attrs["eps"])
    C > 0 || error("DNNKernels: `fused.groupedrms` (op $(op.id)) has C=$C")
    NG > 0 || error("DNNKernels: `fused.groupedrms` (op $(op.id)) has ng=$NG")
    length(a) % C == 0 || error(
        "DNNKernels: `fused.groupedrms` (op $(op.id)) groups $(length(a)) " *
        "elements into groups of $C, which does not divide evenly.")
    length(γ) == C * NG || error(
        "DNNKernels: `fused.groupedrms` (op $(op.id)) needs $(C * NG) gain " *
        "values for $NG groups of $C, but received $(length(γ)).")
    groups = length(a) ÷ C
    # `rmsgroup(C)` and not `LN_WG`: a row of 128 reduced by 128 lanes is one
    # value a lane and seven barriers, and Qwen-Image 2.1 norms per head.
    wg = rmsgroup(C)
    M.dispatch!(emitctx.g, groupedrms_kernel!,
                (out, a, γ, Int32(C), Int32(NG), ε,
                 Val(Bool(get(op.attrs, "midround", false))), Val(wg)),
                groups * wg; group = wg, name = op.id)
    return out
end

"""The fused SwiGLU produced by `fuseswiglu`, as one declared dispatch."""
emitop!(emitctx::EmitCtx, op::Op, ::Val{Symbol("fused.swiglu")}) =
    swiglu!(emitctx, op, dest(emitctx))

# Disable to compare against separate projection and SwiGLU passes.
const Q8GATEUP = Ref(true)

function q8gateuphalf(g, id, root, h, t, dims)
    b = g.buffers[id]
    # Exporters may reshape each slice without changing its linear order.
    while b.kind === :view && b.viewop in ("view.default", "reshape.default")
        b.dtype === t && prod(evalshape(b.shape,dims)) == h || return nothing
        b = g.buffers[b.of]
    end
    b.kind === :view && b.of == root && b.viewop == "slice.Tensor" &&
        evalshape(b.shape,dims) == (h,1) && b.dtype === t &&
        get(b.attrs,"arg1",nothing) == 1 && get(b.attrs,"arg4",1) == 1 || return nothing
    get(b.attrs,"arg2",-1)
end

# Only adjacent, private decode projections: moving a read across another op
# could cross an in-place update, and escaping halves must still be written.
function q8gateupmatch(g, mm, sw, weights, dims, esc, bound)
    mm.aten == "mm.default" && length(mm.ins) == 2 || return false
    sw.aten in ("fused.swiglu", "fused.swiglumm") || return false
    haskey(sw.attrs, "residual") && return false
    wb = g.buffers[mm.ins[2]]
    wb.kind === :weight || return false
    a = weights[wb.key]
    a isa QInt8Matrix || return false
    m, k = size(a)
    iseven(m) && m > 0 || return false
    evalshape(g.buffers[mm.out].shape, dims) == (m, 1) || return false
    evalshape(g.buffers[mm.ins[1]].shape, dims) == (k, 1) || return false
    t = g.buffers[mm.out].dtype
    t in (Float16, Float32) || return false
    h = m ÷ 2
    offsets = [q8gateuphalf(g,id,mm.out,h,t,dims) for id in sw.ins[1:2]]
    (offsets == [0, h] || offsets == [h, 0]) || return false
    any(id -> viewroot(g, id) == mm.out, union(esc, Set(keys(bound)))) && return false
    any(op -> op.id != sw.id && any(id -> viewroot(g, id) == mm.out, op.ins), g.ops) && return false
    if sw.aten == "fused.swiglumm"
        dw = g.buffers[sw.ins[3]]
        dw.kind === :weight && !(weights[dw.key] isa ConvRotQInt8Matrix) || return false
    end
    maximum((m, k, 4cld(m,4) * q8split(m,k))) <= typemax(Int32)
end

function emitq8gateup!(ctx, mm, sw)
    a, b = operand(ctx, mm, 2), operand(ctx, mm, 1)
    m, k = size(a)
    mg, splits = size(a.q, 1), q8split(m,k)
    parts = scratch(ctx, Float32, 4mg, 1, splits)
    M.dispatch!(ctx.g, q8gemv_kernel!,
        (parts, a.q, b, Int32(mg), Int32(4mg), Int32(k),
         Int32(cld(k,splits)), Int32(mg*splits)), mg*splits;
        group=256, name="$(mm.id).q8")
    ctx.outid[] = sw.out
    h = sw.aten == "fused.swiglu" ? dest(ctx) :
        scratch(ctx, sw.attrs["dtype"], m÷2, 1)
    gateoff, upoff = (q8gateuphalf(ctx.aten,id,mm.out,m÷2,
        ctx.aten.buffers[mm.out].dtype,ctx.dims) for id in sw.ins[1:2])
    M.dispatch!(ctx.g, q8gateup_reduce!,
        (h, parts, a.scale, Int32(m÷2), Int32(4mg), Int32(splits),
         Int32(gateoff), Int32(upoff), Val(ctx.aten.buffers[mm.out].dtype)), m÷2;
        group=256, name="$(sw.id).gateup")
    sw.aten == "fused.swiglu" && return h
    gemm!(ctx, sw, dest(ctx), operand(ctx, sw, 3), h)
end

"""`silu(gate) * up` of `op`'s first two inputs, into `out`, as one dispatch."""
function swiglu!(emitctx::EmitCtx, op::Op, out; name::AbstractString = op.id)
    # In place off whatever the halves are views OF, which is what the
    # interpreted `runop!` has always done and the declared path did not.
    # `fuseqkv` stacks the gate and the up projection into ONE product, so both
    # operands are strided windows of it — and `operand` resolving them means
    # two copies of 101 MB, 1.41 ms each, before a kernel that then runs no
    # faster on the dense copies than on the windows (2.43 ms against 2.57 at
    # Qwen-Image 2.1's `12288 x 4118`).
    sg = stridedoperand(emitctx, op.ins[1])
    su = stridedoperand(emitctx, op.ins[2])
    if sg !== nothing && su !== nothing && sg.dims == su.dims &&
       length(sg.dims) == length(su.dims) &&
       prod(sg.dims) == length(out) &&
       max(length(sg.parent), length(su.parent)) <= typemax(Int32) &&
       max(sg.offset, su.offset) + 1 <= typemax(Int32)
        # A run on the innermost axis is worth more than any group shape — see
        # `swiglu_run_kernel!` for the measurement. `out` is dense over `sg.dims`,
        # so its strides are the cumulative product and its innermost is 1.
        os = ntuple(d -> d == 1 ? 1 : prod(sg.dims[1:d-1]), length(sg.dims))
        V = swiglurun(sg.dims, sg.strides, su.strides, os)
        if V !== nothing && prod(sg.dims) ÷ V <= typemax(Int32)
            nd = ntuple(d -> d == 1 ? sg.dims[1] ÷ V : sg.dims[d], length(sg.dims))
            M.dispatch!(emitctx.g, swiglu_run_kernel!,
                        (swiglustridedflat(out),
                         swiglustridedflat(sg.parent), swiglustridedflat(su.parent),
                         Int32(sg.offset + 1), Int32(su.offset + 1), Int32(1),
                         map(Int32, sg.strides), map(Int32, su.strides),
                         map(Int32, os), Val(V), nd),
                        prod(nd); group = 256, name)
            return out
        end
        M.dispatch!(emitctx.g, swiglu_strided_kernel!,
                    (M.viewof(out, sg.dims), swiglustridedflat(sg.parent),
                     swiglustridedflat(su.parent),
                     Int32(sg.offset + 1), Int32(su.offset + 1),
                     map(Int32, sg.strides), map(Int32, su.strides)),
                    prod(sg.dims); group = 256, name)
        return out
    end
    gate = operand(emitctx, op.ins[1])
    up = operand(emitctx, op.ins[2])
    size(gate) == size(up) == size(out) || error(
        "DNNKernels: `fused.swiglu` (op $(op.id)) needs equal gate, up and " *
        "output shapes, got $(size(gate)), $(size(up)) and $(size(out)).")
    M.dispatch!(emitctx.g, swiglu_kernel!,
                (out, gate, up, Int64(length(gate))), length(gate);
                name)
    return out
end

"""The 1-D form of a SwiGLU operand's root, which the strided kernel indexes."""
swiglustridedflat(r) = reshape(r, length(r))
swiglustridedflat(x::Union{M.Buffer,M.TransientBuffer,M.ResourceView,M.BufferRange}) =
    M.viewof(x, (length(x),))

"""
    ropestrides(op, x, cs, sn) -> (d2, d3, s2, s3, s4)

How a rotary's cosine and sine tables broadcast against the tensor they rotate:
`x`'s extents along its axes 2 and 3, and the tables' strides along `x`'s axes
2 to 4, zero on an axis they broadcast over. Torch aligns shapes from the last
axis, which is the FIRST in Julia order, so a table with fewer axes than `x` is
missing trailing Julia axes.

What this replaced assumed one layout: tables `(H, T)` against `x` as
`(H, T, heads, batch)`, which is every HF language model. Qwen3-VL's vision
tower rotates `(H, heads, tokens)` with `(H, 1, tokens)` tables, and was read
by head instead of by token: the tower's output came out 99% wrong, with no
error. A layout that does not broadcast is refused here rather than guessed.
"""
function ropestrides(op::Op, x, cs, sn)
    N = ndims(x)
    N <= 4 || error("DNNKernels: `$(op.aten)` (op $(op.id)) rotates a $N-D tensor; " *
                    "the kernel indexes up to four axes.")
    size(cs) == size(sn) || error(
        "DNNKernels: `$(op.aten)` (op $(op.id)) has cosine $(size(cs)) and sine $(size(sn)) tables.")
    ndims(cs) <= 4 || error("DNNKernels: `$(op.aten)` (op $(op.id)) has a $(ndims(cs))-D cosine table.")
    xs = ntuple(k -> k <= N ? size(x, k) : 1, 4)
    cz = ntuple(k -> k <= ndims(cs) ? size(cs, k) : 1, 4)
    cz[1] == xs[1] || error(
        "DNNKernels: `$(op.aten)` (op $(op.id)) rotates heads of $(xs[1]) with tables of $(cz[1]).")
    stride = (1, cz[1], cz[1] * cz[2], cz[1] * cz[2] * cz[3])
    s = ntuple(4) do k
        k == 1 && return 1
        cz[k] == xs[k] && return stride[k]
        cz[k] == 1 && return 0
        error("DNNKernels: `$(op.aten)` (op $(op.id)) has $(size(cs)) tables that do not " *
              "broadcast against the $(size(x)) tensor they rotate.")
    end
    (Int32(xs[2]), Int32(xs[3]), Int32(s[2]), Int32(s[3]), Int32(s[4]))
end

"""The fused rotary embedding produced by `fuserope`, declared once for every backend."""
function emitop!(emitctx::EmitCtx, op::Op, ::Val{Symbol("fused.rope")})
    x = operand(emitctx, op.ins[1])
    cs = operand(emitctx, op.ins[2])
    sn = operand(emitctx, op.ins[3])
    out = dest(emitctx)
    H = size(x, 1)
    iseven(H) || error(
        "DNNKernels: `fused.rope` (op $(op.id)) needs an even head size, got $H.")
    d2, d3, s2, s3, s4 = ropestrides(op, x, cs, sn)
    M.dispatch!(emitctx.g, rope_kernel!,
                (out, x, cs, sn, Int32(H), Int32(H ÷ 2), d2, d3, s2, s3, s4,
                 Int64(length(x))), length(x); name = op.id)
    return out
end

"""The interleaved rotary produced by `fusepairrope`, as one declared dispatch."""
function emitop!(emitctx::EmitCtx, op::Op, ::Val{Symbol("fused.pairrope")})
    x = operand(emitctx, op.ins[1])
    cs = operand(emitctx, op.ins[2])
    sn = operand(emitctx, op.ins[3])
    out = dest(emitctx)
    P = Int(op.attrs["P"])
    C = size(x, 1)
    C == 2P || error(
        "DNNKernels: `fused.pairrope` (op $(op.id)) rotates $P pairs of a " *
        "head of $C.")
    length(out) == length(x) || error(
        "DNNKernels: `fused.pairrope` (op $(op.id)) writes $(length(out)) " *
        "elements from $(length(x)).")
    H = size(x, 2)
    npair = length(x) ÷ 2
    # Per token and per component, not per head: the tables are `(P, tokens)`
    # against `x`'s `(2P, heads, tokens, batch)`.
    length(cs) >= npair ÷ H && length(sn) >= npair ÷ H || error(
        "DNNKernels: `fused.pairrope` (op $(op.id)) needs $(npair ÷ H) cosine " *
        "and sine values, got $(length(cs)) and $(length(sn)).")
    M.dispatch!(emitctx.g, pairrope_kernel!,
                (out, x, cs, sn, Val(P), Val(H), Int32(npair)), npair; name = op.id)
    return out
end

"""
The grouped RMS norm and the interleaved rotary behind it, which `fusermsrope`
makes one op, as one dispatch that reads the head where it lies.

The input is taken as a strided window where it is one, `(C, heads, tokens)`
with each head contiguous: Qwen-Image 2.1's query and key heads are windows of
the QKV product, and resolving the operand is a 34 MB copy per window.
"""
function emitop!(emitctx::EmitCtx, op::Op, ::Val{Symbol("fused.rmsrope")})
    γ = operand(emitctx, op.ins[2])
    cs = operand(emitctx, op.ins[3])
    sn = operand(emitctx, op.ins[4])
    out = dest(emitctx)
    C = Int(op.attrs["C"])
    NG = Int(op.attrs["ng"])
    P = Int(op.attrs["P"])
    C == 2P && size(out, 1) == C || error(
        "DNNKernels: `fused.rmsrope` (op $(op.id)) norms groups of $C and rotates " *
        "$P pairs of a head of $(size(out, 1)).")
    length(γ) == C * NG || error(
        "DNNKernels: `fused.rmsrope` (op $(op.id)) needs $(C * NG) gain values " *
        "for $NG groups of $C, but received $(length(γ)).")
    NH = size(out, 2)
    groups = length(out) ÷ C
    length(cs) >= P * (groups ÷ NH) && length(sn) >= P * (groups ÷ NH) || error(
        "DNNKernels: `fused.rmsrope` (op $(op.id)) needs $(P * (groups ÷ NH)) cosine " *
        "and sine values, got $(length(cs)) and $(length(sn)).")
    s = stridedoperand(emitctx, op.ins[1])
    a, abase, hs, ts = if s !== nothing && s.dims == size(out) && length(s.dims) >= 3 &&
                          s.strides[1] == 1 &&
                          all(==(1), s.dims[4:end]) &&
                          length(s.parent) <= typemax(Int32)
        swiglustridedflat(s.parent), s.offset, s.strides[2], s.strides[3]
    else
        x = operand(emitctx, op.ins[1])
        length(x) == length(out) || error(
            "DNNKernels: `fused.rmsrope` (op $(op.id)) writes $(length(out)) " *
            "elements from $(length(x)).")
        x, 0, C, C * NH
    end
    wg = rmsgroup(C)
    M.dispatch!(emitctx.g, rmsrope_kernel!,
                (out, a, γ, cs, sn, Int32(abase), Int32(hs), Int32(ts), Int32(NG),
                 Float32(op.attrs["eps"]), Val(C), Val(NH),
                 Val(Bool(get(op.attrs, "midround", false))), Val(wg),
                 Val(op.attrs["normdtype"])),
                groups * wg; group = wg, name = op.id)
    return out
end

"""RoPE fused with its in-place KV-cache store, declared through Mantle."""
function emitop!(emitctx::EmitCtx, op::Op, ::Val{Symbol("fused.ropecache")})
    x = operand(emitctx, op.ins[1])
    cs = operand(emitctx, op.ins[2])
    sn = operand(emitctx, op.ins[3])
    cache = operand(emitctx, op.ins[4])
    indices = operand(emitctx, op.ins[5])
    H = size(x, 1)
    iseven(H) || error(
        "DNNKernels: `fused.ropecache` (op $(op.id)) needs an even head size, got $H.")
    _, _, s2, s3, s4 = ropestrides(op, x, cs, sn)
    length(indices) >= size(x, 2) || error(
        "DNNKernels: `fused.ropecache` (op $(op.id)) needs one cache index per " *
        "token, got $(length(indices)) for $(size(x, 2)) tokens.")
    M.dispatch!(emitctx.g, rope_store_kernel!,
                (cache, x, cs, sn, indices, Int32(H), Int32(H ÷ 2),
                 s2, s3, s4, Val(ndims(x)), Val(size(x)), Int64(length(x))),
                length(x); name = op.id)
    emitctx.res[op.out] = cache
    return cache
end

"""
    resultread(emitctx, i) -> Bool

Does the GRAPH read element `i` of the op being emitted?

`maybedest` answers a different question, whether a resource was declared for
it, and under `keepall` every element has one whether or not anything reads it.
An emit that produces some of a torch schema's results and not others has to ask
about the graph, so it asks the graph.
"""
resultread(emitctx::EmitCtx, i::Integer) =
    any(values(emitctx.aten.buffers)) do b
        b.kind === :view && occursin("getitem", b.viewop) &&
            b.of == emitctx.outid[] && Int(b.attrs["arg1"]) == i
    end

"""
`aten::lstm.input`: a whole recurrent layer as one op, declared.

Three passes per direction and one of them is the recurrence:

  * `w_ih` transposed to `(4H, D)`, so the input projection is a GEMM in the
    layout `gemm!` reads;
  * that projection over the WHOLE sequence at once, with `b_ih` in its store.
    `W_ih x_t` does not depend on `h`, which is what leaves a sequential loop
    small enough to fit in one workgroup;
  * `w_hh` transposed to `(4H, H)`, which is worth 6x inside the loop;
  * `lstm_kernel!`, one workgroup carrying `h` and `c` in shared
    memory across every timestep.

`kernels/extern/lstm.jl` has the arithmetic and the measurements. What changes
here is only where the intermediates live: `Gx` and the two transposed copies
were `scratch!` from an arena that reset per op, so their bytes could never be
reused by anything else; declared, the placer aliases them against the whole
graph.

The transposes are per REPLAY, not per model, because a weight's layout is not
something an emit may rewrite; `hoistpermutes` is the pass that does that, and
it works on `permute` ops the export produced rather than on the inside of a
composite op. 3.6 MB of copies per layer against a recurrence that reads `WhhT`
once per timestep.

Which configurations are accepted is `lstmconfig`'s, shared with the interpreted
route. The state is NOT returned: `lstm_kernel!` keeps `h` and `c` in shared
memory and never writes them out, so a graph that reads them is refused rather
than handed memory nothing wrote.
"""
function emitop!(emitctx::EmitCtx, op::Op, ::Val{Symbol("lstm.input")})
    x = operand(emitctx, op.ins[1])                       # (D, T, N)
    hx = [operand(emitctx, String(e)[2:end]) for e in op.attrs["arg1"]]
    ps = [operand(emitctx, String(e)[2:end]) for e in op.attrs["arg2"]]
    # Which configurations are this recurrence is the KERNEL's contract, so it
    # is stated once beside the kernel and both routes read it.
    D, nsteps, H, ndir = lstmconfig(op, x, ps)
    for i in 1:2
        resultread(emitctx, i) || continue
        error("DNNKernels: `lstm` (op $(op.id)) is read for element $(i), its " *
              "final $(i == 1 ? "h" : "c"). `lstm_kernel!` keeps the state in " *
              "shared memory and writes out only the per-step output, so there " *
              "is nothing to return for it.")
    end
    out = dest(emitctx, 0)
    size(out, 1) == ndir * H || error(
        "DNNKernels: `lstm` (op $(op.id)) produces $(ndir * H) features per " *
        "step and its result is declared $(size(out)).")
    size(out, 2) == nsteps || error(
        "DNNKernels: `lstm` (op $(op.id)) reads $(nsteps) steps and its result " *
        "is declared $(size(out)), which holds $(size(out, 2)) of them. The " *
        "export writes a composite op's result shapes from the TRACE; see " *
        "`resultshapes`.")
    outm = M.viewof(out, (ndir * H, nsteps))
    x2 = M.viewof(x, (D, nsteps))
    h0, c0 = hx[1], hx[2]
    group = lstmgroup(emitctx.dev, H)
    for d in 0:(ndir - 1)
        w_ih, w_hh, b_ih, b_hh = ps[4d + 1], ps[4d + 2], ps[4d + 3], ps[4d + 4]
        # `(D, 4H)` -> `(4H, D)` and `(H, 4H)` -> `(4H, H)`: one parent stride
        # per axis of the copy, which is what a transpose is to `stridedcopy!`.
        w_ihT = scratch(emitctx, Float32, 4H, D)
        M.dispatch!(emitctx.g, stridedcopy!, (w_ihT, (4H, D), w_ih, (D, 1), 0),
                    4H * D; name = "$(op.id).ihT$(d)")
        Gx = scratch(emitctx, Float32, 4H, nsteps)
        gemm!(emitctx, op, Gx, w_ihT, x2; bias = b_ih)
        WhhT = scratch(emitctx, Float32, 4H, H)
        M.dispatch!(emitctx.g, stridedcopy!, (WhhT, (4H, H), w_hh, (H, 1), 0),
                    4H * H; name = "$(op.id).hhT$(d)")
        # The initial state is `(H, N, ndir)`, so a direction's is one plane.
        plane = d * size(h0, 1) * size(h0, 2)
        M.dispatch!(emitctx.g, lstm_kernel!,
                    (outm, Gx, WhhT, b_hh,
                     M.viewof(h0, (H,); offset = plane),
                     M.viewof(c0, (H,); offset = plane),
                     nsteps, d * H, Val(H), Val(d == 1), Val(group)),
                    group; group, name = "$(op.id).dir$(d)")
    end
    return (out,)
end

"""
`aten::scatter.src`: `self` with `src` written at the coordinates `index` names
along one axis.

Two passes, and the first is the whole of `self` — the same trade
`slice_scatter` makes and for the same reason: the graph may read `self` after
this op, so writing into its bytes would change a value something else wants.
Where it does not, `Aliasing` notices, because the copy declares a read of
`self` and a write of `out`.

The scatter itself is `ndrange = size(idx)`, one thread per index element, and
the index values are torch's 0-based ones.
"""
function emitop!(emitctx::EmitCtx, op::Op, ::Val{Symbol("scatter.src")})
    a = operand(emitctx, op, 1)
    idx = operand(emitctx, op, 3)
    src = operand(emitctx, op, 4)
    out = dest(emitctx)
    n = ndims(out)
    d = jdim(Int(op.attrs["arg1"]), n)
    size(idx) == size(src) || error(
        "DNNKernels: `scatter.src` (op $(op.id)) has index $(size(idx)) and " *
        "src $(size(src)); they index the same positions, so they are the same " *
        "shape.")
    ndims(idx) == n || error(
        "DNNKernels: `scatter.src` (op $(op.id)) has a $(ndims(idx))-d index " *
        "and a $(n)-d self.")
    od = size(out)
    ewdispatch!(emitctx, out, od, (a,), (bcstrides(od, size(a)),), identity;
                name = "$(op.id).self")
    length(idx) == 0 && return out
    # Flat: the kernel decomposes the index itself now — see `scatter_kernel!`.
    M.dispatch!(emitctx.g, scatter_kernel!, (out, idx, src, Val(d), Val(n)),
                length(idx); name = op.id)
    return out
end

"""
`aten::topk`: the `k` largest along one axis, and where they were.

Two dispatches of one body, `Val(WANTIDX)` choosing which result it stores --
the same shape `max.dim` has, for the same reason: a kernel writes one element
per thread and these are two tensors.

One thread per OUTPUT element, so the thread producing rank `r` re-runs the
selection `r+1` times: O(k*n) per slice with no sort, no shared memory and no
cross-thread agreement. `TOPK_MAX_N` is where that stops being the right trade
and it refuses rather than degrading, as does `largest = false`.
"""
function emitop!(emitctx::EmitCtx, op::Op, ::Val{Symbol("topk.default")})
    a = operand(emitctx, op.ins[1])
    # A graph may read only where the k largest are (a detector picking its
    # queries); the values pass, a full selection per element, is then skipped.
    vals = maybedest(emitctx, 0)
    k = Int(op.attrs["arg1"])
    d = jdim(Int(get(op.attrs, "arg2", -1)), ndims(a))
    Bool(something(get(op.attrs, "arg3", nothing), true)) || error(
        "DNNKernels: `topk` (op $(op.id)) asks for the SMALLEST k, and " *
        "`topk_body` selects the largest. That is a different comparison, not " *
        "this one with a flag.")
    nn = size(a, d)
    k <= nn || error(
        "DNNKernels: `topk` (op $(op.id)) asks for $(k) of axis $(d), which " *
        "has $(nn).")
    sz = ntuple(i -> i == d ? k : size(a, i), ndims(a))
    inds = destor(emitctx, 1, eltype(something(vals, a)), sz)
    if nn > TOPK_MAX_N
        # A long axis (a detector choosing 300 of 13125 anchors): radix
        # selection in one workgroup per slice, see `topk_large_kernel!`.
        k <= TOPK_LARGE_K || error(
            "DNNKernels: `topk` (op $(op.id)) keeps $(k) of an axis of $(nn); " *
            "`topk_large_kernel!` holds at most $(TOPK_LARGE_K) in workgroup memory.")
        pre = prod(ntuple(i -> size(a, i), d - 1); init = 1)
        slices = length(a) ÷ nn
        M.dispatch!(emitctx.g, topk_large_kernel!,
                    (something(vals, inds), inds, a, Val(TOPK_LARGE_WG), Val(k), pre, nn, Val(vals !== nothing)),
                    TOPK_LARGE_WG * slices; group = TOPK_LARGE_WG, name = op.id)
        return (vals, inds)
    end
    vals === nothing || mapbody!(emitctx, op, topk_body, vals, a, Val(d), Val(false);
                                 name = "$(op.id).values")
    mapbody!(emitctx, op, topk_body, inds, a, Val(d), Val(true);
             name = "$(op.id).indices")
    return (vals, inds)
end

"""
    viewowner(r) -> resource

The resource whose bytes `r` names: a view's parent, transitively.

`Mantle.rootresource` answers this for a `BufferRange` and an `Attr` and NOT for
a `ResourceView`, deliberately — it decides which resource a USAGE names, and
folding views into their parent there would change what orders against what for
every graph. The question here is narrower: does writing through `r` reach the
caller's storage, or a copy of it. A `Buffer` is the caller's; a
`TransientBuffer` is the placer's.
"""
viewowner(r) = r
viewowner(r::M.ResourceView) = viewowner(r.parent)

"""
`aten::index_put(self, indices, values)` with ONE index tensor: `self` with the
rows `indices` names along that axis replaced.

This is how a KV cache is written — Whisper's decoder does it eight times a step,
and K2 Horizon 32B sixty-four times a token.

**The index never comes to the host.** `hostidx` in `runop!` downloads it to
build a Julia `view`, and a download is a `flush!` plus `vkWaitSemaphores`: on
Horizon that drained the queue 128 times per token, 1232 of 1458 profile samples
inside `execute!`. A recorded plan could not do it at all — a host read during a
recording sees a buffer that has not been written. Declared, the index is an
ordinary read operand and `indexput_kernel!` does the arithmetic.

The declared route supports both replacement and fp32 atomic accumulation for
one indexed axis. `inplace`, which `foldcacheupdate` sets only after proving the
cache slice is a safe graph-input view, aliases `op.out` to that storage instead
of declaring or copying a result. Advanced indexing with multiple index tensors
is still refused: it needs a general device-side coordinate mapping rather than
the host `view` used by `runop!`.
"""
function emitop!(emitctx::EmitCtx, op::Op, ::Val{Symbol("index_put.default")})
    a = operand(emitctx, op, 1)
    src = operand(emitctx, op.ins[end])
    n = ndims(a)
    inplace = Bool(something(get(op.attrs, "inplace", nothing), false))
    # IN PLACE: the result IS `self`, so there is no copy and no buffer of its
    # own — `consumedids` gave it none. The write has to land in the caller's
    # bytes, which means `self` must be a DESCRIPTOR over them and not a
    # materialised copy of them; a trailing-axis `select.int` is (see
    # `viewfor`), and anything else is refused rather than written to a copy
    # nobody reads.
    out = if inplace
        viewowner(a) isa M.Buffer || error(
            "DNNKernels: `index_put` (op $(op.id)) is `inplace`, so it writes " *
            "through its `self` — but `self` resolved to a " *
            "$(typeof(viewowner(a))), which is storage of its own rather than a " *
            "window onto the caller's. `viewfor` materialises any view that " *
            "moves its elements, and a write into that copy would leave the " *
            "caller's cache unwritten.")
        emitctx.res[op.out] = a
        a
    else
        dest(emitctx)
    end
    accum = Bool(something(get(op.attrs, "arg3", nothing), false))
    # The index tensors, by Julia axis. torch lists them from the last dim.
    ids = Tuple{Int,Any}[]
    for (k, e) in enumerate(op.attrs["arg1"])
        e === nothing && continue
        jd = n - k + 1
        1 <= jd <= n || error(
            "DNNKernels: `index_put` (op $(op.id)) indexes torch dim $(k - 1) of " *
            "a $(n)-d input.")
        push!(ids, (jd, operand(emitctx, String(e)[2:end])))
    end
    length(ids) == 1 || error(
        "DNNKernels: `index_put` (op $(op.id)) has $(length(ids)) index tensors, " *
        "which is advanced indexing — `runop!` builds a host `view` for it and " *
        "has never seen one in a profile.")
    d, idx = ids[1]
    ndims(src) == n || error(
        "DNNKernels: `index_put` (op $(op.id)) writes a $(ndims(src))-d source " *
        "into a $(n)-d input; `indexput_kernel!` walks the source's own " *
        "coordinates, so they have the same rank.")
    # `self` into the result first, when there IS a separate result: out of
    # place, so `self` survives for whatever else reads it. `Aliasing` is what
    # notices when nothing does.
    if !inplace
        od = size(out)
        ewdispatch!(emitctx, out, od, (a,), (bcstrides(od, size(a)),), identity;
                    name = "$(op.id).self")
    end
    length(src) == 0 && return out
    if accum
        length(ids) == 1 || error(
            "DNNKernels: `index_put` (op $(op.id)) accumulates with " *
            "$(length(ids)) index tensors; only one-axis scatter-add is implemented.")
        all(k -> k == d || size(a, k) == 1, 1:n) || error(
            "DNNKernels: `index_put` (op $(op.id)) scatter-add requires singleton " *
            "axes outside indexed dim $d, got $(size(a)).")
        eltype(out) === Float32 || error(
            "DNNKernels: `index_put` (op $(op.id)) scatter-add has dtype " *
            "$(eltype(out)); the declared atomic form is fp32.")
        M.dispatch!(emitctx.g, scatteradd_kernel!,
                    (M.viewof(out, (length(out),)),
                     M.viewof(src, (length(src),)),
                     M.viewof(idx, (length(idx),)), Int32(length(src))),
                    length(src); group = 256, name = op.id)
        return out
    end
    M.dispatch!(emitctx.g, indexput_kernel!,
                (out, src, M.viewof(idx, (length(idx),)), Val(d), Val(n),
                 Val(size(src)), Int64(length(src))),
                length(src); group = 256, name = op.id)
    return out
end

"""
`aten::alias.default` as an OP: the result is the operand, and nothing runs.

`foldcacheupdate` produces these — the `cat` that rebuilt a KV cache from its
slices becomes the identity on the tensor the in-place `index_put`s already
wrote. `runop!` returns `value(ctx, op.ins[1])` and this registers the same
resource under the output's id, which `consumedids` left without storage of its
own (see `isaliasing`).

`detach.default` is the same statement about autograd and reaches the emit the
same way.
"""
function emitop!(emitctx::EmitCtx, op::Op, ::Val{Symbol("alias.default")})
    a = operand(emitctx, op, 1)
    emitctx.res[op.out] = a
    return a
end
emitop!(emitctx::EmitCtx, op::Op, ::Val{Symbol("detach.default")}) =
    emitop!(emitctx, op, Val(Symbol("alias.default")))

# ── attention ────────────────────────────────────────────────────────────────

"""
    sdpaoperand(ctx, op, pos)

Operand `pos` of an attention op, strided where it can be.

`attn_flash_cm!` takes each of q, k and v as a root, a base offset and four
strides, so a permuted or sliced view is something it reads rather than a copy it
is handed. Asked for here and not in `operand` because every other emit takes its
operands dense.
"""
function sdpaoperand(emitctx::EmitCtx, op::Op, pos::Int)
    s = strideview(emitctx, op, pos)
    (s === nothing || !flashplanar(s)) && return operand(emitctx, op, pos)
    return s
end

"""
    flashplanar(s) -> Bool

Whether a strided attention operand is one the kernel should read in place.

Free where the view only picks a head, a batch or a range of tokens out of a
larger tensor: the `(E, L)` plane the kernel walks is still contiguous, and
`attn_flash_cm!` takes a root and four strides precisely so that costs nothing.

Not free where the permute interleaves the heads with the tokens, which is what
a QKV projection reshaped to `[B, L, H, E]` gives: consecutive tokens are then
`E * H` apart, so every row of every tile is its own burst. Qwen-Image 2.1's
joint attention measured **170 ms a layer read in place against 113 ms from a
dense copy** of the same values — three copies cost 1.4 ms and the result is
bit-identical.
"""
function flashplanar(s::StridedOperand)
    length(s.dims) >= 2 || return false
    s.strides[1] == 1 && s.strides[2] == s.dims[1]
end

"""
    sdpaoutputpermute(emitctx, op, want) -> permute buffer | nothing

The sole `(E,L,H,B) -> (E,H,L,B)` consumer of an attention result, if there is
one. Flash can write that physical order directly. Registering the permute as a
dense view then removes the otherwise compulsory full-tensor copy before the
output projection.

torch's four-result op hands the result back as `getitem(…, 0)`; `fused.sdpa`
is its own result, and reaches the permute through reshapes and the alias a
folded output cast leaves (Qwen-Image 2.1: `bmm -> view -> alias -> permute`,
0.5 ms a layer as a copy). The permute's operand has to be `want`, the
`(E, L, H, B)` the kernel writes, so no reshape on the way changed the order.

Conservative by construction: nothing on the way has an op or graph-output
reader, and each has exactly one view child.
"""
function sdpaoutputpermute(emitctx::EmitCtx, op::Op, want::Dims)
    aten = emitctx.aten
    id = if maybedest(emitctx, 0) === nothing
        op.out
    else
        gets = [b for b in values(aten.buffers)
                if b.of == op.id && occursin("getitem", b.viewop) &&
                   Int(get(b.attrs, "arg1", -1)) == 0]
        length(gets) == 1 || return nothing
        only(gets).id
    end
    for _ in 1:8
        id in aten.outputs && return nothing
        any(id in x.ins for x in aten.ops) && return nothing
        children = [b for b in values(aten.buffers) if b.of == id]
        length(children) == 1 || return nothing
        p = only(children)
        if p.viewop == "permute.default"
            Tuple(Int.(p.attrs["arg1"])) == (0, 2, 1, 3) || return nothing
            evalshape(aten.buffers[id].shape, emitctx.dims) == want || return nothing
            return p
        end
        p.viewop in ("view.default", "_unsafe_view.default", "alias.default") || return nothing
        id = p.id
    end
    return nothing
end

"""
Recognise window attention whose output projection is subsequently restored to
spatial order by a same-type contiguous clone.  Attention may choose that column
order before the projection: a GEMM applies the same weights independently to
every column, so the projection preserves the permutation and the clone becomes
a dense view.
"""
function sdpaoutputwindow(emitctx::EmitCtx, op::Op, outperm, E, L, H, B)
    outperm === nothing && return nothing
    uses(id, root) = root in viewchain(emitctx.aten, id)
    mm = [x for x in emitctx.aten.ops if x.aten == "addmm.default" &&
          any(id -> uses(id, outperm.id), x.ins)]
    length(mm) == 1 || return nothing
    mm = only(mm)
    aliases = [b for b in values(emitctx.aten.buffers)
               if b.viewop == "alias.default" && startswith(b.id, "clone") &&
                  last(viewchain(emitctx.aten, b.of)) == mm.id]
    length(aliases) == 1 || return nothing
    alias = only(aliases)
    # Every read of the projection must pass through this clone marker; changing
    # the column order is otherwise observable by a second consumer.
    for x in emitctx.aten.ops, id in x.ins
        last(viewchain(emitctx.aten, id)) == mm.id || continue
        alias.id in viewchain(emitctx.aten, id) || return nothing
    end
    for id in emitctx.aten.outputs
        last(viewchain(emitctx.aten, id)) == mm.id || continue
        alias.id in viewchain(emitctx.aten, id) || return nothing
    end
    s = stridedoperand(emitctx, alias.of)
    (s === nothing || length(s.dims) != 6) && return nothing
    C, iw, nx, ih, ny, batch = s.dims
    C == E * H && L == iw * ih && B == nx * ny * batch || return nothing
    want = (1, C, C * iw * ih, C * iw,
            C * iw * ih * nx, C * iw * ih * nx * ny)
    all(k -> s.dims[k] == 1 || s.strides[k] == want[k], eachindex(s.dims)) ||
        return nothing
    return (mm, alias, (iw, ih, nx, ny))
end

"""
    strideview(ctx, op, pos) -> StridedOperand or nothing

Operand `pos` of `op` as a strided read of a resource, for the emits whose kernel
takes strides. `nothing` for a host scalar, for an operand that is not there, and
for a view [`stridedoperand`](@ref) cannot describe.
"""
function strideview(emitctx::EmitCtx, op::Op, pos::Int)
    haskey(op.attrs, argkey(pos)) && return nothing
    idx = pos - count(p -> haskey(op.attrs, argkey(p)), 1:(pos - 1))
    idx <= length(op.ins) || return nothing
    return stridedoperand(emitctx, op.ins[idx])
end

"""
    strideview(ctx, op, pos, od) -> StridedOperand or nothing

The same, gated on `ew!` being able to address it at output shape `od`.

The view is describable and still unreadable at that shape: SAM 2's decoder
multiplies a `(1, 1, 64)` slice of a weight into a `(128, 128, 64, 1)` output,
and an operand that OUTRANKS its output has no window at all. `stridedwindow` is
the rule, asked here and discarded, so the two cannot disagree; the caller takes
the dense operand where it says no.
"""
function strideview(emitctx::EmitCtx, op::Op, pos::Int, od::Dims)
    s = strideview(emitctx, op, pos)
    s === nothing && return nothing
    return stridedwindow(s, od) === nothing ? nothing : s
end

"""
`aten::_scaled_dot_product_{flash,efficient}_attention`, as declared flash
attention.

Both spellings are the same computation — torch distinguishes which CUDA kernel
it would have used, which says nothing about ours — so they share this body, as
they shared `sdpa` before.

The plan is chosen in the order an immediate call (`sdpaplan`) chooses it, from
`eltype` and `size` alone, which is all a declaration has: `FlashCM2Plan`,
`FlashRowsPlan`, `FlashCMPlan`. Each of those has a declared form split from its
launcher (`flash_launches`, `flashrows_launches`). `CoopMatSDPAPlan` has not, and
is REFUSED by name rather than written untested; a refusal names the plan, which
is what tells the next person which one to port.

torch returns four results and only the first is read; the export declares the
other three empty, and they are handed back so the tuple's shape is honest.
"""
function emitsdpa!(emitctx::EmitCtx, op::Op; dst = dest(emitctx, 0),
                   defaultscale = nothing)
    # The operands AS THEY LIE, before `sdpaoperand` decides whether to copy one.
    # `flashplanar` refuses a head-interleaved permute because `attn_flash_cm!` reads it
    # as one burst per row — its own measurement, 170 ms a layer in place against 113
    # from a copy — but that is a fact about THAT kernel. A backend with its own fused
    # attention answers for itself, and MPSGraph narrows exactly that window inside the
    # graph for nothing. So the native hook is offered the view first and `sdpaoperand`
    # is only asked when it declines, which is what keeps both measurements true.
    qv = let s = strideview(emitctx, op, 1); s === nothing ? operand(emitctx, op, 1) : s end
    kv = let s = strideview(emitctx, op, 2); s === nothing ? operand(emitctx, op, 2) : s end
    vv = let s = strideview(emitctx, op, 3); s === nothing ? operand(emitctx, op, 3) : s end
    bias = length(op.ins) >= 4 ? operand(emitctx, op.ins[4]) : nothing
    sc = get(op.attrs, "scale", nothing)
    scale = sc !== nothing ? Float64(sc) :
            defaultscale !== nothing ? Float64(defaultscale) :
            inv(sqrt(size(qv, 1)))
    scale = kernelnumber(emitctx, scale)
    caps = M.caps(emitctx.dev)
    E, Lq, H, B = size(qv)
    want = (size(vv, 1), Lq, H, B)
    # The kernels read `out` at its rank-4 extents. `fused.sdpa` declares a
    # rank-3 buffer -- `fuseattention` folds the head axis away, which is the
    # same elements in the same order -- so a `viewof` puts the rank back rather
    # than a second launch shape.
    out = size(dst) == want ? dst :
          length(dst) == prod(want) ? M.viewof(dst, want) :
          error("DNNKernels: `$(op.aten)` (op $(op.id)) declares a $(size(dst)) " *
                "result where its operands give $(want).")
    # The cooperative-matrix kernels below require a compatible matrix layout.
    # Use native GEMM through threepass! on this route. Portable scalar flash
    # is available explicitly, but regresses the full SAM 2 encoder on Metal.
    if M.native_gemm_available(emitctx.dev, eltype(qv), eltype(kv), Float32)
        # A recordable FUSED attention first, where the backend has one: it never
        # materialises the scores, which is what the three passes below spend their time on.
        # No bias input, so an op that has one goes the long way.
        #
        # Asked with the operands UNMATERIALISED. q/k/v reach attention permuted — SAM 2.1's
        # projection leaves them `(E, H, L, B)` and this wants `(E, L, H, B)` — and a backend
        # that reads a leading dimension takes the view where it lies, which is three 4.7 MiB
        # transposes per op that never run. One that cannot says so, and then they are
        # materialised for the three passes below exactly as before.
        wantflash = bias === nothing
        fused = wantflash &&
            M.native_attention_dispatch!(emitctx.dev, emitctx.g, out,
                                         stridedview(qv), stridedview(kv), stridedview(vv);
                                         scale = Float32(scale), name = "$(op.id).flash")
        if !fused
            # Declined, so `sdpaoperand` decides — and now `flashplanar` governs what the
            # portable path is handed, which is what it is for.
            q = sdpaoperand(emitctx, op, 1)
            k = sdpaoperand(emitctx, op, 2)
            v = sdpaoperand(emitctx, op, 3)
            qd = q isa StridedOperand ? operand(emitctx, op, 1) : q
            kd = k isa StridedOperand ? operand(emitctx, op, 2) : k
            vd = v isa StridedOperand ? operand(emitctx, op, 3) : v
            # Refusing the VIEW is not refusing the operation: a backend may read a dense
            # operand and not a strided one. Materialised, it is asked again, so the copies are
            # paid only where they buy the fused kernel — two of SAM 2.1's 48 attention ops.
            fused = wantflash &&
                M.native_attention_dispatch!(emitctx.dev, emitctx.g, out, qd, kd, vd;
                                             scale = Float32(scale), name = "$(op.id).flash")
            fused || threepass!(emitctx, op, out, qd, kd, vd, bias, scale)
        end
        return sdparesults(emitctx, dst)
    end
    q = sdpaoperand(emitctx, op, 1)
    k = sdpaoperand(emitctx, op, 2)
    v = sdpaoperand(emitctx, op, 3)
    outperm = sdpaoutputpermute(emitctx, op, (E, Lq, H, B))
    # The coopmat2 kernel first, as `sdpaplan` takes it. It writes `out` through a
    # tensor layout, so a destination it cannot address goes on to the next path,
    # the same recovery `sdpa!(ctx, ::FlashCM2Plan, …)` makes.
    cm2 = flashcm2_plan(caps, q, k, v, bias)
    if cm2 isa FlashCM2Plan
        # A following `(0, 2, 1, 3)` permute is only the destination's strides to
        # this kernel, which stores through a layout of a root and four strides:
        # `(E, Lq, H, B)` written in `(E, H, Lq, B)` order is `(1, E*H, E, E*H*Lq)`
        # over `dst`, registered as a dense view as the rows path does.
        target = outperm === nothing ? out :
                 StridedOperand(dst, (E, Lq, H, B), (1, E * H, E, E * H * Lq), 0)
        if cm2writable(target)
            flash_dispatch!(emitctx.g, target, cm2, q, k, v, scale; name = op.id)
            outperm === nothing ||
                (emitctx.res[outperm.id] = M.viewof(dst, evalshape(outperm.shape, emitctx.dims)))
            return sdparesults(emitctx, dst)
        end
    end
    # The same order the immediate path takes (`sdpaplan`). A following
    # `(0, 2, 1, 3)` permute is written by the kernel itself and registered as a
    # dense view, as the cooperative-matrix kernel below does.
    rows = flashrows_plan(caps, q, k, v, bias)
    if rows isa FlashRowsPlan
        if outperm === nothing
            flashrows_dispatch!(emitctx.g, out, rows, q, k, v, scale; name = op.id)
        else
            permuted = M.viewof(dst, (E, H, Lq, B))
            flashrows_dispatch!(emitctx.g, permuted, rows, q, k, v, scale;
                                outperm = true, name = op.id)
            emitctx.res[outperm.id] = M.viewof(dst, evalshape(outperm.shape, emitctx.dims))
        end
        return sdparesults(emitctx, dst)
    end
    plan = flashcm_plan(caps, q, k, v, bias)
    # The same padded retry the immediate path takes — see `flashcm_padded_plan`.
    # Without it a key length no tile divides falls through to `threepass!`,
    # which is the score matrix this kernel exists to avoid.
    plan isa Decline && bias === nothing &&
        (plan = flashcm_padded_plan(caps, q, k, v, bias))
    if plan isa Decline
        cm = coopmat_sdpa_plan(caps, q, k, v, bias)
        cm isa Decline || error(
            "DNNKernels: `$(op.aten)` (op $(op.id)) wants $(cm), whose launch is " *
            "not split from `sdpa_coopmat!` yet, so it has no declared form. " *
            "See `flash_launches` for the shape a port takes.")
        # The remaining kernels require dense operands.
        qd = q isa StridedOperand ? operand(emitctx, op, 1) : q
        kd = k isa StridedOperand ? operand(emitctx, op, 2) : k
        vd = v isa StridedOperand ? operand(emitctx, op, 3) : v
        fused = !coopmatkernels(caps) &&
            scalarflash_dispatch!(emitctx, op, out, qd, kd, vd, bias, scale)
        fused || threepass!(emitctx, op, out, qd, kd, vd, bias, scale)
        return sdparesults(emitctx, dst)
    end
    ns = plan.nsplit
    # Flash-decoding scratch, declared rather than bump-allocated: only when the
    # plan splits the key axis, so the single-split path declares nothing extra.
    partial = ns == 1 ? out : scratch(emitctx, Float32, size(v, 1), Lq, H, B, ns)
    ml      = ns == 1 ? out : scratch(emitctx, Float32, Lq, H, B, ns, 2)
    directperm = outperm !== nothing && ns == 1
    window = directperm ? sdpaoutputwindow(emitctx, op, outperm, E, Lq, H, B) : nothing
    flash_dispatch!(emitctx.g, caps, out, plan, q, k, v, scale, partial, ml;
                    name = op.id, outperm = directperm,
                    outwindow = window === nothing ? (0, 0, 0, 0) : window[3])
    if directperm
        emitctx.res[outperm.id] = M.viewof(out, evalshape(outperm.shape, emitctx.dims))
        if window !== nothing
            mm, alias = window[1], window[2]
            emitctx.res["#spatial-addmm#$(mm.id)"] = alias.id
        end
    end
    return sdparesults(emitctx, dst)
end

"""
What an sdpa op hands back: `dst` alone, or torch's four-tuple.

`_scaled_dot_product_*` returns four values and the graph reads only the first;
the export declares the other three and `maybedest` answers `nothing` for any it
left out, so the tuple's shape stays honest. `fused.sdpa` is one value — the
fusion pass that built it collapsed the rest — and is told apart by whether the
export gave this op a `"#0"` result at all.
"""
sdparesults(emitctx::EmitCtx, dst) =
    maybedest(emitctx, 0) === nothing ? dst :
    (dst, maybedest(emitctx, 1), maybedest(emitctx, 2), maybedest(emitctx, 3))

"""
A strided operand as the shape [`Mantle.native_attention_dispatch!`](@ref) takes it, or the
operand itself when it is already dense.

`(; res, dims, strides, offset)` is Mantle's spelling for "this view, where it lies". It is a
named tuple and not a [`StridedOperand`](@ref) because the type is DNNKernels' and the
interface is Mantle's; a backend reading `.strides` needs neither.
"""
stridedview(x::StridedOperand) =
    (; res = x.parent, dims = x.dims, strides = x.strides, offset = x.offset)
stridedview(x) = x

"""
    scalarflash_dispatch!(emitctx, op, out, q, k, v, bias, scale) -> Bool

Declare the portable scalar flash-attention kernel when its exact launch fits
the device.  The 32x32, 128-thread tile uses 32,128 bytes at SAM 2's E=72, so it
fits a 32 KiB device while eliminating the 256 MiB global-attention score tensor.
Selection depends only on `DeviceCaps` and operand shape; backends need no
attention-specific hook.

This route is validated for Float16 Q/K/V and has no bias input. Return false
for other cases so the caller can use `threepass!`.
"""
function scalarflash_dispatch!(emitctx::EmitCtx, op::Op, out, q, k, v,
                               bias, scale)
    bias === nothing || return false
    eltype(q) === Float16 && eltype(k) === Float16 &&
        eltype(v) === Float16 || return false
    (eltype(out) === Float16 || eltype(out) === Float32) || return false
    E, Lq, H, B = size(q)
    Lk = size(k, 2)
    size(v, 1) == E || return false
    caps = M.caps(emitctx.dev)
    NT = 128
    NT <= caps.workgrouplimit || return false
    for tile in (32, 16)
        Lq % tile == 0 && Lk % tile == 0 || continue
        flashfits(E, tile, tile, NT, caps.sharedbudget) || continue
        nd = (NT * div(Lq, tile), H, B)
        M.dispatch!(emitctx.g, attn_flash!,
                    (out, q, k, v, Float32(scale), Val(tile), Val(tile), Val(E),
                     Val(NT), Int32(Lk)), nd;
                    group = (NT, 1, 1), name = op.id)
        return true
    end
    return false
end

"""
The three-pass path: always available and always right.

`scores` and `sums` are working storage and are declared transients, so the
placer aliases them against the whole graph — `Workspace` could only ever reuse
them within this one op, and on SAM 2's global blocks the score matrix is the
largest thing the graph asks for.

Recordable native batched GEMMs are tried for BOTH contractions.  Their interface
is Mantle's, so this planning is shared by every backend: unsupported shapes fall
back to the portable blocked kernels.  The native score product transposes `q` in
its matrix descriptor and therefore also removes the separate
`(E,L,H,B) -> (L,E,H,B)` copy.  The apply product reads the scores transposed the
same way, and takes softmax's row sums as the `coldiv` epilogue, so the one-pass
normalization survives without a pass of its own.
"""
function threepass!(emitctx::EmitCtx, op::Op, out, q, k, v, bias, scale)
    E, Lq, H, B = size(q)
    Lk = size(k, 2)
    T = accum(eltype(q))
    ST = eltype(q)
    scores = scratch(emitctx, ST, Lq, Lk, H, B)
    native_scores = bias === nothing && M.native_batched_gemm_dispatch!(
        emitctx.dev, emitctx.g, scores, q, k; transpose_a = true,
        alpha = T(scale), name = "$(op.id).scores")
    if !native_scores
        qt = scratch(emitctx, eltype(q), Lq, E, H, B)
        transposeLE_dispatch!(emitctx.g, qt, q; name = "$(op.id).toLE")
        tk = blockfor(Lk, Lq)
        if tk > 1
            # Three axes, not four: the kernel reads three global ids and
            # unfolds `H * B` itself — see `attn_scores_b*` in
            # `kernels/extern/attention.jl`. The immediate launcher folds the
            # same way, so both paths launch the identical shape.
            nd = (Lq, Lk ÷ tk, H * B)
            M.dispatch!(emitctx.g, scoresblocked!kernel(tk),
                        (scores, qt, k, bias, T(scale)), nd;
                        group = launchgroup(nd), name = "$(op.id).scores")
        else
            mapbody!(emitctx, op, attn_scores, scores, qt, k, bias, T(scale);
                     name = "$(op.id).scores")
        end
    end
    # Exponentiates `scores` IN PLACE and writes its row sums.  Apply divides by
    # them rather than adding another full normalization pass over `scores`.
    sums = scratch(emitctx, T, Lq, H, B)
    mapbody!(emitctx, op, attn_softmax, sums, scores; name = "$(op.id).softmax")
    # out[e, q] = sum_k v[e, k] * scores[q, k] / sums[q] — `scores` is stored `[q, k]`, so
    # the product reads it transposed rather than materialising `[k, q]`.
    native_apply = M.native_batched_gemm_dispatch!(
        emitctx.dev, emitctx.g, out, v, scores; transpose_b = true,
        coldiv = sums, name = "$(op.id).apply")
    if !native_apply
        tq = blockfor(Lq, Lk)
        if tq > 1
            nd = (size(v, 1), Lq ÷ tq, H * B)
            M.dispatch!(emitctx.g, applyblocked!kernel(tq),
                        (out, scores, v, sums), nd;
                        group = launchgroup(nd), name = "$(op.id).apply")
        else
            mapbody!(emitctx, op, attn_apply, out, scores, v, sums;
                     name = "$(op.id).apply")
        end
    end
    return (out, maybedest(emitctx, 1), maybedest(emitctx, 2), maybedest(emitctx, 3))
end

emitop!(emitctx::EmitCtx, op::Op,
        ::Val{Symbol("_scaled_dot_product_flash_attention.default")}) =
    emitsdpa!(emitctx, op)
emitop!(emitctx::EmitCtx, op::Op,
        ::Val{Symbol("_scaled_dot_product_efficient_attention.default")}) =
    emitsdpa!(emitctx, op)

"""
`fused.sdpa`, which `fuseattention` builds from a bmm/softmax/bmm chain.

The same computation and the same `emitsdpa!`, with two things the fusion pass
decided: the SCALE is already folded into `q`, so it defaults to 1 rather than
`1/sqrt(E)`, and there is ONE result rather than torch's four.
"""
emitop!(emitctx::EmitCtx, op::Op, ::Val{Symbol("fused.sdpa")}) =
    emitsdpa!(emitctx, op; dst = dest(emitctx), defaultscale = 1.0)

"""
`fused.maskedattention`, which [`fusemaskedattention`](@ref) builds from an fp16
`bmm -> (scores * scale + mask) -> softmax -> bmm` chain: the masked attention of
a decoder's prefill and decode.

The plan choice is the eager arm's, which was deleted with the eager op library
on 2026-09-23 without a declared form. The pass kept building this op, so every
graph it fired on was refused by `emitop!` from then on: Horizon 32B could not
prefill a prompt at all.

  * [`maskedprefill_dispatch!`](@ref) where it applies: E = 128 and a long query
    (`nq >= 2048`, see `maskedprefill.jl` for why that bound).
  * Otherwise the cooperative-matrix flash kernel with the mask, at a tiling
    measured per key length for E = 128, splitting the keys eight ways for a
    short query over many of them.
  * Otherwise the three passes, the mask as their bias.
"""
function emitop!(emitctx::EmitCtx, op::Op, ::Val{Symbol("fused.maskedattention")})
    q = operand(emitctx, op, 1)
    k = operand(emitctx, op, 2)
    v = operand(emitctx, op, 3)
    mask = operand(emitctx, op, 4)
    scale = Float64(op.attrs["scale"])
    caps = M.caps(emitctx.dev)
    dst = dest(emitctx)
    E, Lq, H, B = size(q)
    out = M.viewof(dst, (size(v, 1), Lq, H, B))
    if maskedprefill_applicable(caps, q, k, v, mask)
        maskedprefill_dispatch!(emitctx, op, out, q, k, v, mask, scale)
        return dst
    end
    plan = flashcm_plan(caps, q, k, v, nothing; clamp = true)
    epad = plan isa FlashCMPlan ? flashepad(caps, plan.EP) : 0
    rpad = plan isa FlashCMPlan ? flashrpad(caps, plan.BR) : 0
    if caps.coopmatsubgroup == 32 && E == 128
        short = Lq <= 16
        nk = size(k, 2)
        # A long query wants `(8, 8)` padding, not `(16, 0)`, and a key extent
        # this kernel has to sweep in full wants a bigger tile with it. Measured
        # per shape at lq = 4096 (`tools/bench_masked_flash.jl`, recorded), ms:
        #
        #     lk     (16,32,8,16,0)   this pick
        #     512         3.17        2.86  (16,32,8,8,8)
        #     1024        6.21        5.43  (16,32,8,8,8)
        #     2048       12.46       10.54  (16,32,8,8,8)
        #     4096       47.51       38.01  (32,64,8,8,8)
        #
        # `(16, 0)` was tuned at lk = 512 and then applied to every long query,
        # which is how the 4096-slot chunks of a long prompt ended up paying 25%.
        big = !short && nk >= 4096
        tuned = flashcm_plan(caps, q, k, v, nothing; clamp = true,
                             BR = big ? 32 : 16, BC = big ? 64 : 32,
                             NW = short && nk < 512 ? 4 : 8,
                             rego = short && nk < 512)
        tepad, trpad = short ? (8, 0) : (8, 8)
        if tuned isa FlashCMPlan &&
           flashcmshared(tuned.EP, tuned.BR, tuned.BC, tepad, trpad) <= caps.sharedbudget
            plan = tuned
            epad, rpad = tepad, trpad
            if short && nk >= 512
                p = plan
                plan = FlashCMPlan(p.BR, p.BC, p.NW, p.NT, p.E, p.EP, p.clamp,
                                   p.rego, p.held, p.rescale, p.onepass, p.lazyrescale,
                                   8, false, p.globalkv)
            end
        end
    end
    if plan isa FlashCMPlan
        ns = plan.nsplit
        partial = ns == 1 ? out : scratch(emitctx, Float32, size(v, 1), Lq, H, B, ns)
        ml      = ns == 1 ? out : scratch(emitctx, Float32, Lq, H, B, ns, 2)
        flash_dispatch!(emitctx.g, caps, out, plan, q, k, v, scale, partial, ml;
                        name = op.id, mask, epad, rpad)
    else
        threepass!(emitctx, op, out, q, k, v, mask, scale)
    end
    return dst
end

# ── matrix products ──────────────────────────────────────────────────────────

"""
    gemm!(emitctx, op, out, A, B; bias = nothing, epi = identity, padded = nothing) -> out

`out = A * B` (+ bias, then `epi`) as declared dispatches, in Mantle's layout.
`padded`, when given, is a `K x NP` buffer whose first columns ARE `B`; a packed
int8 product that pads to `NP` reads it instead of copying `B` into a new one.
`smallbatch=false` retains the wider INT8 path for benchmark comparisons.

The operands are already swapped by the caller: torch's `a * b` is `b * a` in the
reversed layout, which is what `runop!` passed `matmul!` too.

`mmplan` decides which path from TYPES and SHAPES — the same function an
immediate `matmul!` asks, so a declared product and an immediate one cannot take
different kernels. Only the cooperative-matrix path is declared here; every other
plan REFUSES by name rather than being written untested. A refusal names the
plan and the shape, which is what tells the next person which one to port and
what to check it against.
"""
function gemm!(emitctx::EmitCtx, op::Op, out, A, B; bias = nothing, epi = identity,
               padded = nothing, smallbatch = true, prepared = nothing)
    dev = emitctx.dev
    caps = M.caps(dev)
    # A backend library with this exact fused epilogue wins before choosing a
    # portable kernel.  This is a Mantle capability query, not a ROCm branch:
    # stream-capture backends can return a callable whose library submissions
    # become part of the recording, while command-buffer backends return
    # `nothing` and continue into the declared cooperative-matrix route.
    lib = M.librarygemm(dev, out, A, B, bias, epi)
    if lib !== nothing
        M.dispatch!(emitctx.g, lib, (out, A, B, bias); name = op.id)
        return out
    end
    # Command-buffer backends cannot bake a host library call, but may expose a
    # native device GEMM whose dispatch is recordable.  Metal chooses its
    # fastest recordable matrix kernel here, with bias and activation kept as
    # declared follow-up passes when they cannot be folded into that kernel.
    nativebias = bias !== nothing && biasfoldable(bias, size(out, 1)) ? bias : nothing
    native = M.native_gemm_dispatch!(dev, emitctx.g, out, A, B;
                                     bias = nativebias, epilogue = epi, name = op.id)
    if native !== nothing
        od = size(out)
        if bias !== nothing && !native.bias
            if biasfoldable(bias, size(out, 1))
                M.dispatch!(emitctx.g, rowbias!,
                            (out, bias, length(out), Val(size(out, 1))),
                            length(out); name = "$(op.id).bias")
            else
                ewdispatch!(emitctx, out, od, (out, bias),
                    (bcstrides(od, od), bcstrides(od, size(bias))), +;
                    name = "$(op.id).bias")
            end
        end
        (epi === identity || native.epilogue) || ewdispatch!(emitctx, out, od, (out,),
            (bcstrides(od, od),), epi; name = "$(op.id).act")
        return out
    end
    # `Core.Typeof` of the OPERAND, not `devicetype`: what the plan asks is
    # whether the operand is a dense rank-2 matrix of a given element type, which
    # is a property of the operand and which `densematrix` answers for a resource
    # and for an array alike. `devicetype` answers what the kernel RECEIVES,
    # which is a different question and a different type family.
    plan = mmplan(caps, Core.Typeof(out), Core.Typeof(A), Core.Typeof(B),
                  size(out), size(A), size(B), biasfoldable(bias, size(A, 1)))
    # A callable library GEMM wins when there is no activation to fuse. Bias
    # alone does not save enough traffic to offset the portable kernel here;
    # retain cooperative matrices for GELU and other non-identity epilogues.
    # `runscalls` makes this backend-independent: command-buffer backends keep
    # the declared kernel, while any backend able to record its library call
    # may take the tuned implementation.
    plan isa MMCoopMatPlan && library_gemm_preferred(dev, epi) &&
        (plan = Decline(:library_faster))
    if plan isa Decline
        # A backend whose run path can hold a library call should use the
        # ecosystem's own dense GEMM. This is deliberately capability-based,
        # not a ROCm branch: on ROCm the resolved resources are `ROCArray`s and
        # `mul!` reaches rocBLAS; a walking host graph reaches BLAS; a recorded
        # command-buffer backend answers `false` and takes the declared kernel
        # below. Mantle owns the call mechanism and its access declaration.
        if M.runscalls(dev)
            M.dispatch!(emitctx.g, mul!, (out, A, B); name = op.id)
            od = size(out)
            if bias !== nothing
                if biasfoldable(bias, size(out, 1))
                    M.dispatch!(emitctx.g, rowbias!,
                                (out, bias, length(out), Val(size(out, 1))),
                                length(out); name = "$(op.id).bias")
                else
                    ewdispatch!(emitctx, out, od, (out, bias),
                        (bcstrides(od, od), bcstrides(od, size(bias))), +;
                        name = "$(op.id).bias")
                end
            end
            epi === identity || ewdispatch!(emitctx, out, od, (out,),
                (bcstrides(od, od),), epi; name = "$(op.id).act")
            return out
        end
        # Mantle's own scalar GEMM, and NOT a library call: `mul!` on a device
        # array is this backend's kernel, so it is declared like any other
        # dispatch. `astranspose` is not applied because it is the identity for
        # anything but a `PermutedDimsArray`, and a declared resource is never
        # one — `hoistpermutes` resolved those at build.
        Mm, N, K = size(out, 1), size(out, 2), size(A, 2)
        # The split-K GEMV's planes, declared rather than allocated.
        S = N == 1 ? M.gemv_split(out, A, B, Mm, K) : 1
        parts = S > 1 ? scratch(emitctx, Float32, Mm, 1, S) : nothing
        M.scalar_gemm_dispatch!(emitctx.g, out, A, B, Mm, N, K,
                                one(eltype(out)), zero(eltype(out));
                                name = op.id, partials = parts)
        # The scalar path has no epilogue to fold into, so the bias and the
        # activation are passes here — the same ones the graph would have run as
        # their own ops. Folding is an optimisation on the tensor-core path,
        # never a correctness requirement.
        od = size(out)
        if bias !== nothing
            if biasfoldable(bias, size(out, 1))
                M.dispatch!(emitctx.g, rowbias!,
                            (out, bias, length(out), Val(size(out, 1))),
                            length(out); name = "$(op.id).bias")
            else
                ewdispatch!(emitctx, out, od, (out, bias),
                    (bcstrides(od, od), bcstrides(od, size(bias))), +;
                    name = "$(op.id).bias")
            end
        end
        epi === identity || ewdispatch!(emitctx, out, od, (out,),
            (bcstrides(od, od),), epi; name = "$(op.id).act")
        return out
    end
    if plan isa MMGemvPlan
        # The matrix-VECTOR product: one pass with the bias and the epilogue in
        # its store. `A` is the `(M, K)` matrix and `B` its single column, which
        # is why the immediate path spells this `gemv!(out, B, transpose(A))` --
        # the `Transpose` is that call's dispatch between the two layouts, and a
        # declaration names the layout instead.
        M.gemv_dispatch!(emitctx.g, out, B, A, size(A, 1), size(A, 2);
                         bias, epilogue = epi, name = op.id)
        return out
    end
    if plan isa MMConvRotInt8Plan
        B, padded = convrotinput(emitctx, op, caps, out, A, B, bias)
        A = QInt8Matrix(A.q, A.scale, A.m)
        plan = MMInt8Plan()
    end
    if plan isa MMInt8Plan
        Mm, K = size(A)
        N = size(B, 2)
        MG = size(A.q, 1)
        if N == 1
            # The packed W8A16 GEMV is backend-independent KernelAbstractions
            # code.  Declare the same two passes as `q8gemv!`: Mantle owns the
            # partial plane, its lifetime, and the barrier between reduction
            # and store.  Nothing here depends on Lava or ROCm resource types.
            if Q8SINGLE[]
                RG = q8rowgroups(Mm, K)
                kernel = Q8GEMV1_KERNELS[RG]
                M.dispatch!(emitctx.g, kernel,
                    (out, A.q, B, A.scale,
                     bias === nothing ? A.scale : bias,
                     Int32(MG), Int32(Mm), Int32(K), Val(bias !== nothing)),
                    cld(MG, RG) * Q8WG; group = Q8WG, name = op.id)
            else
                MP = MG * Q8ROWS
                S = q8split(Mm, K)
                KC = cld(K, S)
                parts = scratch(emitctx, Float32, MP, 1, S)
                M.dispatch!(emitctx.g, q8gemv_kernel!,
                    (parts, A.q, B, Int32(MG), Int32(MP), Int32(K),
                     Int32(KC), Int32(MG * S)),
                    MG * S; group = 256, name = "$(op.id).q8")
                M.dispatch!(emitctx.g, q8reduce_kernel!,
                    (out, parts, A.scale,
                     bias === nothing ? A.scale : bias,
                     Int32(Mm), Int32(MP), Int32(S), Val(bias !== nothing),
                     Q8EPILOGUE[] ? epi : identity),
                    Mm; group = 256, name = "$(op.id).reduce")
            end
            (Q8SINGLE[] || !Q8EPILOGUE[]) && epi !== identity && ewdispatch!(emitctx, out, size(out), (out,),
                (bcstrides(size(out), size(out)),), epi;
                name = "$(op.id).act")
            return out
        end

        if smallbatch && q8small_applicable(Mm, K, N) &&
           (bias === nothing || biasfoldable(bias, Mm))
            parts = scratch(emitctx, Float32, 4MG, N, q8split(Mm, K))
            return q8small_dispatch!(emitctx.g, out, A, B, parts, bias, epi;name=op.id)
        end

        # The packed cooperative-matrix GEMM, which reads the int8 weight
        # directly: no 100 MB fp16 copy of it per product, and twice the rate
        # where a wide column tile fits. `q8gemm_columns` is what makes it
        # reachable at a sequence length no tile divides — see its docstring for
        # the measurement that pays for the padding.
        #
        # `bias === nothing` only. The kernel takes a bias by POINTER, and
        # whether the access walk reads that as a dispatch input has not been
        # checked; a bias keeps the path below until it has been.
        NP = q8gemm_columns(N)
        packed = bias === nothing && eltype(B) === Float16
        # The pipelined kernel for a wide product, where it was measured faster;
        # it reads the activations 16 bytes at a time, so they must be aligned
        # to that, which a padded copy always is and a view may not be.
        pcfg = packed ? q8gemm_pipelined_tile(caps, eltype(out), Mm, K, NP) : nothing
        pcfg !== nothing && NP == N && M.basealignment(B) < 16 && (pcfg = nothing)
        tiling = packed && pcfg === nothing ?
            q8gemm_tiling(caps, eltype(out), Mm, K, NP) : nothing
        if pcfg !== nothing || tiling !== nothing
            Bp = B
            if padded !== nothing && size(padded, 2) == NP
                Bp = padded
            elseif NP != N
                Bp = scratch(emitctx, Float16, K, NP)
                M.dispatch!(emitctx.g, padcols_kernel!, (Bp, B, Val(K), N), (K, NP);
                            name = "$(op.id).padB")
            end
            # `declare!` may already have made the destination wide, in which
            # case `out` is a view of it and there is nothing to discard.
            declared = get(emitctx.padded, op.out, nothing)
            dst = NP == N ? out : (declared === nothing ?
                                   scratch(emitctx, eltype(out), Mm, NP) : declared)
            if pcfg !== nothing
                l = q8gemm_pipelined_launch(dst, A, Bp, nothing, epi, Mm, NP, K, pcfg)
                M.dispatch!(emitctx.g, l.kern, l.args, l.ndrange; group = l.group, name = op.id)
            else
                stm, stn, wm, wn, bk, _ = tiling
                bm, bn, wg = 16stm*wm, 16stn*wn, 32wm*wn
                M.dispatch!(emitctx.g, Q8_GEMM_KERNELS[tiling],
                            (dst, A.q, A.scale, Bp, nothing, epi,
                             Val(Mm), Val(NP), Val(K)),
                            (Mm ÷ bm) * (NP ÷ bn) * wg; group = wg, name = op.id)
            end
            # Columns 1..N of an `Mm x NP` buffer ARE its first `Mm * N`
            # elements, so this is a linear copy rather than a gather — the same
            # argument the fp16 path below makes for its own padding.
            #
            # It should be a RENAME and is not: at Qwen-Image 2.1's widest
            # product it reads and writes 202 MB for nothing, 10 ms a layer over
            # the four products. Registering `res[op.out]` as a view of `dst`
            # works and then leaves the destination `declare!` already made with
            # no pass to give it an interval, which `Mantle.Liveness` refuses by
            # name. The fix is for `declare!` to make the padded buffer in the
            # first place, which means it has to know the tiling.
            if NP != N && declared === nothing
                od = size(out)
                ewdispatch!(emitctx, out, od, (M.viewof(dst, od),),
                            (bcstrides(od, od),), identity; name = "$(op.id).unpad")
            end
            return out
        end

        # Otherwise the ordinary fp16 planner after one declared unpack pass.
        # This is the portable fallback of the immediate path: backends with
        # callable libraries reach their GEMM library, while command-buffer
        # backends reach the cooperative-matrix declaration.
        W = scratch(emitctx, Float16, Mm, K)
        M.dispatch!(emitctx.g, q8dequant_kernel!,
                    (W, A.q, A.scale, Int32(Mm), Int32(MG), Int64(MG) * K),
                    MG * K; group = 256, name = "$(op.id).dequant")
        return gemm!(emitctx, op, out, W, B; bias, epi)
    end
    if plan isa MMKQuantPlan
        Mm, K = size(A)
        N = size(B, 2)
        NP = q8gemm_columns(N)
        cfg = N > Q4K_GEMV_COLUMNS[] ? kqgemm_tile(caps, eltype(out), Mm, K, NP) : nothing
        od = size(out)
        if cfg !== nothing
            # The kernel reads fp16 activations 16 bytes at a time, `NP` columns.
            Bp = B
            if NP != N || eltype(B) !== Float16 || M.basealignment(B) < 16
                Bp = scratch(emitctx, Float16, K, NP)
                M.dispatch!(emitctx.g, padcols_kernel!, (Bp, B, Val(K), N), (K, NP);
                            name = "$(op.id).padB")
            end
            dst = NP == N ? out : scratch(emitctx, eltype(out), Mm, NP)
            l = kqgemm_launch(dst, A, Bp, bias === nothing ? epi : identity, cfg)
            M.dispatch!(emitctx.g, l.kern, l.args, l.ndrange; group = l.group, name = op.id)
            NP == N || ewdispatch!(emitctx, out, od, (M.viewof(dst, od),),
                                   (bcstrides(od, od),), identity; name = "$(op.id).unpad")
            if bias !== nothing
                ewdispatch!(emitctx, out, od, (out, bias),
                    (bcstrides(od, od), bcstrides(od, size(bias))), +; name = "$(op.id).bias")
                epi === identity || ewdispatch!(emitctx, out, od, (out,),
                    (bcstrides(od, od),), epi; name = "$(op.id).act")
            end
            return out
        end
        # A wide browser prompt gets more reuse from the tiled GEMM than
        # from rereading the packed weights for every eight prompt columns.
        tiled_webgpu = prepared === nothing && N >= 32 && M.syncbackend(dev) isa M.WebGPUAPI &&
                       M.staged_gemm_depth(caps) > 0 &&
                       cld(Mm, M.SGEMM_BM) * cld(N, M.SGEMM_BN) >= M.SGEMM_MINTILES
        if prepared === nothing && (tiled_webgpu || 3 <= N <= 16) &&
           M.syncbackend(dev) isa M.WebGPUAPI &&
           A isa Q4KMatrix && Mm >= 512 && isdefined(M, :webgpu_shader_source) &&
           get(op.attrs, "half_prompt_accumulation", false) &&
           caps.workgrouplimit >= 256 && caps.sharedbudget >= 2 * 32 * 65 * sizeof(Float16) &&
           Mm % 64 == 0 && eltype(out) === Float32 && eltype(B) === Float32 &&
           bias === nothing && epi === identity
            tile_columns = N <= 16 ? 16 : 64
            M.dispatch!(emitctx.g, q4_prompt_gemm_kernel!,
                (out, A.q, B, Int32(Mm), Int32(N), Int32(K), Val(tile_columns)),
                (Mm ÷ 64) * cld(N, tile_columns) * 256; group=256, name=op.id)
            return out
        end
        if N <= Q4K_GEMV_FALLBACK && !tiled_webgpu
            p = prepared === nothing ? declare_q8!(emitctx.activations,B,B;name="$(op.id).q8act") : prepared
            (p.k,p.columns)==(K,N) || throw(DimensionMismatch("prepared GEMM activation"))
            xq,xds = p.q,p.scales
            # A bias that is not one value per row is added after, with the
            # activation, rather than in the GEMV's store.
            inbias = bias !== nothing && biasfoldable(bias, Mm)
            # Eight columns a pass: each reads the weight once.
            for c0 in 0:8:(N - 1)
                n = min(8, N - c0)
                part(x, rows) = n == N ? x : M.viewof(x, (rows, n); offset = c0 * rows)
                l = kqgemv_launch(emitctx.dev, part(out, Mm), A, part(xq, K ÷ 16), part(xds, K ÷ 16),
                                  inbias ? bias : nothing, inbias || bias === nothing ? epi : identity,
                                  q4krows(n))
                M.dispatch!(emitctx.g, l.kern, l.args, l.ndrange; group = l.group,
                            name = n == N ? op.id : "$(op.id).$(c0 ÷ 8 + 1)")
            end
            if bias !== nothing && !inbias
                ewdispatch!(emitctx, out, od, (out, bias),
                    (bcstrides(od, od), bcstrides(od, size(bias))), +; name = "$(op.id).bias")
                epi === identity || ewdispatch!(emitctx, out, od, (out,),
                    (bcstrides(od, od),), epi; name = "$(op.id).act")
            end
            return out
        end
        W = scratch(emitctx, Float16, Mm, K)
        M.dispatch!(emitctx.g, kqdequant_kernel(A), (W, kqarrays(A)..., Int32(Mm), Int32(K ÷ QK_K)),
                    Mm * (K ÷ QK_K) * 8; group = 256, name = "$(op.id).dequant")
        return gemm!(emitctx, op, out, W, B; bias, epi)
    end
    plan isa MMCoopMatPlan || error(
        "DNNKernels: `$(op.aten)` (op $(op.id)) is $(size(A)) * $(size(B)) into " *
        "$(size(out)) and `mmplan` chose $(plan), which has no declared form " *
        "yet. `MMCoopMatPlan`, `MMGemvPlan`, `MMConvRotInt8Plan`, `MMInt8Plan`, `MMKQuantPlan` and `Decline` are " *
        "ported. Port the plan rather than widening this branch.")
    Mm, K = size(A)
    N = size(B, 2)
    NP = plan.NP
    # `N` padded up to the kernel's block: `B` is copied into the leading columns
    # of a `K x NP` scratch and the rest zeroed. A declared transient, so the
    # placer aliases it against the whole graph — `Workspace` could only ever
    # reuse it within this one op.
    Bp = B
    if NP != N
        Bp = scratch(emitctx, Float16, K, NP)
        M.dispatch!(emitctx.g, padcols_kernel!, (Bp, B, Val(K), N), (K, NP);
                    name = "$(op.id).padB")
    end
    blk_split = M.coopmat_gemm_shape(Mm, NP, K)
    splitk = blk_split[2]
    # Both kernels below take a bias as one value per ROW, broadcast across the
    # columns: Mantle's `accinit` loads it with column stride 0, and
    # `mm_epilogue_kernel!` reads `bias[i]`. Any other bias, such as the whole
    # `(M, N)` residual `residualgemm!` hands over, would contribute its first
    # column to every column. It is added after the product instead, with the
    # activation after it, as the K-quant branch above does.
    inbias = bias !== nothing && biasfoldable(bias, Mm)
    kbias = inbias ? bias : nothing
    kepi = inbias || bias === nothing ? epi : identity
    if splitk == 1
        # Nothing to reduce: the GEMM starts its accumulators from the bias and
        # converts to `out`'s type as it stores, so there is no fp32 scratch and
        # no second pass. A padded `N` does not force one back either — the
        # destination is column-major, so columns 1..N of an `Mm x NP` buffer are
        # its first `Mm*N` elements contiguously, and the discard is a linear
        # copy rather than a gather.
        dst = NP == N ? out : scratch(emitctx, eltype(out), Mm, NP)
        M.coopmat_gemm_dispatch!(emitctx.g, dst, A, Bp, Mm, NP, K;
                                 blk_split, bias = kbias, epilogue = kepi, name = op.id)
        # Columns 1..N of the padded buffer ARE its first `Mm*N` elements, so
        # the discard is a linear copy between two views of that shape rather
        # than a gather. `ew!` with `identity` and not `Mantle.copy!`: that pass
        # records `vkCmdCopyImageToBuffer` and wants an image attachment, and a
        # transfer command is not something the access walk can read off a
        # kernel body. A dispatch is.
        if NP != N
            od = size(out)
            src = M.viewof(dst, od)
            ewdispatch!(emitctx, out, od, (src,), (bcstrides(od, od),), identity;
                        name = "$(op.id).unpad")
        end
    else
        C = scratch(emitctx, Float32, Mm, NP, max(splitk, 1))
        M.coopmat_gemm_dispatch!(emitctx.g, C, A, Bp, Mm, NP, K;
                                 blk_split, partials = C, reduce = false, name = op.id)
        M.dispatch!(emitctx.g, mm_epilogue_kernel!,
                    (out, C, kbias, kepi, Val(Mm), Val(splitk), Mm * NP, Mm * N),
                    Mm * N; name = "$(op.id).epilogue")
    end
    if bias !== nothing && !inbias
        od = size(out)
        ewdispatch!(emitctx, out, od, (out, bias),
            (bcstrides(od, od), bcstrides(od, size(bias))), +; name = "$(op.id).bias")
        epi === identity || ewdispatch!(emitctx, out, od, (out,),
            (bcstrides(od, od),), epi; name = "$(op.id).act")
    end
    return out
end

"""`aten::mm(a, b)`, which in the reversed layout is `b * a`; plus a residual
of the same extent when `foldresidual` folded the add that read it."""
function emitop!(emitctx::EmitCtx, op::Op, ::Val{Symbol("mm.default")})
    a, b = operand(emitctx, op, 1), operand(emitctx, op, 2)
    out = dest(emitctx)
    haskey(op.attrs, "residual") &&
        return residualgemm!(emitctx, op, out, b, a, operand(emitctx, op.ins[3]))
    return gemm!(emitctx, op, out, b, a)
end

"""
    residualgemm!(emitctx, op, out, A, B, r; kw...) -> out

`A * B + r` into `out`, all three the same elements (`out` and `r` may be
reshapes of `A * B`'s extent).

The packed GEMV adds a per-row bias in the lane that stores that row, after
reading it, so a single-column residual rides in its store even when `out`
overwrites `r`: a caller's in-place residual stream. Otherwise the residual is
the product's bias, which a lowering may add after storing the product; when
`out` overwrites `r` that would read an already overwritten residual, so the
product goes to scratch first and the residual is added elementwise.
"""
function residualgemm!(emitctx::EmitCtx, op::Op, out, A, B, r; kw...)
    Mm, N = size(A, 1), size(B, 2)
    od = (Mm, N)
    o = M.viewof(out, od)
    if (A isa KQuantMatrix && N == 1) || activationroot(out) !== activationroot(r)
        gemm!(emitctx, op, o, A, B; bias = M.viewof(r, N == 1 ? (Mm,) : od), kw...)
        return out
    end
    t = scratch(emitctx, eltype(out), Mm, N)
    gemm!(emitctx, op, t, A, B; kw...)
    ewdispatch!(emitctx, o, od, (t, M.viewof(r, od)), (bcstrides(od, od), bcstrides(od, od)), +;
                name = "$(op.id).residual")
    return out
end

"""
`mm(silu(gate) * up, w)`, which `fuseswiglumm` makes of a SwiGLU whose only
reader is a product with a weight.

A ConvRot weight rotates the SwiGLU's product before the GEMM, and the first
rotation pass computes the SwiGLU itself (see [`convrot_swiglu_kernel!`](@ref)),
so the product is never written. Any other weight, or halves that are not the
strided windows that pass reads, gets the two ops it replaced.
"""
function emitop!(emitctx::EmitCtx, op::Op, ::Val{Symbol("fused.swiglumm")})
    A = operand(emitctx, op, 3)
    out = dest(emitctx)
    H = op.attrs["dtype"]
    K = size(A, 2)
    residual = haskey(op.attrs, "residual") ? operand(emitctx, op.ins[4]) : nothing
    # The folded add's result may be a reshape of the product's extent.
    residual === nothing || (out = M.viewof(out, (size(A, 1), length(out) ÷ size(A, 1))))
    product!(W, B; kw...) = residual === nothing ? gemm!(emitctx, op, out, W, B; kw...) :
                                                residualgemm!(emitctx, op, out, W, B, residual; kw...)
    if A isa ConvRotQInt8Matrix
        halves = swigluhalves(emitctx, op, H, K)
        if halves !== nothing
            B, padded = convrotinput(emitctx, op, M.caps(emitctx.dev), out, A, halves, nothing)
            return product!(QInt8Matrix(A.q, A.scale, A.m), B; padded)
        end
    end
    h = scratch(emitctx, H, evalshape(emitctx.aten.buffers[op.ins[1]].shape, emitctx.dims)...)
    # Capability/shape selection only. Large prompts retain cooperative GEMM;
    # unsupported layouts retain the existing strided SwiGLU path.
    n=length(h)÷K
    if FUSE_ACTIVATION_Q8[] && A isa KQuantMatrix &&
       M.caps(emitctx.dev).subgroup>=64 && n<=Q4K_GEMV_FALLBACK &&
       (n<=Q4K_GEMV_COLUMNS[] || kqgemm_tile(M.caps(emitctx.dev),eltype(out),size(A,1),K,q8gemm_columns(n))===nothing)
        gate,up=operand(emitctx,op.ins[1]),operand(emitctx,op.ins[2])
        if size(gate)==size(up)==size(h) && K%QK_K==0
            hv=M.viewof(h,(K,n))
            p=declare_mapped_q8!(emitctx.activations,hv,hv,SwiGLUMap{H}(),
                (M.viewof(gate,(K,n)),M.viewof(up,(K,n)));name="$(op.id).swiglu_q8")
            return product!(A,hv;prepared=p)
        end
    end
    swiglu!(emitctx, op, h; name = "$(op.id).swiglu")
    return product!(A, M.viewof(h, (K, length(h) ÷ K)))
end

"""
`aten::addmm(bias, a, b)` = `bias + a*b`, with the bias and any folded
activation inside the GEMM's store.

`act` is set by `foldrelu`, which deleted the activation op and aliased its
buffer onto this one; `epilogue` is the general form, any unary elementwise
expression as a `FusedOp`. Both are applied in the store, so the fused form
reads and writes the result once instead of three times — and passing the
callable as an argument is the function barrier that keeps it static, since it
comes out of a `Dict{String,Any}`.
"""
function emitop!(emitctx::EmitCtx, op::Op, ::Val{Symbol("addmm.default")})
    bias = operand(emitctx, op, 1)
    a, b = operand(emitctx, op, 2), operand(emitctx, op, 3)
    out = dest(emitctx)
    epi = get(op.attrs, "epilogue", nothing)
    f = epi === nothing ? actfn(Symbol(get(op.attrs, "act", "none"))) : epi
    result = gemm!(emitctx, op, out, b, a; bias, epi = f)
    aliasid = get(emitctx.res, "#spatial-addmm#$(op.id)", nothing)
    if aliasid isa AbstractString
        ab = emitctx.aten.buffers[aliasid]
        emitctx.res[aliasid] = M.viewof(out, evalshape(ab.shape, emitctx.dims))
    end
    return result
end

"""
`aten::bmm(a, b)`, one declared product per batch plane.

A plane is `Mantle.slice` of the operand, which for the trailing axis is a
contiguous range — so the slice is a descriptor and not a copy, and each plane
gets the same capability dispatch a 2-D product does. `runop!` sliced with
`view` for the same reason and the same result.
"""
function emitop!(emitctx::EmitCtx, op::Op, ::Val{Symbol("bmm.default")})
    a, b = operand(emitctx, op, 1), operand(emitctx, op, 2)
    out = dest(emitctx)
    nb = size(a, 3)
    nb == size(b, 3) == size(out, 3) || error(
        "DNNKernels: `bmm` (op $(op.id)) has batch extents " *
        "$(size(a, 3)), $(size(b, 3)) and $(size(out, 3)).")
    # The immediate path's choice (`batchedmatmul!`): planes too small to fill a
    # GEMM tile go to ONE flat launch over every plane, not a dispatch per plane.
    # Qwen-Image 2.1's text attention is 32 heads of `22 x 22` and `128 x 22`,
    # which per plane was 64 dispatches of ~40 us a layer.
    planewise_worth(M.caps(emitctx.dev), out, b, a, true) ||
        return launch!(emitctx.g, mm3, out, b, a; name = op.id)
    for i in 1:nb
        gemm!(emitctx, op, planeof(emitctx, out, i),
              planeof(emitctx, b, i), planeof(emitctx, a, i))
    end
    return out
end

"""
One batch plane of a rank-3 resource, as a RANK-2 view at that plane's offset.

`Mantle.slice` would be wrong here even though the elements are the same: it
answers a `BufferRange`, which is rank 1, and `mmplan` asks whether the operand
is a `LavaArray{Float16,2}` — so every plane would decline to a path that has no
declared form. `viewof` keeps the rank, which is what makes a plane get the same
capability dispatch a 2-D product does.

The trailing axis is the batch, so a plane is contiguous and the view is a
descriptor rather than a copy.
"""
planeof(emitctx::EmitCtx, x, i::Integer) =
    M.viewof(x, (size(x, 1), size(x, 2));
             offset = (i - 1) * size(x, 1) * size(x, 2))

# ── convolution ──────────────────────────────────────────────────────────────

"""
A cache-sized im2col can also pay for itself in Float32: a long reduction and
many output channels amortize its write, and the regular matrix reaches the
staged scalar GEMM without repeated convolution address arithmetic. The 5-tap
512→1024, 1120-pixel case measured 1.98→1.53 ms on Ada and 1.03→.69 ms on RDNA3.
Keep the workspace within 16 MiB and retain the implicit path for narrow layers.
"""
function scalarconvworth(out, x, w)
    eltype(out) === Float32 && eltype(x) === Float32 && eltype(w) === Float32 || return false
    kw, kh, ci, co = size(w)
    kw * kh > 1 || return false
    crs = kw * kh * ci
    npq = size(out, 1) * size(out, 2) * size(out, 4)
    co >= 4 * M.SGEMM_BN && npq >= 4 * M.SGEMM_BM && crs >= 16 * M.SGEMM_BK || return false
    mp = cld(npq, M.SGEMM_BM) * M.SGEMM_BM
    return M.checkedbytes(Float32, (mp, crs)) <= (16 << 20)
end

function emitconvscalar!(emitctx::EmitCtx, op::Op, x, w, bias, out, stride, pad, dil, act::Symbol)
    kw, kh, ci, co = size(w)
    ow, oh, _, batch = size(out)
    npq, crs = ow * oh * batch, kw * kh * ci
    mp = cld(npq, M.SGEMM_BM) * M.SGEMM_BM
    col = scratch(emitctx, Float32, mp, crs)
    c = scratch(emitctx, Float32, mp, co)
    M.dispatch!(emitctx.g, im2col_kernel!,
        (col, x, Val(mp), Val(2), Val(kw), Val(kh),
         Val(stride[1]), Val(stride[2]), Val(pad[1]), Val(pad[2]),
         Val(dil[1]), Val(dil[2]), Val(ow), Val(oh),
         size(x, 1), size(x, 2), npq, mp * crs, ci, 0), cld(mp * crs, 2);
        name = "$(op.id).im2col")
    M.scalar_gemm_dispatch!(emitctx.g, c, col, M.viewof(w, (crs, co)), mp, co, crs, 1f0, 0f0;
                            name = "$(op.id).gemm")
    # The product's rows include all batches; restore (W,H,C,N) and fold bias
    # and activation in this same store, as the tensor-core path does.
    M.dispatch!(emitctx.g, conv_epilogue_kernel!,
        (out, c, bias, Val(mp), Val(act), Val(1), Val(batch), ow * oh, co, npq, 0, mp * co),
        (cld(npq, 256) * 256, co); group = (256, 1), name = "$(op.id).epilogue")
    return out
end

"""
    emitconvcoopmat!(ctx, op, plan, x, w, bias, out, stride, pad, dil, act) -> out

The convolution as im2col plus one cooperative-matrix GEMM: three passes.

A port of `convolution_coopmat!`, which is where the argument for each piece
lives — why the reduction axis may be padded (`crsextent`), why the weight's pad
has to be WRITTEN rather than reserved, and why the epilogue reads the partial
planes instead of a reduced destination.

The three buffers it needs are declared transients rather than workspace: the
im2col matrix is the largest thing this op asks for (`MP x CRSP` fp16, 20.0 MiB
for SAM 2's stem) and as a transient the placer aliases it against the whole
graph instead of it living in an arena that resets per op.
"""
function emitconvcoopmat!(emitctx::EmitCtx, op::Op, plan::ConvCoopMatPlan,
                          x, w, bias, out, stride, pad, dil, act::Symbol)
    KWk, KHk, Cin, Cout = size(w)
    Wid, Hei = size(x, 1), size(x, 2)
    OW, OH, _, N = size(out)
    NPQ, ROWS = plan.NPQ, plan.rows
    MP = planmp(plan)
    CRS, CRSP, CoutP = plan.CRS, plan.CRSP, plan.CoutP
    # The gathering GEMM reads `x` itself, so there is no im2col to declare.
    gathering = plan.gathertiling !== nothing
    col = gathering ? nothing : scratch(emitctx, Float16, MP, CRSP)
    # The weight as a `(CRS, Cout)` matrix, zero-extended to `CRSP` rows and
    # `CoutP` columns where the plan padded the reduction axis or the output
    # channels. Two passes over 21 k elements for the stem, and they are the
    # reason the pad is sound: a reserved-but-unwritten row would multiply an
    # arbitrary bit pattern by zero.
    B = (CRSP == CRS && CoutP == Cout) ? M.viewof(w, (CRS, Cout)) :
        let wp = scratch(emitctx, Float16, CRSP, CoutP)
            M.dispatch!(emitctx.g, M.fill_kernel!, (wp, zero(Float16)), length(wp);
                        name = "$(op.id).wzero")
            blockcopydispatch!(emitctx, wp, (CRSP, CoutP),
                               M.viewof(w, (CRS, Cout)), (CRS, Cout), (0, 0);
                               name = "$(op.id).wpad")
            wp
        end
    # A backend-native matrix kernel can consume the same im2col matrices. On Metal
    # this is the recordable SIMD-group GEMM, which accumulates directly into fp32 —
    # so there is no split-K layout to construct and `splitk` is one, but everything
    # else about the chunked walk below is the same and it stays in the loop.
    # A gathering plan comes only from `CONV_GATHER_TILINGS` or the staged
    # table, which exist where there is no native product.
    native = !gathering && M.native_gemm_available(emitctx.dev, Float16, Float16, Float32)
    blk_split = native ? (nothing, 1) : M.coopmat_gemm_shape(MP, CoutP, CRSP)
    splitk = blk_split[2]
    C = scratch(emitctx, Float32, MP, CoutP, max(splitk, 1))
    # One chunk of pixels at a time through the same two buffers. `plan.rows` is
    # `NPQ` whenever the whole matrix fits the budget, and then this is exactly
    # the three passes it was before.
    nchunk = cld(NPQ, ROWS)
    for c in 0:(nchunk - 1)
        p0 = c * ROWS
        npqc = min(ROWS, NPQ - p0)
        sfx = nchunk == 1 ? "" : ".$(c + 1)"
        if gathering
            # The GEMM computes each A element from `x` where the im2col kernel
            # would have written it; `ConvGather` is that address rule.
            M.coopmat_gemm_dispatch!(emitctx.g, C, x, B, MP, CoutP, CRSP;
                                     blk_split, partials = C, reduce = false,
                                     tiling = plan.gathertiling,
                                     aload = ConvGather(OW, OH, KWk, KHk, stride, pad, dil,
                                                        Wid, Hei, Cin, npqc, p0),
                                     name = "$(op.id)$(sfx)")
        else
            # `IM2COL_VEC` rows a thread, the same as the immediate path takes —
            # this is the DECLARED copy of that launch and the two have to agree
            # on the kernel's signature, not merely on its arguments.
            vec = MP % IM2COL_VEC == 0 ? IM2COL_VEC : 1
            M.dispatch!(emitctx.g, im2col_kernel!,
                        (col, x, Val(MP), Val(vec),
                         Val(KWk), Val(KHk), Val(stride[1]), Val(stride[2]),
                         Val(pad[1]), Val(pad[2]), Val(dil[1]), Val(dil[2]),
                         Val(OW), Val(OH),
                         Wid, Hei, npqc, MP * CRSP, Cin, p0), cld(MP * CRSP, vec);
                        name = "$(op.id).im2col$(sfx)")
            if native
                M.native_gemm_dispatch!(emitctx.dev, emitctx.g,
                                        M.viewof(C, (MP, CoutP)), col, B;
                                        name = "$(op.id).gemm$(sfx)") === nothing &&
                    error("native GEMM capability changed while declaring $(op.id)")
            else
                M.coopmat_gemm_dispatch!(emitctx.g, C, col, B, MP, CoutP, CRSP;
                                         blk_split, partials = C, reduce = false,
                                         name = "$(op.id)$(sfx)")
            end
        end
        M.dispatch!(emitctx.g, conv_epilogue_kernel!,
                    (out, C, bias, Val(MP), Val(act), Val(splitk), Val(N),
                     OW * OH, Cout, npqc, p0, MP * CoutP),
                    (cld(npqc, 256) * 256, Cout); group = (256, 1),
                    name = "$(op.id).epilogue$(sfx)")
    end
    return out
end

"""
A 1-D convolution operand as the 2-D one with a singleton second spatial axis.

A descriptor-only view, so lifting costs nothing and copies nothing. It is the
lift `emitconvtranspose!` already used to reach the portable 2-D gather; what it
also buys is the BACKEND, whose convolution hook is a 2-D one and which has no
trouble with an extent of 1.
"""
lift1d(a) = M.viewof(a, (size(a, 1), 1, size(a, 2), size(a, 3)))

"""
    convfollowup!(emitctx, op, out, bias, convact, native) -> out

The parts a library convolution could not fold, as declared passes.

`native` is what [`Mantle.native_conv2d_dispatch!`](@ref) answered: which of the
bias and the activation it took. Shared by the forward and transposed lowerings
and by the 1-D lift of each, because what is left over depends only on that
answer and on `out`, whose channel axis is 3 in every layout that reaches here —
including a lifted `(W, 1, Cout, N)`.
"""
function convfollowup!(emitctx::EmitCtx, op::Op, out, bias, convact, native)
    od = size(out)
    needbias = bias !== nothing && !native.bias
    needact = convact !== identity && !native.epilogue
    if needbias
        # Per output CHANNEL, which is axis 3 of `(OW, OH, Cout, N)`.
        bd = ntuple(k -> k == 3 ? length(bias) : 1, length(od))
        ewdispatch!(emitctx, out, od, (out, bias),
                    (bcstrides(od, od), bcstrides(od, bd)),
                    needact ? biasact(convact) : +; name = "$(op.id).bias")
    elseif needact
        ewdispatch!(emitctx, out, od, (out,), (bcstrides(od, od),), convact;
                    name = "$(op.id).act")
    end
    return out
end

"""
`aten::convolution`, forward and dense, as the implicit GEMM plus whatever
split-K needs.

**Everything is decided here, from shapes.** `convtiles`
and `convsplit` read `Cout`, `NPQ`, `CRS` and the shader-core count, all of which
the graph states or the device reports, so the tiling and the split factor are
`Val` parameters of one dispatch rather than a choice made per launch.

Split-K is the interesting half, and it is what `Workspace` was for. Each split
accumulates into the destination atomically, so:

  * the destination must START at the bias rather than being overwritten, which
    is a pass of its own (`ew!` broadcasting the bias along the channel axis, or
    `fill_kernel!` when there is none);
  * a partial sum cannot be clamped, so a fused activation has to wait until the
    splits are summed, and an fp16 output cannot be the accumulator at all
    because Vulkan 1.3 has no fp16 atomic add. Either case accumulates into an
    fp32 SCRATCH and converts once, in a third pass.

That scratch is a declared transient. `Workspace` bump-allocated it from an arena
that reset per op, so its bytes could only ever be reused by the same op; here
its liveness is what its uses say and the placer aliases it against the whole
graph.

**`splitk > 1` makes this convolution non-reproducible**, because the order the
atomics land in is not fixed and float addition is not associative. Measured on
`segment`'s `convolution_21` (fp32, 3x3, 512 -> 768, NPQ = 64, `splitk = 4`): two
runs on identical inputs differ by 3.05e-5 on 9% of elements, carrying to ~5e-7
at the graph's outputs. Not a bug, it is what buys the 4-8x, but it is the floor
for anything measured on a graph containing one.
"""
function emitop!(emitctx::EmitCtx, op::Op, ::Val{Symbol("convolution.default")})
    x = operand(emitctx, op.ins[1])
    w = operand(emitctx, op.ins[2])
    bias = length(op.ins) >= 3 ? operand(emitctx, op.ins[3]) : nothing
    out = dest(emitctx)
    stride = reverse(ints(op.attrs["arg3"]))
    pad = reverse(ints(op.attrs["arg4"]))
    dil = reverse(ints(op.attrs["arg5"]))
    groups = Int(op.attrs["arg8"])
    act = Symbol(get(op.attrs, "act", "none"))

    # A different lowering, not a variant of this one: it branches before any of
    # the shape arithmetic below, which is the forward convolution's.
    get(op.attrs, "arg6", false) == true &&
        return emitconvtranspose!(emitctx, op, x, w, bias, out, stride, pad, dil,
                                  reverse(ints(op.attrs["arg7"])), groups, act)

    # What is declared so far is the dense forward 2-D case. The others are not
    # refusals on principle, they are unported: each has its own kernel in
    # `kernels/extern/` and its own reason to exist, and a graph that needs one
    # should say so here rather than run as something else. `runop!`'s note
    # applies unchanged — a `ConvTranspose2d` taken as an ordinary convolution
    # is a wrong picture with nothing in the numbers to point at it.
    # 1-D is its OWN kernel and not the 2-D one with a degenerate axis: see
    # `conv1d`, whose reason for existing is that the inner loop should not carry
    # a trip count of 1. MatAnyone's mask encoders are 1-D convolutions over a
    # flattened mask, and the layout is `(x, c, n)` with the weight reversed to
    # `(kx, ci, co)`, which is what the export already hands over.
    #
    # That reasoning picks `conv1d` over `convolution2d` among the PORTABLE
    # kernels, and it stays true. It was never a reason to skip the library,
    # which has no inner loop of ours to carry a trip count of 1 — and skipping
    # it left every convolution in Kokoro on the gather: 1.586 s of a 1.790 s
    # utterance, 89% of the model, in 93 ops. Measured one by one against
    # MPSGraph over the lifted shapes: 11.0 -> 0.08 ms and 26.0 -> 0.12 ms.
    #
    # No `onebyone` exclusion here, unlike the 2-D ask below. That one is not a
    # refusal but a redirection — the 2-D path routes a 1x1 to `matmul!` a few
    # lines down, which on a backend with a library product IS the library. The
    # 1-D lowering has no such route, so asking the same question here would only
    # hand the work back to `conv1d`.
    if length(stride) == 1
        convact = actfn(act)
        native1d = M.native_conv2d_dispatch!(emitctx.dev, emitctx.g,
                                             lift1d(out), lift1d(x), lift1d(w);
                                             bias, stride = (stride[1], 1),
                                             pad = (pad[1], 0),
                                             dilation = (dil[1], 1), groups,
                                             epilogue = convact, name = op.id)
        if native1d !== nothing
            convfollowup!(emitctx, op, lift1d(out), bias, convact, native1d)
            return out
        end
        # `conv1d` adds the bias in its body. A folded activation is a pass after it,
        # as in the grouped 2-D case below: `foldrelu` deleted the op that did it.
        mapbody!(emitctx, op, conv1d, out, x, w, bias,
                 Val(stride[1]), Val(pad[1]), Val(dil[1]),
                 Val(groups))
        return convfollowup!(emitctx, op, out, bias, convact, (bias = true, epilogue = false))
    end
    length(stride) == 3 &&
        return mapbody!(emitctx, op, conv3d, out, actfn(act), x, w, bias,
                        Val(Tuple(stride)), Val(Tuple(pad)), Val(Tuple(dil)), Val(groups))
    length(stride) == 2 || error(
        "DNNKernels: `$(op.aten)` (op $(op.id)) is $(length(stride))-D; the " *
        "convolution is declared for 1-D, 2-D and 3-D only.")
    # A backend library with its own direct convolution wins before any of the four
    # lowerings below: they all materialise something — an im2col matrix, a padded
    # reduction axis, split-K planes to sum — and a library convolution materialises
    # nothing. Asked before the `groups` refusal on purpose: a grouped convolution the
    # library covers is one this path can declare, where the kernels here cannot.
    #
    # NOT for a 1x1 at unit stride. That is a GEMM on the input as it already lies and
    # `onebyone` below routes it to one, which on a backend with a library product is
    # the library anyway — SAM 2.1's six cost 1.2 ms that way, and asking here instead
    # only swaps one library call for a less specific one.
    #
    # `Mantle.activationkind` is what lets the activation travel with it without the
    # backend knowing whose function `geluexact` is.
    convact = actfn(act)
    convnative = onebyone(w, stride, pad, dil, groups) ? nothing :
        M.native_conv2d_dispatch!(emitctx.dev, emitctx.g, out, x, w;
                                  bias, stride = (stride[1], stride[2]),
                                  pad = (pad[1], pad[2]),
                                  dilation = (dil[1], dil[2]), groups,
                                  epilogue = convact, name = op.id)
    convnative === nothing ||
        return convfollowup!(emitctx, op, out, bias, convact, convnative)

    # Grouped, and depthwise as its extreme: `conv2d`, one output element per
    # thread, the body `convolution_direct!` runs on the immediate path. The
    # GEMM lowerings below all assume one group. PP-OCRv6's PP-LCNetV4 backbone
    # is where this first came up: depthwise 3x3 and 5x5 between every pair of
    # pointwise layers, 128 to 896 groups. A depthwise layer has no reduction
    # over channels to tile, so one thread per output is not leaving reuse on
    # the table the way it would for a dense one. The bias is added inside the
    # body; a folded activation is a pass after it.
    if groups != 1
        mapbody!(emitctx, op, conv2d, out, x, w, bias,
                 Val(stride[1]), Val(stride[2]), Val(pad[1]), Val(pad[2]),
                 Val(dil[1]), Val(dil[2]), Val(groups))
        return convfollowup!(emitctx, op, out, bias, convact, (bias = true, epilogue = false))
    end

    KWk, KHk, Cin, Cout = size(w)
    Wid, Hei = size(x, 1), size(x, 2)
    OW, OH, _, N = size(out)
    CRS = Cin * KHk * KWk
    NPQ = N * OH * OW
    T = eltype(out)
    ACC = accum(eltype(x))
    caps = M.caps(emitctx.dev)
    cores = caps.cores

    # A 1x1 convolution at unit stride is a GEMM on the input as it already lies
    # — [`onebyone`](@ref) has the argument and the measurement, and the
    # immediate path has routed these since before the declared one existed.
    # SAM 2's encoder has six of them and they were costing 19.0 ms of a 239 ms
    # encode on the implicit-GEMM kernel below; `convolution_4` alone, 144 -> 256
    # channels over 256x256, was 11.05 ms against the 0.86 that route measures.
    #
    # Gated on the product reaching the tensor cores, which is what makes it a
    # win: `mmplan` is asked about the reshaped operands exactly as `gemm!` will
    # ask, so this cannot route a shape the GEMM then declines back to a scalar
    # kernel that has no reuse. (The immediate path asks `conv_coopmat_plan`,
    # which wants a `LavaArray` and refuses every declared resource.)
    #
    # ONE PLANE AT A TIME. `(W, H, Cout, N)` puts the batch outermost, so
    # `reshape(out, OW*OH*N, Cout)` interleaves planes; a view per plane is the
    # same product and is right for any `N`. Every graph here has `N = 1`.
    if onebyone(w, stride, pad, dil, groups)
        pix = OW * OH
        native = M.native_gemm_available(emitctx.dev, eltype(x), eltype(w), T)
        cm = native ? nothing :
             mmplan(caps, M.ResourceView{T,2,typeof(out)},
                    M.ResourceView{eltype(x),2,typeof(x)},
                    M.ResourceView{eltype(w),2,typeof(w)},
                    (pix, Cout), (pix, Cin), (Cin, Cout), false)
        if native || cm isa MMCoopMatPlan
            wm = M.viewof(w, (Cin, Cout))
            for n in 1:N
                gemm!(emitctx, op,
                      M.viewof(out, (pix, Cout); offset = (n - 1) * pix * Cout),
                      M.viewof(x, (pix, Cin); offset = (n - 1) * pix * Cin), wm)
            end
            # The bias is per output CHANNEL, which is per column of `C`, and the
            # GEMM's own folded bias is per row — see `onebyone`. So it is a pass,
            # and the activation rides along in the same closure.
            f = actfn(act)
            od = size(out)
            if bias !== nothing
                bd = ntuple(k -> k == 3 ? length(bias) : 1, length(od))
                ewdispatch!(emitctx, out, od, (out, bias),
                            (bcstrides(od, od), bcstrides(od, bd)), biasact(f);
                            name = "$(op.id).bias")
            elseif f !== identity
                ewdispatch!(emitctx, out, od, (out,), (bcstrides(od, od),), f;
                            name = "$(op.id).act")
            end
            return out
        end
    end

    # The tensor cores, through a materialised im2col — the route
    # `convolution_coopmat!` has taken on the immediate path since the stem was
    # padded onto them. Same arithmetic as the implicit-GEMM kernel below and
    # ~30x apart on the layers that dominate this model; SAM 2's `7x7x3` stem
    # measures 8.62 ms here against the 1.147 recorded there.
    cm = conv_coopmat_plan(caps, eltype(x), eltype(w), size(out), size(w))
    cm isa ConvCoopMatPlan &&
        return emitconvcoopmat!(emitctx, op, cm, x, w, bias, out, stride, pad, dil, act)

    M.staged_gemm_fits(caps) && scalarconvworth(out, x, w) && act in (:none, :relu) &&
        return emitconvscalar!(emitctx, op, x, w, bias, out, stride, pad, dil, act)

    BS_K, BS_NPQ, BS_CRS, WG, TS_K, TS_NPQ = convtiles(Cout, NPQ, caps, ACC)
    nbk = cld(Cout, BS_K)
    nbn = cld(NPQ, BS_NPQ)
    # The split accumulates into the same Float32 buffer.
    splitk = M.atomicfloatadd(emitctx.dev) ? convsplit(nbk, nbn, cld(CRS, BS_CRS); cores) : 1

    # An fp32 destination with no fused activation can take the atomics itself;
    # anything else needs the scratch. Declared, not allocated.
    direct = splitk == 1 || (T === Float32 && act === :none)
    acc = direct ? out : scratch(emitctx, Float32, size(out)...)
    # Fold the activation into the write-back only when there is a single split.
    kact = (splitk == 1 && act === :relu) ? :relu : :none

    if splitk > 1
        od = size(acc)
        if bias === nothing
            M.dispatch!(emitctx.g, M.fill_kernel!, (acc, zero(eltype(acc))),
                        length(acc); name = "$(op.id).prefill")
        else
            # The bias lies along the channel axis, which is the third of four in
            # the reversed layout, so it broadcasts with a zero stride everywhere
            # else. One pass, no materialised copy.
            bd = ntuple(k -> k == 3 ? length(bias) : 1, length(od))
            ewdispatch!(emitctx, acc, od, (bias,), (bcstrides(od, bd),), identity;
                        name = "$(op.id).prefill")
        end
    end

    args = (acc, x, w, bias,
            Val(ACC), Val(splitk), Val(kact),
            Val(BS_K), Val(BS_CRS), Val(BS_NPQ), Val(TS_K), Val(TS_NPQ),
            Val(KWk), Val(KHk),
            Val(stride[1]), Val(stride[2]), Val(pad[1]), Val(pad[2]),
            Val(dil[1]), Val(dil[2]),
            map(convindex(out, x, w), (Cin, Cout, Wid, Hei, OW, OH, NPQ, CRS, nbn))...)
    # `bias` is passed as `nothing` when there is none, rather than omitted: the
    # kernel branches on `bias === nothing` at compile, and `nothing` is a
    # zero-size argument the compiled kernel has no parameter for
    # (`Mantle.NotPassed`), so there is no slot and nothing to declare.
    M.dispatch!(emitctx.g, conv2d_igemm_ki!, args, (nbk * WG, nbn * splitk);
                group = (WG, 1), name = op.id)

    # The third pass: convert the fp32 scratch down, applying the activation
    # once now that the splits have been summed.
    if acc !== out
        od = size(out)
        f = act === :relu ? (v -> max(v, zero(v))) : identity
        ewdispatch!(emitctx, out, od, (acc,), (bcstrides(od, od),), f;
                    name = "$(op.id).reduce")
    elseif splitk > 1 && act === :relu
        # In place: `out` is the destination AND the operand, so the walk reports
        # it read+write and the pass is ordered against the splits that wrote it.
        od = size(out)
        ewdispatch!(emitctx, out, od, (out,), (bcstrides(od, od),),
                    v -> max(v, zero(v)); name = "$(op.id).act")
    end
    return out
end

"""
`aten::convolution` with `transposed = true` -- SAM 2's mask decoder upsamples
its 64x64 embedding to 256x256 with two of these.

Two of the three shapes `convolutiontranspose!` runs are declared, and the choice
between them is [`shufflecase`](@ref)'s, the same predicate the immediate path
asks:

  * **non-overlapping** (stride equal to the kernel, no padding, no dilation, one
    group): the pixel-shuffle identity. One GEMM over `(H*W) x C_in x
    (C_out*S*S)` and one interleave, which on SAM 2's decoder is what turns 3.73
    ms of an 8.44 ms decode into two passes.
  * **everything else**, including grouped: the gather, one thread per output
    element. It is the reference `convtranspose2d` and it is correct for every
    case; it is simply the slow one.

What is NOT declared is `convolutiontranspose_phase!`, the overlapping
decomposition (`K == 2S`, `P == S/2`) that Kokoro's iSTFTNet upsampler and RIFE's
flow decoder need: 137 ms of a 217 ms utterance and 63.0 ms of a 170 ms
interpolation respectively, against the gather. It builds a phase-sliced weight
with `S*J` host-side slice copies, and a declared graph wants that weight folded
at load (`hoistconstants`) rather than rebuilt per call, so it is a port with a
design question in it and not a transcription. Graphs that need it take the
gather meanwhile, which is slow and right.
"""
function emitconvtranspose!(emitctx::EmitCtx, op::Op, x, w, bias, out,
                            stride, pad, dil, outpad, groups, act)
    act in (:none, :relu) || error(
        "DNNKernels: `$(op.aten)` (op $(op.id)) is transposed and has the " *
        "unsupported fused activation `$(act)`.")
    if length(stride) == 1
        # ConvTranspose1d is exactly the 2-D gather over a singleton spatial
        # axis.  These are descriptor-only views, so this declares one portable
        # kernel and does not duplicate either its arithmetic or a backend
        # implementation.  The interpreted path performs the same lift.
        x2, w2, out2 = lift1d(x), lift1d(w), lift1d(out)
        # The lift reaches the BACKEND too, and that is where it matters most:
        # the gather below gets 0.03-0.04 TFLOP/s, and the 2-D branch has asked a
        # library first since RIFE's decoder cost 438 ms of a 581 ms frame on it.
        # The 1-D branch returned before ever asking, which left Kokoro's iSTFTNet
        # upsampler on the gather: its two transposed convolutions were 803 ms of
        # a 1.790 s utterance, 45% of the model in two ops. Against MPSGraph over
        # these same views, 394.5 -> 1.23 ms and 408.7 -> 0.57 ms.
        #
        # `outpad` has to be zero for the same reason it does below.
        convact1d = actfn(act === :none ? :identity : act)
        native1d = all(iszero, outpad) ?
            M.native_conv2d_dispatch!(emitctx.dev, emitctx.g, out2, x2, w2;
                                      bias, stride = (stride[1], 1),
                                      pad = (pad[1], 0), dilation = (dil[1], 1),
                                      groups, epilogue = convact1d,
                                      transposed = true, name = op.id) : nothing
        if native1d !== nothing
            convfollowup!(emitctx, op, out2, bias, convact1d, native1d)
            return out
        end
        mapbody!(emitctx, op, convtranspose2d, out2, x2, w2, bias,
                 Val(stride[1]), Val(1), Val(pad[1]), Val(0),
                 Val(dil[1]), Val(1), Val(groups))
        if act === :relu
            od = size(out)
            ewdispatch!(emitctx, out, od, (out,), (bcstrides(od, od),),
                        v -> max(v, zero(v)); name = "$(op.id).act")
        end
        return out
    end
    length(stride) == 2 || error(
        "DNNKernels: `$(op.aten)` (op $(op.id)) is a $(length(stride))-D " *
        "transposed convolution, and only the 1-D and 2-D forms are declared.")

    # A backend library first, exactly as the forward path does, and for a much
    # larger reason: the gather below gets 0.03-0.04 TFLOP/s. RIFE's decoder
    # upsamples with seven `4x4` stride-2 transposes and they were **438 ms of its
    # 581 ms frame** — 75% of the model, in seven ops — while the forward
    # convolutions beside them ran on Apple's library at 2.5-9.7.
    #
    # `outpad` has to be zero: it only chooses the output SIZE, and it does so by
    # extending the bottom-right edge, which is not a shape the forward convolution
    # this lowers to can be given.
    convact = actfn(act === :none ? :identity : act)
    native = all(iszero, outpad) ?
        M.native_conv2d_dispatch!(emitctx.dev, emitctx.g, out, x, w;
                                  bias, stride = (stride[1], stride[2]),
                                  pad = (pad[1], pad[2]),
                                  dilation = (dil[1], dil[2]), groups,
                                  epilogue = convact, transposed = true,
                                  name = op.id) : nothing
    native === nothing ||
        return convfollowup!(emitctx, op, out, bias, convact, native)

    if shufflecase(w, stride, pad, dil, outpad, groups) && size(x, 4) == 1
        emitconvtransposeshuffle!(emitctx, op, x, w, bias, out, stride)
    else
        # `output_padding` needs no code here: it only chooses the output SIZE,
        # and the gather computes each output position from whichever inputs
        # reach it -- of which the padded positions have none.
        mapbody!(emitctx, op, convtranspose2d, out, x, w, bias,
                 Val(stride[1]), Val(stride[2]), Val(pad[1]), Val(pad[2]),
                 Val(dil[1]), Val(dil[2]), Val(groups))
    end
    if act === :relu
        od = size(out)
        ewdispatch!(emitctx, out, od, (out,), (bcstrides(od, od),),
                    v -> max(v, zero(v)); name = "$(op.id).act")
    end
    return out
end

"""
The non-overlapping transposed convolution: one GEMM and one interleave.

`size(x, 4) == 1` is required because the GEMM flattens `W` and `H` into one
axis, and those are only adjacent in memory within a single batch element.

The weight arrives `(KX, KY, C_out, C_in)` and the GEMM wants
`(C_in, KX*KY*C_out)`. The immediate path writes that as `permutedims(w, (4, 1,
2, 3))` and a `reshape`, and it is exactly the TRANSPOSE of `reshape(w,
KX*KY*C_out, C_in)` -- element `(ci, c)` of the target is `w[c + KX*KY*C_out *
(ci - 1)]` either way -- so it is one `stridedcopy!` and needs no permute kernel.

That transpose is of a graph CONSTANT and belongs at load time, which is
`hoistconstants`' territory; declared per call it is one pass over 2*2*C_out*C_in
elements (65k on SAM 2's decoder, both layers together).
"""
function emitconvtransposeshuffle!(emitctx::EmitCtx, op::Op, x, w, bias, out, stride)
    Wi, Hi, Ci = size(x, 1), size(x, 2), size(x, 3)
    KX, KY, Co = size(w, 1), size(w, 2), size(w, 3)
    ncol = KX * KY * Co
    T = eltype(out)

    wm = scratch(emitctx, eltype(w), Ci, ncol)
    M.dispatch!(emitctx.g, stridedcopy!, (wm, (Ci, ncol), w, (ncol, 1), 0),
                Ci * ncol; name = "$(op.id).weight")
    xm = M.viewof(x, (Wi * Hi, Ci))
    gemmout = scratch(emitctx, T, Wi * Hi, ncol)
    gemm!(emitctx, op, gemmout, xm, wm)
    return mapbody!(emitctx, op, shuffleout, out, gemmout, bias,
                    Val(stride[1]), Val(stride[2]), Int32(Wi))
end
