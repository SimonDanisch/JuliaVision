"""
Graph loading and shape resolution.

Shapes arrive symbolic in `h` and `w` (the stride-16 plane). Nothing here is a
type parameter: resolution is resolved by `evalshape` into plain integers at
instantiate time, so changing it never invokes the Julia compiler.
"""

struct Buffer
    id::String
    kind::Symbol            # :weight :external :transient :view :host
    shape::Vector{Any}      # ints and symbolic strings, in torch order
    dtype::DataType
    key::String             # weight only: name in weights.safetensors
    live::Tuple{Int,Int}    # transient only: op indices, inclusive
    of::String              # view only: parent buffer id
    viewop::String          # view only: which aten op produced it
    attrs::Dict{String,Any}
end

struct Op
    id::String
    aten::String
    ins::Vector{String}
    out::String
    attrs::Dict{String,Any}
    # `runop!` dispatches on `Val(Symbol(aten))`. Building that per call
    # interns a Symbol — a hash and a global-table lookup — for every op on
    # every step, which shows up in the profile as `_Symbol` + `hash`. The name
    # is fixed when the graph is loaded, so the tag is too; dispatch on it is
    # dynamic either way.
    tag::Val
    Op(id, aten, ins, out, attrs) = new(id, aten, ins, out, attrs, Val(Symbol(aten)))
end

"""
    atenarg(op, pos, name, default)

One aten argument, under *either* of the two names the exporter may have filed
it under.

`export_graphs.py` names an attribute by its position when the traced call passed
it positionally (`arg1`) and by its own name when it passed it as a keyword
(`approximate`), and nothing normalises the two — the same aten op reaches the
graph JSON either way depending on how the model's source happened to write the
call. Reading only one of them is a branch that silently never fires.

That is not a hypothetical. `gelu.default` was read as `arg1 == "tanh"`, and
every graph in `gen/graphs` that has a tanh gelu — Wan's DiT and TRELLIS.2's
sparse-structure flow model — records it as `{"approximate": "tanh"}`, so the
approximation had never once been selected and both models ran the exact
formulation instead. It is a ~1e-3 per-call difference that accumulates: the
TRELLIS.2 torso disagreed with PyTorch by 0.0125% of range at 3 blocks and
0.114% at 30, in fp32 and fp16 alike, which is what dtype-independent growth with
depth looks like.

And that was the whole of it. `tools/measure_gelu_cost.py` makes the *same*
substitution inside PyTorch — flip `nn.GELU.approximate` to `"none"` on the same
weights and the same inputs, change nothing else — and the output moves by
0.012521% at 3 blocks and 0.109699% at 30, against 0.0125% and 0.114% measured.
So the disagreement was this, and not fp16 accumulation, a wrong RoPE or the qk
RMS norm, which is where it was being looked for.

`tools/audit_attr_keys.py` diffs the keys the runtime reads against the keys the
graphs actually carry, and is how the other direction (a semantic being ignored)
gets checked.
"""
function atenarg(op::Op, pos::Integer, name::AbstractString, default)
    k = "arg$pos"
    haskey(op.attrs, k) && return op.attrs[k]
    haskey(op.attrs, name) && return op.attrs[name]
    return default
end

struct Graph
    name::String
    symbols::Vector{String}
    inputs::Vector{String}
    outputs::Vector{String}
    buffers::Dict{String,Buffer}
    order::Vector{String}   # buffer ids in declaration order
    ops::Vector{Op}
    # Inductor's fusion decisions for this graph, as lists of op ids that its
    # codegen put in one Triton kernel (tools/dump_plan.py). Advisory: dropping
    # it changes speed, never results. Empty when no plan has been merged.
    fusion::Vector{Vector{String}}
end

# Every rewrite pass (`foldbatchnorm`, `foldrelu`, `hoistcasts`, `dropdead`)
# rebuilds a Graph; this keeps them from having to thread the plan through.
Graph(name, symbols, inputs, outputs, buffers, order, ops) =
    Graph(name, symbols, inputs, outputs, buffers, order, ops, Vector{String}[])

"""
    Graph(g, name) -> Graph

`g` under another name. Two exports of one module (TRELLIS.2's DINOv3 at 512
and 1024 px) carry the same name, and one [`Model`](@ref) needs its graphs'
names distinct: the host passes key what they derive by it.
"""
Graph(g::Graph, name::AbstractString) =
    Graph(String(name), g.symbols, g.inputs, g.outputs, g.buffers, g.order, g.ops, g.fusion)

jget(o, k, default) = haskey(o, k) ? o[k] : default

"""
    plainattr(v)

Convert a JSON3 value to a plain Julia one, once, at load time.

Attributes are constant for the life of the graph, so walking the lazy
`JSON3.Array` per call would allocate a fresh `Vector` *on every execution of
every op*: 154 of ~430 profiler samples inside `execute!`, 36% of the whole
host-side dispatch cost, for values that never change.
"""
plainattr(v::JSON3.Array) = [plainattr(x) for x in v]
function plainattr(v::JSON3.Object)
    if length(v) == 1 && haskey(v, :mantle_dtype)
        return DTYPE_NAMES[String(v.mantle_dtype)]
    end
    return Dict{String,Any}(String(k) => plainattr(x) for (k, x) in pairs(v))
end
plainattr(v) = v

attrdict(o) = haskey(o, :attrs) ?
    Dict{String,Any}(String(k) => plainattr(v) for (k, v) in pairs(o.attrs)) :
    Dict{String,Any}()

function Buffer(o)
    kind = Symbol(o.kind)
    shape = haskey(o, :shape) ? Any[x isa Integer ? Int(x) : String(x) for x in o.shape] : Any[]
    dtype = haskey(o, :dtype) ? DTYPE_NAMES[String(o.dtype)] : Float32
    live = haskey(o, :live) ? (Int(o.live[1]), Int(o.live[2])) : (0, 0)
    attrs = attrdict(o)
    # host scalars carry their symbolic size expression at the top level
    haskey(o, :expr) && (attrs["expr"] = o.expr)
    # A multi-output op (`native_layer_norm`, `_scaled_dot_product_*`,
    # `max_pool2d_with_indices`) declares `shapes`/`dtypes` instead of
    # `shape`/`dtype`. Dropping them, as this did, left `planslab` unable to size
    # those results, so every one of them allocated from the pool on every call —
    # a handful of buffers in MatAnyone, but 151 of them in SAM 2's encoder,
    # which is its whole transformer.
    if haskey(o, :shapes)
        attrs["shapes"] = Any[s === nothing ? nothing :
                              Any[x isa Integer ? Int(x) : String(x) for x in s] for s in o.shapes]
    end
    if haskey(o, :dtypes)
        # `get`, not indexing: a tuple element the runtime never reads can carry a
        # dtype nothing else in the graph uses — sdpa's philox seed and offset are
        # `uint64` — and an unrecognised one should mean "do not plan this
        # element", not "refuse to load the graph".
        attrs["dtypes"] = Any[d === nothing ? nothing :
                              get(DTYPE_NAMES, String(d), nothing) for d in o.dtypes]
    end
    Buffer(String(o.id), kind, shape, dtype,
           haskey(o, :key) ? String(o.key) : "",
           live,
           haskey(o, :of) && o.of !== nothing ? String(o.of) : "",
           haskey(o, :op) ? String(o.op) : "",
           attrs)
end

# `complex64`/`complex128` are torch's names for a *pair* of floats — the rotary
# embedding packs its sin/cos that way (`view_as_complex`), so a graph carrying
# RoPE fails to load without them.
const DTYPE_NAMES = Dict("float32" => Float32, "float64" => Float64, "float16" => Float16,
                         "int64" => Int64, "int32" => Int32, "bool" => Bool, "uint8" => UInt8,
                         "complex64" => ComplexF32, "complex128" => ComplexF64)

"""
    densecast(T, x) -> dense array of `T`

Cast a host value to a buffer's declared dtype. `T.(x)` is the obvious spelling
and is wrong for exactly one dtype: broadcasting to `Bool` returns a *packed*
`BitArray`, which is not something any backend can upload
(`KernelAbstractions.get_backend(::BitVector)` throws) nor anything a kernel can
read a byte from. Qwen-Image 2.1 found this: its prompt mask is a `bool` weight
with a `_to_copy` on it, and the model failed to load with an error naming
`BitVector` rather than the pass that made one.
"""
densecast(::Type{T}, x::AbstractArray) where {T} = convert(Array{T}, x)
densecast(::Type{T}, x::Number) where {T} = convert(T, x)

function Op(o)
    Op(String(o.id), String(o.aten), String[String(x) for x in o.ins_],
       String(o.out),
       attrdict(o))
end

"""
    loadgraph(path) -> Graph
"""
function loadgraph(path::AbstractString)
    j = JSON3.read(read(path, String))
    buffers = Dict{String,Buffer}()
    order = String[]
    for o in j.buffers
        b = Buffer(o)
        key = String(get(o, :lookup, b.id))
        buffers[key] = b
        push!(order, key)
    end
    haskey(j, :order) && (order = String.(j.order))
    ops = Op[]
    for o in j.ops
        push!(ops, Op(String(o.id), String(o.aten),
                      String[String(x) for x in o["in"]], String(o.out),
                      attrdict(o)))
    end
    fusion = Vector{String}[]
    if haskey(j, :fusion_groups)
        for grp in j.fusion_groups
            push!(fusion, String[String(x) for x in grp.ops])
        end
    end
    Graph(String(j.name), String[String(s) for s in j.symbols],
          String[String(s) for s in j.inputs], String[String(s) for s in j.outputs],
          buffers, order, ops, fusion)
end

graphdtype(T) = only(k for (k, dtype) in DTYPE_NAMES if dtype === T)
graphattr(T::DataType) = (; mantle_dtype=graphdtype(T))
graphattr(xs::Union{AbstractVector,Tuple}) = map(graphattr, xs)
graphattr(xs::AbstractDict) = Dict(k => graphattr(v) for (k, v) in xs)
graphattr(x::Union{Nothing,AbstractString,Bool,Integer,AbstractFloat}) = x

"""Write a graph after checkpoint-dependent preparation and before device fusion."""
function writepreparedgraph(path, graph::Graph)
    buffers = [begin
        b = graph.buffers[lookup]
        (; lookup, b.id, kind=String(b.kind), b.shape, dtype=graphdtype(b.dtype), b.key,
           b.live, b.of, op=b.viewop, attrs=graphattr(b.attrs))
    end for lookup in sort!(collect(keys(graph.buffers)))]
    ops = [Dict("id"=>o.id, "aten"=>o.aten, "in"=>o.ins, "out"=>o.out,
                "attrs"=>graphattr(o.attrs)) for o in graph.ops]
    open(path, "w") do io
        JSON3.write(io, (; graph.name, graph.symbols, graph.inputs, graph.outputs,
                          buffers, graph.order, ops, fusion_groups=[(; ops) for ops in graph.fusion]))
    end
end

"""
    evalshape(shape, dims) -> NTuple{N,Int}

Resolve a symbolic torch-order shape against `dims = (h=..., w=...)` and return
it **reversed**, i.e. in the `(x, y, c, n)` order the arrays actually use.

The expressions torch.export emits are products, quotients and sums of the base
symbols; they are evaluated here rather than at kernel launch so no kernel ever
divides by a runtime value.
"""
function evalshape(shape, dims)
    out = Int[]
    for s in shape
        push!(out, s isa Integer ? Int(s) : evalexpr(String(s), dims))
    end
    Tuple(reverse(out))
end

# Parsed shape expressions, keyed by their source text.
#
# `Meta.parse` depends only on the string — never on `dims` — yet it ran on every
# shape of every op of every step: 1.03 MB per Kokoro utterance. The graph's
# shape strings are fixed at load, so the parse is done once and the `Expr`
# reused. Process-wide rather than per-graph because the key IS the text: two
# graphs spelling a shape the same way want the same tree.
const SHAPE_EXPRS = Dict{String,Any}()

function evalexpr(e::AbstractString, dims)
    ex = get!(SHAPE_EXPRS, String(e)) do
        Meta.parse(e)
    end
    evalexpr(ex, dims)
end

function evalexpr(ex, dims)
    ex isa Integer && return Int(ex)
    # A float literal, which a shape never has and an ATTRIBUTE does: an
    # upsample's scale factor comes through here as `2.0`.
    ex isa Real && return ex
    ex isa Symbol && return Int(getproperty(dims, ex))
    if ex isa Expr && ex.head === :call
        f = ex.args[1]
        as = [evalexpr(a, dims) for a in ex.args[2:end]]
        f === :+ && return sum(as)
        f === :* && return prod(as)
        f === :- && return length(as) == 1 ? -as[1] : as[1] - sum(as[2:end])
        # torch emits floor division for the downsampling paths
        (f === :/ || f === Symbol("//")) && return as[1] ÷ as[2]
        f === :% && return mod(as[1], as[2])
        # sympy prints these in function form
        f === :Mod && return mod(as[1], as[2])
        f === :Max && return maximum(as)
        f === :Min && return minimum(as)
        (f === :floor || f === :floordiv) && return length(as) == 1 ? as[1] : as[1] ÷ as[2]
        f === :ceiling && return length(as) == 1 ? as[1] : cld(as[1], as[2])
        f === :Pow && return as[1]^as[2]
        # sympy's relations, as a host buffer's value: an export assertion's
        # operand, e.g. `Eq((t - 3)//2 + 1, (t - 1)//2)` from a strided conv.
        f === :Eq && return Int(as[1] == as[2])
        f === :Ne && return Int(as[1] != as[2])
        # sympy's explicit casts and its FLOAT division, which arrive once a
        # spatial axis is symbolic. `interpolate` records its scale as
        # `FloatTrueDiv(ToFloat(2*h), 2.0*ToFloat(2*h))` — algebraically one
        # half, but written in terms of the axis, so it cannot be folded away
        # before the symbol is bound. `/` above is integer division because
        # every SHAPE that uses it is exact; this one is not a shape.
        f === :ToFloat && return Float64(as[1])
        (f === :FloatTrueDiv || f === :IntTrueDiv) && return as[1] / as[2]
        (f === :TruncToInt || f === :ToInt) && return trunc(Int, as[1])
        # `arange(t)` sizes itself as `CeilToInt(IntTrueDiv(t - 1, 1) + 1.0)`.
        f === :CeilToInt && return ceil(Int, as[1])
        f === :FloorToInt && return floor(Int, as[1])
        error("unsupported shape expression: $ex")
    end
    error("unsupported shape expression: $ex")
end
