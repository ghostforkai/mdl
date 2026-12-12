from __future__ import annotations
from dataclasses import dataclass
from typing import Optional
from .types import TensorType, DType, Dim
from .graph import Graph, Value
from . import ops as O


@dataclass
class ShapeError(Exception):
    op_name: str
    message: str

    def __str__(self):
        return f"[{self.op_name}] {self.message}"


# ---------------------------------------------------------------------------
# Symbolic dim unification
# A "binding" maps symbolic names like "B", "S" to concrete ints.
# During inference we accumulate bindings and check for contradictions.
# ---------------------------------------------------------------------------

class Bindings:
    def __init__(self):
        self._map: dict[str, int] = {}

    def resolve(self, dim: Dim) -> Dim:
        if isinstance(dim, int):
            return dim
        return self._map.get(dim, dim)

    def unify(self, a: Dim, b: Dim, op_name: str) -> Dim:
        a, b = self.resolve(a), self.resolve(b)
        if isinstance(a, int) and isinstance(b, int):
            if a != b:
                raise ShapeError(op_name, f"dimension mismatch: {a} != {b}")
            return a
        if isinstance(a, int):
            if isinstance(b, str):
                self._map[b] = a
            return a
        if isinstance(b, int):
            if isinstance(a, str):
                self._map[a] = b
            return b
        # both symbolic — treat as equal (same name or compatible unknowns)
        return a

    def resolve_shape(self, shape: tuple[Dim, ...]) -> tuple[Dim, ...]:
        return tuple(self.resolve(d) for d in shape)


# ---------------------------------------------------------------------------
# Shape inference rules — one function per op type
# Returns the output TensorType(s) given input TensorType(s).
# ---------------------------------------------------------------------------

def _infer_subgraph(parent_op, subgraph, seed_types: dict, bindings: Bindings) -> list[TensorType]:
    """Run shape inference over a subgraph, seeded with parent-scope types.
    Returns a list of TensorTypes for the subgraph's declared outputs."""
    from .graph import Graph
    sub_types = dict(seed_types)
    # seed any values declared in the subgraph that aren't already typed
    for name, value in subgraph.values.items():
        if name not in sub_types:
            sub_types[name] = TensorType(("?",), DType.F32)  # unknown outer ref

    for op in subgraph.ops:
        input_types = [sub_types[inp] for inp in op.inputs if inp in sub_types]
        out_types = _infer(op, input_types, bindings)
        for name, typ in zip(op.outputs, out_types):
            sub_types[name] = typ

    return [sub_types[o] for o in subgraph.outputs if o in sub_types]


def _infer(op, input_types: list[TensorType], bindings: Bindings) -> list[TensorType]:
    t = type(op).__name__

    def inputs_check(n: int):
        if len(input_types) != n:
            raise ShapeError(op.name, f"expected {n} inputs, got {len(input_types)}")

    # --- Embedding ---
    if t == "Embedding":
        inputs_check(1)
        ids = input_types[0]  # [B, S] int
        return [TensorType((*ids.shape, op.embedding_dim), DType.F32)]

    # --- Linear ---
    if t == "Linear":
        inputs_check(1)
        x = input_types[0]
        if isinstance(x.shape[-1], int) and x.shape[-1] != op.in_features:
            raise ShapeError(op.name, f"in_features mismatch: tensor last dim {x.shape[-1]} != {op.in_features}")
        return [TensorType((*x.shape[:-1], op.out_features), x.dtype)]

    # --- LayerNorm / RMSNorm ---
    if t in ("LayerNorm", "RMSNorm"):
        inputs_check(1)
        x = input_types[0]
        last = bindings.resolve(x.shape[-1])
        if isinstance(last, int) and last != op.normalized_dim:
            raise ShapeError(op.name, f"normalized_dim mismatch: tensor {last} != {op.normalized_dim}")
        return [x]

    # --- Dropout ---
    if t == "Dropout":
        inputs_check(1)
        return [input_types[0]]

    # --- Add / Mul ---
    if t in ("Add", "Mul"):
        # numpy-style broadcasting; a symbolic dim only matches itself or 1
        inputs_check(2)
        a, b = input_types
        if a.shape == b.shape:
            return [a]
        n = max(len(a.shape), len(b.shape))
        pa = (1,) * (n - len(a.shape)) + tuple(a.shape)
        pb = (1,) * (n - len(b.shape)) + tuple(b.shape)
        out = []
        for da, db in zip(pa, pb):
            ra, rb = bindings.resolve(da), bindings.resolve(db)
            if ra == rb or rb == 1:
                out.append(da)
            elif ra == 1:
                out.append(db)
            else:
                raise ShapeError(op.name, f"shape mismatch: {a.shape} vs {b.shape}")
        return [TensorType(tuple(out), a.dtype)]

    # --- SparseMoE ---
    if t == "SparseMoE":
        inputs_check(1)
        x = input_types[0]
        h = bindings.resolve(x.shape[-1])
        if isinstance(h, int) and h != op.hidden_size:
            raise ShapeError(op.name, f"hidden_size mismatch: tensor {h} != {op.hidden_size}")
        if not 0 < op.top_k <= op.num_experts:
            raise ShapeError(op.name, f"top_k {op.top_k} must be in 1..num_experts ({op.num_experts})")
        return [x, TensorType((*x.shape[:-1], op.num_experts), DType.F32)]

    # --- LoadBalancingLoss ---
    if t == "LoadBalancingLoss":
        logits = input_types[:-1] if op.masked else input_types
        if not logits:
            raise ShapeError(op.name, "needs the router logits of at least one layer")
        for x in logits:
            e = bindings.resolve(x.shape[-1])
            if isinstance(e, int) and e != op.num_experts:
                raise ShapeError(op.name, f"router logits have {e} experts, expected {op.num_experts}")
        if op.masked and len(input_types[-1].shape) != 2:
            raise ShapeError(op.name, f"attention_mask must be [B, S], got {input_types[-1].shape}")
        return [TensorType((), DType.F32)]

    # --- PaddingMask / MaskPadding ---
    if t == "PaddingMask":
        inputs_check(1)
        m = input_types[0]
        if len(m.shape) != 2:
            raise ShapeError(op.name, f"attention_mask must be [B, S], got {m.shape}")
        return [TensorType((m.shape[0], 1, 1, m.shape[1]), DType.BOOL)]

    if t == "MaskPadding":
        inputs_check(2)
        x, m = input_types
        if len(m.shape) != 2 or tuple(x.shape[:2]) != tuple(m.shape):
            raise ShapeError(op.name, f"attention_mask {m.shape} doesn't match the leading dims of {x.shape}")
        return [x]

    # --- Vision / multimodal ---
    if t == "PatchEmbed":
        inputs_check(1)
        x = input_types[0]
        p = bindings.resolve(x.shape[-1])
        if isinstance(p, int) and p != op.patch_dim:
            raise ShapeError(op.name, f"patch size mismatch: tensor {p} != {op.patch_dim}")
        return [TensorType((*x.shape[:-1], op.embed_dim), x.dtype)]

    if t == "WeightedEmbedding":
        inputs_check(2)
        idx, w = input_types
        if len(idx.shape) != 2 or len(w.shape) != 2:
            raise ShapeError(op.name, f"indices and weights must be [K, N], got {idx.shape} and {w.shape}")
        for a, b_ in zip(idx.shape, w.shape):
            bindings.unify(a, b_, op.name)
        return [TensorType((idx.shape[1], op.embedding_dim), w.dtype)]

    if t == "SegmentMask":
        inputs_check(1)
        seg = input_types[0]
        if len(seg.shape) != 1:
            raise ShapeError(op.name, f"segment_ids must be [N], got {seg.shape}")
        n = seg.shape[0]
        return [TensorType((1, 1, n, n), DType.BOOL)]

    if t == "ScatterEmbeddings":
        inputs_check(3)
        x, ids, feats = input_types
        if tuple(x.shape[:2]) != tuple(ids.shape):
            raise ShapeError(op.name, f"input_ids {ids.shape} doesn't match the leading dims of {x.shape}")
        if len(feats.shape) != 2:
            raise ShapeError(op.name, f"features must be [M, hidden], got {feats.shape}")
        bindings.unify(x.shape[-1], feats.shape[-1], op.name)
        return [x]

    if t == "MRoPEEmbedding":
        inputs_check(1)
        pos = input_types[0]
        if len(pos.shape) != 3 or bindings.unify(pos.shape[0], 3, op.name) != 3:
            raise ShapeError(op.name, f"position_ids must be [3, B, S], got {pos.shape}")
        if sum(op.mrope_section) != op.head_dim // 2:
            raise ShapeError(op.name, f"mrope_section {op.mrope_section} must sum to head_dim/2 = {op.head_dim // 2}")
        table = TensorType((pos.shape[1], pos.shape[2], op.head_dim), DType.F32)
        return [table, table]

    if t == "VisionRoPEEmbedding":
        inputs_check(1)
        pos = input_types[0]
        if len(pos.shape) != 2 or bindings.unify(pos.shape[1], 2, op.name) != 2:
            raise ShapeError(op.name, f"position_ids must be [N, 2], got {pos.shape}")
        if op.head_dim % 4:
            raise ShapeError(op.name, f"head_dim {op.head_dim} must be a multiple of 4")
        table = TensorType((1, pos.shape[0], op.head_dim), DType.F32)
        return [table, table]

    # --- GELU / SiLU / Softmax / Sigmoid / L2Norm ---
    if t in ("GELU", "SiLU", "Softmax", "Sigmoid", "L2Norm"):
        inputs_check(1)
        return [input_types[0]]

    # --- Split ---
    if t == "Split":
        inputs_check(1)
        x = input_types[0]
        dim = op.dim if op.dim >= 0 else len(x.shape) + op.dim
        d = bindings.resolve(x.shape[dim])
        if isinstance(d, int) and d != sum(op.sizes):
            raise ShapeError(op.name, f"split sizes {op.sizes} sum to {sum(op.sizes)}, dim {dim} has {d}")
        return [TensorType((*x.shape[:dim], n, *x.shape[dim + 1:]), x.dtype) for n in op.sizes]

    # --- CausalConv1d ---
    if t == "CausalConv1d":
        inputs_check(1)
        x = input_types[0]
        c = bindings.resolve(x.shape[-1])
        if isinstance(c, int) and c != op.channels:
            raise ShapeError(op.name, f"channels mismatch: tensor {c} != {op.channels}")
        return [x]

    # --- DeltaGates ---
    if t == "DeltaGates":
        inputs_check(2)
        a, b = input_types
        for name, x in (("a", a), ("b", b)):
            h = bindings.resolve(x.shape[-1])
            if isinstance(h, int) and h != op.num_heads:
                raise ShapeError(op.name, f"{name} last dim {h} != num_heads {op.num_heads}")
        return [TensorType(a.shape, DType.F32), b]

    # --- GatedDeltaRule ---
    if t == "GatedDeltaRule":
        inputs_check(5)
        q, k, v, g, beta = input_types
        if op.num_k_heads <= 0 or op.num_v_heads % op.num_k_heads:
            raise ShapeError(op.name, f"num_v_heads {op.num_v_heads} must be a multiple of num_k_heads {op.num_k_heads}")
        for name, x, heads, dim in (("q", q, op.num_k_heads, op.k_head_dim),
                                    ("k", k, op.num_k_heads, op.k_head_dim),
                                    ("v", v, op.num_v_heads, op.v_head_dim)):
            if len(x.shape) != 4:
                raise ShapeError(op.name, f"{name} must be [B, S, heads, dim], got rank {len(x.shape)}")
            got = tuple(bindings.resolve(d) for d in x.shape[2:])
            if all(isinstance(d, int) for d in got) and got != (heads, dim):
                raise ShapeError(op.name, f"{name} heads/dim {got} != {(heads, dim)}")
        return [TensorType((*v.shape[:2], op.num_v_heads, op.v_head_dim), v.dtype)]

    # --- GatedRMSNorm ---
    if t == "GatedRMSNorm":
        inputs_check(2)
        x, z = input_types
        last = bindings.resolve(x.shape[-1])
        if isinstance(last, int) and last != op.normalized_dim:
            raise ShapeError(op.name, f"normalized_dim mismatch: tensor {last} != {op.normalized_dim}")
        if x.shape != z.shape:
            raise ShapeError(op.name, f"x and z shapes differ: {x.shape} vs {z.shape}")
        return [x]

    # --- Reshape ---
    if t == "Reshape":
        inputs_check(1)
        x = input_types[0]
        if sum(1 for d in op.shape if d == -1) > 1:
            raise ShapeError(op.name, f"at most one -1 allowed in {op.shape}")
        if -1 not in op.shape:
            return [TensorType(op.shape, x.dtype)]
        # name the inferred dim: exact when the input's symbolic part is a single dim
        dims = [bindings.resolve(d) for d in x.shape]
        syms = [d for d in dims if not isinstance(d, int)]
        known_in = 1
        for d in dims:
            if isinstance(d, int):
                known_in *= d
        known_out = 1
        for d in op.shape:
            if isinstance(d, int) and d != -1:
                known_out *= d
        if not syms:
            if known_in % known_out:
                raise ShapeError(op.name, f"cannot reshape {x.shape} to {op.shape}")
            inferred: Dim = known_in // known_out
        elif len(syms) == 1 and known_in == known_out:
            inferred = syms[0]
        elif len(syms) == 1 and known_in % known_out == 0:
            inferred = f"{syms[0]}*{known_in // known_out}"
        elif len(syms) == 1 and known_out % known_in == 0:
            inferred = f"{syms[0]}/{known_out // known_in}"
        else:
            inferred = f"{op.name}_dim"
        return [TensorType(tuple(inferred if d == -1 else d for d in op.shape), x.dtype)]

    # --- Transpose ---
    if t == "Transpose":
        inputs_check(1)
        x = input_types[0]
        shape = list(x.shape)
        shape[op.dim0], shape[op.dim1] = shape[op.dim1], shape[op.dim0]
        return [TensorType(tuple(shape), x.dtype)]

    # --- Chunk ---
    if t == "Chunk":
        inputs_check(1)
        x = input_types[0]
        dim = op.dim if op.dim >= 0 else len(x.shape) + op.dim
        d = x.shape[dim]
        if isinstance(d, int):
            if d % op.chunks != 0:
                raise ShapeError(op.name, f"dim {d} not divisible by chunks {op.chunks}")
            chunk_size = d // op.chunks
        else:
            chunk_size = f"{d}_chunk"
        out_shape = (*x.shape[:dim], chunk_size, *x.shape[dim+1:])
        return [TensorType(out_shape, x.dtype)] * op.chunks

    # --- Unbind ---
    if t == "Unbind":
        inputs_check(1)
        x = input_types[0]
        dim = op.dim if op.dim >= 0 else len(x.shape) + op.dim
        out_shape = (*x.shape[:dim], *x.shape[dim+1:])
        count = len(op.outputs)
        return [TensorType(out_shape, x.dtype)] * count

    # --- CLSPool ---
    if t == "CLSPool":
        inputs_check(1)
        x = input_types[0]   # [B, S, H]
        return [TensorType((x.shape[0], x.shape[2]), x.dtype)]

    # --- MaskedMean ---
    if t == "MaskedMean":
        inputs_check(2)
        x = input_types[0]   # [B, S, H]
        return [TensorType((x.shape[0], x.shape[2]), x.dtype)]

    # --- Gather ---
    if t == "Gather":
        inputs_check(2)
        x, idx = input_types
        return [TensorType((idx.shape[0], *x.shape[1:]), x.dtype)]

    # --- QKVProject ---
    if t == "QKVProject":
        inputs_check(1)
        x = input_types[0]   # [B, S, hidden] → each of Q,K,V is [B, S, H, D]
        head_shape = (*x.shape[:-1], op.num_heads, op.head_dim)
        qkv_type = TensorType(head_shape, x.dtype)
        return [qkv_type, qkv_type, qkv_type]

    # --- RoPEEmbedding ---
    if t == "RoPEEmbedding":
        # inputs: [hidden, position_ids] — we only need position_ids shape for seq_len
        # outputs: cos [S, head_dim], sin [S, head_dim]
        pos = input_types[1]   # [B, S] or [S]
        seq_dim = pos.shape[-1]
        rope_type = TensorType((seq_dim, op.head_dim), DType.F32)
        return [rope_type, rope_type]

    # --- ApplyRoPE ---
    if t == "ApplyRoPE":
        inputs_check(4)
        q, k = input_types[0], input_types[1]
        return [q, k]

    # --- SeparateQKVProject ---
    if t == "SeparateQKVProject":
        inputs_check(1)
        x = input_types[0]   # [B, S, hidden]
        q_shape  = (*x.shape[:-1], op.num_heads,    op.head_dim)
        kv_shape = (*x.shape[:-1], op.num_kv_heads, op.head_dim)
        return [TensorType(q_shape, x.dtype), TensorType(kv_shape, x.dtype), TensorType(kv_shape, x.dtype)]

    # --- GQAAttention ---
    if t == "GQAAttention":
        # q: [B, num_heads, S, D]  output: [B, S, num_heads*D]
        q = input_types[0]
        batch, h, s, d = q.shape
        if isinstance(h, int) and isinstance(d, int):
            out_shape = (batch, s, h * d)
        else:
            out_shape = (batch, s, "hidden")
        return [TensorType(out_shape, q.dtype)]

    # --- CausalMask ---
    if t == "CausalMask":
        inputs_check(1)
        x = input_types[0]   # [B, S, hidden]
        b, s = x.shape[0], x.shape[1]
        return [TensorType((b, 1, s, s), DType.F32)]

    # --- FullAttention / SlidingWindowAttention ---
    if t in ("FullAttention", "SlidingWindowAttention"):
        # inputs: q [B, H, S, D], k [B, H, S, D], v [B, H, S, D], mask
        # output: [B, S, H*D] — attention reshapes heads back into hidden dim
        q = input_types[0]
        batch, h, s, d = q.shape
        if isinstance(h, int) and isinstance(d, int):
            out_shape = (batch, s, h * d)
        else:
            out_shape = (batch, s, "hidden")
        return [TensorType(out_shape, q.dtype)]

    # --- GLULinear ---
    if t == "GLULinear":
        inputs_check(1)
        x = input_types[0]
        return [TensorType((*x.shape[:-1], op.out_features), x.dtype)]

    # --- If ---
    if t == "If":
        # inputs[0] = condition, inputs[1:] = captured outer values
        # recurse into both branches with parent types available
        # both branches must produce the same number of outputs
        branch_input_types = {
            name: typ
            for name, typ in zip(op.inputs[1:], input_types[1:])
        }
        # merge parent types so branches can reference any parent value
        true_types  = {**{n: input_types[i] for i, n in enumerate(op.inputs)},
                       **branch_input_types}
        false_types = dict(true_types)

        true_out  = _infer_subgraph(op, op.true_branch,  true_types,  bindings)
        false_out = _infer_subgraph(op, op.false_branch, false_types, bindings)

        if len(true_out) != len(false_out):
            raise ShapeError(op.name,
                f"true branch produces {len(true_out)} outputs, "
                f"false branch produces {len(false_out)}")
        # use true branch output types (both should match)
        return true_out

    # --- ForLoop ---
    if t == "ForLoop":
        # loop-carried vars keep their types; scan outputs are stacked over iters
        carried_types = input_types[3:]   # inputs[0:3] = start/stop/step
        scan_types = []
        if op.scan_outputs:
            # infer body to get scan output types
            body_input_types = {
                op.body.inputs[0]: TensorType((), DType.I64),  # iter index
                **{n: t for n, t in zip(op.loop_carried, carried_types)}
            }
            body_out = _infer_subgraph(op, op.body, body_input_types, bindings)
            # body outputs: [*loop_carried_updated, *scan_outputs]
            scan_types = [
                TensorType(("N", *bt.shape), bt.dtype)
                for bt in body_out[len(op.loop_carried):]
            ]
        return list(carried_types) + scan_types

    # --- WhileLoop ---
    if t == "WhileLoop":
        # loop-carried vars keep their input types
        return list(input_types[1:])   # inputs[0] = initial condition

    # --- Loss ops ---
    if t in ("CrossEntropyLoss", "MSELoss", "BCEWithLogitsLoss"):
        return [TensorType((), DType.F32)]  # scalar

    raise ShapeError(op.name, f"no shape inference rule for op type '{t}'")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def infer_shapes(graph: Graph, input_shapes: dict[str, TensorType]) -> dict[str, TensorType]:
    """
    Walk the graph and infer a TensorType for every value.

    Args:
        graph:        the IR graph
        input_shapes: shapes for the graph's named inputs, e.g.
                      {"input_ids": TensorType(("B","S"), DType.I64),
                       "position_ids": TensorType(("B","S"), DType.I64)}

    Returns:
        dict mapping every value name → TensorType

    Raises:
        ShapeError on the first mismatch found.
    """
    bindings = Bindings()
    types: dict[str, TensorType] = {}

    # seed with provided input shapes
    for name, t in input_shapes.items():
        types[name] = t

    # also seed mask values with a symbolic type so ops that use them don't fail
    for name, value in graph.values.items():
        if name not in types:
            types[name] = TensorType(("B", "S", "S"), DType.F32)  # mask default

    for op in graph.ops:
        # gather input types
        input_types = []
        for inp in op.inputs:
            if inp not in types:
                raise ShapeError(op.name, f"input '{inp}' has no known type — "
                                          f"did you forget to provide it in input_shapes?")
            input_types.append(types[inp])

        # infer output types
        out_types = _infer(op, input_types, bindings)

        if len(out_types) != len(op.outputs):
            raise ShapeError(op.name,
                f"inference returned {len(out_types)} types for {len(op.outputs)} outputs")

        for name, typ in zip(op.outputs, out_types):
            types[name] = typ

    # resolve all symbolic dims that were bound
    resolved = {}
    for name, typ in types.items():
        resolved[name] = TensorType(bindings.resolve_shape(typ.shape), typ.dtype)

    return resolved
