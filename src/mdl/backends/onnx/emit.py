"""Top level of the ONNX backend: emit, save, load_weights."""
from __future__ import annotations

from typing import Optional

import numpy as np
import onnx
from onnx import helper, numpy_helper

from ...ir.graph import Graph
from ...ir.types import TensorType
from .context import Ctx, _tp
from .registry import lower_op

# Opset 27 is the first with LinearAttention (Gated DeltaNet); 23 added the
# standard RotaryEmbedding and Attention ops.
OPSET = 27


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

# protobuf refuses to serialise a message of 2 GiB or more
_PROTOBUF_LIMIT = 2**31 - 1


def initializer_bytes(proto: onnx.ModelProto) -> int:
    """Total size of the model's initializers held inside the proto."""
    return sum(len(t.raw_data) for t in proto.graph.initializer)


def save(proto: onnx.ModelProto, path, *, external_data: Optional[bool] = None) -> list[str]:
    """Save a model; returns the paths written.

    Weights go to a single sidecar file `<name>.data` next to the model when
    external_data is True, or by default when they would push the model past
    protobuf's 2 GiB limit. Such a model must then be loaded by path, e.g.
    `onnxruntime.InferenceSession(str(path))` or `onnx.checker.check_model(str(path))`,
    with the data file beside it.

    Saving with external data moves the tensors out of `proto`: emit again
    rather than reuse it.
    """
    from pathlib import Path
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if external_data is None:
        external_data = initializer_bytes(proto) > _PROTOBUF_LIMIT - 64 * 2**20
    if not external_data:
        onnx.save_model(proto, str(path))
        return [str(path)]
    data = path.with_name(path.name + ".data")
    if data.exists():
        data.unlink()   # onnx appends to an existing data file
    onnx.save_model(proto, str(path), save_as_external_data=True, all_tensors_to_one_file=True,
                    location=data.name, size_threshold=1024)
    return [str(path), str(data)]


def load_weights(proto: onnx.ModelProto, weights: dict, *, strict: bool = True) -> int:
    """Copy parameters into the model's initializers, in place. Returns how many were set.

    ONNX initializers are named exactly like the parameters of the PyTorch
    module the same graph compiles to (`{op_name}.weight`, …), so a PyTorch
    `state_dict()` from `mdl.runtime.compile(graph)` can be passed directly.
    Values may be torch tensors or numpy arrays.

    With strict=True, every weight given must match an initializer of the same shape.
    """
    by_name = {init.name: init for init in proto.graph.initializer}
    problems, loaded = [], 0
    for name, value in weights.items():
        arr = value.detach().float().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)
        init = by_name.get(name)
        if init is None:
            problems.append(f"no initializer named '{name}'")
            continue
        expected = tuple(init.dims)
        if arr.shape != expected:
            problems.append(f"'{name}': shape {arr.shape} != initializer shape {expected}")
            continue
        init.CopyFrom(numpy_helper.from_array(arr.astype(np.float32), name=name))
        loaded += 1
    if strict and problems:
        raise ValueError("load_weights:\n  " + "\n  ".join(problems))
    return loaded


def emit(
    graph: Graph,
    input_shapes: dict[str, TensorType],
    *,
    opset: int = OPSET,
) -> onnx.ModelProto:
    """
    Lower an mdl IR graph to an ONNX ModelProto.

    Args:
        graph:        the IR graph to export
        input_shapes: concrete or symbolic TensorTypes for each graph input,
                      e.g. {"input_ids": TensorType((1, 16), DType.I64), ...}
        opset:        ONNX opset version (default OPSET)

    Returns:
        onnx.ModelProto — save with onnx.save(proto, path)
    """
    from ...ir.shape import infer_shapes
    shapes = infer_shapes(graph, input_shapes)

    ctx = Ctx(shapes)

    # Pre-scan: find ApplyRoPE outputs that feed directly into GQAAttention.
    # Those get the fused do_rotary=1 treatment; all others emit primitive nodes.
    producers = {out: op for op in graph.ops for out in op.outputs}
    ctx.causal_masks = {out for op in graph.ops if type(op).__name__ == "CausalMask" for out in op.outputs}
    for op in graph.ops:
        if type(op).__name__ != "GQAAttention":
            continue
        rope = producers.get(op.inputs[0])
        table_rope = (type(rope).__name__ == "ApplyRoPE" and type(producers.get(rope.inputs[2])).__name__
                      in ("MRoPEEmbedding", "VisionRoPEEmbedding"))
        if op.inputs[3] not in ctx.causal_masks or table_rope:
            # contrib GroupQueryAttention takes no arbitrary mask, nor per-token rotary
            # tables: standard Attention does
            ctx.std_attention.add(op.name)
            if type(rope).__name__ == "ApplyRoPE":
                ctx.std_rope_outputs.update(rope.outputs)
            continue
        if type(rope).__name__ == "ApplyRoPE":
            rope_dim = producers[rope.inputs[2]].head_dim   # the RoPEEmbedding's rotated width
            # contrib GroupQueryAttention rotates all of each head, or a prefix whose
            # half-width is a multiple of 8
            if rope_dim != op.head_dim and (rope_dim > op.head_dim or (rope_dim // 2) % 8):
                ctx.std_attention.add(op.name)
                ctx.std_rope_outputs.update(rope.outputs)
                continue
        # GQA inputs are [q, k, v, mask] — q and k come from ApplyRoPE outputs
        for inp in op.inputs[:2]:
            ctx.gqa_rope_outputs.add(inp)

    # Lower every op
    for op in graph.ops:
        lower_op(op, ctx)

    # Dead node elimination: remove any node whose outputs are never consumed.
    # This cleans up Identity stubs from RoPEEmbedding and unused Transpose nodes
    # that exist only so pre_transpose lookups work but are never referenced in
    # the actual ONNX data flow.
    def _eliminate_dead_nodes(nodes: list, graph_output_names: set) -> list:
        # Build set of all consumed input names
        consumed: set[str] = set(graph_output_names)
        for n in nodes:
            for inp in n.input:
                if inp:
                    consumed.add(inp)
        # Keep nodes that produce at least one consumed output
        live = [n for n in nodes if any(o in consumed for o in n.output if o)]
        # Repeat until stable (handles chains of dead nodes)
        if len(live) < len(nodes):
            return _eliminate_dead_nodes(live, graph_output_names)
        return live

    graph_output_names = set(graph.outputs)
    ctx.nodes = _eliminate_dead_nodes(ctx.nodes, graph_output_names)

    def _onnx_dim(d) -> str | int:
        # Keep symbolic dims as strings (dynamic), concrete ints stay concrete
        return d if isinstance(d, int) else str(d)

    # Build graph inputs
    graph_inputs = []
    for name in graph.inputs:
        t  = shapes[name]
        vi = helper.make_tensor_value_info(name, _tp(t.dtype),
                                           [_onnx_dim(d) for d in t.shape])
        graph_inputs.append(vi)

    # Build graph outputs
    graph_outputs = []
    for name in graph.outputs:
        t  = shapes[name]
        vi = helper.make_tensor_value_info(name, _tp(t.dtype),
                                           [_onnx_dim(d) for d in t.shape])
        graph_outputs.append(vi)

    onnx_graph = helper.make_graph(
        ctx.nodes,
        graph.name,
        graph_inputs,
        graph_outputs,
        initializer=ctx.inits,
    )

    model = helper.make_model(
        onnx_graph,
        opset_imports=[
            helper.make_opsetid("", opset),
            helper.make_opsetid("com.microsoft", 1),
        ],
    )
    return model
