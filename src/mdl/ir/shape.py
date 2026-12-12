"""Shape inference: walks a graph, asking each op for its output types (`Op.infer`)."""
from __future__ import annotations

from .graph import Graph
from .types import Bindings, DType, ShapeError, TensorType

__all__ = ["infer_shapes", "ShapeError", "Bindings"]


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
        out_types = op.infer(input_types, bindings)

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
