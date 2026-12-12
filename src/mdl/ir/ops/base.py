"""The Op base class and shape inference over subgraphs."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from ..types import Bindings, DType, ShapeError, TensorType

if TYPE_CHECKING:
    from ..graph import Graph


@dataclass
class Op:
    """Base class for all IR ops. Every op has named inputs (value refs) and produces named outputs.

    Subclasses define their attributes as dataclass fields and their shape rule as
    `infer`: the output TensorTypes from the input TensorTypes.
    """
    name: str                          # unique name within the graph, e.g. "attn_0"
    inputs: list[str] = field(default_factory=list)   # names of input values
    outputs: list[str] = field(default_factory=list)  # names of output values

    def op_type(self) -> str:
        return self.__class__.__name__

    def infer(self, input_types: list[TensorType], bindings: Bindings) -> list[TensorType]:
        raise ShapeError(self.name, f"no shape inference rule for op type '{self.op_type()}'")

    def _check_inputs(self, input_types: list[TensorType], n: int) -> None:
        if len(input_types) != n:
            raise ShapeError(self.name, f"expected {n} inputs, got {len(input_types)}")


def infer_subgraph(subgraph: Graph, seed_types: dict, bindings: Bindings) -> list[TensorType]:
    """Run shape inference over a subgraph, seeded with parent-scope types.
    Returns a list of TensorTypes for the subgraph's declared outputs."""
    sub_types = dict(seed_types)
    # seed any values declared in the subgraph that aren't already typed
    for name in subgraph.values:
        if name not in sub_types:
            sub_types[name] = TensorType(("?",), DType.F32)  # unknown outer ref

    for op in subgraph.ops:
        input_types = [sub_types[inp] for inp in op.inputs if inp in sub_types]
        out_types = op.infer(input_types, bindings)
        for name, typ in zip(op.outputs, out_types):
            sub_types[name] = typ

    return [sub_types[o] for o in subgraph.outputs if o in sub_types]
