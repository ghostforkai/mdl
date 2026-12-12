"""Control flow: ops holding subgraphs. Shape inference and emitters recurse into them."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from ..types import Bindings, DType, ShapeError, TensorType
from .base import Op, infer_subgraph

if TYPE_CHECKING:
    from ..graph import Graph


@dataclass
class If(Op):
    """
    Conditional branch.

    inputs[0]  : condition (scalar bool tensor)
    inputs[1:] : any values from the parent scope that either branch captures

    true_branch / false_branch : sub-Graphs that may reference parent-scope
        values by name (outer scope capture).  Both branches must define
        exactly the same output names, which become this op's outputs.

    Shape inference / emitters recurse into the subgraphs.
    """
    true_branch: "Graph" = field(default=None)
    false_branch: "Graph" = field(default=None)

    def infer(self, input_types: list[TensorType], bindings: Bindings) -> list[TensorType]:
        # inputs[0] = condition, inputs[1:] = captured outer values
        # recurse into both branches with parent types available
        # both branches must produce the same number of outputs
        branch_input_types = {
            name: typ
            for name, typ in zip(self.inputs[1:], input_types[1:])
        }
        # merge parent types so branches can reference any parent value
        true_types  = {**{n: input_types[i] for i, n in enumerate(self.inputs)},
                       **branch_input_types}
        false_types = dict(true_types)

        true_out  = infer_subgraph( self.true_branch,  true_types,  bindings)
        false_out = infer_subgraph( self.false_branch, false_types, bindings)

        if len(true_out) != len(false_out):
            raise ShapeError(self.name,
                f"true branch produces {len(true_out)} outputs, "
                f"false branch produces {len(false_out)}")
        # use true branch output types (both should match)
        return true_out


@dataclass
class ForLoop(Op):
    """
    Counted for-loop:  for i in range(start, stop, step)

    inputs[0]       : start  (scalar i64)
    inputs[1]       : stop   (scalar i64)
    inputs[2]       : step   (scalar i64)
    inputs[3:]      : initial values of loop-carried variables

    body            : sub-Graph with inputs
                        [iter_index, *loop_carried_vars]
                      and outputs
                        [*loop_carried_vars_updated, *scan_outputs]

    loop_carried    : names of the loop-carried variables (len == len(inputs)-3)
    scan_outputs    : names of per-iteration outputs that get stacked (may be [])

    This op's outputs = [*loop_carried_vars_final, *scan_outputs_stacked]
    """
    body: "Graph" = field(default=None)
    loop_carried: list[str] = field(default_factory=list)
    scan_outputs: list[str] = field(default_factory=list)

    def infer(self, input_types: list[TensorType], bindings: Bindings) -> list[TensorType]:
        # loop-carried vars keep their types; scan outputs are stacked over iters
        carried_types = input_types[3:]   # inputs[0:3] = start/stop/step
        scan_types = []
        if self.scan_outputs:
            # infer body to get scan output types
            body_input_types = {
                self.body.inputs[0]: TensorType((), DType.I64),  # iter index
                **{n: t for n, t in zip(self.loop_carried, carried_types)}
            }
            body_out = infer_subgraph( self.body, body_input_types, bindings)
            # body outputs: [*loop_carried_updated, *scan_outputs]
            scan_types = [
                TensorType(("N", *bt.shape), bt.dtype)
                for bt in body_out[len(self.loop_carried):]
            ]
        return list(carried_types) + scan_types


@dataclass
class WhileLoop(Op):
    """
    Condition-driven while-loop:  while cond_fn(state): state = body_fn(state)

    inputs[0]  : initial condition (scalar bool tensor)
    inputs[1:] : initial values of loop-carried variables

    cond_graph  : sub-Graph that receives [*loop_carried_vars] and outputs
                  a single bool scalar — re-evaluated each iteration BEFORE body
    body        : sub-Graph with inputs  [*loop_carried_vars]
                             and outputs [*loop_carried_vars_updated]

    loop_carried : names of the loop-carried variables

    This op's outputs = [*loop_carried_vars_final]
    """
    cond_graph: "Graph" = field(default=None)
    body: "Graph" = field(default=None)
    loop_carried: list[str] = field(default_factory=list)

    def infer(self, input_types: list[TensorType], bindings: Bindings) -> list[TensorType]:
        # loop-carried vars keep their input types
        return list(input_types[1:])   # inputs[0] = initial condition
