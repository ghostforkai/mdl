"""Top level of the PyTorch backend: a graph → the source of an nn.Module."""
from __future__ import annotations

import ast
import textwrap
from typing import Optional

from ...ir import ops as O
from ...ir.graph import Graph
from ._ast import _assign, _attr, _call, _name
from .registry import HELPERS, forward_stmts, init_stmts


def _causal_mask_values(graph: Graph) -> set[str]:
    """Names of values produced by CausalMask ops, including inside control-flow subgraphs."""
    found: set[str] = set()
    for op in graph.ops:
        if type(op).__name__ == "CausalMask":
            found.update(op.outputs)
        for attr in ("true_branch", "false_branch", "body", "cond_graph"):
            sub = getattr(op, attr, None)
            if isinstance(sub, Graph):
                found |= _causal_mask_values(sub)
    return found


def _op_types(graph: Graph) -> set[str]:
    found = set()
    for op in graph.ops:
        found.add(type(op).__name__)
        if type(op).__name__ == "RMSNorm" and getattr(op, "unit_offset", False):
            found.add("RMSNormUnitOffset")
        for attr in ("true_branch", "false_branch", "body", "cond_graph"):
            sub = getattr(op, attr, None)
            if isinstance(sub, Graph):
                found |= _op_types(sub)
    return found


def emit(graph: Graph, *, class_name: Optional[str] = None) -> str:
    """
    Emit a self-contained Python source file containing an nn.Module.

    Args:
        graph:      the IR graph to compile
        class_name: name for the generated class (defaults to graph.name)

    Returns:
        Python source as a string
    """
    class_name = class_name or graph.name.replace("-", "_").replace(" ", "_")

    # --- __init__ body ---
    init_body: list[ast.stmt] = [
        ast.Expr(value=_call(_attr("super()", "__init__"))),
    ]
    def _collect_init_stmts(ops):
        stmts = []
        for op in ops:
            stmts.extend(init_stmts(op))
            # recurse into subgraph ops for control flow
            if isinstance(op, O.If):
                stmts.extend(_collect_init_stmts([*op.true_branch.ops, *op.false_branch.ops]))
            if isinstance(op, (O.ForLoop, O.WhileLoop)):
                stmts.extend(_collect_init_stmts(op.body.ops))
        return stmts

    init_body.extend(_collect_init_stmts(graph.ops))

    # --- forward body ---
    fwd_args = [ast.arg(arg="self")] + [
        ast.arg(arg=inp) for inp in graph.inputs
    ]
    # local aliases for F functions used in forward
    fwd_body: list[ast.stmt] = [
        _assign(["F_gelu"],    _attr("F", "gelu")),
        _assign(["F_silu"],    _attr("F", "silu")),
        _assign(["F_softmax"], _attr("F", "softmax")),
        _assign(["torch_gather"], _attr("torch", "gather")),
    ]
    fwd_body.extend(forward_stmts(graph, {"causal_masks": _causal_mask_values(graph)}))
    # return statement
    if graph.outputs:
        if len(graph.outputs) == 1:
            ret_val: ast.expr = _name(graph.outputs[0])
        else:
            ret_val = ast.Tuple(
                elts=[_name(o) for o in graph.outputs], ctx=ast.Load()
            )
        fwd_body.append(ast.Return(value=ret_val))

    # --- class definition ---
    cls = ast.ClassDef(
        name=class_name,
        bases=[_attr("nn", "Module")],
        keywords=[],
        body=[
            ast.FunctionDef(
                name="__init__",
                args=ast.arguments(
                    posonlyargs=[], args=[ast.arg(arg="self")],
                    vararg=None, kwonlyargs=[], kw_defaults=[],
                    kwarg=None, defaults=[],
                ),
                body=init_body,
                decorator_list=[],
                returns=None,
            ),
            ast.FunctionDef(
                name="forward",
                args=ast.arguments(
                    posonlyargs=[], args=fwd_args,
                    vararg=None, kwonlyargs=[], kw_defaults=[],
                    kwarg=None, defaults=[],
                ),
                body=fwd_body,
                decorator_list=[],
                returns=None,
            ),
        ],
        decorator_list=[],
    )

    module = ast.Module(
        body=[cls],
        type_ignores=[],
    )
    ast.fix_missing_locations(module)

    imports = textwrap.dedent("""\
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
    """)

    types = _op_types(graph)
    helpers = [source for source, needs in HELPERS if not needs or needs & types]
    return imports + "\n\n" + "\n\n\n".join(helpers) + "\n\n\n" + ast.unparse(module) + "\n"
