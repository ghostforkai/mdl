"""PyTorch lowering of control flow: Python if / for / while over the subgraphs' statements."""
from __future__ import annotations

import ast

from ._ast import _assign, _call, _name
from .registry import forward, forward_stmts


@forward("If")
def _if(op, ctx: dict):
    true_stmts  = forward_stmts(op.true_branch, ctx)
    false_stmts = forward_stmts(op.false_branch, ctx)
    # remap branch output names to parent output names
    for branch_stmts, branch in [(true_stmts, op.true_branch), (false_stmts, op.false_branch)]:
        if branch.outputs:
            last = branch_stmts[-1]
            if isinstance(last, ast.Assign):
                last.targets = [ast.Tuple(
                    elts=[ast.Name(id=o, ctx=ast.Store()) for o in op.outputs],
                    ctx=ast.Store(),
                ) if len(op.outputs) > 1 else ast.Name(id=op.outputs[0], ctx=ast.Store())]
    return [ast.If(
        test=_name(op.inputs[0]),
        body=true_stmts or [ast.Pass()],
        orelse=false_stmts or [ast.Pass()],
    )]


@forward("ForLoop")
def _for_loop(op, ctx: dict):
    start, stop, step = op.inputs[0], op.inputs[1], op.inputs[2]
    iter_var = op.body.inputs[0] if op.body.inputs else "_i"
    body_stmts = forward_stmts(op.body, ctx)
    # remap loop-carried outputs back to their input names for next iteration
    for i, (lc_in, lc_out) in enumerate(zip(op.loop_carried, op.outputs[:len(op.loop_carried)])):
        body_stmts.append(_assign([lc_in], _name(lc_out)))
    return [ast.For(
        target=ast.Name(id=iter_var, ctx=ast.Store()),
        iter=_call(_name("range"),
                   _name(start), _name(stop), _name(step)),
        body=body_stmts or [ast.Pass()],
        orelse=[],
    )]


@forward("WhileLoop")
def _while_loop(op, ctx: dict):
    body_stmts = forward_stmts(op.body, ctx)
    cond_stmts = forward_stmts(op.cond_graph, ctx)
    # update loop-carried vars after body
    for lc_in, lc_out in zip(op.loop_carried, op.outputs):
        body_stmts.append(_assign([lc_in], _name(lc_out)))
    # re-evaluate condition at end of body
    body_stmts.extend(cond_stmts)
    return [ast.While(
        test=_name(op.inputs[0]),
        body=body_stmts or [ast.Pass()],
        orelse=[],
    )]
