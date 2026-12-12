"""Registries for the PyTorch backend: how each op type becomes code.

    @module_init("Linear")   op → statement(s) for __init__ (ops that own parameters)
    @forward("Linear")       op, ctx → statements for forward
    helper(code, *types)     module-level source emitted when the graph uses one of
                             `types` (always, when no types are given)
"""
from __future__ import annotations

import ast
from typing import Callable

from ._ast import _assign, _attr, _call

INIT: dict[str, Callable] = {}
FORWARD: dict[str, Callable] = {}
HELPERS: list[tuple[str, frozenset]] = []    # (source, op types that need it; empty = always)


def module_init(*op_types: str):
    def register(fn):
        for t in op_types:
            assert t not in INIT, f"duplicate PyTorch init for {t}"
            INIT[t] = fn
        return fn
    return register


def forward(*op_types: str):
    def register(fn):
        for t in op_types:
            assert t not in FORWARD, f"duplicate PyTorch forward for {t}"
            FORWARD[t] = fn
        return fn
    return register


def helper(source: str, *op_types: str) -> None:
    HELPERS.append((source, frozenset(op_types)))


def init_stmts(op) -> list[ast.stmt]:
    fn = INIT.get(type(op).__name__)
    if fn is None:
        return []
    out = fn(op)
    if out is None:
        return []
    return out if isinstance(out, list) else [out]


def forward_stmts(graph, ctx: dict) -> list[ast.stmt]:
    stmts = []
    for op in graph.ops:
        fn = FORWARD.get(type(op).__name__)
        if fn is None:
            raise NotImplementedError(f"No PyTorch emitter for op type '{type(op).__name__}'")
        stmts.extend(fn(op, ctx))
    return stmts


def assign(op, expr: ast.expr) -> list[ast.stmt]:
    """`<op outputs> = expr`"""
    return [_assign(op.outputs, expr)]


def _nn(cls: str, *args: ast.expr, **kwargs: ast.expr) -> ast.Call:
    """`nn.<cls>(...)`"""
    return _call(_attr("nn", cls), *args, **kwargs)
