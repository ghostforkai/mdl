"""Thin wrappers around Python AST node construction."""
from __future__ import annotations

import ast


def _name(id: str) -> ast.Name:
    return ast.Name(id=id, ctx=ast.Load())


def _attr(obj: str, attr: str) -> ast.Attribute:
    return ast.Attribute(value=_name(obj), attr=attr, ctx=ast.Load())


def _call(func: ast.expr, *args: ast.expr, **kwargs: ast.expr) -> ast.Call:
    return ast.Call(
        func=func,
        args=list(args),
        keywords=[ast.keyword(arg=k, value=v) for k, v in kwargs.items()],
    )


def _assign(targets: list[str], value: ast.expr) -> ast.Assign:
    if len(targets) == 1:
        tgt = ast.Name(id=targets[0], ctx=ast.Store())
    else:
        tgt = ast.Tuple(
            elts=[ast.Name(id=t, ctx=ast.Store()) for t in targets],
            ctx=ast.Store(),
        )
    return ast.Assign(targets=[tgt], value=value, lineno=0, col_offset=0)


def _attr_expr(value: ast.expr, attr: str) -> ast.Attribute:
    return ast.Attribute(value=value, attr=attr, ctx=ast.Load())


def _self_attr(attr: str) -> ast.Attribute:
    return ast.Attribute(value=_name("self"), attr=attr, ctx=ast.Load())


def _self_assign(attr: str, value: ast.expr) -> ast.Assign:
    tgt = ast.Attribute(value=_name("self"), attr=attr, ctx=ast.Store())
    return ast.Assign(targets=[tgt], value=value, lineno=0, col_offset=0)


def _const(v) -> ast.Constant:
    return ast.Constant(value=v)


def _bool(v: bool) -> ast.Constant:
    return ast.Constant(value=v)
