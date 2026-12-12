"""ONNX lowering of vision / multimodal ops."""
from __future__ import annotations

import numpy as np

from .context import Ctx, _NP_DTYPE
from .registry import lowering


@lowering("PatchEmbed")
def _patch_embed(op, ctx: Ctx) -> None:
    # the Conv3d (stride == kernel) is a MatMul with the kernel flattened
    w, b = f"{op.name}.weight", f"{op.name}.bias"
    ctx.const_tensor(w, np.zeros((op.embed_dim, op.in_channels, op.temporal_patch_size,
                                  op.patch_size, op.patch_size), dtype=np.float32))
    ctx.const_tensor(b, np.zeros((op.embed_dim,), dtype=np.float32))
    w2, wt, mm = (ctx.fresh(f"{op.name}_{s}") for s in ("w2d", "wt", "mm"))
    ctx.node("Reshape", [w, ctx.const_1d(f"{op.name}_w2d", [op.embed_dim, op.patch_dim], np.int64)], [w2],
             name=f"{op.name}_w2d")
    ctx.node("Transpose", [w2], [wt], name=f"{op.name}_wt", perm=[1, 0])
    ctx.node("MatMul", [op.inputs[0], wt], [mm], name=f"{op.name}_mm")
    ctx.node("Add", [mm, b], op.outputs, name=op.name)
    return


@lowering("WeightedEmbedding")
def _weighted_embedding(op, ctx: Ctx) -> None:
    idx, wts = op.inputs
    table = f"{op.name}.weight"
    ctx.const_tensor(table, np.zeros((op.num_embeddings, op.embedding_dim), dtype=np.float32))
    rows, w3, prod = (ctx.fresh(f"{op.name}_{s}") for s in ("rows", "w3", "prod"))
    ctx.node("Gather", [table, idx], [rows], name=f"{op.name}_gather", axis=0)          # [K, N, E]
    ctx.node("Unsqueeze", [wts, ctx.const_1d(f"{op.name}_ax", [-1], np.int64)], [w3], name=f"{op.name}_w3")
    ctx.node("Mul", [rows, w3], [prod], name=f"{op.name}_mul")
    ctx.node("ReduceSum", [prod, ctx.const_1d(f"{op.name}_ax0", [0], np.int64)], op.outputs,
             name=op.name, keepdims=0)
    return


@lowering("SegmentMask")
def _segment_mask(op, ctx: Ctx) -> None:
    rows, cols, eq = (ctx.fresh(f"{op.name}_{s}") for s in ("rows", "cols", "eq"))
    ctx.node("Unsqueeze", [op.inputs[0], ctx.const_1d(f"{op.name}_ax1", [1], np.int64)], [rows], name=f"{op.name}_rows")
    ctx.node("Unsqueeze", [op.inputs[0], ctx.const_1d(f"{op.name}_ax0", [0], np.int64)], [cols], name=f"{op.name}_cols")
    ctx.node("Equal", [rows, cols], [eq], name=f"{op.name}_eq")
    ctx.node("Unsqueeze", [eq, ctx.const_1d(f"{op.name}_ax01", [0, 1], np.int64)], op.outputs, name=op.name)
    return


@lowering("ScatterEmbeddings")
def _scatter_embeddings(op, ctx: Ctx) -> None:
    # positions of the placeholder tokens, row-major (as masked_scatter fills them)
    x, ids, feats = op.inputs
    nz, idx = ctx.fresh(f"{op.name}_nz"), ctx.fresh(f"{op.name}_idx")
    eq = None
    for i, token_id in enumerate(op.token_ids):
        tok = ctx.const_scalar(f"{op.name}_tok", token_id, _NP_DTYPE[ctx.dtype_of(ids)])
        hit = ctx.fresh(f"{op.name}_eq{i}")
        ctx.node("Equal", [ids, tok], [hit], name=f"{op.name}_eq{i}")
        if eq is not None:
            either = ctx.fresh(f"{op.name}_or{i}")
            ctx.node("Or", [eq, hit], [either], name=f"{op.name}_or{i}")
            hit = either
        eq = hit
    ctx.node("NonZero", [eq], [nz], name=f"{op.name}_nz")                             # [2, M]
    ctx.node("Transpose", [nz], [idx], name=f"{op.name}_idx", perm=[1, 0])            # [M, 2]
    ctx.node("ScatterND", [x, idx, feats], op.outputs, name=op.name)
    return
