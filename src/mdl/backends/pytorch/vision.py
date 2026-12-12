"""PyTorch lowering of vision / multimodal ops."""
from __future__ import annotations

import ast
import textwrap

from ._ast import _call, _const, _name, _self_assign, _self_attr
from .registry import assign, forward, helper, module_init


_VISION_HELPER = textwrap.dedent("""
    class _PatchEmbed(nn.Module):
        # Conv3d with stride == kernel over flattened patches [N, C * T * P * P]
        def __init__(self, in_channels, temporal_patch_size, patch_size, embed_dim, init_std=0.02):
            super().__init__()
            self.kernel = (in_channels, temporal_patch_size, patch_size, patch_size)
            self.weight = nn.Parameter(torch.empty(embed_dim, *self.kernel).normal_(0, init_std))
            self.bias = nn.Parameter(torch.zeros(embed_dim))

        def forward(self, x):
            x = x.to(self.weight.dtype).view(-1, *self.kernel)
            return F.conv3d(x, self.weight, self.bias, stride=self.kernel[1:]).view(x.size(0), -1)

    class _WeightedEmbedding(nn.Module):
        # sum_k weights[k, n] * weight[indices[k, n]]
        def __init__(self, num_embeddings, embedding_dim, init_std=0.02):
            super().__init__()
            self.weight = nn.Parameter(torch.empty(num_embeddings, embedding_dim).normal_(0, init_std))

        def forward(self, indices, weights):
            return (F.embedding(indices, self.weight) * weights[..., None].to(self.weight.dtype)).sum(0)

    def _segment_mask(segment_ids):
        # [N] → bool [1, 1, N, N]: attend only within the same segment
        return (segment_ids[:, None] == segment_ids[None, :])[None, None]

    def _scatter_embeddings(x, input_ids, features, token_ids):
        mask = torch.isin(input_ids, torch.tensor(token_ids, device=input_ids.device))[..., None].expand_as(x)
        return x.masked_scatter(mask, features.to(x.dtype))

    def _mrope_embed(position_ids, head_dim, theta, mrope_section):
        # position_ids [3, B, S] → cos, sin [B, S, head_dim]; frequencies interleaved
        # across the (t, h, w) axes: THWTHW...TT
        half = head_dim // 2
        freq = 1.0 / (theta ** (torch.arange(0, half, dtype=torch.float32,
                                              device=position_ids.device) / half))
        axis = torch.zeros(half, dtype=torch.long, device=position_ids.device)
        for a in (1, 2):
            axis[a:3 * mrope_section[a]:3] = a
        pos = position_ids.float()[axis, :, :].permute(1, 2, 0)      # [B, S, half]
        t = pos * freq
        t = torch.cat([t, t], dim=-1)
        return t.cos(), t.sin()

    def _vision_rope_embed(position_ids, head_dim, theta):
        # position_ids [N, 2] (row, col) → cos, sin [1, N, head_dim]
        quarter = head_dim // 4
        freq = 1.0 / (theta ** (torch.arange(0, 2 * quarter, 2, dtype=torch.float32,
                                              device=position_ids.device) / (2 * quarter)))
        t = (position_ids.float()[..., None] * freq).flatten(1)       # [N, head_dim / 2]
        t = torch.cat([t, t], dim=-1)[None]
        return t.cos(), t.sin()
""").strip()

helper(_VISION_HELPER, "PatchEmbed", "WeightedEmbedding", "SegmentMask", "ScatterEmbeddings",
       "MRoPEEmbedding", "VisionRoPEEmbedding")


@module_init("PatchEmbed")
def _patch_embed_init(op):
    return _self_assign(op.name, _call(
        _name("_PatchEmbed"), _const(op.in_channels), _const(op.temporal_patch_size),
        _const(op.patch_size), _const(op.embed_dim), init_std=_const(op.init_std)))


@module_init("WeightedEmbedding")
def _weighted_embedding_init(op):
    return _self_assign(op.name, _call(
        _name("_WeightedEmbedding"), _const(op.num_embeddings), _const(op.embedding_dim),
        init_std=_const(op.init_std)))


@forward("PatchEmbed")
def _patch_embed(op, ctx: dict):
    return assign(op, _call(_self_attr(op.name), _name(op.inputs[0])))


@forward("WeightedEmbedding")
def _weighted_embedding(op, ctx: dict):
    return assign(op, _call(_self_attr(op.name), _name(op.inputs[0]), _name(op.inputs[1])))


@forward("SegmentMask")
def _segment_mask(op, ctx: dict):
    return assign(op, _call(_name("_segment_mask"), _name(op.inputs[0])))


@forward("ScatterEmbeddings")
def _scatter_embeddings(op, ctx: dict):
    return assign(op, _call(_name("_scatter_embeddings"), *[_name(x) for x in op.inputs],
                        ast.Tuple(elts=[_const(i) for i in op.token_ids], ctx=ast.Load())))
