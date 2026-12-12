"""Vision / multimodal: patch and position embeddings, per-image masks, feature scatter."""
from __future__ import annotations

from dataclasses import dataclass

from ..types import Bindings, DType, ShapeError, TensorType
from .base import Op


@dataclass
class PatchEmbed(Op):
    """Linear embedding of flattened image patches (a Conv3d whose stride equals its kernel).

    inputs: pixel_values [N, in_channels * temporal_patch_size * patch_size**2]
    output: [N, embed_dim]
    parameters: weight [embed_dim, in_channels, temporal_patch_size, patch_size, patch_size]
                (the Conv3d layout), bias [embed_dim]
    """
    in_channels: int = 3
    temporal_patch_size: int = 1
    patch_size: int = 16
    embed_dim: int = 0
    init_std: float = 0.02

    @property
    def patch_dim(self) -> int:
        return self.in_channels * self.temporal_patch_size * self.patch_size ** 2

    def infer(self, input_types: list[TensorType], bindings: Bindings) -> list[TensorType]:
        self._check_inputs(input_types, 1)
        x = input_types[0]
        p = bindings.resolve(x.shape[-1])
        if isinstance(p, int) and p != self.patch_dim:
            raise ShapeError(self.name, f"patch size mismatch: tensor {p} != {self.patch_dim}")
        return [TensorType((*x.shape[:-1], self.embed_dim), x.dtype)]


@dataclass
class WeightedEmbedding(Op):
    """Weighted sum of several embedding lookups per position, e.g. a learned position
    table bilinearly interpolated to an image's grid.

    inputs: indices [K, N] int, weights [K, N] float
    output: [N, embedding_dim] = sum_k weight[k] * table[indices[k]]
    """
    num_embeddings: int = 0
    embedding_dim: int = 0
    init_std: float = 0.02

    def infer(self, input_types: list[TensorType], bindings: Bindings) -> list[TensorType]:
        self._check_inputs(input_types, 2)
        idx, w = input_types
        if len(idx.shape) != 2 or len(w.shape) != 2:
            raise ShapeError(self.name, f"indices and weights must be [K, N], got {idx.shape} and {w.shape}")
        for a, b_ in zip(idx.shape, w.shape):
            bindings.unify(a, b_, self.name)
        return [TensorType((idx.shape[1], self.embedding_dim), w.dtype)]


@dataclass
class SegmentMask(Op):
    """Block-diagonal attention mask: tokens attend only within their own segment
    (e.g. one image, or one video frame).

    inputs: segment_ids [N] int
    output: bool [1, 1, N, N], True where query and key share a segment
    """
    pass

    def infer(self, input_types: list[TensorType], bindings: Bindings) -> list[TensorType]:
        self._check_inputs(input_types, 1)
        seg = input_types[0]
        if len(seg.shape) != 1:
            raise ShapeError(self.name, f"segment_ids must be [N], got {seg.shape}")
        n = seg.shape[0]
        return [TensorType((1, 1, n, n), DType.BOOL)]


@dataclass
class ScatterEmbeddings(Op):
    """Replace the embeddings of placeholder tokens with external features, in order
    (torch.masked_scatter), e.g. image and video features into the text sequence.

    inputs: x [B, S, H], input_ids [B, S], features [M, H]
            (M = number of positions whose input_id is one of token_ids; the features
            are taken in row-major order of those positions)
    output: [B, S, H]
    """
    token_ids: tuple[int, ...] = ()

    def infer(self, input_types: list[TensorType], bindings: Bindings) -> list[TensorType]:
        self._check_inputs(input_types, 3)
        x, ids, feats = input_types
        if tuple(x.shape[:2]) != tuple(ids.shape):
            raise ShapeError(self.name, f"input_ids {ids.shape} doesn't match the leading dims of {x.shape}")
        if len(feats.shape) != 2:
            raise ShapeError(self.name, f"features must be [M, hidden], got {feats.shape}")
        bindings.unify(x.shape[-1], feats.shape[-1], self.name)
        return [x]
