"""Padding: attention masks from attention_mask, and zeroing padding tokens."""
from __future__ import annotations

from dataclasses import dataclass

from ..types import Bindings, DType, ShapeError, TensorType
from .base import Op


@dataclass
class PaddingMask(Op):
    """Attention mask that hides padding keys.

    inputs: attention_mask [B, S] (1 = token, 0 = padding)
    output: [B, 1, 1, S], broadcast over heads and queries; backends choose the
            representation (boolean or additive), causal attention adds its triangle
    """
    pass

    def infer(self, input_types: list[TensorType], bindings: Bindings) -> list[TensorType]:
        self._check_inputs(input_types, 1)
        m = input_types[0]
        if len(m.shape) != 2:
            raise ShapeError(self.name, f"attention_mask must be [B, S], got {m.shape}")
        return [TensorType((m.shape[0], 1, 1, m.shape[1]), DType.BOOL)]


@dataclass
class MaskPadding(Op):
    """Zero the hidden states of padding tokens: x * attention_mask[..., None].

    inputs: x [B, S, ...], attention_mask [B, S]
    """
    pass

    def infer(self, input_types: list[TensorType], bindings: Bindings) -> list[TensorType]:
        self._check_inputs(input_types, 2)
        x, m = input_types
        if len(m.shape) != 2 or tuple(x.shape[:2]) != tuple(m.shape):
            raise ShapeError(self.name, f"attention_mask {m.shape} doesn't match the leading dims of {x.shape}")
        return [x]
