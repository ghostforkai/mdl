"""Loss ops (training)."""
from __future__ import annotations

from dataclasses import dataclass

from ..types import Bindings, DType, TensorType
from .base import Op


def _infer_scalar_loss(self, input_types: list[TensorType], bindings: Bindings) -> list[TensorType]:
    return [TensorType((), DType.F32)]  # scalar


@dataclass
class CrossEntropyLoss(Op):
    ignore_index: int = -100
    label_smoothing: float = 0.0

    infer = _infer_scalar_loss


@dataclass
class MSELoss(Op):
    reduction: str = "mean"

    infer = _infer_scalar_loss


@dataclass
class BCEWithLogitsLoss(Op):
    reduction: str = "mean"

    infer = _infer_scalar_loss
