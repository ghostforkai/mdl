"""Mixture of experts."""
from __future__ import annotations

from dataclasses import dataclass

from ..types import Bindings, DType, ShapeError, TensorType
from .base import Op


@dataclass
class SparseMoE(Op):
    """Top-k routed SwiGLU experts (Qwen3-MoE style).

    inputs:  x [B, S, hidden]
    outputs: y [B, S, hidden], router_logits [B, S, num_experts]

    router: softmax(x @ router_weight.T) → top_k → renormalised to sum to 1
    expert e: down_proj[e] @ (silu(gate) * up), where [gate | up] = gate_up_proj[e] @ x
    parameters: router_weight [E, hidden], gate_up_proj [E, 2 * inter, hidden],
                down_proj [E, hidden, inter]; initialised N(0, init_std)
    """
    hidden_size: int = 0
    intermediate_size: int = 0
    num_experts: int = 0
    top_k: int = 1
    init_std: float = 0.02

    def infer(self, input_types: list[TensorType], bindings: Bindings) -> list[TensorType]:
        self._check_inputs(input_types, 1)
        x = input_types[0]
        h = bindings.resolve(x.shape[-1])
        if isinstance(h, int) and h != self.hidden_size:
            raise ShapeError(self.name, f"hidden_size mismatch: tensor {h} != {self.hidden_size}")
        if not 0 < self.top_k <= self.num_experts:
            raise ShapeError(self.name, f"top_k {self.top_k} must be in 1..num_experts ({self.num_experts})")
        return [x, TensorType((*x.shape[:-1], self.num_experts), DType.F32)]


@dataclass
class LoadBalancingLoss(Op):
    """Switch-Transformer auxiliary loss over the router logits of every MoE layer.

    inputs: router_logits of each layer [B, S, E] ..., then optionally attention_mask [B, S]
            (1 = token, 0 = padding; padding is left out of the averages)
    output: scalar  E * sum_e( fraction of top-k slots routed to e * mean router prob of e )
    """
    num_experts: int = 0
    top_k: int = 1
    masked: bool = False

    def infer(self, input_types: list[TensorType], bindings: Bindings) -> list[TensorType]:
        logits = input_types[:-1] if self.masked else input_types
        if not logits:
            raise ShapeError(self.name, "needs the router logits of at least one layer")
        for x in logits:
            e = bindings.resolve(x.shape[-1])
            if isinstance(e, int) and e != self.num_experts:
                raise ShapeError(self.name, f"router logits have {e} experts, expected {self.num_experts}")
        if self.masked and len(input_types[-1].shape) != 2:
            raise ShapeError(self.name, f"attention_mask must be [B, S], got {input_types[-1].shape}")
        return [TensorType((), DType.F32)]
