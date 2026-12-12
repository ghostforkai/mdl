from __future__ import annotations
import os
import sys
from dataclasses import dataclass, field
from typing import Optional
from .types import TensorType, Dim
from .ops import Op


_IR_DIR = os.path.dirname(os.path.abspath(__file__))


def _caller_outside_ir() -> Optional[tuple[str, int]]:
    """File and line of the nearest caller outside mdl/ir: the model code that added an op."""
    frame = sys._getframe(2)
    while frame is not None:
        filename = frame.f_code.co_filename
        if os.path.dirname(os.path.abspath(filename)) != _IR_DIR:
            return filename, frame.f_lineno
        frame = frame.f_back
    return None


@dataclass
class Value:
    """A named tensor value flowing through the graph."""
    name: str
    type: Optional[TensorType] = None
    producer: Optional[Op] = None   # which op produced this value (None = graph input)


@dataclass
class Graph:
    name: str
    ops: list[Op] = field(default_factory=list)
    values: dict[str, Value] = field(default_factory=dict)
    inputs: list[str] = field(default_factory=list)   # ordered graph input names
    outputs: list[str] = field(default_factory=list)  # ordered graph output names
    # op name → (file, line) of the model code that created it; used by mdl.viewer
    locations: dict[str, tuple[str, int]] = field(default_factory=dict, repr=False, compare=False)

    def add_value(self, name: str, type: Optional[TensorType] = None, producer: Optional[Op] = None) -> Value:
        if name in self.values:
            raise ValueError(f"Value '{name}' already exists in graph")
        v = Value(name=name, type=type, producer=producer)
        self.values[name] = v
        return v

    def add_op(self, op: Op) -> Op:
        for out in op.outputs:
            self.add_value(out, producer=op)
        self.ops.append(op)
        loc = _caller_outside_ir()
        if loc is not None:
            self.locations[op.name] = loc
        return op

    def __repr__(self):
        lines = [f"Graph({self.name})"]
        lines.append(f"  inputs:  {self.inputs}")
        lines.append(f"  outputs: {self.outputs}")
        lines.append(f"  ops ({len(self.ops)}):")
        for op in self.ops:
            ins = ", ".join(op.inputs)
            outs = ", ".join(op.outputs)
            lines.append(f"    {op.op_type():30s}  [{ins}] -> [{outs}]  name={op.name}")
        return "\n".join(lines)


class GraphBuilder:
    """Fluent API for constructing a Graph. Each method appends an op and returns output value name(s)."""

    def __init__(self, graph_name: str):
        self.graph = Graph(name=graph_name)
        self._counter: dict[str, int] = {}

    def _uid(self, prefix: str) -> str:
        n = self._counter.get(prefix, 0)
        self._counter[prefix] = n + 1
        return f"{prefix}_{n}"

    def input(self, name: str, type: Optional[TensorType] = None) -> str:
        self.graph.add_value(name, type=type)
        self.graph.inputs.append(name)
        return name

    def output(self, name: str):
        self.graph.outputs.append(name)

    # ------------------------------------------------------------------
    # Tensor ops
    # ------------------------------------------------------------------

    def embedding(self, input: str, *, vocab_size: int, embedding_dim: int,
                  padding_idx: Optional[int] = None, name: Optional[str] = None) -> str:
        from .ops import Embedding
        out = name or self._uid("embed")
        self.graph.add_op(Embedding(
            name=out, inputs=[input], outputs=[out],
            vocab_size=vocab_size, embedding_dim=embedding_dim, padding_idx=padding_idx,
        ))
        return out

    def linear(self, input: str, *, in_features: int, out_features: int,
               bias: bool = True, name: Optional[str] = None) -> str:
        from .ops import Linear
        out = name or self._uid("linear")
        self.graph.add_op(Linear(
            name=out, inputs=[input], outputs=[out],
            in_features=in_features, out_features=out_features, bias=bias,
        ))
        return out

    def layer_norm(self, input: str, *, normalized_dim: int, eps: float = 1e-5,
                   bias: bool = True, name: Optional[str] = None) -> str:
        from .ops import LayerNorm
        out = name or self._uid("layernorm")
        self.graph.add_op(LayerNorm(
            name=out, inputs=[input], outputs=[out],
            normalized_dim=normalized_dim, eps=eps, bias=bias,
        ))
        return out

    def rms_norm(self, input: str, *, normalized_dim: int, eps: float = 1e-5,
                 unit_offset: bool = False, name: Optional[str] = None) -> str:
        from .ops import RMSNorm
        out = name or self._uid("rmsnorm")
        self.graph.add_op(RMSNorm(
            name=out, inputs=[input], outputs=[out],
            normalized_dim=normalized_dim, eps=eps, unit_offset=unit_offset,
        ))
        return out

    def sigmoid(self, input: str, *, name: Optional[str] = None) -> str:
        from .ops import Sigmoid
        out = name or self._uid("sigmoid")
        self.graph.add_op(Sigmoid(name=out, inputs=[input], outputs=[out]))
        return out

    def l2_norm(self, input: str, *, eps: float = 1e-6, name: Optional[str] = None) -> str:
        from .ops import L2Norm
        out = name or self._uid("l2norm")
        self.graph.add_op(L2Norm(name=out, inputs=[input], outputs=[out], eps=eps))
        return out

    def split(self, input: str, *, sizes: tuple[int, ...], dim: int = -1,
              name: Optional[str] = None) -> list[str]:
        from .ops import Split
        base = name or self._uid("split")
        outs = [f"{base}_{i}" for i in range(len(sizes))]
        self.graph.add_op(Split(name=base, inputs=[input], outputs=outs, sizes=tuple(sizes), dim=dim))
        return outs

    def causal_conv1d(self, input: str, *, channels: int, kernel_size: int,
                      name: Optional[str] = None) -> str:
        from .ops import CausalConv1d
        out = name or self._uid("conv")
        self.graph.add_op(CausalConv1d(name=out, inputs=[input], outputs=[out],
                                       channels=channels, kernel_size=kernel_size))
        return out

    def delta_gates(self, a: str, b: str, *, num_heads: int,
                    name: Optional[str] = None) -> tuple[str, str]:
        from .ops import DeltaGates
        base = name or self._uid("gates")
        g, beta = f"{base}_g", f"{base}_beta"
        self.graph.add_op(DeltaGates(name=base, inputs=[a, b], outputs=[g, beta], num_heads=num_heads))
        return g, beta

    def gated_delta_rule(self, q: str, k: str, v: str, g: str, beta: str, *,
                         num_k_heads: int, num_v_heads: int, k_head_dim: int, v_head_dim: int,
                         name: Optional[str] = None) -> str:
        from .ops import GatedDeltaRule
        out = name or self._uid("delta")
        self.graph.add_op(GatedDeltaRule(
            name=out, inputs=[q, k, v, g, beta], outputs=[out],
            num_k_heads=num_k_heads, num_v_heads=num_v_heads,
            k_head_dim=k_head_dim, v_head_dim=v_head_dim,
        ))
        return out

    def sparse_moe(self, input: str, *, hidden_size: int, intermediate_size: int,
                   num_experts: int, top_k: int, init_std: float = 0.02,
                   name: Optional[str] = None) -> tuple[str, str]:
        """Returns (output, router_logits)."""
        from .ops import SparseMoE
        base = name or self._uid("moe")
        out, logits = base, f"{base}_router_logits"
        self.graph.add_op(SparseMoE(
            name=base, inputs=[input], outputs=[out, logits],
            hidden_size=hidden_size, intermediate_size=intermediate_size,
            num_experts=num_experts, top_k=top_k, init_std=init_std,
        ))
        return out, logits

    def load_balancing_loss(self, router_logits: list[str], *, num_experts: int, top_k: int,
                            attention_mask: Optional[str] = None,
                            name: Optional[str] = None) -> str:
        from .ops import LoadBalancingLoss
        out = name or self._uid("aux_loss")
        inputs = list(router_logits) + ([attention_mask] if attention_mask else [])
        self.graph.add_op(LoadBalancingLoss(
            name=out, inputs=inputs, outputs=[out],
            num_experts=num_experts, top_k=top_k, masked=attention_mask is not None,
        ))
        return out

    def padding_mask(self, attention_mask: str, *, name: Optional[str] = None) -> str:
        from .ops import PaddingMask
        out = name or self._uid("padding_mask")
        self.graph.add_op(PaddingMask(name=out, inputs=[attention_mask], outputs=[out]))
        return out

    def mask_padding(self, input: str, attention_mask: str, *, name: Optional[str] = None) -> str:
        from .ops import MaskPadding
        out = name or self._uid("mask_padding")
        self.graph.add_op(MaskPadding(name=out, inputs=[input, attention_mask], outputs=[out]))
        return out

    def patch_embed(self, pixel_values: str, *, in_channels: int, temporal_patch_size: int,
                    patch_size: int, embed_dim: int, init_std: float = 0.02,
                    name: Optional[str] = None) -> str:
        from .ops import PatchEmbed
        out = name or self._uid("patch_embed")
        self.graph.add_op(PatchEmbed(
            name=out, inputs=[pixel_values], outputs=[out], in_channels=in_channels,
            temporal_patch_size=temporal_patch_size, patch_size=patch_size,
            embed_dim=embed_dim, init_std=init_std,
        ))
        return out

    def weighted_embedding(self, indices: str, weights: str, *, num_embeddings: int,
                           embedding_dim: int, init_std: float = 0.02,
                           name: Optional[str] = None) -> str:
        from .ops import WeightedEmbedding
        out = name or self._uid("weighted_embed")
        self.graph.add_op(WeightedEmbedding(
            name=out, inputs=[indices, weights], outputs=[out],
            num_embeddings=num_embeddings, embedding_dim=embedding_dim, init_std=init_std,
        ))
        return out

    def segment_mask(self, segment_ids: str, *, name: Optional[str] = None) -> str:
        from .ops import SegmentMask
        out = name or self._uid("segment_mask")
        self.graph.add_op(SegmentMask(name=out, inputs=[segment_ids], outputs=[out]))
        return out

    def scatter_embeddings(self, x: str, input_ids: str, features: str, *, token_ids: tuple[int, ...],
                           name: Optional[str] = None) -> str:
        from .ops import ScatterEmbeddings
        out = name or self._uid("scatter_embeddings")
        self.graph.add_op(ScatterEmbeddings(name=out, inputs=[x, input_ids, features], outputs=[out],
                                            token_ids=tuple(token_ids)))
        return out

    def gated_rms_norm(self, x: str, z: str, *, normalized_dim: int, eps: float = 1e-6,
                       name: Optional[str] = None) -> str:
        from .ops import GatedRMSNorm
        out = name or self._uid("gated_norm")
        self.graph.add_op(GatedRMSNorm(name=out, inputs=[x, z], outputs=[out],
                                       normalized_dim=normalized_dim, eps=eps))
        return out

    def dropout(self, input: str, *, p: float = 0.0, name: Optional[str] = None) -> str:
        from .ops import Dropout
        out = name or self._uid("dropout")
        self.graph.add_op(Dropout(name=out, inputs=[input], outputs=[out], p=p))
        return out

    def add(self, a: str, b: str, *, name: Optional[str] = None) -> str:
        from .ops import Add
        out = name or self._uid("add")
        self.graph.add_op(Add(name=out, inputs=[a, b], outputs=[out]))
        return out

    def mul(self, a: str, b: str, *, name: Optional[str] = None) -> str:
        from .ops import Mul
        out = name or self._uid("mul")
        self.graph.add_op(Mul(name=out, inputs=[a, b], outputs=[out]))
        return out

    def gelu(self, input: str, *, approximate: bool = False, name: Optional[str] = None) -> str:
        from .ops import GELU
        out = name or self._uid("gelu")
        self.graph.add_op(GELU(name=out, inputs=[input], outputs=[out], approximate=approximate))
        return out

    def softmax(self, input: str, *, dim: int = -1, name: Optional[str] = None) -> str:
        from .ops import Softmax
        out = name or self._uid("softmax")
        self.graph.add_op(Softmax(name=out, inputs=[input], outputs=[out], dim=dim))
        return out

    def silu(self, input: str, *, name: Optional[str] = None) -> str:
        from .ops import SiLU
        out = name or self._uid("silu")
        self.graph.add_op(SiLU(name=out, inputs=[input], outputs=[out]))
        return out

    def reshape(self, input: str, *, shape: tuple[Dim, ...], name: Optional[str] = None) -> str:
        from .ops import Reshape
        out = name or self._uid("reshape")
        self.graph.add_op(Reshape(name=out, inputs=[input], outputs=[out], shape=shape))
        return out

    def transpose(self, input: str, *, dim0: int, dim1: int, name: Optional[str] = None) -> str:
        from .ops import Transpose
        out = name or self._uid("transpose")
        self.graph.add_op(Transpose(name=out, inputs=[input], outputs=[out], dim0=dim0, dim1=dim1))
        return out

    def chunk(self, input: str, *, chunks: int, dim: int = -1, name: Optional[str] = None) -> list[str]:
        from .ops import Chunk
        base = name or self._uid("chunk")
        outs = [f"{base}_{i}" for i in range(chunks)]
        self.graph.add_op(Chunk(name=base, inputs=[input], outputs=outs, chunks=chunks, dim=dim))
        return outs

    def unbind(self, input: str, *, dim: int, count: int, name: Optional[str] = None) -> list[str]:
        from .ops import Unbind
        base = name or self._uid("unbind")
        outs = [f"{base}_{i}" for i in range(count)]
        self.graph.add_op(Unbind(name=base, inputs=[input], outputs=outs, dim=dim))
        return outs

    def gather(self, input: str, index: str, *, dim: int = 0, name: Optional[str] = None) -> str:
        """input.index_select(dim, index), index 1-D."""
        from .ops import Gather
        out = name or self._uid("gather")
        self.graph.add_op(Gather(name=out, inputs=[input, index], outputs=[out], dim=dim))
        return out

    def cls_pool(self, input: str, *, name: Optional[str] = None) -> str:
        from .ops import CLSPool
        out = name or self._uid("clspool")
        self.graph.add_op(CLSPool(name=out, inputs=[input], outputs=[out]))
        return out

    def masked_mean(self, input: str, mask: str, *, seq_dim: int = 1, name: Optional[str] = None) -> str:
        from .ops import MaskedMean
        out = name or self._uid("maskedmean")
        self.graph.add_op(MaskedMean(name=out, inputs=[input, mask], outputs=[out], seq_dim=seq_dim))
        return out

    # ------------------------------------------------------------------
    # Attention ops
    # ------------------------------------------------------------------

    def rope_embedding(self, input: str, position_ids: str, *, head_dim: int, max_seq_len: int = 8192,
                       rope_theta: float = 10000.0, rope_type: str = "default",
                       layer_type: str = "full_attention", name: Optional[str] = None) -> tuple[str, str]:
        from .ops import RoPEEmbedding
        base = name or self._uid("rope")
        cos_out, sin_out = f"{base}_cos", f"{base}_sin"
        self.graph.add_op(RoPEEmbedding(
            name=base, inputs=[input, position_ids], outputs=[cos_out, sin_out],
            head_dim=head_dim, max_seq_len=max_seq_len, rope_theta=rope_theta,
            rope_type=rope_type, layer_type=layer_type,
        ))
        return cos_out, sin_out

    def mrope_embedding(self, position_ids: str, *, head_dim: int, rope_theta: float = 10000.0,
                        mrope_section: tuple[int, ...] = (11, 11, 10),
                        name: Optional[str] = None) -> tuple[str, str]:
        from .ops import MRoPEEmbedding
        base = name or self._uid("mrope")
        cos_out, sin_out = f"{base}_cos", f"{base}_sin"
        self.graph.add_op(MRoPEEmbedding(
            name=base, inputs=[position_ids], outputs=[cos_out, sin_out],
            head_dim=head_dim, rope_theta=rope_theta, mrope_section=tuple(mrope_section),
        ))
        return cos_out, sin_out

    def vision_rope_embedding(self, position_ids: str, *, head_dim: int, rope_theta: float = 10000.0,
                              name: Optional[str] = None) -> tuple[str, str]:
        from .ops import VisionRoPEEmbedding
        base = name or self._uid("vision_rope")
        cos_out, sin_out = f"{base}_cos", f"{base}_sin"
        self.graph.add_op(VisionRoPEEmbedding(
            name=base, inputs=[position_ids], outputs=[cos_out, sin_out],
            head_dim=head_dim, rope_theta=rope_theta,
        ))
        return cos_out, sin_out

    def apply_rope(self, q: str, k: str, cos: str, sin: str, *,
                   unsqueeze_dim: int = 1, name: Optional[str] = None) -> tuple[str, str]:
        from .ops import ApplyRoPE
        base = name or self._uid("apply_rope")
        q_out, k_out = f"{base}_q", f"{base}_k"
        self.graph.add_op(ApplyRoPE(
            name=base, inputs=[q, k, cos, sin], outputs=[q_out, k_out],
            unsqueeze_dim=unsqueeze_dim,
        ))
        return q_out, k_out

    def qkv_project(self, input: str, *, hidden_size: int, num_heads: int, head_dim: int,
                    bias: bool = False, name: Optional[str] = None) -> tuple[str, str, str]:
        from .ops import QKVProject
        base = name or self._uid("qkv")
        q_out, k_out, v_out = f"{base}_q", f"{base}_k", f"{base}_v"
        self.graph.add_op(QKVProject(
            name=base, inputs=[input], outputs=[q_out, k_out, v_out],
            hidden_size=hidden_size, num_heads=num_heads, head_dim=head_dim, bias=bias,
        ))
        return q_out, k_out, v_out

    def full_attention(self, q: str, k: str, v: str, mask: str, *,
                       num_heads: int, head_dim: int, dropout: float = 0.0,
                       is_causal: bool = False, scale: Optional[float] = None,
                       name: Optional[str] = None) -> str:
        from .ops import FullAttention
        out = name or self._uid("full_attn")
        self.graph.add_op(FullAttention(
            name=out, inputs=[q, k, v, mask], outputs=[out],
            num_heads=num_heads, head_dim=head_dim, dropout=dropout,
            is_causal=is_causal, scale=scale,
        ))
        return out

    def sliding_window_attention(self, q: str, k: str, v: str, mask: str, *,
                                 num_heads: int, head_dim: int, window_size: int,
                                 dropout: float = 0.0, scale: Optional[float] = None,
                                 name: Optional[str] = None) -> str:
        from .ops import SlidingWindowAttention
        out = name or self._uid("sliding_attn")
        self.graph.add_op(SlidingWindowAttention(
            name=out, inputs=[q, k, v, mask], outputs=[out],
            num_heads=num_heads, head_dim=head_dim, window_size=window_size,
            dropout=dropout, scale=scale,
        ))
        return out

    def separate_qkv_project(self, input: str, *, hidden_size: int, num_heads: int,
                             num_kv_heads: int, head_dim: int, bias: bool = False,
                             name: Optional[str] = None) -> tuple[str, str, str]:
        from .ops import SeparateQKVProject
        base = name or self._uid("sqkv")
        q_out, k_out, v_out = f"{base}_q", f"{base}_k", f"{base}_v"
        self.graph.add_op(SeparateQKVProject(
            name=base, inputs=[input], outputs=[q_out, k_out, v_out],
            hidden_size=hidden_size, num_heads=num_heads, num_kv_heads=num_kv_heads,
            head_dim=head_dim, bias=bias,
        ))
        return q_out, k_out, v_out

    def gqa_attention(self, q: str, k: str, v: str, mask: str, *,
                      num_heads: int, num_kv_heads: int, head_dim: int,
                      dropout: float = 0.0, is_causal: bool = True,
                      scale: Optional[float] = None,
                      name: Optional[str] = None) -> str:
        from .ops import GQAAttention
        out = name or self._uid("gqa")
        self.graph.add_op(GQAAttention(
            name=out, inputs=[q, k, v, mask], outputs=[out],
            num_heads=num_heads, num_kv_heads=num_kv_heads, head_dim=head_dim,
            dropout=dropout, is_causal=is_causal, scale=scale,
        ))
        return out

    def causal_mask(self, hidden_states: str, *, name: Optional[str] = None) -> str:
        from .ops import CausalMask
        out = name or self._uid("causal_mask")
        self.graph.add_op(CausalMask(name=out, inputs=[hidden_states], outputs=[out]))
        return out

    # ------------------------------------------------------------------
    # MLP ops
    # ------------------------------------------------------------------

    def glu_linear(self, input: str, *, in_features: int, out_features: int,
                   bias: bool = False, activation: str = "gelu",
                   name: Optional[str] = None) -> str:
        from .ops import GLULinear
        out = name or self._uid("glu")
        self.graph.add_op(GLULinear(
            name=out, inputs=[input], outputs=[out],
            in_features=in_features, out_features=out_features,
            bias=bias, activation=activation,
        ))
        return out

    # ------------------------------------------------------------------
    # Loss ops
    # ------------------------------------------------------------------

    def cross_entropy_loss(self, logits: str, labels: str, *,
                           ignore_index: int = -100, name: Optional[str] = None) -> str:
        from .ops import CrossEntropyLoss
        out = name or self._uid("ce_loss")
        self.graph.add_op(CrossEntropyLoss(
            name=out, inputs=[logits, labels], outputs=[out], ignore_index=ignore_index,
        ))
        return out

    def mse_loss(self, input: str, target: str, *, name: Optional[str] = None) -> str:
        from .ops import MSELoss
        out = name or self._uid("mse_loss")
        self.graph.add_op(MSELoss(name=out, inputs=[input, target], outputs=[out]))
        return out

    def bce_with_logits_loss(self, logits: str, targets: str, *, name: Optional[str] = None) -> str:
        from .ops import BCEWithLogitsLoss
        out = name or self._uid("bce_loss")
        self.graph.add_op(BCEWithLogitsLoss(name=out, inputs=[logits, targets], outputs=[out]))
        return out

    # ------------------------------------------------------------------
    # Control flow ops
    # ------------------------------------------------------------------

    def if_(self, condition: str, *captured: str,
            true_fn: "Callable[[GraphBuilder], list[str]]",
            false_fn: "Callable[[GraphBuilder], list[str]]",
            outputs: list[str],
            name: Optional[str] = None) -> list[str]:
        """
        Conditional branch.

        condition : name of a scalar bool value in the current graph
        captured  : names of any parent-scope values the branches need to read
        true_fn   : receives a fresh GraphBuilder, must call b.output() for each
                    name in `outputs` and return those names
        false_fn  : same contract as true_fn
        outputs   : the names this op produces in the parent graph

        Example:
            result = b.if_("cond", "x",
                true_fn=lambda b: [b.output(b.gelu("x"))],
                false_fn=lambda b: [b.output(b.silu("x"))],
                outputs=["y"])
        """
        from .ops import If
        op_name = name or self._uid("if")

        true_b = GraphBuilder(f"{op_name}_true")
        for v in captured:
            true_b.graph.add_value(v)   # outer-scope reference, no producer
        true_fn(true_b)

        false_b = GraphBuilder(f"{op_name}_false")
        for v in captured:
            false_b.graph.add_value(v)
        false_fn(false_b)

        out_names = [f"{op_name}_{o}" for o in outputs]
        self.graph.add_op(If(
            name=op_name,
            inputs=[condition, *captured],
            outputs=out_names,
            true_branch=true_b.build(),
            false_branch=false_b.build(),
        ))
        return out_names

    def for_loop(self, start: str, stop: str, step: str,
                 loop_carried: list[str],
                 body_fn: "Callable[[GraphBuilder, str], None]",
                 *,
                 scan_outputs: Optional[list[str]] = None,
                 name: Optional[str] = None) -> list[str]:
        """
        Counted for-loop.

        start / stop / step : names of scalar i64 values in current graph
        loop_carried        : names of values whose final state is returned
        body_fn             : receives (builder, iter_index_name); must call
                              b.output() for each loop-carried var (updated)
                              and each scan output in that order
        scan_outputs        : names of per-iteration outputs to stack (optional)

        Returns list of output value names:
            [*loop_carried_finals, *scan_outputs_stacked]
        """
        from .ops import ForLoop
        op_name = name or self._uid("for")
        scan_outputs = scan_outputs or []

        body_b = GraphBuilder(f"{op_name}_body")
        iter_name = f"{op_name}_iter"
        body_b.graph.add_value(iter_name)
        for v in loop_carried:
            body_b.graph.add_value(v)
        body_b.graph.inputs = [iter_name, *loop_carried]
        body_fn(body_b, iter_name)

        out_names = (
            [f"{op_name}_{v}_out" for v in loop_carried] +
            [f"{op_name}_{s}_scan" for s in scan_outputs]
        )
        self.graph.add_op(ForLoop(
            name=op_name,
            inputs=[start, stop, step, *loop_carried],
            outputs=out_names,
            body=body_b.build(),
            loop_carried=loop_carried,
            scan_outputs=scan_outputs,
        ))
        return out_names

    def while_loop(self, initial_condition: str,
                   loop_carried: list[str],
                   cond_fn: "Callable[[GraphBuilder], str]",
                   body_fn: "Callable[[GraphBuilder], None]",
                   *,
                   name: Optional[str] = None) -> list[str]:
        """
        While-loop.

        initial_condition : name of a scalar bool value (seed for first check)
        loop_carried      : names of values whose final state is returned
        cond_fn           : receives a builder pre-seeded with loop_carried
                            values; must call b.output(bool_val) and return
                            the bool value name
        body_fn           : receives a builder pre-seeded with loop_carried
                            values; must call b.output() for each loop-carried
                            var (updated) in the same order

        Returns list of output value names: [*loop_carried_finals]
        """
        from .ops import WhileLoop
        op_name = name or self._uid("while")

        cond_b = GraphBuilder(f"{op_name}_cond")
        for v in loop_carried:
            cond_b.graph.add_value(v)
        cond_b.graph.inputs = list(loop_carried)
        cond_fn(cond_b)

        body_b = GraphBuilder(f"{op_name}_body")
        for v in loop_carried:
            body_b.graph.add_value(v)
        body_b.graph.inputs = list(loop_carried)
        body_fn(body_b)

        out_names = [f"{op_name}_{v}_out" for v in loop_carried]
        self.graph.add_op(WhileLoop(
            name=op_name,
            inputs=[initial_condition, *loop_carried],
            outputs=out_names,
            body=body_b.build(),
            cond_graph=cond_b.build(),
            loop_carried=loop_carried,
        ))
        return out_names

    def build(self) -> Graph:
        return self.graph
