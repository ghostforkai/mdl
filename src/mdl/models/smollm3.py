"""
SmolLM3 — LLaMA architecture with NoPE (No Position Encoding) every 4th layer.

Supported checkpoints:
  HuggingFaceTB/SmolLM3-3B  (gated — requires HF token)
"""
from __future__ import annotations
from typing import Optional
import torch
import torch.nn as nn

from .llama import LlamaConfig, build_llama_for_causal_lm
from ..ir.graph import Graph
from ..runtime import compile as mdl_compile, load_weights


def _default_no_rope(n: int) -> list[int]:
    # 1 = use RoPE, 0 = NoPE (every 4th layer starting at index 3)
    return [int((i + 1) % 4 != 0) for i in range(n)]


def build_smollm3_for_causal_lm(cfg: Optional[LlamaConfig] = None) -> Graph:
    if cfg is None:
        n = 36
        cfg = LlamaConfig(
            vocab_size=128256,
            hidden_size=2048,
            intermediate_size=11008,
            num_hidden_layers=n,
            num_attention_heads=16,
            num_key_value_heads=4,
            rms_norm_eps=1e-6,
            rope_theta=5_000_000.0,
            attention_bias=False,
            mlp_bias=False,
            tie_word_embeddings=True,
            no_rope_layers=_default_no_rope(n),
        )
    return build_llama_for_causal_lm(cfg)


def _cfg_from_hf(hf_cfg) -> LlamaConfig:
    n = hf_cfg.num_hidden_layers
    rope_theta = 5_000_000.0
    if isinstance(getattr(hf_cfg, "rope_parameters", None), dict):
        rope_theta = hf_cfg.rope_parameters.get("rope_theta", rope_theta)

    no_rope = list(hf_cfg.no_rope_layers) if hf_cfg.no_rope_layers is not None \
        else _default_no_rope(n)

    return LlamaConfig(
        vocab_size=hf_cfg.vocab_size,
        hidden_size=hf_cfg.hidden_size,
        intermediate_size=hf_cfg.intermediate_size,
        num_hidden_layers=n,
        num_attention_heads=hf_cfg.num_attention_heads,
        num_key_value_heads=hf_cfg.num_key_value_heads,
        rms_norm_eps=hf_cfg.rms_norm_eps,
        rope_theta=rope_theta,
        attention_bias=getattr(hf_cfg, "attention_bias", False),
        mlp_bias=getattr(hf_cfg, "mlp_bias", False),
        pad_token_id=hf_cfg.pad_token_id,
        no_rope_layers=no_rope,
    )


def _weight_mapping(cfg: LlamaConfig) -> dict[str, str]:
    m: dict[str, str] = {
        "tok_embed.weight":  "model.embed_tokens.weight",
        "final_norm.weight": "model.norm.weight",
        "lm_head.weight":    "lm_head.weight",
    }
    for i in range(cfg.num_hidden_layers):
        p, h = f"layer{i}", f"model.layers.{i}"
        m.update({
            f"{p}_input_norm.weight": f"{h}.input_layernorm.weight",
            f"{p}_qkv_q.weight":     f"{h}.self_attn.q_proj.weight",
            f"{p}_qkv_k.weight":     f"{h}.self_attn.k_proj.weight",
            f"{p}_qkv_v.weight":     f"{h}.self_attn.v_proj.weight",
            f"{p}_o_proj.weight":    f"{h}.self_attn.o_proj.weight",
            f"{p}_post_norm.weight": f"{h}.post_attention_layernorm.weight",
            f"{p}_gate_proj.weight": f"{h}.mlp.gate_proj.weight",
            f"{p}_up_proj.weight":   f"{h}.mlp.up_proj.weight",
            f"{p}_down_proj.weight": f"{h}.mlp.down_proj.weight",
        })
    return m


class SmolLM3ForCausalLM(nn.Module):
    """
    SmolLM3 causal language model compiled from the mdl IR.

    Use SmolLM3ForCausalLM.from_pretrained() to load HuggingFace weights.
    Requires a HuggingFace token (model is gated).
    """

    def __init__(self, inner: nn.Module):
        super().__init__()
        self._model = inner

    def forward(self, input_ids: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
        return self._model(input_ids, position_ids)

    @classmethod
    def from_config(cls, cfg: LlamaConfig) -> "SmolLM3ForCausalLM":
        graph    = build_llama_for_causal_lm(cfg)
        ModelCls = mdl_compile(graph, class_name="_SmolLM3Inner")
        return cls(ModelCls())

    @classmethod
    def from_pretrained(
        cls,
        model_id: str = "HuggingFaceTB/SmolLM3-3B",
        *,
        dtype: Optional[torch.dtype] = torch.float32,
        device: Optional[str] = None,
    ) -> "SmolLM3ForCausalLM":
        """
        Load SmolLM3 weights from a HuggingFace checkpoint.
        Requires a HuggingFace token (huggingface-cli login).
        """
        from transformers import AutoConfig, AutoModelForCausalLM

        print(f"[mdl] loading config from {model_id} ...")
        hf_cfg = AutoConfig.from_pretrained(model_id)
        cfg    = _cfg_from_hf(hf_cfg)

        n_nope = cfg.no_rope_layers.count(0)
        print(f"[mdl] building IR graph ({cfg.num_hidden_layers} layers, "
              f"{cfg.num_hidden_layers - n_nope} RoPE + {n_nope} NoPE) ...")
        graph    = build_llama_for_causal_lm(cfg)
        ModelCls = mdl_compile(graph, class_name="_SmolLM3Inner")
        inner    = ModelCls()

        print(f"[mdl] fetching weights from {model_id} ...")
        hf = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype)
        load_weights(inner, hf.state_dict(), _weight_mapping(cfg), dtype=dtype)
        del hf

        model = cls(inner)
        if device:
            model = model.to(device)
        model.eval()
        print("[mdl] ready.")
        return model
