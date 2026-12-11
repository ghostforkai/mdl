"""
SmolLM2 — pure LLaMA architecture, shipped by HuggingFaceTB.

Supported checkpoints:
  HuggingFaceTB/SmolLM2-135M
  HuggingFaceTB/SmolLM2-360M
  HuggingFaceTB/SmolLM2-1.7B
  (and their -Instruct variants)
"""
from __future__ import annotations
from typing import Optional
import torch
import torch.nn as nn

from .llama import LlamaConfig, build_llama_for_causal_lm
from ..runtime import compile as mdl_compile, load_weights


def _cfg_from_hf(hf_cfg) -> LlamaConfig:
    rope_theta = 10000.0
    if isinstance(getattr(hf_cfg, "rope_parameters", None), dict):
        rope_theta = hf_cfg.rope_parameters.get("rope_theta", rope_theta)

    return LlamaConfig(
        vocab_size=hf_cfg.vocab_size,
        hidden_size=hf_cfg.hidden_size,
        intermediate_size=hf_cfg.intermediate_size,
        num_hidden_layers=hf_cfg.num_hidden_layers,
        num_attention_heads=hf_cfg.num_attention_heads,
        num_key_value_heads=hf_cfg.num_key_value_heads,
        rms_norm_eps=hf_cfg.rms_norm_eps,
        rope_theta=rope_theta,
        attention_bias=getattr(hf_cfg, "attention_bias", False),
        mlp_bias=getattr(hf_cfg, "mlp_bias", False),
        pad_token_id=hf_cfg.pad_token_id,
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


class SmolLM2ForCausalLM(nn.Module):
    """
    SmolLM2 causal language model compiled from the mdl IR.

    Use SmolLM2ForCausalLM.from_pretrained() to load HuggingFace weights,
    or SmolLM2ForCausalLM.from_config() to instantiate with random weights.
    """

    def __init__(self, inner: nn.Module):
        super().__init__()
        self._model = inner

    def forward(self, input_ids: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
        return self._model(input_ids, position_ids)

    # ------------------------------------------------------------------ #
    # Constructors
    # ------------------------------------------------------------------ #

    @classmethod
    def from_config(cls, cfg: LlamaConfig) -> "SmolLM2ForCausalLM":
        """Instantiate with random weights from an explicit LlamaConfig."""
        graph    = build_llama_for_causal_lm(cfg)
        ModelCls = mdl_compile(graph, class_name="_SmolLM2Inner")
        return cls(ModelCls())

    @classmethod
    def from_pretrained(
        cls,
        model_id: str,
        *,
        dtype: Optional[torch.dtype] = torch.float32,
        device: Optional[str] = None,
    ) -> "SmolLM2ForCausalLM":
        """
        Load SmolLM2 weights from a HuggingFace checkpoint.

        Args:
            model_id: HF repo, e.g. 'HuggingFaceTB/SmolLM2-135M'
            dtype:    weight dtype (default float32; use torch.bfloat16 for efficiency)
            device:   'cpu', 'cuda', etc. (default: cpu)
        """
        from transformers import AutoConfig, AutoModelForCausalLM

        print(f"[mdl] loading config from {model_id} ...")
        hf_cfg = AutoConfig.from_pretrained(model_id)
        cfg    = _cfg_from_hf(hf_cfg)

        print(f"[mdl] building IR graph ({cfg.num_hidden_layers} layers, hidden={cfg.hidden_size}) ...")
        graph    = build_llama_for_causal_lm(cfg)
        ModelCls = mdl_compile(graph, class_name="_SmolLM2Inner")
        inner    = ModelCls()

        print(f"[mdl] fetching weights from {model_id} ...")
        hf = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype)
        load_weights(inner, hf.state_dict(), _weight_mapping(cfg), dtype=dtype)
        del hf  # free HF model memory

        model = cls(inner)
        if device:
            model = model.to(device)
        model.eval()
        print("[mdl] ready.")
        return model
