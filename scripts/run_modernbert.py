"""
Validate ModernBERT against HuggingFace weights.

Usage:
    uv run python scripts/run_modernbert.py
"""
import sys
sys.path.insert(0, "src")

import torch
from transformers import AutoTokenizer, AutoModel

from mdl.models.modernbert import build_modernbert_base, ModernBertConfig
from mdl.runtime import compile as mdl_compile, load_weights

MODEL_ID = "answerdotai/ModernBERT-base"

# --- build and compile -------------------------------------------------------
cfg   = ModernBertConfig()
graph = build_modernbert_base(cfg)
Cls   = mdl_compile(graph, class_name="ModernBERT")
model = Cls()
model.eval()
print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

# --- weight mapping ----------------------------------------------------------
def build_mapping(cfg: ModernBertConfig) -> dict[str, str]:
    m = {}
    m["tok_embed.weight"]  = "embeddings.tok_embeddings.weight"
    m["embed_norm.weight"] = "embeddings.norm.weight"
    if cfg.norm_bias:
        m["embed_norm.bias"] = "embeddings.norm.bias"
    for i in range(cfg.num_hidden_layers):
        p, h = f"layer{i}", f"layers.{i}"
        if i > 0:
            m[f"{p}_attn_norm.weight"] = f"{h}.attn_norm.weight"
            if cfg.norm_bias:
                m[f"{p}_attn_norm.bias"] = f"{h}.attn_norm.bias"
        m[f"{p}_qkv.weight"]      = f"{h}.attn.Wqkv.weight"
        m[f"{p}_attn_out.weight"] = f"{h}.attn.Wo.weight"
        if cfg.attention_bias:
            m[f"{p}_qkv.bias"]      = f"{h}.attn.Wqkv.bias"
            m[f"{p}_attn_out.bias"] = f"{h}.attn.Wo.bias"
        m[f"{p}_mlp_norm.weight"] = f"{h}.mlp_norm.weight"
        m[f"{p}_mlp_up.weight"]   = f"{h}.mlp.Wi.weight"
        m[f"{p}_mlp_down.weight"] = f"{h}.mlp.Wo.weight"
        if cfg.norm_bias:
            m[f"{p}_mlp_norm.bias"] = f"{h}.mlp_norm.bias"
        if cfg.mlp_bias:
            m[f"{p}_mlp_up.bias"]   = f"{h}.mlp.Wi.bias"
            m[f"{p}_mlp_down.bias"] = f"{h}.mlp.Wo.bias"
    m["final_norm.weight"] = "final_norm.weight"
    if cfg.norm_bias:
        m["final_norm.bias"] = "final_norm.bias"
    return m

# --- load weights ------------------------------------------------------------
print(f"Loading weights from {MODEL_ID} ...")
hf = AutoModel.from_pretrained(MODEL_ID)
load_weights(model, hf.state_dict(), build_mapping(cfg))
print(f"Weights loaded.")

# --- forward pass ------------------------------------------------------------
tok          = AutoTokenizer.from_pretrained(MODEL_ID)
text         = "The quick brown fox jumps over the lazy dog."
enc          = tok(text, return_tensors="pt")
input_ids    = enc["input_ids"]
position_ids = torch.arange(input_ids.shape[1]).unsqueeze(0)

with torch.no_grad():
    our_out = model(input_ids, position_ids, None, None)
    hf_out  = hf(input_ids=input_ids,
                 attention_mask=enc["attention_mask"]).last_hidden_state

diff = (our_out - hf_out).abs()
print(f"\nOutput shape: {tuple(our_out.shape)}")
print(f"Max diff:  {diff.max().item():.3e}")
print(f"Mean diff: {diff.mean().item():.3e}")
print("[PASS]" if diff.max().item() < 1e-3 else "[FAIL]")
