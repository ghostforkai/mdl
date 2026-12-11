"""
Validate SmolLM3 against HuggingFace weights.

Requires a HuggingFace token (huggingface-cli login) — model is gated.

Usage:
    uv run python scripts/run_smollm3.py
"""
import sys
sys.path.insert(0, "src")

import torch
from transformers import AutoTokenizer
from mdl.models.smollm3 import SmolLM3ForCausalLM

MODEL_ID = "HuggingFaceTB/SmolLM3-3B"

model = SmolLM3ForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32)
tok   = AutoTokenizer.from_pretrained(MODEL_ID)

# Compare against HF reference
from transformers import AutoModelForCausalLM
print("Loading HF reference model for comparison ...")
hf = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float32)
hf.eval()

text         = "SmolLM3 is a compact language model"
enc          = tok(text, return_tensors="pt")
input_ids    = enc["input_ids"]
position_ids = torch.arange(input_ids.shape[1]).unsqueeze(0)

with torch.no_grad():
    our_logits = model(input_ids, position_ids)
    hf_logits  = hf(**enc).logits

diff = (our_logits - hf_logits).abs()
print(f"\nOutput shape: {tuple(our_logits.shape)}")
print(f"Max diff:  {diff.max().item():.3e}")
print(f"Mean diff: {diff.mean().item():.3e}")
print("[PASS]" if diff.max().item() < 1e-3 else "[FAIL]")
