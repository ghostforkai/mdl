"""
SmolLM2 inference with mdl.

This example shows the three things mdl is for:
  1. Define a model as an IR graph (or use a built-in)
  2. Compile it to a PyTorch nn.Module
  3. Load real weights and run inference

Run:
    uv run python scripts/run_smollm2.py
"""
import sys
sys.path.insert(0, "src")

import torch
from transformers import AutoTokenizer

# --- 1. Load from HuggingFace (builds IR, compiles, loads weights) ----------
from mdl.models.smollm2 import SmolLM2ForCausalLM

model = SmolLM2ForCausalLM.from_pretrained(
    "HuggingFaceTB/SmolLM2-135M",
    dtype=torch.float32,
)

# --- 2. Tokenize input -------------------------------------------------------
tok      = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-135M")
prompt   = "Once upon a time"
enc      = tok(prompt, return_tensors="pt")
input_ids    = enc["input_ids"]
position_ids = torch.arange(input_ids.shape[1]).unsqueeze(0)

# --- 3. Greedy decode a few tokens -------------------------------------------
print(f"\nPrompt: {prompt!r}")
print("Generating: ", end="", flush=True)

generated = input_ids
for _ in range(20):
    pos = torch.arange(generated.shape[1]).unsqueeze(0)
    with torch.no_grad():
        logits = model(generated, pos)
    next_id = logits[0, -1].argmax(keepdim=True).unsqueeze(0)
    generated = torch.cat([generated, next_id], dim=1)
    print(tok.decode(next_id[0]), end="", flush=True)

print()

# --- 4. (Optional) inspect the compiled source -------------------------------
from mdl.models.llama import LlamaConfig, build_llama_for_causal_lm
from mdl.backends.pytorch import emit

cfg = LlamaConfig(
    num_hidden_layers=2, hidden_size=64,
    intermediate_size=128, num_attention_heads=4,
    num_key_value_heads=2, vocab_size=1000,
)
graph = build_llama_for_causal_lm(cfg)
src   = emit(graph, class_name="TinyLLaMA")

print("\n--- compiled source (tiny 2-layer model) ---")
for i, line in enumerate(src.splitlines()[:30], 1):
    print(f"{i:3d}  {line}")
print("    ...")
