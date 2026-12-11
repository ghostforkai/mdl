"""
mdl runtime — compile an IR graph to a live nn.Module and optionally load weights.
"""
from __future__ import annotations
import types
from typing import Optional
import torch
import torch.nn as nn

from .ir.graph import Graph
from .backends.pytorch import emit


def compile(graph: Graph, class_name: str) -> type[nn.Module]:
    """Emit PyTorch source for *graph* and return the live nn.Module class."""
    src = emit(graph, class_name=class_name)
    mod = types.ModuleType(f"_mdl_{class_name}")
    mod.__dict__["__builtins__"] = __builtins__
    exec(src, mod.__dict__)  # noqa: S102
    return getattr(mod, class_name)


def load_weights(
    model: nn.Module,
    state_dict: dict[str, torch.Tensor],
    mapping: dict[str, str],
    *,
    strict: bool = False,
    dtype: Optional[torch.dtype] = None,
) -> nn.Module:
    """
    Map *state_dict* keys via *mapping* (our_key → source_key) and load into *model*.

    Args:
        model:      instantiated nn.Module (output of compile()(…))
        state_dict: the source weights (e.g. hf_model.state_dict())
        mapping:    dict mapping our parameter names → names in state_dict
        strict:     if True, raise on missing/unexpected keys
        dtype:      cast all loaded weights to this dtype (e.g. torch.float32)
    """
    our_sd  = model.state_dict()
    new_sd  = {}
    missing = []

    for our_key, src_key in mapping.items():
        if our_key not in our_sd:
            missing.append(f"our model has no param '{our_key}'")
            continue
        if src_key not in state_dict:
            missing.append(f"source state_dict has no key '{src_key}'")
            continue
        t = state_dict[src_key]
        if dtype is not None:
            t = t.to(dtype)
        new_sd[our_key] = t

    if strict and missing:
        raise RuntimeError("load_weights strict mode failures:\n" + "\n".join(missing))

    unmapped = set(our_sd) - set(new_sd)
    if unmapped and strict:
        raise RuntimeError(f"load_weights: {len(unmapped)} unmapped params: {sorted(unmapped)}")

    model.load_state_dict(new_sd, strict=False)
    return model
