"""PyTorch lowering of padding ops."""
from __future__ import annotations

import textwrap

from ._ast import _call, _name
from .registry import assign, forward, helper


_PADDING_HELPER = textwrap.dedent("""
    def _padding_mask(attention_mask):
        # [B, S] (1 = token) → boolean [B, 1, 1, S], True where a key may be attended
        return attention_mask.bool()[:, None, None, :]

    def _mask_padding(x, attention_mask):
        return (x * attention_mask[:, :, None]).to(x.dtype)
""").strip()

helper(_PADDING_HELPER, "PaddingMask", "MaskPadding")


@forward("PaddingMask")
def _padding_mask(op, ctx: dict):
    return assign(op, _call(_name("_padding_mask"), _name(op.inputs[0])))


@forward("MaskPadding")
def _mask_padding(op, ctx: dict):
    return assign(op, _call(_name("_mask_padding"), _name(op.inputs[0]), _name(op.inputs[1])))
