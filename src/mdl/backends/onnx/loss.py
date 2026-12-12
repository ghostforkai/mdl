"""Loss ops pass the logits through in an inference export."""
from __future__ import annotations


from .context import Ctx
from .registry import lowering


@lowering("CrossEntropyLoss", "MSELoss", "BCEWithLogitsLoss")
def _loss(op, ctx: Ctx) -> None:
    # Not meaningful for inference export; pass logits through
    ctx.node("Identity", [op.inputs[0]], op.outputs, name=op.name)
    return
