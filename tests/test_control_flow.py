"""
Tests for control flow IR nodes: If, ForLoop, WhileLoop.
"""
import pytest
from mdl.ir.graph import GraphBuilder
from mdl.ir.types import TensorType, DType
from mdl.ir.ops import If, ForLoop, WhileLoop
from mdl.ir.shape import infer_shapes, ShapeError


# ---------------------------------------------------------------------------
# If
# ---------------------------------------------------------------------------

class TestIf:
    def test_if_emits_op(self):
        b = GraphBuilder("t")
        b.input("cond")
        b.input("x")
        b.if_("cond", "x",
            true_fn=lambda b: b.output(b.gelu("x", name="y")),
            false_fn=lambda b: b.output(b.silu("x", name="y")),
            outputs=["y"],
        )
        g = b.build()
        if_ops = [op for op in g.ops if isinstance(op, If)]
        assert len(if_ops) == 1

    def test_if_has_two_branches(self):
        b = GraphBuilder("t")
        b.input("cond")
        b.input("x")
        b.if_("cond", "x",
            true_fn=lambda b: b.output(b.gelu("x", name="y")),
            false_fn=lambda b: b.output(b.silu("x", name="y")),
            outputs=["y"],
        )
        g = b.build()
        op = [op for op in g.ops if isinstance(op, If)][0]
        assert op.true_branch is not None
        assert op.false_branch is not None

    def test_if_true_branch_has_gelu(self):
        from mdl.ir.ops import GELU
        b = GraphBuilder("t")
        b.input("cond")
        b.input("x")
        b.if_("cond", "x",
            true_fn=lambda b: b.output(b.gelu("x", name="y")),
            false_fn=lambda b: b.output(b.silu("x", name="y")),
            outputs=["y"],
        )
        g = b.build()
        op = [op for op in g.ops if isinstance(op, If)][0]
        assert any(isinstance(o, GELU) for o in op.true_branch.ops)

    def test_if_false_branch_has_silu(self):
        from mdl.ir.ops import SiLU
        b = GraphBuilder("t")
        b.input("cond")
        b.input("x")
        b.if_("cond", "x",
            true_fn=lambda b: b.output(b.gelu("x", name="y")),
            false_fn=lambda b: b.output(b.silu("x", name="y")),
            outputs=["y"],
        )
        g = b.build()
        op = [op for op in g.ops if isinstance(op, If)][0]
        assert any(isinstance(o, SiLU) for o in op.false_branch.ops)

    def test_if_outputs_in_parent_graph(self):
        b = GraphBuilder("t")
        b.input("cond")
        b.input("x")
        outs = b.if_("cond", "x",
            true_fn=lambda b: b.output(b.gelu("x", name="y")),
            false_fn=lambda b: b.output(b.silu("x", name="y")),
            outputs=["y"],
        )
        g = b.build()
        for o in outs:
            assert o in g.values

    def test_if_shape_inference(self):
        b = GraphBuilder("t")
        b.input("cond")
        b.input("x")
        outs = b.if_("cond", "x",
            true_fn=lambda b: b.output(b.gelu("x", name="y")),
            false_fn=lambda b: b.output(b.silu("x", name="y")),
            outputs=["y"],
        )
        shapes = infer_shapes(b.build(), {
            "cond": TensorType((), DType.BOOL),
            "x":    TensorType(("B", 64), DType.F32),
        })
        assert shapes[outs[0]].shape == ("B", 64)

    def test_if_captures_multiple_outer_values(self):
        b = GraphBuilder("t")
        b.input("cond")
        b.input("x")
        b.input("y")
        outs = b.if_("cond", "x", "y",
            true_fn=lambda b: b.output(b.add("x", "y", name="z")),
            false_fn=lambda b: b.output(b.mul("x", "y", name="z")),
            outputs=["z"],
        )
        g = b.build()
        op = [op for op in g.ops if isinstance(op, If)][0]
        assert "x" in op.inputs
        assert "y" in op.inputs


# ---------------------------------------------------------------------------
# ForLoop
# ---------------------------------------------------------------------------

class TestForLoop:
    def _simple_for(self):
        """Build: for i in range(0, N, 1): x = linear(x)"""
        b = GraphBuilder("t")
        b.input("start")
        b.input("stop")
        b.input("step")
        b.input("x")

        def body(bb, i):
            updated = bb.linear("x", in_features=64, out_features=64, name="x_updated")
            bb.output(updated)

        outs = b.for_loop("start", "stop", "step", ["x"], body)
        b.output(outs[0])
        return b.build()

    def test_for_emits_op(self):
        g = self._simple_for()
        assert any(isinstance(op, ForLoop) for op in g.ops)

    def test_for_body_is_graph(self):
        g = self._simple_for()
        op = next(op for op in g.ops if isinstance(op, ForLoop))
        assert op.body is not None
        assert len(op.body.ops) > 0

    def test_for_output_in_parent(self):
        g = self._simple_for()
        op = next(op for op in g.ops if isinstance(op, ForLoop))
        for o in op.outputs:
            assert o in g.values

    def test_for_loop_carried_preserved(self):
        g = self._simple_for()
        op = next(op for op in g.ops if isinstance(op, ForLoop))
        assert op.loop_carried == ["x"]

    def test_for_shape_inference(self):
        g = self._simple_for()
        shapes = infer_shapes(g, {
            "start": TensorType((), DType.I64),
            "stop":  TensorType((), DType.I64),
            "step":  TensorType((), DType.I64),
            "x":     TensorType(("B", 64), DType.F32),
        })
        op = next(op for op in g.ops if isinstance(op, ForLoop))
        # loop-carried output keeps same shape as input
        assert shapes[op.outputs[0]].shape == ("B", 64)

    def test_for_with_scan_output(self):
        b = GraphBuilder("t")
        b.input("start")
        b.input("stop")
        b.input("step")
        b.input("x")

        def body(bb, i):
            updated = bb.linear("x", in_features=64, out_features=64, name="x_updated")
            hidden = bb.gelu(updated, name="hidden_out")
            bb.output(updated)
            bb.output(hidden)

        outs = b.for_loop("start", "stop", "step", ["x"],
                          body, scan_outputs=["hidden"])
        g = b.build()
        op = next(op for op in g.ops if isinstance(op, ForLoop))
        assert op.scan_outputs == ["hidden"]
        # 1 loop-carried + 1 scan = 2 outputs
        assert len(op.outputs) == 2


# ---------------------------------------------------------------------------
# WhileLoop
# ---------------------------------------------------------------------------

class TestWhileLoop:
    def _simple_while(self):
        """Build: while score > threshold: x = linear(x)"""
        b = GraphBuilder("t")
        b.input("init_cond")
        b.input("x")
        b.input("score")

        def cond(cb):
            # dummy: just re-output the score as bool
            cb.graph.add_value("score")
            cb.output("score")

        def body(bb):
            updated = bb.linear("x", in_features=64, out_features=64, name="x_updated")
            bb.output(updated)

        outs = b.while_loop("init_cond", ["x"], cond, body)
        b.output(outs[0])
        return b.build()

    def test_while_emits_op(self):
        g = self._simple_while()
        assert any(isinstance(op, WhileLoop) for op in g.ops)

    def test_while_has_cond_and_body(self):
        g = self._simple_while()
        op = next(op for op in g.ops if isinstance(op, WhileLoop))
        assert op.cond_graph is not None
        assert op.body is not None

    def test_while_output_in_parent(self):
        g = self._simple_while()
        op = next(op for op in g.ops if isinstance(op, WhileLoop))
        for o in op.outputs:
            assert o in g.values

    def test_while_loop_carried(self):
        g = self._simple_while()
        op = next(op for op in g.ops if isinstance(op, WhileLoop))
        assert op.loop_carried == ["x"]

    def test_while_shape_inference(self):
        g = self._simple_while()
        shapes = infer_shapes(g, {
            "init_cond": TensorType((), DType.BOOL),
            "x":         TensorType(("B", 64), DType.F32),
            "score":     TensorType((), DType.F32),
        })
        op = next(op for op in g.ops if isinstance(op, WhileLoop))
        assert shapes[op.outputs[0]].shape == ("B", 64)
