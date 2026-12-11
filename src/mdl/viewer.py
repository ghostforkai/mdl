"""
Interactive HTML view of a graph and everything mdl compiles it to.

    from mdl.viewer import save_html
    save_html(graph, input_shapes, "model.html")

The page shows the IR graph (pan, zoom, click an op) next to each stage of the
pipeline: the model source that built each op, the IR op list, inferred shapes,
and the output of every available backend. Selecting an op highlights the
source line that created it and everything each backend turned it into.

The file is self-contained (no network access needed). It embeds the model's
source files and local paths, so check it before sharing it outside your team.
Failures are part of the picture: if shape inference or a backend fails, the
page still renders and shows the error where it happened.
"""
from __future__ import annotations

import dataclasses
import importlib.util
import json
import linecache
import os
import re
import traceback
from pathlib import Path
from typing import Iterable, Optional

from .ir.graph import Graph
from .ir.shape import infer_shapes, ShapeError
from .ir.types import TensorType

__all__ = ["render_html", "save_html", "available_backends"]

_ALL_BACKENDS = ("pytorch", "onnx", "llamacpp")


def available_backends() -> list[str]:
    """Backends whose emitters are installed and importable."""
    return [b for b in _ALL_BACKENDS if importlib.util.find_spec(f"mdl.backends.{b}") is not None]


# ---------------------------------------------------------------------------
# Provenance: which IR op does a generated line / ONNX node come from?
# ---------------------------------------------------------------------------


class _Provenance:
    """Maps identifiers that backends generate back to the IR op that caused them.

    Backends name things after the IR: an op's output value keeps its name, and
    helper temporaries are named `_<opname>_<suffix>`. So the longest op name that
    prefixes an identifier is the op it came from.
    """

    def __init__(self, graph: Graph):
        self.op_names = sorted((op.name for op in graph.ops), key=len, reverse=True)
        self.producer = {out: op.name for op in graph.ops for out in op.outputs}

    def of_ident(self, ident: str) -> Optional[str]:
        if ident in self.producer:
            return self.producer[ident]
        bare = ident.lstrip("_")
        for name in self.op_names:
            if bare == name or bare.startswith(name + "_"):
                return name
        return None


_ASSIGN = re.compile(r"^\s*(?:ggml_tensor\s*\*\s*)?(?:self\.)?([A-Za-z_]\w*)(?:\s*,\s*[A-Za-z_]\w*)*\s*=(?!=)")
_CB = re.compile(r"\bcb\(\s*([A-Za-z_]\w*)")
_COMMENT_OP = re.compile(r"//\s*(?:TODO:\s*op\s+'\w+'\s+\(|\w+\s+)'([^']+)'")


def _map_code_lines(code: str, prov: _Provenance) -> list[Optional[str]]:
    result = []
    for line in code.splitlines():
        op = None
        for rx in (_COMMENT_OP, _CB, _ASSIGN):
            m = rx.search(line)
            if m and (op := prov.of_ident(m.group(1))):
                break
        result.append(op)
    return result


# ---------------------------------------------------------------------------
# Stages
# ---------------------------------------------------------------------------


def _attrs(op) -> dict:
    out = {}
    for f in dataclasses.fields(op):
        if f.name in ("name", "inputs", "outputs"):
            continue
        v = getattr(op, f.name)
        out[f.name] = v if isinstance(v, (int, float, str, bool, type(None))) else repr(v)
    return out


def _shape_str(t: Optional[TensorType]) -> str:
    if t is None:
        return "?"
    return "[" + ", ".join(str(d) for d in t.shape) + "] " + t.dtype.value


def _display_path(path: str) -> str:
    try:
        rel = os.path.relpath(path)
        return path if rel.startswith("..") else rel
    except ValueError:  # different drive on Windows
        return path


def _source_files(graph: Graph) -> list[dict]:
    """The model source files that created the graph's ops, with each line's ops."""
    by_file: dict[str, dict[int, list[str]]] = {}
    for op in graph.ops:
        loc = graph.locations.get(op.name)
        if loc:
            by_file.setdefault(loc[0], {}).setdefault(loc[1], []).append(op.name)
    files = []
    for path, line_ops in by_file.items():
        lines = linecache.getlines(path)
        if not lines:
            continue  # e.g. code typed into a plain REPL: no source to show
        files.append({
            "path": _display_path(path),
            "code": "".join(lines).rstrip("\n"),
            "lines": [line_ops.get(i + 1, []) for i in range(len(lines))],
        })
    return files


def _error(e: BaseException) -> str:
    return f"{type(e).__name__}: {e}\n\n{traceback.format_exc()}"


def _emit_backend(name: str, graph: Graph, input_shapes, prov: _Provenance) -> dict:
    try:
        if name == "pytorch":
            from .backends.pytorch import emit
            code = emit(graph)
            return {"code": code, "lines": _map_code_lines(code, prov)}
        if name == "onnx":
            from .backends.onnx import emit
            proto = emit(graph, input_shapes)
            nodes = []
            for n in proto.graph.node:
                owner = prov.of_ident(n.name) or next(
                    (p for p in (prov.of_ident(o) for o in n.output) if p), None)
                nodes.append({"op_type": n.op_type, "domain": n.domain, "inputs": list(n.input),
                              "outputs": list(n.output), "ir_op": owner})
            return {"nodes": nodes}
        if name == "llamacpp":
            from .backends.llamacpp import emit
            code = emit(graph, arch_name=re.sub(r"\W+", "_", graph.name.lower()))
            out = {"code": code, "lines": _map_code_lines(code, prov)}
            todo = re.findall(r"TODO: op '(\w+)' \('([^']+)'\)", code)
            if todo:
                out["warn"] = (f"{len(todo)} op(s) are not lowered yet and were left as TODO comments: "
                               + ", ".join(f"{n} ({t})" for t, n in todo))
            return out
        raise AssertionError(name)  # render_html validates names
    except Exception as e:  # a backend refusing the graph is worth showing, not hiding
        return {"error": _error(e)}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def render_html(graph: Graph, input_shapes: dict[str, TensorType], *,
                backends: Optional[Iterable[str]] = None,
                title: Optional[str] = None, subtitle: str = "",
                notes: Optional[dict[str, str]] = None) -> str:
    """Return the viewer page for *graph* as an HTML string.

    Args:
        graph:        the IR graph
        input_shapes: types for the graph inputs, as for infer_shapes
        backends:     backends to compile and show; default: every available one
        title:        page heading; default: the graph's name
        subtitle:     a line under the heading, e.g. the model config
        notes:        extra per-backend notes shown at the top of its tab,
                      e.g. {"pytorch": "ran forward → [1, 8, 1000]"}
    """
    backends = list(backends) if backends is not None else available_backends()
    unknown = [b for b in backends if b not in _ALL_BACKENDS]
    if unknown:
        raise ValueError(f"unknown backend(s) {unknown}; choose from {list(_ALL_BACKENDS)}")
    shapes, shapes_error, shapes_error_op = {}, None, None
    try:
        shapes = infer_shapes(graph, input_shapes)
    except Exception as e:
        shapes_error = _error(e)
        if isinstance(e, ShapeError):
            shapes_error_op = e.op_name
    prov = _Provenance(graph)
    emitted = {b: _emit_backend(b, graph, input_shapes, prov) for b in backends}
    for b, note in (notes or {}).items():
        if b in emitted:
            emitted[b]["note"] = note
    data = {
        "title": title or graph.name,
        "subtitle": subtitle,
        "graph": {
            "name": graph.name, "inputs": graph.inputs, "outputs": graph.outputs,
            "ops": [{"name": op.name, "type": op.op_type(), "inputs": op.inputs,
                     "outputs": op.outputs, "attrs": _attrs(op)} for op in graph.ops],
        },
        "shapes": {k: _shape_str(v) for k, v in shapes.items()},
        "shapes_error": shapes_error,
        "shapes_error_op": shapes_error_op,
        "dsl": _source_files(graph),
        "backends": emitted,
    }
    payload = json.dumps(data).replace("</", "<\\/")
    return (_TEMPLATE
            .replace("/*__TITLE__*/", _html_escape(data["title"]))
            .replace("/*__DATA__*/null", payload))


def save_html(graph: Graph, input_shapes: dict[str, TensorType], path, **kwargs) -> Path:
    """Write the viewer page for *graph* to *path* and return the path. See render_html."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_html(graph, input_shapes, **kwargs), encoding="utf-8")
    return path


def _html_escape(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


# ---------------------------------------------------------------------------
# Page template (data is injected as JSON at /*__DATA__*/)
# ---------------------------------------------------------------------------

_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>mdl · /*__TITLE__*/</title>
<style>
:root{
  --bg:#fbfbfa;--panel:#ffffff;--ink:#1d1d1b;--muted:#6b6b66;--line:#e4e3df;--soft:#f2f1ee;
  --hl:#fff3c4;--hl-ink:#5c4400;--sel:#2b5cd9;
  --c-embed:#9b4dca;--c-linear:#1f8a9e;--c-norm:#b7860b;--c-attn:#2e8b57;--c-rope:#4a9a3c;
  --c-act:#c9622c;--c-shape:#7d7d78;--c-mask:#3b6fc4;--c-loss:#c43b3b;--c-io:#1d1d1b;--c-flow:#8a5a9e;
}
@media (prefers-color-scheme: dark){:root{
  --bg:#161614;--panel:#1e1e1c;--ink:#e9e8e4;--muted:#9a9993;--line:#33322f;--soft:#262623;
  --hl:#4a3d12;--hl-ink:#ffe7a3;--sel:#7aa2ff;
}}
*{box-sizing:border-box}
html,body{margin:0;height:100%;background:var(--bg);color:var(--ink);
  font:14px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif}
code,pre,.mono{font-family:ui-monospace,"JetBrains Mono","SF Mono",Menlo,monospace;font-size:12.5px}
header{padding:14px 20px 10px;border-bottom:1px solid var(--line);display:flex;gap:18px;align-items:baseline;flex-wrap:wrap}
header h1{font-size:17px;margin:0;font-weight:650}
header .sub{color:var(--muted)}
.pipeline{display:flex;gap:4px;align-items:center;flex-wrap:wrap;padding:10px 20px;border-bottom:1px solid var(--line);background:var(--panel)}
.pipeline button{border:1px solid var(--line);background:var(--soft);color:var(--ink);border-radius:6px;
  padding:6px 11px;cursor:pointer;font:inherit;font-size:13px}
.pipeline button.on{background:var(--ink);color:var(--bg);border-color:var(--ink)}
.pipeline button .n{opacity:.6;margin-right:5px}
.pipeline .arrow{color:var(--muted)}
.pipeline .fork{display:flex;gap:4px;padding-left:6px;border-left:2px solid var(--line)}
main{display:grid;grid-template-columns:var(--left,42%) 7px minmax(0,1fr);height:calc(100% - 112px)}
#split{cursor:col-resize;background:var(--line);position:relative}
#split::after{content:"";position:absolute;left:2px;top:50%;width:3px;height:36px;margin-top:-18px;border-radius:2px;background:var(--muted);opacity:.5}
#split:hover,#split.drag{background:var(--sel)}
body.resizing{cursor:col-resize;user-select:none}
#graphPane{position:relative;overflow:hidden;background:var(--panel);min-width:0}
#graphPane svg{width:100%;height:100%;cursor:grab;user-select:none}
#graphPane svg.drag{cursor:grabbing}
.hint{position:absolute;left:12px;bottom:10px;color:var(--muted);font-size:12px;background:var(--panel);padding:2px 6px;border-radius:4px}
.legend{position:absolute;right:10px;top:10px;font-size:11.5px;background:var(--panel);border:1px solid var(--line);border-radius:6px;padding:6px 8px;display:grid;grid-template-columns:auto auto;gap:2px 10px}
.legend span::before{content:"";display:inline-block;width:9px;height:9px;border-radius:2px;margin-right:5px;background:var(--c)}
.node rect{fill:var(--panel);stroke:var(--line);stroke-width:1.2}
.node .bar{stroke:none}
.node text{fill:var(--ink);font-size:12px}
.node text.t{font-size:10.5px;fill:var(--muted)}
.node{cursor:pointer}
.node:hover rect.box{stroke:var(--muted)}
.node.sel rect.box{stroke:var(--sel);stroke-width:2.4}
.node.dim{opacity:.28}
.node.zero rect.box{stroke-dasharray:4 3}
.node.fail rect.box{stroke:var(--c-loss);stroke-width:2.4}
.node.fail text.t{fill:var(--c-loss)}
.edge{fill:none;stroke:var(--muted);stroke-opacity:.45;stroke-width:1.2}
.edge.on{stroke:var(--sel);stroke-opacity:1;stroke-width:2}
.elabel{font-size:10px;fill:var(--muted);display:none}
.elabel.on{fill:var(--sel);display:inline;font-weight:600}
#right{display:flex;flex-direction:column;min-width:0;overflow:hidden}
#inspector{border-bottom:1px solid var(--line);padding:12px 18px;background:var(--panel);max-height:42%;overflow:auto}
#inspector h2{font-size:15px;margin:0 0 4px;display:flex;gap:10px;align-items:baseline}
#inspector .chip{font-size:11.5px;padding:1px 7px;border-radius:10px;color:#fff;background:var(--c)}
#inspector table{border-collapse:collapse;margin-top:6px}
#inspector td{padding:2px 12px 2px 0;vertical-align:top}
#inspector td:first-child{color:var(--muted)}
.counts{display:flex;gap:8px;margin-top:8px;flex-wrap:wrap}
.counts button{border:1px solid var(--line);background:var(--soft);color:var(--ink);border-radius:6px;padding:3px 9px;cursor:pointer;font:inherit;font-size:12.5px}
.counts button b{font-variant-numeric:tabular-nums}
.counts button.zero{color:var(--muted)}
#view{flex:1;overflow:auto;padding:0 0 30px}
.intro{padding:14px 18px;color:var(--muted);max-width:820px}
.intro b{color:var(--ink)}
.code{margin:0;padding:6px 0}
.code .ln{display:grid;grid-template-columns:44px 1fr;white-space:pre}
.code .ln .no{color:var(--muted);text-align:right;padding-right:12px;opacity:.6;user-select:none}
.code .ln.link{cursor:pointer}
.code .ln.link:hover{background:var(--soft)}
.code .ln.hl{background:var(--hl);color:var(--hl-ink)}
.code .ln.hl .no{opacity:1}
.err{margin:16px 18px;padding:12px 14px;border:1px solid var(--c-loss);border-radius:8px;white-space:pre-wrap}
.err b{color:var(--c-loss)}
table.list{border-collapse:collapse;width:100%}
table.list th{position:sticky;top:0;background:var(--bg);text-align:left;font-weight:600;font-size:12px;color:var(--muted);padding:6px 10px;border-bottom:1px solid var(--line)}
table.list td{padding:3px 10px;border-bottom:1px solid var(--soft);vertical-align:top}
table.list tr.group td{background:var(--soft);font-weight:600;cursor:pointer;padding-top:6px}
table.list tr.hl td{background:var(--hl);color:var(--hl-ink)}
table.list tr.hl.group td{background:var(--hl)}
.ms{color:var(--c-flow)}
.note{margin:10px 18px 0;padding:8px 12px;border-radius:6px;background:var(--soft);font-size:13px}
.file{position:sticky;top:0;z-index:1;padding:6px 18px;font:600 12px/1.4 ui-monospace,Menlo,monospace;background:var(--soft);border-bottom:1px solid var(--line);border-top:1px solid var(--line)}
.note.ok::before{content:"✓ ";color:var(--c-attn);font-weight:700}
.note.warn{border-left:3px solid var(--c-act)}
.note.warn::before{content:"⚠ ";color:var(--c-act);font-weight:700}
</style></head>
<body>
<header><h1 id="title"></h1><span class="sub mono" id="cfg"></span></header>
<nav class="pipeline" id="pipeline"></nav>
<main>
  <section id="graphPane">
    <svg id="svg"><g id="vp"></g></svg>
    <div class="legend" id="legend"></div>
    <div class="hint">IR graph · drag to pan · scroll to zoom · click an op</div>
  </section>
  <div id="split" title="Drag to resize · double-click to reset"></div>
  <section id="right">
    <div id="inspector"></div>
    <div id="view"></div>
  </section>
</main>
<script>
const D = /*__DATA__*/null;
const $ = s => document.querySelector(s);
const esc = s => String(s).replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));

const CAT = {
  Embedding:"embed", Linear:"linear", GLULinear:"linear", QKVProject:"linear", SeparateQKVProject:"linear",
  LayerNorm:"norm", RMSNorm:"norm",
  FullAttention:"attn", SlidingWindowAttention:"attn", GQAAttention:"attn",
  RoPEEmbedding:"rope", ApplyRoPE:"rope",
  GELU:"act", SiLU:"act", Softmax:"act", Add:"act", Mul:"act",
  Reshape:"shape", Transpose:"shape", Chunk:"shape", Unbind:"shape", Dropout:"shape",
  CausalMask:"mask", CLSPool:"mask", MaskedMean:"mask", Gather:"mask",
  CrossEntropyLoss:"loss", MSELoss:"loss", BCEWithLogitsLoss:"loss",
  If:"flow", ForLoop:"flow", WhileLoop:"flow",
};
const CAT_LABEL = {embed:"embedding",linear:"projection",norm:"norm",attn:"attention",rope:"rotary",act:"elementwise",shape:"shape",mask:"mask / pool",loss:"loss",flow:"control flow",io:"graph input"};
const color = t => `var(--c-${CAT[t] || "shape"})`;

const STAGES = [
  {id:"overview", n:"", label:"Overview"},
  ...(D.dsl.length ? [{id:"dsl", n:"1", label:"Model source"}] : []),
  {id:"ir", n:"2", label:"IR ops"},
  {id:"shapes", n:"3", label:"Shape inference"},
];
const BACKEND_INFO = {
  pytorch:  {label:"PyTorch", file:"model.py",   unit:"PyTorch lines"},
  onnx:     {label:"ONNX",    file:"model.onnx", unit:"ONNX nodes"},
  llamacpp: {label:"llama.cpp", file:"model.cpp", unit:"C++ lines"},
};
const BACKENDS = Object.keys(D.backends).map(id => ({id, label:`${BACKEND_INFO[id].label} · ${BACKEND_INFO[id].file}`}));
let stage = "overview", selected = null;

// ---------------------------------------------------------------- lowering counts
const ops = D.graph.ops, opByName = Object.fromEntries(ops.map(o => [o.name, o]));
const producer = {}; ops.forEach(o => o.outputs.forEach(v => producer[v] = o.name));
const counts = {};
ops.forEach(o => {
  const c = counts[o.name] = {dsl: D.dsl.reduce((a, f) => a + f.lines.filter(l => l.includes(o.name)).length, 0)};
  for (const [id, b] of Object.entries(D.backends))
    c[id] = b.nodes ? b.nodes.filter(n => n.ir_op === o.name).length : (b.lines || []).filter(x => x === o.name).length;
});

// ---------------------------------------------------------------- header / nav
$("#title").textContent = D.title;
$("#cfg").textContent = D.subtitle.length > 160 ? D.subtitle.slice(0, 160) + "…" : D.subtitle;
function renderNav(){
  const b = s => `<button data-s="${s.id}" class="${stage===s.id?"on":""}">${s.n?`<span class="n">${s.n}</span>`:""}${s.label}</button>`;
  $("#pipeline").innerHTML = STAGES.map(b).join('<span class="arrow">→</span>') +
    (BACKENDS.length ? '<span class="arrow">→</span><span class="n" style="color:var(--muted);margin-right:2px">4</span><div class="fork">' +
    BACKENDS.map(s => b(s)).join("") + "</div>" : "");
  document.querySelectorAll("#pipeline button").forEach(el => el.onclick = () => { stage = el.dataset.s; render(); });
}
$("#legend").innerHTML = [...new Set(ops.map(o => CAT[o.type] || "shape"))]
  .map(c => `<span style="--c:var(--c-${c})">${CAT_LABEL[c]}</span>`).join("");

// ---------------------------------------------------------------- graph layout
const W = 200, H = 44, GX = 34, GY = 58;
const nodes = [
  ...D.graph.inputs.map(v => ({id:"in:"+v, label:v, type:"input", ins:[], io:true})),
  ...ops.map(o => ({id:o.name, label:o.name, type:o.type,
                    ins:o.inputs.map(v => producer[v] ? producer[v] : "in:"+v).filter(x => x)})),
];
const byId = Object.fromEntries(nodes.map(n => [n.id, n]));
const edges = [];
ops.forEach(o => o.inputs.forEach(v => {
  const from = producer[v] || "in:"+v;
  if (byId[from]) edges.push({from, to:o.name, value:v});
}));
// rank = longest path from a source
nodes.forEach(n => n.rank = 0);
for (const n of nodes) for (const p of n.ins) if (byId[p]) n.rank = Math.max(n.rank, byId[p].rank + 1);
const ranks = [];
nodes.forEach(n => (ranks[n.rank] ||= []).push(n));
// order inside a rank by the mean x of predecessors (two sweeps)
ranks.forEach(r => r.forEach((n, i) => n.x = i));
for (let pass = 0; pass < 3; pass++) {
  ranks.forEach((r, ri) => {
    if (ri === 0) return;
    r.forEach(n => { const ps = n.ins.map(p => byId[p]).filter(Boolean);
      n.bary = ps.length ? ps.reduce((a, p) => a + p.x, 0) / ps.length : n.x; });
    r.sort((a, b) => a.bary - b.bary).forEach((n, i) => n.x = i - (r.length - 1) / 2);
  });
  ranks[0].forEach((n, i) => n.x = i - (ranks[0].length - 1) / 2);
}
nodes.forEach(n => { n.px = n.x * (W + GX); n.py = n.rank * (H + GY); });

const svg = $("#svg"), vp = $("#vp");
const NS = "http://www.w3.org/2000/svg";
function el(tag, attrs, parent){ const e = document.createElementNS(NS, tag); for (const k in attrs) e.setAttribute(k, attrs[k]); parent && parent.appendChild(e); return e; }
const gE = el("g", {}, vp), gL = el("g", {}, vp), gN = el("g", {}, vp);
edges.forEach(e => {
  const a = byId[e.from], b = byId[e.to];
  const x1 = a.px + W/2, y1 = a.py + H, x2 = b.px + W/2, y2 = b.py;
  const skip = b.rank - a.rank > 1;
  // long edges (residuals) bow out to the side so they don't run through nodes
  const bow = skip ? (x1 <= x2 ? -1 : 1) * (W * 0.75 + 8 * (b.rank - a.rank)) : 0;
  const d = skip
    ? `M${x1},${y1} C${x1+bow},${y1+GY} ${x2+bow},${y2-GY} ${x2},${y2}`
    : `M${x1},${y1} C${x1},${(y1+y2)/2} ${x2},${(y1+y2)/2} ${x2},${y2}`;
  e.path = el("path", {d, class:"edge"}, gE);
  const lx = skip ? (x1 + x2)/2 + bow*0.75 : (x1 + x2)/2 + 6, ly = (y1 + y2)/2 + 3;
  e.label = el("text", {x:lx, y:ly, class:"elabel mono"}, gL);
  e.label.textContent = (D.shapes[e.value] || "").replace(/ \w+$/, "");
  if (skip) e.label.setAttribute("text-anchor", bow < 0 ? "end" : "start");
});
nodes.forEach(n => {
  const g = el("g", {class:"node", transform:`translate(${n.px},${n.py})`}, gN);
  const c = n.io ? "var(--c-io)" : color(n.type);
  el("rect", {class:"box", width:W, height:H, rx:7}, g);
  el("rect", {class:"bar", width:5, height:H, rx:2, style:`fill:${c}`}, g);
  const t1 = el("text", {x:14, y:18, class:"mono"}, g); t1.textContent = n.label.length > 26 ? n.label.slice(0, 25) + "…" : n.label;
  const t2 = el("text", {x:14, y:34, class:"t"}, g);
  t2.textContent = n.io ? `input ${D.shapes[n.label] || ""}` : `${n.type}  →  ${(D.shapes[opByName[n.id].outputs[0]]||"").replace(/ \w+$/,"")}`;
  n.g = g;
  if (n.id === D.shapes_error_op) { g.classList.add("fail"); t2.textContent = `${n.type}  ·  shape error`; }
  if (!n.io) g.onclick = ev => { ev.stopPropagation(); select(n.id, true); };
});

// pan / zoom
let view = {x:0, y:0, k:1};
function fit(){
  const xs = nodes.map(n => n.px), ys = nodes.map(n => n.py);
  const minX = Math.min(...xs) - W*0.9, maxX = Math.max(...xs) + W*1.9, minY = -20, maxY = Math.max(...ys) + H + 20;
  const r = svg.getBoundingClientRect();
  // fit the width; the graph is tall, so pan/scroll vertically
  view.k = Math.min(1.15, r.width / (maxX - minX));
  view.x = (r.width - (maxX - minX) * view.k) / 2 - minX * view.k;
  view.y = 16 - minY * view.k;
  apply();
}
function apply(){ vp.setAttribute("transform", `translate(${view.x},${view.y}) scale(${view.k})`); }
let drag = null;
svg.onmousedown = e => { drag = {x:e.clientX - view.x, y:e.clientY - view.y, moved:false}; svg.classList.add("drag"); };
window.onmousemove = e => { if (!drag) return; drag.moved = true; view.x = e.clientX - drag.x; view.y = e.clientY - drag.y; apply(); };
let lastMoved = false;
window.onmouseup = () => { lastMoved = !!(drag && drag.moved); drag = null; svg.classList.remove("drag"); };
svg.addEventListener("wheel", e => {
  e.preventDefault();
  const r = svg.getBoundingClientRect(), mx = e.clientX - r.left, my = e.clientY - r.top;
  const f = Math.exp(-e.deltaY * 0.0015), k = Math.min(3, Math.max(0.15, view.k * f));
  view.x = mx - (mx - view.x) * k / view.k; view.y = my - (my - view.y) * k / view.k; view.k = k; apply();
}, {passive:false});
function centerOn(id){
  const n = byId[id], r = svg.getBoundingClientRect();
  const sy = n.py * view.k + view.y;
  if (sy < 40 || sy > r.height - 80) { view.y = r.height / 2 - (n.py + H/2) * view.k; apply(); }
}

// ---------------------------------------------------------------- selection
function select(id, fromGraph){
  selected = (selected === id && fromGraph) ? null : id;
  nodes.forEach(n => {
    n.g.classList.toggle("sel", n.id === selected);
    n.g.classList.toggle("dim", !!selected && n.id !== selected && !n.io &&
      !edges.some(e => (e.from === selected && e.to === n.id) || (e.to === selected && e.from === n.id)));
    n.g.classList.toggle("zero", !n.io && stageCount(n.id) === 0);
  });
  edges.forEach(e => { const on = selected && (e.from === selected || e.to === selected);
    e.path.classList.toggle("on", !!on); e.label.classList.toggle("on", !!on); });
  if (selected && !fromGraph) centerOn(selected);
  renderInspector(); renderView(true);
}
function stageCount(id){
  if (stage in D.backends && !D.backends[stage].error) return counts[id][stage];
  return 1;
}

// ---------------------------------------------------------------- inspector
function renderInspector(){
  const box = $("#inspector");
  if (!selected) {
    box.innerHTML = `<div class="intro" style="padding:0">Click an op in the graph, or a highlighted line in any stage,
      to follow it from the model code that created it to everything each backend turned it into.</div>`;
    return;
  }
  const o = opByName[selected];
  const io = (vs) => vs.map(v => `<code>${esc(v)}</code> <span class="mono" style="color:var(--muted)">${esc(D.shapes[v]||"")}</span>`).join("<br>");
  const attrs = Object.entries(o.attrs).map(([k, v]) => `<code>${k}=${esc(JSON.stringify(v))}</code>`).join("  ");
  const c = counts[o.name];
  const btn = (s, n, unit) => `<button data-s="${s}" class="${n?"":"zero"}"><b>${n}</b> ${unit}</button>`;
  box.innerHTML = `<h2><span class="mono">${esc(o.name)}</span><span class="chip" style="--c:${color(o.type)}">${o.type}</span></h2>
    <table><tr><td>attrs</td><td>${attrs || "—"}</td></tr>
    <tr><td>inputs</td><td>${io(o.inputs)}</td></tr><tr><td>outputs</td><td>${io(o.outputs)}</td></tr></table>
    <div class="counts">${D.dsl.length ? btn("dsl", c.dsl, "source line" + (c.dsl === 1 ? "" : "s")) : ""}${BACKENDS.map(s => btn(s.id, c[s.id], BACKEND_INFO[s.id].unit)).join("")}</div>`;
  box.querySelectorAll(".counts button").forEach(b => b.onclick = () => { stage = b.dataset.s; render(); });
}

// ---------------------------------------------------------------- stage views
function codeView(code, lineOps, intro){
  const lines = code.split("\n");
  return `${intro}<pre class="code">${lines.map((l, i) => {
    const ops = [].concat(lineOps[i] || []);
    const hl = selected && ops.includes(selected);
    return `<div class="ln${ops.length?" link":""}${hl?" hl":""}" data-op="${ops[0]||""}"><span class="no">${i+1}</span><span>${esc(l) || " "}</span></div>`;
  }).join("")}</pre>`;
}
const INTRO = {
  overview: () => {
    const nb = D.backends;
    const zeros = b => ops.filter(o => counts[o.name][b] === 0).map(o => `<code>${o.name}</code>`).join(", ") || "none";
    const status = id => nb[id].error ? ` <span style="color:var(--c-loss)">Failed: ${esc(nb[id].error.split("\n")[0])}</span>`
      : (nb[id].warn ? ` <span style="color:var(--c-act)">${esc(nb[id].warn)}</span>` : "");
    const sections = {
      pytorch: () => `<p><b>PyTorch</b> builds a Python AST: one <code>nn.Module</code> attribute per weighted op in <code>__init__</code>, one or more statements per op in
        <code>forward</code>.${status("pytorch")}</p>`,
      onnx: () => `<p><b>ONNX</b> decomposes ops into primitive nodes (RMSNorm → Mul/ReduceMean/Add/Sqrt/Div/Mul) or fuses them into
        ONNX Runtime contrib ops (RoPE + attention → <code>com.microsoft.GroupQueryAttention</code>), then drops dead nodes.
        ${nb.onnx.error ? status("onnx") : `${nb.onnx.nodes.length} nodes. Ops with no ONNX node of their own: ${zeros("onnx")}.`}</p>`,
      llamacpp: () => `<p><b>llama.cpp</b> writes C++ against ggml: weights are declared from GGUF tensor names, and the forward pass is a sequence of
        <code>ggml_*</code> calls. The KV cache, causal mask and RoPE tables come from llama.cpp's runtime, so those ops shrink to comments.${status("llamacpp")}</p>`,
    };
    return `<div class="intro">
    <p><b>What happens, end to end.</b> A model is written as Python calls on <code>GraphBuilder</code>${D.dsl.length ? " (stage 1)" : ""}.
    Each call appends one typed <code>Op</code> to a <code>Graph</code>; tensors between ops are just named values (stage 2).
    <code>infer_shapes</code> walks the ops in order, propagating symbolic dims like <code>B</code> and <code>S</code> and checking that
    every op's inputs fit (stage 3). Then each backend walks the same op list and lowers every op to its own target (stage 4).</p>
    <p><b>This graph:</b> ${ops.length} IR ops, ${D.graph.inputs.length} inputs, ${D.graph.outputs.length} output${D.graph.outputs.length === 1 ? "" : "s"}.
    ${D.shapes_error ? `<br><span style="color:var(--c-loss)">Shape inference failed: ${esc(D.shapes_error)}</span>` : ""}</p>
    ${Object.keys(nb).map(id => sections[id]()).join("")}
    <p style="color:var(--muted)">Dashed boxes in the graph = ops the selected backend emitted nothing for.</p></div>`;
  },
};
function renderView(keepScroll){
  const v = $("#view"), top = v.scrollTop;
  let h = "";
  if (stage === "overview") h = INTRO.overview();
  else if (stage === "dsl") h = `<div class="intro"><b>Stage 1 · Model source.</b> Ordinary Python. Loops and conditionals run at build time,
    so a <code>for</code> over layers unrolls into repeated ops. Each builder call records one op; highlighted lines link to the ops they created.</div>` +
    D.dsl.map(f => `<div class="file">${esc(f.path)}</div>` + codeView(f.code, f.lines, "")).join("");
  else if (stage === "ir") h = `<div class="intro"><b>Stage 2 · IR.</b> A flat, ordered op list. Each op names its input and output values;
    the edges in the graph on the left are these names.</div>` + table(["#","op","type","inputs","outputs"],
    ops.map((o, i) => ({op:o.name, cells:[i, `<code>${o.name}</code>`, `<span style="color:${color(o.type)}">${o.type}</span>`,
      o.inputs.map(x=>`<code>${x}</code>`).join(" "), o.outputs.map(x=>`<code>${x}</code>`).join(" ")]})));
  else if (stage === "shapes") h = `<div class="intro"><b>Stage 3 · Shape inference.</b> Starting from the declared input types, every value
    gets a type. Symbolic dims stay symbolic (<code>B</code>, <code>S</code>); concrete ones come from op attributes.</div>` +
    (D.shapes_error ? `<div class="err"><b>Shape inference failed.</b>\n\n${esc(D.shapes_error)}</div>` : "") +
    table(["value","type","produced by"], Object.entries(D.shapes).map(([k, t]) => ({op:producer[k], cells:[`<code>${k}</code>`,
      `<span class="mono">${esc(t)}</span>`, producer[k] ? `<code>${producer[k]}</code> <span style="color:var(--muted)">${opByName[producer[k]].type}</span>` : `<span style="color:var(--muted)">graph input</span>`]})));
  else {
    const b = D.backends[stage];
    const note = (b.note ? `<div class="note ok">${esc(b.note)}</div>` : "") + (b.warn ? `<div class="note warn">${esc(b.warn)}</div>` : "");
    if (b.error) h = `<div class="err"><b>This backend refused the graph.</b>\n\n${esc(b.error)}</div>`;
    else if (stage === "onnx") h = `<div class="intro"><b>Stage 4 · ONNX.</b> Nodes grouped by the IR op they were lowered from
      (matched by name). <span class="ms">Purple</span> = ONNX Runtime contrib op. For ONNX's own graph view, save the model and open it in Netron.</div>${note}` + onnxTable(b.nodes);
    else h = codeView(b.code, b.lines, `<div class="intro"><b>Stage 4 · ${BACKEND_INFO[stage].label}.</b>
      Generated <code>${BACKEND_INFO[stage].file}</code>. Highlighted lines link to the IR op they implement.</div>${note}`);
  }
  v.innerHTML = h;
  v.querySelectorAll("[data-op]").forEach(e => { if (e.dataset.op) e.onclick = () => select(e.dataset.op, false); });
  const first = v.querySelector(".hl");
  if (first && keepScroll !== "stay") first.scrollIntoView({block:"center"}); else if (keepScroll) v.scrollTop = top;
  nodes.forEach(n => n.g.classList.toggle("zero", !n.io && stageCount(n.id) === 0));
}
function table(head, rows){
  return `<table class="list"><tr>${head.map(h => `<th>${h}</th>`).join("")}</tr>${rows.map(r =>
    `<tr data-op="${r.op||""}" class="${selected && r.op===selected?"hl":""}" style="${r.op?"cursor:pointer":""}">${r.cells.map(c => `<td>${c}</td>`).join("")}</tr>`).join("")}</table>`;
}
function onnxTable(nodesList){
  const groups = new Map(); ops.forEach(o => groups.set(o.name, []));
  groups.set(null, []);
  nodesList.forEach(n => groups.get(n.ir_op)?.push(n));
  let rows = "";
  for (const [op, ns] of groups) {
    if (op === null && !ns.length) continue;
    const o = op && opByName[op], hl = selected && op === selected;
    rows += `<tr class="group${hl?" hl":""}" data-op="${op||""}"><td colspan="3">${op ? `<code>${op}</code> <span style="color:${color(o.type)};font-weight:500">${o.type}</span>` : "unattributed"}
      <span style="color:var(--muted);font-weight:400"> → ${ns.length ? ns.length + " node" + (ns.length>1?"s":"") : "nothing (fused or dropped)"}</span></td></tr>`;
    rows += ns.map(n => `<tr class="${hl?"hl":""}"><td class="mono ${n.domain?"ms":""}">${n.domain ? n.domain+"." : ""}${n.op_type}</td>
      <td class="mono">${n.inputs.filter(Boolean).map(esc).join(", ")}</td><td class="mono">→ ${n.outputs.map(esc).join(", ")}</td></tr>`).join("");
  }
  return `<table class="list"><tr><th>ONNX node</th><th>inputs</th><th>outputs</th></tr>${rows}</table>`;
}
function render(){ renderNav(); renderInspector(); renderView(false); }
svg.onclick = () => { if (!lastMoved && selected) select(selected, true); };
// ---------------------------------------------------------------- splitter
const mainEl = document.querySelector("main"), split = $("#split");
const MIN_LEFT = 240, MIN_RIGHT = 260;
function setLeft(px){
  const total = mainEl.getBoundingClientRect().width;
  px = Math.max(MIN_LEFT, Math.min(total - MIN_RIGHT - 7, px));
  mainEl.style.setProperty("--left", px + "px");
  try { localStorage.setItem("mdl-viewer-left", px / total); } catch (e) {}
}
const saved = parseFloat((() => { try { return localStorage.getItem("mdl-viewer-left"); } catch (e) {} })());
if (saved > 0 && saved < 1) mainEl.style.setProperty("--left", (saved * 100) + "%");
let splitting = false;
split.onmousedown = e => { e.preventDefault(); splitting = true; split.classList.add("drag"); document.body.classList.add("resizing"); };
window.addEventListener("mousemove", e => { if (splitting) setLeft(e.clientX - mainEl.getBoundingClientRect().left); });
window.addEventListener("mouseup", () => { if (!splitting) return; splitting = false;
  split.classList.remove("drag"); document.body.classList.remove("resizing"); });
split.ondblclick = () => { mainEl.style.removeProperty("--left"); try { localStorage.removeItem("mdl-viewer-left"); } catch (e) {} fit(); };

render(); fit();
if (D.shapes_error_op && byId[D.shapes_error_op]) { stage = "shapes"; renderNav(); select(D.shapes_error_op, false); }
window.addEventListener("resize", fit);
</script></body></html>
"""
