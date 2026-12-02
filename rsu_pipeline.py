"""End-to-end Render Structure Uncertainty (RSU) repair pipeline.

``run_rsu`` takes a target screenshot and the HTML produced by any base UI-to-Code
generator and returns a repaired page:

1. render the generated page and build its DOM-anchored structure graph ``G_y``;
2. parse the target screenshot into the visual structure graph ``G_x``;
3. match the two graphs and propose candidate DOM holes (attribution uncertainty);
4. generate, render and cluster local candidates per hole (repair uncertainty);
5. rerank the composed Partial DOM candidate set and return the best page.
"""

from __future__ import annotations
import base64
import json
import os
from pathlib import Path
import math
from PIL import Image
from typing import Optional, List, Dict

from browser_render import render_html_and_collect_dom, render_html_to_screenshot
from structure_graph import build_structure_graph, StructureGraph, StructNode, BBox, populate_graph_relations
from attribution import match_graphs, propose_holes
from repair import (
    generate_candidates_for_hole, render_and_score_candidates,
    cluster_candidates, select_representatives,
    compute_repair_uncertainty, global_rerank, score_q,
    signature_from_graph,
)
from api_client import (
    generate_html_from_screenshot,
    generate_repair_candidate,
    _strip_markdown_fences,
    image_to_b64_url,
    call_vision,
)

# Optional checkpoint of the learned structure parser; empty selects the vision API.
_PARSER_CKPT = os.environ.get("STRUCTURE_PARSER_CKPT", "")
_learned_parser = None


def _get_learned_parser():
    """Load the learned structure parser once and cache it."""
    global _learned_parser
    if _learned_parser is None:
        from structure_parser import StructureParserInference
        _learned_parser = StructureParserInference(ckpt_path=_PARSER_CKPT)
    return _learned_parser


_PARSE_PROMPT = """Analyze this webpage screenshot and identify the main visual structure elements.
List each distinct visible region with:
- type: one of [section, container, repeat_group, card, text_block, button, image, input]
- approximate bounding box as percentage of page: {x_pct, y_pct, w_pct, h_pct}
- brief description
- for repeat_group/card: repeat_count and repeat_direction (row/column/grid), when observable
- semantic role when clear (button/link/img/navigation/main/banner/contentinfo/textbox/combobox); otherwise empty

Output as JSON array. Example:
[
  {"type":"section","x_pct":0,"y_pct":0,"w_pct":100,"h_pct":15,"desc":"top navigation bar"},
  {"type":"repeat_group","x_pct":5,"y_pct":20,"w_pct":90,"h_pct":40,"desc":"3 pricing cards in a row"}
]
Output only valid JSON, no explanation."""


_VALID_NODE_TYPES = frozenset([
    "section", "container", "repeat_group", "card",
    "text_block", "button", "image", "input", "icon_group",
])

# Substring aliases, applied in order, for type labels outside the valid set.
_TYPE_ALIASES: list[tuple[str, str]] = [
    ("repeat", "repeat_group"),
    ("card", "card"),
    ("grid", "repeat_group"),
    ("list", "repeat_group"),
    ("nav", "section"),
    ("header", "section"),
    ("footer", "section"),
    ("hero", "section"),
    ("banner", "section"),
    ("section", "section"),
    ("aside", "section"),
    ("article", "section"),
    ("main", "section"),
    ("button", "button"),
    ("link", "button"),
    ("cta", "button"),
    ("icon", "icon_group"),
    ("image", "image"),
    ("img", "image"),
    ("photo", "image"),
    ("input", "input"),
    ("form", "input"),
    ("text", "text_block"),
    ("label", "text_block"),
    ("heading", "text_block"),
    ("paragraph", "text_block"),
    ("container", "container"),
]


def _canonicalize_type(raw_type: str) -> str:
    """Map a free-form type label to a valid node type."""
    if raw_type in _VALID_NODE_TYPES:
        return raw_type
    lower = raw_type.lower()
    for substr, canonical in _TYPE_ALIASES:
        if substr in lower:
            return canonical
    return "container"


def parse_screenshot_to_graph(
    screenshot_b64_url: str,
    viewport_w: int = 1440,
    viewport_h: int = 900,
    screenshot_path: Optional[str] = None,
) -> StructureGraph:
    """Parse the target screenshot into the structure graph ``G_x``.

    If ``STRUCTURE_PARSER_CKPT`` is set and ``screenshot_path`` is given, the learned
    structure parser is used. Otherwise, or if the learned parser fails, a vision
    model is prompted for a JSON list of regions, which is validated and converted
    into graph nodes.

    Raises:
        ValueError: If the response is not a JSON array or yields no valid node.
    """
    if _PARSER_CKPT and screenshot_path:
        try:
            graph = _get_learned_parser().parse(
                screenshot_path, viewport_w=viewport_w, viewport_h=viewport_h
            )
            if not graph.nodes:
                raise ValueError("Target parser returned no valid structure nodes")
            return graph
        except Exception as e:
            print(f"  [parse] learned parser failed: {type(e).__name__}; using vision API")

    raw = _strip_markdown_fences(call_vision(_PARSE_PROMPT, screenshot_b64_url, max_tokens=2048))

    try:
        items = json.loads(raw)
    except (ValueError, TypeError) as exc:
        raise ValueError("Target parser returned invalid JSON") from exc
    if not isinstance(items, list):
        raise ValueError("Target parser must return a JSON array")

    g = StructureGraph()
    for idx, item in enumerate(items):
        if not isinstance(item, dict):
            continue
        try:
            coords = [float(item[key]) for key in ("x_pct", "y_pct", "w_pct", "h_pct")]
            if not all(math.isfinite(v) for v in coords) or coords[2] <= 0 or coords[3] <= 0:
                continue
            x, y = max(0.0, coords[0]), max(0.0, coords[1])
            xp, yp = x / 100 * viewport_w, y / 100 * viewport_h
            wp = min(coords[2], 100 - x) / 100 * viewport_w
            hp = min(coords[3], 100 - y) / 100 * viewport_h
            count = max(1, int(item.get("repeat_count", 1)))
        except (ValueError, TypeError, KeyError, OverflowError):
            continue
        if wp <= 0 or hp <= 0:
            continue
        node_type = _canonicalize_type(str(item.get("type", "container")))
        node = StructNode(
            node_id=f"xn{idx}",
            node_type=node_type,
            bbox=BBox(xp, yp, wp, hp),
            text=str(item.get("desc", "")),
            role=str(item.get("role", "")),
            repeat_count=count,
            repeat_direction=(item.get("repeat_direction", "")
                              if item.get("repeat_direction") in ("row", "column", "grid") else ""),
        )
        g.nodes.append(node)

    if not g.nodes:
        raise ValueError("Target parser returned no valid structure nodes")
    return populate_graph_relations(g)


def run_rsu(
    target_screenshot_path: str,
    generated_html: str,
    B: int = 3,
    K: int = 8,
    L_c: int = 3,
    verbose: bool = True,
    viewport: Optional[dict] = None,
) -> dict:
    """Repair a generated HTML page against its target screenshot.

    Args:
        target_screenshot_path: Path to the target screenshot.
        generated_html: HTML produced by the base generator.
        B: Maximum number of DOM holes per page.
        K: Local candidates per hole, including the no-op.
        L_c: Candidates retained per hole after clustering.
        verbose: Print progress messages.
        viewport: Render viewport. Defaults to the screenshot width and a height of
            at most 900 px; its width must equal the screenshot width.

    Returns:
        A dict with the following keys:

        * ``success`` and ``error``: status and, on failure, the error type name;
        * ``repaired_html``: the selected page (the input page if nothing scored
          higher);
        * ``generated_screenshot_bytes`` and ``repaired_screenshot_bytes``: PNG
          renders before and after repair;
        * ``holes``: XPath, mismatch description, repair uncertainty ``U_v`` and
          selected hypothesis of every hole;
        * ``fallback``: True if rendering failed or full-page regeneration was used
          instead of local repair.
    """
    def log(msg):
        if verbose:
            print(f"[RSU] {msg}")

    gen_screenshot_bytes = b""

    def result(html=generated_html, repaired_bytes=None, holes=None, fallback=False, error=None):
        return {
            "success": error is None,
            "error": error,
            "repaired_html": html,
            "generated_screenshot_bytes": gen_screenshot_bytes,
            "repaired_screenshot_bytes": gen_screenshot_bytes if repaired_bytes is None else repaired_bytes,
            "holes": holes or [],
            "fallback": fallback,
        }

    if B < 0 or K < 1 or L_c < 1:
        raise ValueError("B must be non-negative; K and L_c must be positive")
    with Image.open(target_screenshot_path) as image:
        width, height = image.size
    viewport = dict(viewport) if viewport is not None else {"width": width, "height": min(height, 900)}
    if viewport.get("width") != width:
        raise ValueError("Render viewport width must match target screenshot width")
    log("Rendering generated HTML...")
    try:
        dom_info = render_html_and_collect_dom(generated_html, viewport=viewport)
    except Exception as e:
        log(f"Render failed: {type(e).__name__}")
        return result(fallback=True, error=type(e).__name__)

    gen_screenshot_bytes = base64.b64decode(dom_info["screenshot_b64"])
    dom_elements = dom_info["elements"]
    working_html = dom_info.get("html", generated_html)
    log(f"  DOM elements collected: {len(dom_elements)}")

    log("Building G_y from DOM...")
    gy = build_structure_graph(dom_elements, viewport_w=width)
    log(f"  G_y: {len(gy.nodes)} nodes, {len(gy.edges)} edges")

    log("Parsing target screenshot -> G_x...")
    target_b64_url = image_to_b64_url(target_screenshot_path)
    try:
        gx = parse_screenshot_to_graph(
            target_b64_url, viewport_w=width, viewport_h=height,
            screenshot_path=target_screenshot_path,
        )
        if not gx.nodes:
            raise ValueError("Target parser returned no valid structure nodes")
    except Exception as e:
        log(f"Target parse failed: {type(e).__name__}")
        return result(error=type(e).__name__)
    log(f"  G_x: {len(gx.nodes)} nodes, {len(gx.edges)} edges")

    log("Matching G_x vs G_y...")
    mismatches = match_graphs(gx, gy)
    log(f"  Mismatches: {len(mismatches)}")
    for m in mismatches:
        log(f"    [{m.kind}] {m.detail}")

    target_screenshot_bytes = Path(target_screenshot_path).read_bytes()

    target_sig = signature_from_graph(gx, width, height, viewport)
    if not mismatches:
        log("  No structural mismatches; preserving original HTML")
        return result()

    log("Proposing DOM holes...")
    holes = propose_holes(
        mismatches, gx, gy, dom_elements, max_holes=B,
        page_size={"width": width,
                   "height": max(height, dom_info.get("screenshot_size", {}).get("height", height))},
    )
    fallback = (len(holes) == 0)

    if fallback:
        log("  Coverage too low -> global fallback (best-of-K full page regeneration)")
        best_html = generated_html
        best_q = score_q(generated_html, target_screenshot_bytes, target_sig)
        for i in range(K):
            try:
                new_html = generate_html_from_screenshot(target_screenshot_path)
                q = score_q(new_html, target_screenshot_bytes, target_sig)
                log(f"  fallback candidate {i+1}: Q={q:.3f}")
                if q > best_q:
                    best_q = q
                    best_html = new_html
            except Exception as e:
                log(f"  fallback candidate {i+1} failed: {type(e).__name__}")
        repaired_bytes = (gen_screenshot_bytes if best_html == generated_html
                          else render_html_to_screenshot(best_html, viewport=viewport))
        return result(best_html, repaired_bytes, fallback=True)

    log(f"  Selected {len(holes)} holes:")
    for h in holes:
        log(f"    {h.hole_id}: xpath={h.xpath}, covers {len(h.covered_mismatch_ids)} mismatches")

    reps_per_hole: List[List] = []
    hole_info: List[Dict] = []

    for hole in holes:
        log(f"\nProcessing hole {hole.hole_id} (xpath={hole.xpath[:60]}...):")
        m_descs = [f"{m.kind}: {m.detail}" for m in mismatches if m.mismatch_id in hole.covered_mismatch_ids]

        log(f"  Generating {K} candidates...")
        candidates = generate_candidates_for_hole(
            full_html=working_html,
            hole=hole,
            mismatch_descriptions=m_descs,
            target_screenshot_b64_url=target_b64_url,
            api_generate_fn=generate_repair_candidate,
            K=K,
        )
        log(f"  Generated {len(candidates)} candidates")

        log("  Rendering and scoring candidates...")
        candidates = render_and_score_candidates(
            candidates, working_html, hole, target_screenshot_bytes, target_sig
        )
        for c in candidates:
            log(f"    {c.cand_id} Q={c.q_score:.3f}: {c.hypothesis[:60]}")

        log("  Clustering by render-structure distance...")
        candidates = cluster_candidates(candidates)
        n_clusters = len(set(c.cluster_id for c in candidates))
        log(f"  {n_clusters} clusters")

        reps = select_representatives(candidates, L_c=L_c)
        U_v = compute_repair_uncertainty(candidates, reps)
        log(f"  Repair uncertainty U_v={U_v:.3f}")
        log(f"  Selected {len(reps)} representatives:")
        for r in reps:
            log(f"    {r.cand_id} Q={r.q_score:.3f}: {r.hypothesis[:60]}")

        best_rep = max(reps, key=lambda c: c.q_score)
        hole_info.append({
            "xpath": hole.xpath,
            "mismatch_desc": "; ".join(m_descs),
            "U_v": U_v,
            "selected_hypothesis": best_rep.hypothesis,
        })
        reps_per_hole.append(reps)

    log("\nGlobal reranking over Partial DOM candidate set...")
    repaired_html = global_rerank(
        working_html, holes, reps_per_hole, target_screenshot_bytes, target_sig,
        baseline_html=generated_html,
    )
    log("  Done.")

    if repaired_html == working_html:
        repaired_html = generated_html
    repaired_bytes = (gen_screenshot_bytes if repaired_html == generated_html
                      else render_html_to_screenshot(repaired_html, viewport=viewport))

    return result(repaired_html, repaired_bytes, hole_info)
