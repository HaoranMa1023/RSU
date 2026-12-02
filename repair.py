"""Repair uncertainty: local candidates, render-structure clustering and reranking.

For every DOM hole, RSU generates ``K`` local candidates (one of them the no-op
that keeps the original subtree), renders each of them in the full-page context
and summarizes its behavior with a render-structure signature. Candidates are
clustered by signature distance, one representative per cluster is kept, and the
retained candidates of all holes are composed into complete pages that are
reranked with the page-level score ``Q``.
"""

import base64
import io
import re
from typing import Optional, Union
import itertools
import browser_render
from dataclasses import dataclass
from bs4 import BeautifulSoup, Tag
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from scipy.optimize import linear_sum_assignment
from PIL import Image

from browser_render import render_html_and_collect_dom
from structure_graph import build_structure_graph, StructureGraph
from attribution import DOMHole


@dataclass
class RenderSignature:
    """Render-structure signature of a rendered subtree or page.

    Attributes:
        boxes: Normalized node boxes with their ``type`` and ``node_id``.
        relations: Canonical ``(src, dst, relation)`` layout relations.
        slots: Number of text, button, image, input and icon slots.
        roles: Semantic roles present in the render.
        repeat: ``count`` and ``direction`` of the largest repeat group.
        invalid: Number of overlap, overflow, hidden-text and unclickable states.
        viewport: Viewport used for rendering, if known.
    """

    boxes: list[dict]
    relations: set[Union[str, tuple[str, str, str]]]
    slots: dict
    roles: set[str]
    repeat: dict
    invalid: dict
    viewport: Optional[dict] = None


def _extract_subtree_elements(dom_elements: list[dict], hole_xpath: str) -> list[dict]:
    """Return the element records of the hole root and its descendants.

    The root is located by XPath or by an ``//*[@id="..."]`` anchor. An empty list is
    returned when the root is missing or invisible.
    """
    root = next((el for el in dom_elements if el.get("xpath") == hole_xpath), None)
    id_match = re.fullmatch(r"//\*\[@id=([\"'])(.*?)\1\]", hole_xpath)
    if root is None and id_match:
        root = next((el for el in dom_elements if el.get("id") == id_match.group(2)), None)
    if root is None or not root.get("visible", True):
        return []
    descendants = {root["xpath"]}
    pending = list(root.get("children", []))
    by_xpath = {el["xpath"]: el for el in dom_elements if el.get("xpath")}
    while pending:
        xpath = pending.pop()
        if xpath in descendants:
            continue
        descendants.add(xpath)
        pending.extend(by_xpath.get(xpath, {}).get("children", []))
    return [root] + [el for el in dom_elements if el is not root and
                     (el.get("xpath") in descendants or
                      el.get("xpath", "").startswith(root["xpath"] + "/"))]


def _normalize_bbox(bbox: dict, parent_bbox: dict) -> dict:
    """Express ``bbox`` relative to ``parent_bbox`` (offset and size as fractions)."""
    pw = max(parent_bbox.get("w", 1), 1)
    ph = max(parent_bbox.get("h", 1), 1)
    return {
        "x": (bbox.get("x", 0) - parent_bbox.get("x", 0)) / pw,
        "y": (bbox.get("y", 0) - parent_bbox.get("y", 0)) / ph,
        "w": bbox.get("w", 0) / pw,
        "h": bbox.get("h", 0) / ph,
    }


def extract_signature(dom_elements: list[dict], hole_xpath: str) -> RenderSignature:
    """Compute the local render-structure signature of a hole.

    Boxes are normalized to the parent container of the hole root, so the signatures
    of different candidates for the same hole are directly comparable.
    """
    subtree = _extract_subtree_elements(dom_elements, hole_xpath)
    if not subtree:
        signature = signature_from_graph(StructureGraph(), 1, 1)
        signature.repeat["count"] = 0
        return signature
    root = subtree[0]
    parent = next((el for el in dom_elements if el.get("xpath") == root.get("parent_xpath")), root)
    parent_bbox = parent.get("bbox", {"x": 0, "y": 0, "w": 1440, "h": 900})
    graph = build_structure_graph(subtree)
    signature = signature_from_graph(graph, 1, 1)
    signature.boxes = [{**box, **_normalize_bbox(box, parent_bbox)} for box in signature.boxes]
    if not any(node.dom_xpath == root.get("xpath") for node in graph.nodes):
        signature.boxes.insert(0, {**_normalize_bbox(root.get("bbox", {}), parent_bbox),
                                   "type": "hole_root", "node_id": "hole_root"})
    signature.invalid = browser_render.collect_invalid_states(subtree)
    return signature


def _match_signature_boxes(boxes_a: list[dict], boxes_b: list[dict]) -> tuple[float, dict]:
    """Match two box sets with the Hungarian algorithm.

    Only boxes of the same type can be paired.

    Returns:
        The mean IoU over ``max(len(boxes_a), len(boxes_b))`` boxes and the
        ``node_id`` mapping of the matched pairs.
    """
    if not boxes_a and not boxes_b:
        return 1.0, {}
    if not boxes_a or not boxes_b:
        return 0.0, {}
    n, m = len(boxes_a), len(boxes_b)

    def key(box):
        return (box.get("type", ""), box["x"], box["y"], box["w"], box["h"],
                str(box.get("node_id", "")))

    a_order = sorted(range(n), key=lambda i: key(boxes_a[i]))
    b_order = sorted(range(m), key=lambda j: key(boxes_b[j]))
    iou_mat = np.zeros((n, m))
    costs = np.ones((n, m + n))
    costs[:, m:] = 0.0
    bonus = min(n, m) + 1
    for i, ai in enumerate(a_order):
        a = boxes_a[ai]
        for j, bj in enumerate(b_order):
            b = boxes_b[bj]
            if a.get("type") and b.get("type") and a["type"] != b["type"]:
                continue
            ix = max(0, min(a["x"] + a["w"], b["x"] + b["w"]) - max(a["x"], b["x"]))
            iy = max(0, min(a["y"] + a["h"], b["y"] + b["h"]) - max(a["y"], b["y"]))
            inter = ix * iy
            union = a["w"] * a["h"] + b["w"] * b["h"] - inter
            same_box = all(a[key] == b[key] for key in ("x", "y", "w", "h"))
            iou_mat[i, j] = (1.0 if same_box and a["w"] > 0 and a["h"] > 0 else
                             min(1.0, inter / union) if union > 0 else 0.0)
            costs[i, j] = -(bonus + iou_mat[i, j])
    rows, columns = linear_sum_assignment(costs)
    pairs = [(i, j) for i, j in zip(rows, columns) if j < m and costs[i, j] < 0]
    mapping = {boxes_a[a_order[i]]["node_id"]: boxes_b[b_order[j]]["node_id"]
               for i, j in pairs if "node_id" in boxes_a[a_order[i]] and
               "node_id" in boxes_b[b_order[j]]}
    return float(sum(iou_mat[i, j] for i, j in pairs)) / max(n, m), mapping


def _hungarian_mean_iou(boxes_a: list[dict], boxes_b: list[dict]) -> float:
    """Mean IoU of two box sets after Hungarian matching."""
    return _match_signature_boxes(boxes_a, boxes_b)[0]


_SYMMETRIC_RELATIONS = {"same_row", "same_col", "aligned_left", "aligned_center",
                        "similar_size", "repeat"}


def _canonical_relation(src, dst, rel):
    """Normalize a relation.

    ``below`` becomes a reversed ``above`` and the endpoints of symmetric relations
    are sorted.
    """
    if rel == "below":
        src, dst, rel = dst, src, "above"
    if rel in _SYMMETRIC_RELATIONS:
        src, dst = sorted((src, dst))
    return src, dst, rel


def _matched_relation_sets(sig_a: RenderSignature, sig_b: RenderSignature,
                           mapping: Optional[dict] = None) -> tuple[set, set]:
    """Return the relation sets of two signatures in a shared node namespace.

    Endpoints paired by box matching are renamed to a common id so that relations can
    be compared across signatures. Signatures without node ids fall back to comparing
    relation labels only.
    """
    legacy = (any(isinstance(rel, str) for rel in sig_a.relations | sig_b.relations) or
              any("node_id" not in box or "type" not in box for box in sig_a.boxes + sig_b.boxes))
    if legacy:
        def labels(sig):
            return {rel if isinstance(rel, str) else
                    "above" if rel[2] == "below" else rel[2] for rel in sig.relations}

        return labels(sig_a), labels(sig_b)
    if mapping is None:
        _, mapping = _match_signature_boxes(sig_a.boxes, sig_b.boxes)
    matched_b = set(mapping.values())

    def endpoint(nid, side):
        if side == "a" and nid in mapping:
            return "matched", mapping[nid]
        if side == "b" and nid in matched_b:
            return "matched", nid
        return side, nid

    def relations(sig, side):
        return {_canonical_relation(endpoint(src, side), endpoint(dst, side), rel)
                for src, dst, rel in sig.relations}

    return relations(sig_a, "a"), relations(sig_b, "b")


def _jaccard_sets(a: set, b: set) -> float:
    """Jaccard distance between two sets (0 when both are empty)."""
    if not a and not b:
        return 0.0
    return 1.0 - len(a & b) / max(len(a | b), 1)


def _l1_slots(a: dict, b: dict) -> float:
    """L1 distance between two count dicts, normalized by their total count."""
    keys = set(a) | set(b)
    total = sum(abs(a.get(k, 0) - b.get(k, 0)) for k in keys)
    norm = max(sum(a.values()) + sum(b.values()), 1)
    return total / norm


def render_distance(sig_a: RenderSignature, sig_b: RenderSignature) -> float:
    """Render-structure distance between two signatures.

    The distance is the mean of six terms in ``[0, 1]``: box distance (1 - mean IoU
    after Hungarian matching), relation distance (Jaccard), slot distance (normalized
    L1), role distance (Jaccard), repeat distance (count and direction) and
    invalid-state distance (normalized L1).
    """
    mean_iou, mapping = _match_signature_boxes(sig_a.boxes, sig_b.boxes)
    d_box = 1.0 - mean_iou
    relations_a, relations_b = _matched_relation_sets(sig_a, sig_b, mapping)
    d_rel = _jaccard_sets(relations_a, relations_b)
    d_slot = _l1_slots(sig_a.slots, sig_b.slots)
    d_role = _jaccard_sets(sig_a.roles, sig_b.roles)
    rc_diff = (abs(sig_a.repeat.get("count", 0) - sig_b.repeat.get("count", 0)) /
               max(max(sig_a.repeat.get("count", 1), sig_b.repeat.get("count", 1)), 1))
    dir_diff = 0.0 if sig_a.repeat.get("direction") == sig_b.repeat.get("direction") else 1.0
    d_repeat = (rc_diff + dir_diff) / 2
    inv_keys = {"overlap", "overflow", "hidden_text", "unclickable"}
    d_invalid = _l1_slots({key: sig_a.invalid.get(key, 0) for key in inv_keys},
                          {key: sig_b.invalid.get(key, 0) for key in inv_keys})
    return (d_box + d_rel + d_slot + d_role + d_repeat + d_invalid) / 6.0


def _xpath_to_soup_path(xpath: str) -> list[tuple[str, int]]:
    """Parse an absolute XPath into ``(tag, 1-based index)`` steps."""
    result = []
    for part in xpath.strip("/").split("/"):
        match = re.fullmatch(r"([a-zA-Z0-9_-]+)(?:\[([1-9]\d*)\])?", part)
        if not match:
            raise ValueError(f"Unsupported DOM XPath: {xpath}")
        result.append((match.group(1).lower(), int(match.group(2) or 1)))
    return result


def _find_subtree(soup: BeautifulSoup, xpath: str) -> Tag:
    """Locate the element addressed by ``xpath`` in a parsed document.

    Absolute positional paths and ``//*[@id="..."]`` anchors are supported.

    Raises:
        ValueError: If the element is missing or the id is ambiguous.
    """
    match = re.fullmatch(r"//\*\[@id=([\"'])(.*?)\1\]", xpath)
    if match:
        nodes = soup.find_all(id=match.group(2))
        if len(nodes) != 1:
            raise ValueError(f"DOM anchor is missing or ambiguous: {xpath}")
        return nodes[0]
    current = soup
    for tag, index in _xpath_to_soup_path(xpath):
        children = current.find_all(tag, recursive=False)
        if index > len(children):
            raise ValueError(f"DOM anchor not found: {xpath}")
        current = children[index - 1]
    return current


def extract_subtree_html(full_html: str, hole_xpath: str) -> str:
    """Return the outer HTML of the subtree at ``hole_xpath``."""
    return str(_find_subtree(BeautifulSoup(full_html, "html.parser"), hole_xpath))


def _replace_inner(node: Tag, new_inner_html: str) -> None:
    """Replace the children of ``node`` with the fragment ``new_inner_html``."""
    fragment = BeautifulSoup(new_inner_html, "html.parser")
    if fragment.html or fragment.body:
        raise ValueError("A local candidate must be an HTML fragment, not a full page")
    node.clear()
    for child in list(fragment.contents):
        node.append(child.extract())


def replace_subtree(full_html: str, hole_xpath: str, new_inner_html: str) -> str:
    """Return ``full_html`` with the inner HTML of one hole replaced."""
    return compose(full_html, {hole_xpath: new_inner_html})


def _visual_similarity(a_bytes: bytes, b_bytes: bytes) -> float:
    """Pixel-level visual similarity of two screenshots in ``[0, 1]``.

    Both images are resized to 256x192 and compared as ``1 - 4 * MSE`` on RGB values
    scaled to ``[0, 1]``, clipped at zero.
    """
    a = Image.open(io.BytesIO(a_bytes)).convert("RGB").resize((256, 192))
    b = Image.open(io.BytesIO(b_bytes)).convert("RGB").resize((256, 192))
    a_arr = np.array(a, dtype=float) / 255.0
    b_arr = np.array(b, dtype=float) / 255.0
    mse = np.mean((a_arr - b_arr) ** 2)
    return max(0.0, 1.0 - mse * 4)


def _coverage_f1(overlap: float, total_a: float, total_b: float) -> float:
    """F1 score from an overlap and two set sizes (1 when both are empty)."""
    total = total_a + total_b
    return 2 * overlap / total if total else 1.0


def _layout_f1(gy_sig: RenderSignature, gx_sig: RenderSignature) -> float:
    """Layout-relation F1 between a generated and a target signature."""
    generated, target = _matched_relation_sets(gy_sig, gx_sig)
    return _coverage_f1(len(generated & target), len(generated), len(target))


def _slot_f1(gy_sig: RenderSignature, gx_sig: RenderSignature) -> float:
    """Content-slot coverage F1 between a generated and a target signature."""
    keys = set(gy_sig.slots) | set(gx_sig.slots)
    overlap = sum(min(gy_sig.slots.get(k, 0), gx_sig.slots.get(k, 0)) for k in keys)
    return _coverage_f1(overlap, sum(gy_sig.slots.values()), sum(gx_sig.slots.values()))


def _role_f1(gy_sig: RenderSignature, gx_sig: RenderSignature) -> float:
    """Semantic-role F1 between a generated and a target signature."""
    return _coverage_f1(len(gy_sig.roles & gx_sig.roles), len(gy_sig.roles), len(gx_sig.roles))


def signature_from_graph(
    graph: StructureGraph, width: int, height: int, viewport: Optional[dict] = None,
) -> RenderSignature:
    """Build a signature from a structure graph.

    Boxes are normalized by ``width`` and ``height`` and the repeat entry describes
    the largest repeat group. Invalid-state counts start at zero; callers fill them
    in when a render trace is available.
    """
    slot_types = {"text": "text_block", "button": "button", "image": "image",
                  "input": "input", "icon": "icon_group"}
    groups = [node for node in graph.nodes if node.node_type == "repeat_group"]
    group = max(groups, key=lambda node: node.repeat_count, default=None)
    return RenderSignature(
        boxes=[{"x": n.bbox.x / width, "y": n.bbox.y / height,
                "w": n.bbox.w / width, "h": n.bbox.h / height,
                "type": n.node_type, "node_id": n.node_id} for n in graph.nodes],
        relations={_canonical_relation(edge.src, edge.dst, edge.rel) for edge in graph.edges},
        slots={key: sum(n.node_type == kind for n in graph.nodes) for key, kind in slot_types.items()},
        roles={n.role for n in graph.nodes if n.role},
        repeat={"count": group.repeat_count if group else 1,
                "direction": group.repeat_direction if group else ""},
        invalid={"overlap": 0, "overflow": 0, "hidden_text": 0, "unclickable": 0},
        viewport=viewport,
    )


def score_q(
    candidate_html: str,
    target_screenshot_bytes: bytes,
    target_sig: RenderSignature,
    dom_info: Optional[dict] = None,
) -> float:
    """Structure-oriented page score ``Q`` used to rank candidates.

    The score is 0 when the rendered page is in an invalid state: no visible content,
    unclickable interactive elements, severe overlap, excessive overflow or large
    hidden text regions. Otherwise it is the mean of visual similarity,
    layout-relation F1, slot-coverage F1 and role-consistency F1 against the target.

    Args:
        candidate_html: Complete candidate page.
        target_screenshot_bytes: Image bytes of the target screenshot.
        target_sig: Signature of the target structure graph.
        dom_info: Optional render trace of the candidate, to avoid rendering twice.

    Returns:
        A score in ``[0, 1]``. Rendering or scoring failures yield 0.
    """
    try:
        with Image.open(io.BytesIO(target_screenshot_bytes)) as image:
            width, height = image.size
        viewport = target_sig.viewport or {"width": width, "height": min(height, 900)}
        if dom_info is None:
            dom_info = render_html_and_collect_dom(candidate_html, viewport=viewport)
        candidate_bytes = base64.b64decode(dom_info["screenshot_b64"])
        elements = dom_info["elements"]
        # Hard validity checks: an invalid render scores zero.
        content = [el for el in elements if el.get("visible", True) and
                   el.get("tag") not in ("html", "body", "script", "style", "noscript", "template") and
                   (el.get("own_text", el.get("text", "")).strip() or
                    el.get("tag") in ("img", "svg", "input", "button", "canvas", "video"))]
        if not content:
            return 0.0
        invalid = browser_render.collect_invalid_states(elements)
        invalid = {key: max(value, dom_info.get("invalid", {}).get(key, 0))
                   for key, value in invalid.items()}
        if invalid.get("unclickable", 0) or invalid.get("overlap", 0) >= 3:
            return 0.0
        visible_count = sum(el.get("visible", True) for el in elements)
        if invalid.get("overflow", 0) > max(2, visible_count // 5):
            return 0.0
        graph = build_structure_graph(elements, viewport_w=width)
        full_sig = signature_from_graph(graph, width, height, viewport)
        clipped = {el.get("xpath") for el in elements if el.get("text_clipped")}
        readable_text = sum(n.node_type == "text_block" and n.dom_xpath not in clipped for n in graph.nodes)
        large_hidden_text = any(
            el.get("own_text", el.get("text", "")).strip() and
            (el.get("text_clipped") or el.get("hidden_reason") in ("opacity", "visibility", "geometry")) and
            el.get("bbox", {}).get("w", 0) * el.get("bbox", {}).get("h", 0) >= width * height * 0.1
            for el in elements if el.get("tag") not in ("html", "body", "script", "style", "noscript", "template")
        )
        target_text = target_sig.slots.get("text", 0)
        if ((invalid.get("hidden_text", 0) >= 3 or large_hidden_text) and
                target_text > 0 and readable_text * 2 <= target_text):
            return 0.0
        # Equal-weight mean of the four structure-oriented terms.
        V = _visual_similarity(candidate_bytes, target_screenshot_bytes)
        L = _layout_f1(full_sig, target_sig)
        S = _slot_f1(full_sig, target_sig)
        R = _role_f1(full_sig, target_sig)
        return (V + L + S + R) / 4.0
    except Exception:
        return 0.0


# Defaults: candidates per hole, candidates kept per hole and clustering distance threshold.
_K = 8
_L_C = 3
_CLUSTER_DIST_THR = 0.3


@dataclass
class Candidate:
    """A local repair candidate for one DOM hole; ``s0`` is the no-op."""

    cand_id: str
    inner_html: str
    hypothesis: str
    signature: Optional[RenderSignature] = None
    q_score: float = 0.0
    cluster_id: int = -1


def generate_candidates_for_hole(
    full_html: str,
    hole: DOMHole,
    mismatch_descriptions: list[str],
    target_screenshot_b64_url: str,
    api_generate_fn,
    K: int = _K,
) -> list[Candidate]:
    """Generate up to ``K`` local candidates for a hole.

    The first candidate ``s0`` is the no-op that keeps the original subtree. Each of
    the remaining ``K - 1`` candidates follows one repair hypothesis; hypotheses
    conditioned on the mismatch type come first, followed by generic layout
    hypotheses. Failed generations are skipped.

    Args:
        full_html: Page that contains the hole.
        hole: Hole to repair.
        mismatch_descriptions: Descriptions of the mismatches covered by the hole.
        target_screenshot_b64_url: Target screenshot as a ``data:`` URL.
        api_generate_fn: Callable with the keyword interface of
            ``api_client.generate_repair_candidate``.
        K: Number of candidates including the no-op.
    """
    if K < 1:
        raise ValueError("K must be at least 1")
    root = _find_subtree(BeautifulSoup(full_html, "html.parser"), hole.xpath)
    original_subtree = str(root)
    mismatch_str = "; ".join(mismatch_descriptions) if mismatch_descriptions else "structural mismatch"

    # Hypotheses are conditioned on the mismatch types named in the description.
    mismatch_lower = mismatch_str.lower()

    has_repeat = "repeat" in mismatch_lower or "count" in mismatch_lower
    has_direction = "direction" in mismatch_lower or "row" in mismatch_lower or "column" in mismatch_lower
    has_geometry = "geometry" in mismatch_lower or "size" in mismatch_lower or "position" in mismatch_lower
    has_missing = "missing" in mismatch_lower
    has_extra = "extra" in mismatch_lower

    conditioned: list[str] = []

    if has_repeat or has_direction:
        conditioned += [
            "Fix repeat direction: implement as CSS flexbox row (display:flex; flex-direction:row; gap:1rem)",
            ("Fix repeat direction: implement as CSS grid with auto-fit columns "
             "(display:grid; grid-template-columns:repeat(auto-fit,minmax(200px,1fr)); gap:1rem)"),
            "Fix repeat count: add or remove repeated card elements so the count matches the target screenshot",
            "Implement as vertically stacked flex column (display:flex; flex-direction:column; gap:0.75rem)",
        ]
    if has_geometry:
        conditioned += [
            "Fix element sizing: ensure width/height match the target proportions using percentage-based sizing",
            "Fix alignment: apply consistent justify-content and align-items to the parent flex container",
        ]
    if has_missing:
        conditioned += [
            "Restore the missing visual region: add a container matching the target's spatial extent",
            "Restore missing interactive slot (button/link) within the correct parent region",
        ]
    if has_extra:
        conditioned += [
            "Remove extra elements that do not appear in the target screenshot",
            "Merge or consolidate extra sibling elements into a single representative block",
        ]

    generic = [
        "Implement as CSS flexbox row (display:flex; flex-direction:row)",
        "Implement as CSS grid (display:grid; grid-template-columns:repeat(auto-fit,minmax(200px,1fr)))",
        "Implement as vertically stacked flex column (display:flex; flex-direction:column)",
        "Implement as semantic repeated cards with consistent gap",
        "Restore missing interactive slot (button/link) in the correct parent region",
        "Fix repeat count to match target and align items consistently",
        "Implement as responsive grid with correct number of columns",
    ]
    hypotheses = list(dict.fromkeys(conditioned + generic))[: K - 1]
    candidates = [Candidate("s0", root.decode_contents(), "no-op: preserve original subtree")]

    for i, hyp in enumerate(hypotheses):
        try:
            gen_inner = api_generate_fn(
                full_html=full_html,
                hole_xpath=hole.xpath,
                original_subtree_html=original_subtree,
                target_screenshot_b64_url=target_screenshot_b64_url,
                mismatch_description=mismatch_str,
                hypothesis=hyp,
            )
            candidates.append(Candidate(
                cand_id=f"s{i+1}",
                inner_html=gen_inner,
                hypothesis=hyp,
            ))
        except Exception as e:
            print(f"  [repair] candidate {i+1} failed: {type(e).__name__}")

    return candidates


def render_and_score_candidates(
    candidates: list[Candidate],
    full_html: str,
    hole: DOMHole,
    target_screenshot_bytes: bytes,
    target_sig: RenderSignature,
) -> list[Candidate]:
    """Render every candidate in the full-page context and score it.

    Each candidate receives its local signature and its page score ``Q``. Candidates
    that fail to render, or that remove or hide the hole root, are dropped; the no-op
    is always kept.
    """
    viewport = target_sig.viewport
    if viewport is None:
        with Image.open(io.BytesIO(target_screenshot_bytes)) as image:
            viewport = {"width": image.width, "height": min(image.height, 900)}
    valid = []
    for cand in candidates:
        try:
            patched_html = (full_html if cand.cand_id == "s0"
                            else replace_subtree(full_html, hole.xpath, cand.inner_html))
            dom_info = render_html_and_collect_dom(patched_html, viewport=viewport)
            cand.signature = extract_signature(dom_info["elements"], hole.xpath)
            if not cand.signature.boxes:
                raise ValueError("Candidate removed or hid its DOM anchor")
            cand.q_score = score_q(patched_html, target_screenshot_bytes, target_sig, dom_info=dom_info)
            valid.append(cand)
        except Exception as e:
            print(f"  [repair] render failed for {cand.cand_id}: {type(e).__name__}")
            cand.signature = None
            cand.q_score = 0.0
            if cand.cand_id == "s0":
                valid.append(cand)
    return valid


def cluster_candidates(
    candidates: list[Candidate],
    dist_thr: float = _CLUSTER_DIST_THR,
) -> list[Candidate]:
    """Cluster candidates by rendered behavior.

    Average-linkage agglomerative clustering is applied to the pairwise
    render-structure distances and cut at ``dist_thr``. A candidate without a
    signature is at distance 1 from every other candidate.
    """
    n = len(candidates)
    if n <= 1:
        for c in candidates:
            c.cluster_id = 0
        return candidates

    dist_mat = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            if candidates[i].signature and candidates[j].signature:
                d = render_distance(candidates[i].signature, candidates[j].signature)
            else:
                d = 1.0
            dist_mat[i, j] = dist_mat[j, i] = d

    condensed = squareform(dist_mat)
    Z = linkage(condensed, method="average")
    labels = fcluster(Z, t=dist_thr, criterion="distance")
    for i, c in enumerate(candidates):
        c.cluster_id = int(labels[i])
    return candidates


def _cluster_representatives(candidates: list[Candidate]) -> dict[int, Candidate]:
    """Return the highest-scoring candidate of every cluster."""
    representatives = {}
    for candidate in candidates:
        previous = representatives.get(candidate.cluster_id)
        if previous is None or candidate.q_score > previous.q_score:
            representatives[candidate.cluster_id] = candidate
    return representatives


def select_representatives(
    candidates: list[Candidate],
    L_c: int = _L_C,
) -> list[Candidate]:
    """Keep at most ``L_c`` candidates for a hole.

    The no-op is always retained; the remaining slots go to the cluster
    representatives with the highest page scores.
    """
    if L_c < 1:
        raise ValueError("L_c must be at least 1")
    no_op = next((c for c in candidates if c.cand_id == "s0"), None)
    reps = [no_op] if no_op else []
    cluster_reps = _cluster_representatives([c for c in candidates if c.cand_id != "s0"])
    ranked = sorted(cluster_reps.values(), key=lambda c: c.q_score, reverse=True)
    return reps + ranked[:L_c - len(reps)]


def compute_repair_uncertainty(
    candidates: list[Candidate],
    reps: list[Candidate],
) -> float:
    """Repair uncertainty ``U_v`` of a hole.

    ``U_v`` is the expected render-structure distance between the representative of
    the best cluster and the representative of a cluster drawn with probability
    proportional to its size. A large value means that the candidates disagree on
    the rendered behavior; a small value means that they collapse to one behavior.
    """
    if not candidates:
        return 0.0
    cluster_reps = _cluster_representatives(candidates)
    best = max(cluster_reps.values(), key=lambda c: c.q_score)
    distances = {
        cid: render_distance(best.signature, rep.signature)
        if best.signature and rep.signature else 0.0
        for cid, rep in cluster_reps.items()
    }
    return sum(distances[c.cluster_id] for c in candidates) / len(candidates)


def compose(full_html: str, hole_reps: dict[str, str]) -> str:
    """Apply several hole replacements at once and return the resulting page.

    Args:
        full_html: Page to patch.
        hole_reps: Mapping from hole XPath to replacement inner HTML.

    Raises:
        ValueError: If two holes overlap or a hole cannot be located.
    """
    if not hole_reps:
        return full_html

    soup = BeautifulSoup(full_html, "html.parser")

    replacements = [(_find_subtree(soup, xpath), inner) for xpath, inner in hole_reps.items()]
    for i, (node, _) in enumerate(replacements):
        for other, _ in replacements[i + 1:]:
            if node is other or any(p is other for p in node.parents) or any(p is node for p in other.parents):
                raise ValueError("Cannot compose overlapping DOM holes")
    changed = False
    for node, inner in replacements:
        if node.decode_contents() != inner:
            _replace_inner(node, inner)
            changed = True
    return str(soup) if changed else full_html


def global_rerank(
    full_html: str,
    holes: list[DOMHole],
    reps_per_hole: list[list[Candidate]],
    target_screenshot_bytes: bytes,
    target_sig: RenderSignature,
    baseline_html: Optional[str] = None,
) -> str:
    """Select the best page from the Partial DOM candidate set.

    Every combination of retained candidates, one per hole, is composed into a full
    page and scored with ``Q``. The baseline page takes part in the comparison, so
    the returned page never scores below it.
    """
    if len(holes) != len(reps_per_hole):
        raise ValueError("Each DOM hole must have its own representative list")
    best_html = full_html if baseline_html is None else baseline_html
    best_q = score_q(best_html, target_screenshot_bytes, target_sig)

    for combo in itertools.product(*reps_per_hole):
        hole_reps = {hole.xpath: cand.inner_html for hole, cand in zip(holes, combo) if cand.cand_id != "s0"}
        try:
            candidate_html = compose(full_html, hole_reps)
            if candidate_html == full_html:
                continue
            q = score_q(candidate_html, target_screenshot_bytes, target_sig)
        except (ValueError, TypeError):
            continue
        if q > best_q:
            best_q = q
            best_html = candidate_html

    return best_html
