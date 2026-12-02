"""Attribution uncertainty: from structural mismatches to candidate DOM holes.

``match_graphs`` aligns the target structure graph ``G_x`` with the DOM-anchored
graph ``G_y`` of the generated page and reports missing nodes, extra nodes,
geometry mismatches and relation mismatches. ``propose_holes`` maps every mismatch
to a small set of plausible DOM subtrees ("holes") and selects a compact subset by
greedy set cover, so the error location is kept as a search space instead of a
single guess.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional, List, Set
import re
from scipy.optimize import linear_sum_assignment
from structure_graph import (
    StructureGraph, StructNode, BBox, _dom_parent_map, _xpath_parent, _contains, _valid_bbox, _is_layout,
)


@dataclass
class Mismatch:
    """A structural inconsistency between ``G_x`` and ``G_y``.

    ``kind`` is ``missing_node``, ``extra_node``, ``geometry`` or ``relation``.
    ``target_node_id`` and ``gen_node_ids`` name the nodes involved in ``G_x`` and
    ``G_y``; ``detail`` is a short description passed to the repair model.
    """

    mismatch_id: str
    kind: str
    target_node_id: Optional[str] = None
    gen_node_ids: List[str] = field(default_factory=list)
    detail: str = ""


# Minimum IoU for a node match and the coarse-to-fine order in which types are matched.
_IOU_MATCH_THR = 0.3
_TYPE_PRIORITY = ["section", "container", "repeat_group", "card",
                  "text_block", "button", "image", "input", "icon_group"]


def _bbox_iou(a: BBox, b: BBox) -> float:
    """Intersection over union of two boxes (0 for degenerate boxes)."""
    if not _valid_bbox(a) or not _valid_bbox(b):
        return 0.0
    inter = max(0, min(a.x2, b.x2) - max(a.x, b.x)) * max(0, min(a.y2, b.y2) - max(a.y, b.y))
    return inter / (a.area + b.area - inter) if inter else 0.0


def _match_pairs(gx: StructureGraph, gy: StructureGraph) -> list[tuple[StructNode, StructNode]]:
    """Match target nodes to generated nodes of the same type.

    Types are processed from coarse to fine, sections first. Within a type the
    assignment is solved with the Hungarian algorithm, maximizing first the number of
    pairs whose IoU exceeds 0.3 and then their total IoU. A target node inside an
    already matched section may only be paired with generated nodes inside the
    matched counterpart, which makes the matching hierarchical.
    """
    def sort_key(n):
        tp = _TYPE_PRIORITY.index(n.node_type) if n.node_type in _TYPE_PRIORITY else 99
        return tp, -n.bbox.area, n.bbox.y, n.bbox.x, n.node_id

    pairs = []
    x_nodes = sorted(gx.nodes, key=sort_key)
    y_nodes = sorted(gy.nodes, key=sort_key)
    for node_type in dict.fromkeys(n.node_type for n in x_nodes):
        targets = [n for n in x_nodes if n.node_type == node_type]
        generated = [n for n in y_nodes if n.node_type == node_type]
        if not generated:
            continue
        # One zero-cost dummy column per target lets a target stay unmatched.
        costs = [[1.0] * len(generated) + [0.0] * len(targets) for _ in targets]
        # The bonus makes the assignment prefer more valid pairs over a higher total IoU.
        cardinality_bonus = min(len(targets), len(generated)) + 1
        for i, xn in enumerate(targets):
            parents = [(a, b) for a, b in pairs if a.node_type == "section" and
                       a.bbox.area > xn.bbox.area and _contains(a.bbox, xn.bbox)]
            parent = min(parents, key=lambda p: p[0].bbox.area, default=None)
            for j, yn in enumerate(generated):
                if parent and not _contains(parent[1].bbox, yn.bbox):
                    continue
                score = _bbox_iou(xn.bbox, yn.bbox)
                if score > _IOU_MATCH_THR:
                    costs[i][j] = -(cardinality_bonus + score)
        rows, cols = linear_sum_assignment(costs)
        for i, j in zip(rows, cols):
            if j < len(generated) and costs[i][j] < 0:
                pairs.append((targets[i], generated[j]))
    return pairs


def match_graphs(gx: StructureGraph, gy: StructureGraph) -> List[Mismatch]:
    """Compare ``G_x`` with ``G_y`` and list their structural mismatches.

    Unmatched target nodes become ``missing_node`` and unmatched generated nodes
    ``extra_node`` mismatches. For matched pairs, a ``geometry`` mismatch is reported
    when width or height differs by more than 30% or the center moves by more than
    50 px, and ``relation`` mismatches are reported for a different repeat direction,
    repeat count or set of pairwise layout relations.
    """
    mismatches: List[Mismatch] = []

    def add(kind, target=None, generated=None, detail=""):
        mismatches.append(Mismatch(f"m{len(mismatches) + 1}", kind, target, generated or [], detail))

    pairs = _match_pairs(gx, gy)
    matched_x = {a.node_id for a, _ in pairs}
    matched_y = {b.node_id for _, b in pairs}
    for xn in gx.nodes:
        if xn.node_id not in matched_x:
            add("missing_node", xn.node_id, detail=f"Target {xn.node_type} has no generated match.")
    for yn in gy.nodes:
        if yn.node_id not in matched_y:
            add("extra_node", generated=[yn.node_id], detail=f"Generated {yn.node_type} has no target match.")
    for xn, yn in pairs:
        w_ratio = abs(xn.bbox.w - yn.bbox.w) / max(xn.bbox.w, 1)
        h_ratio = abs(xn.bbox.h - yn.bbox.h) / max(xn.bbox.h, 1)
        if (w_ratio > 0.3 or h_ratio > 0.3 or abs(xn.bbox.cx - yn.bbox.cx) > 50 or
                abs(xn.bbox.cy - yn.bbox.cy) > 50):
            add("geometry", xn.node_id, [yn.node_id],
                f"Geometry mismatch: target {xn.bbox.w:.0f}x{xn.bbox.h:.0f} "
                f"vs generated {yn.bbox.w:.0f}x{yn.bbox.h:.0f}.")
        if xn.repeat_direction and xn.repeat_direction != yn.repeat_direction:
            add("relation", xn.node_id, [yn.node_id],
                f"Repeat direction mismatch: target={xn.repeat_direction}, generated={yn.repeat_direction or 'none'}.")
        if xn.repeat_count > 1 and xn.repeat_count != yn.repeat_count:
            add("relation", xn.node_id, [yn.node_id],
                f"Repeat count mismatch: target={xn.repeat_count}, generated={yn.repeat_count}.")

    # Compare the layout relations between every two matched pairs.
    symmetric = {"same_row", "same_col", "aligned_left", "aligned_center", "similar_size", "repeat"}

    def relations(graph):
        result = {}
        for edge in graph.edges:
            src, dst, rel = edge.src, edge.dst, edge.rel
            if rel == "below":
                src, dst, rel = dst, src, "above"
            if rel in symmetric:
                src, dst = sorted((src, dst))
            result.setdefault((src, dst), set()).add(rel)
        return result

    xr, yr = relations(gx), relations(gy)

    def pair_relations(index, a, b):
        forward = index.get((a, b), set())
        backward = index.get((b, a), set())
        return ({(rel, 0 if rel in symmetric else 1) for rel in forward} |
                {(rel, 0 if rel in symmetric else -1) for rel in backward})

    for i, (xa, ya) in enumerate(pairs):
        for xb, yb in pairs[i + 1:]:
            expected = pair_relations(xr, xa.node_id, xb.node_id)
            actual = pair_relations(yr, ya.node_id, yb.node_id)
            if expected != actual:
                add("relation", xa.node_id, [ya.node_id, yb.node_id],
                    f"Relations to target {xb.node_id}: target={sorted(expected)}, generated={sorted(actual)}.")
    return mismatches


def _ancestor_chain(xpath: str, parents: dict[str, str]) -> List[str]:
    """Return ``xpath`` followed by its ancestors, nearest first."""
    chain, seen = [], set()
    while xpath and xpath not in seen:
        chain.append(xpath)
        seen.add(xpath)
        xpath = parents.get(xpath) or _xpath_parent(xpath)
    return chain


def layout_lca(xpaths: List[str], dom_elements: List[dict]) -> Optional[str]:
    """Return the layout-controlling lowest common ancestor of the given XPaths.

    The plain lowest common ancestor is lifted to its nearest ancestor (itself
    included) that controls layout. If there is none, the plain LCA is returned.
    """
    if not xpaths:
        return None
    parents = _dom_parent_map(dom_elements)
    el_map = {el["xpath"]: el for el in dom_elements if el.get("xpath")}
    chains = [_ancestor_chain(xp, parents) for xp in xpaths]
    common = set(chains[0]).intersection(*(set(c) for c in chains[1:]))
    lca = next((xp for xp in chains[0] if xp in common), None)
    if not lca:
        return None
    return next((xp for xp in _ancestor_chain(lca, parents) if _is_layout(el_map.get(xp, {}))), lca)


@dataclass
class DOMHole:
    """A replaceable DOM subtree proposed as a repair location."""

    hole_id: str
    xpath: str
    covered_mismatch_ids: Set[str] = field(default_factory=set)
    bbox: Optional[BBox] = None


# Default page area, the legal hole area as a fraction of the page, and the minimum
# share of mismatches the selected holes must cover before the global fallback is used.
_PAGE_AREA = 1440 * 900
_MIN_AREA_RATIO = 0.01
_MAX_AREA_RATIO = 0.50
_COVER_THRESHOLD = 0.6


def propose_holes(
    mismatches: List[Mismatch],
    gx: StructureGraph,
    gy: StructureGraph,
    dom_elements: List[dict],
    max_holes: int = 3,
    page_size: Optional[dict] = None,
) -> List[DOMHole]:
    """Select a compact set of DOM holes that explains the mismatches.

    Candidate holes depend on the mismatch kind:

    * relation: the LayoutLCA of the involved anchors, its nearest layout parent and
      its major wrapper children;
    * missing node: the anchor of the smallest matched region enclosing the target
      node, and the nearest layout parent of that anchor;
    * extra node: the nearest legal ancestor of the extra node;
    * geometry: the anchor of the matched node and its nearest layout parent.

    A hole is legal when it is visible, is not ``html``, ``body`` or a global root
    wrapper, and covers between 1% and 50% of the page area. Elements whose inline
    style pins layout properties with ``!important`` cannot be repaired by rewriting
    their content, so layout mismatches are moved to their nearest legal ancestor.

    Holes are selected greedily by the number of mismatches they newly cover. Ties
    favor the LayoutLCA of a relation mismatch, then the smaller area and the smaller
    number of children. Selected holes never nest.

    Args:
        mismatches: Output of ``match_graphs``.
        gx: Target structure graph.
        gy: DOM-anchored graph of the generated page.
        dom_elements: Element records of the generated page.
        max_holes: Maximum number of holes ``B``.
        page_size: Optional ``{"width", "height"}`` used for the area ratios. By
            default the larger of the ``<body>`` box and 1440x900 is used.

    Returns:
        The selected holes, or an empty list when they cover less than 60% of the
        mismatches, in which case the caller falls back to full-page regeneration.
    """
    if not mismatches or max_holes <= 0:
        return []
    el_map = {el["xpath"]: el for el in dom_elements if el.get("xpath")}
    parents = _dom_parent_map(dom_elements)
    children = {}
    for child, parent in parents.items():
        children.setdefault(parent, []).append(child)

    def get_bbox(xp):
        el = el_map.get(xp)
        if not el:
            return None
        b = el.get("bbox", {})
        return BBox(b.get("x", 0), b.get("y", 0), b.get("w", 0), b.get("h", 0))

    if page_size is not None:
        page_box = BBox(0, 0, page_size.get("width", 0), page_size.get("height", 0))
        if not _valid_bbox(page_box):
            raise ValueError("page_size width and height must be finite and positive")
        page_area = page_box.area
    else:
        body_boxes = [get_bbox(xp) for xp, el in el_map.items() if el.get("tag", "").lower() == "body"]
        page_area = max(_PAGE_AREA, max((b.area for b in body_boxes if b and _valid_bbox(b)), default=0))

    # html, body, or a single child of body that spans almost the whole page.
    def is_root_wrapper(xp):
        el = el_map.get(xp, {})
        tag = el.get("tag", "").lower()
        absolute_tag = xp.rsplit("/", 1)[-1].split("[", 1)[0].lower() if not xp.startswith("//") else ""
        if tag in ("html", "body") or absolute_tag in ("html", "body") or xp.lower() in ("//html", "//body"):
            return True
        parent = parents.get(xp)
        parent_el = el_map.get(parent, {})
        box = get_bbox(xp)
        return bool(parent_el.get("tag", "").lower() == "body" and box and
                    box.area >= page_area * 0.9 and len(children.get(parent, [])) == 1)

    # Replaceability constraints: visible, not a root wrapper, 1%-50% of the page area.
    def legal(xp):
        box = get_bbox(xp)
        return bool(box and _valid_bbox(box) and el_map[xp].get("visible", True) and
                    not is_root_wrapper(xp) and
                    _MIN_AREA_RATIO <= box.area / page_area <= _MAX_AREA_RATIO)

    def nearest_layout_parent(xp):
        for parent in _ancestor_chain(xp, parents)[1:]:
            if _is_layout(el_map.get(parent, {})) and legal(parent):
                return parent
        return None

    def ancestor(a, b):
        return a in _ancestor_chain(b, parents)

    # True if the inline style pins a layout property with !important.
    def layout_locked(xp):
        style = el_map.get(xp, {}).get("inline_style") or ""
        properties = (
            r"display|flex(?:-(?:direction|wrap|flow|grow|shrink|basis))?|order|"
            r"grid(?:-[a-z-]+)?|(?:min-|max-)?(?:width|height|inline-size|block-size)|"
            r"(?:row-|column-)?gap|position|top|right|bottom|left|inset(?:-[a-z-]+)?|"
            r"(?:margin|padding)(?:-[a-z-]+)?|(?:align|justify|place)-(?:items|content|self)|"
            r"box-sizing|float|clear|overflow(?:-[xy])?|transform|translate|rotate|scale"
        )
        return bool(re.search(
            rf"(?:^|;)\s*(?:{properties})\s*:[^;]*!\s*important\s*(?:;|$)",
            style, re.IGNORECASE,
        ))

    def nearest_legal_parent(xp):
        return next((parent for parent in _ancestor_chain(xp, parents)[1:]
                     if legal(parent) and not layout_locked(parent)), None)

    candidates, preferred = {}, set()
    mismatch_anchors, locked_roots = {}, {}
    layout_mismatches = {m.mismatch_id for m in mismatches if m.kind in ("relation", "geometry")}
    extra_mismatches = {m.mismatch_id for m in mismatches if m.kind == "extra_node"}

    # An extra node can only be removed from a strict ancestor. A layout mismatch needs an
    # unlocked hole that lies strictly above every locked anchor.
    def editable(xp, mid):
        if mid in extra_mismatches:
            return all(xp != anchor and ancestor(xp, anchor)
                       for anchor in mismatch_anchors.get(mid, []))
        return (mid not in layout_mismatches or
                (not layout_locked(xp) and all(root != xp and ancestor(xp, root)
                 for root in locked_roots.get(mid, []))))

    def add(xp, mid, prefer=False):
        if xp and mid in layout_mismatches and layout_locked(xp):
            xp = nearest_legal_parent(xp)
        if not xp or not legal(xp) or not editable(xp, mid):
            return
        if xp not in candidates:
            candidates[xp] = DOMHole(f"h{len(candidates) + 1}", xp, bbox=get_bbox(xp))
        candidates[xp].covered_mismatch_ids.add(mid)
        if prefer:
            preferred.add(xp)

    # Map every mismatch to its plausible DOM holes.
    pairs = _match_pairs(gx, gy)
    for m in mismatches:
        gen_nodes = [gy.node_by_id(nid) for nid in m.gen_node_ids]
        xpaths = list(dict.fromkeys(n.dom_xpath for n in gen_nodes if n and n.dom_xpath))
        if m.mismatch_id in layout_mismatches:
            locked_roots[m.mismatch_id] = [xp for xp in xpaths if layout_locked(xp)]
        if m.kind == "relation":
            anchors = []
            for node in gen_nodes:
                if not node:
                    continue
                members = [gy.node_by_id(nid) for nid in node.repeat_members]
                paths = [n.dom_xpath for n in members if n and n.dom_xpath]
                anchors.extend(paths or ([node.dom_xpath] if node.dom_xpath else []))
            xpaths = list(dict.fromkeys(anchors))
        if m.kind == "missing_node" and m.target_node_id:
            target = gx.node_by_id(m.target_node_id)
            enclosing = [(a, b) for a, b in pairs if target and a.node_id != target.node_id and
                         a.node_type in ("section", "container", "card", "repeat_group") and
                         _contains(a.bbox, target.bbox) and b.dom_xpath]
            parent = min(enclosing, key=lambda p: (p[0].bbox.area, p[0].node_id), default=None)
            xpaths = [parent[1].dom_xpath] if parent else []
        mismatch_anchors[m.mismatch_id] = xpaths
        if m.kind == "relation":
            lca = layout_lca(xpaths, dom_elements)
            if lca and layout_locked(lca) and lca not in locked_roots[m.mismatch_id]:
                locked_roots[m.mismatch_id].append(lca)
            add(lca, m.mismatch_id, prefer=True)
            if lca:
                add(nearest_layout_parent(lca), m.mismatch_id)
                wrappers = [xp for xp in children.get(lca, []) if legal(xp) and
                            el_map.get(xp, {}).get("tag") in ("div", "section", "ul", "ol", "article", "main") and
                            all(ancestor(xp, anchor) for anchor in xpaths) and
                            get_bbox(xp).area >= get_bbox(lca).area * 0.5]
                for xp in wrappers:
                    add(xp, m.mismatch_id)
        else:
            for xp in xpaths:
                if m.kind == "extra_node":
                    parent = next((p for p in _ancestor_chain(xp, parents)[1:] if legal(p)), None)
                    add(parent, m.mismatch_id)
                else:
                    add(xp, m.mismatch_id)
                    if m.kind in ("geometry", "missing_node"):
                        add(nearest_layout_parent(xp), m.mismatch_id)

    # A hole also explains every mismatch whose anchors all lie inside it.
    for candidate in candidates.values():
        for mid, anchors in mismatch_anchors.items():
            if anchors and editable(candidate.xpath, mid) and all(ancestor(candidate.xpath, xp) for xp in anchors):
                candidate.covered_mismatch_ids.add(mid)

    # Greedy set cover: repeatedly take the hole that explains the most uncovered mismatches.
    selected, covered = [], set()
    for _ in range(max_holes):
        available = [c for c in candidates.values() if c not in selected and
                     not any(ancestor(c.xpath, s.xpath) or ancestor(s.xpath, c.xpath) for s in selected)]

        def rank(c):
            gain = len(c.covered_mismatch_ids - covered)
            coupling = len(children.get(c.xpath, []))
            return -gain, c.xpath not in preferred, c.bbox.area, coupling, c.xpath

        best = min(available, key=rank, default=None)
        if best is None or not best.covered_mismatch_ids - covered:
            break
        selected.append(best)
        covered.update(best.covered_mismatch_ids)
    # Too little coverage means the page is unsuitable for local repair.
    total = {m.mismatch_id for m in mismatches}
    return selected if len(covered) / len(total) >= _COVER_THRESHOLD else []
