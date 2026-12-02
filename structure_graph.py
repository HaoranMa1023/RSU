"""Render structure graphs.

A structure graph ``G = (N, E)`` abstracts a rendered page into visual nodes
(section, container, repeat group, card, text block, button, image, input and icon
group) and pairwise layout relations (inside, same row, same column, above, aligned
left, aligned center, similar size and repeat).

``build_structure_graph`` builds the DOM-anchored graph ``G_y`` of a generated page
from the element records collected in the browser; every node keeps the XPath of
the DOM subtree that produced it. ``populate_graph_relations`` derives repeat groups
and relations from node geometry and is shared with the target-side graph ``G_x``,
whose nodes come from a screenshot parser.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional, List
import math


@dataclass
class BBox:
    """Axis-aligned bounding box in page pixels with a top-left origin."""

    x: float
    y: float
    w: float
    h: float

    @property
    def cx(self): return self.x + self.w / 2
    @property
    def cy(self): return self.y + self.h / 2
    @property
    def area(self): return self.w * self.h
    @property
    def x2(self): return self.x + self.w
    @property
    def y2(self): return self.y + self.h


@dataclass
class StructNode:
    """A visual node of a structure graph.

    Attributes:
        node_id: Identifier that is unique within its graph.
        node_type: Node type, see the module docstring.
        bbox: Rendered bounding box.
        dom_xpath: XPath of the DOM anchor (``None`` for screenshot-side nodes).
        parent_xpath: XPath of the DOM parent of the anchor, if known.
        repeat_count: Size of the repeat group this node is or belongs to.
        repeat_direction: ``row``, ``column`` or ``grid`` (empty if not repeated).
        repeat_members: Node ids of the members of a repeat-group node.
        auto_repeat: True for repeat-group nodes created by
            ``populate_graph_relations`` rather than supplied by the caller.
        inferred_repeat_count: True if ``repeat_count`` was inferred from geometry.
        inferred_repeat_direction: True if ``repeat_direction`` was inferred.

    The remaining fields mirror the DOM record of the anchor element (text, role,
    tag, clickability and computed layout styles).
    """

    node_id: str
    node_type: str
    bbox: BBox
    dom_xpath: Optional[str] = None
    text: str = ""
    role: str = ""
    clickable: bool = False
    tag: str = ""
    display: str = ""
    flex_direction: str = ""
    is_grid: bool = False
    repeat_count: int = 1
    repeat_direction: str = ""
    parent_xpath: Optional[str] = None
    repeat_members: List[str] = field(default_factory=list)
    auto_repeat: bool = False
    inferred_repeat_count: bool = False
    inferred_repeat_direction: bool = False


@dataclass
class StructEdge:
    """Layout relation ``rel`` from node ``src`` to node ``dst``."""

    src: str
    dst: str
    rel: str


@dataclass
class StructureGraph:
    """Nodes and relation edges of one page."""

    nodes: List[StructNode] = field(default_factory=list)
    edges: List[StructEdge] = field(default_factory=list)

    def node_by_id(self, nid: str) -> Optional['StructNode']:
        """Return the node with id ``nid``, or ``None`` if absent."""
        for n in self.nodes:
            if n.node_id == nid:
                return n
        return None


# Pixel tolerances and ratios used when deriving repeat groups and relations.
_ALIGN_TOL = 10
_SIZE_RATIO = 0.2
_SAME_ROW_TOL = 15
_SAME_COL_TOL = 15
_REPEAT_MIN = 2
_LAYOUT_TYPES = {"section", "container", "card", "repeat_group", "icon_group"}


def _xpath_parent(xpath: str) -> Optional[str]:
    """Return the parent of an absolute XPath.

    Returns ``None`` for the root and for ``//`` anchors.
    """
    if not xpath or not xpath.startswith("/") or xpath.startswith("//"):
        return None
    return xpath.rsplit("/", 1)[0] or None


def _dom_parent_map(dom_elements: List[dict]) -> dict[str, str]:
    """Map each element XPath to its parent XPath.

    An explicit ``parent_xpath`` takes precedence, then the ``children`` lists of
    other elements, then the parent derived from the XPath itself.
    """
    parents = {}
    for el in dom_elements:
        xp = el.get("xpath")
        if not xp:
            continue
        parent = el.get("parent_xpath") or _xpath_parent(xp)
        if parent:
            parents[xp] = parent
    explicit = {el["xpath"] for el in dom_elements if el.get("xpath") and el.get("parent_xpath")}
    for el in dom_elements:
        for child in el.get("children", []):
            xp = child.get("xpath") if isinstance(child, dict) else child
            if xp and el.get("xpath") and xp not in explicit:
                parents[xp] = el["xpath"]
    return parents


def _valid_bbox(b: BBox) -> bool:
    """Return True if the box has finite coordinates and a positive size."""
    return all(math.isfinite(v) for v in (b.x, b.y, b.w, b.h)) and b.w > 0 and b.h > 0


def _is_layout(el: dict) -> bool:
    """Return True if the element controls layout.

    Layout-controlling elements are flex or grid containers, positioned elements, and
    elements with a non-default ``gap``, ``align-items`` or ``justify-content``.
    """
    display = el.get("display", "")
    return ("flex" in display or "grid" in display or el.get("grid", False) or
            el.get("position", "") in ("absolute", "relative", "sticky", "fixed") or
            any(el.get(key, "") not in ("", "normal", "auto", "0", "0px")
                for key in ("gap", "align_items", "justify_content")))


def _contains(a: BBox, b: BBox) -> bool:
    """Return True if box ``a`` contains box ``b`` within a 2 px tolerance."""
    return (_valid_bbox(a) and _valid_bbox(b) and
            b.x >= a.x - 2 and b.y >= a.y - 2 and
            b.x2 <= a.x2 + 2 and b.y2 <= a.y2 + 2)


def _classify_node(el: dict) -> str:
    """Assign a node type to a DOM element from its tag, role and geometry."""
    tag = el.get("tag", "").lower()
    role = el.get("role", "")
    display = el.get("display", "")
    if tag in ("img", "svg", "figure"):
        return "image"
    if tag in ("input", "textarea", "select"):
        return "input"
    if tag == "button" or (tag == "a" and el.get("clickable", False)):
        return "button"
    if tag in ("h1", "h2", "h3", "h4", "h5", "h6", "p", "span", "label"):
        return "text_block"
    if tag in ("article", "li") and el.get("children"):
        return "card"
    if tag in ("section", "main", "header", "footer", "aside"):
        return "section"
    if role in ("banner", "main", "contentinfo", "navigation"):
        return "section"
    if "flex" in display or "grid" in display or el.get("grid", False):
        bbox = el.get("bbox", {})
        return "section" if bbox.get("h", 0) > 200 and bbox.get("w", 0) > 400 else "container"
    if tag in ("ul", "ol", "nav") or el.get("children"):
        return "container"
    bbox = el.get("bbox", {})
    if bbox.get("w", 0) > 400 and bbox.get("h", 0) > 150:
        return "section"
    return "text_block" if el.get("text") else "container"


def _similar_size(a: BBox, b: BBox) -> bool:
    """Return True if width and height each differ by less than 20%."""
    return (_valid_bbox(a) and _valid_bbox(b) and
            abs(a.w - b.w) / max(a.w, b.w) < _SIZE_RATIO and
            abs(a.h - b.h) / max(a.h, b.h) < _SIZE_RATIO)


def _geometric_parent(node: StructNode, nodes: List[StructNode]) -> Optional[StructNode]:
    """Return the smallest layout-type node that strictly encloses ``node``."""
    candidates = [p for p in nodes if p.node_id != node.node_id and
                  p.node_type in _LAYOUT_TYPES and p.bbox.area > node.bbox.area + 1 and
                  _contains(p.bbox, node.bbox)]
    return min(candidates, key=lambda p: (p.bbox.area, p.node_id), default=None)


def _detect_repeat_groups(nodes: List[StructNode]) -> List[List[str]]:
    """Group nodes that form a repeated pattern.

    Two nodes are linked when they have the same type, the same parent (the DOM parent
    if known, otherwise the enclosing layout node), a similar size, and are neighbors
    along a row or a column. Groups are grown greedily from the top-left node and need
    at least two members.

    Returns:
        A list of groups, each a list of node ids.
    """
    eligible = [n for n in nodes if n.node_type in
                ("card", "container", "text_block", "button", "image", "input", "icon_group")
                and _valid_bbox(n.bbox)]
    regions = {n.node_id: _geometric_parent(n, nodes) for n in eligible}

    def adjacent(a, b):
        if a.node_type != b.node_type or not _similar_size(a.bbox, b.bbox):
            return False
        if _contains(a.bbox, b.bbox) or _contains(b.bbox, a.bbox):
            return False
        pa = a.parent_xpath or _xpath_parent(a.dom_xpath or "")
        pb = b.parent_xpath or _xpath_parent(b.dom_xpath or "")
        if pa and pb:
            if pa != pb:
                return False
        else:
            ra, rb = regions[a.node_id], regions[b.node_id]
            if (ra.node_id if ra else None) != (rb.node_id if rb else None):
                return False
        row = (abs(a.bbox.cy - b.bbox.cy) < _SAME_ROW_TOL and
               max(a.bbox.x, b.bbox.x) >= min(a.bbox.x2, b.bbox.x2) - 2 and
               abs(a.bbox.cx - b.bbox.cx) <= 3 * max(a.bbox.w, b.bbox.w))
        col = (abs(a.bbox.cx - b.bbox.cx) < _SAME_COL_TOL and
               max(a.bbox.y, b.bbox.y) >= min(a.bbox.y2, b.bbox.y2) - 2 and
               abs(a.bbox.cy - b.bbox.cy) <= 3 * max(a.bbox.h, b.bbox.h))
        return row or col

    groups, used = [], set()
    for seed in sorted(eligible, key=lambda n: (n.bbox.y, n.bbox.x, n.node_id)):
        if seed.node_id in used:
            continue
        group = [seed]
        for a in group:
            for b in eligible:
                if b.node_id in used or b in group:
                    continue
                if _similar_size(seed.bbox, b.bbox) and adjacent(a, b):
                    group.append(b)
        if len(group) >= _REPEAT_MIN:
            ids = [n.node_id for n in group]
            used.update(ids)
            groups.append(ids)
    return groups


def _repeat_direction(nodes: List[StructNode]) -> str:
    """Classify a repeat group as ``row``, ``column`` or ``grid``."""
    xs, ys = [n.bbox.cx for n in nodes], [n.bbox.cy for n in nodes]
    if max(ys) - min(ys) < _SAME_ROW_TOL:
        return "row"
    if max(xs) - min(xs) < _SAME_COL_TOL:
        return "column"
    return "grid"


def populate_graph_relations(graph: StructureGraph) -> StructureGraph:
    """Rebuild repeat groups and relation edges from node geometry.

    Previously inferred repeat metadata and auto-created repeat-group nodes are
    discarded first, so the function can be applied repeatedly. For every detected
    repeat group it reuses an enclosing explicit ``repeat_group`` node, or creates one
    anchored at the common DOM parent of the members, and links consecutive members
    with ``repeat`` edges. It then adds the pairwise relations: ``inside`` for
    containment, and otherwise ``same_row`` / ``same_col``, ``above``,
    ``aligned_left``, ``aligned_center`` and ``similar_size``.
    """
    graph.nodes[:] = [n for n in graph.nodes if not (n.auto_repeat and n.node_type == "repeat_group")]
    for n in graph.nodes:
        if n.auto_repeat or n.inferred_repeat_count:
            n.repeat_count = 1
        if n.auto_repeat or n.inferred_repeat_direction:
            n.repeat_direction = ""
        n.auto_repeat = n.inferred_repeat_count = n.inferred_repeat_direction = False
    graph.edges.clear()
    nodes = list(graph.nodes)
    for n in nodes:
        if n.node_type == "repeat_group":
            n.repeat_members = []
    by_id = {n.node_id: n for n in nodes}
    groups = sorted(_detect_repeat_groups(nodes),
                    key=lambda ids: -sum(by_id[nid].bbox.area for nid in ids))
    for ids in groups:
        members = [by_id[nid] for nid in ids]
        direction = _repeat_direction(members)
        box = BBox(min(n.bbox.x for n in members), min(n.bbox.y for n in members), 0, 0)
        box.w = max(n.bbox.x2 for n in members) - box.x
        box.h = max(n.bbox.y2 for n in members) - box.y
        explicit = [n for n in nodes if n.node_type == "repeat_group" and _contains(n.bbox, box)]
        group = min(explicit, key=lambda n: (n.bbox.area, n.node_id), default=None)
        if group is not None and group.repeat_members:
            continue
        if group is None:
            parent_paths = {n.parent_xpath or _xpath_parent(n.dom_xpath or "") for n in members}
            anchor = next(iter(parent_paths)) if len(parent_paths) == 1 else None
            if not anchor:
                enclosing = [n for n in nodes if n.node_type in _LAYOUT_TYPES and _contains(n.bbox, box)]
                parent = min(enclosing, key=lambda n: (n.bbox.area, n.node_id), default=None)
                anchor = parent.dom_xpath if parent else None
            nid = "repeat_" + "_".join(sorted(ids))
            while nid in by_id:
                nid += "_"
            group = StructNode(nid, "repeat_group", box, dom_xpath=anchor, auto_repeat=True)
            graph.nodes.append(group)
            by_id[nid] = group
        group.repeat_members = ids
        if group.auto_repeat or group.repeat_count <= 1:
            group.repeat_count = len(ids)
            group.inferred_repeat_count = True
        if group.auto_repeat or not group.repeat_direction:
            group.repeat_direction = direction
            group.inferred_repeat_direction = True
        for n in members:
            if n.repeat_count <= 1:
                n.repeat_count = len(ids)
                n.inferred_repeat_count = True
            if not n.repeat_direction:
                n.repeat_direction = direction
                n.inferred_repeat_direction = True
        ordered = sorted(members, key=lambda n: (n.bbox.cy, n.bbox.cx) if direction != "row"
                         else (n.bbox.cx, n.bbox.cy))
        for a, b in zip(ordered, ordered[1:]):
            graph.edges.append(StructEdge(a.node_id, b.node_id, "repeat"))

    nodes = graph.nodes
    for i, a in enumerate(nodes):
        if not _valid_bbox(a.bbox):
            continue
        for b in nodes[i + 1:]:
            if not _valid_bbox(b.bbox):
                continue
            ab, ba = _contains(a.bbox, b.bbox), _contains(b.bbox, a.bbox)
            if ab or ba:
                if ab and ba:
                    if b.parent_xpath == a.dom_xpath and a.dom_xpath:
                        graph.edges.append(StructEdge(a.node_id, b.node_id, "inside"))
                    elif a.parent_xpath == b.dom_xpath and b.dom_xpath:
                        graph.edges.append(StructEdge(b.node_id, a.node_id, "inside"))
                    elif a.node_type == "repeat_group" and b.node_id in a.repeat_members:
                        graph.edges.append(StructEdge(a.node_id, b.node_id, "inside"))
                    elif b.node_type == "repeat_group" and a.node_id in b.repeat_members:
                        graph.edges.append(StructEdge(b.node_id, a.node_id, "inside"))
                else:
                    parent, child = (a, b) if ab else (b, a)
                    graph.edges.append(StructEdge(parent.node_id, child.node_id, "inside"))
                continue
            src, dst = sorted((a.node_id, b.node_id))
            if abs(a.bbox.cy - b.bbox.cy) < _SAME_ROW_TOL:
                graph.edges.append(StructEdge(src, dst, "same_row"))
            elif abs(a.bbox.cx - b.bbox.cx) < _SAME_COL_TOL:
                graph.edges.append(StructEdge(src, dst, "same_col"))
            if a.bbox.y2 <= b.bbox.y:
                graph.edges.append(StructEdge(a.node_id, b.node_id, "above"))
            elif b.bbox.y2 <= a.bbox.y:
                graph.edges.append(StructEdge(b.node_id, a.node_id, "above"))
            if abs(a.bbox.x - b.bbox.x) < _ALIGN_TOL:
                graph.edges.append(StructEdge(src, dst, "aligned_left"))
            if abs(a.bbox.cx - b.bbox.cx) < _ALIGN_TOL:
                graph.edges.append(StructEdge(src, dst, "aligned_center"))
            if _similar_size(a.bbox, b.bbox):
                graph.edges.append(StructEdge(src, dst, "similar_size"))
    return graph


def build_structure_graph(dom_elements: List[dict], viewport_w: int = 1440) -> StructureGraph:
    """Build the DOM-anchored render structure graph of a rendered page.

    Invisible and tiny elements are dropped, wrappers that are visually identical to
    their only child are merged away, repeated multi-child containers are promoted to
    cards, and every repeat group is anchored at its nearest layout-controlling
    ancestor.

    Args:
        dom_elements: Element records from ``render_html_and_collect_dom``.
        viewport_w: Viewport width in pixels (currently unused).

    Returns:
        The structure graph with repeat groups and relations populated.
    """
    g = StructureGraph()
    parents = _dom_parent_map(dom_elements)
    seen_xpaths = set()
    for el in dom_elements:
        xp = el.get("xpath")
        if xp and xp in seen_xpaths:
            continue
        b = el.get("bbox", {})
        bbox = BBox(b.get("x", 0), b.get("y", 0), b.get("w", 0), b.get("h", 0))
        if not el.get("visible", True) or not _valid_bbox(bbox) or bbox.w < 5 or bbox.h < 5:
            continue
        if el.get("tag", "").lower() in ("html", "body") or el.get("is_global_wrapper", False):
            continue
        if xp:
            seen_xpaths.add(xp)
        g.nodes.append(StructNode(
            node_id=f"n{len(g.nodes)}", node_type=_classify_node(el), bbox=bbox,
            dom_xpath=xp, parent_xpath=parents.get(xp), text=el.get("text", "")[:100],
            role=el.get("role", ""), clickable=el.get("clickable", False), tag=el.get("tag", ""),
            display=el.get("display", ""), flex_direction=el.get("flex_direction", ""),
            is_grid=el.get("grid", False),
        ))
    by_xpath = {el.get("xpath"): el for el in dom_elements if el.get("xpath")}
    visual_children = {}
    for n in g.nodes:
        visual_children.setdefault(n.parent_xpath, []).append(n)
    redundant = set()
    for node in g.nodes:
        el = by_xpath.get(node.dom_xpath, {})
        children = visual_children.get(node.dom_xpath, [])
        if (node.node_type == "container" and node.dom_xpath and
                len(children) == 1 and not _is_layout(el) and not node.role and
                not node.clickable and not el.get("own_text", el.get("text", "")).strip() and
                _contains(node.bbox, children[0].bbox) and _contains(children[0].bbox, node.bbox)):
            redundant.add(node.dom_xpath)
    g.nodes[:] = [n for n in g.nodes if n.dom_xpath not in redundant]
    for node in g.nodes:
        while node.parent_xpath in redundant:
            node.parent_xpath = parents.get(node.parent_xpath)
    by_id = {n.node_id: n for n in g.nodes}
    for ids in _detect_repeat_groups(g.nodes):
        members = [by_id[nid] for nid in ids]
        if all(n.node_type == "container" and
               len(by_xpath.get(n.dom_xpath, {}).get("children", [])) >= 2 for n in members):
            for n in members:
                n.node_type = "card"
    populate_graph_relations(g)
    for node in g.nodes:
        if node.node_type != "repeat_group" or not node.dom_xpath:
            continue
        anchor, seen = node.dom_xpath, set()
        while anchor and anchor not in seen:
            seen.add(anchor)
            el = by_xpath.get(anchor, {})
            if _is_layout(el):
                node.dom_xpath = anchor
                break
            anchor = parents.get(anchor)
        node.parent_xpath = parents.get(node.dom_xpath)
    return g
