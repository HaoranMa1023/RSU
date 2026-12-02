"""Design2Code visual metrics: Block, Text, Position, Color and CLIP.

This module follows the evaluation protocol of Design2Code (Si et al., NAACL 2025).
Text blocks are detected without OCR by rendering two recolored copies of each
page and locating the pixels that change. Predicted and reference blocks are then
matched and scored on the five dimensions.

Parts of this file are adapted from the official Design2Code implementation
(https://github.com/NoviScl/Design2Code), which is released under the MIT License,
Copyright (c) 2023 Chenglei Si. See THIRD_PARTY_NOTICES.md.
"""

from __future__ import annotations

import os
import tempfile
import shutil
from copy import deepcopy
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image, ImageColor
from bs4 import BeautifulSoup, NavigableString, Tag, Comment
from scipy.optimize import linear_sum_assignment
from colormath.color_objects import sRGBColor, LabColor
from colormath.color_conversions import convert_color
from colormath.color_diff import delta_e_cie2000


def _patch_asscalar(a):
    """Stand-in for ``numpy.asscalar``, which colormath still calls."""
    return a.item()


setattr(np, "asscalar", _patch_asscalar)

# Lazily loaded CLIP model and preprocessing transform.
_clip_model = None
_clip_preprocess = None


def _get_clip():
    """Load the CLIP ViT-B/32 model once and cache it."""
    global _clip_model, _clip_preprocess
    if _clip_model is None:
        import torch
        import clip as openai_clip
        device = "cuda" if torch.cuda.is_available() else "cpu"
        _clip_model, _clip_preprocess = openai_clip.load("ViT-B/32", device=device)
        _clip_model._device = device
    return _clip_model, _clip_preprocess


# Default render viewport.
VIEWPORT = {"width": 1440, "height": 900}


def _render_html_to_png(html_path: str, png_path: str,
                        viewport: Optional[dict] = None) -> None:
    """Render an HTML file to a full-page PNG with headless Chromium."""
    from playwright.sync_api import sync_playwright
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        try:
            page = browser.new_page(viewport=dict(VIEWPORT if viewport is None else viewport))
            page.goto(Path(html_path).resolve().as_uri(), wait_until="networkidle")
            page.wait_for_timeout(500)
            page.screenshot(path=png_path, full_page=True)
        finally:
            browser.close()


def _html_with_base(html: str, source_path: str) -> str:
    """Make relative resources resolve from ``source_path``.

    An existing ``<base>`` tag is made absolute; otherwise one is inserted.
    """
    soup = BeautifulSoup(html, "html.parser")
    base = soup.find("base", href=True)
    source_uri = Path(source_path).resolve().as_uri()
    if base is not None:
        from urllib.parse import urljoin
        base["href"] = urljoin(source_uri, base["href"])
    else:
        if soup.head is None:
            head = soup.new_tag("head")
            if soup.html is not None:
                soup.html.insert(0, head)
            else:
                soup.insert(0, head)
        base = soup.new_tag("base", href=source_uri)
        soup.head.insert(0, base)
    return str(soup)


class _ColorPool:
    """Pool of distinct colors used to tag text elements."""

    def __init__(self, offset: int = 0):
        vals = list(range(10, 251, 16))
        colors = [((r + offset) % 256, (g + offset) % 256, (b + offset) % 256)
                  for r in vals for g in vals for b in vals]
        self._pool = ["{:02X}{:02X}{:02X}".format(*c) for c in colors]

    def pop(self) -> str:
        """Remove and return one color as an ``RRGGBB`` hex string."""
        return self._pool.pop()


def _process_html_colored(input_html_path: str, output_html_path: str, offset: int = 0) -> None:
    """Write a copy of the page with transparent backgrounds and uniquely colored text.

    ``offset`` shifts every color, so two copies rendered with different offsets
    differ exactly at the text pixels.
    """
    with open(input_html_path, "r", encoding="utf-8", errors="replace") as f:
        soup = BeautifulSoup(f, "html.parser")

    def _update_style(el, prop, val):
        styles = el.attrs.get("style", "").split(";")
        updated = [s for s in styles if s.strip() and s.partition(":")[0].strip().lower() != prop]
        updated.append(f"{prop}: {val} !important")
        el["style"] = "; ".join(updated).strip()

    for el in soup.find_all(True):
        _update_style(el, "background-color", "rgba(255, 255, 255, 0.0)")

    pool = _ColorPool(offset)
    text_tags = ["p", "h1", "h2", "h3", "h4", "h5", "h6", "div", "span", "a",
                 "b", "li", "table", "td", "th", "button", "footer", "header", "figcaption"]
    for tag in soup.find_all(text_tags):
        color = f"#{pool.pop()}"
        _update_style(tag, "color", color)
        _update_style(tag, "opacity", "1.0")

    with open(output_html_path, "w", encoding="utf-8") as f:
        f.write(_html_with_base(str(soup), input_html_path))


def _find_different_pixels(path1: str, path2: str) -> Optional[np.ndarray]:
    """Return the coordinates of the text pixels shared by two recolored renders.

    A pixel is kept when its color in the second render equals the color in the first
    render shifted by the offset of 50. Returns ``None`` if the sizes differ or no
    pixel qualifies.
    """
    with Image.open(path1) as img1, Image.open(path2) as img2:
        if img1.size != img2.size:
            return None
        a = np.asarray(img1.convert("RGB"), dtype=np.int16)
        b = np.asarray(img2.convert("RGB"), dtype=np.int16)
    coords = np.argwhere(np.all(np.abs((a + 50) % 256 - b) <= 8, axis=2))
    return np.ascontiguousarray(coords) if coords.size else None


def _get_color(tag) -> Optional[str]:
    """Return the inline ``color`` of a tag as ``#rrggbb``, or ``None``."""
    for declaration in tag.attrs.get("style", "").split(";"):
        prop, _, val = declaration.partition(":")
        if prop.strip().lower() != "color":
            continue
        val = val.partition("!")[0].strip()
        try:
            if val.lower().startswith(("rgb(", "rgba(")):
                c = tuple(int(float(v.strip())) for v in val[val.index("(") + 1:-1].split(",")[:3])
            else:
                c = ImageColor.getrgb(val)
            return "#{:02x}{:02x}{:02x}".format(*c)
        except (ValueError, TypeError):
            return None
    return None


def _extract_text_with_color(html_path: str):
    """Return the nested ``(text, color)`` pairs found in the page body."""
    def _rec(el, parent_color="#000000"):
        if isinstance(el, Comment):
            return None
        if isinstance(el, NavigableString):
            t = el.strip()
            return (t, parent_color) if t else None
        if isinstance(el, Tag):
            cur = _get_color(el) or parent_color
            return list(filter(None, [_rec(c, cur) for c in el.children]))
        return None

    with open(html_path, "r", encoding="utf-8", errors="replace") as f:
        soup = BeautifulSoup(f, "html.parser")
    body = soup.body
    return _rec(body) if body else []


def _flatten(tree):
    """Flatten a nested list into a flat list of leaves."""
    out = []

    def _f(node):
        if isinstance(node, list):
            for x in node:
                _f(x)
        else:
            out.append(node)

    _f(tree)
    return out


def _average_color(image_path: str, coords: np.ndarray):
    """Mean RGB color of an image at the given pixel coordinates."""
    with Image.open(image_path) as image:
        arr = np.asarray(image.convert("RGB"))
    colors = arr[coords[:, 0], coords[:, 1]]
    return tuple(np.mean(colors, axis=0).astype(int))


def _get_blocks_from_diff(image_path: str, text_color_tree: list, different_pixels: np.ndarray) -> list:
    """Locate every colored text element and return it as a block.

    A block holds the lower-cased text, its bounding box normalized by the page size
    and the average text color in the original render.
    """
    image = cv2.imread(image_path)
    x_w, y_w = image.shape[0], image.shape[1]

    def _hex_to_bgr(h: str):
        h = h.lstrip("#")
        r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
        return (b, g, r)

    def _get_intersect(a1, a2):
        a1r = a1.view([("", a1.dtype)] * a1.shape[1])
        a2r = a2.view([("", a2.dtype)] * a2.shape[1])
        common = np.intersect1d(a1r, a2r)
        return common.view(a1.dtype).reshape(-1, a1.shape[1])

    blocks = []
    for item in text_color_tree:
        try:
            color = np.array(_hex_to_bgr(item[1]), dtype="uint8")
        except Exception:
            continue
        lower = np.clip(color.astype(int) - 4, 0, 255).astype("uint8")
        upper = np.clip(color.astype(int) + 4, 0, 255).astype("uint8")
        mask = cv2.inRange(image, lower, upper)
        coords = np.column_stack(np.where(mask > 0))
        coords = _get_intersect(coords, different_pixels)
        if coords.size == 0:
            continue
        x_min, y_min = np.min(coords, axis=0)
        x_max, y_max = np.max(coords, axis=0)
        orig_path = image_path.replace("_p.png", ".png")
        color_orig = _average_color(orig_path, coords)
        blocks.append({
            "text": item[0].lower(),
            "bbox": (y_min / y_w, x_min / x_w, (y_max - y_min + 1) / y_w, (x_max - x_min + 1) / x_w),
            "color": color_orig,
        })
    return blocks


def _get_blocks_ocr_free(image_path: str, viewport: Optional[dict] = None) -> list:
    """Detect the text blocks of the page rendered at ``image_path`` without OCR.

    The HTML file next to the image is recolored twice, both copies are rendered, and
    the text blocks are read from the pixels that differ. Temporary files are removed
    afterwards.
    """
    stem = image_path.replace(".png", "")
    html = stem + ".html"
    p_html   = stem + "_p.html"
    p_html_1 = stem + "_p_1.html"
    p_png    = stem + "_p.png"
    p_png_1  = stem + "_p_1.png"

    try:
        _process_html_colored(html, p_html, offset=0)
        _process_html_colored(html, p_html_1, offset=50)
        _render_html_to_png(p_html, p_png, viewport=viewport)
        _render_html_to_png(p_html_1, p_png_1, viewport=viewport)

        with Image.open(image_path) as original, Image.open(p_png) as colored, Image.open(p_png_1) as colored_1:
            if original.size != colored.size or colored.size != colored_1.size:
                raise ValueError("Original and colored render sizes differ")
        different_pixels = _find_different_pixels(p_png, p_png_1)
        if different_pixels is None:
            return []
        tree = _flatten(_extract_text_with_color(p_html))
        return _get_blocks_from_diff(p_png, tree, different_pixels)
    finally:
        for f in (p_html, p_html_1, p_png, p_png_1):
            Path(f).unlink(missing_ok=True)


def _color_sim_ciede2000(rgb1, rgb2) -> float:
    """Color similarity ``1 - dE / 100`` from the CIEDE2000 difference."""
    def _to_lab(rgb):
        c = sRGBColor(rgb[0], rgb[1], rgb[2], is_upscaled=True)
        return convert_color(c, LabColor)
    delta_e = delta_e_cie2000(_to_lab(rgb1), _to_lab(rgb2))
    return max(0.0, 1.0 - delta_e / 100.0)


def _calc_sim(b1, b2) -> float:
    """Character-level similarity of the texts of two blocks."""
    return SequenceMatcher(None, b1["text"], b2["text"]).ratio()


def _create_cost(A, B) -> np.ndarray:
    """Cost matrix of negated text similarities between two block lists."""
    n, m = len(A), len(B)
    M = np.zeros((n, m))
    for i in range(n):
        for j in range(m):
            M[i, j] = -_calc_sim(A[i], B[j])
    return M


def _adjust_cost(M: np.ndarray, bonus=1.0, win=20) -> np.ndarray:
    """Reward confident matches whose neighboring block pairs also match well."""
    if win <= 0:
        return M
    n, m = M.shape
    adj = M.copy()
    for i in range(n):
        for j in range(m):
            if adj[i, j] >= -0.5:
                continue
            nb = M[max(0, i-win):min(n, i+win+1), max(0, j-win):min(m, j+win+1)].flatten()
            nb = np.sort(nb)[::-1]
            nb = np.delete(nb, np.where(nb == M[i, j])[0][0])
            adj[i, j] += bonus * np.sum(nb[-win*2:])
    return adj


def _find_matching(A, B, bonus=0.0, win=1):
    """Hungarian matching between two block lists.

    Returns:
        The matched index pairs, their costs and the full cost matrix.
    """
    M = _create_cost(A, B)
    M = _adjust_cost(M, bonus, win)
    row, col = linear_sum_assignment(M)
    return list(zip(row, col)), M[row, col].tolist(), M


def _merge_blocks(b1, b2):
    """Merge two blocks: union box, joined text and averaged color."""
    x = min(b1["bbox"][0], b2["bbox"][0])
    y = min(b1["bbox"][1], b2["bbox"][1])
    x2 = max(b1["bbox"][0] + b1["bbox"][2], b2["bbox"][0] + b2["bbox"][2])
    y2 = max(b1["bbox"][1] + b1["bbox"][3], b2["bbox"][1] + b2["bbox"][3])
    color = tuple((a + b) // 2 for a, b in zip(b1["color"], b2["color"]))
    return {"text": b1["text"] + " " + b2["text"], "bbox": (x, y, x2 - x, y2 - y), "color": color}


def _dom(l1, l2):
    """Difference of the means of two cost lists, ignoring the costs they share."""
    c1, c2 = Counter(l1), Counter(l2)
    for e in set(l1) & set(l2):
        k = min(c1[e], c2[e])
        c1[e] -= k
        c2[e] -= k
    u1 = list(c1.elements())
    u2 = list(c2.elements())
    m1 = sum(u1) / len(u1) if u1 else 0
    m2 = sum(u2) / len(u2) if u2 else 0
    if m1 - m2 > 0:
        return (m1 - m2) if (u1 and u2 and min(u1) > min(u2)) else 0.0
    return m1 - m2


def _merge_by_list(blocks, ml):
    """Apply the proposed merges of consecutive blocks, skipping conflicting ones."""
    pop = []
    while ml:
        i, j = ml[0][0], ml[0][1]
        blocks[i] = _merge_blocks(blocks[i], blocks[j])
        pop.append(j)
        ml.pop(0)
        ml = [x for x in ml if x[0] not in (i, j) and x[1] not in (i, j)]
    for idx in sorted(pop, reverse=True):
        if idx < len(blocks):
            blocks.pop(idx)
    return blocks


def _find_possible_merge(A, B, bonus, win):
    """Merge consecutive blocks on either side while the matching improves.

    Returns:
        Both merged block lists and their final matching.
    """
    def _try_merge(lst):
        ml = []
        for i in range(len(lst) - 1):
            new = deepcopy(lst)
            new[i] = _merge_blocks(new[i], new[i + 1])
            new.pop(i + 1)
            _, nc, _ = _find_matching(A if lst is B else new,
                                      new if lst is B else B, 0.0, 1)
            _, cc, _ = _find_matching(A, B, 0.0, 1)
            diff = _dom(cc, nc)
            if diff > 0.05:
                ml.append([i, i + 1, diff])
        ml.sort(key=lambda x: x[2], reverse=True)
        return ml

    while True:
        ma = _try_merge(A)
        mb = _try_merge(B)
        if ma:
            A = _merge_by_list(A, ma)
        if mb:
            B = _merge_by_list(B, mb)
        if not ma and not mb:
            break

    matching, _, _ = _find_matching(A, B, bonus, win)
    return A, B, matching


def _merge_by_bbox(blocks):
    """Merge blocks that share exactly the same bounding box."""
    merged = {}
    for b in blocks:
        key = tuple(b["bbox"])
        if key in merged:
            merged[key]["text"] += " " + b["text"]
            merged[key]["color"] = tuple(
                (a + c) // 2 for a, c in zip(merged[key]["color"], b["color"]))
        else:
            merged[key] = dict(b)
    return list(merged.values())


def _dist_max_1d(x1, y1, x2, y2) -> float:
    """Chebyshev distance between two points."""
    return max(abs(x2 - x1), abs(y2 - y1))


def _rescale_and_mask(image_path: str, bboxes: list) -> Image.Image:
    """Inpaint the given text boxes and resize the image to a square for CLIP."""
    with Image.open(image_path) as source:
        img = source.convert("RGB")
    if bboxes:
        img_cv = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
        mask = np.zeros(img_cv.shape[:2], dtype=np.uint8)
        w, h = img.size
        for x, y, bw, bh in bboxes:
            mask[int(y * h):int((y + bh) * h), int(x * w):int((x + bw) * w)] = 255
        img_cv = cv2.inpaint(img_cv, mask, 3, cv2.INPAINT_TELEA)
        img = Image.fromarray(cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB))
    W, H = img.size
    s = max(W, H)
    img = img.resize((s, s), Image.LANCZOS)
    return img


def _clip_sim(path1: str, path2: str, blocks1: list, blocks2: list) -> float:
    """CLIP similarity of two screenshots after inpainting their text blocks."""
    import torch
    model, preprocess = _get_clip()
    dev = model._device
    i1 = preprocess(_rescale_and_mask(path1, [b["bbox"] for b in blocks1])).unsqueeze(0).to(dev)
    i2 = preprocess(_rescale_and_mask(path2, [b["bbox"] for b in blocks2])).unsqueeze(0).to(dev)
    with torch.no_grad():
        f1 = model.encode_image(i1)
        f1 /= f1.norm(dim=-1, keepdim=True)
        f2 = model.encode_image(i2)
        f2 /= f2.norm(dim=-1, keepdim=True)
    return float((f1 @ f2.T).item())


def design2code_score(
    pred_html: str,
    ref_screenshot_path: str,
    ref_html_path: Optional[str] = None,
) -> dict:
    """Score a predicted page against a reference page.

    Args:
        pred_html: Predicted HTML source.
        ref_screenshot_path: Reference screenshot.
        ref_html_path: Reference HTML. Defaults to the screenshot path with an
            ``.html`` suffix.

    Returns:
        A dict with the ``block``, ``text``, ``position``, ``color`` and ``clip``
        scores.
    """
    if ref_html_path is None:
        ref_html_path = str(Path(ref_screenshot_path).with_suffix(".html"))
    if not os.path.exists(ref_html_path):
        raise FileNotFoundError(f"Reference HTML not found: {ref_html_path}")

    with Image.open(ref_screenshot_path) as ref_image:
        ref_screenshot_size = ref_image.size
        viewport = {"width": ref_image.width, "height": min(ref_image.height, VIEWPORT["height"])}

    tmpdir = tempfile.mkdtemp(prefix="d2c_eval_")
    try:
        pred_html_path = os.path.join(tmpdir, "pred.html")
        pred_png_path  = os.path.join(tmpdir, "pred.png")
        Path(pred_html_path).write_text(pred_html, encoding="utf-8")
        _render_html_to_png(pred_html_path, pred_png_path, viewport=viewport)

        ref_html_tmp = os.path.join(tmpdir, "ref_render.html")
        ref_render_png = os.path.join(tmpdir, "ref_render.png")
        ref_png_tmp = os.path.join(tmpdir, "ref.png")
        ref_html = Path(ref_html_path).read_text(encoding="utf-8", errors="replace")
        Path(ref_html_tmp).write_text(_html_with_base(ref_html, ref_html_path), encoding="utf-8")
        _render_html_to_png(ref_html_tmp, ref_render_png, viewport=viewport)
        shutil.copy(ref_screenshot_path, ref_png_tmp)

        pred_blocks = _get_blocks_ocr_free(pred_png_path, viewport=viewport)
        ref_blocks = _get_blocks_ocr_free(ref_render_png, viewport=viewport)

        ref_blocks = _merge_by_bbox(ref_blocks)
        with Image.open(ref_render_png) as ref_render_image:
            ref_clip_blocks = ref_blocks if ref_render_image.size == ref_screenshot_size else []

        if not pred_blocks or not ref_blocks:
            clip = _clip_sim(pred_png_path, ref_png_tmp, pred_blocks, ref_clip_blocks)
            return {"block": 0.0, "text": 0.0, "position": 0.0, "color": 0.0, "clip": clip}

        pred_blocks = _merge_by_bbox(pred_blocks)
        pred_m, ref_m, matching = _find_possible_merge(
            pred_blocks, deepcopy(ref_blocks), 0.1, 1
        )

        scored_matching = []
        for i, j in matching:
            similarity = _calc_sim(pred_m[i], ref_m[j])
            if similarity >= 0.5:
                scored_matching.append((i, j, similarity))
        matching = scored_matching

        idx1 = {x[0] for x in matching}
        idx2 = {x[1] for x in matching}

        sum_areas = []
        matched_areas = []
        text_scores = []
        pos_scores = []
        color_scores = []

        unmatched1 = sum(b["bbox"][2] * b["bbox"][3] for i, b in enumerate(pred_m) if i not in idx1)
        unmatched2 = sum(b["bbox"][2] * b["bbox"][3] for j, b in enumerate(ref_m) if j not in idx2)
        sum_areas.append(unmatched1 + unmatched2)

        for i, j, tsim in matching:
            bp, br = pred_m[i]["bbox"], ref_m[j]["bbox"]
            area = bp[2]*bp[3] + br[2]*br[3]
            pos = 1.0 - _dist_max_1d(bp[0]+bp[2]/2, bp[1]+bp[3]/2,
                                      br[0]+br[2]/2, br[1]+br[3]/2)
            col = _color_sim_ciede2000(pred_m[i]["color"], ref_m[j]["color"])
            sum_areas.append(area)
            matched_areas.append(area)
            text_scores.append(tsim)
            pos_scores.append(pos)
            color_scores.append(col)

        if matched_areas:
            block    = float(np.sum(matched_areas) / np.sum(sum_areas))
            text     = float(np.mean(text_scores))
            position = float(np.mean(pos_scores))
            color    = float(np.mean(color_scores))
        else:
            block = text = position = color = 0.0

        clip = _clip_sim(pred_png_path, ref_png_tmp, pred_blocks, ref_clip_blocks)

    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)

    return {"block": block, "text": text, "position": position, "color": color, "clip": clip}


def design2code_score_from_files(
    pred_html_path: str,
    ref_html_path: str,
    ref_screenshot_path: Optional[str] = None,
) -> dict:
    """Score a predicted HTML file against a reference HTML file and its screenshot."""
    if ref_screenshot_path is None:
        ref_screenshot_path = str(Path(ref_html_path).with_suffix(".png"))
    pred_html = Path(pred_html_path).read_text(encoding="utf-8", errors="replace")
    return design2code_score(_html_with_base(pred_html, pred_html_path), ref_screenshot_path, ref_html_path)


def _score_one(pred_path, ref_dir):
    """Score one prediction against the reference with the same file name."""
    pred_path = Path(pred_path)
    name = pred_path.name
    ref_html = os.path.join(ref_dir, name)
    ref_png = os.path.join(ref_dir, pred_path.with_suffix(".png").name)
    if not os.path.exists(ref_html) or not os.path.exists(ref_png):
        return name, None
    try:
        return name, design2code_score_from_files(str(pred_path), ref_html, ref_png)
    except Exception as e:
        print(f"  [eval] {name} failed: {type(e).__name__}")
        return name, None


def evaluate_directory(
    pred_dir: str,
    ref_dir: str,
    n_jobs: int = 1,
    verbose: bool = True,
) -> dict:
    """Score every ``*.html`` file in ``pred_dir`` against ``ref_dir``.

    ``ref_dir`` must contain an HTML file and a PNG screenshot with the same stem for
    every prediction.

    Returns:
        A dict mapping file names to their scores, plus ``_mean`` with the average of
        every metric over the scored pages.
    """
    pred_files = sorted(Path(pred_dir).glob("*.html"))
    results = {}

    if n_jobs == 1:
        for p in pred_files:
            name, s = _score_one(p, ref_dir)
            if s is not None:
                results[name] = s
                if verbose:
                    print(f"  {name}: block={s['block']:.3f} text={s['text']:.3f} "
                          f"pos={s['position']:.3f} color={s['color']:.3f} clip={s['clip']:.3f}")
    else:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=n_jobs) as ex:
            from itertools import repeat
            for name, s in ex.map(_score_one, pred_files, repeat(ref_dir)):
                if s is not None:
                    results[name] = s

    if results:
        keys = ["block", "text", "position", "color", "clip"]
        results["_mean"] = {k: float(np.mean([v[k] for v in results.values()])) for k in keys}
        if verbose:
            m = results["_mean"]
            print(f"\n=== Mean scores over {len(results)-1} examples ===")
            print(f"  Block:    {m['block']:.4f}")
            print(f"  Text:     {m['text']:.4f}")
            print(f"  Position: {m['position']:.4f}")
            print(f"  Color:    {m['color']:.4f}")
            print(f"  CLIP:     {m['clip']:.4f}")

    return results
