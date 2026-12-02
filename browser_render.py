"""Headless-browser rendering and render-trace collection.

Pages are rendered with Playwright's Chromium (default viewport 1440x900, device
scale factor 1, animations disabled). ``render_html_and_collect_dom`` returns the
render trace used throughout RSU: the full-page screenshot plus, for every
element, its XPath, bounding box, computed layout styles, role, visibility,
clickability and overflow state.
"""

from __future__ import annotations
import base64
import io
from pathlib import Path
from typing import Optional

from PIL import Image
from playwright.sync_api import sync_playwright

# Default render viewport.
VIEWPORT = {"width": 1440, "height": 900}


def _viewport(viewport: Optional[dict]) -> dict:
    """Return a validated copy of ``viewport`` (default 1440x900)."""
    result = dict(VIEWPORT if viewport is None else viewport)
    if any(not isinstance(result.get(k), int) or result[k] <= 0 for k in ("width", "height")):
        raise ValueError("viewport width and height must be positive integers")
    return result


def collect_invalid_states(dom_elements: list[dict]) -> dict:
    """Count invalid rendered states in a list of element records.

    Returns:
        A dict with four counters:

        * ``overlap``: pairs of unrelated content elements whose intersection covers
          at least half of the smaller one;
        * ``overflow``: visible elements extending beyond the viewport width;
        * ``hidden_text``: text that is invisible or clipped by an ancestor;
        * ``unclickable``: clickable elements smaller than 5 px or with
          ``pointer-events: none``.
    """
    invalid = {"overlap": 0, "overflow": 0, "hidden_text": 0, "unclickable": 0}
    content = []
    for el in dom_elements:
        text = el.get("own_text", el.get("text", "")).strip()
        if el.get("tag") in ("html", "body", "script", "style", "noscript", "template"):
            continue
        if not el.get("visible", True):
            invalid["hidden_text"] += bool(text)
            continue
        invalid["hidden_text"] += bool(text and el.get("text_clipped"))
        invalid["overflow"] += bool(el.get("overflow", False))
        bbox = el.get("bbox", {})
        if el.get("clickable") and (bbox.get("w", 0) < 5 or bbox.get("h", 0) < 5 or
                                    el.get("pointer_events") == "none"):
            invalid["unclickable"] += 1
        if text or el.get("tag") in ("input", "textarea", "select", "button"):
            content.append(el)
    for i, a in enumerate(content):
        for b in content[i + 1:]:
            ax, bx = a.get("xpath", ""), b.get("xpath", "")
            if ax and bx and (ax == bx or ax.startswith(bx + "/") or bx.startswith(ax + "/") or
                             a.get("parent_xpath") == bx or b.get("parent_xpath") == ax):
                continue
            ab, bb = a.get("bbox", {}), b.get("bbox", {})
            width = max(0, min(ab.get("x", 0) + ab.get("w", 0), bb.get("x", 0) + bb.get("w", 0)) -
                        max(ab.get("x", 0), bb.get("x", 0)))
            height = max(0, min(ab.get("y", 0) + ab.get("h", 0), bb.get("y", 0) + bb.get("h", 0)) -
                         max(ab.get("y", 0), bb.get("y", 0)))
            area = min(ab.get("w", 0) * ab.get("h", 0), bb.get("w", 0) * bb.get("h", 0))
            if width > 5 and height > 5 and area > 0 and width * height / area >= 0.5:
                invalid["overlap"] += 1
    return invalid


def _render_html(
    html_content: str, viewport: Optional[dict], collector: Optional[str] = None,
    html_path: Optional[str] = None,
) -> tuple:
    """Render a page and return ``(png_bytes, collected)``.

    The page is loaded from ``html_content`` or, when ``html_path`` is given, from
    that file so that relative resources resolve. ``collector`` is an optional
    JavaScript function evaluated in the page; its result, extended with the DOM
    serialized by the browser under ``html``, is returned as ``collected``.
    """
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        try:
            page = browser.new_page(viewport=_viewport(viewport), device_scale_factor=1)
            if html_path is None:
                page.set_content(html_content, wait_until="networkidle")
            else:
                page.goto(Path(html_path).resolve().as_uri(), wait_until="networkidle")
            page.wait_for_timeout(500)
            png_bytes = page.screenshot(full_page=True, animations="disabled")
            collected = page.evaluate(collector) if collector else {}
            if collector:
                collected["html"] = page.content()
        finally:
            browser.close()
    return png_bytes, collected


def render_html_to_screenshot(
    html_content: str, output_path: Optional[str] = None, viewport: Optional[dict] = None,
) -> bytes:
    """Render HTML and return the full-page PNG bytes.

    The image is also written to ``output_path`` when it is given.
    """
    png_bytes, _ = _render_html(html_content, viewport)
    if output_path:
        Path(output_path).write_bytes(png_bytes)
    return png_bytes


def render_html_and_collect_dom(
    html_content: str, viewport: Optional[dict] = None, html_path: Optional[str] = None,
) -> dict:
    """Render HTML and collect the render trace.

    Returns:
        A dict with ``screenshot_b64`` (full-page PNG), ``elements`` (one record for
        ``<body>`` and each of its descendants), ``invalid`` (see
        ``collect_invalid_states``), ``html`` (the DOM serialized by the browser),
        ``viewport`` and ``screenshot_size``.
    """
    js_collect = """
    () => {
        function getXPath(el) {
            const parts = [];
            while (el && el.nodeType === 1) {
                let idx = 1;
                let sib = el.previousElementSibling;
                while (sib) { if (sib.tagName === el.tagName) idx++; sib = sib.previousElementSibling; }
                parts.unshift(el.tagName.toLowerCase() + '[' + idx + ']');
                el = el.parentElement;
            }
            return '/' + parts.join('/');
        }
        const results = [];
        const defaultRoles = {button: 'button', a: 'link', input: 'textbox',
            textarea: 'textbox', select: 'combobox', img: 'img', nav: 'navigation',
            main: 'main', header: 'banner', footer: 'contentinfo'};
        for (const el of document.querySelectorAll('body, body *')) {
            const rect = el.getBoundingClientRect();
            const cs = window.getComputedStyle(el);
            const tag = el.tagName.toLowerCase();
            const ownText = Array.from(el.childNodes).filter(n => n.nodeType === 3)
                .map(n => n.textContent).join(' ').trim();
            let ancestor = el;
            let hiddenReason = '';
            while (ancestor) {
                const ancestorStyle = window.getComputedStyle(ancestor);
                if (ancestorStyle.display === 'none') {
                    hiddenReason = 'display';
                    break;
                }
                if (Number(ancestorStyle.opacity) === 0) hiddenReason = 'opacity';
                ancestor = ancestor.parentElement;
            }
            if (!hiddenReason && ['hidden', 'collapse'].includes(cs.visibility)) hiddenReason = 'visibility';
            if (!hiddenReason && (rect.width < 2 || rect.height < 2)) hiddenReason = 'geometry';
            const visible = !hiddenReason;
            const clickable = ['a', 'button', 'input', 'select'].includes(tag) ||
                el.getAttribute('onclick') != null || cs.cursor === 'pointer';
            const overflow = tag !== 'body' && (rect.left < -5 || rect.right > window.innerWidth + 5);
            let textClipped = false;
            if (visible && ownText) {
                const textRects = Array.from(el.childNodes).filter(n => n.nodeType === 3 && n.textContent.trim())
                    .flatMap(n => {
                        const range = document.createRange();
                        range.selectNodeContents(n);
                        return Array.from(range.getClientRects());
                    });
                for (let parent = el; parent && !textClipped; parent = parent.parentElement) {
                    const style = window.getComputedStyle(parent);
                    const box = parent.getBoundingClientRect();
                    const clipX = ['hidden', 'clip'].includes(style.overflowX);
                    const clipY = ['hidden', 'clip'].includes(style.overflowY);
                    textClipped = textRects.some(r =>
                        (clipX && (r.left < box.left - 2 || r.right > box.right + 2)) ||
                        (clipY && (r.top < box.top - 2 || r.bottom > box.bottom + 2)));
                }
            }
            results.push({
                xpath: getXPath(el),
                parent_xpath: el.parentElement ? getXPath(el.parentElement) : null,
                id: el.id || '', tag,
                role: el.getAttribute('role') || defaultRoles[tag] || '',
                text: (el.textContent || '').trim().substring(0, 200),
                own_text: ownText.substring(0, 200),
                bbox: {x: rect.x + window.scrollX, y: rect.y + window.scrollY,
                       w: rect.width, h: rect.height},
                visible, hidden_reason: hiddenReason, text_clipped: textClipped,
                clickable, overflow, pointer_events: cs.pointerEvents,
                inline_style: el.getAttribute('style') || '',
                display: cs.display, position: cs.position,
                flex_direction: cs.flexDirection, grid: cs.display.includes('grid'),
                gap: cs.gap, align_items: cs.alignItems, justify_content: cs.justifyContent,
                children: Array.from(el.children).map(c => getXPath(c)),
            });
        }
        return {elements: results};
    }
    """
    viewport = _viewport(viewport)
    png_bytes, collected = _render_html(html_content, viewport, js_collect, html_path)
    with Image.open(io.BytesIO(png_bytes)) as image:
        width, height = image.size
    return {
        "screenshot_b64": base64.b64encode(png_bytes).decode(),
        "elements": collected["elements"],
        "invalid": collect_invalid_states(collected["elements"]),
        "html": collected["html"],
        "viewport": viewport,
        "screenshot_size": {"width": width, "height": height},
    }
