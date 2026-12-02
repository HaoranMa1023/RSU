"""Thin client for an OpenAI-compatible chat-completions endpoint.

The endpoint is configured through three environment variables:

* ``API_URL``: full URL of the chat-completions endpoint.
* ``API_KEY``: value sent verbatim in the ``Authorization`` header (include the
  ``Bearer`` prefix if the provider expects one).
* ``API_MODEL``: name of a vision-capable model.

The module exposes the two model calls used by RSU: single-pass screenshot-to-HTML
generation (the base generator and the global fallback) and local repair-candidate
generation for one DOM hole.
"""

import base64
import time
import os
import re
import requests
from pathlib import Path
from bs4 import BeautifulSoup

# Endpoint configuration, read once at import time.
API_KEY = os.environ.get("API_KEY", "")
URL = os.environ.get("API_URL", "")
MODEL = os.environ.get("API_MODEL", "gpt-4o-2024-11-20")


def _request_choice(messages: list[dict], max_tokens: int, retry: int = 5,
                    timeout: int = 120) -> dict:
    """Send one chat-completions request and return the first choice.

    Transport errors, non-200 responses, malformed payloads and empty contents are
    retried up to ``retry`` times with a two-second pause. Only the exception type is
    logged, so request details never reach the console.

    Raises:
        RuntimeError: If every attempt fails.
    """
    headers = {"Authorization": API_KEY}
    data = {
        "messages": messages,
        "model": MODEL,
        "max_tokens": max_tokens,
    }
    last_error = None
    for attempt in range(retry):
        try:
            resp = requests.post(URL, headers=headers, json=data, timeout=timeout)
            if resp.status_code != 200:
                raise ValueError(f"HTTP status {resp.status_code}")
            payload = resp.json()
            if not isinstance(payload, dict) or payload.get("error"):
                raise ValueError("Invalid API response or response error")
            choices = payload.get("choices")
            if not isinstance(choices, list) or not choices:
                raise ValueError("API response has no choices")
            choice = choices[0]
            content = choice["message"]["content"]
            if not isinstance(content, str) or not content.strip():
                raise ValueError("API response has empty or invalid content")
            if choice.get("finish_reason", "stop") not in ("stop", "length"):
                raise ValueError("API response has an unsuccessful finish reason")
            return choice
        except Exception as e:
            last_error = e
            print(f"  [api] request/response error (attempt {attempt+1}): {type(e).__name__}")
            if attempt + 1 < retry:
                time.sleep(2)
    raise RuntimeError(f"API call failed after {retry} attempts.") from last_error


def _post(messages: list[dict], max_tokens: int = 4096, retry: int = 5) -> str:
    """Return the message text of a response.

    Raises:
        RuntimeError: If the response was truncated by the token limit.
    """
    choice = _request_choice(messages, max_tokens, retry)
    if choice.get("finish_reason") == "length":
        raise RuntimeError("API response is truncated (finish_reason=length).")
    return choice["message"]["content"]


def image_to_b64_url(path: str) -> str:
    """Encode an image file as a base64 ``data:`` URL."""
    data = Path(path).read_bytes()
    ext = Path(path).suffix.lstrip(".").lower()
    if ext == "jpg":
        ext = "jpeg"
    return f"data:image/{ext};base64,{base64.b64encode(data).decode()}"


def bytes_to_b64_url(png_bytes: bytes) -> str:
    """Encode in-memory PNG bytes as a base64 ``data:`` URL."""
    return "data:image/png;base64," + base64.b64encode(png_bytes).decode()


def _user_messages(prompt: str, *image_urls: str) -> list[dict]:
    """Build a single-turn user message with optional leading images."""
    content = [
        {"type": "image_url", "image_url": {"url": url}} for url in image_urls
    ] + [{"type": "text", "text": prompt}] if image_urls else prompt
    return [{"role": "user", "content": content}]


def call_text(prompt: str, max_tokens: int = 4096) -> str:
    """Query the model with a text-only prompt."""
    return _post(_user_messages(prompt), max_tokens=max_tokens)


def call_vision(prompt: str, image_b64_url: str, max_tokens: int = 4096) -> str:
    """Query the model with one image followed by a text prompt."""
    return _post(_user_messages(prompt, image_b64_url), max_tokens=max_tokens)


def call_vision_two(prompt: str, img_url_1: str, img_url_2: str, max_tokens: int = 4096) -> str:
    """Query the model with two images followed by a text prompt."""
    return _post(_user_messages(prompt, img_url_1, img_url_2), max_tokens=max_tokens)


def _strip_markdown_fences(content: str) -> str:
    """Drop Markdown code-fence lines from a fenced model response."""
    raw = content.strip()
    if raw.startswith("```"):
        raw = "\n".join(
            line for line in raw.split("\n") if not line.strip().startswith("```")
        ).strip()
    return raw


def generate_html_from_screenshot(screenshot_path: str) -> str:
    """Generate a complete HTML page from a screenshot in a single pass.

    If the response is cut off by the token limit, the model is asked to continue for
    up to three turns and the chunks are concatenated.

    Raises:
        RuntimeError: If the output is still truncated or is not a complete HTML
            document.
    """
    img_url = image_to_b64_url(screenshot_path)
    prompt = (
        "You are an expert web developer. Given the screenshot of a webpage, "
        "generate a complete, self-contained HTML page that reproduces the layout. "
        "IMPORTANT: Keep CSS minimal (max ~60 lines). Focus on structure. "
        "Requirements:\n"
        "- Short inline styles or a compact <style> block.\n"
        "- Use semantic HTML5 elements.\n"
        "- Reproduce the visual layout: sections, cards, nav, buttons, text.\n"
        "- Do NOT use external fonts or CDN links.\n"
        "- Output ONLY raw HTML starting with <!DOCTYPE html>.\n"
        "- No markdown fences, no explanation."
    )
    messages = _user_messages(prompt, img_url)

    full_content = ""
    max_turns = 3

    for turn in range(max_turns):
        choice = _request_choice(messages, max_tokens=8000, timeout=180)
        chunk = choice["message"]["content"]
        finish = choice.get("finish_reason", "stop")
        full_content += chunk

        if finish != "length":
            break

        messages.append({"role": "assistant", "content": chunk})
        messages.append({"role": "user", "content": "Continue exactly from where you stopped, no repetition."})
    else:
        raise RuntimeError(f"HTML generation is still truncated after {max_turns} turns.")

    raw = _strip_markdown_fences(full_content)

    if not raw or "<html" not in raw.lower() or "</html>" not in raw.lower():
        raise RuntimeError("HTML generation returned an empty or incomplete document.")

    return raw


def generate_repair_candidate(
    full_html: str,
    hole_xpath: str,
    original_subtree_html: str,
    target_screenshot_b64_url: str,
    mismatch_description: str,
    hypothesis: str,
) -> str:
    """Generate one local repair candidate for a DOM hole.

    The model receives the target screenshot, the detected mismatches, a repair
    hypothesis, the page-level CSS as read-only context and the current subtree. It
    must return only the replacement inner HTML of the hole root, so the root tag and
    everything outside the subtree stay untouched.

    Args:
        full_html: Page that contains the hole.
        hole_xpath: XPath of the hole root.
        original_subtree_html: Outer HTML of the current subtree.
        target_screenshot_b64_url: Target screenshot as a ``data:`` URL.
        mismatch_description: Structural mismatches covered by the hole.
        hypothesis: Layout hypothesis the candidate should implement.

    Returns:
        The replacement inner HTML.

    Raises:
        RuntimeError: If the response is empty or contains a full-page document.
    """
    styles = "\n".join(str(style) for style in BeautifulSoup(full_html, "html.parser").find_all("style"))
    prompt = (
        "You are repairing a local DOM subtree in an HTML page.\n\n"
        "The target screenshot shows the desired layout.\n"
        f"The structural mismatch detected:\n{mismatch_description}\n\n"
        f"Repair hypothesis: {hypothesis}\n\n"
        f"Existing page CSS (read-only context):\n```html\n{styles}\n```\n\n"
        f"The hole element xpath: {hole_xpath}\n"
        f"The current subtree HTML:\n```html\n{original_subtree_html}\n```\n\n"
        "Rewrite ONLY the inner content of this subtree element to fix the mismatch. "
        "Do not replace or modify the subtree root tag or its attributes, "
        "and do not include the root wrapper or a full HTML/body document. "
        "Preserve key text, images, links, and interactive elements, "
        "except elements explicitly identified as extra by the mismatch. "
        "Use scoped CSS only; target the hole root or its descendants when overriding layout. "
        "Do not change styles outside the selected subtree. "
        "Output ONLY the replacement inner HTML, no explanation."
    )
    raw = _strip_markdown_fences(
        call_vision(prompt, target_screenshot_b64_url, max_tokens=2048)
    )
    if not raw:
        raise RuntimeError("Repair candidate returned empty content.")
    if re.search(r"<\s*/?\s*(?:html|body)(?=[\s/>])|<!doctype\b", raw, re.IGNORECASE):
        raise RuntimeError("Repair candidate must be inner HTML, not a full-page document.")
    return raw
