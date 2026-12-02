"""Qualitative case study on Design2Code pages.

For every case id the script generates a page from the target screenshot with the
base model (cached on disk), repairs it with RSU, and saves the target, generated
and repaired screenshots together with the repaired HTML and a metadata file.

Target screenshots are read from ``dataset/Design2Code/<case_id>.png`` and outputs
are written to ``pic/``, both relative to the repository root.
"""

import json
import shutil
from pathlib import Path

from api_client import generate_html_from_screenshot
from rsu_pipeline import run_rsu

REPO_ROOT = Path(__file__).resolve().parent
# Target screenshots are expected at dataset/Design2Code/<case_id>.png.
DATASET_DIR = REPO_ROOT / "dataset" / "Design2Code"
# All case-study outputs are written here.
PIC_DIR = REPO_ROOT / "pic"

# Design2Code page ids used in the case study.
CASE_IDS = ["10018", "11306"]


def save_bytes(path: Path, data: bytes):
    """Write ``data`` to ``path``, creating parent directories as needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    print(f"  Saved: {path.name}")


def _clear_case_outputs(case_label: str):
    """Delete the outputs of a previous run of this case.

    The cached generated HTML is kept.
    """
    for suffix in ("target.png", "generated.png", "repaired.png", "repaired.html", "meta.json"):
        (PIC_DIR / f"case_{case_label}_{suffix}").unlink(missing_ok=True)


def run_case(case_id: str, case_label: str):
    """Run one case and return True on success.

    Partial outputs are removed when the case fails.
    """
    try:
        _clear_case_outputs(case_label)
        return _run_case(case_id, case_label)
    except Exception as e:
        _clear_case_outputs(case_label)
        print(f"  ERROR: case {case_label} failed: {type(e).__name__}")
        return False


def _run_case(case_id: str, case_label: str):
    """Load or generate the HTML of a case, repair it and save all outputs."""
    print(f"\n{'='*60}")
    print(f"Case {case_label}: {case_id}")
    print(f"{'='*60}")

    target_png = DATASET_DIR / f"{case_id}.png"
    if not target_png.exists():
        print(f"  ERROR: {target_png.name} not found")
        return False

    gen_html_path = PIC_DIR / f"case_{case_label}_generated.html"
    generated_html = ""
    if gen_html_path.exists():
        generated_html = gen_html_path.read_text(encoding="utf-8")
        if generated_html.strip():
            print(f"  Loading cached generated HTML: {gen_html_path.name}")
    if not generated_html.strip():
        print("  Generating HTML from screenshot...")
        generated_html = generate_html_from_screenshot(str(target_png))
        if not isinstance(generated_html, str) or not generated_html.strip():
            raise RuntimeError("HTML generation returned empty content")
        gen_html_path.parent.mkdir(parents=True, exist_ok=True)
        gen_html_path.write_text(generated_html, encoding="utf-8")
        print(f"  Generated HTML saved: {gen_html_path.name}")

    print("  Running RSU pipeline...")
    result = run_rsu(
        target_screenshot_path=str(target_png),
        generated_html=generated_html,
        verbose=True,
    )

    if not result.get("success", False):
        # The pipeline already reports failures as an error type name.
        print(f"  ERROR: pipeline failed: {result.get('error') or 'unknown error'}")
        return False
    if not result.get("generated_screenshot_bytes") or not result.get("repaired_screenshot_bytes"):
        raise RuntimeError("Pipeline returned missing screenshots")
    if not isinstance(result.get("repaired_html"), str) or not result["repaired_html"].strip():
        raise RuntimeError("Pipeline returned empty repaired HTML")

    target_out = PIC_DIR / f"case_{case_label}_target.png"
    shutil.copy(str(target_png), str(target_out))
    print(f"  Saved target: {target_out.name}")

    gen_out = PIC_DIR / f"case_{case_label}_generated.png"
    save_bytes(gen_out, result["generated_screenshot_bytes"])

    rep_out = PIC_DIR / f"case_{case_label}_repaired.png"
    save_bytes(rep_out, result["repaired_screenshot_bytes"])
    rep_html_path = PIC_DIR / f"case_{case_label}_repaired.html"
    rep_html_path.write_text(result["repaired_html"], encoding="utf-8")
    print(f"  Saved repaired HTML: {rep_html_path.name}")

    meta_path = PIC_DIR / f"case_{case_label}_meta.json"
    meta = {
        "case_id": case_id,
        "success": True,
        "error": result.get("error"),
        "fallback": result["fallback"],
        "holes": result["holes"],
    }
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  Meta saved: {meta_path.name}")

    print(f"\n  Summary for case {case_label}:")
    print(f"    fallback: {result['fallback']}")
    print(f"    holes: {len(result['holes'])}")
    for h in result["holes"]:
        print(f"      xpath={h['xpath'][:50]}... U_v={h['U_v']:.3f}")
        print(f"      selected: {h['selected_hypothesis'][:80]}")

    return True


def main():
    """Run all case studies and print a summary."""
    PIC_DIR.mkdir(parents=True, exist_ok=True)

    successes = []
    for idx, case_id in enumerate(CASE_IDS):
        label = chr(ord("A") + idx)
        ok = run_case(case_id, label)
        if ok:
            successes.append(label)

    print(f"\n{'='*60}")
    print(f"Case study complete. Successful cases: {successes}")
    print(f"Screenshots saved to: {PIC_DIR.name}")
    print("\nFiles generated:")
    for label in successes:
        for suffix in ["target", "generated", "repaired"]:
            p = PIC_DIR / f"case_{label}_{suffix}.png"
            if p.exists():
                print(f"  {p.name}  ({p.stat().st_size // 1024} KB)")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
