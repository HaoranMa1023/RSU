# Render Structure Uncertainty (RSU)

Code for the paper **"Render Structure Uncertainty for HTML Repair in MLLM-based UI-to-Code Generation"** (NeurIPS 2026).

[Paper](https://openreview.net/forum?id=AW3Yb9jstt) | [NeurIPS 2026 page](https://neurips.cc/virtual/2026/poster/154842)

Haoran Ma\*, Jiechao Gao\*, Shisong Tang, Bing Han, Jifeng Hu, Hechang Chen (\* equal contribution)

RSU is a browser-grounded, post-generation repair layer for UI-to-Code systems. It takes a target screenshot and the HTML produced by any base generator, locates unreliable local DOM structures, and repairs them without retraining the generator. Instead of committing to a single error location or a single fix, RSU treats both as search spaces:

- **Attribution uncertainty.** A structural mismatch between the target and the generated page can be caused by several DOM subtrees. RSU maps mismatches to a small set of candidate *DOM holes*.
- **Repair uncertainty.** A DOM hole admits several repairs with different rendered behaviors. RSU generates multiple local candidates, renders them in the full-page context, and clusters them by rendered behavior.

The retained candidates form a compact Partial DOM candidate set, which is reranked globally to produce the final page.

## How it works

1. **Structure construction.** The target screenshot is parsed into a visual structure graph `G_x`. The generated page is rendered in Chromium and its render trace is converted into a DOM-anchored structure graph `G_y`, in which every node links back to the DOM subtree that produced it.
2. **Attribution.** The two graphs are matched hierarchically. Missing nodes, extra nodes, geometry mismatches, and relation mismatches are mapped to candidate DOM holes, and a compact hole set is selected by greedy set cover. If the selected holes explain too few mismatches, RSU falls back to full-page regeneration.
3. **Local repair.** For each hole, `K` candidates (including a no-op that keeps the original subtree) are generated, rendered, and summarized by a render-structure signature. Candidates are clustered by signature distance and one representative per cluster is kept.
4. **Selection.** All combinations of retained candidates are composed into full pages and reranked with a structure-oriented score `Q` (visual similarity, layout-relation F1, slot-coverage F1, and role-consistency F1). The no-op is always retained, so the output never scores below the input page under `Q`.

## Repository structure

| File | Description |
| --- | --- |
| `run_rsu.py` | Command-line entry point |
| `rsu_pipeline.py` | End-to-end pipeline (`run_rsu`) and target-screenshot parsing |
| `structure_graph.py` | Structure graph data types, repeat-group detection, and layout relations |
| `browser_render.py` | Playwright rendering and render-trace collection |
| `attribution.py` | Graph matching, mismatch detection, and DOM-hole proposal |
| `repair.py` | Candidate generation, render-structure signatures, clustering, scoring, and reranking |
| `api_client.py` | Client for an OpenAI-compatible vision chat-completions API |
| `structure_parser.py` | Learned screenshot structure parser (model, training, and inference) |
| `d2c_metrics.py` | Design2Code metrics: Block, Text, Position, Color, and CLIP |
| `run_case_study.py` | Qualitative case study on Design2Code pages |
| `tests/` | Offline regression tests |

## Installation

Python 3.9 or later is required.

```bash
pip install -r requirements.txt
playwright install chromium
```

## Configuration

RSU calls a vision-capable model through an OpenAI-compatible chat-completions endpoint, configured with environment variables:

```bash
export API_URL="https://your-endpoint/v1/chat/completions"
export API_KEY="Bearer your-api-key"
export API_MODEL="your-vision-model"
```

| Variable | Description |
| --- | --- |
| `API_URL` | URL of the chat-completions endpoint. |
| `API_KEY` | Value of the `Authorization` header, sent as is. Include the `Bearer` prefix if your provider expects it. |
| `API_MODEL` | Model name. Defaults to `gpt-4o-2024-11-20`. |
| `STRUCTURE_PARSER_CKPT` | Optional path to a structure parser checkpoint. When unset, the target screenshot is parsed with the vision model. |

## Usage

### Command line

```bash
python run_rsu.py --target target.png --html generated.html --output repaired.html
```

`--target` is the target screenshot and `--html` is the page produced by your base generator.

| Option | Default | Description |
| --- | --- | --- |
| `--output` | `repaired.html` | Where to write the repaired HTML |
| `--screenshot` | none | Also save a PNG render of the repaired page |
| `--holes` | 3 | Maximum number of DOM holes per page (`B`) |
| `--candidates` | 8 | Local candidates per hole, including the no-op (`K`) |
| `--representatives` | 3 | Candidates retained per hole after clustering (`L_c`) |
| `--quiet` | off | Suppress progress messages |

### Python

```python
from pathlib import Path

from rsu_pipeline import run_rsu

result = run_rsu(
    target_screenshot_path="target.png",
    generated_html=Path("generated.html").read_text(encoding="utf-8"),
    B=3,
    K=8,
    L_c=3,
)
if not result["success"]:
    raise RuntimeError(result["error"])
Path("repaired.html").write_text(result["repaired_html"], encoding="utf-8")
```

`run_rsu` returns a dictionary with the repaired page (`repaired_html`), PNG renders before and after repair (`generated_screenshot_bytes`, `repaired_screenshot_bytes`), per-hole details (`holes`: XPath, mismatch description, repair uncertainty `U_v`, and selected hypothesis), and a `fallback` flag.

Pages are rendered at the width of the target screenshot with device scale factor 1 and animations disabled. The experiments in the paper use a 1440 x 900 viewport.

## Case study

`run_case_study.py` runs the qualitative case study on two Design2Code pages. Place the target screenshots at `dataset/Design2Code/<case_id>.png` (see the [Design2Code repository](https://github.com/NoviScl/Design2Code) for the dataset) and run:

```bash
python run_case_study.py
```

For each case, the script generates a page with the base model (cached as `pic/case_<label>_generated.html`), repairs it with RSU, and writes the target, generated, and repaired screenshots, the repaired HTML, and a metadata file to `pic/`.

## Evaluation

`d2c_metrics.py` implements the five Design2Code metrics. To score a directory of predictions, the reference directory must contain `<name>.html` and `<name>.png` for every prediction `<name>.html`:

```python
from d2c_metrics import evaluate_directory

scores = evaluate_directory("predictions", "dataset/Design2Code")
print(scores["_mean"])
```

## Tests

```bash
python -m pytest tests
```

The tests run offline: they never call a model API or download model weights. Some of them render pages with Chromium.

## Citation

```bibtex
@inproceedings{ma2026rsu,
  title     = {Render Structure Uncertainty for HTML Repair in MLLM-based UI-to-Code Generation},
  author    = {Ma, Haoran and Gao, Jiechao and Tang, Shisong and Han, Bing and Hu, Jifeng and Chen, Hechang},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026},
  url       = {https://openreview.net/forum?id=AW3Yb9jstt}
}
```

## License

This project is released under the [MIT License](LICENSE). `d2c_metrics.py` contains code adapted from [Design2Code](https://github.com/NoviScl/Design2Code); see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
