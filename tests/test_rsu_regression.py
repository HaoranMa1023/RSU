"""Offline regression tests for the RSU pipeline.

The tests never contact a model API and never download model weights. Tests that
exercise real rendering use Playwright's Chromium.
"""

import base64
from copy import deepcopy
import io
import json
import pickle
from pathlib import Path
import sys
from unittest.mock import Mock

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np
from PIL import Image
import torch
from bs4 import BeautifulSoup

import api_client
import attribution
import browser_render
import d2c_metrics
import repair
import rsu_pipeline as pipeline
import run_case_study as case_study
import structure_graph as sg
import structure_parser as parser


@pytest.fixture(autouse=True)
def offline_guard(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Regression tests must not contact an API or download model weights")

    monkeypatch.setattr(api_client.requests.sessions.Session, "request", forbidden)
    monkeypatch.setattr(d2c_metrics, "_get_clip", forbidden)
    monkeypatch.setattr(torch.hub, "download_url_to_file", forbidden)
    monkeypatch.setattr(pipeline, "_PARSER_CKPT", "")
    for name in ("call_vision", "generate_html_from_screenshot", "generate_repair_candidate"):
        monkeypatch.setattr(pipeline, name, forbidden)


@pytest.fixture
def cpu_seed():
    old_threads = torch.get_num_threads()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        torch.set_num_threads(1)
        try:
            yield
        finally:
            torch.set_num_threads(old_threads)


def node(nid, box, kind="text_block", xpath=None, parent=None):
    return sg.StructNode(nid, kind, sg.BBox(*box), dom_xpath=xpath, parent_xpath=parent)


def element(xpath, box, tag="div", parent=None, **attrs):
    return dict(xpath=xpath, bbox=dict(zip(("x", "y", "w", "h"), box)),
                tag=tag, parent_xpath=parent, visible=True, **attrs)


def edge_set(graph):
    return {(e.src, e.dst, e.rel) for e in graph.edges}


def paired_graphs(expected, actual):
    a = [node("t1", (10, 10, 40, 20)), node("t2", (100, 10, 40, 20))]
    b = [node("z9", (10, 10, 40, 20)), node("a0", (100, 10, 40, 20))]
    return (sg.StructureGraph(a, [sg.StructEdge("t1", "t2", expected)]),
            sg.StructureGraph(b, [sg.StructEdge(*actual)]))


@pytest.mark.parametrize("relation", ["same_row", "same_col", "aligned_left", "repeat"])
def test_symmetric_relations_ignore_id_and_edge_orientation(relation):
    target, generated = paired_graphs(relation, ("a0", "z9", relation))
    assert attribution.match_graphs(target, generated) == []


def test_above_and_reversed_below_are_equivalent():
    target, generated = paired_graphs("above", ("a0", "z9", "below"))
    assert attribution.match_graphs(target, generated) == []


@pytest.mark.parametrize("actual", [("a0", "z9", "above"), ("z9", "a0", "same_col")])
def test_changed_direction_or_relation_is_detected(actual):
    target, generated = paired_graphs("above", actual)
    mismatches = attribution.match_graphs(target, generated)
    assert mismatches and all(m.kind == "relation" for m in mismatches)
    assert set(mismatches[0].gen_node_ids) == {"z9", "a0"}


def test_removed_relation_is_detected():
    target, generated = paired_graphs("same_row", ("z9", "a0", "same_row"))
    generated.edges.clear()
    assert any(m.kind == "relation" for m in attribution.match_graphs(target, generated))


def test_containment_points_parent_to_child_regardless_of_node_order():
    parent = node("parent", (0, 0, 300, 200), "section")
    child = node("child", (20, 20, 30, 20))
    for nodes in ([parent, child], [child, parent]):
        graph = sg.populate_graph_relations(sg.StructureGraph(deepcopy(nodes)))
        assert ("parent", "child", "inside") in edge_set(graph)
        assert ("child", "parent", "inside") not in edge_set(graph)
    target = sg.populate_graph_relations(sg.StructureGraph(deepcopy([parent, child])))
    generated = sg.populate_graph_relations(sg.StructureGraph(deepcopy([child, parent])))
    assert attribution.match_graphs(target, generated) == []


def test_equal_boxes_follow_explicit_dom_parent_without_mutual_containment():
    parent = node("p", (0, 0, 100, 100), "container", "/html[1]/body[1]/div[1]")
    child = node("c", (0, 0, 100, 100), "image", parent.dom_xpath + "/img[1]", parent.dom_xpath)
    graph = sg.populate_graph_relations(sg.StructureGraph([child, parent]))
    assert {e for e in edge_set(graph) if e[2] == "inside"} == {("p", "c", "inside")}


def test_repeats_are_local_to_parent_not_global_similar_slots():
    nodes = [node("a", (10, 10, 40, 20), parent='//*[@id="left"]'),
             node("b", (60, 10, 40, 20), parent='//*[@id="left"]'),
             node("c", (110, 10, 40, 20), parent='//*[@id="right"]'),
             node("d", (160, 10, 40, 20), parent='//*[@id="right"]')]
    graph = sg.populate_graph_relations(sg.StructureGraph(nodes))
    groups = [n for n in graph.nodes if n.node_type == "repeat_group"]
    assert {frozenset(g.repeat_members) for g in groups} == {frozenset(("a", "b")), frozenset(("c", "d"))}
    assert all(g.repeat_count == 2 and g.repeat_direction == "row" for g in groups)


def test_repeat_inference_is_idempotent_and_updates_after_geometry_change():
    graph = sg.StructureGraph([node("a", (0, 0, 40, 20)), node("b", (50, 0, 40, 20))])
    sg.populate_graph_relations(graph)
    first = deepcopy(graph)
    sg.populate_graph_relations(graph)
    assert graph == first
    graph.node_by_id("b").bbox.x = 1000
    sg.populate_graph_relations(graph)
    assert not any(n.node_type == "repeat_group" for n in graph.nodes)
    assert all(n.repeat_count == 1 and not n.repeat_direction for n in graph.nodes)
    assert not any(e.rel == "repeat" for e in graph.edges)


@pytest.mark.parametrize("metadata", [dict(repeat_count=3), dict(repeat_direction="column")])
def test_explicit_repeat_metadata_mismatch_is_detected(metadata):
    target = node("t", (0, 0, 200, 100), "repeat_group")
    generated = node("g", (0, 0, 200, 100), "repeat_group")
    for key, value in metadata.items():
        setattr(target, key, value)
    assert any(m.kind == "relation" for m in attribution.match_graphs(
        sg.StructureGraph([target]), sg.StructureGraph([generated])))


@pytest.fixture
def id_dom():
    body, panel, a, b, other = [f'//*[@id="{name}"]' for name in ("body", "panel/one", "a", "b", "other")]
    return [element(body, (0, 0, 800, 600), "body", children=[panel, other]),
            element(panel, (10, 10, 300, 200), parent=body, display="flex", children=[a, b]),
            element(a, (20, 20, 10, 10), "span", parent=panel),
            element(b, (50, 20, 10, 10), "span", parent=panel),
            element(other, (400, 10, 200, 150), parent=body, display="grid")]


def test_layout_lca_uses_explicit_id_parents_including_slashes(id_dom):
    assert attribution.layout_lca([id_dom[2]["xpath"], id_dom[3]["xpath"]], id_dom) == id_dom[1]["xpath"]
    assert attribution.layout_lca([], id_dom) is None


def test_layout_lca_can_resolve_children_metadata_without_parent_links(id_dom):
    dom = deepcopy(id_dom)
    for el in dom:
        el.pop("parent_xpath")
    assert attribution.layout_lca([dom[2]["xpath"], dom[3]["xpath"]], dom) == dom[1]["xpath"]


def test_tiny_leaf_geometry_promotes_to_legal_layout_parent(id_dom):
    leaf = node("leaf", (20, 20, 10, 10), xpath=id_dom[2]["xpath"])
    holes = attribution.propose_holes([attribution.Mismatch("m1", "geometry", gen_node_ids=["leaf"])],
                                    sg.StructureGraph(), sg.StructureGraph([leaf]), id_dom)
    assert [h.xpath for h in holes] == [id_dom[1]["xpath"]]
    assert holes[0].covered_mismatch_ids == {"m1"}


def test_holes_cover_related_leaves_without_ancestor_conflicts(id_dom):
    nodes = [node("a", (20, 20, 10, 10), xpath=id_dom[2]["xpath"]),
             node("b", (50, 20, 10, 10), xpath=id_dom[3]["xpath"]),
             node("other", (400, 10, 200, 150), "container", id_dom[4]["xpath"])]
    mismatches = [attribution.Mismatch("relation", "relation", gen_node_ids=["a", "b"]),
                  attribution.Mismatch("leaf", "geometry", gen_node_ids=["a"]),
                  attribution.Mismatch("separate", "geometry", gen_node_ids=["other"])]
    holes = attribution.propose_holes(mismatches, sg.StructureGraph(), sg.StructureGraph(nodes), id_dom)
    assert {h.xpath for h in holes} == {id_dom[1]["xpath"], id_dom[4]["xpath"]}
    assert set().union(*(h.covered_mismatch_ids for h in holes)) == {m.mismatch_id for m in mismatches}
    parents = {e["xpath"]: e.get("parent_xpath") for e in id_dom}
    for a in holes:
        for b in holes:
            if a is not b:
                assert a.xpath not in attribution._ancestor_chain(b.xpath, parents)


def test_missing_leaf_uses_matched_enclosing_container(id_dom):
    target = sg.StructureGraph([node("p", (10, 10, 300, 200), "container"), node("missing", (20, 20, 20, 20))])
    generated = sg.StructureGraph([node("p2", (10, 10, 300, 200), "container", id_dom[1]["xpath"])])
    holes = attribution.propose_holes([attribution.Mismatch("m", "missing_node", target_node_id="missing")],
                                    target, generated, id_dom)
    assert [h.xpath for h in holes] == [id_dom[1]["xpath"]]


def test_backbone_identical_patches_encode_both_rows_and_columns(cpu_seed):
    backbone = parser._LightweightPatchBackbone(None)
    tokens = backbone(torch.zeros(1, 3, 32, 48))
    assert tokens.shape[:2] == (1, 6)
    assert not torch.allclose(tokens[:, 0], tokens[:, 1])
    assert not torch.allclose(tokens[:, 0], tokens[:, 3])
    assert torch.isfinite(tokens).all()


def test_parser_training_loss_reaches_backbone_and_optimizer_updates_it(cpu_seed):
    model = parser.StructureParserModel(None, max_nodes=2, d_model=32, nhead=4, num_decoder_layers=1)
    types, boxes, mask = parser._encode_labels([
        dict(type="button", x_pct=10, y_pct=20, w_pct=30, h_pct=15)], max_nodes=2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    logits, preds = model(torch.randn(1, 3, 32, 48))
    loss = parser._loss_fn(logits, preds, types[None], boxes[None], mask[None])
    loss.backward()
    weights = [p for p in model.backbone.parameters() if p.grad is not None and p.grad.abs().sum() > 0]
    assert weights and all(torch.isfinite(p.grad).all() for p in weights)
    before = [p.detach().clone() for p in weights]
    optimizer.step()
    assert any(not torch.equal(a, p) for a, p in zip(before, weights))


@pytest.mark.parametrize("constructor", [parser._LightweightPatchBackbone, parser.StructureParserInference])
def test_missing_explicit_checkpoint_errors_with_path(tmp_path, constructor):
    missing = tmp_path / "missing_checkpoint.pth"
    with pytest.raises(FileNotFoundError, match="missing_checkpoint"):
        constructor(str(missing))


def test_freezing_random_backbone_is_rejected():
    with pytest.raises(ValueError, match="freeze_backbone.*local backbone weights"):
        parser.StructureParserModel(None, freeze_backbone=True)


def test_incompatible_checkpoint_has_clear_error(tmp_path, cpu_seed):
    path = tmp_path / "legacy.pth"
    torch.save({"model_state": {"legacy.weight": torch.zeros(1)}}, path)
    with pytest.raises(ValueError, match="Incompatible parser checkpoint.*lightweight_patch_2d_v1"):
        parser.StructureParserInference(str(path), device="cpu")


def response(content="ok", finish="stop", status=200, payload=None):
    if payload is None:
        payload = {"choices": [{"message": {"content": content}, "finish_reason": finish}]}
    return Mock(status_code=status, json=Mock(return_value=payload))


def test_api_retries_transport_http_and_malformed_response_then_succeeds(monkeypatch):
    post = Mock(side_effect=[api_client.requests.exceptions.Timeout("offline"),
                            response(status=503), response(payload={"choices": []}), response("valid")])
    sleep = Mock()
    monkeypatch.setattr(api_client.requests, "post", post)
    monkeypatch.setattr(api_client.time, "sleep", sleep)
    assert api_client._post([{"role": "user", "content": "test"}], max_tokens=31, retry=4) == "valid"
    assert post.call_count == 4 and sleep.call_count == 3
    assert all(c.kwargs["json"]["max_tokens"] == 31 for c in post.call_args_list)


@pytest.mark.parametrize("payload", [
    {}, {"choices": []}, {"error": "failed"},
    {"choices": [{"message": {"content": "  "}}]},
    {"choices": [{"message": {"content": None}}]},
    {"choices": [{"message": {"content": "blocked"}, "finish_reason": "content_filter"}]},
])
def test_api_invalid_or_empty_response_exhausts_retries(monkeypatch, payload):
    post = Mock(return_value=response(payload=payload))
    sleep = Mock()
    monkeypatch.setattr(api_client.requests, "post", post)
    monkeypatch.setattr(api_client.time, "sleep", sleep)
    with pytest.raises(RuntimeError, match="failed after 2 attempts") as exc:
        api_client._post([], retry=2)
    assert exc.value.__cause__ is not None
    assert post.call_count == 2 and sleep.call_count == 1


@pytest.fixture
def screenshot_path(tmp_path):
    path = tmp_path / "target.png"
    Image.new("RGB", (80, 60), "white").save(path)
    return path


def test_html_generation_continues_truncated_chunk_until_complete(monkeypatch, screenshot_path):
    calls = []
    chunks = iter([response("<!DOCTYPE html><html><body>", "length").json()["choices"][0],
                   response("ok</body></html>").json()["choices"][0]])

    def request(messages, **kwargs):
        calls.append(deepcopy(messages))
        return next(chunks)

    monkeypatch.setattr(api_client, "_request_choice", request)
    assert (api_client.generate_html_from_screenshot(str(screenshot_path))
            == "<!DOCTYPE html><html><body>ok</body></html>")
    assert len(calls) == 2
    assert calls[1][-2]["role"] == "assistant" and calls[1][-1]["role"] == "user"


def test_html_generation_rejects_still_truncated_document(monkeypatch, screenshot_path):
    request = Mock(return_value=response("<html></html>", "length").json()["choices"][0])
    monkeypatch.setattr(api_client, "_request_choice", request)
    with pytest.raises(RuntimeError, match="still truncated"):
        api_client.generate_html_from_screenshot(str(screenshot_path))
    assert request.call_count == 3


@pytest.mark.parametrize("content", [" ", "<!DOCTYPE html><html><body>partial", "not html"])
def test_html_generation_rejects_incomplete_document(monkeypatch, screenshot_path, content):
    monkeypatch.setattr(api_client, "_request_choice", Mock(return_value=response(content).json()["choices"][0]))
    with pytest.raises(RuntimeError, match="empty or incomplete"):
        api_client.generate_html_from_screenshot(str(screenshot_path))


def test_metrics_module_worker_pickle_roundtrip_and_missing_reference(tmp_path):
    worker = pickle.loads(pickle.dumps(d2c_metrics._score_one))
    assert worker(tmp_path / "absent.html", str(tmp_path)) == ("absent.html", None)


def test_metrics_worker_passes_explicit_reference_files(monkeypatch, tmp_path):
    pred = tmp_path / "pred" / "case.html"
    ref = tmp_path / "ref"
    ref.mkdir()
    (ref / "case.html").write_text("<html></html>", encoding="utf-8")
    Image.new("RGB", (80, 60)).save(ref / "case.png")
    expected = {"text": 1.0}
    score = Mock(return_value=expected)
    monkeypatch.setattr(d2c_metrics, "design2code_score_from_files", score)
    assert d2c_metrics._score_one(pred, str(ref)) == ("case.html", expected)
    score.assert_called_once_with(str(pred), str(ref / "case.html"), str(ref / "case.png"))


@pytest.fixture
def original_html():
    return ('<!DOCTYPE html>\r\n<html><head><title>Original</title></head><body>\r\n'
            '<div id="panel/one" class="keep"><p data-x="1">Old &amp; text</p></div>'
            '<div id="sibling"><p>Untouched</p></div></body></html>')


@pytest.mark.parametrize("mode", ["empty", "id", "absolute"])
def test_dom_noop_preserves_original_bytes(original_html, mode):
    if mode == "empty":
        replacements = {}
    else:
        xpath = '//*[@id="panel/one"]' if mode == "id" else "/html[1]/body[1]/div[1]"
        subtree = repair.extract_subtree_html(original_html, xpath)
        inner = BeautifulSoup(subtree, "html.parser").div.decode_contents()
        replacements = {xpath: inner}
    assert repair.compose(original_html, replacements).encode("utf-8") == original_html.encode("utf-8")


@pytest.mark.parametrize("xpath", ['//*[@id="panel/one"]', "/html[1]/body[1]/div[1]"])
def test_dom_replacement_preserves_anchor_id_attributes_and_sibling(original_html, xpath):
    patched = repair.replace_subtree(original_html, xpath, "<button>New</button><span>Second</span>")
    soup = BeautifulSoup(patched, "html.parser")
    panel = soup.find(id="panel/one")
    assert panel["class"] == ["keep"]
    assert [el.name for el in panel.find_all(recursive=False)] == ["button", "span"]
    assert panel.get_text() == "NewSecond"
    assert soup.find(id="sibling").get_text() == "Untouched"
    assert soup.title.string == "Original"


@pytest.mark.parametrize("paths", [
    ('//*[@id="panel/one"]', "/html[1]/body[1]/div[1]/p[1]"),
    ('//*[@id="panel/one"]', "/html[1]/body[1]/div[1]"),
])
def test_compose_rejects_overlapping_or_aliased_holes(original_html, paths):
    with pytest.raises(ValueError, match="overlapping"):
        repair.compose(original_html, {xp: "new" for xp in paths})


def test_compose_disjoint_holes_is_order_independent(original_html):
    replacements = {'//*[@id="panel/one"]': "<p>A</p>", '//*[@id="sibling"]': "<p>B</p>"}
    assert repair.compose(original_html, replacements) == repair.compose(
        original_html, dict(reversed(list(replacements.items()))))


@pytest.mark.parametrize("fragment", ["<html><body>bad</body></html>", "<body>bad</body>"])
def test_local_replacement_rejects_full_page(original_html, fragment):
    with pytest.raises(ValueError, match="fragment"):
        repair.replace_subtree(original_html, '//*[@id="panel/one"]', fragment)


def test_missing_and_ambiguous_id_anchors_fail(original_html):
    with pytest.raises(ValueError, match="missing or ambiguous"):
        repair.extract_subtree_html(original_html, '//*[@id="missing"]')
    duplicated = original_html.replace('id="sibling"', 'id="panel/one"')
    with pytest.raises(ValueError, match="missing or ambiguous"):
        repair.extract_subtree_html(duplicated, '//*[@id="panel/one"]')


def test_hungarian_iou_is_order_invariant_and_penalizes_unmatched_boxes():
    boxes = [dict(x=0, y=0, w=0.2, h=0.2), dict(x=0.5, y=0.5, w=0.3, h=0.3)]
    assert repair._hungarian_mean_iou(boxes, list(reversed(boxes))) == pytest.approx(1.0)
    assert repair._hungarian_mean_iou(boxes, boxes[:1]) == pytest.approx(0.5)
    assert repair._hungarian_mean_iou(boxes[:1], boxes) == pytest.approx(0.5)
    assert repair._hungarian_mean_iou([], []) == 1.0
    assert repair._hungarian_mean_iou(boxes, []) == 0.0


def test_render_distance_is_symmetric_and_zero_for_reordered_boxes():
    a = repair.signature_from_graph(
        sg.StructureGraph([node("a", (0, 0, 20, 20)), node("b", (40, 40, 30, 30))]), 100, 100)
    b = deepcopy(a)
    b.boxes.reverse()
    assert repair.render_distance(a, b) == pytest.approx(0.0)
    b.boxes.pop()
    b.roles = {"button"}
    assert repair.render_distance(a, b) == pytest.approx(repair.render_distance(b, a))
    assert repair.render_distance(a, b) > 0.0


def test_candidate_api_failure_keeps_noop(original_html):
    api = Mock(side_effect=RuntimeError("offline failure"))
    hole = attribution.DOMHole("h", '//*[@id="panel/one"]')
    candidates = repair.generate_candidates_for_hole(original_html, hole, ["geometry mismatch"], "unused", api, K=3)
    assert len(candidates) == 1 and candidates[0].cand_id == "s0"
    assert repair.replace_subtree(original_html, hole.xpath, candidates[0].inner_html) == original_html
    assert api.call_count == 2


def test_local_scoring_and_representatives_keep_noop_and_best_mock_score(monkeypatch, original_html, screenshot_path):
    hole = attribution.DOMHole("h", '//*[@id="panel/one"]')
    candidates = repair.generate_candidates_for_hole(
        original_html, hole, [], "unused", Mock(return_value="<p>Worse</p>"), K=2)
    candidates.append(repair.Candidate("s2", "<p>Better</p>", "improved"))
    empty_sig = repair.signature_from_graph(sg.StructureGraph(), 800, 600)
    dom = fake_initial_dom(screenshot_path, original_html)
    dom["elements"] = [element('/html[1]/body[1]/div[1]', (0, 0, 50, 40), id='panel/one')]
    monkeypatch.setattr(repair, "render_html_and_collect_dom", Mock(return_value=dom))
    scores = {"Old &amp; text": 0.8, "Worse": 0.2, "Better": 0.9}

    def mock_score(html, *args, **kwargs):
        return next(score for text, score in scores.items() if text in html)

    monkeypatch.setattr(repair, "score_q", mock_score)
    scored = repair.render_and_score_candidates(
        candidates, original_html, hole, screenshot_path.read_bytes(), empty_sig)
    for candidate in scored:
        candidate.cluster_id = 1
    reps = repair.select_representatives(scored, L_c=2)
    assert reps[0].cand_id == "s0"
    assert max(c.q_score for c in reps) == pytest.approx(0.9)
    assert max(c.q_score for c in reps) >= scored[0].q_score
    assert {c.cand_id for c in reps} == {"s0", "s2"}


@pytest.mark.parametrize("candidate_score", [0.1, 0.8, 0.95])
def test_global_rerank_never_degrades_baseline_with_mock_score(monkeypatch, original_html, candidate_score):
    hole = attribution.DOMHole("h", '//*[@id="panel/one"]')
    sig = repair.signature_from_graph(sg.StructureGraph(), 800, 600)
    monkeypatch.setattr(repair, "score_q", lambda html, *args: candidate_score if "Changed" in html else 0.8)
    result = repair.global_rerank(
        original_html, [hole], [[repair.Candidate("s1", "<p>Changed</p>", "change")]], b"", sig)
    assert repair.score_q(result, b"", sig) >= 0.8
    if candidate_score <= 0.8:
        assert result.encode("utf-8") == original_html.encode("utf-8")
    else:
        assert "Changed" in result


def test_global_rerank_scores_combinations_not_independent_hole_scores(monkeypatch, original_html):
    holes = [attribution.DOMHole("a", '//*[@id="panel/one"]'), attribution.DOMHole("b", '//*[@id="sibling"]')]
    reps = [[repair.Candidate("s0", "", "noop"), repair.Candidate("s1", "<p>ChangeA</p>", "A", q_score=1)],
            [repair.Candidate("s0", "", "noop"), repair.Candidate("s1", "<p>ChangeB</p>", "B", q_score=1)]]
    sig = repair.signature_from_graph(sg.StructureGraph(), 800, 600)

    def score(html, *args):
        a, b = "ChangeA" in html, "ChangeB" in html
        return 0.1 if a and b else 0.9 if a else 0.85 if b else 0.8

    monkeypatch.setattr(repair, "score_q", score)
    result = repair.global_rerank(original_html, holes, reps, b"", sig)
    assert "ChangeA" in result and "ChangeB" not in result
    assert score(result) == pytest.approx(0.9)


@pytest.fixture(scope="module")
def browser_page():
    html = '''<!DOCTYPE html><html><head><meta charset="utf-8">
    <meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
    <style>
    * { box-sizing: border-box; } body { margin:0; font:20px Arial; }
    #panel { display:flex; gap:24px; padding:24px; width:100%; height:240px; }
    article { width:300px; height:180px; padding:16px; background:#e0edf9; }
    p { margin:0 0 20px; } button { width:120px; height:40px; }
    @media(min-width:1000px) { #panel { flex-direction:column; height:500px; } }
    </style></head><body><main id="panel"><article id="first"><p>Alpha card</p>
    <button>Choose Alpha</button></article><article id="second"><p>Beta card</p>
    <button>Choose Beta</button></article></main></body></html>'''
    viewport = {"width": 800, "height": 600}
    dom = browser_render.render_html_and_collect_dom(html, viewport=viewport)
    png = base64.b64decode(dom["screenshot_b64"])
    return html, viewport, dom, png


def test_real_chromium_collects_800_viewport_and_absolute_parent_xpath(browser_page):
    _, viewport, dom, png = browser_page
    assert dom["viewport"] == viewport
    assert dom["screenshot_size"] == {"width": 800, "height": 600}
    with Image.open(io.BytesIO(png)) as image:
        assert image.size == (800, 600)
    by_id = {el["id"]: el for el in dom["elements"] if el["id"]}
    assert by_id["panel"]["bbox"]["w"] == pytest.approx(800)
    for name in ("first", "second"):
        assert by_id[name]["parent_xpath"] == by_id["panel"]["xpath"]
        assert by_id[name]["xpath"].startswith(by_id["panel"]["xpath"] + "/")
        assert by_id[name]["xpath"] in by_id["panel"]["children"]
    assert by_id["first"]["bbox"]["y"] == pytest.approx(by_id["second"]["bbox"]["y"])
    assert by_id["second"]["bbox"]["x"] > by_id["first"]["bbox"]["x"]


def test_real_chromium_screenshot_api_respects_viewport_and_output(tmp_path, browser_page):
    html, viewport, _, _ = browser_page
    path = tmp_path / "render.png"
    png = browser_render.render_html_to_screenshot(html, str(path), viewport=viewport)
    assert path.read_bytes() == png
    with Image.open(io.BytesIO(png)) as image:
        assert image.size == (800, 600)


def test_real_chromium_score_same_target_is_near_one(browser_page):
    html, viewport, dom, png = browser_page
    graph = sg.build_structure_graph(dom["elements"], viewport_w=800)
    sig = repair.signature_from_graph(graph, 800, 600, viewport)
    assert sig.slots["text"] == 2 and sig.slots["button"] == 2
    assert repair.score_q(html, png, sig) >= 0.99


def test_real_chromium_local_signature_accepts_id_and_absolute_xpath(browser_page):
    _, _, dom, _ = browser_page
    root = next(el for el in dom["elements"] if el["id"] == "panel")
    absolute = repair.extract_signature(dom["elements"], root["xpath"])
    anchored = repair.extract_signature(dom["elements"], '//*[@id="panel"]')
    assert absolute == anchored
    assert absolute.slots["text"] == 2 and absolute.slots["button"] == 2
    assert absolute.repeat["count"] == 2
    assert absolute.repeat["direction"] == "row"
    assert absolute.invalid["overlap"] == 0


def test_real_chromium_design2code_identity_at_800_without_clip_download(monkeypatch, tmp_path, browser_page):
    html, _, _, _ = browser_page
    html_path = tmp_path / "reference.html"
    png_path = tmp_path / "reference.png"
    html_path.write_text(html, encoding="utf-8")
    d2c_metrics._render_html_to_png(str(html_path), str(png_path), viewport={"width": 800, "height": 900})
    with Image.open(png_path) as image:
        assert image.size == (800, 900)
    clip_calls = []

    def offline_image_similarity(pred, ref, pred_blocks, ref_blocks):
        with Image.open(pred) as a, Image.open(ref) as b:
            assert a.size == b.size == (800, 900)
            assert np.array_equal(np.asarray(a), np.asarray(b))
        assert pred_blocks and ref_blocks
        clip_calls.append((len(pred_blocks), len(ref_blocks)))
        return 1.0

    monkeypatch.setattr(d2c_metrics, "_clip_sim", offline_image_similarity)
    scores = d2c_metrics.design2code_score(html, str(png_path), str(html_path))
    assert clip_calls
    for metric in ("block", "text", "position", "color"):
        assert scores[metric] >= 0.99, (metric, scores)
    assert scores["clip"] == 1.0
    assert {p.name for p in tmp_path.iterdir()} == {"reference.html", "reference.png"}


def test_api_post_rejects_length_finish(monkeypatch):
    post = Mock(return_value=response("partial", finish="length"))
    monkeypatch.setattr(api_client.requests, "post", post)
    with pytest.raises(RuntimeError, match="truncated.*length"):
        api_client._post([], retry=1)
    assert post.call_count == 1


@pytest.mark.parametrize("fragment", [" ", "```html\n```", "<html><body>bad</body></html>",
                                      "<BODY>bad</BODY>", "<!DOCTYPE html><p>bad</p>"])
def test_api_repair_rejects_empty_or_full_page_fragment(monkeypatch, fragment):
    monkeypatch.setattr(api_client, "call_vision", Mock(return_value=fragment))
    with pytest.raises(RuntimeError, match="empty|inner HTML"):
        api_client.generate_repair_candidate("<div>old</div>", "/div[1]", "<div>old</div>",
                                             "unused", "geometry", "fix")


@pytest.mark.parametrize("raw", ["not JSON", "{}", "[]", "[null]", '[{"w_pct":10}]',
    '[{"x_pct":0,"y_pct":0,"w_pct":0,"h_pct":10}]',
    '[{"x_pct":0,"y_pct":0,"w_pct":10,"h_pct":-2}]',
    '[{"x_pct":0,"y_pct":0,"w_pct":NaN,"h_pct":10}]',
    '[{"x_pct":101,"y_pct":0,"w_pct":10,"h_pct":10}]'])
def test_pipeline_target_parser_rejects_invalid_json_shape_or_boxes(monkeypatch, raw):
    monkeypatch.setattr(pipeline, "call_vision", Mock(return_value=raw))
    with pytest.raises(ValueError, match="JSON|array|no valid structure"):
        pipeline.parse_screenshot_to_graph("unused", viewport_w=800, viewport_h=1200)


def test_pipeline_target_parser_reads_repeat_role_and_shared_relations(monkeypatch):
    items = [dict(type="repeat_group", x_pct=0, y_pct=0, w_pct=80, h_pct=30,
                  repeat_count=4, repeat_direction="grid", role="main"),
             dict(type="card", x_pct=2, y_pct=2, w_pct=20, h_pct=10),
             dict(type="card", x_pct=25, y_pct=2, w_pct=20, h_pct=10)]
    monkeypatch.setattr(pipeline, "call_vision", Mock(return_value="```json\n" + json.dumps(items) + "\n```"))
    graph = pipeline.parse_screenshot_to_graph("unused", viewport_w=800, viewport_h=1200)
    group = next(n for n in graph.nodes if n.node_type == "repeat_group")
    assert (group.repeat_count, group.repeat_direction, group.role) == (4, "grid", "main")
    assert group.bbox == sg.BBox(0, 0, 640, 360)
    assert any(e.rel == "inside" for e in graph.edges)
    assert any(e.rel == "repeat" for e in graph.edges)
    assert sg.populate_graph_relations(deepcopy(graph)) == graph


def fake_initial_dom(screenshot_path, html):
    return dict(screenshot_b64=base64.b64encode(screenshot_path.read_bytes()).decode(),
                elements=[], html=html, screenshot_size={"width": 80, "height": 1300})


def test_pipeline_no_mismatch_keeps_input_bytes_and_actual_png_parse_size(monkeypatch, screenshot_path, original_html):
    initial = Mock(return_value=fake_initial_dom(screenshot_path, "<html><body>normalized</body></html>"))
    parse = Mock(return_value=sg.StructureGraph([node("target", (0, 0, 20, 20))]))
    match = Mock(return_value=[])
    monkeypatch.setattr(pipeline, "match_graphs", match)
    propose = Mock(side_effect=AssertionError("No mismatches must bypass hole proposal"))
    monkeypatch.setattr(pipeline, "render_html_and_collect_dom", initial)
    monkeypatch.setattr(pipeline, "parse_screenshot_to_graph", parse)
    monkeypatch.setattr(pipeline, "propose_holes", propose)
    result = pipeline.run_rsu(str(screenshot_path), original_html, verbose=False)
    assert result["success"] and result["error"] is None and not result["fallback"]
    assert result["repaired_html"].encode() == original_html.encode()
    assert result["holes"] == []
    assert result["generated_screenshot_bytes"] == result["repaired_screenshot_bytes"] == screenshot_path.read_bytes()
    initial.assert_called_once_with(original_html, viewport={"width": 80, "height": 60})
    assert parse.call_args.kwargs == dict(viewport_w=80, viewport_h=60, screenshot_path=str(screenshot_path))
    propose.assert_not_called()
    match.assert_called_once()
    assert match.call_args.args[0].nodes[0].node_id == "target"


def test_pipeline_initial_render_failure_returns_unsuccessful_result(monkeypatch, screenshot_path, original_html):
    monkeypatch.setattr(pipeline, "render_html_and_collect_dom", Mock(side_effect=RuntimeError("Chromium failed")))
    result = pipeline.run_rsu(str(screenshot_path), original_html, verbose=False)
    assert result["success"] is False and result["error"] == "RuntimeError"
    assert result["repaired_html"] == original_html and result["holes"] == []
    assert result["generated_screenshot_bytes"] == result["repaired_screenshot_bytes"] == b""


@pytest.mark.parametrize("mode", ["worse", "better", "api_failure"])
def test_pipeline_global_fallback_best_of_k_preserves_baseline(monkeypatch, screenshot_path, original_html, mode):
    monkeypatch.setattr(pipeline, "render_html_and_collect_dom",
                        Mock(return_value=fake_initial_dom(screenshot_path, original_html)))
    monkeypatch.setattr(pipeline, "parse_screenshot_to_graph",
                        Mock(return_value=sg.StructureGraph([node("missing", (0, 0, 20, 20))])))
    propose = Mock(return_value=[])
    monkeypatch.setattr(pipeline, "propose_holes", propose)
    regen = Mock(side_effect=RuntimeError("offline failure") if mode == "api_failure"
                 else ["<html>first</html>", "<html>second</html>"])
    monkeypatch.setattr(pipeline, "generate_html_from_screenshot", regen)
    scores = {original_html: 0.8, "<html>first</html>": 0.7, "<html>second</html>": 0.95 if mode == "better" else 0.8}
    score = Mock(side_effect=lambda html, *args: scores[html])
    monkeypatch.setattr(pipeline, "score_q", score)
    render_final = Mock(return_value=b"improved screenshot")
    monkeypatch.setattr(pipeline, "render_html_to_screenshot", render_final)
    result = pipeline.run_rsu(str(screenshot_path), original_html, K=2, verbose=False)
    assert result["success"] and result["error"] is None and result["fallback"]
    assert regen.call_count == 2
    assert score.call_args_list[0].args[0] == original_html
    assert propose.call_args.kwargs["page_size"] == {"width": 80, "height": 1300}
    if mode == "better":
        assert result["repaired_html"] == "<html>second</html>"
        assert result["repaired_screenshot_bytes"] == b"improved screenshot"
        render_final.assert_called_once_with("<html>second</html>", viewport={"width": 80, "height": 60})
    else:
        assert result["repaired_html"].encode() == original_html.encode()
        assert result["repaired_screenshot_bytes"] == result["generated_screenshot_bytes"]
        render_final.assert_not_called()


@pytest.mark.parametrize("page_size,expected", [(None, False), ({"width": 800, "height": 900}, True)])
def test_hole_area_uses_explicit_page_not_collapsed_body(page_size, expected):
    xp = "/html[1]/body[1]/section[1]"
    dom = [element("/html[1]/body[1]", (0, 0, 800, 10), "body", children=[xp]),
           element(xp, (0, 10, 100, 100), "section", display="flex")]
    graph = sg.StructureGraph([node("n", (0, 10, 100, 100), "section", xp)])
    holes = attribution.propose_holes([attribution.Mismatch("m", "geometry", gen_node_ids=["n"])],
                                    sg.StructureGraph(), graph, dom, page_size=page_size)
    assert bool(holes) is expected
    if expected:
        assert holes[0].xpath == xp


def test_hole_long_section_uses_full_page_extent_and_rejects_global_wrappers():
    body, section = "/html[1]/body[1]", "/html[1]/body[1]/section[1]"
    dom = [element(body, (0, 0, 800, 3000), "body", children=[section]),
           element(section, (0, 0, 800, 1200), "section", display="flex")]
    graph = sg.StructureGraph([node("section", (0, 0, 800, 1200), "section", section)])
    mismatch = [attribution.Mismatch("m", "geometry", gen_node_ids=["section"])]
    assert attribution.propose_holes(mismatch, sg.StructureGraph(), graph, dom,
                                    page_size={"width": 800, "height": 900}) == []
    holes = attribution.propose_holes(mismatch, sg.StructureGraph(), graph, dom,
                                     page_size={"width": 800, "height": 3000})
    assert [h.xpath for h in holes] == [section]
    dom[1]["bbox"]["h"] = 3000
    assert attribution.propose_holes(mismatch, sg.StructureGraph(), graph, dom,
                                    page_size={"width": 800, "height": 3000}) == []


@pytest.mark.parametrize("size", [{"width": 0, "height": 900}, {"width": 800, "height": float("nan")}])
def test_hole_invalid_explicit_page_size_raises(size, id_dom):
    with pytest.raises(ValueError, match="page_size"):
        attribution.propose_holes([attribution.Mismatch("m", "geometry")], sg.StructureGraph(),
                                 sg.StructureGraph(), id_dom, page_size=size)


@pytest.fixture
def pipeline_layout(tmp_path):
    css = '''<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
    <style>* {box-sizing:border-box} body {margin:0;min-height:900px;font:20px Arial}
    #layout {display:flex;flex-direction:column;gap:20px;width:600px;height:320px;margin:20px;padding:20px}
    #layout article {flex:none;width:200px;height:100px;background:#d8eafa;padding:10px}
    #layout p {margin:0 0 10px} #layout button {width:120px;height:35px}</style>'''
    cards = ('<article id="a"><p>Alpha</p><button>Choose Alpha</button></article>'
             '<article id="b"><p>Beta</p><button>Choose Beta</button></article>')
    initial = css + '<section id="layout">' + cards + '</section>\r\n'
    correct_inner = '<style>#layout {flex-direction:row}</style>' + cards
    target_html = css + '<section id="layout">' + correct_inner + '</section>'
    viewport = {"width": 800, "height": 900}
    target_dom = browser_render.render_html_and_collect_dom(target_html, viewport=viewport)
    target_path = tmp_path / "pipeline_target.png"
    target_path.write_bytes(base64.b64decode(target_dom["screenshot_b64"]))
    graph = sg.build_structure_graph(target_dom["elements"], viewport_w=800)
    return initial, correct_inner, target_path, graph, viewport


@pytest.mark.parametrize("K", [1, 2])
def test_real_chromium_pipeline_local_layout_repair_and_k1_noop(monkeypatch, pipeline_layout, K):
    initial, correct_inner, target_path, graph, viewport = pipeline_layout
    parse = Mock(side_effect=lambda *args, **kwargs: deepcopy(graph))
    monkeypatch.setattr(pipeline, "parse_screenshot_to_graph", parse)
    generator_calls = []

    def generate(**kwargs):
        generator_calls.append(kwargs)
        subtree = repair.extract_subtree_html(kwargs["full_html"], kwargs["hole_xpath"])
        assert BeautifulSoup(subtree, "html.parser").find(id="layout") is not None
        assert BeautifulSoup(kwargs["full_html"], "html.parser").body is not None
        return correct_inner

    monkeypatch.setattr(pipeline, "generate_repair_candidate", generate)
    result = pipeline.run_rsu(str(target_path), initial, B=1, K=K, L_c=2, verbose=False)
    assert result["success"] and result["error"] is None and not result["fallback"]
    assert len(result["holes"]) == 1
    with Image.open(target_path) as target_image:
        width, height = target_image.size
    assert parse.call_args.kwargs == dict(viewport_w=width, viewport_h=height, screenshot_path=str(target_path))
    assert len(generator_calls) == K - 1
    assert result["generated_screenshot_bytes"] and result["repaired_screenshot_bytes"]
    if K == 1:
        assert result["repaired_html"].encode() == initial.encode()
        assert result["generated_screenshot_bytes"] == result["repaired_screenshot_bytes"]
        assert "no-op" in result["holes"][0]["selected_hypothesis"]
    else:
        sig = repair.signature_from_graph(graph, width, height, viewport)
        target_bytes = target_path.read_bytes()
        before = repair.score_q(initial, target_bytes, sig)
        after = repair.score_q(result["repaired_html"], target_bytes, sig)
        assert after > before and after >= 0.99, (before, after)
        assert result["repaired_html"] != initial
        assert result["holes"][0]["xpath"] == generator_calls[0]["hole_xpath"]
        assert "no-op" not in result["holes"][0]["selected_hypothesis"]
        with Image.open(io.BytesIO(result["repaired_screenshot_bytes"])) as image:
            assert image.size == (width, height)


def test_real_chromium_pipeline_no_mismatch_skips_all_generation(monkeypatch, tmp_path, browser_page):
    html, _, _, _ = browser_page
    viewport = {"width": 800, "height": 900}
    dom = browser_render.render_html_and_collect_dom(html, viewport=viewport)
    target_path = tmp_path / "same.png"
    target_path.write_bytes(base64.b64decode(dom["screenshot_b64"]))
    graph = sg.build_structure_graph(dom["elements"], viewport_w=800)
    monkeypatch.setattr(pipeline, "parse_screenshot_to_graph", Mock(return_value=graph))
    result = pipeline.run_rsu(str(target_path), html, verbose=False)
    assert result["success"] and result["error"] is None
    assert not result["fallback"] and result["holes"] == []
    assert result["repaired_html"].encode() == html.encode()
    assert result["repaired_screenshot_bytes"] == result["generated_screenshot_bytes"]


def test_real_chromium_pipeline_repairs_implicit_tbody_absolute_xpath(monkeypatch, tmp_path):
    initial = ('<style>body{margin:0;min-height:900px;font:24px Arial} '
               'table{width:300px;height:120px} td{background:#d8eafa}</style>'
               '<table><tr><td id="cell"><p>Old text</p></td></tr></table>')
    target_html = initial.replace("Old text", "New text")
    viewport = {"width": 800, "height": 900}
    dom = browser_render.render_html_and_collect_dom(target_html, viewport=viewport)
    graph = sg.build_structure_graph(dom["elements"], viewport_w=800)
    cell = next(el for el in dom["elements"] if el["id"] == "cell")
    assert "/tbody[1]/" in cell["xpath"]
    with pytest.raises(ValueError, match="anchor not found"):
        repair.extract_subtree_html(initial, cell["xpath"])
    target_path = tmp_path / "table.png"
    target_path.write_bytes(base64.b64decode(dom["screenshot_b64"]))
    monkeypatch.setattr(pipeline, "parse_screenshot_to_graph", Mock(return_value=graph))
    monkeypatch.setattr(pipeline, "match_graphs",
                        Mock(return_value=[attribution.Mismatch("m", "geometry", detail="cell content")]))
    monkeypatch.setattr(pipeline, "propose_holes", Mock(return_value=[attribution.DOMHole("h", cell["xpath"], {"m"})]))
    calls = []

    def generate(**kwargs):
        calls.append(kwargs)
        subtree = repair.extract_subtree_html(kwargs["full_html"], kwargs["hole_xpath"])
        assert BeautifulSoup(subtree, "html.parser").td["id"] == "cell"
        assert BeautifulSoup(kwargs["full_html"], "html.parser").tbody is not None
        return "<p>New text</p>"

    monkeypatch.setattr(pipeline, "generate_repair_candidate", generate)
    result = pipeline.run_rsu(str(target_path), initial, K=2, L_c=2, verbose=False)
    assert result["success"] and not result["fallback"] and len(calls) == 1
    assert "New text" in result["repaired_html"] and "Old text" not in result["repaired_html"]
    soup = BeautifulSoup(result["repaired_html"], "html.parser")
    assert soup.html is not None and soup.body is not None and soup.tbody is not None
    assert soup.find(id="cell").get_text() == "New text"
    assert result["holes"][0]["xpath"] == cell["xpath"]


def test_candidate_render_receives_target_signature_viewport(monkeypatch, original_html, screenshot_path):
    sig = repair.signature_from_graph(sg.StructureGraph(), 80, 60, {"width": 80, "height": 900})
    dom = fake_initial_dom(screenshot_path, original_html)
    dom["elements"] = [element('/html[1]/body[1]/div[1]', (0, 0, 50, 40), id='panel/one')]
    render = Mock(return_value=dom)
    monkeypatch.setattr(repair, "render_html_and_collect_dom", render)
    monkeypatch.setattr(repair, "score_q", Mock(return_value=0.7))
    hole = attribution.DOMHole("h", '//*[@id="panel/one"]')
    valid = repair.render_and_score_candidates([repair.Candidate("s1", "<p>valid</p>", "valid")],
                                              original_html, hole, screenshot_path.read_bytes(), sig)
    assert [c.cand_id for c in valid] == ["s1"]
    assert render.call_args.kwargs["viewport"] == sig.viewport


@pytest.mark.parametrize("noop_fails", [False, True])
def test_candidate_failed_non_noop_is_filtered_but_noop_is_retained(
        monkeypatch, original_html, screenshot_path, noop_fails):
    hole = attribution.DOMHole("h", '//*[@id="panel/one"]')
    noop = repair.generate_candidates_for_hole(original_html, hole, [], "unused", Mock(), K=1)[0]
    candidates = [noop, repair.Candidate("s1", "<p>Broken</p>", "failed render"),
                  repair.Candidate("s2", "<p>Valid</p>", "valid render")]
    sig = repair.signature_from_graph(sg.StructureGraph(), 80, 60, {"width": 80, "height": 900})

    def render(html, **kwargs):
        if "Broken" in html or (noop_fails and "Old &amp; text" in html):
            raise RuntimeError("offline render failure")
        dom = fake_initial_dom(screenshot_path, html)
        dom["elements"] = [element('/html[1]/body[1]/div[1]', (0, 0, 50, 40), id='panel/one')]
        return dom

    monkeypatch.setattr(repair, "render_html_and_collect_dom", render)
    monkeypatch.setattr(repair, "score_q", Mock(return_value=0.8))
    valid = repair.render_and_score_candidates(candidates, original_html, hole, screenshot_path.read_bytes(), sig)
    assert [c.cand_id for c in valid] == ["s0", "s2"]
    assert valid[0] is noop
    if noop_fails:
        assert noop.q_score == 0.0
    assert valid[1].q_score == pytest.approx(0.8)


def test_metrics_directory_uses_actual_parallel_workers_with_missing_references(tmp_path):
    pred_dir, ref_dir = tmp_path / "pred", tmp_path / "ref"
    pred_dir.mkdir()
    ref_dir.mkdir()
    for name in ("first.html", "second.html"):
        (pred_dir / name).write_text("<html><body>offline</body></html>", encoding="utf-8")
    assert d2c_metrics.evaluate_directory(str(pred_dir), str(ref_dir), n_jobs=2, verbose=False) == {}


@pytest.mark.parametrize("reverse", [False, True])
def test_attribution_hungarian_max_cardinality_avoids_greedy_missing_extra(reverse):
    targets = [node("ta", (0, 0, 140, 100)), node("tb", (0, 0, 100, 100))]
    generated = [node("A", (0, 0, 100, 100)), node("B", (70, 0, 100, 100))]
    if reverse:
        targets.reverse()
        generated.reverse()
    gx, gy = sg.StructureGraph(targets), sg.StructureGraph(generated)
    assert {(a.node_id, b.node_id) for a, b in attribution._match_pairs(gx, gy)} == {("ta", "B"), ("tb", "A")}
    assert not any(m.kind in {"missing_node", "extra_node"} for m in attribution.match_graphs(gx, gy))


@pytest.mark.parametrize("image_height,override", [(600, None), (720, None), (1800, None),
                                                    (1800, {"width": 800, "height": 720})])
def test_pipeline_png_viewport_defaults_and_explicit_override(monkeypatch, tmp_path, image_height, override):
    path = tmp_path / "target.png"
    Image.new("RGB", (800, image_height)).save(path)
    render = Mock(return_value=fake_initial_dom(path, "<body>normalized</body>"))
    parse = Mock(return_value=sg.StructureGraph([node("target", (0, 0, 20, 20))]))
    match = Mock(return_value=[])
    monkeypatch.setattr(pipeline, "match_graphs", match)
    monkeypatch.setattr(pipeline, "render_html_and_collect_dom", render)
    monkeypatch.setattr(pipeline, "parse_screenshot_to_graph", parse)
    original = "<p>original</p>\r\n"
    result = pipeline.run_rsu(str(path), original, viewport=override, verbose=False)
    assert result["success"] and result["repaired_html"] == original
    expected = override or {"width": 800, "height": min(image_height, 900)}
    render.assert_called_once_with(original, viewport=expected)
    assert parse.call_args.kwargs["viewport_h"] == image_height
    assert parse.call_args.kwargs["viewport_w"] == 800
    if override is not None:
        assert override == {"width": 800, "height": 720}


def test_pipeline_viewport_override_rejects_different_width(monkeypatch, screenshot_path):
    render = Mock()
    monkeypatch.setattr(pipeline, "render_html_and_collect_dom", render)
    with pytest.raises(ValueError, match="width.*match"):
        pipeline.run_rsu(str(screenshot_path), "<p>original</p>", viewport={"width": 81, "height": 60})
    render.assert_not_called()


@pytest.mark.parametrize("image_height,override", [(600, None), (720, None), (1800, None),
                                                    (1800, {"width": 800, "height": 600})])
def test_parser_pseudo_labels_use_paired_png_size_and_viewport(monkeypatch, tmp_path, image_height, override):
    html_path, png_path = tmp_path / "labels.html", tmp_path / "labels.png"
    html = "<p>paired labels</p>"
    html_path.write_text(html, encoding="utf-8")
    Image.new("RGB", (800, image_height)).save(png_path)
    render = Mock(return_value={"elements": []})
    graph = Mock(return_value=sg.StructureGraph([node("n", (80, image_height / 4, 160, image_height / 2))]))
    monkeypatch.setattr(parser, "render_html_and_collect_dom", render)
    monkeypatch.setattr(parser, "build_structure_graph", graph)
    labels = parser.build_pseudo_labels(str(html_path), str(png_path), viewport=override)
    render.assert_called_once_with(html, viewport=override or {"width": 800, "height": min(image_height, 900)},
                                   html_path=str(html_path))
    graph.assert_called_once_with([], viewport_w=800)
    assert labels == [dict(type="text_block", x_pct=10, y_pct=25, w_pct=20, h_pct=50)]


@pytest.mark.parametrize("image_height", [600, 720, 1800])
@pytest.mark.parametrize("same_size", [False, True])
@pytest.mark.parametrize("has_pred_blocks", [False, True])
def test_d2c_viewport_and_clip_ref_mask_requires_same_size(
        monkeypatch, tmp_path, image_height, same_size, has_pred_blocks):
    html_path, png_path = tmp_path / "ref.html", tmp_path / "ref.png"
    html_path.write_text("<body><p>same</p></body>", encoding="utf-8")
    Image.new("RGB", (800, image_height)).save(png_path)
    viewport = {"width": 800, "height": min(image_height, 900)}
    calls = []

    def render(html, png, **kwargs):
        calls.append(kwargs["viewport"])
        ref_render = Path(png).name == "ref_render.png"
        height = image_height + 100 if ref_render and not same_size else image_height
        Image.new("RGB", (800, height)).save(png)

    block = dict(text="same", bbox=[0.1, 0.1, 0.2, 0.1], color=(0, 0, 0))

    def blocks(png, **kwargs):
        assert kwargs["viewport"] == viewport
        return [deepcopy(block)] if has_pred_blocks or Path(png).name != "pred.png" else []

    def clip(pred, ref, pred_blocks, ref_blocks):
        assert bool(pred_blocks) is has_pred_blocks
        assert ref_blocks == ([block] if same_size else [])
        return 0.75

    monkeypatch.setattr(d2c_metrics, "_render_html_to_png", render)
    monkeypatch.setattr(d2c_metrics, "_get_blocks_ocr_free", blocks)
    clip_mock = Mock(side_effect=clip)
    monkeypatch.setattr(d2c_metrics, "_clip_sim", clip_mock)
    result = d2c_metrics.design2code_score("<p>same</p>", str(png_path), str(html_path))
    assert result["clip"] == 0.75
    assert calls == [viewport, viewport]
    clip_mock.assert_called_once()
    assert {p.name for p in tmp_path.iterdir()} == {"ref.html", "ref.png"}


@pytest.mark.parametrize("candidate_q", [0.3, 0.8, 0.9, 0.95])
def test_global_rerank_explicit_original_baseline_not_normalized_html(monkeypatch, original_html, candidate_q):
    normalized = original_html + "\n\t  "
    hole = attribution.DOMHole("h", '//*[@id="panel/one"]')
    noop = repair.generate_candidates_for_hole(normalized, hole, [], "unused", Mock(), K=1)[0]
    candidate = repair.Candidate("s1", "<p>Changed</p>", "candidate")
    patched = repair.compose(normalized, {hole.xpath: candidate.inner_html})
    scores = {original_html: 0.9, normalized: 0.2, patched: candidate_q}
    score = Mock(side_effect=lambda html, *args: scores[html])
    monkeypatch.setattr(repair, "score_q", score)
    result = repair.global_rerank(normalized, [hole], [[noop, candidate]], b"unused", None,
                                  baseline_html=original_html)
    assert result == (patched if candidate_q > 0.9 else original_html)
    assert score.call_args_list[0].args[0] == original_html
    assert normalized not in [call.args[0] for call in score.call_args_list]


@pytest.mark.parametrize("opacity", ["0", "0.0"])
def test_real_chromium_ancestor_opacity_hides_descendants_and_scores_zero(browser_page, opacity):
    _, viewport, target_dom, png = browser_page
    hidden = ('<style>body{margin:0} #hidden{opacity:' + opacity + ';width:600px;height:200px}</style>'
              '<section id="hidden"><div><p id="text">Invisible paragraph</p>'
              '<button id="button">Invisible button</button></div></section>')
    dom = browser_render.render_html_and_collect_dom(hidden, viewport=viewport)
    assert not any(el["tag"] in {"p", "button"} and el["visible"] for el in dom["elements"])
    assert not any(el.get("id") in {"hidden", "text", "button"} and el["visible"] for el in dom["elements"])
    assert {el.get("id") for el in dom["elements"] if not el["visible"]} >= {"hidden", "text", "button"}
    assert dom["invalid"]["hidden_text"] >= 2
    graph = sg.build_structure_graph(target_dom["elements"], viewport_w=800)
    sig = repair.signature_from_graph(graph, 800, 600, viewport)
    assert repair.score_q(hidden, png, sig) == 0.0


@pytest.mark.parametrize("K", [1, 2])
def test_real_chromium_pipeline_script_replay_cannot_degrade_original(monkeypatch, tmp_path, K):
    viewport = {"width": 800, "height": 600}
    original = ('<!DOCTYPE html><style>body{margin:0;font:24px Arial} '
                'section{width:400px;height:150px;background:#d8eafa;padding:20px} '
                'button{display:block;width:240px;height:60px;margin:20px;background:#2d86c9;color:white}</style>'
                '<section id="panel"><p>Original content</p></section>'
                '<script>const b=document.createElement("button");'
                'b.textContent="Appended once";document.body.appendChild(b);</script>\r\n')
    target = browser_render.render_html_and_collect_dom(original, viewport=viewport)
    normalized = target["html"]
    assert normalized != original
    replay = browser_render.render_html_and_collect_dom(normalized, viewport=viewport)
    assert sum(el["tag"] == "button" for el in target["elements"]) == 1
    assert sum(el["tag"] == "button" for el in replay["elements"]) == 2
    path = tmp_path / "script_target.png"
    png = base64.b64decode(target["screenshot_b64"])
    path.write_bytes(png)
    graph = sg.build_structure_graph(target["elements"], viewport_w=800)
    graph.nodes.append(node("ghost", (650, 300, 80, 40)))
    sig = repair.signature_from_graph(graph, 800, 600, viewport)
    original_q = repair.score_q(original, png, sig)
    replay_q = repair.score_q(normalized, png, sig)
    assert original_q > replay_q, (original_q, replay_q)
    monkeypatch.setattr(pipeline, "parse_screenshot_to_graph", Mock(return_value=deepcopy(graph)))
    hole = attribution.DOMHole("h", '//*[@id="panel"]', {"m1"})
    propose = Mock(return_value=[hole])
    monkeypatch.setattr(pipeline, "propose_holes", propose)
    generate = Mock(return_value='<p style="color:red">Worse replay candidate</p>')
    monkeypatch.setattr(pipeline, "generate_repair_candidate", generate)
    result = pipeline.run_rsu(str(path), original, K=K, L_c=2, verbose=False, viewport=viewport)
    assert result["success"] and not result["fallback"] and len(result["holes"]) == 1
    assert propose.call_args.args[0]
    assert generate.call_count == K - 1
    assert result["repaired_html"].encode() == original.encode()
    assert result["generated_screenshot_bytes"] == result["repaired_screenshot_bytes"] == png
    assert repair.score_q(result["repaired_html"], png, sig) >= original_q


@pytest.fixture
def case_env(monkeypatch, tmp_path):
    pic = tmp_path / "pic"
    dataset = tmp_path / "dataset"
    pic.mkdir()
    dataset.mkdir()
    monkeypatch.setattr(case_study, "PIC_DIR", pic)
    monkeypatch.setattr(case_study, "DATASET_DIR", dataset)
    target = dataset / "10018.png"
    image = io.BytesIO()
    Image.new("RGB", (32, 24), "white").save(image, format="PNG")
    target.write_bytes(image.getvalue())
    cached_html = "<!DOCTYPE html><p>Cached generation</p>\r\n"
    cache = pic / "case_A_generated.html"
    # Written as bytes so the CRLF ending is identical on every platform.
    cache.write_bytes(cached_html.encode("utf-8"))
    suffixes = ("target.png", "generated.png", "repaired.png", "repaired.html", "meta.json")
    outputs = [pic / f"case_A_{suffix}" for suffix in suffixes]
    for path in outputs:
        path.write_bytes(b"stale case A output")
    other_paths = [pic / f"case_B_{suffix}" for suffix in (*suffixes, "generated.html")]
    other = {path: f"unchanged {path.name}".encode() for path in other_paths}
    for path, data in other.items():
        path.write_bytes(data)
    result = dict(success=True, error=None, fallback=False,
                  generated_screenshot_bytes=b"\x00new generated screenshot\xff",
                  repaired_screenshot_bytes=b"\x00new repaired screenshot\xfe",
                  repaired_html="<!DOCTYPE html><p>Repaired 中文</p>",
                  holes=[dict(xpath='//*[@id="panel"]', U_v=0.25,
                              selected_hypothesis="Local layout repair")])
    generate = Mock(return_value="<!DOCTYPE html><p>Regenerated</p>")
    run = Mock(return_value=result)
    monkeypatch.setattr(case_study, "generate_html_from_screenshot", generate)
    monkeypatch.setattr(case_study, "run_rsu", run)
    yield dict(pic=pic, target=target, cache=cache, cached_html=cached_html,
               outputs=outputs, result=result, generate=generate, run=run)
    assert {path: path.read_bytes() for path in other} == other
    assert set(pic.iterdir()) <= set(outputs) | {cache} | set(other)


def test_case_normal_cache_skips_api_and_replaces_stale_outputs(case_env):
    env = case_env
    cache_bytes = env["cache"].read_bytes()

    def successful_pipeline(**kwargs):
        assert not any(path.exists() for path in env["outputs"])
        assert kwargs == dict(target_screenshot_path=str(env["target"]),
                              generated_html=env["cached_html"].replace("\r\n", "\n"),
                              verbose=True)
        return env["result"]

    env["run"].side_effect = successful_pipeline
    assert case_study.run_case("10018", "A") is True
    env["generate"].assert_not_called()
    env["run"].assert_called_once()
    assert env["cache"].read_bytes() == cache_bytes
    target, generated, repaired, html, meta = env["outputs"]
    assert target.read_bytes() == env["target"].read_bytes()
    assert generated.read_bytes() == env["result"]["generated_screenshot_bytes"]
    assert repaired.read_bytes() == env["result"]["repaired_screenshot_bytes"]
    assert html.read_bytes() == env["result"]["repaired_html"].encode("utf-8")
    assert json.loads(meta.read_text(encoding="utf-8")) == dict(
        case_id="10018", success=True, error=None, fallback=False,
        holes=env["result"]["holes"])


def test_case_empty_cached_html_regenerates_once_and_reuses_new_cache(case_env):
    env = case_env
    env["cache"].write_text(" \n\t", encoding="utf-8")
    assert case_study.run_case("10018", "A") is True
    env["generate"].assert_called_once_with(str(env["target"]))
    new_html = env["generate"].return_value
    assert env["cache"].read_text(encoding="utf-8") == new_html
    assert env["run"].call_args.kwargs["generated_html"] == new_html
    assert case_study.run_case("10018", "A") is True
    assert env["generate"].call_count == 1
    assert env["run"].call_count == 2
    assert json.loads(env["outputs"][-1].read_text())["success"] is True


def test_case_pipeline_unsuccessful_never_keeps_screenshots_or_meta(case_env):
    env = case_env
    env["result"].update(success=False, error="Offline pipeline failure")
    assert case_study.run_case("10018", "A") is False
    assert not any(path.exists() for path in env["outputs"])
    assert env["cache"].read_text().strip()
    env["run"].assert_called_once()
    env["generate"].assert_not_called()


def test_case_pipeline_failure_reports_pipeline_error_type(case_env, capsys):
    env = case_env
    env["result"].update(success=False, error="TimeoutError")
    assert case_study.run_case("10018", "A") is False
    assert "pipeline failed: TimeoutError" in capsys.readouterr().out


def test_case_pipeline_raise_cleans_partial_outputs_and_next_case_succeeds(case_env):
    env = case_env

    def failing_pipeline(**kwargs):
        assert not any(path.exists() for path in env["outputs"])
        for path in env["outputs"]:
            path.write_bytes(b"partial failed output")
        raise RuntimeError("Offline pipeline crash")

    env["run"].side_effect = failing_pipeline
    assert case_study.run_case("10018", "A") is False
    assert not any(path.exists() for path in env["outputs"])
    assert env["cache"].read_text().strip()
    env["run"].side_effect = None
    assert case_study.run_case("10018", "C") is True
    assert json.loads((env["pic"] / "case_C_meta.json").read_text())["success"] is True
    assert env["run"].call_count == 2
    env["generate"].assert_called_once_with(str(env["target"]))
    for path in env["pic"].glob("case_C_*"):
        path.unlink()


def test_case_pipeline_missing_either_screenshot_rejects_success(case_env):
    env = case_env
    for field in ("generated_screenshot_bytes", "repaired_screenshot_bytes"):
        result = dict(env["result"])
        result.pop(field)
        env["run"].return_value = result
        for path in env["outputs"]:
            path.write_bytes(b"stale screenshot or metadata")
        assert case_study.run_case("10018", "A") is False
        assert not any(path.exists() for path in env["outputs"])
    assert env["run"].call_count == 2
    env["generate"].assert_not_called()


def test_case_missing_target_screenshot_refuses_api_and_pipeline(case_env):
    env = case_env
    env["target"].unlink()
    assert case_study.run_case("10018", "A") is False
    assert not any(path.exists() for path in env["outputs"])
    assert env["cache"].exists()
    env["generate"].assert_not_called()
    env["run"].assert_not_called()


@pytest.fixture
def signature_pair():
    a = sg.StructureGraph([node("a", (0, 0, 20, 20)), node("b", (40, 0, 20, 20)),
                           node("c", (80, 0, 20, 20))], [sg.StructEdge("a", "b", "above")])
    b = sg.StructureGraph([node("z", (0, 0, 20, 20)), node("y", (40, 0, 20, 20)),
                           node("x", (80, 0, 20, 20))], [sg.StructEdge("z", "y", "above")])
    return repair.signature_from_graph(a, 100, 100), repair.signature_from_graph(b, 100, 100)


def test_signature_preserves_types_ids_and_relation_endpoints(signature_pair):
    a, _ = signature_pair
    assert [(box["type"], box["node_id"]) for box in a.boxes] == [
        ("text_block", "a"), ("text_block", "b"), ("text_block", "c")]
    assert a.relations == {("a", "b", "above")}


def test_signature_relations_match_renamed_reordered_nodes(signature_pair):
    a, b = signature_pair
    b.boxes.reverse()
    assert repair.render_distance(a, b) == pytest.approx(0)
    assert repair._layout_f1(a, b) == pytest.approx(1)


def test_signature_same_label_different_endpoints_is_not_equal(signature_pair):
    a, b = signature_pair
    b.relations = {("z", "x", "above")}
    assert repair._layout_f1(a, b) == 0
    assert repair.render_distance(a, b) == pytest.approx(1 / 6)
    assert repair.render_distance(b, a) == pytest.approx(1 / 6)


@pytest.mark.parametrize("relation", ["same_row", "repeat", "above"])
def test_signature_canonicalizes_symmetric_and_inverse_relations(signature_pair, relation):
    a, b = signature_pair
    a.relations = {("a", "b", relation)}
    b.relations = {("y", "z", "below" if relation == "above" else relation)}
    assert repair._layout_f1(a, b) == 1
    assert repair.render_distance(a, b) == 0


def test_signature_typed_hungarian_never_matches_different_types(signature_pair):
    a, b = signature_pair
    for box in b.boxes:
        box["type"] = "button"
    mean_iou, mapping = repair._match_signature_boxes(a.boxes, b.boxes)
    assert mean_iou == 0 and mapping == {}
    assert repair._layout_f1(a, b) == 0


def test_signature_zero_iou_still_maps_same_type_endpoints(signature_pair):
    a, b = signature_pair
    for left, right, kind in zip(a.boxes, b.boxes, ("text_block", "button", "image")):
        left["type"] = right["type"] = kind
        right["y"] = 10
    mean_iou, mapping = repair._match_signature_boxes(a.boxes, b.boxes)
    assert mean_iou == 0
    assert mapping == {"a": "z", "b": "y", "c": "x"}
    assert repair._layout_f1(a, b) == 1
    assert repair.render_distance(a, b) == pytest.approx(1 / 6)


def test_signature_legacy_relation_labels_remain_compatible(signature_pair):
    a, b = signature_pair
    a.relations = {"above"}
    assert repair._layout_f1(a, b) == 1
    assert repair.render_distance(a, b) == 0
    b.relations = {"same_col"}
    assert repair._layout_f1(a, b) == 0


@pytest.mark.parametrize("second_box,expected", [((50, 0, 100, 20), 1),
    ((51, 0, 100, 20), 0), ((95, 0, 10, 20), 0), ((0, 15, 100, 20), 0),
    ((100, 0, 100, 20), 0), ((20, 5, 20, 10), 1)])
def test_invalid_overlap_uses_smaller_area_and_strict_pixel_threshold(second_box, expected):
    elements = [element("/p[1]", (0, 0, 100, 20), "p", own_text="First"),
                element("/p[2]", second_box, "p", own_text="Second")]
    assert browser_render.collect_invalid_states(elements) == dict(
        overlap=expected, overflow=0, hidden_text=0, unclickable=0)


def test_invalid_overlap_excludes_ancestors_and_decorative_images():
    elements = [element("/div[1]", (0, 0, 100, 20), own_text="Parent"),
                element("/div[1]/p[1]", (0, 0, 100, 20), "p", own_text="Child"),
                element("/img[1]", (0, 0, 100, 20), "img", own_text="")]
    assert browser_render.collect_invalid_states(elements)["overlap"] == 0


def test_local_signature_normalizes_shared_graph_to_parent():
    parent, root = "/main[1]", "/main[1]/section[1]"
    elements = [element(parent, (100, 200, 400, 200), "main"),
                element(root, (120, 220, 200, 100), "section", parent=parent),
                element(root + "/p[1]", (140, 240, 80, 20), "p", parent=root, own_text="Text", text="Text")]
    signature = repair.extract_signature(elements, root)
    expected = repair.signature_from_graph(sg.build_structure_graph(elements[1:]), 1, 1)
    assert signature.relations == expected.relations
    assert signature.slots == expected.slots
    text = next(box for box in signature.boxes if box["type"] == "text_block")
    assert {key: text[key] for key in ("x", "y", "w", "h")} == pytest.approx(
        dict(x=0.1, y=0.2, w=0.2, h=0.1))


def test_score_q_supplied_dom_never_launches_browser(monkeypatch, screenshot_path):
    dom = fake_initial_dom(screenshot_path, "<p>Text</p>")
    dom["elements"] = [element("/p[1]", (0, 0, 40, 20), "p", own_text="Text", text="Text")]
    sig = repair.signature_from_graph(sg.build_structure_graph(dom["elements"], viewport_w=80), 80, 60)
    render = Mock(side_effect=AssertionError("Supplied DOM must bypass rendering"))
    monkeypatch.setattr(repair, "render_html_and_collect_dom", render)
    assert repair.score_q(dom["html"], screenshot_path.read_bytes(), sig, dom_info=dom) == pytest.approx(1)
    render.assert_not_called()


def test_local_candidates_reuse_exact_rendered_dom(monkeypatch, original_html, screenshot_path):
    dom = fake_initial_dom(screenshot_path, original_html)
    dom["elements"] = [element("/div[1]", (0, 0, 40, 20), id="panel/one", own_text="Text", text="Text")]
    render, score = Mock(return_value=dom), Mock(return_value=0.9)
    monkeypatch.setattr(repair, "render_html_and_collect_dom", render)
    monkeypatch.setattr(repair, "score_q", score)
    sig = repair.signature_from_graph(sg.StructureGraph(), 80, 60)
    hole = attribution.DOMHole("h", '//*[@id="panel/one"]')
    candidate = repair.Candidate("s1", "<p>New</p>", "new")
    assert repair.render_and_score_candidates([candidate], original_html, hole,
                                              screenshot_path.read_bytes(), sig) == [candidate]
    render.assert_called_once()
    score.assert_called_once()
    assert score.call_args.kwargs["dom_info"] is dom
    assert candidate.q_score == 0.9


def test_real_chromium_hidden_menu_self_score_is_one():
    html = ('<style>body{margin:0} #menu{display:none}</style><p>Visible content</p>'
            '<nav id="menu"><a>One</a><a>Two</a><a>Three</a></nav>')
    viewport = dict(width=800, height=600)
    dom = browser_render.render_html_and_collect_dom(html, viewport=viewport)
    png = base64.b64decode(dom["screenshot_b64"])
    sig = repair.signature_from_graph(sg.build_structure_graph(dom["elements"], viewport_w=800),
                                      800, 600, viewport)
    assert dom["invalid"]["hidden_text"] >= 3
    assert dom["invalid"]["overlap"] == 0
    assert repair.score_q(html, png, sig, dom_info=dom) == pytest.approx(1)


def test_real_chromium_three_overlapping_paragraphs_score_zero():
    html = '<style>p{position:absolute;top:20px;left:20px;width:200px;height:40px}</style>'
    html += '<p>First paragraph</p><p>Second paragraph</p><p>Third paragraph</p>'
    dom = browser_render.render_html_and_collect_dom(html, viewport=dict(width=800, height=600))
    png = base64.b64decode(dom["screenshot_b64"])
    sig = repair.signature_from_graph(sg.build_structure_graph(dom["elements"], viewport_w=800), 800, 600)
    assert dom["invalid"]["overlap"] == 3
    assert repair.extract_signature(dom["elements"], "/html[1]/body[1]").invalid["overlap"] == 3
    assert repair.score_q(html, png, sig, dom_info=dom) == 0


@pytest.mark.parametrize("kind", ["geometry", "relation"])
@pytest.mark.parametrize("has_parent", [False, True])
def test_inline_important_layout_promotes_legal_parent_or_requires_fallback(id_dom, kind, has_parent):
    dom = deepcopy(id_dom)
    panel = dom[1]
    panel["inline_style"] = "display:flex; FLEX-DIRECTION:column ! IMPORTANT;"
    expected = []
    if has_parent:
        wrapper = element('//*[@id="wrapper"]', (5, 5, 350, 250), parent=dom[0]["xpath"])
        wrapper["children"] = [panel["xpath"]]
        panel["parent_xpath"] = wrapper["xpath"]
        dom[0]["children"] = [wrapper["xpath"], dom[4]["xpath"]]
        dom.append(wrapper)
        expected = [wrapper["xpath"]]
    nodes = [node("panel", (10, 10, 300, 200), "container", panel["xpath"]),
             node("a", (20, 20, 10, 10), xpath=dom[2]["xpath"]),
             node("b", (50, 20, 10, 10), xpath=dom[3]["xpath"])]
    mismatch = attribution.Mismatch("m", kind, gen_node_ids=["panel"] if kind == "geometry" else ["a", "b"])
    holes = attribution.propose_holes([mismatch], sg.StructureGraph(), sg.StructureGraph(nodes), dom)
    assert [hole.xpath for hole in holes] == expected
    if holes:
        assert holes[0].covered_mismatch_ids == {"m"}


def test_inline_important_font_and_color_do_not_lock_layout(id_dom):
    dom = deepcopy(id_dom)
    dom[1]["inline_style"] = "font-size:20px!important;color:red !important"
    nodes = [node("a", (20, 20, 10, 10), xpath=dom[2]["xpath"]),
             node("b", (50, 20, 10, 10), xpath=dom[3]["xpath"])]
    holes = attribution.propose_holes([attribution.Mismatch("m", "relation", gen_node_ids=["a", "b"])],
                                    sg.StructureGraph(), sg.StructureGraph(nodes), dom)
    assert [hole.xpath for hole in holes] == [dom[1]["xpath"]]


def test_real_chromium_collects_inline_important_style():
    dom = browser_render.render_html_and_collect_dom(
        '<section id="locked" style="display:flex;flex-direction:column!important"><p>Text</p></section>',
        viewport=dict(width=800, height=600))
    section = next(el for el in dom["elements"] if el["id"] == "locked")
    assert section["inline_style"] == "display:flex;flex-direction:column!important"
    assert section["display"] == "flex" and section["flex_direction"] == "column"


def test_learned_empty_graph_uses_successful_vision_fallback(monkeypatch, screenshot_path, capsys):
    learned = Mock()
    learned.parse.return_value = sg.StructureGraph()
    vision = Mock(return_value=json.dumps([dict(type="button", x_pct=10, y_pct=20, w_pct=30, h_pct=15)]))
    monkeypatch.setattr(pipeline, "_PARSER_CKPT", "configured")
    monkeypatch.setattr(pipeline, "_get_learned_parser", Mock(return_value=learned))
    monkeypatch.setattr(pipeline, "call_vision", vision)
    graph = pipeline.parse_screenshot_to_graph("image", 80, 60, str(screenshot_path))
    learned.parse.assert_called_once_with(str(screenshot_path), viewport_w=80, viewport_h=60)
    vision.assert_called_once_with(pipeline._PARSE_PROMPT, "image", max_tokens=2048)
    assert len(graph.nodes) == 1 and graph.nodes[0].node_type == "button"
    assert graph.nodes[0].bbox == sg.BBox(8, 12, 24, 9)
    assert "ValueError" in capsys.readouterr().out


@pytest.mark.parametrize("failure", ["empty", "invalid", "transport"])
def test_learned_empty_graph_failed_vision_preserves_artifacts_without_regeneration(
        monkeypatch, screenshot_path, original_html, failure):
    learned = Mock()
    learned.parse.return_value = sg.StructureGraph()
    vision = Mock(side_effect=RuntimeError("private transport path") if failure == "transport" else None,
                  return_value="[]" if failure == "empty" else "invalid JSON")
    regen = Mock(side_effect=AssertionError("Parse failure must never regenerate"))
    monkeypatch.setattr(pipeline, "_PARSER_CKPT", "configured")
    monkeypatch.setattr(pipeline, "_get_learned_parser", Mock(return_value=learned))
    monkeypatch.setattr(pipeline, "call_vision", vision)
    monkeypatch.setattr(pipeline, "generate_html_from_screenshot", regen)
    monkeypatch.setattr(pipeline, "render_html_and_collect_dom",
                        Mock(return_value=fake_initial_dom(screenshot_path, "normalized")))
    result = pipeline.run_rsu(str(screenshot_path), original_html, verbose=False)
    assert result["success"] is False and result["fallback"] is False
    assert result["error"] == ("RuntimeError" if failure == "transport" else "ValueError")
    assert result["repaired_html"].encode() == original_html.encode()
    assert result["generated_screenshot_bytes"] == result["repaired_screenshot_bytes"] == screenshot_path.read_bytes()
    assert result["holes"] == []
    learned.parse.assert_called_once()
    vision.assert_called_once()
    regen.assert_not_called()


def test_pipeline_empty_target_graph_is_parse_failure_not_success(monkeypatch, screenshot_path, original_html):
    regen = Mock(side_effect=AssertionError("Empty target graph must not regenerate"))
    monkeypatch.setattr(pipeline, "generate_html_from_screenshot", regen)
    monkeypatch.setattr(pipeline, "render_html_and_collect_dom",
                        Mock(return_value=fake_initial_dom(screenshot_path, "normalized")))
    monkeypatch.setattr(pipeline, "parse_screenshot_to_graph", Mock(return_value=sg.StructureGraph()))
    result = pipeline.run_rsu(str(screenshot_path), original_html, verbose=False)
    assert result["success"] is False and result["error"] == "ValueError"
    assert result["fallback"] is False and result["holes"] == []
    assert result["repaired_html"].encode() == original_html.encode()
    assert result["generated_screenshot_bytes"] == result["repaired_screenshot_bytes"] == screenshot_path.read_bytes()
    regen.assert_not_called()


@pytest.mark.parametrize("stage", ["render", "parse"])
def test_pipeline_failure_log_and_result_do_not_leak_paths(monkeypatch, screenshot_path, original_html, capsys, stage):
    secret = "/tmp/private/token-secret/page.html"
    monkeypatch.setattr(pipeline, "render_html_and_collect_dom", Mock(
        side_effect=RuntimeError(secret) if stage == "render" else None,
        return_value=fake_initial_dom(screenshot_path, original_html)))
    monkeypatch.setattr(pipeline, "parse_screenshot_to_graph", Mock(side_effect=ValueError(secret)))
    result = pipeline.run_rsu(str(screenshot_path), original_html, verbose=True)
    output = capsys.readouterr().out
    expected = "RuntimeError" if stage == "render" else "ValueError"
    assert result["success"] is False and result["error"] == expected
    assert expected in output and secret not in output and "token-secret" not in output


@pytest.mark.parametrize("stage", ["generate", "render"])
def test_repair_failure_logs_type_without_private_paths(monkeypatch, original_html, screenshot_path, capsys, stage):
    secret = "/tmp/private/token-secret/page.html"
    hole = attribution.DOMHole("h", '//*[@id="panel/one"]')
    if stage == "generate":
        candidates = repair.generate_candidates_for_hole(original_html, hole, [], "image",
                                                         Mock(side_effect=RuntimeError(secret)), K=2)
        assert [candidate.cand_id for candidate in candidates] == ["s0"]
    else:
        monkeypatch.setattr(repair, "render_html_and_collect_dom", Mock(side_effect=RuntimeError(secret)))
        sig = repair.signature_from_graph(sg.StructureGraph(), 80, 60)
        candidates = repair.render_and_score_candidates([repair.Candidate("s0", "", "noop")], original_html,
                                                       hole, screenshot_path.read_bytes(), sig)
        assert len(candidates) == 1 and candidates[0].q_score == 0
    output = capsys.readouterr().out
    assert "RuntimeError" in output and secret not in output and "token-secret" not in output


@pytest.mark.parametrize("tag", ["img", "button"])
def test_extra_node_hole_can_remove_the_element_root(id_dom, tag):
    dom = deepcopy(id_dom)
    dom[2].update(tag=tag, bbox=dict(x=20, y=20, w=100, h=100))
    extra = node("extra", (20, 20, 100, 100), tag, dom[2]["xpath"])
    holes = attribution.propose_holes(
        [attribution.Mismatch("m", "extra_node", gen_node_ids=["extra"])],
        sg.StructureGraph(), sg.StructureGraph([extra]), dom,
        page_size={"width": 800, "height": 600},
    )
    assert [hole.xpath for hole in holes] == [dom[1]["xpath"]]
    html = f'<div id="panel/one"><{tag} id="a"></{tag}><p id="keep">Keep</p></div>'
    patched = BeautifulSoup(repair.replace_subtree(html, holes[0].xpath, '<p id="keep">Keep</p>'), "html.parser")
    assert patched.find(id="a") is None and patched.find(id="keep").text == "Keep"


def test_extra_node_without_replaceable_parent_requires_fallback(id_dom):
    dom = deepcopy(id_dom)
    dom[1]["bbox"].update(w=800, h=500)
    extra = node("extra", (20, 20, 100, 100), "image", dom[2]["xpath"])
    assert attribution.propose_holes(
        [attribution.Mismatch("m", "extra_node", gen_node_ids=["extra"])],
        sg.StructureGraph(), sg.StructureGraph([extra]), dom,
        page_size={"width": 800, "height": 600},
    ) == []


@pytest.mark.parametrize("kind", ["missing_node", "extra_node"])
def test_pipeline_passes_mismatch_type_to_candidate_generation(monkeypatch, screenshot_path, original_html, kind):
    candidate = repair.Candidate("s0", "", "noop")
    generate = Mock(return_value="<p>Fixed</p>")
    monkeypatch.setattr(pipeline, "render_html_and_collect_dom",
                        Mock(return_value=fake_initial_dom(screenshot_path, original_html)))
    monkeypatch.setattr(pipeline, "parse_screenshot_to_graph",
                        Mock(return_value=sg.StructureGraph([node("t", (0, 0, 10, 10))])))
    monkeypatch.setattr(pipeline, "match_graphs",
                        Mock(return_value=[attribution.Mismatch("m", kind, detail="No match.")]))
    monkeypatch.setattr(pipeline, "propose_holes",
                        Mock(return_value=[attribution.DOMHole("h", '//*[@id="panel/one"]', {"m"})]))
    monkeypatch.setattr(pipeline, "generate_repair_candidate", generate)
    monkeypatch.setattr(pipeline, "render_and_score_candidates", Mock(return_value=[candidate]))
    monkeypatch.setattr(pipeline, "global_rerank", Mock(return_value=original_html))
    assert pipeline.run_rsu(str(screenshot_path), original_html, verbose=False)["success"]
    expected = "Restore the missing visual region" if kind == "missing_node" else "Remove extra elements"
    assert any(expected in call.kwargs["hypothesis"] for call in generate.call_args_list)


def test_real_chromium_scrolled_trace_uses_full_page_coordinates():
    html = ('<style>body{margin:0;height:1600px}p{position:absolute;top:600px;margin:0}</style>'
            '<p id="text">Text</p><script>scrollTo(0,300)</script>')
    dom = browser_render.render_html_and_collect_dom(html, viewport={"width": 800, "height": 400})
    text = next(el for el in dom["elements"] if el.get("id") == "text")
    assert text["bbox"]["y"] == pytest.approx(600)
    assert dom["screenshot_size"]["height"] == 1600


def test_real_chromium_pseudo_labels_load_local_styles_and_images(tmp_path):
    html_path = tmp_path / "page.html"
    (tmp_path / "styles.css").write_text(
        'body{margin:0}#card{position:absolute;left:80px;top:60px;width:160px;height:100px}',
        encoding="utf-8")
    Image.new("RGB", (40, 30), "red").save(tmp_path / "image.png")
    html_path.write_text(
        '<link rel="stylesheet" href="styles.css"><article id="card"><img src="image.png"></article>',
        encoding="utf-8")
    png = tmp_path / "target.png"
    Image.new("RGB", (800, 600), "white").save(png)
    labels = parser.build_pseudo_labels(str(html_path), str(png))
    assert dict(type="card", x_pct=10, y_pct=10, w_pct=20, h_pct=100 / 600 * 100) in labels
    assert any(label["type"] == "image" and label["w_pct"] == 5 and label["h_pct"] == 5 for label in labels)
