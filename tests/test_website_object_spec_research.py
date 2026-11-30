"""ADP-030/day 28: published object specs from a stated or read identity, with no live calls."""
from __future__ import annotations

import json
import sys
from types import SimpleNamespace

import pytest
from PIL import Image

from blueprint_pipeline import website_object_spec_research as research
from blueprint_pipeline import website_task_context as control
from blueprint_pipeline.decision_evidence_contracts import canonical_digest
from blueprint_pipeline.local_reconstruction_adapters import _sha256_file

SPEC = "https://www.bosch-home.com/us/specs/SHPM88Z75N"
RETAIL = "https://retailer.example/p"
SLIDE = "https://www.accuride-europe.com/example-slide"
GUIDE = "https://www.bigretailer.example/guides/dishwasher-dimensions"
SPEC_PAGE = (b"<html><head><title>Specs</title></head><body><script>var w='99 lb';</script><table>"
             b"<tr><th>Width</th><td>23 9/16 in (59.8 cm)</td></tr><tr><th>Height</th><td>33 7/8 in</td></tr>"
             b"<tr><th>Depth</th><td>22 1/2 in</td></tr><tr><th>Net weight</th><td>97 lbs</td></tr></table>"
             b"<p>Upper rack max load: 10 kg</p></body></html>")
PAGES = {SPEC: {"status": 200, "headers": {"Content-Type": "text/html; charset=utf-8"}, "body": SPEC_PAGE},
         SLIDE: {"status": 200, "headers": {"Content-Type": "text/html"},
                 "body": b"<h1>Drawer slide</h1><p>Opening Pull Force: 25 N +5 N / -5 N</p><p>Weight: 2.5 kg</p>"},
         RETAIL: {"status": 301, "headers": {"Location": "https://www.retailer.example/p2"}, "body": b""},
         "https://www.retailer.example/p2": {"status": 200, "headers": {"Content-Type": "text/html"},
                                             "body": b"<div>Overall height: 34 1/2 in</div>"},
         GUIDE: {"status": 200, "headers": {"Content-Type": "text/html"},
                 "body": b"<h1>Dishwasher dimensions: a buying guide</h1><p>Standard dishwashers are 24 inches wide."
                         b"</p><p>Height: 34 to 35 inches</p><p>Depth: 24 in</p><p>Cutout height: 34 in</p>"
                         b"<p>Weight: 70 lbs</p>"}}
BODY = {"width_m": 0.6, "height_m": 0.86, "depth_m": 0.55}


def _figure(name, value, unit, url, quote, basis="identified_product"):
    return {"name": name, "value": value, "unit": unit, "source_url": url, "quote": quote, "basis": basis}


FIGURES = [
    _figure("overall_width", 59.8, "cm", SPEC, "Width 23 9/16 in (59.8 cm)"),
    _figure("overall_height", 33.875, "in", SPEC, "Height 33 7/8 in"),
    _figure("overall_height", 34.5, "in", RETAIL, "Overall height: 34 1/2 in"),  # Cited before its redirect.
    _figure("overall_depth", 22.5, "in", SPEC, "Depth 22 1/2 in"),
    _figure("net_weight", 79, "lb", SPEC, "Net weight 97 lbs"),
    _figure("door_weight", 9, "kg", "https://unfetched.example/door", "Door weight 9 kg"),
    _figure("upper_rack_max_load", 12, "kg", SPEC, "Upper rack max load: 12 kg"),
    _figure("drawer_max_load", 99, "lb", SPEC, "var w='99 lb'"),  # Script text is not page text.
]


def _findings(figures=FIGURES, *, model="SHPM88Z75N", match="exact_model"):
    return {"product": {"brand": "Bosch", "model": model, "model_family": "800 Series", "match": match},
            "figures": figures, "silent_on": ["cutout_width"]}


def _transport(calls):
    def transport(url, *, max_bytes, timeout):
        calls.append(url)
        return PAGES[url]
    return transport


def _public(host, port, proto=0):
    return [(2, 1, 6, "", ("93.184.216.34", port))]


class _Invoker:
    def __init__(self, findings, fetches=(SPEC, RETAIL)):
        self.findings, self.fetches, self.calls = findings, fetches, []

    def configure_reservation_audit(self, **_kwargs):
        pass

    def invoke(self, spec, input_value):
        self.calls.append((spec, input_value))
        for url in self.fetches:
            spec.tool_bindings[0].invoke({"url": url})
        return SimpleNamespace(output=research.ObjectSpecFindings.model_validate(self.findings), model=research.MODEL,
                               usage={"input_tokens": 9000, "hosted_tool_calls": 2}, cost_usd=0.21)


@pytest.fixture
def website(monkeypatch):
    calls = {"reserve": [], "settle": [], "fetch": []}

    def reserve(**kwargs):
        calls["reserve"].append(kwargs)
        return {"status": "admitted", "allocation_binding_digest": kwargs["binding_digest"]}, object()

    def webapp(**kwargs):
        calls["settle"].append(kwargs["payload"]["settlement"])
        return {**kwargs["payload"]["settlement"], "status": "settled"}
    monkeypatch.setattr(control, "reserve_website_preparation_spend", reserve)
    monkeypatch.setattr(control, "website_webapp_request", webapp)
    monkeypatch.setenv(research.ENABLE_ENV, "1")
    monkeypatch.delenv("BLUEPRINT_ALLOW_LIVE_AGENTS_SDK_OPERATORS", raising=False)
    return calls


def _reserve_provider_call(root, spec):
    """What the harness writes durably before any provider request."""
    reserved = root / "inference_reservations" / "reserved"
    reserved.mkdir(parents=True, exist_ok=True)
    (reserved / f"{spec.run_id}.json").write_text(json.dumps({"run_id": spec.run_id}))


def _context(**answers):
    value = {"schema_version": "website_site_task_context.v1", "request_id": "req", "scene_id": "scene",
             "capture_id": "capture", "confirmed": True, "confirmed_at": "2026-09-19T00:00:00Z",
             "description": "Open and close the dishwasher", "operator_answers": answers}
    value["context_digest"] = canonical_digest(value, digest_field="context_digest")
    return value


OWNER = _context(item_make_model="Bosch SHPM88Z75N")


def _coverage(tmp_path, labels=(("decoded-000000001", ["BOSCH", "800 Series"]),), body=BODY):
    rows = []
    for index, (frame_id, text) in enumerate(labels):
        path = tmp_path / f"{frame_id}.png"
        Image.new("RGB", (8, 8), (index, 0, 0)).save(path)
        rows.append({"frame_id": frame_id, "label_text": text, "path": str(path), "sha256": _sha256_file(path),
                     "view": "front"})
    value = {"schema_version": "website_assembly_coverage.v1", "label_readings": rows, "selected_frames": [],
             "body_bounds": dict(body) if body else None}
    value["digest"] = canonical_digest(value, digest_field="digest")
    return value


def _research(tmp_path, website, invoker, *, coverage=None, context=OWNER, kind="revolute", root="spec"):
    return research.research_object_spec(target_id="dishwasher-1", category="dishwasher", articulation_kind=kind,
        coverage=coverage if coverage is not None else _coverage(tmp_path), task_context=context,
        output_root=tmp_path / root, invoker=invoker, transport=_transport(website["fetch"]), resolver=_public)


def test_only_figures_the_fetched_page_states_are_kept(tmp_path, website):
    invoker = _Invoker(_findings())
    record = _research(tmp_path, website, invoker)
    assert record["schema_version"] == "website_object_spec.v1" and record["status"] == "researched"
    assert record["digest"] == canonical_digest(record, digest_field="digest")
    specs = record["specs"]
    assert specs["overall_width"] == {"value": 0.598, "unit": "m", "source_urls": [SPEC], "match": "exact_model",
                                      "quotes": [{"source_url": SPEC, "quote": "Width 23 9/16 in (59.8 cm)"}]}
    assert specs["overall_height"]["value"] == pytest.approx([33.875 * 0.0254, 0.8763])  # Sources disagree: range.
    assert specs["overall_height"]["source_urls"] == [RETAIL, SPEC]
    assert specs["overall_depth"]["value"] == pytest.approx(0.5715)
    assert {row["name"]: row["reason"] for row in record["unsourced_dropped"]} == {
        "net_weight": "quote_value_mismatch", "door_weight": "source_not_fetched",
        "upper_rack_max_load": "quote_not_in_page", "drawer_max_load": "quote_not_in_page"}
    assert record["silent_on"] == ["cutout_width", "cutout_height", "cutout_depth", "net_weight", "door_weight", "rack_weight"]
    assert record["blockers"] == [] and record["dimension_check"]["blockers"] == []
    assert record["claim"] == research.CLAIM and record["physical_measurement_proven"] is False
    fetched = record["research"]["fetch_log"]
    assert [row["status"] for row in fetched] == ["ok", "ok"]
    assert fetched[1]["final_url"] == "https://www.retailer.example/p2" and fetched[0]["sha256"].startswith("sha256:")
    assert record["research"]["fetch_log_digest"].startswith("sha256:")
    assert record["research"]["receipt_binding_digest"].startswith("sha256:")
    assert record["research"]["agent_reported_silent_on"] == ["cutout_width"]
    # One bounded agent run: web search plus fetch_page, typed output, multi-turn.
    (spec, input_value), = invoker.calls
    assert spec.max_turns == research.MAX_TURNS and spec.output_type is research.ObjectSpecFindings
    assert [binding.tool_id for binding in spec.tool_bindings] == ["fetch_page"]
    assert type(spec.hosted_tools[0]).__name__ == "WebSearchTool"
    assert spec.max_hosted_tool_calls_per_turn == research.MAX_WEB_SEARCHES_PER_TURN
    assert sum(part["type"] == "input_image" for part in input_value[0]["content"]) == 1
    # Reserved against the scene cap before the call, settled to the charge after.
    (reservation,) = website["reserve"]
    assert reservation["resource_class"] == "openai_api_candidate" and reservation["provider"] == "openai"
    assert reservation["maximum_cost_usd"] == research.MAX_COST_USD
    assert [row["provider_charge_amount_usd"] for row in website["settle"]] == [0.21]


def test_owner_statement_outranks_label_text(tmp_path, website):
    invoker = _Invoker(_findings())
    record = _research(tmp_path, website, invoker, context=_context(item_make_model="Bosch SHPM88Z75N",
                                                                    item_weight="about 80 lb"))
    identity = record["identity"]
    assert identity["basis"] == "owner_stated" and identity["specificity"] == "brand_and_model"
    assert identity["owner_stated"] == {"item_make_model": "Bosch SHPM88Z75N", "item_weight": "about 80 lb"}
    assert identity["label_reads"] == [{"text": "800 Series", "frame_ids": ["decoded-000000001"]},
                                       {"text": "BOSCH", "frame_ids": ["decoded-000000001"]}]
    data = json.loads(invoker.calls[0][1][0]["content"][0]["text"].removeprefix("Product identity (data): "))
    assert data["owner_stated_make_model"] == "Bosch SHPM88Z75N" and data["identity_names_a_model"] is True
    assert "net_weight" not in record["specs"]  # An owner's weight is a statement, never a published figure.


def test_brand_read_from_a_label_cannot_claim_an_exact_model(tmp_path, website):
    record = _research(tmp_path, website, _Invoker(_findings()), context=_context(),
                       coverage=_coverage(tmp_path, labels=(("decoded-000000002", ["BOSCH"]),)))
    assert record["identity"]["basis"] == "label_read" and record["identity"]["specificity"] == "brand_only"
    assert record["product"]["match"] == "model_family"
    assert record["product"]["match_downgraded_from"] == "exact_model"
    assert {spec["match"] for spec in record["specs"].values()} == {"model_family"}
    exact = _research(tmp_path, website, _Invoker(_findings()), context=_context(), root="exact",
                      coverage=_coverage(tmp_path, labels=(("decoded-000000002", ["BOSCH", "SHPM88Z75N"]),)))
    assert exact["product"]["match"] == "exact_model" and "match_downgraded_from" not in exact["product"]


def test_the_identified_product_level_sizes_the_build_and_a_tight_range_sizes_at_its_midpoint(tmp_path, website):
    # 2026-09-27 website dishwasher incident: these figures now size the body.
    labelled = _coverage(tmp_path, labels=(("decoded-000000002", ["BOSCH", "SHPM88Z75N"]),))
    exact = _research(tmp_path, website, _Invoker(_findings()), context=_context(), root="exact", coverage=labelled)
    size = research.published_body_size(exact, max_relative_half_range=0.25)
    assert size["dimension_match"] == "exact_model" and size["dimension_authority"] == "published_product_specification"
    height = (33.875 * 0.0254 + 0.8763) / 2  # Two sources disagree: the midpoint, the range kept.
    assert (size["depth_m"], size["width_m"], size["height_m"]) == pytest.approx((22.5 * 0.0254, 0.598, height))
    assert size["axes"]["height"]["range_m"] == pytest.approx([33.875 * 0.0254, 0.8763])
    assert size["axes"]["height"]["quotes"] == [{"source_url": RETAIL, "quote": "Overall height: 34 1/2 in"},
                                                {"source_url": SPEC, "quote": "Height 33 7/8 in"}]
    assert size["source_urls"] == [RETAIL, SPEC] and size["object_spec_digest"] == exact["digest"]
    assert size["physical_measurement_proven"] is False
    assert research.published_body_size(exact, max_relative_half_range=0.001) is None  # Wider than admitted.
    family = _research(tmp_path, website, _Invoker(_findings()), context=_context(), root="family")
    assert research.published_body_size(family, max_relative_half_range=0.25)["dimension_match"] == "model_family"
    assert research.published_body_size({**exact, "status": "not_run"}, max_relative_half_range=0.25) is None
    assert research.published_body_size(None, max_relative_half_range=0.25) is None


def test_unknown_object_is_sized_from_a_verified_category_standard_and_never_weighed_by_it(tmp_path, website):
    figures = [
        _figure("overall_width", 24, "in", GUIDE, "Standard dishwashers are 24 inches wide", "category_standard"),
        _figure("overall_height", [34, 35], "in", GUIDE, "Height: 34 to 35 inches", "category_standard"),
        _figure("overall_depth", 24, "in", GUIDE, "Depth: 24 in", "category_standard"),
        _figure("cutout_height", 34, "in", GUIDE, "Cutout height: 34 in", "category_standard"),
        _figure("net_weight", 70, "lb", GUIDE, "Weight: 70 lbs", "category_standard"),
        _figure("overall_width", 25, "in", SLIDE, "Drawer slide 25 in wide", "category_standard"),
        _figure("overall_depth", 24, "in", GUIDE, "Depth: 24 in"),  # A product figure with no identity.
    ]
    findings = {"product": None, "figures": figures, "silent_on": []}
    record = _research(tmp_path, website, _Invoker(findings, fetches=(GUIDE, SLIDE)), context=_context(),
                       coverage=_coverage(tmp_path, labels=()))
    assert record["identity"]["basis"] == "unknown" and record["specs"] == {}
    category = record["category_specs"]
    assert set(category) == {"overall_width", "overall_height", "overall_depth", "cutout_height"}
    assert category["overall_width"] == {"value": 0.6096, "unit": "m", "source_urls": [GUIDE],
                                         "match": "category_standard",
                                         "quotes": [{"source_url": GUIDE,
                                                     "quote": "Standard dishwashers are 24 inches wide"}]}
    assert {row["reason"] for row in record["unsourced_dropped"]} == {
        "category_figure_not_transferable", "category_standard_page_not_about_category",
        "comparable_figure_not_transferable"}
    size = research.published_body_size(record, max_relative_half_range=0.25)
    assert size["dimension_authority"] == "published_category_standard"
    assert size["dimension_match"] == "category_standard"
    # A built-in fits its smallest published opening: the 34-35 in height sizes at the 34 in cutout.
    assert (size["width_m"], size["height_m"], size["depth_m"]) == pytest.approx((0.6096, 0.8636, 0.6096))
    assert size["axes"]["height"]["range_m"] == pytest.approx([0.8636, 0.889])
    assert size["axes"]["height"]["cutout_clamped_to_m"] == pytest.approx(0.8636)
    assert "category_standard" in research.CLAIM and "never measurements of this unit" in research.CLAIM


@pytest.mark.parametrize("value,gate", [
    (None, None), ("", None), ("1", None), ("true", None),
    ("0", "agent_disabled"), ("false", "agent_disabled"), (" No ", "agent_disabled"), ("OFF", "agent_disabled"),
])
def test_research_is_on_unless_explicitly_switched_off(monkeypatch, value, gate):
    # Owner decision 2026-09-27: on by default, and not behind the global live-operator opt-in.
    monkeypatch.delenv("BLUEPRINT_ALLOW_LIVE_AGENTS_SDK_OPERATORS", raising=False)
    if value is None:
        monkeypatch.delenv(research.ENABLE_ENV, raising=False)
    else:
        monkeypatch.setenv(research.ENABLE_ENV, value)
    assert research.agent_gate() == gate


def test_switched_off_research_is_not_run_and_spends_nothing(tmp_path, website, monkeypatch):
    monkeypatch.setenv(research.ENABLE_ENV, "0")
    invoker = _Invoker(_findings())
    record = _research(tmp_path, website, invoker, coverage=_coverage(tmp_path, labels=()))
    assert record["status"] == "not_run" and record["research"] == {"status": "not_run", "reason": "agent_disabled"}
    assert record["specs"] == {} and record["blockers"] == []  # Not a blocker: estimates stay estimates.
    assert invoker.calls == website["reserve"] == website["fetch"] == []


def test_tests_never_reach_the_research_agent_by_default():
    # tests/conftest.py switches the production default off for every test.
    assert research.agent_gate() == "agent_disabled"


def test_unknown_object_research_keeps_only_cited_comparable_mechanism_force(tmp_path, website):
    findings = _findings([
        _figure("opening_pull_force", 25, "n", SLIDE, "Opening Pull Force: 25 N +5 N / -5 N"),
        _figure("net_weight", 2.5, "kg", SLIDE, "Weight: 2.5 kg"),
        _figure("opening_pull_force", 40, "n", SLIDE, "Opening Pull Force: 40 N"),
    ], match="exact_model")
    record = _research(tmp_path, website, _Invoker(findings, fetches=(SLIDE,)), kind="prismatic",
                       context=_context(), coverage=_coverage(tmp_path, labels=()))
    assert record["identity"]["basis"] == "unknown"
    assert record["product"]["match"] == "comparable_class"
    assert record["specs"] == {"opening_pull_force": {"value": 25.0, "unit": "n",
                            "source_urls": [SLIDE], "match": "comparable_class",
                            "quotes": [{"source_url": SLIDE, "quote": "Opening Pull Force: 25 N +5 N / -5 N"}]}}
    assert {row["reason"] for row in record["unsourced_dropped"]} == {
        "comparable_figure_not_transferable", "quote_not_in_page"}
    assert record["physical_measurement_proven"] is False


def test_attach_keeps_matching_records_and_restart_buys_nothing(tmp_path, website):
    invoker = _Invoker(_findings())
    coverage = _coverage(tmp_path)
    cup = {"target_id": "cup-1", "authoring_coverage": coverage}
    uncovered = {"target_id": "oven-1", "articulation_kind": "revolute"}
    masks = {"targets": [{"target_id": "dishwasher-1", "articulation_kind": "revolute", "semantic_label": "dishwasher",
                          "authoring_coverage": coverage}, cup, uncovered], "digest": "sha256:" + "b" * 64}
    arguments = dict(removal_manifest={"entries": []}, task_context=OWNER, output_root=tmp_path / "spec",
                     invoker=invoker, transport=_transport(website["fetch"]), resolver=_public)
    value = research.attach_object_specs(task_masks=masks, **arguments)
    assert value["digest"] == canonical_digest(value, digest_field="digest") != masks["digest"]
    assert value["targets"][0]["object_spec"]["status"] == "researched"
    assert value["targets"][1:] == [cup, uncovered]
    assert research.attach_object_specs(task_masks=value, **arguments) == value
    # A lost record is rebuilt from the retained receipt, not bought again.
    assert research.attach_object_specs(task_masks=masks, **arguments) == value
    assert len(invoker.calls) == len(website["reserve"]) == len(website["settle"]) == 1
    assert len(website["fetch"]) == 3


def test_uncertain_receipt_is_held_for_reconciliation_and_never_rebought(tmp_path, website):
    invoker = _Invoker(_findings())
    _research(tmp_path, website, invoker)
    receipt = next((tmp_path / "spec" / "dishwasher-1").glob("research-*[0-9a-f].json"))
    receipt.write_text(json.dumps({"status": "submitting"}))
    _reserve_provider_call(tmp_path / "spec" / "dishwasher-1", invoker.calls[0][0])
    record = _research(tmp_path, website, invoker)
    assert record["status"] == "held" and record["specs"] == {}
    assert record["research"]["reason"] == "website_object_spec_agent_requires_reconciliation"
    assert record["blockers"] == []  # Held research never holds the build; the receipt is never re-bought.
    assert len(invoker.calls) == len(website["reserve"]) == 1


def test_failed_agent_run_leaves_an_uncertain_receipt(tmp_path, website, monkeypatch):
    monkeypatch.setenv("BLUEPRINT_ALLOW_LIVE_AGENTS_SDK_OPERATORS", "1")
    monkeypatch.delenv("OPENAI_API_KEY_FILE", raising=False)
    calls = []

    def timing_out(*args, **kwargs):
        calls.append(args)
        raise TimeoutError("wall clock")
    invoker = research._default_invoker()
    invoker._run_agent = timing_out  # The real harness reserves durably before this provider call.
    reason = _research(tmp_path, website, invoker)["research"]["reason"]
    assert reason.startswith("website_object_spec_agent_failed:")
    assert _research(tmp_path, website, invoker)["research"]["reason"] == "website_object_spec_agent_requires_reconciliation"
    assert len(calls) == len(website["reserve"]) == 1 and website["settle"] == []
    assert list((tmp_path / "spec" / "dishwasher-1").glob("research-*.refused-*.json")) == []


class _RefusingThenWorking(_Invoker):
    """Refuses before any provider reservation the first ``refusals`` times."""

    def __init__(self, findings, refusals=1):
        super().__init__(findings)
        self.refusals = refusals

    def invoke(self, spec, input_value):
        if self.refusals:
            self.refusals -= 1
            self.calls.append((spec, input_value))
            from blueprint_pipeline.task_evaluation_supervisor.agents_sdk import AgentsSDKInvocationBlocked
            raise AgentsSDKInvocationBlocked("agents_sdk_multi_turn_context_growth_exceeds_declared_ceiling")
        return super().invoke(spec, input_value)


def test_refusal_before_any_provider_reservation_is_recorded_and_retried_under_a_fresh_allocation(tmp_path, website):
    invoker = _RefusingThenWorking(_findings())
    record = _research(tmp_path, website, invoker)
    assert record["status"] == "held"
    assert record["research"]["reason"] == ("website_object_spec_agent_refused_before_provider:AgentsSDKInvocationBlocked:"
                                            "agents_sdk_multi_turn_context_growth_exceeds_declared_ceiling")
    root = tmp_path / "spec" / "dishwasher-1"
    (refused,) = root.glob("research-*.refused-0.json")
    evidence = json.loads(refused.read_text())
    assert evidence["status"] == "refused_before_provider" and evidence["attempt"] == 0
    assert evidence["proof"] == "no_inference_reservation_recorded_for_run"
    retried = _research(tmp_path, website, invoker)
    assert retried["status"] == "researched"
    first, second = (row["binding_digest"] for row in website["reserve"])
    assert first == evidence["binding_digest"] != second  # The refused grant's hold is never reused.
    (settlement,) = website["settle"]
    assert settlement["allocation_binding_digest"] == second


def test_refusals_before_the_provider_are_retried_at_most_once(tmp_path, website):
    invoker = _RefusingThenWorking(_findings(), refusals=5)
    reasons = [_research(tmp_path, website, invoker)["research"]["reason"] for _ in range(3)]
    assert reasons[0].startswith("website_object_spec_agent_refused_before_provider:")
    assert reasons[1].startswith("website_object_spec_agent_refused_before_provider:")
    assert reasons[2] == "website_object_spec_agent_refusals_exhausted"
    assert len(website["reserve"]) == 2 and website["settle"] == []


def test_a_submitting_receipt_with_no_provider_reservation_is_retired_not_wedged(tmp_path, website):
    """A worker that died between reserving spend and the harness's reservation left no provider call."""
    invoker = _Invoker(_findings())
    root = tmp_path / "spec" / "dishwasher-1"
    _research(tmp_path, website, invoker)
    receipt = next(root.glob("research-*[0-9a-f].json"))
    receipt.write_text(json.dumps({"status": "submitting", "binding_digest": "retained"}))
    (root / f"{receipt.name[:-5]}.settlement.json").unlink()
    record = _research(tmp_path, website, invoker)
    assert record["status"] == "researched" and len(invoker.calls) == 2
    evidence = json.loads(next(root.glob("research-*.refused-0.json")).read_text())
    assert evidence["reason"] == "unrecorded_before_provider" and evidence["binding_digest"] == "retained"


def test_a_host_without_the_live_operator_opt_in_holds_research_before_reserving_spend(tmp_path, website):
    record = _research(tmp_path, website, None)
    assert record["status"] == "held"
    assert record["research"]["reason"] == ("website_object_spec_agent_live_operator_env_missing:"
                                            "BLUEPRINT_ALLOW_LIVE_AGENTS_SDK_OPERATORS")
    assert website["reserve"] == [] and list((tmp_path / "spec").rglob("research-*.json")) == []


def test_unknown_model_pricing_fails_closed_before_any_reservation(tmp_path, website, monkeypatch):
    monkeypatch.setattr(research, "MODEL", "gpt-unpriced")
    invoker = _Invoker(_findings())
    record = _research(tmp_path, website, invoker)
    assert record["status"] == "held" and record["research"]["reason"] == "website_object_spec_agent_pricing_unknown"
    assert invoker.calls == website["reserve"] == []


def test_published_dimension_disagreeing_with_the_measured_body_blocks(tmp_path, website):
    short = {**BODY, "height_m": 0.4}
    record = _research(tmp_path, website, _Invoker(_findings()), coverage=_coverage(tmp_path, body=short))
    check = record["dimension_check"]
    assert check["comparisons"]["height"]["within_tolerance"] is False
    assert check["comparisons"]["width"]["within_tolerance"] is True
    # Advisory here (source-estimate units); compile decides on the simulator-scaled body.
    assert record["blockers"] == [] and research.dimension_check(record, short)["blockers"] == [
        "website_object_spec_dimension_conflict"]
    family = _research(tmp_path, website, _Invoker(_findings(match="model_family")), root="family",
                       coverage=_coverage(tmp_path, body=short))
    assert family["dimension_check"]["comparisons"]["height"]["within_tolerance"] is False
    assert family["blockers"] == []  # A family figure that disagrees is reported, never a blocker.
    assert research.dimension_check({"specs": {"overall_height": {"value": [0.8, 0.9], "match": "exact_model"}}},
                                    {"height_m": 0.85})["comparisons"]["height"]["ratio"] == 1.0


def test_fetch_page_is_https_public_and_bounded(tmp_path, monkeypatch):
    calls = []
    pages = {"https://big.example/": {"status": 200, "headers": {"content-type": "text/html"}, "body": b"x" * 65},
             "https://down.example/": {"status": 302, "headers": {"location": "http://down.example/plain"}, "body": b""},
             "https://pdf.example/": {"status": 200, "headers": {"content-type": "application/pdf"}, "body": b"%PDF"},
             "https://ok.example/": {"status": 200, "headers": {"content-type": "text/plain"}, "body": b"Width 24 in"}}

    def transport(url, *, max_bytes, timeout):
        calls.append(url)
        return pages[url]

    def resolver(host, port, proto=0):
        return [(2, 1, 6, "", ("10.0.0.7" if host == "internal.example" else "93.184.216.34", port))]
    monkeypatch.setitem(sys.modules, "pypdf", None)  # No PDF extractor installed.
    fetcher = research.PageFetcher(pages_root=tmp_path, transport=transport, resolver=resolver, max_fetches=6,
                                   max_bytes=64)
    assert fetcher.fetch("http://ok.example/")["reason"] == "https_only"
    assert fetcher.fetch("https://internal.example/")["reason"] == "host_not_public"
    assert fetcher.fetch("https://big.example/")["reason"] == "page_too_large"
    assert fetcher.fetch("https://down.example/")["reason"] == "https_only"  # Redirect off HTTPS.
    assert fetcher.fetch("https://pdf.example/")["reason"] == "pdf_text_extraction_unavailable"
    assert fetcher.fetch("https://ok.example/")["excerpt"] == "Width 24 in"
    assert fetcher.fetch("https://ok.example/")["reason"] == "fetch_limit"
    assert calls == ["https://big.example/", "https://down.example/", "https://pdf.example/", "https://ok.example/"]
    assert [row["status"] for row in fetcher.log] == ["refused"] * 4 + ["unsupported", "ok", "refused"]
    assert all(row["fetched_at"] for row in fetcher.log)


def test_quoted_numbers_normalize_units_and_fractions():
    assert research.quoted_values("Width: 23½″ (59.8 cm)", default_unit="in") == pytest.approx(
        [23.5 * 0.0254, 0.598])
    assert research.quoted_values("Net weight 1,200 g", default_unit="kg") == pytest.approx([1.2])
    assert research.quoted_values("Load 10 kg / 22 lbs", default_unit="kg") == pytest.approx([10, 22 * 0.45359237])
    assert research.quoted_values("Height 34 inside", default_unit="in") == pytest.approx([34 * 0.0254])


def test_real_harness_reserves_and_reconciles_hosted_search_fees(tmp_path, monkeypatch):
    from agents.usage import Usage

    monkeypatch.setenv("BLUEPRINT_ALLOW_LIVE_AGENTS_SDK_OPERATORS", "1")
    monkeypatch.delenv("OPENAI_API_KEY_FILE", raising=False)
    seen = {}

    def run(agent, value, **kwargs):
        seen.update(agent=agent, kwargs=kwargs)
        return SimpleNamespace(final_output=research.ObjectSpecFindings.model_validate(_findings([])),
                               context_wrapper=SimpleNamespace(usage=Usage(requests=2, input_tokens=9000,
                                                                           output_tokens=800, total_tokens=9800)),
                               raw_responses=[], new_items=[SimpleNamespace(raw_item={"type": "web_search_call"})] * 3)
    invoker = research._default_invoker()
    invoker._run_agent = run
    reservations = []
    invoker.configure_reservation_audit(record_reservation=reservations.append, record_completion=lambda _: None,
                                        restored_reserved_cost_usd=0.0)
    fetcher = research.PageFetcher(pages_root=tmp_path, transport=_transport([]), resolver=_public)
    coverage = _coverage(tmp_path)
    frames = research._research_frames(coverage)
    identity = research.identify_object(task_context=OWNER, coverage=coverage, category="dishwasher")
    result = invoker.invoke(research._agent_spec("sha256:" + "d" * 64, fetcher),
                            research._agent_input(identity, "revolute", frames))
    (reservation,) = reservations
    assert reservation["hosted_tool_call_ceiling"] == research.MAX_TURNS * research.MAX_WEB_SEARCHES_PER_TURN
    assert reservation["projected_max_cost_usd"] <= research.MAX_COST_USD
    assert result.usage["hosted_tool_calls"] == 3
    token_cost = (9000 * 2.0 + 800 * 10.0) / 1_000_000
    assert result.cost_usd == pytest.approx(token_cost + 3 * research.WEB_SEARCH_USD_PER_CALL)
    assert seen["agent"].model_settings.extra_args["max_tool_calls"] == research.MAX_WEB_SEARCHES_PER_TURN
    assert [type(tool).__name__ for tool in seen["agent"].tools] == ["FunctionTool", "WebSearchTool"]
    assert seen["kwargs"]["max_turns"] == research.MAX_TURNS


def test_harness_refuses_hosted_tools_without_a_per_call_budget(tmp_path, monkeypatch):
    from dataclasses import replace

    from blueprint_pipeline.task_evaluation_supervisor.agents_sdk import AgentsSDKInvocationBlocked
    monkeypatch.setenv("BLUEPRINT_ALLOW_LIVE_AGENTS_SDK_OPERATORS", "1")
    invoker = research._default_invoker()
    invoker._run_agent = lambda *args, **kwargs: pytest.fail("no provider call without a hosted-tool budget")
    fetcher = research.PageFetcher(pages_root=tmp_path, transport=_transport([]), resolver=_public)
    spec = replace(research._agent_spec("sha256:" + "d" * 64, fetcher), hosted_tool_call_usd=0.0)
    with pytest.raises(AgentsSDKInvocationBlocked, match="agents_sdk_hosted_tool_budget_missing"):
        invoker.invoke(spec, [{"role": "user", "content": [{"type": "input_text", "text": "x"}]}])


def test_right_number_beside_the_wrong_attribute_is_dropped(tmp_path, website):
    # 59.8 cm is on the page, but as the width: it is no evidence of the depth.
    figures = [_figure("overall_width", 59.8, "cm", SPEC, "Width 23 9/16 in (59.8 cm)"),
               _figure("overall_depth", 59.8, "cm", SPEC, "Width 23 9/16 in (59.8 cm)")]
    record = _research(tmp_path, website, _Invoker(_findings(figures)))
    assert "overall_depth" not in record["specs"] and "overall_width" in record["specs"]
    assert record["unsourced_dropped"][0]["name"] == "overall_depth"
    assert record["unsourced_dropped"][0]["reason"] == "quote_attribute_mismatch"


def test_researched_weights_reach_the_mass_bounds_by_name(tmp_path, website):
    # The research record is the mass step's input: names and ranges must line up.
    from blueprint_pipeline.website_articulated_mass import articulated_mass_bounds
    figures = [_figure("net_weight", 97, "lb", SPEC, "Net weight 97 lbs"),
               _figure("overall_height", 33.875, "in", SPEC, "Height 33 7/8 in"),
               _figure("overall_height", 34.5, "in", RETAIL, "Overall height: 34 1/2 in")]
    record = _research(tmp_path, website, _Invoker(_findings(figures)))
    assert record["specs"]["net_weight"]["value"] == pytest.approx(97 * 0.45359237, rel=1e-6)
    masses = articulated_mass_bounds({"target_id": record["target_id"]}, joint_type="revolute",
                                     body_extent_m=[0.55, 0.6, 0.86], object_spec=record)
    assert masses["provenance"]["body"]["mass_authority"] == "manufacturer_published"
    assert masses["provenance"]["body"]["spec"] == "net_weight"
    # A published range (sources disagree) widens the interval instead of failing.
    ranged = {**record, "specs": {"door_weight": {"value": [7.0, 9.0], "unit": "kg", "source_urls": [SPEC],
                                                  "match": "exact_model"}}}
    ranged.pop("digest")
    ranged["digest"] = canonical_digest(ranged, digest_field="digest")
    door = articulated_mass_bounds({"target_id": record["target_id"]}, joint_type="revolute",
                                   body_extent_m=[0.55, 0.6, 0.86], object_spec=ranged)
    assert door["task_part_mass_kg_bounds"] == [6.3, 9.9]


def test_a_quote_ties_its_number_to_its_own_attribute_and_part():
    names = research._quote_names_attribute
    # One clause naming three attributes proves none of them.
    assert not names("34 x 24 x 24 in (H x W x D)", "overall_depth", [24 * 0.0254] * 2, "in")
    # The door gets its own clause's number, never the whole appliance's.
    assert not names("Net weight 40 kg; door 8 kg", "door_weight", [40.0, 40.0], "kg")
    assert names("Net weight 40 kg; door 8 kg", "door_weight", [8.0, 8.0], "kg")
    assert names("Net weight 40 kg; door 8 kg", "net_weight", [40.0, 40.0], "kg")
    assert not names("Net weight 40 kg; door 8 kg", "net_weight", [8.0, 8.0], "kg")
    assert names("Width: 23 9/16 in, Height: 33 7/8 in", "overall_width", [0.598, 0.598], "in")


def test_embedded_private_addresses_are_not_public():
    for address in ("64:ff9b::a9fe:a9fe", "::ffff:10.0.0.1", "2002:0a00:0001::1", "169.254.169.254", "127.0.0.1",
                    "fd00::1"):
        assert research.public_address(address) is False, address
    for address in ("8.8.8.8", "2606:4700:4700::1111", "64:ff9b::808:808"):
        assert research.public_address(address) is True, address


def test_a_labelled_value_ties_to_the_label_written_directly_before_it():
    quote = 'Dimensions: h: 34.5" w: 23.875" d: 24.5"'
    inch = 0.0254
    assert research._quote_names_attribute(quote, "overall_height", [34.5 * inch] * 2, "in")
    assert research._quote_names_attribute(quote, "overall_width", [23.875 * inch] * 2, "in")
    assert research._quote_names_attribute(quote, "overall_depth", [24.5 * inch] * 2, "in")
    # The right number under another attribute's label is still not evidence.
    assert not research._quote_names_attribute(quote, "overall_width", [34.5 * inch] * 2, "in")
    # Unlabelled dimension triples still prove no single attribute.
    assert not research._quote_names_attribute("34 x 24 x 24 in (H x W x D)", "overall_width", [24 * inch] * 2, "in")
    # A labelled part figure still needs its part named in the clause.
    assert not research._quote_names_attribute("h: 86 cm w: 60 cm", "door_width", [0.6] * 2, "cm")


def test_a_verification_change_rebuilds_the_record_from_the_retained_receipt():
    binding = research.spec_binding(target_id="t", identity={}, coverage=None, articulation_kind="revolute", gate=None)
    assert binding["verification_revision"] == research.VERIFICATION_REVISION
    # The purchased research binding is unchanged, so no second run is bought.
    assert "verification_revision" not in research.research_binding(
        identity={}, articulation_kind="revolute", frames=[], task_context={"context_digest": "sha256:" + "a" * 64})


def _provider_error(status, *, code, message):
    """The OpenAI SDK's own error for one HTTP answer, as its client raises it."""
    import httpx
    import openai
    kind = {402: openai.APIStatusError, 429: openai.RateLimitError, 500: openai.InternalServerError}[status]
    response = httpx.Response(status, request=httpx.Request("POST", "https://api.openai.com/v1/responses"))
    return kind(f"Error code: {status}", response=response,
                body={"message": message, "type": code, "param": None, "code": code})


NO_CREDIT = dict(code="insufficient_quota",
                 message="You have no credits remaining. Add credits to continue using the API.")


class _ProviderRefusingThenWorking(_Invoker):
    """The provider answers the first ``refusals`` calls with ``error`` after the harness reserved them."""

    def __init__(self, findings, root, error, refusals=1):
        super().__init__(findings)
        self.root, self.error, self.refusals = root, error, refusals

    def configure_reservation_audit(self, *, record_reservation, **_kwargs):
        self.record_reservation = record_reservation

    def invoke(self, spec, input_value):
        # What the SDK invoker writes durably before its provider request: one reservation for this run.
        from blueprint_pipeline.task_evaluation_supervisor.inference_reservations import (
            INFERENCE_RESERVATION_SCHEMA_VERSION)
        identity = {"run_id": spec.run_id, "capability": spec.capability, "model": spec.model,
                    "input_digest": "sha256:" + "1" * 64, "max_turns": spec.max_turns,
                    "max_output_tokens": spec.max_output_tokens}
        value = {"schema_version": INFERENCE_RESERVATION_SCHEMA_VERSION, **identity,
                 "reservation_id": canonical_digest(identity), "projected_max_cost_usd": .2}
        value["inference_reservation_digest"] = canonical_digest(value, digest_field="inference_reservation_digest")
        self.record_reservation(value)
        self.answered_calls = 0  # As the SDK invoker counts them: the refusal below is this run's first turn.
        if self.refusals:
            self.refusals -= 1
            self.calls.append((spec, input_value))
            raise self.error
        return super().invoke(spec, input_value)


@pytest.mark.parametrize("error", [_provider_error(429, **NO_CREDIT), _provider_error(402, code=None, message="unpaid")],
                         ids=["429_insufficient_quota", "402"])
def test_a_provider_refusal_that_bills_nothing_is_settled_at_nothing_and_asked_again(tmp_path, website, error):
    root = tmp_path / "spec" / "dishwasher-1"
    invoker = _ProviderRefusingThenWorking(_findings(), root, error, refusals=3)
    records = [_research(tmp_path, website, invoker) for _ in range(3)]
    # Each refusal holds the research for this run only; it never asks for reconciliation by a person.
    assert [row["status"] for row in records] == ["held"] * 3
    assert all("requires_reconciliation" not in row["research"]["reason"]
               and "refusals_exhausted" not in row["research"]["reason"] for row in records)
    # Each refused call's hold is settled at $0 on the job's ledger, under its own allocation.
    allocations = [row["binding_digest"] for row in website["reserve"]]
    assert len(set(allocations)) == 3
    assert [(row["allocation_binding_digest"], row["provider_charge_amount_usd"]) for row in website["settle"]] == [
        (allocation, 0) for allocation in allocations]
    retired = sorted(root.glob("research-*.unbilled-*.json"))
    assert [json.loads(path.read_text())["status"] for path in retired if "settlement" not in path.name] == [
        "refused_unbilled"] * 3
    # The job's own next run asks again, under a fresh allocation, and the made call settles at its cost.
    record = _research(tmp_path, website, invoker)
    assert record["status"] == "researched" and len(invoker.calls) == 4 and len(website["reserve"]) == 4
    assert website["settle"][-1]["provider_charge_amount_usd"] == 0.21
    assert website["settle"][-1]["allocation_binding_digest"] not in allocations
    # A restart buys nothing again.
    assert _research(tmp_path, website, invoker) == record and len(invoker.calls) == 4 and len(website["settle"]) == 4


@pytest.mark.parametrize("error", [_provider_error(429, code="rate_limit_exceeded", message="Rate limit reached"),
                                   _provider_error(500, code=None, message="server error"), TimeoutError("wall clock")],
                         ids=["429_rate_limit", "500", "timeout"])
def test_a_provider_failure_not_known_to_bill_nothing_keeps_its_hold(tmp_path, website, error):
    root = tmp_path / "spec" / "dishwasher-1"
    invoker = _ProviderRefusingThenWorking(_findings(), root, error)
    assert _research(tmp_path, website, invoker)["research"]["reason"].startswith("website_object_spec_agent_failed:")
    assert _research(tmp_path, website, invoker)["research"]["reason"] == "website_object_spec_agent_requires_reconciliation"
    assert len(invoker.calls) == len(website["reserve"]) == 1 and website["settle"] == []


def test_a_stop_before_an_unbilled_refusal_is_settled_settles_it_on_the_next_run(tmp_path, website, monkeypatch):
    root = tmp_path / "spec" / "dishwasher-1"
    invoker = _ProviderRefusingThenWorking(_findings(), root, _provider_error(429, **NO_CREDIT))
    settle = control.website_webapp_request

    def unreachable(**_kwargs):
        raise ValueError("website_control_unreachable")

    monkeypatch.setattr(control, "website_webapp_request", unreachable)
    assert _research(tmp_path, website, invoker)["status"] == "held"
    (recorded,) = root.glob("research-*[0-9a-f].json")
    assert json.loads(recorded.read_text())["status"] == "refused_unbilled"
    monkeypatch.setattr(control, "website_webapp_request", settle)
    assert _research(tmp_path, website, invoker)["status"] == "researched"
    assert [row["provider_charge_amount_usd"] for row in website["settle"]] == [0, 0.21]
    assert len(invoker.calls) == len(website["reserve"]) == 2


def _sdk_research_invoker(error, *, answered_turns):
    """The harness's own SDK invoker, whose run answers ``answered_turns`` turns (each a billed response with a
    web search) and then gets ``error`` from the provider on its next turn."""
    import asyncio

    from agents.items import ModelResponse
    from agents.usage import Usage
    from openai.types.responses import ResponseFunctionWebSearch
    from openai.types.responses.response_function_web_search import ActionSearch

    from blueprint_pipeline.task_evaluation_supervisor.agents_sdk import (
        OpenAIAgentsSDKConfig, OpenAIAgentsSDKInvoker)

    context = SimpleNamespace(usage=Usage(requests=answered_turns, input_tokens=9000 * answered_turns,
                                          output_tokens=500 * answered_turns, total_tokens=9500 * answered_turns))

    def run(agent, inputs, *, hooks, **_kwargs):
        async def turns():
            for turn in range(answered_turns):
                await hooks.on_llm_start(context, agent, "", [])
                await hooks.on_llm_end(context, agent, ModelResponse(
                    output=[ResponseFunctionWebSearch(id=f"ws-{turn}", status="completed", type="web_search_call",
                                                      action=ActionSearch(type="search", query="dishwasher spec"))],
                    usage=Usage(requests=1, input_tokens=9000, output_tokens=500, total_tokens=9500),
                    response_id=f"resp-{turn}", request_id=f"req-{turn}"))
            await hooks.on_llm_start(context, agent, "", [])
            raise error
        return asyncio.run(turns())

    return OpenAIAgentsSDKInvoker(OpenAIAgentsSDKConfig(
        model=research.MODEL, max_turns=research.MAX_TURNS, max_output_tokens=research.MAX_OUTPUT_TOKENS,
        max_input_tokens=research.MAX_INPUT_TOKENS, max_tool_output_bytes=research.MAX_TOOL_OUTPUT_BYTES,
        allow_live_invocation=True, tracing_disabled=True, max_inference_cost_usd=research.MAX_COST_USD),
        run_agent=run)


def test_a_refusal_after_a_billed_research_turn_keeps_its_hold(tmp_path, website, monkeypatch):
    # The first turn answered (a billed response and a web search); a later turn is refused for no credit.
    # Nothing tells what the answered turn cost, so the run is never settled at $0: it keeps its hold.
    monkeypatch.setenv("BLUEPRINT_ALLOW_LIVE_AGENTS_SDK_OPERATORS", "true")
    invoker = _sdk_research_invoker(_provider_error(429, **NO_CREDIT), answered_turns=1)
    first = _research(tmp_path, website, invoker)
    assert first["status"] == "held"
    assert first["research"]["reason"] == "website_object_spec_agent_failed:RateLimitError"
    assert website["settle"] == [] and len(website["reserve"]) == 1
    (receipt,) = (tmp_path / "spec" / "dishwasher-1").glob("research-*[0-9a-f].json")
    assert json.loads(receipt.read_text())["status"] == "submitting"
    # The job's next run buys nothing: the held run waits for reconciliation, as any call of unknown cost.
    again = _research(tmp_path, website, invoker)
    assert again["research"]["reason"] == "website_object_spec_agent_requires_reconciliation"
    assert website["settle"] == [] and len(website["reserve"]) == 1


def test_a_refusal_on_the_first_research_turn_is_settled_at_nothing(tmp_path, website, monkeypatch):
    monkeypatch.setenv("BLUEPRINT_ALLOW_LIVE_AGENTS_SDK_OPERATORS", "true")
    invoker = _sdk_research_invoker(_provider_error(429, **NO_CREDIT), answered_turns=0)
    record = _research(tmp_path, website, invoker)
    assert record["research"]["reason"] == "website_object_spec_agent_provider_refused_unbilled:RateLimitError"
    assert [row["provider_charge_amount_usd"] for row in website["settle"]] == [0]
    assert len(website["reserve"]) == 1
