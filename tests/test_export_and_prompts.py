import csv
import json

from src.agent.prompts import sparql_prompt_template, zero_shot_sparql_prompt_template
from src.config.run_config import RunConfig
from src.dataset.qald_10 import load_qald_json
from src.evaluation.export import export_gerbil, export_legacy_csv
from src.llm.embeddings import mean_pool
from src.tools.sparql import build_generation_prompt, strip_code_fences

LIST = {"head": {"vars": ["x"]}, "results": {"bindings": [
    {"x": {"type": "uri", "value": "http://www.wikidata.org/entity/Q1"}},
    {"x": {"type": "uri", "value": "http://www.wikidata.org/entity/Q2"}}]}}


def traces():
    return {
        "0": {"id": "0", "question": "Is it?", "language": "en", "status": "ok",
              "final": {"attempt_index": 0, "sparql": "ASK {}", "result": {"head": {}, "boolean": False}},
              "attempts": [{"index": 0, "request": "Is it?"}], "validations": []},
        "1": {"id": "1", "question": "Which?", "language": "en", "status": "ok",
              "final": {"attempt_index": 0, "sparql": "SELECT", "result": LIST},
              "attempts": [{"index": 0, "request": "Which?"}], "validations": []},
        "2": {"id": "2", "question": "None?", "language": "en", "status": "ok", "final": None,
              "attempts": [], "validations": []},
    }


def test_gerbil_export_keeps_false_and_all_bindings(tmp_path):
    data = json.loads(export_gerbil(traces(), tmp_path / "g.json").read_text(encoding="utf-8"))
    qs = {q["id"]: q for q in data["questions"]}
    assert qs["0"]["answers"] == [{"head": {}, "boolean": False}]
    assert len(qs["1"]["answers"][0]["results"]["bindings"]) == 2
    assert qs["2"]["answers"] == []


def test_legacy_csv(tmp_path):
    path = export_legacy_csv(traces(), tmp_path / "l.csv")
    rows = {r["id"]: r for r in csv.DictReader(open(path, encoding="utf-8"))}
    assert rows["0"]["result"] == "false"
    assert rows["1"]["result"].count(", ") == 1


def test_prompts_share_rules_and_do_not_cap_results():
    for template in (sparql_prompt_template, zero_shot_sparql_prompt_template):
        assert "LIMIT 10" not in template
        assert "Do NOT use `SERVICE wikibase:label`" in template


def test_previous_attempts_only_appear_on_retries():
    first = build_generation_prompt("q", "c", "e", "", use_retrieval=True)
    retry = build_generation_prompt("q", "c", "e", "Attempt 1: boom", use_retrieval=False)
    assert "Previous Attempts" not in first and "Attempt 1: boom" in retry


def test_strip_code_fences():
    assert strip_code_fences("```sparql\nSELECT * {}\n```") == "SELECT * {}"


def test_zero_shot_config_disables_all_retrieval():
    cfg = RunConfig(model="m", mode="zero_shot")
    assert not (cfg.use_entity_linking or cfg.use_graph_context or cfg.use_few_shot or cfg.uses_retrieval)
    assert not RunConfig(model="m", use_entity_linking=False).use_graph_context


def test_mean_pool_ignores_padding():
    import torch
    hidden = torch.tensor([[[1.0, 1.0], [3.0, 3.0], [100.0, 100.0]]])
    mask = torch.tensor([[1, 1, 0]])
    assert mean_pool(hidden, mask).tolist() == [[2.0, 2.0]]


def test_qald_loader_skips_missing_translations_instead_of_falling_back():
    zh = load_qald_json("zh")
    en = load_qald_json("en")
    assert len(en) == 394 and len(zh) == 382
    assert all(not q["question"].endswith("(Fallback EN)") for q in zh)
    assert {q["id"] for q in zh} <= {q["id"] for q in en}
