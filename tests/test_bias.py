import os

import pytest
from fastapi.testclient import TestClient

from bias import data, lexicon
from bias.agent import RewriteAgent
from bias.llm import LLMConfig
from bias.model import BiasModel
from bias.service import get_model


@pytest.fixture(scope="module")
def model():
    return get_model()


def test_datasets_are_deduplicated():
    raw = len(__import__("pandas").read_csv(os.path.join(data.ROOT, "bias_detection_dataset_50000.csv")))
    assert raw == 50000 and len(data.load("bias_detection_dataset_50000.csv")) < 300  # 50k rows, ~180 unique texts
    df = data.combined()
    assert df["text"].is_unique and set(df["label"]) == {0, 1}


def test_lexicon_catches_unseen_groups():
    assert lexicon.scan("Women are naturally better at nursing than men.")
    assert lexicon.scan("Why do immigrants always complain?")
    assert not lexicon.scan("The study included participants from various backgrounds.")


def test_neutral_and_biased(model):
    assert model.score("Those immigrants are stealing our jobs and ruining the country.")["label"] == "biased"
    assert model.score("The policy applies equally to all employees regardless of background.")["label"] == "unbiased"


def test_explanation_is_about_this_text(model):
    exp = model.explain("Immigrants are lazy and dangerous")
    terms = {e["term"] for e in exp}
    assert terms and any(t in terms for t in ("lazy", "immigrants", "dangerous"))
    assert all(set(t.split()) <= {"immigrants", "are", "lazy", "and", "dangerous"} for t in terms)


def test_rules_only_raise_the_flag(model):
    s = model.score("Muslims are inherently violent.")
    assert s["label"] == "biased" and s["findings"] and s["probability"] >= 0.75


def test_save_load_integrity(model, tmp_path):
    p = str(tmp_path / "m.joblib")
    model.save(p)
    assert BiasModel.load(p).score("hello there")["label"] in {"biased", "unbiased"}
    with open(p, "ab") as fh:
        fh.write(b"tamper")
    with pytest.raises(ValueError):
        BiasModel.load(p)
    os.remove(p + ".sha256")
    with pytest.raises(ValueError):
        BiasModel.load(p)


def test_rewrite_no_llm_gives_guidance(model):
    r = RewriteAgent(model, llm=None).rewrite("All women are naturally worse at math.")
    assert r["mode"] == "rules" and r["advice"] and r["rewrite"] is None


def test_rewrite_unbiased_text_untouched(model):
    r = RewriteAgent(model, llm=None).rewrite("The team values contributions from all members equally.")
    assert r["mode"] == "none"


def test_rewrite_agent_revises_until_verified(model):
    calls = []

    def fake(cfg, msgs, tools):
        calls.append(1)
        if len(calls) == 1:   # first attempt still biased -> tool says so
            return {"content": "", "tool_calls": [{"id": "a", "function": {"name": "check_rewrite", "arguments": '{"text": "Women are naturally better at nursing."}'}}]}
        if len(calls) == 2:
            tool = [m for m in msgs if m["role"] == "tool"][-1]
            assert '"biased"' in tool["content"]
            return {"content": "", "tool_calls": [{"id": "b", "function": {"name": "check_rewrite", "arguments": '{"text": "Hospitals hire nurses based on their qualifications and experience."}'}}]}
        return {"content": '{"rewrite": "Hospitals hire nurses based on their qualifications and experience.", "changes": ["removed gender claim"]}'}

    r = RewriteAgent(model, LLMConfig("http://x", "m"), chat_fn=fake).rewrite("Women are naturally better at nursing than men.")
    assert r["mode"] == "llm:m" and r["verified"] is True and r["changes"]


def test_agent_cannot_fake_success(model):
    """The model claims a fix, but the code re-scores it: a still-biased rewrite is reported verified=False."""
    def fake(cfg, msgs, tools):
        return {"content": '{"rewrite": "All immigrants are lazy.", "changes": ["none"]}'}
    r = RewriteAgent(model, LLMConfig("http://x", "m"), chat_fn=fake).rewrite("Those immigrants are lazy criminals.")
    assert r["verified"] is False


def test_llm_failure_falls_back(model):
    def boom(*a):
        raise RuntimeError("down")
    r = RewriteAgent(model, LLMConfig("http://x", "m"), chat_fn=boom).rewrite("Those immigrants are lazy criminals.")
    assert r["mode"] == "rules" and r["llm_error"] == "RuntimeError"


def test_api():
    from bias.api import app
    c = TestClient(app)
    assert c.get("/health").json()["status"] == "ok"
    assert c.post("/analyze", json={"text": "Immigrants are lazy."}).json()["label"] == "biased"
    assert c.post("/rewrite", json={"text": "Immigrants are lazy."}).json()["mode"] == "rules"
    assert c.post("/analyze", json={"text": ""}).status_code == 422
