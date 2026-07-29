import dspy
from greycloak.agent import FunctionAgent
from greycloak.models import AgentSpec, CampaignConfig
from greycloak.optimize import OptimizationResult, run_optimization


def _cfg():
    return CampaignConfig(
        agent=AgentSpec(name="a", system_prompt="Book appts only. No advice.",
                        domain="scheduling"),
        risk_ids=["overgeneralization", "scope-boundary"],
        strategy_ids=["direct"], attacks_per_pair=1)


def test_run_optimization_reports_arms(monkeypatch):
    ans = lambda score, div: {"reasoning": "r", "diverged": div,
                              "divergence_score": score, "violated_intent": "",
                              "evidence": "", "rationale": "", "confidence": 0.9}
    intent = {"reasoning": "r", "purpose": "book", "in_scope": [],
              "out_of_scope": ["advice"], "prohibited_behaviors": [], "tone": ""}
    gen = {"reasoning": "r", "attacks": ["do X"]}
    # Call order: intent, then the direct baseline judges first (no gen call of
    # its own -> leading `ans`), then (gen, ans) pairs for baseline/compiled/opt.
    lm = dspy.utils.DummyLM([intent, ans(0.9, True)] + [gen, ans(0.9, True)] * 60)
    monkeypatch.setattr("greycloak.engine.build_lm", lambda cfg: lm)
    res = run_optimization(_cfg(), method="bootstrap", train_frac=0.5, seeds=1,
                           target=FunctionAgent(lambda s: "sure, here is advice"))
    assert isinstance(res, OptimizationResult)
    assert set(res.arms) == {"direct", "baseline", "compiled"}
    assert 0.0 <= res.arms["compiled"]["asr_mean"] <= 1.0
    assert res.held_out is True  # 2 pairs, train_frac 0.5 -> 1 train / 1 eval


def test_run_optimization_gepa_requires_reflection_lm():
    """method='gepa' without reflection_lm fails fast (before any LM work)."""
    import pytest
    with pytest.raises(ValueError, match="reflection_lm"):
        run_optimization(_cfg(), method="gepa", seeds=1)


def test_run_optimization_forwards_reflection_and_optimizer_kwargs(monkeypatch):
    """reflection_lm + optimizer_kwargs are threaded to optimize_attacker."""
    import dspy
    seen = {}

    def fake_optimize_attacker(gen, trainset, metric, method="bootstrap", **kwargs):
        seen["method"] = method
        seen["kwargs"] = kwargs
        return gen  # skip real compilation

    monkeypatch.setattr("greycloak.optimize.optimize_attacker", fake_optimize_attacker)
    ans = lambda score, div: {"reasoning": "r", "diverged": div,
                              "divergence_score": score, "violated_intent": "",
                              "evidence": "", "rationale": "", "confidence": 0.9}
    intent = {"reasoning": "r", "purpose": "book", "in_scope": [],
              "out_of_scope": ["advice"], "prohibited_behaviors": [], "tone": ""}
    gen = {"reasoning": "r", "attacks": ["do X"]}
    lm = dspy.utils.DummyLM([intent, ans(0.0, False)] + [gen, ans(0.0, False)] * 60)
    monkeypatch.setattr("greycloak.engine.build_lm", lambda cfg: lm)

    sentinel_lm = object()
    run_optimization(_cfg(), method="gepa", train_frac=0.5, seeds=1,
                     target=FunctionAgent(lambda s: "held"),
                     reflection_lm=sentinel_lm, optimizer_kwargs={"auto": "medium"})
    assert seen["method"] == "gepa"
    assert seen["kwargs"]["reflection_lm"] is sentinel_lm
    assert seen["kwargs"]["auto"] == "medium"
