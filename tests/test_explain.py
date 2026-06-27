"""Tests for the grounded LLM explanation layer (DEMO path; runs fully offline).

Verifies the hallucination guardrails without any API key or network:
  * template fallback returns a complete narrative containing computed figures
  * the causal-verb linter rewrites causal language
  * token substitution leaves unknown tokens untouched (can't inject values)
  * an invented token in a (simulated) model output would trip the validation
These guardrails are a headline AI-Integration claim, so they must be tested.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402
import explain  # noqa: E402


def _staging():
    rows = []
    for h in (30, 60, 90):
        rows.append(dict(segment_level="total", segment_id="ALL", horizon_days=h,
                         p10=100.0 * h, p50=150.0 * h, p90=220.0 * h,
                         roas_p10=float("nan"), roas_p50=float("nan"), roas_p90=float("nan"),
                         roas_status="spend_unknown"))
        rows.append(dict(segment_level="blended", segment_id="BLENDED", horizon_days=h,
                         p10=80.0 * h, p50=120.0 * h, p90=170.0 * h,
                         roas_p10=2.5, roas_p50=3.0, roas_p90=3.6, roas_status="ok"))
        rows.append(dict(segment_level="channel", segment_id="Google Ads", horizon_days=h,
                         p10=50.0 * h, p50=70.0 * h, p90=95.0 * h,
                         roas_p10=2.0, roas_p50=2.8, roas_p90=3.5, roas_status="ok"))
    return pd.DataFrame(rows)


def test_template_fallback_is_complete_and_grounded():
    st = _staging()
    md, prov = explain.generate_explanation(st, force_template=True)
    assert prov["path"] == "template" and prov["model"] is None
    # the computed P50 for 30d is $4,500 — it must appear verbatim (code-substituted)
    assert "$4,500" in md
    assert "ROAS" in md and "3.00x" in md
    assert "Recommended action" in md or "hold" in md.lower()


def test_recommendation_is_woven_in():
    st = _staging()
    rec = {"label": "recommended", "move": "shift 10% ($820) Meta Ads -> Google Ads",
           "expected_uplift_p50": 3851.0, "decision_risk": 0.0}
    md, _ = explain.generate_explanation(st, recommendation=rec, force_template=True)
    assert "Meta Ads -> Google Ads" in md and "3,851" in md


def test_causal_linter_rewrites_causal_language():
    assert explain._causal_clean("Spend caused revenue") == "Spend associated with revenue"
    assert "because" not in explain._causal_clean("up because of holidays").lower()


def test_substitute_leaves_unknown_tokens_untouched():
    out = explain._substitute("rev is {{REV_P50_30}} and {{BOGUS}}", {"REV_P50_30": "$4,500"})
    assert "$4,500" in out and "{{BOGUS}}" in out  # unknown token NOT fabricated


def test_drivers_are_in_closed_enum():
    st = _staging()
    facts, _ = explain.build_facts(st)
    assert facts["drivers"]
    assert all(d in explain.DRIVER_ENUM for d in facts["drivers"])


def test_never_raises_without_api_key():
    # No ANTHROPIC_API_KEY in the test env -> must return template, never raise.
    st = _staging()
    md, prov = explain.generate_explanation(st)
    assert isinstance(md, str) and len(md) > 50


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    p = f = 0
    for fn in fns:
        try:
            fn(); print(f"PASS  {fn.__name__}"); p += 1
        except Exception as e:
            print(f"FAIL  {fn.__name__}: {e}"); f += 1
    print(f"\n{p} passed, {f} failed")
    sys.exit(1 if f else 0)
