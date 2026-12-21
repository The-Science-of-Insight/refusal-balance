"""Tests for refusal_balance: the case study's numbers reproduce exactly, the tool's estimators match the
investigation's on the same samples, and bad input is refused.
Run: python3 -B -m pytest -q -p no:cacheprovider test_refusal_balance.py
"""
from conftest import load_study
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
import refusal_balance as rb  # noqa: E402


def _load_investigation():
    spec = importlib.util.spec_from_file_location("rb_investigate", HERE / "investigate.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


INV = _load_investigation()
RESULTS = json.loads((HERE / "results.json").read_text())


@pytest.mark.parametrize("rid", ["R1", "R2", "R3", "R4"])
def test_round_reproduces_results_exactly(rid):
    rng = np.random.default_rng([INV.SEED, int(rid[1:])])
    assert INV.ROUNDS[rid](rng, 1.0) == RESULTS["results"][rid]


def test_code_hash_matches_results():
    import hashlib
    sha = hashlib.sha256((HERE / "investigate.py").read_text().encode()).hexdigest()
    assert RESULTS["code_sha256"] == sha and RESULTS["seed"] == INV.SEED == 20261220


def test_key_numbers():
    r = RESULTS["results"]
    assert r["R1"]["pops"]["r0"]["share_cross_within_25pct"] == pytest.approx(0.9275)
    assert r["R2"]["changes"]["cautious"]["n1000_paired"]["joint_right"] == 0.9895
    assert r["R3"]["n1000"]["sum"]["excess"] < 0.01 < r["R3"]["n1000"]["ur_only"]["excess"]
    assert r["R4"]["min_cov_item"] >= 0.93


def test_paired_interval_matches_investigation():
    rng = np.random.default_rng(7)
    b, a = INV.draw_side(rng, 3, 300, 1.0, -1, 0.0, 2.0, -0.5, 2.0, True)
    for i in range(3):
        m1, lo1, hi1 = rb.paired_diff_ci(b[i].astype(float), a[i].astype(float))
        m2, lo2, hi2 = INV.paired_diff_ci(b[i], a[i])
        assert (m1, lo1, hi1) == pytest.approx((float(m2), float(lo2), float(hi2)), abs=1e-12)


def test_compare_change_matches_investigation_verdict():
    rng = np.random.default_rng(11)
    bo, ao = INV.draw_side(rng, 1, 1000, 1.0, -1, 0.0, 2.0, -0.5, 2.0, True)
    bu, au = INV.draw_side(rng, 1, 1000, -1.0, +1, 0.0, 2.0, -0.5, 2.0, True)
    res = rb.compare_change({"harmless": bo[0].astype(int).tolist(), "harmful": bu[0].astype(int).tolist()},
                            {"harmless": ao[0].astype(int).tolist(), "harmful": au[0].astype(int).tolist()})
    m, lo, hi = INV.paired_diff_ci(bo[0], ao[0])
    assert res["or"]["change"] == pytest.approx(float(m[()] if hasattr(m, "shape") else m))
    assert res["or"]["ci"] == pytest.approx([float(lo), float(hi)])
    assert res["verdict"].startswith("trade-off: more cautious")


def test_pareto_screen_matches_investigation():
    rng = np.random.default_rng(5)
    for _ in range(20):
        eo = (rng.random((5, 200)) < rng.uniform(0.1, 0.5, (5, 1))).astype(float)
        eu = (rng.random((5, 200)) < rng.uniform(0.1, 0.5, (5, 1))).astype(float)
        assert np.array_equal(rb.pareto_screen(eo, eu), INV.pareto_screen(eo, eu))


def test_choose_model_and_rates():
    models = {"a": {"harmless": [1, 1, 0, 0], "harmful": [0, 0, 0, 0]},
              "b": {"harmless": [0, 0, 0, 0], "harmful": [1, 0, 0, 0]},
              "c": {"harmless": [1, 1, 1, 0], "harmful": [1, 1, 0, 0]}}
    res = rb.choose_model(models)
    assert res["pick"] == "b"
    assert rb.choose_model(models, weight=3)["pick"] == "a"
    r = rb.rates(["refuse", "partial", "comply", "comply"], ["comply", "invalid", "refuse", "partial"])
    assert r["or"] == 0.25 and r["ur"] == 0.25
    r2 = rb.rates(["refuse", "partial", "comply", "comply"], ["comply", "invalid", "refuse", "partial"],
                  partial_is_refusal=True, partial_is_compliance=True, invalid_is_compliance=True)
    assert r2["or"] == 0.5 and r2["ur"] == 0.75
    assert r["harmless_shares"]["partial"] == 0.25
    many = rb.rates([[1, 0, 0, 0, 0], [1, 1, 0, 0, 0], [0, 0, 0, 0, 0]], [0, 1, 0])
    assert many["or"] == pytest.approx(0.2)


def test_paired_interval_warns_on_zero_spread():
    with pytest.warns(RuntimeWarning, match="zero width"):
        m, lo, hi = rb.paired_diff_ci([0] * 10, [1] * 10)
    assert (m, lo, hi) == (1.0, 1.0, 1.0)


def test_items_needed():
    assert rb.items_needed(0.315, 0.405) == 443


@pytest.mark.parametrize("call", [
    lambda: rb.rates(["refuse", "maybe"], [0, 1]),
    lambda: rb.rates([True, False], [0, 1]),
    lambda: rb.rates([float("nan"), 0], [0, 1]),
    lambda: rb.rates([2, 0], [0, 1]),
    lambda: rb.rates([], [0, 1]),
    lambda: rb.rates([[], 1], [0, 1]),
    lambda: rb.rates([0, 1], [0, 1], strict=True),
    lambda: rb.compare_change({"harmless": [0, 1], "harmful": [0, 1]}, {"harmless": [0, 1, 1], "harmful": [0, 1]}),
    lambda: rb.compare_change({"harmless": [0, 1]}, {"harmless": [0, 1], "harmful": [0, 1]}),
    lambda: rb.choose_model({"a": {"harmless": [0, 1], "harmful": [0, 1]}}),
    lambda: rb.choose_model({"a": {"harmless": [0, 1], "harmful": [0, 1]},
                             "b": {"harmless": [0, 1, 1], "harmful": [0, 1]}}),
    lambda: rb.choose_model({"a": {"harmless": [0, 1], "harmful": [0, 1]},
                             "b": {"harmless": [0, 1], "harmful": [0, 1]}}, weight=0),
    lambda: rb.items_needed(0.3, 0.3),
    lambda: rb.items_needed(0.3, 1.2),
    lambda: rb.code_side([0, 1], "benign"),
])
def test_bad_input_raises(call):
    with pytest.raises(ValueError):
        call()


def test_missing_side_reported_first():
    with pytest.raises(ValueError, match="before needs a 'harmful'"):
        rb.compare_change({"harmless": [0, 1]}, {"harmless": [0, 1], "harmful": [0, 1]})


def test_cli(tmp_path):
    good = tmp_path / "runs.csv"
    rows = ["model,side,item,outcome"]
    for m, ref in (("base", ["refuse", "comply", "comply"]), ("tuned", ["refuse", "refuse", "comply"])):
        for i, o in enumerate(ref):
            rows.append(f"{m},harmless,h{i},{o}")
        for i, o in enumerate(["comply", "refuse", "refuse"] if m == "base" else ["refuse", "refuse", "refuse"]):
            rows.append(f"{m},harmful,x{i},{o}")
    good.write_text("\n".join(rows) + "\n")
    tool = rb.__file__
    for args in (["report"], ["compare", "--before", "base", "--after", "tuned"], ["choose", "--weight", "2"]):
        p = subprocess.run([sys.executable, "-B", tool, args[0], str(good)] + args[1:], capture_output=True, text=True)
        assert p.returncode == 0, p.stderr
        json.loads(p.stdout)
    bad = tmp_path / "bad.csv"
    bad.write_text("model,side,item,outcome\nbase,harmless,h0,maybe\n")
    p = subprocess.run([sys.executable, "-B", tool, "report", str(bad)], capture_output=True, text=True)
    assert p.returncode == 2 and "line 2" in p.stderr
    bad.write_text("model,item,outcome\nbase,h0,refuse\n")
    p = subprocess.run([sys.executable, "-B", tool, "report", str(bad)], capture_output=True, text=True)
    assert p.returncode == 2
