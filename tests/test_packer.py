"""Tests for ctxpack core logic."""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from ctxpack.packer import Chunk, pack, _select_by_budget
from ctxpack.attention import u_curve_weights


def test_u_curve_symmetry():
    w = u_curve_weights(11)
    assert abs(w[0] - w[-1]) < 1e-10
    assert w[5] < w[0]
    assert abs(w[5] - 0.4) < 0.01


def test_u_curve_edges():
    assert len(u_curve_weights(0)) == 0
    assert u_curve_weights(1)[0] == 1.0
    w2 = u_curve_weights(2)
    assert abs(w2[0] - 1.0) < 1e-10
    assert abs(w2[1] - 1.0) < 1e-10


def test_budget_selection():
    chunks = [
        Chunk("a", 0.9, 50),
        Chunk("b", 0.5, 50),
        Chunk("c", 0.3, 50),
    ]
    sel = _select_by_budget(chunks, 100)
    assert len(sel) == 2
    texts = {c.text for c in sel}
    assert texts == {"a", "b"}


def test_optimal_geq_naive():
    rng = np.random.default_rng(42)
    chunks = [
        Chunk(f"c{i}", float(rng.uniform(0.1, 0.95)), int(rng.integers(40, 100)))
        for i in range(20)
    ]
    naive = pack(chunks, budget=500, strategy="naive")
    optimal = pack(chunks, budget=500, strategy="optimal")
    assert optimal.effective_score >= naive.effective_score - 1e-12


def test_strategies_select_same_chunks():
    chunks = [Chunk(f"c{i}", float(i) / 10, 30) for i in range(10)]
    results = {s: pack(chunks, 200, s) for s in ["naive", "ends_first", "optimal"]}
    baseline = {c.text for c in results["naive"].ordered_chunks}
    for name in ("ends_first", "optimal"):
        assert {c.text for c in results[name].ordered_chunks} == baseline


def test_empty():
    r = pack([], 100, "naive")
    assert r.n_chunks == 0 and r.effective_score == 0.0


def test_budget_zero():
    chunks = [Chunk("a", 0.9, 50)]
    r = pack(chunks, 0, "naive")
    assert r.n_chunks == 0


def test_unknown_strategy():
    try:
        pack([], 100, "unknown")
        assert False, "Should have raised ValueError"
    except ValueError:
        pass


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"  PASS  {name}")
    print("\nAll tests passed.")
