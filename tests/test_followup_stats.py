import itertools

import numpy as np
import pytest

from evaluation import followup_stats as fs
from evaluation.stats import holm_adjust


def test_sign_patterns_cover_all_vectors_once():
    pats = fs.sign_patterns(4)
    assert pats.shape == (16, 4)
    assert len({tuple(r) for r in pats}) == 16
    assert (pats[0] == 1).all()


@pytest.mark.parametrize("direction", ["greater", "less"])
def test_sign_flip_matches_brute_force(direction):
    rng = np.random.default_rng(1)
    y = rng.normal(0.3, 1.0, size=8)
    obs = y.mean()
    hits = 0
    for e in itertools.product([1, -1], repeat=8):
        m = float(np.dot(e, y)) / 8
        hits += (m >= obs - 1e-12) if direction == "greater" else (m <= obs + 1e-12)
    assert fs.sign_flip_p(y, direction) == hits / 256


def test_sign_flip_resolution_k16():
    y = np.full(16, 0.01)
    assert fs.sign_flip_p(y, "greater") == 1 / 65_536
    assert fs.sign_flip_p(-y, "less") == 1 / 65_536
    assert fs.sign_flip_p(y, "less") == 1.0


def test_holm_matches_existing_implementation():
    p = [0.001, 0.04, 0.03, 0.2, 0.0001, 0.5, 0.01, 0.02, 0.003, 0.9]
    assert np.allclose(fs.holm(p), holm_adjust(p))


def test_checkpoint_values():
    a = np.array([[2.0, 4.0], [1.0, 1.0]])
    b = np.array([[1.0, 1.0], [2.0, 2.0]])
    assert np.allclose(fs.checkpoint_values(a, b, "delta"), [2.0, -1.0])
    assert np.allclose(fs.checkpoint_values(a, b, "rho"), [2.0, -0.5])
    assert np.allclose(fs.checkpoint_values(a, b, "logratio"), [np.log(2) / 2 + np.log(4) / 2, np.log(0.5)])


def test_bootstrap_is_deterministic_and_centred():
    rng = np.random.default_rng(2)
    b = rng.uniform(0.9, 0.95, size=(16, 20))
    a = b + 0.02 + rng.normal(0, 0.002, size=(16, 20))
    d1 = fs.hierarchical_bootstrap(a, b, "delta", n_boot=500)
    d2 = fs.hierarchical_bootstrap(a, b, "delta", n_boot=500)
    assert np.array_equal(d1, d2)
    assert abs(d1.mean() - 0.02) < 0.002


def test_pass_rule_and_noninferiority_boundary():
    rng = np.random.default_rng(3)
    b = rng.uniform(1.0, 2.0, size=(16, 20))
    better = b * 0.7  # p99 30 % lower: rho = -0.3 < +0.10 -> NI passes
    worse = b * 1.3   # rho = +0.3 -> NI fails
    r_ok = fs.run_test("ni_ok", better, b, "rho", "less", 0.10, n_boot=300)
    r_bad = fs.run_test("ni_bad", worse, b, "rho", "less", 0.10, n_boot=300)
    fs.apply_holm_and_pass_rule([r_ok, r_bad])
    assert r_ok.passed and r_ok.p_holm == pytest.approx(2 / 65_536)
    assert not r_bad.passed
    assert r_ok.n_favourable == 16


def test_harm_flag_requires_margin_and_ci():
    rng = np.random.default_rng(4)
    b = rng.uniform(0.0, 0.01, size=(16, 20))
    harmful = b + 0.01 + rng.normal(0, 0.001, size=(16, 20))
    small = b + 0.001 + rng.normal(0, 0.001, size=(16, 20))
    assert fs.harm_flag(harmful, b, 0.005, relative=False, n_boot=300)["flag"]
    assert not fs.harm_flag(small, b, 0.005, relative=False, n_boot=300)["flag"]
