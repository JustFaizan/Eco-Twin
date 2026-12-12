"""Behavioural checks on the synthetic generator, feature extractor and integer forest (a few seconds)."""
import numpy as np
import pytest
from ecotwin import ecosim as E


def test_feature_vector_of_pure_tone():
    t = np.arange(E.N) / E.FS
    x = 0.05 * np.sin(2 * np.pi * 30.0 * t)[None, :]
    f = E.features(x, np.array([0.8]))[0]
    fp, fc, rms, cf, kurt, irms = f
    assert abs(fp - 30.0) <= E.DF                     # peak line within one bin
    assert abs(fc - 30.0) < 1.0                       # centroid sits on the tone
    assert rms == pytest.approx(0.05 / np.sqrt(2), rel=0.02)
    assert cf == pytest.approx(np.sqrt(2), rel=0.02)  # crest factor of a sine
    assert kurt == pytest.approx(1.5, rel=0.05)       # raw kurtosis of a sine
    assert irms == 0.8


def test_generator_is_seeded_and_classes_differ():
    a = E.synth(np.random.default_rng(1), 'normal', 4, 30.0)[0]
    b = E.synth(np.random.default_rng(1), 'normal', 4, 30.0)[0]
    assert np.array_equal(a, b)
    rms = {c: np.sqrt((E.synth(np.random.default_rng(2), c, 200, 30.0)[0] ** 2).mean()) for c in ('normal', 'unbalance', 'misalign')}
    assert rms['unbalance'] > rms['normal'] and rms['misalign'] > rms['normal']


def test_integer_forest_structure_and_decision():
    rng = np.random.default_rng(0)
    X = np.vstack([E.features(*E.synth(rng, 'normal', 400, f)[:2]) for f in (30.0, 40.0)])
    forest = E.IForest(T=50, psi=256, depth=8, seed=7).fit(X)
    assert len(forest.trees) == 50 and all(len(t[0]) == 511 for t in forest.trees)
    assert forest.trees[0][2].dtype == np.int16                      # leaf values stored as int16 (Q4)
    healthy = E.features(*E.synth(rng, 'normal', 300, 30.0)[:2])
    faulty = E.features(*E.synth(rng, 'unbalance', 300, 30.0)[:2])
    assert forest.score(faulty).mean() > forest.score(healthy).mean()
    s = forest.score(faulty)
    h = forest.sum_path_q4(faulty) / 16 / 50
    assert np.allclose(s, 2.0 ** (-h / E.cfun(256)))                 # Eq. (5) from the integer sums


def test_integer_rule_equals_score_rule():
    rng = np.random.default_rng(3)
    X = np.vstack([E.features(*E.synth(rng, 'normal', 400, f)[:2]) for f in (30.0, 40.0)])
    forest = E.IForest(seed=7).fit(X)
    Y = np.vstack([E.features(*E.synth(rng, c, 150, 40.0)[:2]) for c in ('normal', 'unbalance', 'bearing')])
    s_th = float(np.quantile(forest.score(X), 0.99))
    bound = 16 * 50 * (-E.cfun(256) * np.log2(s_th))
    assert np.array_equal(forest.score(Y) > s_th, forest.sum_path_q4(Y) < bound)   # Eq. (5) <=> Eq. (6)
