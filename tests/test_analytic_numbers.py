"""Closed-form [A] numbers quoted in the paper. Pure arithmetic: runs in well under a second."""
import math
import pytest
from ecotwin import ecosim as E

GAMMA = 0.5772156649


def test_normalizer_c256():
    c = E.cfun(256)
    assert c == pytest.approx(10.244771, abs=1e-6)
    exact = 2 * sum(1 / j for j in range(1, 256)) - 2 * 255 / 256
    assert exact == pytest.approx(10.248690, abs=1e-6)
    assert abs(exact - c) / exact == pytest.approx(0.0004, abs=1e-4)   # 0.04 % difference


def test_threshold_chain():
    s_th = 0.5925910707547893   # full precision (paper prints 0.592591)
    h_th = -E.cfun(256) * math.log2(s_th)
    assert h_th == pytest.approx(7.733687, abs=2e-6)
    bound = 16 * 50 * h_th
    assert bound == pytest.approx(6186.95, abs=0.01)
    assert math.floor(bound) == 6186                                   # compiled integer threshold
    exact = 2 * sum(1 / j for j in range(1, 256)) - 2 * 255 / 256
    assert 16 * 50 * (-exact * math.log2(s_th)) == pytest.approx(6189.32, abs=0.01)  # the two conventions must not mix


def test_score_and_integer_rule_equivalent():
    """s > s_th  <=>  E[h] < h_th for any path length (monotonic transform)."""
    s_th, c = 0.592591, E.cfun(256)
    h_th = -c * math.log2(s_th)
    for h in (3.0, 7.0, 7.7, 7.7337, 7.7338, 8.0, 10.0):
        assert (2 ** (-h / c) > s_th) == (h < h_th)


def test_hann_window():
    w = E.HANN
    assert len(w) == 256 and w[0] == pytest.approx(0) and w[-1] == pytest.approx(0, abs=1e-12)
    assert w.max() == pytest.approx(1.0, abs=1e-3)
    assert E.HANN_PW == pytest.approx(95.625, abs=0.01)                # sum(w^2) = 3(N-1)/8 + ...


def test_frame_geometry():
    assert E.FS == 200 and E.N == 256
    assert E.DF == pytest.approx(0.78125)
    assert E.TF == pytest.approx(1.28)
    assert 30.0 / E.DF == pytest.approx(38.4)


def test_aliasing_of_bearing_tone():
    for f0, tone in ((40.0, 123.2), (30.0, 92.4)):
        assert 3.08 * f0 == pytest.approx(tone)
    assert 200.0 - 3.08 * 40.0 == pytest.approx(76.8)                  # 123.2 Hz folds to 76.8 Hz


def test_quantisation_formats():
    q = lambda x, f: max(-32768, min(32767, round(x * 2 ** f)))
    assert q(30.0, 8) == 7680 and q(0.0460, 12) == 188
    assert 32767 / 256 == pytest.approx(127.996, abs=1e-3)             # kappa = 141 saturates here
    assert q(141, 8) == 32767


def test_cycle_model_table_iii():
    c = E.sim_cycles()
    assert (c['fft']['cycles'], c['feat']['cycles'], c['if']['cycles']) == (128160, 11520, 4368)
    assert c['total_cycles'] == 144048
    assert c['total_ms'] == pytest.approx(0.6002, abs=1e-4)
    assert c['duty'] * 100 == pytest.approx(0.047, abs=1e-3)
    assert c['if_wcet_us'] == pytest.approx(93.2, abs=0.05)            # conservative forest bound
    assert 640.8 + 57.6 + 93.2 == pytest.approx(791.6)


def test_memory_budget():
    model = 50 * 511 * 8
    assert model == 204_400 and model / 1024 == pytest.approx(199.61, abs=0.005)
    assert model / (4 * 1024 * 1024) == pytest.approx(0.049, abs=0.001)
    buf = 256 * 8 + 512
    assert buf / 1024 == pytest.approx(2.5) and buf / (520 * 1024) == pytest.approx(0.0048, abs=1e-4)


def test_telemetry_and_bus_numbers():
    raw = 200 * 4 * 2 * 3600
    edge = 60 * 140 + 4 * 140
    assert raw == 5_760_000 and edge == 8_960
    assert 1 - edge / raw == pytest.approx(0.99844, abs=1e-5)
    stress = edge + 200_000
    assert stress == 208_960 and 1 - stress / raw == pytest.approx(0.9637, abs=1e-4)
    bits = 156 + 4 * 48
    assert bits == 348 and bits / (400e3 * 5e-3) == pytest.approx(0.174)      # 17.4 % at 400 kHz
    assert bits / (100e3 * 5e-3) == pytest.approx(0.696, abs=1e-3)            # ~70 % at 100 kHz


def test_power_budget():
    locked = 12 * 1.45
    assert locked == pytest.approx(17.4)
    adapter_5v = 1.4 / (12 * 0.80)
    assert adapter_5v == pytest.approx(0.1458, abs=1e-3)
    assert 1.45 + adapter_5v == pytest.approx(1.60, abs=0.01)


def test_background_alarm_rate():
    assert 3600 / E.TF == pytest.approx(2812.5)
    assert 2812.5 * 0.0132 ** 3 == pytest.approx(0.0065, abs=1e-4)


def _ladder_atten_db(f, R=1.6e3, C=2.2e-6):
    """Unbuffered two-stage RC ladder (R1=R2, C1=C2), Vout = node 2, loaded by the next stage exactly as drawn."""
    s = 2j * math.pi * f
    n1 = (1 / R) / (2 / R + s * C - 1 / (R * (1 + s * R * C)))
    return -20 * math.log10(abs(n1 / (1 + s * R * C)))


def test_rc_ladder_attenuation():
    assert _ladder_atten_db(17) == pytest.approx(3.0, abs=0.1)        # -3 dB corner ~ 17 Hz
    assert _ladder_atten_db(40) == pytest.approx(8.5, abs=0.05)
    assert _ladder_atten_db(80) == pytest.approx(15.1, abs=0.05)
    assert _ladder_atten_db(100) == pytest.approx(17.7, abs=0.05)
    assert _ladder_atten_db(100) + 3.7 == pytest.approx(21.4, abs=0.05)  # + 4-read averaging
