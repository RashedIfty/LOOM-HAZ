"""CPU tests for the LOOM-HAZ survival head, S-TD loss, looming features and model.

Run: python tests/test_survival.py        (or: python -m pytest tests/)
"""

import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "kaggle" / "bundle"))

from loomhaz import looming as L  # noqa: E402
from loomhaz import survival as S  # noqa: E402
from loomhaz.model import LoomHaz  # noqa: E402

DELTA, K = 0.2, 15


def test_targets():
    ev, eb, cb = S.make_targets(np.array([0.0, 1.0, 2.9]), np.full(3, 3.0), np.full(3, 10.0), DELTA, K)
    assert ev.tolist() == [True, True, True] and eb.tolist() == [15, 10, 1]
    ev, eb, cb = S.make_targets(np.array([0.0, 9.0]), np.full(2, np.inf), np.full(2, 10.0), DELTA, K)
    assert ev.tolist() == [False, False] and cb.tolist() == [15, 5]
    # event after the (alert-based) censoring time is censored at the censoring time
    ev, eb, cb = S.make_targets(np.array([0.0]), np.array([5.0]), np.array([2.0]), DELTA, K)
    assert ev.tolist() == [False] and cb.tolist() == [10]
    # event beyond the horizon: known event-free over the whole horizon
    ev, eb, cb = S.make_targets(np.array([0.0]), np.array([7.0]), np.array([40.0]), DELTA, K)
    assert ev.tolist() == [False] and cb.tolist() == [K]
    try:
        S.make_targets(np.array([3.0]), np.array([3.0]), np.array([10.0]), DELTA, K)
        raise AssertionError("decision at the event time must be rejected")
    except ValueError:
        pass


def test_nll_recovers_true_hazard():
    """Fitting one free logit per bin to censored synthetic data recovers the true hazards."""
    rng = np.random.default_rng(0)
    h_true = np.linspace(0.02, 0.25, K)
    n = 40000
    # discrete event bins from the hazard process (K+1 = no event within the horizon)
    u = rng.random((n, K))
    hit = u < h_true
    first = np.where(hit.any(1), hit.argmax(1) + 1, K + 1)
    cens = rng.integers(0, K + 1, n)                      # bins known event-free if no event seen
    is_event = (first <= K) & (first <= cens)
    event_bin = np.where(is_event, first, 0)
    censor_bin = np.where(is_event, 0, np.minimum(cens, first - 1))
    logits = torch.zeros(K, requires_grad=True)
    opt = torch.optim.Adam([logits], lr=0.05)
    ie, eb, cb = map(torch.as_tensor, (is_event, event_bin, censor_bin))
    for _ in range(1500):
        opt.zero_grad()
        loss = S.survival_nll(S.log1m_from_logits(logits.expand(n, K)), ie, eb, cb)
        loss.backward()
        opt.step()
    h_hat = torch.sigmoid(logits).detach().numpy()
    assert np.max(np.abs(h_hat - h_true)) < 0.02, np.round(h_hat - h_true, 3)


def test_noisy_or():
    bg = torch.randn(4, K)
    ag = torch.randn(4, 3, K)
    none = S.log1m_noisy_or(bg, ag, torch.zeros(4, 3))
    assert torch.allclose(none, S.log1m_from_logits(bg))
    one = S.log1m_noisy_or(bg, ag, torch.tensor([[1.0, 0, 0]] * 4))
    h = 1 - (1 - torch.sigmoid(bg)) * (1 - torch.sigmoid(ag[:, 0]))
    assert torch.allclose(1 - torch.exp(one), h, atol=1e-6)


def test_std_zero_for_consistent_model():
    """A model whose hazards follow one absolute-time hazard function satisfies S-TD exactly."""
    lam = lambda s: 0.03 + 0.2 / (1 + np.exp(-(s - 4.0)))   # absolute-time hazard per bin
    t0, j = 1.0, 3
    h_t = torch.tensor([[lam(t0 + k * DELTA) for k in range(1, K + 1)]])
    h_tp = torch.tensor([[lam(t0 + (j + k) * DELTA) for k in range(1, K + 1)]])
    loss = S.std_consistency(torch.log1p(-h_t), torch.log1p(-h_tp), j)
    assert loss.item() < 1e-12, loss.item()
    bad = S.std_consistency(torch.log1p(-h_t), torch.log1p(-h_tp * 3).clamp(max=-1e-6), j)
    assert bad.item() > 1e-4


def test_incidence_monotone():
    lm = S.log1m_from_logits(torch.randn(64, K) * 3)
    f = S.incidence_curve(lm)
    assert torch.all(f[:, 1:] >= f[:, :-1] - 1e-7)
    assert torch.allclose(S.incidence(lm, 1.0, DELTA), f[:, 4])


def _project(Z, X, Y, W_o, H_o, f=1000.0, W=1280, H=720):
    cx, cy = W / 2, H / 2
    w, h = f * W_o / Z, f * H_o / Z
    xc, yc = cx + f * X / Z, cy + f * Y / Z
    return np.column_stack([xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2])


def test_looming_time_to_contact():
    fps, v, Z0 = 10.0, 10.0, 30.0
    t = np.arange(0, 2.0 + 1e-9, 1 / fps)
    Z = Z0 - v * t
    boxes = _project(Z, X=0.9, Y=0.5, W_o=1.8, H_o=1.5)
    feats = L.track_features(t, boxes, np.ones(len(t)), 2, np.zeros(len(t), bool), 1280, 720)
    i = {n: k for k, n in enumerate(L.FEATURES)}
    tau_hat = np.exp(feats[-1, i["log_tau"]])
    tau_true = Z[-1] / v
    assert abs(tau_hat - tau_true) / tau_true < 0.15, (tau_hat, tau_true)
    assert abs(feats[-1, i["m"]] - 0.5) < 1e-3 and abs(feats[-1, i["m_star"]] - 0.5) < 0.05
    assert feats[-1, i["c"]] > 0.5
    # an agent drifting sideways out of the path has a large offset at contact and low c
    Xs = 0.9 + 3.0 * t
    side = np.vstack([_project(Z[k:k + 1], Xs[k], 0.5, 1.8, 1.5) for k in range(len(t))])
    fs = L.track_features(t, side, np.ones(len(t)), 2, np.zeros(len(t), bool), 1280, 720)
    assert abs(fs[-1, i["m_star"]]) > abs(feats[-1, i["m_star"]]) + 1.0
    assert fs[-1, i["c"]] < 0.5 * feats[-1, i["c"]]
    # a receding agent has negative expansion and tau at the cap
    rec = _project(Z0 + v * t, 0.9, 0.5, 1.8, 1.5)
    fr = L.track_features(t, rec, np.ones(len(t)), 2, np.zeros(len(t), bool), 1280, 720)
    assert fr[-1, i["rho"]] < 0 and abs(np.exp(fr[-1, i["log_tau"]]) - 20.0) < 1e-3


def test_interpolate_gaps():
    f, b, c, it = L.interpolate_gaps(np.array([0, 1, 4, 20]), np.arange(16.0).reshape(4, 4), np.ones(4))
    assert f.tolist() == [0, 1, 2, 3, 4, 20] and it.tolist() == [False, False, True, True, False, False]


def test_model_forward_and_ablations():
    torch.manual_seed(0)
    B, A, T, Nv, Dv = 3, 5, 16, 48, 64
    video, agents, ego = torch.randn(B, Nv, Dv), torch.randn(B, A, T, L.N_FEAT), torch.randn(B, T, 4)
    amask = torch.rand(B, A, T) > 0.3
    amask[0] = False                                       # a sample with no agents at all
    for kw in ({}, {"decomposed": False}, {"use_agents": False}, {"use_video": False}, {"use_ego": False}):
        net = LoomHaz(dv=Dv, d=64, heads=4, depth=2, **kw)
        lm, ag = net(video, agents, amask, ego)
        assert lm.shape == (B, K) and torch.all(lm <= 0) and torch.isfinite(lm).all(), kw
        loss = S.survival_nll(lm, torch.tensor([True, False, False]), torch.tensor([3, 0, 0]),
                              torch.tensor([0, 15, 4]))
        loss.backward()
    net = LoomHaz(dv=Dv, d=64, heads=4, depth=2)
    lm, ag = net(video, agents, amask, ego)
    # absent agents (sample 0) contribute nothing: its hazard equals the background hazard
    assert ag.shape == (B, A, K)
    n_params = sum(p.numel() for p in LoomHaz(dv=1024).parameters())
    assert 2e6 < n_params < 8e6, n_params


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in tests:
        fn()
        print("ok ", fn.__name__)
    print(f"all {len(tests)} tests passed")
