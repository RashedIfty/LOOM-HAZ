"""Tests for the frame sampler in kaggle/bundle/common.py. Run: python tests/test_common.py"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "kaggle" / "bundle"))
from common import FrameSampler  # noqa: E402


def kept(times, fps=10.0, t0=0.0, t1=None):
    s, out = FrameSampler(fps, t0, t1), []
    for t in times:
        if s.done(t):
            break
        if s.keep(t):
            out.append(t)
    return np.array(out)


def test_regular_rates():
    for native, n in ((30.0, 300), (25.0, 250), (20.0, 200), (10.0, 100)):
        k = kept(np.arange(n) / native)
        d = np.diff(k)
        assert len(k) == 100 and np.allclose(d.mean(), 0.1, atol=2e-3) and d.min() > 0.06, (native, len(k), d.min())


def test_window_and_gap():
    k = kept(np.arange(1300) / 30.0, t0=30.0, t1=40.0)
    assert abs(k[0] - 30.0) < 0.02 and abs(k[-1] - 40.0) < 0.06 and len(k) == 101
    t = np.r_[np.arange(0, 1, 1 / 30), np.arange(3, 4, 1 / 30)]     # a 2 s gap
    d = np.diff(kept(t))
    assert d.min() > 0.06, d.min()


if __name__ == "__main__":
    for fn in (test_regular_rates, test_window_and_gap):
        fn()
        print("ok ", fn.__name__)
    print("all 2 tests passed")
