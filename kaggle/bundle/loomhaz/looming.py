"""Looming agent features (contribution C1): depth-free collision kinematics per tracked agent.

For a pinhole camera, an object of physical width W_o at depth Z and lateral position X has
image width w = f W_o / Z and horizontal offset x_c - c_x = f X / Z. Hence
  * size s = sqrt(w h) is proportional to 1/Z, so the expansion rate rho = d log s / dt = -Zdot / Z
    and tau = 1 / rho is the time to contact (Lee, 1976), without knowing Z;
  * the offset in object widths m = (x_c - c_x) / w = X / W_o is depth-free;
  * m* = m + mdot * min(tau, 3) extrapolates the offset to the moment of contact, and
    c = rho+ * exp(-m*^2 / 2) is large for agents that are approaching AND on a collision course.
Camera rotation shifts every point sideways, so the bearing rate is compensated with the ego
yaw proxy. Ego translation is deliberately NOT compensated: expansion caused by the ego car
driving towards an object is real collision risk.

All quantities are causal: values at time t use only observations up to t.
"""

from __future__ import annotations

import numpy as np

# COCO class name -> group: 0 person, 1 two-wheeler, 2 car, 3 large vehicle
CLASS_GROUP = {"person": 0, "bicycle": 1, "motorcycle": 1, "car": 2, "bus": 3, "truck": 3}
COCO_ID_GROUP = {0: 0, 1: 1, 3: 1, 2: 2, 5: 3, 7: 3}
# Median width/height of untruncated boxes per group (defaults; refit on the training data).
DEFAULT_ASPECT = np.array([0.41, 0.75, 1.35, 1.10])

FEATURES = [
    "log_s", "rho", "log_tau", "rho_1s", "log_tau_1s", "m", "m_dot", "m_star", "c", "x_c", "y2", "y2_dot",
    "bearing_rate",
    "w", "h", "conf", "log_age", "gap", "truncated", "interpolated", "slope_ok",
    "cls_person", "cls_two_wheeler", "cls_car", "cls_large",
]
N_FEAT = len(FEATURES)  # 25
EGO_FEATURES = ["yaw_rate", "pitch_rate", "divergence", "luma"]


def causal_slope(t: np.ndarray, y: np.ndarray, win: float = 0.5, min_pts: int = 3,
                 return_lag: bool = False):
    """OLS slope of y on t over the window (t_i - win, t_i]; NaN if fewer than min_pts finite points.

    The OLS slope estimates the derivative at the mean time of the window, which lags t_i by
    `lag` = t_i - mean(t_window); return_lag=True also returns this lag.
    Vectorised with cumulative sums over the window (times are centred for numerical stability).
    """
    t = np.asarray(t, float)
    y = np.asarray(y, float)
    n = len(t)
    if n == 0:
        return (np.zeros(0), np.zeros(0)) if return_lag else np.zeros(0)
    ok = np.isfinite(y)
    tc = t - t[0]
    yv = np.where(ok, y, 0.0)
    w = ok.astype(float)
    c = lambda v: np.concatenate([[0.0], np.cumsum(v)])
    C1, Ct, Cy, Ctt, Cty = c(w), c(w * tc), c(yv), c(w * tc * tc), c(yv * tc)
    lo = np.searchsorted(t, t - win - 1e-9, side="right")
    hi = np.arange(1, n + 1)
    N, St, Sy, Stt, Sty = (C[hi] - C[lo] for C in (C1, Ct, Cy, Ctt, Cty))
    den = N * Stt - St * St
    good = (N >= min_pts) & (den > 1e-12 * np.maximum(N, 1) ** 2)
    with np.errstate(invalid="ignore", divide="ignore"):
        slope = np.where(good, (N * Sty - St * Sy) / np.where(good, den, 1.0), np.nan)
        lag = np.where(good, tc - St / np.maximum(N, 1), 0.0)
    return (slope, lag) if return_lag else slope


def track_features(t, boxes, conf, cls_group, interpolated, img_w: int, img_h: int,
                   yaw_rate=None, win: float = 0.5, aspect: np.ndarray = DEFAULT_ASPECT) -> np.ndarray:
    """Per-frame looming features of ONE track, shape (N, 23).

    t            frame times in seconds, increasing, shape (N,)
    boxes        (N, 4) pixel boxes x1, y1, x2, y2 (rows for gap frames may be interpolated)
    conf         (N,) detection confidence (0 for interpolated rows)
    cls_group    (N,) or scalar class group 0..3
    interpolated (N,) bool, True for rows filled by interpolation
    yaw_rate     (N,) camera yaw proxy in image widths per second at the same times, or None
    """
    t = np.asarray(t, float)
    b = np.asarray(boxes, float)
    n = len(t)
    cls_group = np.broadcast_to(np.asarray(cls_group, int), (n,))
    interpolated = np.asarray(interpolated, bool)
    x1, y1, x2, y2 = b.T
    w, h = np.maximum(x2 - x1, 1.0), np.maximum(y2 - y1, 1.0)
    a = aspect[cls_group]
    trunc_lr = (x1 <= 1.0) | (x2 >= img_w - 1.0)
    trunc_b = y2 >= img_h - 1.0
    w_eff = np.where(trunc_lr, np.maximum(w, h * a), w)      # width cut by a side border
    h_eff = np.where(trunc_b, np.maximum(h, w_eff / a), h)   # height cut by the bottom border
    s = np.sqrt(w_eff * h_eff) / np.sqrt(img_w * img_h)
    log_s = np.log(s)
    xc = (x1 + x2) / 2.0
    m = np.clip((xc - img_w / 2.0) / w_eff, -10, 10)

    rho_raw, lag = causal_slope(t, log_s, win, return_lag=True)
    slope_ok = np.isfinite(rho_raw)
    rho = np.clip(np.nan_to_num(rho_raw, nan=0.0), -3.0, 5.0)
    # 1/rho is the time to contact at the window's mean time; under constant closing speed tau
    # falls at unit rate, so subtract the lag to get the time to contact now.
    tau = np.where(rho > 0.05, 1.0 / np.maximum(rho, 1e-6) - lag, 20.0)
    log_tau = np.log(np.clip(tau, 0.1, 20.0))
    # a longer (1 s) window: less sensitive to box jitter, slower to react
    rho1_raw, lag1 = causal_slope(t, log_s, 2 * win, min_pts=5, return_lag=True)
    rho_1s = np.clip(np.nan_to_num(rho1_raw, nan=0.0), -3.0, 5.0)
    log_tau_1s = np.log(np.clip(np.where(rho_1s > 0.05, 1.0 / np.maximum(rho_1s, 1e-6) - lag1, 20.0), 0.1, 20.0))
    m_dot = np.clip(np.nan_to_num(causal_slope(t, m, win), nan=0.0), -10, 10)
    m_star = np.clip(m + m_dot * np.minimum(tau, 3.0), -10, 10)
    c = np.maximum(rho, 0.0) * np.exp(-0.5 * m_star ** 2)

    y2n = y2 / img_h
    y2_dot = np.nan_to_num(causal_slope(t, y2n, win), nan=0.0)
    xcn = xc / img_w - 0.5
    xc_dot = np.nan_to_num(causal_slope(t, xcn, win), nan=0.0)
    yaw = np.zeros(n) if yaw_rate is None else np.nan_to_num(np.asarray(yaw_rate, float))
    bearing = xc_dot - yaw

    age = np.minimum(t - t[0], 2.0)
    last_real = np.maximum.accumulate(np.where(~interpolated, np.arange(n), -1))
    gap = np.where(last_real >= 0, np.arange(n) - last_real, n) / 5.0
    onehot = np.eye(4)[cls_group]
    feats = np.column_stack([
        log_s, rho, log_tau, rho_1s, log_tau_1s, m, m_dot, m_star, c, xcn, y2n, y2_dot, bearing,
        w_eff / img_w, h_eff / img_h, np.asarray(conf, float), np.log1p(age), gap,
        (trunc_lr | trunc_b).astype(float), interpolated.astype(float), slope_ok.astype(float), onehot,
    ])
    assert feats.shape[1] == N_FEAT
    return feats.astype(np.float32)


def interpolate_gaps(frames: np.ndarray, boxes: np.ndarray, conf: np.ndarray, max_gap: int = 5):
    """Fill gaps of up to max_gap missing frames in one track by linear interpolation.

    frames: increasing integer frame indices of real detections. Returns (frames, boxes, conf,
    interpolated) with gap rows added. Longer gaps stay unfilled: the time-windowed slopes in
    track_features then ignore observations from before the gap, and `gap` grows.
    """
    frames = np.asarray(frames, int)
    boxes = np.asarray(boxes, float)
    conf = np.asarray(conf, float)
    out_f, out_b, out_c, out_i = [frames[0]], [boxes[0]], [conf[0]], [False]
    for k in range(1, len(frames)):
        gap = frames[k] - frames[k - 1] - 1
        if 0 < gap <= max_gap:
            for g in range(1, gap + 1):
                a = g / (gap + 1)
                out_f.append(frames[k - 1] + g)
                out_b.append((1 - a) * boxes[k - 1] + a * boxes[k])
                out_c.append(0.0)
                out_i.append(True)
        out_f.append(frames[k])
        out_b.append(boxes[k])
        out_c.append(conf[k])
        out_i.append(False)
    return np.array(out_f), np.array(out_b), np.array(out_c), np.array(out_i)
