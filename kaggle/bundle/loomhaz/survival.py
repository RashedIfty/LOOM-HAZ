"""Discrete-time survival utilities for LOOM-HAZ.

Time is measured forward from a decision time t. Bin k (k = 1..K) covers ((k-1)*delta, k*delta].
The hazard h_k is P(event in bin k | no event in bins 1..k-1). Models output log(1 - h_k)
("log1m"), which is <= 0 and numerically stable for both tiny and large hazards.

Conventions used throughout:
  * survival   S(k) = prod_{j<=k} (1 - h_j),  S(0) = 1
  * incidence  F(t, h) = 1 - S(ceil(h / delta)): probability of the event within h seconds
  * event bin  e = ceil(u / delta) for time-to-event u in (0, K*delta]
  * censor bin c in {0..K}: the number of leading bins known to be event-free
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

EPS = 1e-12


# --------------------------------------------------------------------------- hazards
def log1m_noisy_or(bg_logits: torch.Tensor, agent_logits: torch.Tensor | None = None,
                   agent_mask: torch.Tensor | None = None) -> torch.Tensor:
    """Agent-decomposed hazard: log(1 - h_k) = logsig(-l0_k) + sum_a m_a * logsig(-l_ak).

    bg_logits (B, K); agent_logits (B, A, K); agent_mask (B, A), 1 for a real agent.
    The total hazard is a noisy-OR of a background hazard and one hazard per agent, the
    discrete-time analogue of summing cause-specific hazards. Computed in fp32.
    """
    out = F.logsigmoid(-bg_logits.float())
    if agent_logits is not None:
        m = agent_mask.float().unsqueeze(-1) if agent_mask is not None else 1.0
        out = out + (m * F.logsigmoid(-agent_logits.float())).sum(1)
    return out


def log1m_from_logits(logits: torch.Tensor) -> torch.Tensor:
    """Plain (non-decomposed) logistic hazard: log(1 - sigmoid(l))."""
    return F.logsigmoid(-logits.float())


def log_hazard(log1m: torch.Tensor) -> torch.Tensor:
    """log h from log(1 - h), accurate when h is tiny (uses expm1)."""
    return torch.log((-torch.expm1(log1m)).clamp_min(EPS))


def log_survival(log1m: torch.Tensor) -> torch.Tensor:
    """log S(k) for k = 0..K, shape (B, K + 1); column 0 is log S(0) = 0."""
    return F.pad(torch.cumsum(log1m, dim=1), (1, 0))


def incidence(log1m: torch.Tensor, horizon_s: float, delta: float) -> torch.Tensor:
    """F(t, h): probability of the event within horizon_s seconds, shape (B,)."""
    k = min(max(int(math.ceil(horizon_s / delta - 1e-9)), 0), log1m.shape[1])
    return 1.0 - torch.exp(log_survival(log1m)[:, k])


def incidence_curve(log1m: torch.Tensor) -> torch.Tensor:
    """F at every bin edge k = 1..K, shape (B, K); non-decreasing in k by construction."""
    return 1.0 - torch.exp(torch.cumsum(log1m, dim=1))


# --------------------------------------------------------------------------- targets
def make_targets(t: np.ndarray, t_event: np.ndarray, t_censor: np.ndarray,
                 delta: float, K: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Survival targets for decision times.

    t        decision times (seconds from clip start), shape (N,)
    t_event  event time per decision (np.inf for clips without an event)
    t_censor end of observation per decision (e.g. clip end, or an alert-based censoring time)
    Decisions with t >= t_event must be removed by the caller (the event has already happened).

    Returns (is_event, event_bin, censor_bin):
      is_event   True if the event falls within the horizon K*delta and before t_censor
      event_bin  1..K for events (0 otherwise)
      censor_bin 0..K for non-events: number of leading bins known to be event-free
    """
    t = np.asarray(t, float)
    u = np.asarray(t_event, float) - t
    c = np.asarray(t_censor, float) - t
    if np.any(u <= 0):
        raise ValueError("decision at or after the event: remove these windows first")
    H = K * delta
    is_event = (u <= H + 1e-9) & (u <= c + 1e-9)
    event_bin = np.where(is_event, np.clip(np.ceil(u / delta - 1e-9), 1, K), 0).astype(np.int64)
    known_free = np.minimum(np.minimum(c, u), H)  # observed event-free span
    censor_bin = np.where(is_event, 0, np.clip(np.floor(known_free / delta + 1e-9), 0, K)).astype(np.int64)
    return is_event, event_bin, censor_bin


# --------------------------------------------------------------------------- losses
def survival_nll(log1m: torch.Tensor, is_event: torch.Tensor, event_bin: torch.Tensor,
                 censor_bin: torch.Tensor, weight: torch.Tensor | None = None) -> torch.Tensor:
    """Right-censored discrete-time negative log-likelihood (mean over the batch).

    event:    -log h_e - sum_{j<e} log(1 - h_j)
    censored: -sum_{j<=c} log(1 - h_j)       (c = 0 contributes nothing)
    """
    K = log1m.shape[1]
    ls = log_survival(log1m)                                   # (B, K+1)
    e = event_bin.long().clamp(1, K)
    lh_e = log_hazard(log1m).gather(1, (e - 1)[:, None]).squeeze(1)
    nll_event = -(lh_e + ls.gather(1, (e - 1)[:, None]).squeeze(1))
    nll_cens = -ls.gather(1, censor_bin.long().clamp(0, K)[:, None]).squeeze(1)
    nll = torch.where(is_event.bool(), nll_event, nll_cens)
    if weight is None:
        return nll.mean()
    return (weight * nll).sum() / weight.sum().clamp_min(EPS)


def balanced_weights(is_event: torch.Tensor) -> torch.Tensor:
    """Weights that give events and censored decisions equal total mass in a batch."""
    ev = is_event.bool()
    n_e, n_c = ev.sum().clamp_min(1), (~ev).sum().clamp_min(1)
    return torch.where(ev, 0.5 / n_e, 0.5 / n_c).float()


def std_consistency(log1m_t: torch.Tensor, log1m_tp: torch.Tensor, j: int) -> torch.Tensor:
    """Survival temporal-difference (S-TD) loss between decisions t and t' = t + j*delta.

    Use only pairs with no event in (t, t']. By the tower property of conditional survival,
    the prediction made at t for surviving bins j+1..j+i given survival to j should equal the
    expectation of the prediction made at t' for bins 1..i:
        prod_{m=j+1}^{j+i} (1 - h_t(m))  ~  S_{t'}(i),  i = 1..K-j   (target has stop-gradient)
    The squared error in probability space is minimised by the conditional expectation.
    No monotone risk is imposed, and the loss applies equally to clips without events.
    """
    K = log1m_t.shape[1]
    if not 1 <= j < K:
        raise ValueError(f"j must be in 1..{K - 1}")
    ls_t = log_survival(log1m_t)                               # (B, K+1)
    pred = torch.exp(ls_t[:, j + 1:] - ls_t[:, j:j + 1])       # i = 1..K-j
    target = torch.exp(torch.cumsum(log1m_tp, dim=1)[:, :K - j]).detach()
    return ((pred - target) ** 2).mean()
