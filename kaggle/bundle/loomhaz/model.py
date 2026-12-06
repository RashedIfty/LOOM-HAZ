"""LOOM-HAZ fusion network: video tokens + looming agent tokens + ego token -> discrete-time hazard.

Inputs per decision (one sliding window ending at the decision time):
  video   (B, Nv, Dv)   cached pooled backbone tokens (or tokens from a partially tuned backbone)
  agents  (B, A, T, Fa) looming features of up to A agents over the last T frames
  amask   (B, A, T)     1 where the agent is observed at that frame
  ego     (B, T, Fe)    ego-motion proxies and luminance
Output: log(1 - h_k), shape (B, K), plus per-agent hazard logits for attribution.

Variants (for ablations) are switched by constructor flags:
  use_video, use_agents, use_ego  - drop an input stream
  decomposed                      - noisy-OR of background + per-agent hazards (C2) vs pooled head
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .looming import EGO_FEATURES, N_FEAT
from .survival import log1m_from_logits, log1m_noisy_or


class Block(nn.Module):
    """Pre-norm block: self-attention over query tokens, cross-attention to video, MLP."""

    def __init__(self, d: int, heads: int, cross: bool, p: float = 0.1):
        super().__init__()
        self.n1 = nn.LayerNorm(d)
        self.sa = nn.MultiheadAttention(d, heads, dropout=p, batch_first=True)
        self.cross = cross
        if cross:
            self.n2 = nn.LayerNorm(d)
            self.ca = nn.MultiheadAttention(d, heads, dropout=p, batch_first=True)
        self.n3 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(p), nn.Linear(4 * d, d))
        self.drop = nn.Dropout(p)

    def forward(self, q, q_pad, mem=None):
        h = self.n1(q)
        q = q + self.drop(self.sa(h, h, h, key_padding_mask=q_pad, need_weights=False)[0])
        if self.cross and mem is not None:
            h = self.n2(q)
            q = q + self.drop(self.ca(h, mem, mem, need_weights=False)[0])
        return q + self.drop(self.mlp(self.n3(q)))


class SeqEncoder(nn.Module):
    """Per-frame MLP followed by a GRU; returns the state at the last observed frame."""

    def __init__(self, f_in: int, d: int):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(f_in + 1, 128), nn.GELU(), nn.Linear(128, d))
        self.gru = nn.GRU(d, d, batch_first=True)

    def forward(self, x, mask):
        # x (N, T, F), mask (N, T). Unobserved frames are zeroed and flagged.
        m = mask.float().unsqueeze(-1)
        h = self.mlp(torch.cat([x * m, m], dim=-1))
        out, _ = self.gru(h)
        idx = (mask.long() * torch.arange(1, mask.shape[1] + 1, device=mask.device)).argmax(1)
        return out[torch.arange(len(out), device=out.device), idx]


class LoomHaz(nn.Module):
    def __init__(self, dv: int, fa: int = N_FEAT, fe: int = len(EGO_FEATURES), n_video: int = 48, K: int = 15,
                 d: int = 256, heads: int = 4, depth: int = 3, p: float = 0.1,
                 use_video: bool = True, use_agents: bool = True, use_ego: bool = True,
                 decomposed: bool = True, agent_bias: float = -7.0,
                 mem_dim: int = 0, roi_dim: int = 0, extra_kv: dict | None = None, extra_pos: bool = False):
        """mem_dim  > 0: a memory stream of past window embeddings (GRU -> one query token)          (M4)
        roi_dim  > 0: per-agent backbone features pooled inside the agent's box, added to agent tokens (M1)
        extra_kv     : {name: dim} extra token sets (foveated crop, imagined future) joined to the video
                       tokens that the queries cross-attend to                                      (M2, M3)"""
        super().__init__()
        self.K, self.use_video, self.use_agents, self.use_ego = K, use_video, use_agents, use_ego
        self.decomposed = decomposed and use_agents
        if use_video:
            self.vproj = nn.Sequential(nn.LayerNorm(dv), nn.Linear(dv, d))
            self.vpos = nn.Parameter(torch.zeros(1, n_video, d))
        if use_agents:
            self.agent_enc = SeqEncoder(fa, d)
            self.agent_type = nn.Parameter(torch.zeros(1, 1, d))
        if use_ego:
            self.ego_enc = SeqEncoder(fe, d)
            self.ego_type = nn.Parameter(torch.zeros(1, 1, d))
        self.risk = nn.Parameter(torch.zeros(1, 1, d))
        self.mem_dim, self.roi_dim = mem_dim, roi_dim
        if mem_dim:
            self.mem_proj = nn.Sequential(nn.LayerNorm(mem_dim), nn.Linear(mem_dim, d))
            self.mem_gru = nn.GRU(d, d, batch_first=True)
            self.mem_type = nn.Parameter(torch.zeros(1, 1, d))
        if roi_dim and use_agents:
            self.roi_proj = nn.Sequential(nn.LayerNorm(roi_dim), nn.Linear(roi_dim, d))
        self.extra_kv = nn.ModuleDict({k: nn.Sequential(nn.LayerNorm(v), nn.Linear(v, d)) for k, v in (extra_kv or {}).items()})
        self.extra_type = nn.ParameterDict({k: nn.Parameter(torch.zeros(1, 1, d)) for k in (extra_kv or {})})
        # learned positions per extra stream (token order = fixed spatio-temporal layout of that stream)
        self.extra_pos = nn.ParameterDict({k: nn.Parameter(torch.zeros(1, 512, d)) for k in (extra_kv or {})}) \
            if extra_pos else None
        self.blocks = nn.ModuleList(Block(d, heads, cross=use_video or bool(extra_kv), p=p) for _ in range(depth))
        self.norm = nn.LayerNorm(d)
        self.bg_head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, K))
        if self.decomposed:
            self.agent_head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, K))
            nn.init.constant_(self.agent_head[-1].bias, agent_bias)
        for prm in (self.risk,):
            nn.init.normal_(prm, std=0.02)

    def encode(self, video=None, agents=None, amask=None, ego=None, emask=None,
               memory=None, mmask=None, roi=None, extra=None):
        """Run the fusion blocks. Returns (q tokens after the final norm, padding mask, number of agents).
        q[:, 0] is the [RISK] token; the last n_agents tokens are the agents."""
        B = next(x for x in (video, agents, ego, *((extra or {}).values())) if x is not None).shape[0]
        toks, pads = [self.risk.expand(B, -1, -1)], [torch.zeros(B, 1, dtype=torch.bool, device=self.risk.device)]
        if self.mem_dim and memory is not None:
            # memory: (B, L, Dm) oldest -> newest; missing steps (mmask False) are zeroed
            hm = self.mem_proj(memory) * mmask.unsqueeze(-1).float()
            out, _ = self.mem_gru(hm)
            toks.append(out[:, -1:] + self.mem_type)
            pads.append(torch.zeros(B, 1, dtype=torch.bool, device=hm.device))
        if self.use_ego:
            if emask is None:
                emask = torch.ones(ego.shape[:2], dtype=torch.bool, device=ego.device)
            toks.append(self.ego_enc(ego, emask).unsqueeze(1) + self.ego_type)
            pads.append(torch.zeros(B, 1, dtype=torch.bool, device=ego.device))
        n_agents = 0
        if self.use_agents:
            _, A, T, Fa = agents.shape
            present = amask.any(-1)                                     # (B, A)
            enc = self.agent_enc(agents.reshape(B * A, T, Fa), amask.reshape(B * A, T) | ~present.reshape(-1, 1))
            at = enc.view(B, A, -1) + self.agent_type
            if self.roi_dim and roi is not None:          # object-centric backbone features of each agent
                at = at + self.roi_proj(roi) * present.unsqueeze(-1).float()
            toks.append(at)
            pads.append(~present)
            n_agents = A
        q = torch.cat(toks, 1)
        q_pad = torch.cat(pads, 1)
        mem = self.vproj(video) + self.vpos[:, :video.shape[1]] if self.use_video else None
        for k, proj in self.extra_kv.items():                # extra token sets join the cross-attention memory
            if extra is not None and k in extra:
                xk = proj(extra[k]) + self.extra_type[k]
                if self.extra_pos is not None:
                    xk = xk + self.extra_pos[k][:, :xk.shape[1]]
                mem = xk if mem is None else torch.cat([mem, xk], 1)
        for blk in self.blocks:
            q = blk(q, q_pad, mem)
        return self.norm(q), q_pad, n_agents

    def forward(self, video=None, agents=None, amask=None, ego=None, emask=None, **kw):
        q, q_pad, n_agents = self.encode(video, agents, amask, ego, emask, **kw)
        self.last_q0 = q[:, 0]                       # fused [RISK] feature (used by domain-adaptation losses)
        bg = self.bg_head(q[:, 0])
        if self.decomposed and n_agents > 0:
            ag = self.agent_head(q[:, -n_agents:])                      # (B, A, K)
            present = ~q_pad[:, -n_agents:]
            return log1m_noisy_or(bg, ag, present), ag
        return log1m_from_logits(bg), None
