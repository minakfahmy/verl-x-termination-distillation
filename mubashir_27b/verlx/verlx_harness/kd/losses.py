"""Distillation losses on STORED teacher scores (sum reductions, so a trainer can normalise per token across
gradient-accumulation micro-batches).

Pre-registered (report section 5): L = lam * CE(y*) + (1 - lam) * KL(p_T || p_S), lam = 0.5, tau = 1, k = 64.

KL on stored scores, tau = 1 ("buckets"): the outcomes are the teacher's top-k ids, plus the think-close id when
it is not already in the top-k (its teacher probability is stored exactly as p_close), plus one tail bucket
holding the rest of the mass:
    KL_b = sum_{b in buckets} p_T(b) [log p_T(b) - log p_S(b)]
This is exact when the buckets cover the vocabulary, never larger than the full KL (it is the KL of a coarsening;
data-processing inequality), and identical to kdloss.kd_kl_topk whenever </think> is in the top-k. The extra
close bucket keeps the termination probability exact at every position, which matters for D2: at most reasoning
positions </think> has low probability and would otherwise be merged into the tail.

tau != 1: stored log-probs are at tau = 1, so the tempered teacher is only known on the stored ids. The loss is
then the KL between teacher and student renormalised over the top-k (+ close) ids, scaled by tau^2. It is
documented as an approximation and is not the pre-registered setting.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

EPS = 1e-12


def ce_sum(logits, targets, weights):
    """Sum over positions of w_t * CE(targets_t). logits (N, V), targets (N,), weights (N,)."""
    return (F.cross_entropy(logits.float(), targets, reduction="none") * weights).sum()


def kl_buckets_sum(logits, topk_ids, topk_logp, p_close=None, close_id=None, weights=None, tau: float = 1.0):
    """Sum over positions of w_t * KL_b(p_T || p_S) (see module doc). logits (N, V); topk_* (N, k); p_close (N,)."""
    per = kl_buckets(logits, topk_ids, topk_logp, p_close, close_id, tau)
    if weights is not None:
        per = per * weights
    return per.sum()


def kl_buckets(logits, topk_ids, topk_logp, p_close=None, close_id=None, tau: float = 1.0):
    """Per-position KL_b(p_T || p_S), (N,): the quantity kl_buckets_sum adds up (J-T1 v2 C4 uses it directly)."""
    n, k = topk_ids.shape
    ls = F.log_softmax(logits.float() / tau, dim=-1)
    ids, lt = topk_ids.long(), topk_logp.float()
    if close_id is not None and p_close is not None:
        has_close = (ids == close_id).any(-1)
        cid = torch.full((n, 1), int(close_id), dtype=torch.long, device=ids.device)
        lpc = torch.log(p_close.float().clamp_min(EPS))[:, None]
        # positions where close is already in the top-k get a dummy bucket of zero teacher mass
        lt = torch.cat([lt, torch.where(has_close[:, None], torch.zeros_like(lpc), lpc)], dim=1)   # dummy masked by keep
        ids = torch.cat([ids, cid], dim=1)
        keep = torch.cat([torch.ones(n, k, dtype=torch.bool, device=ids.device), ~has_close[:, None]], dim=1)
    else:
        keep = torch.ones_like(ids, dtype=torch.bool)
    lps = ls.gather(-1, ids)
    if tau == 1.0:
        pt = lt.exp() * keep
        head = torch.where(keep, pt * (lt - lps), torch.zeros_like(pt)).sum(-1)
        pt_tail = (1.0 - pt.sum(-1)).clamp_min(0.0)
        ps_tail = (1.0 - (lps.exp() * keep).sum(-1)).clamp_min(EPS)
        tail = torch.where(pt_tail > 0, pt_tail * (torch.log(pt_tail.clamp_min(EPS)) - torch.log(ps_tail)),
                           torch.zeros_like(pt_tail))
        per = head + tail
    else:
        lt_t = torch.where(keep, lt / tau, torch.full_like(lt, -1e9))
        lt_t = lt_t - torch.logsumexp(lt_t, -1, keepdim=True)
        ls_t = torch.where(keep, lps, torch.full_like(lps, -1e9))
        ls_t = ls_t - torch.logsumexp(ls_t, -1, keepdim=True)
        pt = lt_t.exp()
        per = torch.where(keep, pt * (lt_t - ls_t), torch.zeros_like(pt)).sum(-1) * tau ** 2
    return per


def close_bce_sum(logits, p_close_teacher, close_id: int, weights=None):
    """Optional termination term: binary CE between the student's p(</think>) and the teacher's at each
    reasoning position. Off in the pre-registered design (the close bucket already carries it inside the KL);
    available as an ablation."""
    lp = F.log_softmax(logits.float(), -1)[:, close_id]
    ps = lp.exp().clamp(EPS, 1 - 1e-7)
    pt = p_close_teacher.float().clamp(0, 1)
    per = -(pt * torch.log(ps) + (1 - pt) * torch.log1p(-ps))
    if weights is not None:
        per = per * weights
    return per.sum()
