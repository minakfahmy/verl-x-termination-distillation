"""Distillation losses for the T3 / T4 arms (docs/SDGEN_KD_DESIGN.md). Prototype, CPU-tested only.

    L = lam * CE(y*, p_S) + (1 - lam) * tau^2 * mean_t KL( p_T^tau(. | x, c, y<t) || p_S^tau(. | x, y<t) )

p_S: the student (frozen NF4 base + LoRA adapter). p_T: the teacher. Logits are aligned on the RESPONSE positions,
because teacher and student may see different prompts (c = privileged context, teacher only).

Gradient (per position, with respect to student logits z, at temperature tau):
    d/dz [ tau^2 * KL(softmax(zt/tau) || softmax(z/tau)) ] = tau * (softmax(z/tau) - softmax(zt/tau))
so the KL term contributes no gradient wherever the student distribution already equals the teacher's. With a
same-weights teacher and no privileged context, that holds everywhere at initialisation (LoRA B = 0): the term is
then only an anchor to the base model. A learning signal needs c to change the teacher's distribution, or a
different (stronger) teacher. The expected initial KL is exactly the information that c adds, so
`kl_signal_report` measures it before any training is approved.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def kd_kl(student_logits, teacher_logits, mask, tau: float = 1.0, chunk: int = 64):
    """tau^2 * mean over masked positions of KL(p_T^tau || p_S^tau). Logits (B, T, V); mask (B, T) bool.
    Positions are processed in chunks so the (positions x vocabulary) float32 tensors stay bounded (a
    248,320-token vocabulary is about 1 MiB per position)."""
    if student_logits.shape != teacher_logits.shape:
        raise ValueError("student and teacher logits must be aligned to the same response positions")
    s = student_logits[mask]
    t = teacher_logits[mask].detach()
    n = s.shape[0]
    if n == 0:
        return student_logits.sum() * 0.0
    total = s.new_zeros((), dtype=torch.float32)
    for i in range(0, n, chunk):
        ls = F.log_softmax(s[i:i + chunk].float() / tau, dim=-1)
        lt = F.log_softmax(t[i:i + chunk].float() / tau, dim=-1)
        total = total + (lt.exp() * (lt - ls)).sum()
    return (tau ** 2) * total / n


def ce(student_logits, targets, mask):
    """Token cross-entropy on verified targets at masked positions (logits already shifted to predict targets)."""
    return F.cross_entropy(student_logits[mask].float(), targets[mask])


def distill_loss(student_logits, targets, mask, teacher_logits=None, lam: float = 0.5, tau: float = 1.0,
                 chunk: int = 64) -> dict:
    """lam * CE + (1 - lam) * KD. lam = 1 is the hard-target arm (T2); lam < 1 with a teacher is T3 / T4-logit."""
    out = {"ce": ce(student_logits, targets, mask)}
    if teacher_logits is None or lam >= 1.0:
        out["kd"] = out["ce"] * 0.0
        out["loss"] = out["ce"]
    else:
        out["kd"] = kd_kl(student_logits, teacher_logits, mask, tau=tau, chunk=chunk)
        out["loss"] = lam * out["ce"] + (1.0 - lam) * out["kd"]
    return out


@torch.no_grad()
def kl_signal_report(student_logits, teacher_logits, mask, close_id=None, tau: float = 1.0) -> dict:
    """What the teacher would transfer, measured at initialisation: per-position KL, its mass, and the
    teacher-vs-student probability of the think-close token (the termination decision)."""
    s = F.log_softmax(student_logits[mask].float() / tau, -1)
    t = F.log_softmax(teacher_logits[mask].float() / tau, -1)
    kl = (t.exp() * (t - s)).sum(-1)
    rep = {"positions": int(kl.numel()), "kl_mean": float(kl.mean()) if kl.numel() else 0.0,
           "kl_p95": float(kl.quantile(0.95)) if kl.numel() else 0.0,
           "share_positions_kl_gt_0p01": float((kl > 0.01).float().mean()) if kl.numel() else 0.0}
    if close_id is not None and kl.numel():
        rep["p_close_teacher_max"] = float(t[:, close_id].exp().max())
        rep["p_close_student_max"] = float(s[:, close_id].exp().max())
    return rep


def teacher_topk(teacher_logits, k: int = 64):
    """What the scoring job stores per position: top-k token ids and teacher log-probabilities (tau = 1)."""
    lp = F.log_softmax(teacher_logits.float(), dim=-1)
    v, i = lp.topk(k, dim=-1)
    return i, v


def kd_kl_topk(student_logits, topk_ids, topk_logp, mask, chunk: int = 64):
    """KL(p_T || p_S) at tau = 1 from stored top-k teacher log-probs plus one tail bucket:
        sum_{v in topk} p_T(v) [log p_T(v) - log p_S(v)] + p_T(tail) [log p_T(tail) - log p_S(tail)]
    where tail = every token outside the teacher's top-k. Exact when the teacher's top-k holds all of its mass;
    otherwise the tail is compared as one outcome (a coarsening of the full KL, never larger than it)."""
    s = student_logits[mask]
    ids, lpt = topk_ids[mask], topk_logp[mask].float()
    n = s.shape[0]
    if n == 0:
        return student_logits.sum() * 0.0
    total = s.new_zeros((), dtype=torch.float32)
    for a in range(0, n, chunk):
        ls = F.log_softmax(s[a:a + chunk].float(), dim=-1)
        lps = ls.gather(-1, ids[a:a + chunk])
        lt = lpt[a:a + chunk]
        pt = lt.exp()
        head = (pt * (lt - lps)).sum()
        pt_tail = (1.0 - pt.sum(-1)).clamp_min(0.0)
        ps_tail = (1.0 - lps.exp().sum(-1)).clamp_min(1e-12)
        tail = torch.where(pt_tail > 0, pt_tail * (torch.log(pt_tail.clamp_min(1e-12)) - torch.log(ps_tail)),
                           torch.zeros_like(pt_tail)).sum()
        total = total + head + tail
    return total / n
