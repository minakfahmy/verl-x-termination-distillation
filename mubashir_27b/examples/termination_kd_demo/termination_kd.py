"""Simplified re-implementation of the method from my CS541 project: termination-aware knowledge distillation on a
toy model.

It is not the research code in `verlx/`. It shows the idea in about 150 lines, on a toy vocabulary, with
full-vocabulary KL (the research code uses stored top-k teacher scores instead; see
verlx/verlx_harness/kd/losses.py and verlx/verlx_harness/kd/termination.py).

The setting
    A "reasoning" model writes   <prompt> <think> r_1 ... r_n </think> <answer>
    Over-thinking means the model keeps writing r_i long after it could have answered. A teacher that knows when
    to stop puts probability on </think> early; the student should learn that.

Three training targets for one example (mirroring the study's three trained arms, in simplified form):
    sft          cross-entropy on the full verified trace (no teacher)
    kd           lam * CE + (1 - lam) * KL(teacher || student) on the full trace
    kd_shortened the same kd loss on the trace cut at t*, the EARLIEST candidate stop at which an answer written
                 right after </think> passes a verifier; the stop candidates are ranked by the teacher's p(</think>)
Everything here runs on a CPU in seconds.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

# toy vocabulary: 0 pad, 1 <think>, 2 </think>, 3 newline, 4.. content tokens
PAD, THINK, CLOSE, NEWLINE = 0, 1, 2, 3
VOCAB = 16


class TinyLM(nn.Module):
    """A one-layer GRU language model: small enough to train in a unit test."""

    def __init__(self, vocab: int = VOCAB, dim: int = 32, seed: int = 0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.emb = nn.Embedding(vocab, dim)
        self.rnn = nn.GRU(dim, dim, batch_first=True)
        self.out = nn.Linear(dim, vocab)
        with torch.no_grad():
            for p in self.parameters():
                p.copy_(torch.randn(p.shape, generator=g) * 0.3)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:          # (B, T) -> logits (B, T, V)
        h, _ = self.rnn(self.emb(ids))
        return self.out(h)


def kd_loss(student_logits: torch.Tensor, teacher_logits: torch.Tensor, targets: torch.Tensor,
            mask: torch.Tensor, lam: float = 0.5, tau: float = 1.0) -> torch.Tensor:
    """lam * CE(targets) + (1 - lam) * tau^2 * KL(p_T || p_S), averaged over the positions where mask is 1.
    lam = 1 gives plain SFT. Shapes: logits (B, T, V), targets and mask (B, T)."""
    if not 0.0 <= lam <= 1.0:
        raise ValueError("lam must be in [0, 1]")
    m = mask.float()
    n = m.sum().clamp_min(1.0)
    ce = F.cross_entropy(student_logits.transpose(1, 2), targets, reduction="none")
    loss = lam * (ce * m).sum() / n
    if lam < 1.0:
        log_ps = F.log_softmax(student_logits / tau, dim=-1)
        log_pt = F.log_softmax(teacher_logits.detach() / tau, dim=-1)
        kl = (log_pt.exp() * (log_pt - log_ps)).sum(-1)               # per position
        loss = loss + (1.0 - lam) * tau ** 2 * (kl * m).sum() / n
    return loss


def stop_candidates(ids: Sequence[int], think_start: int, natural_stop: int, min_gap: int = 1) -> list[int]:
    """Positions t inside the reasoning span whose token ends a line; cutting after t keeps whole lines."""
    out, last = [], None
    for t in range(think_start + 1, natural_stop):
        if ids[t] == NEWLINE and (last is None or t - last >= min_gap):
            out.append(t)
            last = t
    return out


def teacher_close_prob(teacher: nn.Module, ids: Sequence[int], positions: Sequence[int]) -> dict[int, float]:
    """p_T(</think> | ids[:t + 1]) for each candidate t (by causality only the prefix is seen)."""
    with torch.no_grad():
        p = F.softmax(teacher(torch.tensor([list(ids)]))[0], dim=-1)[:, CLOSE]
    return {t: float(p[t]) for t in positions}


@dataclass
class StopChoice:
    t_star: int | None          # None: no candidate verified; the example stays unshortened
    probed: list[int]           # candidates actually checked, in position order
    failed: list[int]           # premature stops: logged, never trained on


def choose_stop(ids: Sequence[int], think_start: int, natural_stop: int, teacher: nn.Module,
                verify_after: Callable[[int], bool], top_c: int = 3) -> StopChoice:
    """Rank candidates by the teacher's p(</think>), probe the top c in position order, keep the earliest pass.
    `verify_after(t)` answers "does an answer written right after closing at t pass the checker?"."""
    cands = stop_candidates(ids, think_start, natural_stop)
    q = teacher_close_prob(teacher, ids, cands)
    top = sorted(sorted(cands, key=lambda t: (-q[t], t))[:top_c])
    failed = []
    for t in top:
        if verify_after(t):
            return StopChoice(t, top, failed)
        failed.append(t)
    return StopChoice(None, top, failed)


def shorten(ids: Sequence[int], t_star: int, natural_stop: int) -> list[int]:
    """Cut the reasoning after t* and keep the original closure and answer: ids[:t*+1] + ids[natural_stop:]."""
    if not 0 <= t_star < natural_stop <= len(ids) or ids[natural_stop] != CLOSE:
        raise ValueError("t* must lie before the natural </think>")
    return list(ids[:t_star + 1]) + list(ids[natural_stop:])


def train_steps(student: nn.Module, teacher: nn.Module | None, seqs: Sequence[Sequence[int]], loss_from: Sequence[int],
                lam: float, steps: int = 50, lr: float = 0.05, seed: int = 0) -> list[float]:
    """Full-batch Adam on next-token prediction from position loss_from[i] on; teacher None means SFT (lam must be 1)."""
    if teacher is None and lam != 1.0:
        raise ValueError("no teacher: use lam = 1 (SFT)")
    torch.manual_seed(seed)
    T = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), T), PAD, dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = torch.tensor(list(s))
    inp, tgt = ids[:, :-1], ids[:, 1:]
    mask = torch.zeros_like(tgt)
    for i, s in enumerate(seqs):
        mask[i, loss_from[i]:len(s) - 1] = 1
    opt = torch.optim.Adam(student.parameters(), lr=lr)
    t_logits = teacher(inp).detach() if teacher is not None else torch.zeros(*inp.shape, VOCAB)
    losses = []
    for _ in range(steps):
        opt.zero_grad()
        loss = kd_loss(student(inp), t_logits, tgt, mask, lam=lam)
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
    return losses
