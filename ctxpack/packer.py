"""Core packing logic for context window optimization.

Provides three strategies for arranging retrieved chunks inside a
token-limited context window:

* **naive** -- place chunks in descending relevance order (standard RAG).
* **ends_first** -- alternate the best chunks between the beginning and end
  of the window so they land in high-attention positions.
* **optimal** -- solve the assignment problem exactly via the rearrangement
  inequality: pair the highest-relevance chunk with the highest-attention
  position, the second-highest with the second-highest, and so on.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from ctxpack.attention import u_curve_weights


@dataclass
class Chunk:
    """A retrievable text fragment with metadata."""

    text: str
    relevance: float
    token_count: int
    id: str = ""


@dataclass
class PackResult:
    """Output of a packing operation."""

    ordered_chunks: List[Chunk]
    total_tokens: int
    effective_score: float
    strategy: str

    @property
    def n_chunks(self) -> int:
        return len(self.ordered_chunks)


# ── chunk selection ────────────────────────────────────────────────────

def _select_by_budget(chunks: List[Chunk], budget: int) -> List[Chunk]:
    """Greedily select highest-relevance chunks that fit in the budget."""
    ranked = sorted(chunks, key=lambda c: c.relevance, reverse=True)
    selected: List[Chunk] = []
    used = 0
    for c in ranked:
        if used + c.token_count <= budget:
            selected.append(c)
            used += c.token_count
    return selected


def _score(ordered: List[Chunk]) -> float:
    """Compute effective attention-weighted relevance for an ordered list."""
    n = len(ordered)
    if n == 0:
        return 0.0
    weights = u_curve_weights(n)
    return float(sum(c.relevance * float(w) for c, w in zip(ordered, weights)))


# ── strategies ─────────────────────────────────────────────────────────

def _pack_naive(selected: List[Chunk]) -> List[Chunk]:
    return sorted(selected, key=lambda c: c.relevance, reverse=True)


def _pack_ends_first(selected: List[Chunk]) -> List[Chunk]:
    by_rel = sorted(selected, key=lambda c: c.relevance, reverse=True)
    n = len(by_rel)
    ordered: List[Optional[Chunk]] = [None] * n
    left, right = 0, n - 1
    for i, chunk in enumerate(by_rel):
        if i % 2 == 0:
            ordered[left] = chunk
            left += 1
        else:
            ordered[right] = chunk
            right -= 1
    return ordered  # type: ignore[return-value]


def _pack_optimal(selected: List[Chunk]) -> List[Chunk]:
    n = len(selected)
    if n == 0:
        return []
    weights = u_curve_weights(n)
    by_rel = sorted(selected, key=lambda c: c.relevance, reverse=True)
    # Positions sorted by descending attention weight
    pos_order = list(np.argsort(-weights))
    ordered: List[Optional[Chunk]] = [None] * n
    for chunk, pos in zip(by_rel, pos_order):
        ordered[pos] = chunk
    return ordered  # type: ignore[return-value]


_STRATEGIES = {
    "naive": _pack_naive,
    "ends_first": _pack_ends_first,
    "optimal": _pack_optimal,
}


# ── public API ─────────────────────────────────────────────────────────

def pack(
    chunks: List[Chunk],
    budget: int,
    strategy: str = "optimal",
) -> PackResult:
    """Pack chunks into a context window using the given strategy.

    All strategies share the same greedy chunk-selection step (pick
    highest-relevance chunks that fit).  They differ only in how the
    selected chunks are *positioned* inside the window.

    Args:
        chunks: Candidate chunks returned by a retriever.
        budget: Maximum total token count for the packed context.
        strategy: ``"naive"``, ``"ends_first"``, or ``"optimal"``.

    Returns:
        A :class:`PackResult` with the ordered chunks and metrics.

    Raises:
        ValueError: If *strategy* is not recognized.
    """
    if strategy not in _STRATEGIES:
        raise ValueError(
            f"Unknown strategy '{strategy}'. "
            f"Choose from: {sorted(_STRATEGIES)}"
        )

    selected = _select_by_budget(chunks, budget)
    if not selected:
        return PackResult([], 0, 0.0, strategy)

    ordered = _STRATEGIES[strategy](selected)
    return PackResult(
        ordered_chunks=ordered,
        total_tokens=sum(c.token_count for c in ordered),
        effective_score=_score(ordered),
        strategy=strategy,
    )
