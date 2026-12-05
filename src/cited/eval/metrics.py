from collections.abc import Sequence


def unique_sources(ranked: Sequence[str]) -> list[str]:
    """Source paths in rank order, keeping the first occurrence of each."""
    return list(dict.fromkeys(ranked))


def hit_at_k(ranked: Sequence[str], expected: Sequence[str], k: int) -> bool:
    """Whether any expected source is among the first k distinct sources."""
    return not set(expected).isdisjoint(unique_sources(ranked)[:k])


def reciprocal_rank(ranked: Sequence[str], expected: Sequence[str]) -> float:
    """1 / rank of the first expected source among distinct sources, 0 if absent."""
    for rank, source in enumerate(unique_sources(ranked), start=1):
        if source in expected:
            return 1 / rank
    return 0.0


def mean(values: Sequence[float]) -> float:
    return sum(values) / len(values)
