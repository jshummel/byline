"""Phase 4 — hybrid scoring over the five channels (SPEC §6.1, PLAN step 5).

``FinalScore = Σ w_c · cos_c / Σ w_c`` over the channels that can score a row
(weighted mean, so scores stay comparable across channel subsets; with all
channels active and weights summing to 1 this is exactly the SPEC §6.1 sum).
Weights live in ``configs/retrieval_weights.json`` (validated on load;
per-writing-type override slot reserved, single default profile for now).

Row reconciliation (store.py entry-17 contract): side channels score their
own rows; a pair channel contributes ONE score to both sides of its pair via
the pair→rows join. A row missing a channel (e.g. a holdout pair has no
cognitive/narrative row) is scored over the remaining channels — the weighted
mean normalizes by the active weights only.

Text-query support: ``byline retrieve`` takes free text, which builds query
vectors for the three side channels — semantic (embeddings via 8081, built by
the caller) and lexical/syntactic (deterministic hashed bags here, same
feature texts as ``style/vectors.py`` so buckets/signs align). The cognitive
and narrative channels are categorical label bags with no text-query shape
yet; query those with vectors via ``RetrievalStore.search`` (Phase 4 demo,
step 6) — the CLI rejects them for text queries.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from byline.retrieval.store import ALL_CHANNELS, RetrievalStore
from byline.style.vectors import DEFAULT_DIM, _bag


class WeightsConfigError(RuntimeError):
    """The weights config is missing, malformed, or has invalid weights."""


class QueryFeatureError(RuntimeError):
    """A query text yields no features for a deterministic channel."""


@dataclass(frozen=True)
class RetrievalWeights:
    """Validated weight profile: channel short name -> non-negative weight."""

    profile: str
    weights: dict[str, float]


@dataclass(frozen=True)
class HybridHit:
    """One ranked result row with its hybrid score and per-channel cosines."""

    pair_id: str
    side: str | None
    score: float
    per_channel: dict[str, float]


def load_weights(path: Path, profile: str = "default") -> RetrievalWeights:
    """Load and validate ``configs/retrieval_weights.json``.

    Shape: ``{"version": int, "profiles": {name: {channel: weight}}, ...}``.
    Validation: profile exists; keys are known channels; weights are finite,
    non-negative numbers; at least one positive weight.
    """
    path = Path(path)
    if not path.exists():
        raise WeightsConfigError(f"no such weights file: {path}")
    try:
        cfg = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise WeightsConfigError(f"{path}: invalid JSON — {e}") from e
    if not isinstance(cfg, dict):
        raise WeightsConfigError(f"{path}: expected a JSON object at top level")
    profiles = cfg.get("profiles")
    if not isinstance(profiles, dict) or not profiles:
        raise WeightsConfigError(f"{path}: missing non-empty 'profiles' object")
    if profile not in profiles:
        known = ", ".join(sorted(profiles))
        raise WeightsConfigError(f"{path}: no profile {profile!r} — available: {known}")
    raw = profiles[profile]
    if not isinstance(raw, dict) or not raw:
        raise WeightsConfigError(f"{path}: profile {profile!r} is not a non-empty object")
    unknown = sorted(set(raw) - set(ALL_CHANNELS))
    if unknown:
        raise WeightsConfigError(
            f"{path}: profile {profile!r} has unknown channel(s) {unknown} — "
            f"valid: {', '.join(ALL_CHANNELS)}"
        )
    weights: dict[str, float] = {}
    for ch, w in raw.items():
        if isinstance(w, bool) or not isinstance(w, (int, float)):
            raise WeightsConfigError(
                f"{path}: profile {profile!r} channel {ch!r} weight {w!r} is not a number"
            )
        w = float(w)
        if not math.isfinite(w):
            raise WeightsConfigError(
                f"{path}: profile {profile!r} channel {ch!r} weight is not finite"
            )
        if w < 0:
            raise WeightsConfigError(
                f"{path}: profile {profile!r} channel {ch!r} weight {w} is negative"
            )
        weights[ch] = w
    if sum(weights.values()) <= 0:
        raise WeightsConfigError(
            f"{path}: profile {profile!r} weights sum to zero — nothing to score"
        )
    return RetrievalWeights(profile=profile, weights=weights)


def _parse_records(text: str) -> list[dict]:
    """spaCy parse of free text (model loaded lazily; sentence records)."""
    from byline.parse.spacy_parse import load_model, parse_document

    return parse_document(text, load_model())


def lexical_query_vector(text: str, dim: int = DEFAULT_DIM) -> np.ndarray:
    """Hashed signature-style bag from free text (L2-normalized).

    Same feature texts as the corpus channel (`sig{n}:{text}`, content-word
    streams per sentence, n=2..3) so buckets and signs align — but query
    counts are >= 1 (a short query rarely repeats an n-gram; the profile's
    count>=2 rule would leave most queries empty).
    """
    from byline.style.lexical import _is_content

    features: list[tuple[str, float]] = []
    for rec in _parse_records(text):
        # Same stream as the corpus signature rule: content surface words ->
        # lowercased lemmas, n-grams within a sentence (n=2..3).
        stream = [t["lemma"].lower() for t in rec["tokens"] if _is_content(t["text"])]
        for n in (2, 3):
            grams: Counter[tuple[str, ...]] = Counter()
            for i in range(len(stream) - n + 1):
                grams[tuple(stream[i : i + n])] += 1
            for gram, count in grams.items():
                features.append((f"sig{n}:{' '.join(gram)}", count))
    if not features:
        raise QueryFeatureError(
            "query has no content-word n-grams (need >= 2 content words in a sentence) "
            "— drop the lexical channel or lengthen the query"
        )
    return _bag(features, dim)


def syntactic_query_vector(text: str, dim: int = DEFAULT_DIM) -> np.ndarray:
    """Hashed POS bigram/trigram bag from free text (L2-normalized).

    Feature texts (`2g:`/`3g:` + space-joined tags, top-20 per n, counts)
    match ``style/syntactic.py`` profile construction exactly.
    """
    bigrams: Counter[tuple[str, ...]] = Counter()
    trigrams: Counter[tuple[str, ...]] = Counter()
    for rec in _parse_records(text):
        tags = [t["tag"] for t in rec["tokens"]]
        bigrams.update(zip(tags, tags[1:], strict=False))
        trigrams.update(tuple(tags[i : i + 3]) for i in range(len(tags) - 2))
    features: list[tuple[str, float]] = []
    for g, c in bigrams.most_common(20):
        features.append((f"2g:{' '.join(g)}", c))
    for g, c in trigrams.most_common(20):
        features.append((f"3g:{' '.join(g)}", c))
    if not features:
        raise QueryFeatureError(
            "query has too few tokens to form POS n-grams — drop the syntactic channel"
        )
    return _bag(features, dim)


def _normalized_query(vec: np.ndarray, channel: str) -> np.ndarray:
    vec = np.asarray(vec, dtype=np.float32).ravel()
    norm = float(np.linalg.norm(vec))
    if norm == 0.0:
        raise ValueError(f"query vector for channel {channel!r} has zero norm — cannot score")
    return vec / norm


def hybrid_rank(
    store: RetrievalStore,
    query_vectors: dict[str, np.ndarray],
    weights: RetrievalWeights,
    k: int | None = None,
    *,
    exclude_rows: set[tuple[str, str | None]] | None = None,
) -> list[HybridHit]:
    """Rank store rows by weighted mean channel cosine (SPEC §6.1).

    ``query_vectors`` maps channel short names to query vectors (raw —
    normalized here). Channels with no vector are inactive; weights for
    inactive channels are ignored. Holdout rows follow the store's
    ``include_holdout``; ``exclude_rows`` (``(pair_id, side)`` tuples) is the
    caller's exclusion policy (e.g. same-pair leakage).
    """
    unknown = sorted(set(query_vectors) - set(ALL_CHANNELS))
    if unknown:
        raise ValueError(f"unknown channel(s) in query_vectors: {unknown}")
    active = [c for c in ALL_CHANNELS if c in query_vectors]
    if not active:
        raise ValueError("no channels to score — query_vectors is empty")

    # Reference row list: side channels all share the (pair_id, side) map;
    # a sideless query (pair channels only) uses the pair channel's rows.
    side_channels = [c for c in active if store.channel(c).kind == "side"]
    if side_channels:
        ref_channel = side_channels[0]
        ref_rows = [(r.pair_id, r.side) for r in store.channel(ref_channel).rows]
        for c in side_channels[1:]:
            other = [(r.pair_id, r.side) for r in store.channel(c).rows]
            if other != ref_rows:
                raise ValueError(
                    f"side channel {c!r} row map differs from {ref_channel!r} — rebuild indices"
                )
    else:
        ref_rows = [(r.pair_id, None) for r in store.channel(active[0]).rows]

    # Per-channel scores keyed by reference row position.
    scores: dict[str, list[float | None]] = {c: [None] * len(ref_rows) for c in active}
    for c in active:
        ch = store.channel(c)
        q = _normalized_query(query_vectors[c], c)
        sims = ch.matrix @ q
        if ch.kind == "side":
            allowed = set(store.candidate_indices(c))
            for i in range(len(ref_rows)):
                if i in allowed and ref_rows[i] == (ch.rows[i].pair_id, ch.rows[i].side):
                    scores[c][i] = float(sims[i])
        else:
            by_pair: dict[str, list[int]] = {}
            for i, (pid, _side) in enumerate(ref_rows):
                by_pair.setdefault(pid, []).append(i)
            for r, row in enumerate(ch.rows):
                if not store.include_holdout and row.pair_id in store.holdout:
                    continue
                if not exclude_rows or (row.pair_id, None) not in exclude_rows:
                    for i in by_pair.get(row.pair_id, ()):
                        scores[c][i] = float(sims[r])

    hits: list[HybridHit] = []
    for i, (pair_id, side) in enumerate(ref_rows):
        if exclude_rows and (pair_id, side) in exclude_rows:
            continue
        scored = {c: scores[c][i] for c in active if scores[c][i] is not None}
        if not scored:
            continue
        wsum = sum(weights.weights[c] for c in scored)
        if wsum <= 0:
            continue
        score = sum(weights.weights[c] * s for c, s in scored.items()) / wsum
        hits.append(HybridHit(pair_id=pair_id, side=side, score=float(score), per_channel=scored))
    hits.sort(key=lambda h: (-h.score, h.pair_id, h.side or ""))
    return hits[:k] if k is not None else hits
