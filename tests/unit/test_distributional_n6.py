"""Н6: own count-based word vectors, the soft topic overlap and the flag."""

from __future__ import annotations

import pytest

from debilgi.language import distributional
from debilgi.language.distributional import Embeddings, build, soft_overlap

CORPUS = [
    "я пью кофе утром", "люблю пить чай утром", "кофе горячий и вкусный",
    "чай горячий и вкусный", "моя собака любит гулять", "моя кошка любит спать",
    "собака гуляет в парке", "кошка спит на диване", "кофе с молоком", "чай с молоком",
] * 4


def test_build_is_deterministic_and_unit_length():
    first, second = build(CORPUS, rank=8, min_count=2), build(CORPUS, rank=8, min_count=2)
    assert first.vocabulary == second.vocabulary
    assert (first.vectors == second.vectors).all()
    norms = (first.vectors ** 2).sum(axis=1)
    assert all(abs(n - 1) < 1e-4 or n == 0 for n in norms)
    assert first.cosine("кофе", "чай") > first.cosine("кофе", "собака")


def test_save_load_roundtrip(tmp_path):
    embeddings = build(CORPUS, rank=8, min_count=2)
    path = tmp_path / "guild_5.npz"
    embeddings.save(path)
    loaded = Embeddings.load(path)
    assert loaded.vocabulary == embeddings.vocabulary
    assert loaded.neighbors("кофе", 3) == embeddings.neighbors("кофе", 3)


def test_soft_overlap_without_vectors_is_exact():
    assert soft_overlap({"кофе"}, {"чай"}, None) == 0.0
    assert soft_overlap({"кофе", "утро"}, {"кофе"}, None) == 0.5


def test_soft_overlap_counts_similar_words():
    embeddings = build(CORPUS, rank=8, min_count=2)
    assert soft_overlap({"кофе"}, {"чай"}, embeddings) >= distributional.SOFT_MATCH or (
        embeddings.cosine("кофе", "чай") < distributional.SOFT_MATCH)
    assert soft_overlap({"кофе"}, {"кофе"}, embeddings) == 1.0


def test_for_guild_needs_the_flag_and_the_artifact(tmp_path, monkeypatch):
    monkeypatch.setenv(distributional.ENV_DIR, str(tmp_path))
    build(CORPUS, rank=8, min_count=2).save(distributional.artifact_path(7))
    monkeypatch.setenv(distributional.ENV_FLAG, "0")
    assert distributional.for_guild(7) is None
    monkeypatch.setenv(distributional.ENV_FLAG, "1")
    assert distributional.for_guild(7) is not None
    assert distributional.for_guild(8) is None


def test_similarity_ranks_but_never_admits(monkeypatch):
    from debilgi.language.arbitration import (
        ArbitrationProfile,
        ResponseArbitrator,
        ResponseCandidate,
    )

    embeddings = build(CORPUS, rank=8, min_count=2)
    candidate = ResponseCandidate.create(
        event_id="e", source="dialogue_rule", renderer="r", text="Чай горячий.",
        speech_act="statement", source_confidence=0.8)

    def decide():
        return ResponseArbitrator(minimum_score=0.0).decide(
            event_id="e", prompt="Кофе горячий?", focus_concepts=("кофе",),
            candidates=(candidate,), recent_replies=(), profile=ArbitrationProfile.baseline(3))

    monkeypatch.setattr(distributional, "for_guild", lambda guild: None)
    before = decide().scores[0]
    monkeypatch.setattr(distributional, "for_guild", lambda guild: embeddings)
    after = decide().scores[0]
    assert after.admission_score == pytest.approx(before.admission_score, abs=1e-12)
    if embeddings.cosine("кофе", "чай") >= distributional.SOFT_MATCH:
        assert after.total > before.total
    assert after.features == before.features
