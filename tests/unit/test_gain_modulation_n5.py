"""Н5: state gating and turn-kind experts change nothing without experience."""

from __future__ import annotations

from types import MappingProxyType

from debilgi.language.arbitration import (
    DEFAULT_WEIGHTS,
    ArbitrationProfile,
    expert_act,
    expert_profile,
    gain,
)


def test_zero_modulation_is_the_old_profile():
    profile = ArbitrationProfile.baseline(1)
    same = expert_profile(profile, "question")
    assert dict(same.weights) == dict(profile.weights)
    assert expert_act(same.profile_id) == "question"
    assert expert_act(profile.profile_id) is None
    assert expert_profile(profile, None) is profile
    assert gain(profile.weights, "specificity", {"state_interest": 0.7}) == 0.0


def test_expert_offset_is_trusted_by_its_observations():
    weights = dict(DEFAULT_WEIGHTS)
    weights["act:question:specificity"] = 0.4
    weights["act:question:#observations"] = 20.0
    profile = ArbitrationProfile.baseline(1)
    profile = ArbitrationProfile(profile.profile_id, 1, MappingProxyType(weights),
                                 profile.source_biases)
    question = expert_profile(profile, "question")
    assert question.weights["specificity"] == DEFAULT_WEIGHTS["specificity"] + 0.2
    other = expert_profile(profile, "greeting")
    assert other.weights["specificity"] == DEFAULT_WEIGHTS["specificity"]


def test_gain_reads_state_entries():
    weights = {"gain:specificity:state_interest": 0.5, "gain:specificity:emotion_arousal": -1.0}
    assert gain(weights, "specificity", {"state_interest": 0.4, "emotion_arousal": 0.1}) == (
        0.5 * 0.4 - 1.0 * 0.1)
