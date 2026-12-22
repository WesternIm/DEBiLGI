from debilgi.language.causal_reasoning import (
    CausalCue,
    extract_causal_observations,
)

CUES = (
    CausalCue("потому что", "marker", "causes", "effect_before_cause", 0.94),
    CausalCue("поэтому", "marker", "causes", "cause_before_effect", 0.94),
    CausalCue("если", "marker", "enables", "condition_then_effect", 0.86),
    CausalCue("потом", "marker", "precedes", "cause_before_effect", 0.74),
    CausalCue("вызывать", "predicate", "causes", "subject_then_object", 0.90),
)


def test_because_orients_reason_toward_effect() -> None:
    observations = extract_causal_observations(
        "Свет погас, потому что лампа перегорела.",
        CUES,
    )

    assert len(observations) == 1
    assert observations[0].cause.terms == ("лампа", "перегореть")
    assert observations[0].effect.terms == ("свет", "погаснуть")
    assert observations[0].relation == "causes"


def test_therefore_and_condition_preserve_different_modal_strength() -> None:
    consequence = extract_causal_observations(
        "Лампа перегорела, поэтому свет погас.", CUES
    )[0]
    condition = extract_causal_observations(
        "Если лампа перегорит, то свет погаснет.", CUES
    )[0]

    assert consequence.relation == "causes"
    assert condition.relation == "enables"
    assert consequence.cause.predicate_lemma == condition.cause.predicate_lemma


def test_leading_because_marker_keeps_cause_before_effect() -> None:
    cues = (
        *CUES,
        CausalCue("поскольку", "marker", "causes", "effect_before_cause", 0.90),
    )
    observation = extract_causal_observations(
        "Поскольку прошёл дождь, дорога намокла.",
        cues,
    )[0]

    assert observation.cause.terms == ("пройти", "дождь")
    assert observation.effect.terms == ("дорога", "намокнуть")


def test_causal_predicate_builds_nominal_cause_and_effect() -> None:
    observation = extract_causal_observations("Дождь вызывает наводнение.", CUES)[0]

    assert observation.cause.terms == ("дождь",)
    assert observation.effect.terms == ("наводнение",)
    assert observation.supports_link


def test_temporal_order_is_not_mislabeled_as_causation() -> None:
    observation = extract_causal_observations(
        "Лампа мигнула, потом свет погас.", CUES
    )[0]

    assert observation.relation == "precedes"
