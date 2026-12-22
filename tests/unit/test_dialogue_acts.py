from debilgi.language.dialogue_acts import (
    analyze_dialogue_act,
)
from debilgi.language.pragmatics import analyze_pragmatics
from debilgi.language.structured_utterance import analyze_structured_utterance


def _act(text: str):
    structure = analyze_structured_utterance(text)
    return analyze_dialogue_act(
        structure,
        pragmatics=analyze_pragmatics(text),
    )


def test_positive_evaluation_is_understood_above_its_surface_words() -> None:
    for text in ("Молодец хуле", "Красавчик, блин", "Отлично сделано"):
        act = _act(text)

        assert act.kind == "positive_evaluation"
        assert act.response_obligation == "acknowledge_evaluation"
        assert act.complete is True


def test_parenthetical_imperative_does_not_hide_answer_evaluation() -> None:
    act = _act("Твой ответ логичный, прикинь")

    assert act.kind == "positive_evaluation"
    assert act.response_obligation == "acknowledge_evaluation"


def test_negative_evaluation_creates_a_repair_obligation() -> None:
    for text in ("Это плохо", "Ответ — хуйня"):
        act = _act(text)

        assert act.kind == "negative_evaluation"
        assert act.response_obligation == "address_negative_evaluation"
        assert act.complete is True


def test_complete_question_and_fragment_have_different_obligations() -> None:
    question = _act("Что ты знаешь о книге?")
    fragment = _act("книга")

    assert question.response_obligation == "answer_question"
    assert question.complete is True
    assert fragment.response_obligation == "clarify_fragment"
    assert fragment.complete is False


def test_complete_elliptical_statement_gets_an_acknowledgement() -> None:
    act = _act("Просто ключи взял бы")

    assert act.kind == "statement"
    assert act.response_obligation == "continue_topic"
    assert act.complete is True


def test_possessive_dialogue_fragment_is_not_treated_as_a_definition_request() -> None:
    act = _act("Твой ответ")

    assert act.kind == "dialogue_reference_fragment"
    assert act.response_obligation == "acknowledge_reference"
    assert act.objects == ("ответ",)
    assert act.complete is True


def test_unknown_fragment_does_not_choose_its_reply_inside_act_detection() -> None:
    act = _act("ебануться")

    assert act.kind == "fragment"
    assert act.response_obligation == "clarify_fragment"
    assert act.objects == ("ебануться",)


def test_rhetorical_challenge_requests_repair_not_a_literal_fact() -> None:
    act = _act("Ты что мозгом поперхнулся?")

    assert act.kind == "rhetorical_challenge"
    assert act.response_obligation == "repair_previous_answer"


def test_understanding_challenge_is_acknowledged_instead_of_treated_as_question() -> None:
    act = _act("Ой бля, не делай вид, что ты не понял, ахахахах")

    assert act.kind == "understanding_challenge"
    assert act.response_obligation == "acknowledge_understanding"


def test_elliptical_follow_up_keeps_the_previous_answer_as_its_target() -> None:
    act = _act("А что тогда?")

    assert act.kind == "elliptical_follow_up"
    assert act.response_obligation == "repair_previous_answer"


def test_prior_claim_correction_requires_repair_instead_of_topic_continuation() -> None:
    act = _act("Ты сказал делал")

    assert act.kind == "prior_answer_correction"
    assert act.response_obligation == "repair_previous_answer"


def test_explicit_opinion_request_creates_a_position_obligation() -> None:
    act = _act("Бобун лох или нет? Да или нет? Как думаешь?")

    assert act.kind == "opinion_question"
    assert act.response_obligation == "express_position"
    assert act.objects == ("бобун", "лох")
    # Dialogue-act recognition decides the obligation only.  The stance and
    # its wording belong to the independent position-reasoning layer.


def test_evaluative_zero_copula_question_requests_an_owned_position() -> None:
    act = _act("Лохи хорошие люди?")

    assert act.kind == "opinion_question"
    assert act.response_obligation == "express_position"
    assert act.objects == ("лохи", "хорошие")
    assert "construction:evaluative_copular_question" in act.evidence


def test_wh_question_requires_the_requested_semantic_slot() -> None:
    act = _act("Куда орут?")

    assert "question_target:куда" in act.evidence


def test_nominal_cause_question_is_not_reduced_to_its_embedded_preference() -> None:
    act = _act("Какая причина того, что ты не любишь небо?")

    assert "question_target:почему" in act.evidence


def test_compound_study_and_opinion_directive_requires_both_subgoals() -> None:
    act = _act("Изучи, что такое небо, и скажи своё мнение")

    assert act.kind == "compound_directive"
    assert act.response_obligation == "study_and_express_position"
    assert act.objects == ("небо",)


def test_plain_study_directive_requires_knowledge_and_an_answer() -> None:
    act = _act("Изучи что такое гта 5 и ответь")

    assert act.kind == "study_directive"
    assert act.response_obligation == "study_and_answer"
    assert act.objects == ("гта", "5")


def test_elliptical_cause_question_keeps_priority_over_following_evidence() -> None:
    act = _act("Почему? Ты сейчас оцениваешь и отвечаешь мне")

    assert act.kind == "information_question"
    assert act.response_obligation == "answer_question"
    assert "question_target:почему" in act.evidence
