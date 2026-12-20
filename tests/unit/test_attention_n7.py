"""Stage Н7: soft attention binds an elliptic «какой?» to a noun of the last turns."""

from debilgi.language.dialogue_learning import _asked_about, attend_antecedent


def test_the_interrogative_attends_to_the_noun_it_can_agree_with():
    found = attend_antecedent("так какую?", ("user: я читаю книгу",))
    assert found is not None and found["lemma"] == "книга" and found["weight"] == 1.0


def test_a_noun_that_cannot_agree_gets_no_attention():
    # «какую» is feminine singular; «сообщение» is neuter
    assert attend_antecedent("так какую?", ("agent: Я отправил сообщение.",)) is None


def test_the_nearer_turn_wins_and_spread_attention_binds_nothing():
    found = attend_antecedent(
        "какой?", ("user: я провалил экзамен", "agent: жаль", "user: и книгу потерял"))
    assert found is not None and found["lemma"] == "книга" and found["weight"] > 0.5
    # two agreeing nouns in the same turn share the attention: no antecedent
    assert attend_antecedent("так какую?", ("user: читаю книгу и газету",)) is None


def test_a_question_with_its_own_noun_is_not_elliptic():
    assert attend_antecedent("какой породы?", ("user: у меня собака",)) is None


def test_other_ellipses_are_not_bound():
    assert attend_antecedent("а че так?", ("user: я читаю книгу",)) is None
    assert attend_antecedent("так какую?", ()) is None


def test_without_an_antecedent_the_repair_asks_what_it_always_asked():
    thought = _asked_about(("source",), None)
    topic = next(d for d in thought.dependencies if d.role == "topic")
    assert topic.argument.head.lemma == "что" and thought.focus_role == "topic"
    bound = _asked_about(("source",), {"lemma": "книга", "weight": 1.0, "features": {
        "gender": "feminine", "number": "singular", "case": "accusative"}})
    topic = next(d for d in bound.dependencies if d.role == "topic")
    assert topic.argument.head.lemma == "книга" and bound.focus_role is None
