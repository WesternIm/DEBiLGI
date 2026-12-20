"""(``DEBILGI_THOUGHT_ROLES``) the agent asks itself who, did what, to whom, where, when."""

from debilgi.language.dialogue_acts import analyze_turn_form
from debilgi.language.dialogue_learning import (
    AskedWords,
    exchange_analysis,
    reactive_act,
    role_answers,
    same_line_forms,
)


def _roles(text, asked=None):
    return dict(role_answers(exchange_analysis(text)[0], asked))


def test_roles_are_the_agent_s_own_labels():
    roles = _roles("мама подарила Оле кота в Москве")
    assert roles["agent"] == ("мама",) and roles["recipient"] == ("оле",)
    assert roles["patient"] == ("кота",) and roles["place"] == ("москве",)
    assert _roles("я поеду в Москву")["goal"] == ("москву",)
    assert _roles("я из Казани")["origin"] == ("казани",)


def test_a_clause_told_as_the_time_of_another_answers_when():
    assert _roles("пока ты спал, я поел")["time"] == ("пока ты спал",)


def test_people_s_answers_teach_which_question_a_word_answers():
    exchanges = [(f"Когда ты {verb}?", "недавно", who)
                 for who, verb in enumerate(["приехал", "уехал", "проснулся"])]
    asked = AskedWords.heard(exchanges, ())
    assert _roles("недавно переехал", asked)["time"] == ("недавно",)
    assert "time" not in _roles("недавно переехал", AskedWords.heard(exchanges[:2], ()))


def test_the_addressee_doing_something_is_not_an_opinion_of_them(monkeypatch):
    monkeypatch.setenv("DEBILGI_THOUGHT_ROLES", "1")
    reactive_act.cache_clear()
    assert reactive_act("пока ты спал") == "fragment"
    assert reactive_act("ты меня бесишь") != "fragment"
    assert analyze_turn_form("ты зумбрастый").kind == "evaluation"
    monkeypatch.delenv("DEBILGI_THOUGHT_ROLES")
    reactive_act.cache_clear()
    assert reactive_act("пока ты спал") != "fragment"


def test_an_echo_comes_only_from_lines_in_the_same_place():
    rows = [{"prompt": "Пока", "answer": "Пока", "answer_actor_id": who,
             "prompt_event_id": f"p{who}", "answer_event_id": f"a{who}"} for who in (1, 2)]
    rows += [{"prompt": "Ну я пошёл", "answer": "Пока", "answer_actor_id": 9,
              "prompt_event_id": "q", "answer_event_id": "p1"}]
    assert same_line_forms("пока", rows, "fragment", after_question=False)
    assert same_line_forms("пока", rows, "fragment", after_question=True) == ()


def test_people_s_clause_openers_are_learned():
    lines = [(f"пока ты {verb}, я поел", who)
             for who, verb in enumerate(["спал", "гулял", "читал"])]
    assert dict(AskedWords.heard((), lines).markers).get("пока") == "time"
    assert "пока" not in dict(AskedWords.heard((), lines[:2]).markers)


def test_the_time_of_a_clause_is_said_before_it(monkeypatch):
    from debilgi.language.productive_nlg import (
        ClauseThought,
        ConceptArgument,
        ConceptLexeme,
        SemanticDependency,
        realize_thought,
    )

    thought = ClauseThought(
        ConceptLexeme("спать", "спал", "verb", (("tense", "past"), ("number", "singular"),
                                                 ("gender", "masculine"))),
        (SemanticDependency("time", ConceptArgument(ConceptLexeme("пока", "пока", "adverb"))),
         SemanticDependency("subject", ConceptArgument(ConceptLexeme(
             "я", "я", "pronoun", (("number", "singular"), ("person", "first"))))),
         SemanticDependency("topic", ConceptArgument(ConceptLexeme("что", "что", "pronoun")))),
        clause_kind="question", focus_role="topic", confidence=0.6, evidence=("x",))
    monkeypatch.setenv("DEBILGI_THOUGHT_ROLES", "1")
    assert realize_thought(thought, limit=1)[0].text == "Что пока я спал?"
    monkeypatch.delenv("DEBILGI_THOUGHT_ROLES")
    assert "пока" not in realize_thought(thought, limit=1)[0].text.casefold()


def test_a_line_that_is_only_an_opened_part_is_unfinished():
    from debilgi.language.dialogue_learning import unfinished_part

    asked = AskedWords(markers=(("если", "condition"), ("пока", "time"), ("потому", "cause")))
    assert unfinished_part(exchange_analysis("если придёшь")[0], asked) == "condition"
    assert unfinished_part(exchange_analysis("потому что ты опоздал")[0], asked) == "cause"
    assert unfinished_part(exchange_analysis("пока ты спал, я поел")[0], asked) is None
    assert unfinished_part(exchange_analysis("если придёшь")[0], AskedWords()) is None


def _asked_why_rows():
    rows = []
    for who, (prompt, answer) in enumerate([("я не работаю", "Почему?"),
                                            ("мне не нравится кино", "Почему?"),
                                            ("я люблю чай", "ого")]):
        rows.append({"prompt": prompt, "answer": answer, "answer_actor_id": who,
                     "prompt_event_id": f"p{who}", "answer_event_id": f"a{who}"})
    return rows


def test_people_s_why_is_asked_where_they_asked_it():
    from debilgi.language.dialogue_learning import cause_question_forms

    forms = cause_question_forms("я не люблю кошек", _asked_why_rows(), AskedWords(),
                                 "self_report")
    assert [(f.meaning, [s["lemma"] for s in f.slots]) for f in forms] == [
        ("ask_cause", ["почему"])]
    assert cause_question_forms("я люблю кошек", _asked_why_rows(), AskedWords(),
                                "self_report") == ()
    assert cause_question_forms("я не люблю кошек, потому что они царапаются",
                                _asked_why_rows(), AskedWords(), "self_report") == ()
    assert cause_question_forms("я не люблю кошек", _asked_why_rows()[:1], AskedWords(),
                                "self_report") == ()


def test_the_cause_a_line_tells_answers_why():
    assert _roles("я устал, потому что работал")["cause_clause"] == ("потому что работал",)


def test_the_what_of_because_does_not_make_a_question(monkeypatch):
    line = "мне не нравится моя работа, потому что я не высыпаюсь"
    monkeypatch.setenv("DEBILGI_THOUGHT_ROLES", "1")
    assert analyze_turn_form(line).kind != "question"
    assert analyze_turn_form("что ты делаешь").kind == "question"
    monkeypatch.delenv("DEBILGI_THOUGHT_ROLES")
    assert analyze_turn_form(line).kind == "question"


def _causes(*lines):
    from debilgi.language.semantic_graph import extract_meanings

    return tuple(r for i, line in enumerate(lines) for r in extract_meanings(line, f"e{i}"))


def test_a_cause_is_kept_with_the_subject_s_own_words(monkeypatch):
    from debilgi.language.semantic_graph import meaning_query, proposition_key

    monkeypatch.setenv("DEBILGI_THOUGHT_ROLES", "1")
    records = _causes("мне не нравится моя работа, потому что я не высыпаюсь")
    asked = meaning_query("почему мне не нравится моя работа?").proposition
    assert any(r.kind == "cause" and proposition_key(r.conclusions[0]) == proposition_key(asked)
               for r in records)


def test_the_whole_story_has_a_beginning_and_an_end(monkeypatch):
    from debilgi.language.generative_planner import _cause_story
    from debilgi.language.semantic_graph import parse_proposition

    monkeypatch.setenv("DEBILGI_THOUGHT_ROLES", "1")
    records = _causes("мне не нравится работа, потому что я не высыпаюсь",
                      "я не высыпаюсь, потому что не могу уснуть",
                      "я не могу уснуть, потому что пью кофе")
    story = _cause_story(records, parse_proposition("я не высыпаюсь"))
    assert [t.predicate.lemma for t in story["story"]] == ["пить", "мочь", "высыпаться",
                                                          "нравиться"]
    assert story["asked_at"] == 2
    assert (story["beginning"], story["end"]) == ("no_record", "no_record")


def test_a_circle_of_causes_is_told_once(monkeypatch):
    from debilgi.language.generative_planner import _cause_story
    from debilgi.language.semantic_graph import parse_proposition

    monkeypatch.setenv("DEBILGI_THOUGHT_ROLES", "1")
    records = _causes("я не сплю, потому что не могу уснуть",
                      "я не могу уснуть, потому что пью кофе",
                      "я пью кофе, потому что не сплю")
    story = _cause_story(records, parse_proposition("я не сплю"))
    assert [t.predicate.lemma for t in story["story"]] == ["пить", "мочь", "спать"]
    assert story["beginning"] == "circle"


def test_one_root_is_only_a_guess_at_kinship():
    from debilgi.language.lexical_matching import root_family

    assert root_family("высыпаться", "спать") and root_family("выспаться", "спать")
    assert not root_family("спать", "сыпать")  # two bare verbs that only look alike
    assert not root_family("спать", "спасти") and not root_family("уснуть", "спать")


def test_a_kindred_cause_is_asked_not_told(monkeypatch):
    from debilgi.language.communication import ResponseComposer, plan_issues, reader_goal
    from debilgi.language.generative_planner import _kin_cause_guess
    from debilgi.language.semantic_graph import _record, meaning_query
    from debilgi.language.structured_utterance import analyze_structured_utterance

    monkeypatch.setenv("DEBILGI_THOUGHT_ROLES", "1")
    records = _causes("я не сплю, потому что не могу уснуть")
    structure = analyze_structured_utterance("почему я не высыпаюсь?")
    asked = meaning_query("почему я не высыпаюсь?").proposition
    guess = _kin_cause_guess(reader_goal(structure), asked, records)
    assert guess is not None and not plan_issues(guess.plan)
    assert [s.text for s in ResponseComposer(structure).compose(guess.plan, ())] == [
        "Ты не высыпаешься, потому что ты не можешь уснуть?"]
    cause = next(r for r in records if r.kind == "cause")
    refuted = _record("no", "нет", "refuted", cause.premises, (asked,))
    assert _kin_cause_guess(reader_goal(structure), asked, (*records, refuted)) is None


def test_a_refuted_guess_is_no_rule():
    from debilgi.language.semantic_graph import _record, infer_meanings, parse_proposition

    told = _causes("я не могу уснуть")
    refuted = _record("no", "нет", "refuted", (parse_proposition("я не могу уснуть"),),
                      (parse_proposition("я не высыпаюсь"),))
    assert {p.thought.predicate.lemma for p in infer_meanings((*told, refuted))} == {"мочь"}


def _coffee_story():
    return _causes("мне не нравится моя работа, потому что я не высыпаюсь",
                   "я не высыпаюсь, потому что не могу уснуть",
                   "я не могу уснуть, потому что пью кофе")


def test_if_is_read_as_a_supposition_and_what_is_asked_of_it(monkeypatch):
    from debilgi.language.semantic_graph import meaning_query

    monkeypatch.setenv("DEBILGI_THOUGHT_ROLES", "1")
    query = meaning_query("если бы я не пил кофе, я бы высыпался?")
    assert query.kind == "consequence"
    assert (query.assumption.predicate.lemma, query.assumption.negated) == ("пить", True)
    assert query.proposition.predicate.lemma == "высыпаться"
    assert meaning_query("а если бы я не пил кофе?").proposition is None


def test_without_a_cause_what_rested_on_it_turns(monkeypatch):
    from debilgi.language.generative_planner import _what_if
    from debilgi.language.semantic_graph import meaning_query

    monkeypatch.setenv("DEBILGI_THOUGHT_ROLES", "1")
    supposed = meaning_query("а если бы я не пил кофе?").assumption
    turned, _ = _what_if(_coffee_story(), supposed)
    assert [(t.predicate.lemma, t.negated) for t, _ in turned] == [
        ("мочь", False), ("высыпаться", False), ("нравиться", False)]
    back = _causes("я не могу уснуть, потому что у меня болит спина")
    turned, kept = _what_if((*_coffee_story(), *back), supposed)
    assert turned == () and kept[1].premises[0].predicate.lemma == "болеть"  # another cause


def test_the_supposition_is_said_back_in_its_mood(monkeypatch):
    from debilgi.language.communication import ResponseComposer, reader_goal
    from debilgi.language.generative_planner import _plan_what_if
    from debilgi.language.semantic_graph import meaning_query
    from debilgi.language.structured_utterance import analyze_structured_utterance

    monkeypatch.setenv("DEBILGI_THOUGHT_ROLES", "1")
    said = {}
    for line in ("если бы я не пил кофе, я бы высыпался?", "а если бы я не пил кофе?",
                 "если бы я не пил кофе, я бы работал?"):
        structure = analyze_structured_utterance(line)
        plan = _plan_what_if(reader_goal(structure), meaning_query(line), _coffee_story())
        said[line] = plan and [s.text for s in ResponseComposer(structure).compose(plan.plan, ())]
    # a told cause says it brought the effect, not that without it the effect goes: with no
    # word here for a supposition, the turned effect is asked back, never said as known
    assert said["если бы я не пил кофе, я бы высыпался?"] == [
        "Если бы ты не пил кофе, ты высыпался бы?"]
    assert said["а если бы я не пил кофе?"] == ["Если бы ты не пил кофе, ты мог бы уснуть?"]
    assert said["если бы я не пил кофе, я бы работал?"] is None  # the story does not reach it


def test_a_supposition_is_said_with_the_word_people_use_for_one(monkeypatch):
    from debilgi.language.communication import ResponseComposer, reader_goal
    from debilgi.language.generative_planner import _plan_what_if
    from debilgi.language.semantic_graph import meaning_query
    from debilgi.language.structured_utterance import analyze_structured_utterance

    monkeypatch.setenv("DEBILGI_THOUGHT_ROLES", "1")
    line = "а если бы я не пил кофе?"
    structure = analyze_structured_utterance(line)
    plan = _plan_what_if(reader_goal(structure), meaning_query(line), _coffee_story(),
                         (("наверное", 3),)).plan
    assert [s.text for s in ResponseComposer(structure).compose(plan, ())] == [
        "Если бы ты не пил кофе, наверное, ты мог бы уснуть."]
    assert plan.claim.confidence < 0.7 and plan.clarification is None


def test_the_persons_yes_or_no_settles_the_supposition(monkeypatch):
    from debilgi.language.communication import ResponseComposer, reader_goal
    from debilgi.language.dialogue_obligations import thought_from_data
    from debilgi.language.generative_planner import _plan_what_if
    from debilgi.language.proposition_memory import _plain
    from debilgi.language.semantic_graph import _record, meaning_query
    from debilgi.language.structured_utterance import analyze_structured_utterance

    monkeypatch.setenv("DEBILGI_THOUGHT_ROLES", "1")
    line = "а если бы я не пил кофе?"
    structure = analyze_structured_utterance(line)

    def say(records):
        plan = _plan_what_if(reader_goal(structure), meaning_query(line), records).plan
        return [s.text for s in ResponseComposer(structure).compose(plan, ())], plan

    _, asked = say(_coffee_story())
    check = asked.deliberation["what_if"]["check"]
    supposed = _plain(thought_from_data(check["assumption"]))
    effect = _plain(thought_from_data(check["effect"]))
    yes = _record("yes", "да", "cause", (supposed,), (effect,))
    said, plan = say((*_coffee_story(), yes))
    assert said == ["Если бы ты не пил кофе, ты мог бы уснуть."]
    assert plan.deliberation["grounds"]["kind"] == "told"
    no = _record("no", "нет", "refuted", (supposed,), (effect,))
    said, plan = say((*_coffee_story(), no))
    assert said == ["Если бы ты не пил кофе, ты не мог бы уснуть."]
    assert plan.reason is None


def test_another_cause_keeps_the_effect_and_is_said(monkeypatch):
    from debilgi.language.communication import reader_goal
    from debilgi.language.generative_planner import _plan_what_if
    from debilgi.language.semantic_graph import meaning_query
    from debilgi.language.structured_utterance import analyze_structured_utterance

    monkeypatch.setenv("DEBILGI_THOUGHT_ROLES", "1")
    line = "а если бы я не пил кофе?"
    records = (*_coffee_story(), *_causes("я не могу уснуть, потому что у меня болит спина"))
    plan = _plan_what_if(reader_goal(analyze_structured_utterance(line)), meaning_query(line),
                         records).plan
    assert plan.claim.negated and plan.claim.predicate.lemma == "мочь"
    assert plan.reason.predicate.lemma == "болеть" and plan.condition is not None


def test_a_supposition_keeps_what_it_rests_on_and_what_it_lacks(monkeypatch):
    from debilgi.language.communication import reader_goal
    from debilgi.language.generative_planner import _plan_what_if
    from debilgi.language.semantic_graph import meaning_query
    from debilgi.language.structured_utterance import analyze_structured_utterance

    monkeypatch.setenv("DEBILGI_THOUGHT_ROLES", "1")
    line = "если бы я не пил кофе, я бы высыпался?"
    plan = _plan_what_if(reader_goal(analyze_structured_utterance(line)), meaning_query(line),
                         _coffee_story()).plan
    grounds = plan.deliberation["grounds"]
    # «высыпаться» is two steps down the story; what the person never told is missing, so the
    # supposition is not enough to say as known
    assert grounds["kind"] == "supposed" and grounds["steps"] == 2 and not grounds["enough"]
    assert grounds["missing"] == ["untold_causes"] and len(grounds["records"]) == 2


class _Records:
    """The one table the agent's look at its own judgment reads: records of this person."""

    def __init__(self, records, speaker):
        self.rows = {r.meaning_id: r for r in records}
        self.speaker = speaker

    async def fetchone(self, sql, params):
        import json
        from dataclasses import asdict

        meaning_id, _, speaker = params
        record = self.rows.get(meaning_id)
        if record is None or speaker != self.speaker or record.kind != "cause":
            return None
        data = asdict(record)
        data["premises"] = [_data(t) for t in record.premises]
        data["conclusions"] = [_data(t) for t in record.conclusions]
        return {"record_json": json.dumps(data, ensure_ascii=False)}


def _data(thought):
    from debilgi.language.proposition_memory import identity_graph

    return identity_graph(thought)


def _judge(line, grounds, said=None, speaker=7, records=None):
    import asyncio
    from types import SimpleNamespace

    from debilgi.language.communication import ResponseComposer
    from debilgi.language.dialogue_learning import DialogueStructureLearning
    from debilgi.language.structured_utterance import analyze_structured_utterance

    structure = analyze_structured_utterance(line)
    deliberation = {"grounds": grounds}
    if said:
        deliberation["own_judgment"] = {"said": said}
    context = SimpleNamespace(prompt=line, structure=structure, prior_bot_turn={
        "receipt_id": "receipt:1", "response_text": "…", "plan": {"deliberation": deliberation}})
    agent = SimpleNamespace(_database=_Records(records or _coffee_story(), 7))
    plan = asyncio.run(DialogueStructureLearning.explain_own_judgment(
        agent, SimpleNamespace(actor_id=speaker, guild_id=1), context))
    return plan and [s.text for s in ResponseComposer(structure).compose(plan.plan, ())]


def test_asked_why_it_decided_the_agent_says_what_it_rests_on(monkeypatch):
    from debilgi.language.generative_planner import judgment_grounds

    monkeypatch.setenv("DEBILGI_THOUGHT_ROLES", "1")
    story = _coffee_story()
    told = judgment_grounds("told", (story[2].meaning_id,), 1)
    assert story[2].kind == "cause"
    assert _judge("почему ты так решил?", told) == [
        "Я помню, что ты не высыпаешься, потому что ты не можешь уснуть."]
    assert _judge("почему ты так решил?", told, speaker=8) is None  # only this person's words
    assert _judge("почему ты молчишь?", {}) is None  # no judgment of its own to look at
    assert _judge("почему ты любишь кофе?", told) is None  # it names a matter of its own
    assert _judge("ты уверен?", told, said=story[2].meaning_id) == ["Я уверен."]
    supposed = judgment_grounds("supposed", (story[4].meaning_id,), 1, ("untold_causes",))
    assert _judge("ты уверен?", supposed) == ["Я не уверен."]
    assert _judge("почему ты так решил?", judgment_grounds(
        "guess", (story[2].meaning_id,), 1, ("a~b",))) is None  # a guess rests on no told word


def _inquire(line, records=()):
    from types import SimpleNamespace

    from debilgi.language.dialogue_learning import role_answers
    from debilgi.language.generative_planner import self_inquiry
    from debilgi.language.structured_utterance import analyze_structured_utterance

    structure = analyze_structured_utterance(line)
    context = SimpleNamespace(prompt=line, written_prompt=line, structure=structure,
                              meaning_records=records, source_event_id="now")
    return [(s["level"], s["answer"]) for s in self_inquiry(
        context, role_answers(exchange_analysis(line)[0]))]


def test_each_answer_decides_the_agent_s_next_question(monkeypatch):
    monkeypatch.setenv("DEBILGI_THOUGHT_ROLES", "1")
    monkeypatch.setenv("DEBILGI_THOUGHT_LANGUAGE", "1")  # the thought reader of a line
    found = _inquire("я опять не высыпаюсь", _coffee_story())
    assert [level for level, _ in found] == ["cause", "what_if", "metacognition"]
    assert found[0][1] == "не мочь" and found[1][1] == ["высыпаться", "нравиться"]
    assert found[2][1]["missing"] == ["cause_of:пить", "untold_causes"]
    # no cause told, but it is a cause itself: what follows is known, its own cause is not
    assert [level for level, _ in _inquire("я пью кофе", _coffee_story())] == [
        "cause", "consequence", "metacognition"]
    assert _inquire("я устал") == [("cause", None), ("metacognition", "cause_of:устать")]
    assert _inquire("я не сплю, потому что болит голова") == [
        ("cause", ("потому что болит голова",))]  # the line tells its own cause


def test_what_people_asked_the_cause_of_is_learned():
    exchanges = [("я заболел", "а почему?", "a"), ("я заболел", "почему?", "b"),
                 ("я живу в Москве", "почему?", "a")]
    lines = [(f"я {v}, потому что так вышло", who) for v, who in
             (("ушёл", "a"), ("пришёл", "b"), ("уснул", "c"))]
    answers = [("почему ты ушёл?", "потому что устал", who) for who in "abc"]
    lines += [("я живу в Москве", who) for who in "defgh"]  # said often, asked of once
    asked = AskedWords.heard((*exchanges, *answers), lines)
    assert "почему" in asked.why
    assert asked.why_of == ("заболеть",)  # one person asking is not yet enough
    lines += [("я заболел", who) for who in "defghijklmnopq"]
    # said by many and asked of by two: no more than people are asked of anything they say
    assert AskedWords.heard((*exchanges, *answers), lines).why_of == ()


def test_what_the_agent_found_it_may_say(monkeypatch):
    from types import SimpleNamespace

    from debilgi.language.communication import ResponseComposer
    from debilgi.language.dialogue_learning import role_answers
    from debilgi.language.generative_planner import inquiry_plans, self_inquiry
    from debilgi.language.structured_utterance import analyze_structured_utterance

    monkeypatch.setenv("DEBILGI_THOUGHT_ROLES", "1")
    monkeypatch.setenv("DEBILGI_THOUGHT_LANGUAGE", "1")

    def say(line, records=(), asked=None):
        structure = analyze_structured_utterance(line)
        context = SimpleNamespace(prompt=line, written_prompt=line, structure=structure,
                                  meaning_records=records, source_event_id="now")
        found = self_inquiry(context, role_answers(exchange_analysis(line)[0]))
        return [(p.operation, [s.text for s in ResponseComposer(structure).compose(p.plan, ())])
                for p in inquiry_plans(context, found, asked)]

    assert say("я опять не высыпаюсь", _coffee_story()) == [("check_told_cause", [
        "Ты не высыпаешься, потому что ты не можешь уснуть?"])]
    invited = AskedWords(why=("почему",), why_of=("устать",))
    assert say("я устал", asked=invited) == [("curiosity", ["Почему ты устал?"])]
    assert say("я устал", asked=AskedWords()) == []  # nobody here asks that
    assert say("я живу в Москве", asked=invited) == []


def test_a_book_is_read_not_lived():
    from types import SimpleNamespace

    from debilgi.language.canonical_claims import source_kind
    from debilgi.language.dialogue_learning import is_book

    book = SimpleNamespace(source="corpus_book_telegram_why")
    assert is_book(book) and not is_book(SimpleNamespace(source="discord"))
    assert source_kind(SimpleNamespace(source="book:telegram")) == "corpus_form"  # no one's fact


def test_why_is_asked_of_an_attempt_and_of_what_is_held(monkeypatch):
    from types import SimpleNamespace

    from debilgi.language.communication import ResponseComposer
    from debilgi.language.dialogue_learning import role_answers
    from debilgi.language.generative_planner import inquiry_plans, self_inquiry
    from debilgi.language.structured_utterance import analyze_structured_utterance

    monkeypatch.setenv("DEBILGI_THOUGHT_ROLES", "1")
    monkeypatch.setenv("DEBILGI_THOUGHT_LANGUAGE", "1")
    asked = AskedWords(why=("почему",), why_of=("пытаться", "считать"))

    def say(line):
        structure = analyze_structured_utterance(line)
        context = SimpleNamespace(prompt=line, written_prompt=line, structure=structure,
                                  meaning_records=(), source_event_id="now")
        found = self_inquiry(context, role_answers(exchange_analysis(line)[0]))
        return [s.text for p in inquiry_plans(context, found, asked)
                for s in ResponseComposer(structure).compose(p.plan, ())][:1]

    assert say("я пытаюсь бросить курить") == ["Почему ты пытаешься бросить курить?"]
    assert say("я считаю, что ты не прав") == ["Почему я не прав?"]
