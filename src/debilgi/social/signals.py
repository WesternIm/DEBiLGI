"""Lexical evidence and surface affinity for reaction primitives, never response phrases."""

from __future__ import annotations

from debilgi.language.tokenizer import normalize_chat_token

AFFIRMATION = frozenset(
    {
        "да",
        "ага",
        "верно",
        "согласен",
        "согласна",
        "поддерживаю",
        "принимаю",
        "подходит",
        "разумно",
        "точно",
        "правда",
        "ок",
        "okay",
        "yes",
    }
)
REFUSAL = frozenset(
    {
        "нет",
        "не",
        "никогда",
        "отказываюсь",
        "отклоняю",
        "отвергаю",
        "останавливаю",
        "недопустимо",
        "хватит",
        "нельзя",
        "прекрати",
        "no",
    }
)
APPROVAL = frozenset(
    {
        "хорошо",
        "отлично",
        "круто",
        "красава",
        "красавчик",
        "молодец",
        "норм",
        "нравится",
        "правильно",
        "логично",
        "логичный",
        "разумно",
        "разумный",
        "убедительно",
        "убедительный",
        "верно",
        "полезно",
        "польза",
        "рабочий",
        "удачно",
        "успех",
        "умница",
        "охуенно",
        "good",
        "great",
    }
)
DISAPPROVAL = frozenset(
    {
        "плохо",
        "ошибка",
        "неправильно",
        "сломано",
        "провал",
        "ужасно",
        "риск",
        "ненадёжно",
        "противоречит",
        "вредно",
        "bad",
        "wrong",
    }
)
CURIOSITY = frozenset(
    {
        "кто",
        "что",
        "где",
        "куда",
        "когда",
        "зачем",
        "почему",
        "как",
        "интересно",
        "любопытно",
        "узнать",
        "понять",
    }
)
AVERSION = frozenset(
    {
        "фу",
        "мерзко",
        "противно",
        "отвратительно",
        "ненавижу",
        "тошнит",
        "говно",
        "хуйня",
        "disgusting",
    }
)


def evidence_counts(tokens: tuple[str, ...]) -> dict[str, int]:
    token_set = {
        normalize_chat_token(token).canonical if token[:1].isalnum() else token
        for token in tokens
    }
    return {
        "affirmation": len(token_set & AFFIRMATION),
        "refusal": len(token_set & REFUSAL),
        "approval": len(token_set & APPROVAL),
        "disapproval": len(token_set & DISAPPROVAL),
        "curiosity": len(token_set & CURIOSITY),
        "aversion": len(token_set & AVERSION),
    }
