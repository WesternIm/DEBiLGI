"""Words written with nothing between them: the ears give the cuts, the mind chooses."""

import pytest

from debilgi.config import THOUGHT_FLAGS
from debilgi.language import run_together
from debilgi.language.concept_web import ConceptWeb
from debilgi.language.pieces import Pieces
from debilgi.language.run_together import apart, cuts

CHINESE = """Учитель читает книгу	老师读书
Врач читает письмо	医生读信
Мама варит рис	妈妈煮米饭
Папа варит суп	爸爸煮汤
Студент пьёт чай	学生喝茶
Врач пьёт воду	医生喝水
Кошка ест рыбу	猫吃鱼
Собака ест мясо	狗吃肉
Мама купила машину	妈妈买了汽车
Папа купил телефон	爸爸买了手机
Учитель купил книгу	老师买了书
Студент написал письмо	学生写了信
Врач написал книгу	医生写了书
Учитель живёт в Пекине	老师住在北京
Студент живёт в Шанхае	学生住在上海
Кошка спит дома	猫睡在家
Врач работает в больнице	医生工作在医院
Учитель работает в школе	老师工作在学校
Папа поехал в Пекин	爸爸去了北京
Мама поехала в Шанхай	妈妈去了上海
Студент не пьёт воду	学生不喝水
Кошка не ест мясо	猫不吃肉
Папа не читает письмо	爸爸不读信
Врач не варит суп	医生不煮汤
Кто читает книгу?	谁读书？
Кто купил машину?	谁买了汽车？
Кто живёт в Пекине?	谁住在北京？
Что ест кошка?	猫吃什么？
Что пьёт врач?	医生喝什么？
Что купил папа?	爸爸买了什么？
Где живёт студент?	学生住在哪里？
Где работает врач?	医生工作在哪里？
Мама видит кошку	妈妈看见猫
Учитель видит студента	老师看见学生
Собака видит рыбу	狗看见鱼
Папа любит чай	爸爸喜欢茶
Студент любит книгу	学生喜欢书
Мама любит рис	妈妈喜欢米饭"""


@pytest.fixture
def ears(monkeypatch):
    for flag in THOUGHT_FLAGS:
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{flag}", "1")


@pytest.fixture
def web(ears):
    web = ConceptWeb()
    web.learn_language("zh", [tuple(reversed(line.split("\t"))) for line in CHINESE.split("\n")])
    return web


def test_a_language_that_writes_no_spaces_is_read_and_answered(web):
    for line in ("妈妈读信", "狗喝水", "医生住在上海", "猫看见鱼"):
        assert web.tell(line, "zh") is not None
    said = {ask: (answer := web.ask(ask, "zh")) and web.say(answer, "zh")
            for ask in ("谁读信？", "狗喝什么？", "医生住在哪里？", "谁看见鱼？")}
    assert list(said.values()) == ["妈妈", "水", "上海", "猫"]
    assert web.read("猫不喝茶", "zh").thought.negated


def test_a_line_of_known_words_is_cut_and_a_new_word_is_left_whole():
    pieces = Pieces({"мама": 5, "мыла": 3, "раму": 2, "ма": 1}, whole=True)
    assert pieces.cut("мамамылараму") == ["мама", "мыла", "раму"]
    assert pieces.cut("мамамылаокно") == ["мамамылаокно"]


def test_words_are_found_by_what_comes_back_and_what_is_told():
    lines = ["каторо", "катемы", "липторо", "липтемы", "катсуна", "липсуна"]
    told = [("кот", "спит"), ("кот", "ест"), ("пёс", "спит"), ("пёс", "ест"), ("кот", "пьёт"),
            ("пёс", "пьёт")]
    cut = [Pieces.learn(lines, told).cut(line) for line in lines]
    assert cut[2] == ["лип", "торо"] and cut[5] == ["лип", "суна"]


def test_with_no_book_or_no_flag_the_line_stays(monkeypatch):
    monkeypatch.delenv("DEBILGI_THOUGHT_APART", raising=False)
    assert apart("приветкакдела") == "приветкакдела"


# --- with a book of talk -------------------------------------------------------------------------

LINES = ["привет как дела", "как дела", "привет", "мама мыла раму", "мама мыла окно",
         "где живёт лиза", "лиза живёт в омске", "петя не любит кофе", "петя любит чай",
         "у пети три яблока", "я не хочу", "ну не знаю", "он живёт в туле", "не надо",
         "они живут вместе", "петя и лиза вместе", "вместе", "петя в саду", "он на месте"] * 30 + [
         "петя в месте"]


@pytest.fixture
def book(ears, monkeypatch, tmp_path):
    from debilgi.language import heard_forms

    book = heard_forms.build(LINES)
    path = tmp_path / "book.forms.json.gz"
    book.save(path)
    monkeypatch.setattr(heard_forms, "book_path", lambda: path)
    run_together._apart.cache_clear()
    yield heard_forms.heard()
    run_together._apart.cache_clear()


@pytest.mark.parametrize("line, said", [
    ("приветкакдела", "привет как дела"),
    ("Гдеживётлиза?", "Где живёт лиза?"),
    ("Лизаживётв Омске.", "Лиза живёт в Омске."),
    ("ПетянелюбитКофе.", "Петя не любит Кофе."),
    ("ЛизаЖивётВОмске", "Лиза Живёт В Омске"),
    ("УПети3яблока.", "У Пети 3 яблока."),
    ("онивместе", "они вместе"),  # («в месте» is as good, but seldom said)
    ("УЛизы чай", "У Лизы чай"),
    ("Гдеживёт лизаВместе", "Где живёт лиза Вместе"),  # who joined two words joins others too
    # what is a word, a name, a link or a mark is left as it is
    ("Привет, как дела?", "Привет, как дела?"),
    ("электростанция", "электростанция"),
    ("мама мыла MP3", "мама мыла MP3"),
    ("https://мамамыла.рф/раму", "https://мамамыла.рф/раму"),
    ("мама-мылараму", "мама-мылараму"),
])
def test_a_line_is_set_apart_where_it_says_something(book, line, said):
    assert apart(line) == said


def test_the_line_as_it_is_written_is_always_among_the_cuts(book):
    assert "приветкакдела" in [said for _, said in cuts(book, "приветкакдела", 2)]


def test_the_book_keeps_how_often_a_word_was_said(book):
    assert book.said["привет"] == 60 and book.said["дела"] == 60
    assert book.said["вместе"] == 90 and book.said_as_two["вместе"] == 1


def test_a_word_that_stands_beside_others_comes_off_them() -> None:
    from debilgi.language.pieces import _said_by_one

    who, does, what = {"他": "he", "她": "she"}, {"看": "see", "画": "draw"}, {
        "光": "light", "书": "book", "树": "tree"}
    cuts, told, whole = [], [], []
    for i, (a, b, c) in enumerate((a, b, c) for a in who for b in does for c in what):
        told += [[who[a], does[b], what[c]]] * 2
        # with a book it was parted from the first, with the others only now and then
        cuts += [[a, b, "了", c] if c == "书" or i % 4 == 0 else [a, b, "了" + c], [a, b, c]]
        whole += [[a, b, "了", c], [a, b, c]]
    assert _said_by_one(cuts, told) == whole
    # two words with a sign in common say two things: nothing is parted
    kept = [["学生", "看", "书"], ["学校", "大"], ["生", "鱼"]]
    assert _said_by_one(kept, [["pupil", "see", "book"], ["school", "big"], ["raw", "fish"]]) == (
        kept)


def test_talks_with_no_spaces_are_gathered_by_their_signs() -> None:
    from debilgi.language.language_clusters import learn_languages

    chinese = ["牛顿发现了万有引力。他研究了光。", "老师在教室学习。学生在图书馆看书。",
               "我今天去学校。天气很好。", "你叫什么名字？我是学生。", "他是科学家。他在北京。",
               "明天我们去北京。你去吗？", "这本书很有意思。我看了两次。", "我是老师。他是学生。"]
    japanese = ["私は学生です。今日は学校に行きます。", "先生は教室で本を読んでいます。",
                "日本はとてもきれいです。東京は大きいです。", "これは何ですか。それは私の本です。"]
    talks = [["\n".join(chinese[i:i + 2])] for i in range(0, 8, 2)] + [[t] for t in japanese]
    found = [set(one.conversations) for one in learn_languages(talks).languages]
    assert {0, 1, 2, 3} in found
    assert not any(group & {0, 1, 2, 3} and group & {4, 5, 6, 7} for group in found)
