"""The books that come with the code are found after a checkout, and only read."""

from debilgi.cognition import word_weight
from debilgi.language import distributional, heard_forms, own_talk, wondering

NAMES = ("book.forms.json.gz", "book.company.npz", "book.asks.json", "book.signs.json")


def paths():
    return (heard_forms.book_path(), heard_forms.company_path(), wondering.book_path(),
            word_weight.book_path())


def test_the_books_are_found_with_nothing_copied(monkeypatch, tmp_path):
    monkeypatch.delenv(distributional.ENV_DIR, raising=False)
    monkeypatch.setattr(distributional, "artifact_dir", lambda: tmp_path)
    assert tuple(p.name for p in paths()) == NAMES
    assert all(p.is_file() and p.parent.name == "books" for p in paths())
    assert heard_forms.ready() is not None and heard_forms.Company.load(heard_forms.company_path())


def test_a_book_of_ones_own_comes_first(monkeypatch, tmp_path):
    monkeypatch.delenv(distributional.ENV_DIR, raising=False)
    monkeypatch.setattr(distributional, "artifact_dir", lambda: tmp_path)
    (tmp_path / "book.asks.json").write_text("{}")
    assert wondering.book_path().parent == tmp_path
    assert heard_forms.book_path().parent.name == "books"


def test_a_named_folder_is_the_only_one_looked_in(monkeypatch, tmp_path):
    monkeypatch.setenv(distributional.ENV_DIR, str(tmp_path))
    assert all(p.parent == tmp_path for p in paths())


def test_what_is_learned_at_night_does_not_go_there(monkeypatch):
    monkeypatch.delenv(distributional.ENV_DIR, raising=False)
    for path in (own_talk.tally_path(1), own_talk.layers_path(1), word_weight.weights_path(1),
                 distributional.artifact_path(1)):
        assert "books" not in path.parts
