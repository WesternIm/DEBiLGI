"""A real line that made the reader raise StopIteration is read (found on real dialogues)."""

from debilgi.language.semantic_graph import read_thoughts


def test_a_demoted_subject_with_no_object_place_does_not_crash(monkeypatch):
    from tests.integration.test_night_unsaid import THINKING

    for name in (*THINKING, "DEBILGI_THOUGHT_READING"):
        monkeypatch.setenv(name, "1")
    (thought,) = read_thoughts("Именно в нём Иерусалим упоминается несколько раз как символ веры, "
                               "справедливости и свободы.")
    assert thought.predicate.lemma == "упоминаться"
