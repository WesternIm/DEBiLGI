"""A real line that made the reader raise StopIteration is read (found on real dialogues)."""

from debilgi.language.semantic_graph import read_thoughts


def test_a_demoted_subject_with_no_object_place_does_not_crash(monkeypatch):
    for name in ("DEBILGI_THOUGHT_LANGUAGE", "DEBILGI_THOUGHT_INFERENCE", "DEBILGI_THOUGHT_WIDE",
                 "DEBILGI_THOUGHT_ANSWER", "DEBILGI_THOUGHT_FRAGMENTS", "DEBILGI_THOUGHT_RULES",
                 "DEBILGI_THOUGHT_DISPUTE", "DEBILGI_THOUGHT_CONTENT", "DEBILGI_THOUGHT_ROLES",
                 "DEBILGI_THOUGHT_READING"):
        monkeypatch.setenv(name, "1")
    (thought,) = read_thoughts("Именно в нём Иерусалим упоминается несколько раз как символ веры, "
                               "справедливости и свободы.")
    assert thought.predicate.lemma == "упоминаться"
