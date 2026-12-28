"""One switch for every flag of thought, and a word about those that do nothing alone."""

import os
import re
from pathlib import Path

import pytest

from debilgi import config


@pytest.fixture(autouse=True)
def bare(monkeypatch):
    for name in [n for n in os.environ if n.startswith("DEBILGI_TH")]:
        monkeypatch.delenv(name)
    before = dict(os.environ)
    yield
    for name in set(os.environ) - set(before):
        del os.environ[name]


def _asks(flag):
    return getattr(config, f"thought_{flag.lower()}_enabled")


def test_the_switch_knows_every_flag_there_is():
    source = Path(config.__file__).read_text(encoding="utf-8")
    named = set(re.findall(r'"DEBILGI_THOUGHT_([A-Z_]+)"', source))
    assert set(config.THOUGHT_FLAGS) | set(config.THOUGHT_EXPERIMENTS) == named
    assert not set(config.THOUGHT_FLAGS) & set(config.THOUGHT_EXPERIMENTS)


def test_the_switch_turns_all_on_and_leaves_what_was_set_by_hand(monkeypatch):
    config.apply_thought_profile()
    assert not any(_asks(flag)() for flag in config.THOUGHT_FLAGS)  # off: nothing changes
    monkeypatch.setenv("DEBILGI_THOUGHT", "all")
    monkeypatch.setenv("DEBILGI_THOUGHT_WEIGHT", "0")
    config.apply_thought_profile()
    assert [flag for flag in config.THOUGHT_FLAGS if not _asks(flag)()] == ["WEIGHT"]
    assert config.thinking_enabled() and config.thinking_generalize_enabled()
    assert config.idle_thought_flags() == ()


@pytest.mark.parametrize("flag", config.THOUGHT_FLAGS)
def test_a_flag_that_is_off_when_alone_names_what_it_needs(monkeypatch, flag):
    monkeypatch.setenv(f"DEBILGI_THOUGHT_{flag}", "1")
    if not _asks(flag)():
        assert flag in config.THOUGHT_NEEDS
    needs = config.THOUGHT_NEEDS.get(flag, ())
    named = tuple(f"DEBILGI_THOUGHT_{need}" for need in needs)
    assert config.idle_thought_flags() == (((f"DEBILGI_THOUGHT_{flag}", named),) if needs else ())
    for name in named:
        monkeypatch.setenv(name, "1")
    assert _asks(flag)() and config.idle_thought_flags() == ()
