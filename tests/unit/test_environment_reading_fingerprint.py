"""Exact dynamic environment-key behavior, with no new snapshot or answer cache."""
import os
from collections.abc import MutableMapping
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from debilgi.language import own_talk, read_once
from debilgi.reckoning import asked


class CountingEnvironment(MutableMapping):
    def __init__(self, values):
        self._values = dict(values)
        self.fetched = []

    def __iter__(self):
        return iter(tuple(self._values))

    def __len__(self):
        return len(self._values)

    def __getitem__(self, key):
        self.fetched.append(key)
        return self._values[key]

    def __setitem__(self, key, value):
        self._values[key] = value

    def __delitem__(self, key):
        del self._values[key]


def test_environment_fingerprints_fetch_only_exact_matching_prefix_and_preserve_values(monkeypatch):
    values = {
        'PATH': '/fake', 'OTHER_SECRET_PLACEHOLDER': 'not read',
        'DEBILGI_B': ' off ', 'DEBILGI_THOUGHT_X': '1',
        'DEBILGI_THOUGHT': '', 'DEBILGI_THOUGHTful': 'odd but prefix',
        'DEBILGI_A': 'TRUE', 'DEBILGI': 'not prefix', 'debilgi_THOUGHT_X': '0',
    }
    env = CountingEnvironment(values)
    monkeypatch.setattr(read_once.os, 'environ', env)
    expected = frozenset((k, v) for k, v in values.items() if k.startswith('DEBILGI_'))
    assert read_once._settings() == expected
    assert set(env.fetched) == {k for k, _ in expected}
    assert len(env.fetched) == len(expected)
    env.fetched.clear()
    expected_ears = tuple(sorted((k,v) for k,v in values.items() if k.startswith('DEBILGI_THOUGHT')))
    assert asked._ears() == expected_ears
    assert set(env.fetched) == {k for k, _ in expected_ears}
    assert len(env.fetched) == len(expected_ears)
    # Values remain exact strings, including empty/mixed case/whitespace.
    env['PATH'] = 'changed'
    assert read_once._settings() == expected and asked._ears() == expected_ears
    env['DEBILGI_THOUGHT_X'] = '0'; env['DEBILGI_Z'] = 'new'
    assert read_once._settings() != expected and asked._ears() != expected_ears
    del env['DEBILGI_THOUGHT_X']
    assert 'DEBILGI_THOUGHT_X' not in dict(asked._ears())


def test_matching_key_removed_during_iteration_keeps_lookup_failure(monkeypatch):
    class ConcurrentRemoval(CountingEnvironment):
        def __iter__(self):
            # Both old Mapping.items() and new code have live per-key lookup.
            yield 'DEBILGI_THOUGHT_GONE'
    env = ConcurrentRemoval({})
    monkeypatch.setattr(read_once.os, 'environ', env)
    with pytest.raises(KeyError):read_once._settings()
    with pytest.raises(KeyError):asked._ears()
    assert env.fetched == ['DEBILGI_THOUGHT_GONE', 'DEBILGI_THOUGHT_GONE']


def test_read_once_dynamic_flag_invalidation_and_unrelated_change_keeps_key(monkeypatch):
    monkeypatch.setenv('DEBILGI_THOUGHT_HEARD', '0')
    monkeypatch.setenv('DEBILGI_THOUGHT_GROW', '0')
    monkeypatch.setenv('DEBILGI_THOUGHT_SPEED_TEST', 'first')
    calls=[]
    @read_once.read_once
    def parse(text):
        calls.append(text)
        return read_once.os.environ['DEBILGI_THOUGHT_SPEED_TEST']
    assert parse('same-text') == 'first'
    monkeypatch.setenv('UNRELATED_SPEED_TEST', 'anything')
    assert parse('same-text') == 'first' and len(calls)==1
    monkeypatch.setenv('DEBILGI_THOUGHT_SPEED_TEST', 'second')
    assert parse('same-text') == 'second' and len(calls)==2
    monkeypatch.setenv('DEBILGI_THOUGHT_SPEED_TEST', 'first')
    assert parse('same-text') == 'first' and len(calls)==2


def test_read_once_concurrent_server_contexts_remain_distinct(monkeypatch):
    monkeypatch.setenv('DEBILGI_THOUGHT_HEARD', '0')
    monkeypatch.setenv('DEBILGI_THOUGHT_GROW', '0')
    together=Barrier(2)
    @read_once.read_once
    def parse(text):
        return own_talk._SERVER.get()
    def run(guild):
        with own_talk.heard_on(guild):
            together.wait(timeout=5)
            return parse('same-text'),parse('same-text')
    with ThreadPoolExecutor(max_workers=2) as pool:
        a=pool.submit(run,17);b=pool.submit(run,23)
        assert a.result(timeout=5)==(17,17)
        assert b.result(timeout=5)==(23,23)


def test_asked_lesson_path_mtime_and_thought_flags_still_feed_learner(tmp_path,monkeypatch):
    path=tmp_path/'lesson.txt';path.write_text('@ 100 сто\n',encoding='utf8')
    monkeypatch.setenv(asked.ENV_LESSON,str(path))
    monkeypatch.setenv('DEBILGI_THOUGHT_SPEED_TEST','first')
    calls=[]
    def learnt(*key):calls.append(key);return key
    monkeypatch.setattr(asked,'_learnt',learnt)
    first=asked.lesson()
    assert first[0]==path and first[1]==path.stat().st_mtime_ns
    assert dict(first[2])['DEBILGI_THOUGHT_SPEED_TEST']=='first'
    monkeypatch.setenv('DEBILGI_THOUGHT_SPEED_TEST','second')
    second=asked.lesson()
    assert first[:2]==second[:2] and first[2]!=second[2]
    old_stamp=path.stat().st_mtime_ns
    os.utime(path,ns=(old_stamp,old_stamp+1_000_000_000))
    edited=asked.lesson()
    assert edited[0]==path and edited[1]!=second[1] and edited[2]==second[2]
    path2=tmp_path/'other.txt';path2.write_text('@ 1000 тысяча\n',encoding='utf8')
    monkeypatch.setenv(asked.ENV_LESSON,str(path2))
    third=asked.lesson()
    assert third[0]==path2 and third[1]==path2.stat().st_mtime_ns
    assert len(calls)==4
