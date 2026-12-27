"""One fixed training run may reuse exact dictionary operations, never answers."""
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from debilgi.language import aftermath, morphology, who_saw


def test_exact_forms_case_features_and_scope_exit(monkeypatch):
    monkeypatch.setenv('DEBILGI_THOUGHT_WHOLE_LINE','0')
    examples=(('стол',{'case':'genitive','number':'singular'}),
              ('Стол',{'case':'genitive','number':'singular'}),
              ('сад',{'number':'singular','case':'prepositional'}),
              ('стол',{'case':'dative','number':'plural'}))
    want=[aftermath.DEFAULT_MORPHOLOGY.inflect(w,**f) for w,f in examples]
    with aftermath._lesson_inflections() as memo:
        assert [aftermath._inflect(w,**f) for w,f in examples]==want
        assert [aftermath._inflect(w,**f) for w,f in examples]==want
        assert memo.requests==8 and memo.misses==4 and memo.hits==4 and memo.bypasses==0
        assert memo.peak_entries==4
        # Raw argument order is preserved in identity, not normalized away.
        w,f=examples[0];swapped=dict(reversed(tuple(f.items())))
        assert aftermath._inflect(w,**swapped)==want[0]
        assert memo.misses==5
    assert not memo.kept and memo.state is None
    assert aftermath._LESSON_INFLECTIONS.get() is None
    with aftermath._lesson_inflections() as next_memo:
        assert aftermath._inflect(*examples[0][:1],**examples[0][1])==want[0]
        assert next_memo.misses==1 and next_memo.hits==0


def test_changed_effective_flag_analyzer_and_grammar_mapping_invalidate(monkeypatch):
    morph=aftermath.DEFAULT_MORPHOLOGY
    monkeypatch.setenv('DEBILGI_THOUGHT_WHOLE_LINE','0')
    with aftermath._lesson_inflections() as memo:
        key={'case':'genitive','number':'singular'}
        old=morph.inflect('стол',**key)
        assert aftermath._inflect('стол',**key)==old
        assert aftermath._inflect('стол',**key)==old and memo.hits==1
        monkeypatch.setenv('DEBILGI_THOUGHT_WHOLE_LINE','1')
        assert aftermath._inflect('стол',**key)==morph.inflect('стол',**key)
        assert memo.invalidations==1 and memo.misses==2
        with monkeypatch.context() as change:
            change.setitem(morphology.CASE_GRAMMEMES,'genitive','datv')
            assert aftermath._inflect('стол',**key)==morph.inflect('стол',**key)
            assert memo.misses==3  # changed effective translation, not an old answer
        with monkeypatch.context() as change:
            change.setattr(morph,'_analyzer',None)
            assert aftermath._inflect('стол',**key) is None
            assert aftermath._inflect('стол',**key) is None
            assert memo.hits==2 and memo.invalidations==2
        assert aftermath._inflect('стол',**key)==morph.inflect('стол',**key)
        assert memo.invalidations==3


def test_nonstandard_inflect_implementation_bypasses_local_reuse(monkeypatch):
    calls=[]
    def custom(word,**features):
        calls.append((word,features));return str(len(calls))
    monkeypatch.setattr(aftermath.DEFAULT_MORPHOLOGY,'inflect',custom)
    with aftermath._lesson_inflections() as memo:
        assert aftermath._inflect('opaque',case='genitive')=='1'
        assert aftermath._inflect('opaque',case='genitive')=='2'
        assert memo.bypasses==2 and memo.hits==0 and not memo.kept


def test_training_contexts_are_independent_in_concurrent_threads():
    barrier=Barrier(2)
    def run(word):
        with aftermath._lesson_inflections() as memo:
            before=aftermath._inflect(word,case='genitive')
            barrier.wait(timeout=5)
            assert aftermath._inflect(word,case='genitive')==before
            return memo.misses,memo.hits,memo.peak_entries
    with ThreadPoolExecutor(max_workers=2) as pool:
        a=pool.submit(run,'стол');b=pool.submit(run,'книга')
        assert a.result(timeout=5)==(1,1,1)
        assert b.result(timeout=5)==(1,1,1)
    assert aftermath._LESSON_INFLECTIONS.get() is None


def test_scope_only_around_developer_lesson_and_reset_on_failure(tmp_path,monkeypatch):
    path=tmp_path/'case.txt';path.write_text('# no examples\n',encoding='utf8')
    seen=[]
    def learn(cases):
        seen.append(aftermath._LESSON_INFLECTIONS.get())
        aftermath._inflect('стол',case='genitive')
        aftermath._inflect('стол',case='genitive')
        return who_saw.Lesson()
    monkeypatch.setattr(who_saw,'learn',learn)
    # Call the real loader body without its existing lru_cache/aside wrappers.
    original=who_saw._learnt.__wrapped__.__wrapped__
    assert original(path,path.stat().st_mtime_ns)==who_saw.Lesson()
    assert seen[0] is not None and seen[0].hits==1 and not seen[0].kept
    assert aftermath._LESSON_INFLECTIONS.get() is None
    with pytest.raises(RuntimeError):
        with aftermath._lesson_inflections() as memo:
            aftermath._inflect('стол',case='genitive')
            raise RuntimeError('interrupt')
    assert not memo.kept and aftermath._LESSON_INFLECTIONS.get() is None


def test_fixed_form_cache_is_bounded_without_reusing_different_arguments(monkeypatch):
    monkeypatch.setattr(aftermath,'_MAX_LESSON_FORMS',1)
    with aftermath._lesson_inflections() as memo:
        for word in ('стол','книга','книга','стол'):
            assert aftermath._inflect(word,case='genitive')==aftermath.DEFAULT_MORPHOLOGY.inflect(word,case='genitive')
        assert memo.peak_entries==1 and memo.misses==3 and memo.hits==1



def test_same_class_replacement_and_original_private_method_override_are_never_memoized(monkeypatch):
    trusted=aftermath.DEFAULT_MORPHOLOGY._analyzer
    assert trusted is not None and trusted is aftermath._TRUSTED_ANALYZER
    # The same real analyzer class, with its own parser units and a stateful
    # private _inflect override. Type alone would not establish purity.
    replacement=type(trusted)()
    actual=replacement._inflect
    calls=[]
    def stateful(form,required):
        calls.append((form.word,required))
        return actual(form,required)
    monkeypatch.setattr(replacement,'_inflect',stateful)
    with monkeypatch.context() as change:
        change.setattr(aftermath.DEFAULT_MORPHOLOGY,'_analyzer',replacement)
        with aftermath._lesson_inflections() as memo:
            a=aftermath._inflect('стол',case='genitive')
            b=aftermath._inflect('стол',case='genitive')
            assert a==b and len(calls)==2
            assert memo.bypasses==2 and memo.hits==0 and not memo.kept
    # Also disallow an altered private method of the actual trusted instance.
    actual_trusted=trusted._inflect;calls.clear()
    def altered(form,required):
        calls.append(form.word)
        return actual_trusted(form,required)
    with monkeypatch.context() as change:
        change.setattr(trusted,'_inflect',altered)
        with aftermath._lesson_inflections() as memo:
            aftermath._inflect('стол',case='genitive')
            aftermath._inflect('стол',case='genitive')
            assert len(calls)==2 and memo.bypasses==2 and memo.hits==0
    with aftermath._lesson_inflections() as memo:
        aftermath._inflect('стол',case='genitive')
        aftermath._inflect('стол',case='genitive')
        assert memo.misses==1 and memo.hits==1



def test_copied_context_cannot_refill_closed_training_memo():
    from contextvars import copy_context
    with aftermath._lesson_inflections() as memo:
        expected=aftermath._inflect('стол',case='genitive')
        kept_context=copy_context()
        assert memo.kept
    assert not memo.active and not memo.kept
    hits=memo.hits
    assert kept_context.run(aftermath._inflect,'стол',case='genitive')==expected
    assert kept_context.run(aftermath._inflect,'книга',case='genitive')==aftermath.DEFAULT_MORPHOLOGY.inflect('книга',case='genitive')
    assert memo.hits==hits and memo.bypasses==2 and not memo.kept
