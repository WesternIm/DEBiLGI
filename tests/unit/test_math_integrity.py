"""Reproduced native mathematical integrity regressions; exact proof, not samples."""
from fractions import Fraction
from math import prod

import pytest

from debilgi.config import THOUGHT_FLAGS
from debilgi.reckoning import heaps, hours, measures, shares, signs
from debilgi.reckoning.heaps import Tree, WAYS, Way, unlike


@pytest.fixture(autouse=True)
def flags(monkeypatch):
    for flag in THOUGHT_FLAGS:
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{flag}","1")


@pytest.mark.parametrize("reverse",[False,True])
def test_exact_consistent_and_inconsistent_unit_components(reverse):
    edges=["В метре 100 сантиметров.","В сантиметре 10 миллиметров.","В метре 1000 миллиметров."]
    bad=[*edges[:2],"В метре 999 миллиметров."]
    unrelated=["В килограмме 1000 граммов.","В килограмме 999 граммов."]
    def ladder(rows):return measures.ladder(tuple(reversed(rows)) if reverse else rows)
    coherent=ladder((*edges,*unrelated))
    assert coherent.goes("метр","миллиметр")==1000
    assert coherent.goes("миллиметр","метр")==Fraction(1,1000)
    assert coherent.goes("килограмм","грамм") is None
    assert coherent.goes("метр","грамм") is None
    contradictory=ladder(bad)
    assert contradictory.goes("метр","миллиметр") is None
    assert contradictory.goes("миллиметр","метр") is None
    assert contradictory.goes("метр","сантиметр") is None
    duplicate=ladder(("В метре 100 сантиметров.","В метре 99 сантиметров."))
    assert duplicate.goes("метр","сантиметр") is None
    assert duplicate.goes("сантиметр","метр") is None
    assert set(duplicate.rates("метр","сантиметр"))=={Fraction(99),Fraction(100)}
    repeated=ladder((edges[0],edges[0]))
    assert repeated.rates("метр","сантиметр")== (Fraction(100),)
    assert repeated.goes("метр","сантиметр")==100


def test_actual_measure_answer_does_not_overwrite_conflicting_ratio_and_calendar_direct_value():
    assert measures.answered("Сколько сантиметров в 1 метре?")=="100 сантиметров."
    assert measures.answered("Сколько сантиметров в 1 метре?",["В метре 99 сантиметров."]) is None
    known=hours.Times(("В январе 31 день.","В январе 30 дней."))
    assert known._long("январь",2024) is None
    valid=hours.Times(("В январе 31 день.","В январе 31 день."))
    assert valid._long("январь",2024)==31
    fractional=hours.Times(("В январе 31,5 дня.",))
    assert fractional._long("январь",2024) is None


def test_exact_formatting_long_terminating_decimal_no_truncation_and_native_answer():
    f=Fraction(1,2**64)
    assert shares.told(f)==f"1/{2**64}"
    assert shares.told(-f)==f"-1/{2**64}"
    assert shares.told(Fraction(1,10**6))=="0,000001"
    assert shares.told(Fraction(1,10**7))=="1/10000000"
    assert shares.told(Fraction(-5,4),"1.25")=="-1.25"
    assert shares.told(Fraction(5,4),"1/2")=="5/4"
    assert shares.answered("Вычислите 2 ^ (0 - 64)")==f"2 ^ (0 - 64) = 1/{2**64}"


@pytest.mark.parametrize("base,degree",[(Fraction(10**6),10),(Fraction(123456,789),7),
                                         (Fraction(-11,13),5),(Fraction(-3,5),4),(Fraction(1,2**31),17)])
def test_registered_root_exact_inverse_of_own_native_power(base,degree):
    power,root=shares.SIGN_WAYS[-2:]
    got=power(base,degree)
    assert got is not None
    assert root(got,degree)==(abs(base) if degree%2==0 else base)
    assert root(Fraction(2),2) is None
    assert root(Fraction(-8),2) is None
    assert root(Fraction(-8),3)==-2
    assert root(Fraction(1,2**200+123),1)==Fraction(1,2**200+123)
    assert root(Fraction(5),0) is None
    assert root(Fraction(5),Fraction(3,2)) is None


def test_finite_masked_sample_agreement_is_not_equivalence_and_ac_is_exact():
    u=Tree("u");less=WAYS[1];plus=WAYS[0];times=WAYS[2]
    a=Tree(way=less,left=u,right=Tree("100"));b=Tree(way=less,left=u,right=Tree("101"))
    assert a({"u":105})==5 and b({"u":105})==4 and len(unlike((a,b)))==2
    x,y,z=map(Tree,"xyz")
    def op(w,l,r):return Tree(way=w,left=l,right=r)
    for w in (plus,times):
        p=op(w,op(w,x,y),z);q=op(w,z,op(w,y,x))
        assert len(unlike((p,q)))==1
    assert len(unlike((op(less,x,y),op(less,y,x))))==2
    w1=Way(lambda a,b:a+b,"same");w2=Way(lambda a,b:a-b,"same")
    assert len(unlike((op(w1,x,y),op(w2,x,y))))==2  # same made label isn't same executable op
    assert heaps.find([({"a":2,"b":2},4)],2) is None


def test_native_integer_equations_unique_solution_certified_not_bounded_scan():
    # Opaque learned sign labels/Way identity can be varied without changing
    # algebra; no grammar or answer patterns are part of the root checker.
    learned=signs.Signs(same="=",means=dict(zip(("+","-","*","/"),WAYS,strict=True)))
    formula="(x * x) + 500 = x * 501"
    left,right=learned.sides(formula)
    assert all(left({"x":n})==right({"x":n}) for n in (1,500))
    assert learned.reckon(formula) is None
    assert learned.reckon("x + x = 1000")==500  # unique beyond old 400 scan
    assert learned.reckon("x * x = 9")==3  # nonnegative heaps, not signed rational
    assert learned.reckon("(x - 1) * (x - 2) = 0")==2  # x=1 undefined in native heap domain
    assert learned.reckon("20 / x = 4")==5
    assert learned.reckon("x * 0 = 0") is None
    assert learned.reckon("x / x = 1") is None


def test_actual_rational_equation_samples_do_not_claim_complete_roots():
    # All 7 historical fitting probes lie on a perfect apparent straight line,
    # yet the original native parsed expression has at least two known roots.
    probes=(1,10,24,40,66,-12,-31)
    target=prod(7-n for n in probes)
    factors=" * ".join(f"(7 * x - {n})" if n>0 else f"(7 * x + {-n})" for n in probes)
    text=f"x * ({target} - ({factors})) = 0"
    known=shares.lesson().signs
    left=known.tree(shares.tokens(text.split("=")[0]));right=known.tree(shares.tokens("0"))
    assert all(known.worth(left,{"x":Fraction(i)})==0 for i in (0,1))
    assert known.solved(left,right) is None
    assert shares.answered("Решите уравнение "+text) is None
    assert shares.answered("Решите уравнение x² - 9x + 20 = 0")=="x = 4 или x = 5"
    assert shares.answered("Решите уравнение x² = 9")=="x = -3 или x = 3"
    assert shares.answered("Решите уравнение x² = 2") is None
    assert shares.answered("Решите уравнение 3x = 8")=="x = 8/3"
    assert shares.answered("Решите уравнение 1 / x = 2")=="x = 0,5"
