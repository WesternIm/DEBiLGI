"""Exact numeric clock-phase literal; no civil date, zone or duration inferred."""
from __future__ import annotations
from dataclasses import dataclass
from fractions import Fraction
from math import lcm
import re

# One token for digit-leading colon expressions, even malformed. Do not
# silently turn HH:MM:SS into HH:MM plus another integer.
TOKEN=re.compile(r"[+-]?\d+(?::\d*(?:[.,]\d+)?)+|[+-]?\d+/\d+|[+-]?\d+(?:[.,]\d+)?|[^\W\d_]+(?:-[^\W\d_]+)*")
_CLOCK=re.compile(r"(\d{1,2}):(\d{2})(?::(\d{2})(?:[.,](\d+))?)?")


@dataclass(frozen=True,slots=True)
class ClockLiteral:
    text:str
    start:int
    end:int
    seconds:Fraction
    seconds_explicit:bool
    fractional_places:int


def literal(text:str,start:int=0)->ClockLiteral|None:
    m=_CLOCK.fullmatch(text)
    if m is None:return None
    h,v,s,d=m.groups()
    if int(h)>=24 or int(v)>=60 or s is not None and int(s)>=60:return None
    if d is not None and len(d)>18:return None  # explicit bounded exact input, never round
    seconds=Fraction(int(h)*3600+int(v)*60+int(s or "0"))
    if d:seconds+=Fraction(int(d),10**len(d))
    return ClockLiteral(text,start,start+len(text),seconds,s is not None,len(d or ""))


def format_phase(seconds:Fraction,*,include_seconds:bool=False)->str:
    """Exact unanchored phase rendering. Caller supplies supported period."""
    if type(seconds) is not Fraction or seconds<0:raise ValueError("exact nonnegative phase")
    whole=seconds.numerator//seconds.denominator
    frac=seconds-whole
    h,remainder=divmod(whole,3600);m,s=divmod(remainder,60)
    if not include_seconds and not s and not frac:return f"{h}:{m:02d}"
    out=f"{h}:{m:02d}:{s:02d}"
    if not frac:return out
    # A finite decimal only if exact; otherwise retain rational residue.
    den=frac.denominator;digits=0
    while den%2==0:den//=2;digits+=1
    fives=0
    while den%5==0:den//=5;fives+=1
    places=max(digits,fives)
    if den!=1 or places>18:return f"{out} + {frac} с"
    value=frac*10**places
    return f"{out}.{value.numerator:0{places}d}"


def phase_ticks(period:Fraction,*operands:Fraction):
    """Common exact rational tick scale; reject unsafe size, not round."""
    if type(period) is not Fraction or period<=0 or any(type(v) is not Fraction for v in operands):return None
    if any(v.denominator.bit_length()>63 for v in (period,*operands)):return None
    denominator=lcm(period.denominator,*(v.denominator for v in operands))
    if denominator.bit_length()>63:return None
    base=period*denominator
    if base.denominator!=1 or base.numerator.bit_length()>63:return None
    ticks=tuple(v*denominator for v in operands)
    if any(v.denominator!=1 or abs(v.numerator).bit_length()>63 for v in ticks):return None
    return base.numerator,denominator,tuple(v.numerator for v in ticks)
