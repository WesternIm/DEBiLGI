"""Exact clock reference, distinct from observation wall time and media time."""
from __future__ import annotations
from dataclasses import dataclass
from fractions import Fraction
from debilgi.reckoning.temporal_coordinate import Instant, MixedRadix


@dataclass(frozen=True,slots=True)
class ClockReference:
    domain:tuple[str,...]
    seconds_per_tick:Fraction
    reference_tick:int|None=None
    reference_instant:Instant|None=None

    def __post_init__(self):
        if (type(self.domain) is not tuple or not self.domain or any(type(v) is not str or not v for v in self.domain) or
                type(self.seconds_per_tick) is not Fraction or self.seconds_per_tick<=0 or
                (self.reference_tick is None)!=(self.reference_instant is None) or
                self.reference_tick is not None and (type(self.reference_tick) is not int or type(self.reference_instant) is not Instant)):
            raise ValueError("exact clock domain/rate and optional actual reference required")

    def difference(self,first:int,second:int)->Fraction:
        if type(first) is not int or type(second) is not int:raise ValueError("integer ticks")
        return (second-first)*self.seconds_per_tick

    def shift_ticks(self,tick:int,seconds:Fraction)->int|None:
        if type(tick) is not int or type(seconds) is not Fraction:raise ValueError("exact elapsed seconds required")
        delta=seconds/self.seconds_per_tick
        return tick+delta.numerator if delta.denominator==1 else None

    def at_instant(self,tick:int)->Instant|None:
        if self.reference_instant is None:return None
        microseconds=self.difference(self.reference_tick,tick)*1_000_000
        return self.reference_instant.shift(microseconds.numerator) if microseconds.denominator==1 else None

    def tick_at(self,instant:Instant)->int|None:
        if self.reference_instant is None:return None
        if type(instant) is not Instant:raise ValueError("exact instant")
        return self.shift_ticks(self.reference_tick,Fraction(self.reference_instant.difference(instant),1_000_000))

    def coordinate(self,tick:int,radix:MixedRadix):
        return radix.unflatten(tick)


@dataclass(frozen=True,slots=True)
class TemporalReference:
    """Actual media tick, recorded host instant, and distinct domain.

    A media reference has no inferred absolute anchor. A still may have no
    media tick or rate; this never makes the host observation its capture.
    """
    source_reference:str
    clock:ClockReference|None
    tick:int|None
    observed_at:Instant

    def __post_init__(self):
        if (type(self.source_reference) is not str or not self.source_reference or type(self.observed_at) is not Instant or
                (self.clock is None)!=(self.tick is None) or self.clock is not None and
                (type(self.clock) is not ClockReference or type(self.tick) is not int)):
            raise ValueError("exact observed clock reference")

    def difference(self,other:TemporalReference)->Fraction|None:
        if type(other) is not TemporalReference:raise ValueError("exact time reference")
        if self.clock is None or other.clock is None or self.clock!=other.clock:return None
        return self.clock.difference(self.tick,other.tick)
