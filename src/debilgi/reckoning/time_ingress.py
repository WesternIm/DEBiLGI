"""Opt-in typed projections over existing acquired time-language tools.

A recognised but underdetermined temporal goal must not fall through to
another projection. Civil labels, relative durations and finite named rows
are distinct domains. No new vocabulary lesson, phrase-answer list or clock.
"""
from __future__ import annotations
from dataclasses import dataclass
from datetime import date, timedelta
from fractions import Fraction
import re
from zoneinfo import ZoneInfo

from debilgi.reckoning import rounds, hours, measures
from debilgi.reckoning.temporal_coordinate import Instant, MixedRadix, NamedCycle
from debilgi.reckoning.time_literal import phase_ticks, format_phase


@dataclass(frozen=True,slots=True)
class Projection:
    status:str
    projection:str
    answer:str
    kernel:str
    source:str


def _unknown(projection,source,why):
    return Projection("unresolved",projection,"Я не знаю: "+why+".","scope_guard",source)


def _of(month):
    """«январь» → «января», asked of the forms he knows."""
    form=measures.so_many(Fraction(2),month).split()[-1]
    return form if form!=month else month


def _words(text):
    return tuple(measures.lemma(t)[0] for t in rounds._TOKEN.findall(text) if t[0].isalpha())


class _Rows(rounds.Rows):
    def __init__(self):
        super().__init__()
        self.conflicts=set()
    def tell(self,first,then):
        a,b=self.one(first,True),self.one(then,True)
        if a is not None and b is not None and a!=b:
            if a in self.after and self.after[a]!=b:
                self.conflicts.update((a,b,self.after[a]))
            else:self.after[a]=b


def _calendar_rows(held,lines=()):
    rows=_Rows()
    for line in (*held[1],*lines):held[0].told(line,rows)
    return rows


def _cycle(rows,anchor,step):
    cycle=NamedCycle.from_rows(rounds.Rows(after=dict(rows.after)),anchor)
    if cycle is None or rows.conflicts.intersection(cycle.names):return None
    return cycle.at(MixedRadix((len(cycle.names),)).unflatten(step))


# Standard typed civil projections, not utterances or calendar label answers.
# These are units of the existing measured calendar and hour ladder.
_FIELDS={
    frozenset(("день","неделя")):"weekday",
    frozenset(("день","месяц")):"day_of_month",
    frozenset(("месяц",)):"month",
    frozenset(("год",)):"year",
    frozenset(("час",)):"clock",
}
_UNITS=frozenset().union(*_FIELDS,("день",))
# Anchor labels already used by native rounds.by_the_clock and hours.Times.
_ANCHORS={"weekday":"понедельник","month":"январь"}


def project(text,before=(),*,clock_at=None,calendar_zone=None):
    if "?" not in text:return None
    inside,asked=rounds._split(text)
    if "?" not in asked:return None
    held=rounds.lesson();ht=hours.lesson()
    if held is None:return None
    knows,_=held
    words=_words(asked)
    # Only an explicit temporal unit projection and acquired relative words
    # can select a civil clock field. Unknown nouns are not projected away.
    units=frozenset(words)&_UNITS
    dated=re.search(r"\d{4}\s+год",asked) is not None
    if dated and units-{"год"} in _FIELDS:units-={"год"}  # («1 января 2027 |года|»: said of the date)
    fields=_FIELDS.get(units)
    # A fully stated Gregorian date is a different source from event clock.
    # Reuse the existing hours date reader and the same civil projection.
    if fields in {"weekday","day_of_month","month","year"} and ht is not None and not inside and any(w in rounds._ASKS for w in words):
        stated=hours.heard(asked,ht[1],exact_literals=True)
        if (len(stated.points)==1 and stated.points[0][0]=="date" and stated.points[0][2] is not None and
                not stated.lengths and not stated.literal_errors and stated.things<=_UNITS):
            _,ordinal,year=stated.points[0]
            nums=re.findall(r"\d+",asked)
            if re.search(r"\d[.,:]\d",asked) or len(nums)!=2 or not 1<=int(nums[0])<=31 or int(nums[1])!=year:
                return _unknown(fields,"stated_date","не установлены точные числовые параметры даты")
            try:day=date(year,1,1)+timedelta(days=int(ordinal)-1)
            except (ValueError,OverflowError):return _unknown(fields,"stated_date","не определена дата")
            if fields in _ANCHORS:
                rows=_calendar_rows(held);anchor=rows.one(_ANCHORS[fields])
                value=_cycle(rows,anchor,day.weekday() if fields=="weekday" else day.month-1) if anchor else None
                if value is None:return _unknown(fields,"stated_date","не установлен однозначный календарный цикл")
                v=rows.spelled.get(value,value).capitalize()+"."
                return Projection("ready",fields,v,"civil_date+NamedCycle+MixedRadix","stated_date")
            return Projection("ready",fields,str(day.day if fields=="day_of_month" else day.year)+".","civil_date","stated_date")
    if ht is not None and not inside and any(w in rounds._ASKS for w in words):
        # («Какое число будет через 45 дней после 20 января 2027 года?»)
        far=hours.heard(asked,ht[1],exact_literals=True)
        way=knows.moved(frozenset(w for w in words if knows.moved(frozenset((w,)),1) in (1,-1)),1)
        if (len(far.points)==len(far.lengths)==1 and far.points[0][0]=="date" and far.points[0][2] is not None
                and far.unit is None and not far.literal_errors and far.lengths[0]%1440==0 and way in (1,-1)):
            try:end=date(far.points[0][2],1,1)+timedelta(days=int(far.points[0][1])-1+way*int(far.lengths[0]//1440))
            except (ValueError,OverflowError):return _unknown("civil_day","stated_date","не определена дата")
            rows=_calendar_rows(held)
            if {"день","неделя"}<=set(words):
                anchor=rows.one(_ANCHORS["weekday"]);value=_cycle(rows,anchor,end.weekday()) if anchor else None
                return value and Projection("ready","weekday",rows.spelled.get(value,value).capitalize()+".","civil_date+NamedCycle","stated_date")
            anchor=rows.one(_ANCHORS["month"]);value=_cycle(rows,anchor,end.month-1) if anchor else None
            if value and "число" in words:
                name=_of(value)
                return Projection("ready","civil_day",f"{end.day} {name} {end.year} года.","civil_date","stated_date")
    if not inside and units=={"день"} and any(w in rounds._ASKS for w in words) and knows.moved(frozenset(words)-units,None) is not None:
        # («Сегодня вторник. Какой день будет послезавтра?»: what was told says which)
        return None if rounds.answered(text,before) else _unknown("civil_day","event_clock","не указан вид календарного дня")
    if fields and not inside and any(w in rounds._ASKS for w in words) and not re.search(r"\d",asked):
        rest=frozenset(words)-units
        step=knows.moved(rest,None)
        # Existing hour lesson supplies the question-role vocabulary, and
        # rounds wall-clock source already exposes the exact current clock.
        clock_words=frozenset(w for line in rounds.by_the_clock(clock_at,zone=calendar_zone)
                              if ht is not None and hours.heard(line,ht[1],exact_literals=True).points for w in _words(line)) if clock_at is not None and calendar_zone else frozenset()
        clock_goal=fields=="clock" and bool(rest&clock_words) and rest<=clock_words|rounds._ASKS
        if (fields!="clock" and step is not None) or (clock_goal and step in (None,0)):
            # A previous actual premise naming a relative temporal anchor
            # must not be overwritten by the event clock.
            prior_rows=_calendar_rows(held)
            for prior in before[-rounds._BACK:]:
                for line in rounds._SENTENCES.split(prior):
                    if "?" in line:continue
                    observed=rounds._said(line,prior_rows)
                    if observed and len(observed.things)==1 and observed.many is None and observed.words and knows.moved(observed.words,None) is not None:
                        return _unknown(fields,"prior_and_event_clock","есть другая временная опора")
                    if fields=="clock" and ht is not None:
                        point=hours.heard(line,ht[1],exact_literals=True)
                        if point.points and not point.things:
                            return _unknown(fields,"prior_and_event_clock","есть другая временная опора")
            if clock_at is None or calendar_zone is None:
                return _unknown(fields,"event_clock","нет привязки часов")
            try:
                local=Instant.from_datetime(clock_at).to_datetime().astimezone(ZoneInfo(calendar_zone))
                day=local.date()+timedelta(days=step or 0)
            except (ValueError,KeyError,OverflowError):return _unknown(fields,"event_clock","не определена дата")
            rows=_calendar_rows(held)
            if fields in _ANCHORS:
                anchor=rows.one(_ANCHORS[fields])
                if anchor is None:return _unknown(fields,"event_clock","не установлен календарный цикл")
                value=_cycle(rows,anchor,day.weekday() if fields=="weekday" else day.month-1)
                if value is None:return _unknown(fields,"event_clock","не установлен однозначный цикл")
                v=rows.spelled.get(value,value).capitalize()+"."
                return Projection("ready",fields,v,"Instant+NamedCycle+MixedRadix","event_clock")
            if fields=="day_of_month":v=str(day.day)+"."
            elif fields=="year":v=str(day.year)+"."
            else:v=f"{local.hour}:{local.minute:02d}."
            return Projection("ready",fields,v,"Instant","event_clock")
    # Exact local cycle only from actually stated relations, not a fixed
    # category list or overwrite of conflicting successor claims.
    if inside:
        rows=_calendar_rows(held,inside)
        said=rounds._said(asked,rows)
        if said is not None and len(said.things)==1:
            anchor=rows.one(said.things[0]);moved=knows.moved(said.words,said.many)
            if anchor is not None and moved is not None:
                cycle=NamedCycle.from_rows(rounds.Rows(after=dict(rows.after)),anchor)
                if cycle is not None:
                    value=_cycle(rows,anchor,moved)
                    if value is None:return _unknown("named_cycle","stated_rows","противоречивый цикл")
                    return Projection("ready","named_cycle",rows.spelled.get(value,value).capitalize()+".","NamedCycle+MixedRadix","stated_rows")
                connected={anchor}
                while True:
                    more={v for a,b in rows.after.items() if a in connected or b in connected for v in (a,b)}
                    if more<=connected:break
                    connected|=more
                if connected&rows.conflicts or any(sum(v==n for v in rows.after.values())>1 for n in connected):
                    return _unknown("named_cycle","stated_rows","противоречивый порядок")
    if ht is None:return None
    teacher,times=ht
    # Explicit two date labels and a measured day count; date ordinals are
    # calendar coordinates, not UTC elapsed seconds. Different years allowed.
    request=hours.heard(asked,times,exact_literals=True)
    narrative=[hours.heard(line,times,exact_literals=True) for line in inside]
    # Full malformed clock token is never split into ordinary integers.
    # Refuse only an actually time-directed request, not unrelated math.
    if any(line.literal_errors for line in (*narrative,request)) and (
            request.points or request.lengths or request.unit is not None or fields=="clock" or
            any(line.points for line in narrative)):
        return _unknown("clock_literal","stated_operands","не установлены допустимые координаты")
    if len(request.points)==2 and request.unit is not None and not request.lengths:
        a,b=request.points
        interval_goal=teacher.way(request,frozenset(),{"apart":Fraction(1)})=="apart"
        if interval_goal and a[0]==b[0]=="date" and a[2] is not None and b[2] is not None and measures.lemma(request.unit)[0]=="день":
            nums=re.findall(r"\d+",asked)
            if len(nums)!=4 or not 1<=int(nums[0])<=31 or not 1<=int(nums[2])<=31 or int(nums[1])!=a[2] or int(nums[3])!=b[2]:
                return _unknown("calendar_interval","stated_dates","не установлены точные числовые параметры дат")
            try:
                first=date(a[2],1,1)+timedelta(days=int(a[1])-1)
                last=date(b[2],1,1)+timedelta(days=int(b[1])-1)
            except (ValueError,OverflowError):return _unknown("calendar_interval","stated_dates","не определены даты")
            if last<first:return _unknown("calendar_interval","stated_dates","не определён порядок")
            return Projection("ready","calendar_interval",measures.so_many(Fraction((last-first).days),request.unit)+".","civil_date_difference","stated_dates")
        if interval_goal and a[0]==b[0]=="clock" and b[1]<a[1]:
            # Unanchored phase interval: nearest forward only, explicitly
            # conditional, with exact rational tick scale from actual operands.
            unit=times.minutes(request.unit);day=times.minutes("сутки") or times.minutes("день")
            if unit and day is not None and day>0 and a[1]<day and b[1]<day:
                scale=phase_ticks(day*60,a[1]*60,b[1]*60)
                if scale is not None:
                    period,den,(x,y)=scale;radix=MixedRadix((period,))
                    delta=radix.difference(radix.unflatten(x),radix.unflatten(y+period))
                    v=measures.so_many(Fraction(delta,den*60)/unit,request.unit)
                    return Projection("conditional","clock_interval","Если до ближайшего следующего времени, "+v+".","MixedRadix","stated_clock_phases")
            return _unknown("clock_interval","stated_clock_phases","не определены дни или точная шкала")
        if interval_goal and a[0]==b[0]=="clock" and b[1]>=a[1]:
            # Same-cycle claimed distance is conditional if actual days not
            # supplied. Preserve old ordinary-minute scope unless seconds or
            # fractions require a more exact representation.
            if any(v.seconds_explicit for v in request.clock_literals):
                unit=times.minutes(request.unit);day=times.minutes("сутки") or times.minutes("день")
                if unit and day is not None and a[1]<day and b[1]<day:
                    scale=phase_ticks(day*60,a[1]*60,b[1]*60)
                    if scale is not None:
                        period,den,(x,y)=scale;radix=MixedRadix((period,))
                        delta=radix.difference(radix.unflatten(x),radix.unflatten(y))
                        v=measures.so_many(Fraction(delta,den*60)/unit,request.unit)
                        return Projection("conditional","clock_interval","Если в пределах одного цикла, "+v+".","MixedRadix","stated_clock_phases")
    # Existing ladder detects exact incompatible local and shipped day rates.
    # Never silently use a 24-hour civil cycle after conflicting supplied unit.
    if inside:
        known=times.minutes("сутки") or times.minutes("день")
        stated=measures.ladder(inside)
        day_names=measures.names("сутки")|measures.names("день")
        hour_names=measures.names("час")
        edges={(a,b) for a,bs in stated.holds.items() for b in bs}
        connected=set(day_names)
        while True:
            more={v for a,b in edges if a in connected or b in connected for v in (a,b)}
            if more<=connected:break
            connected|=more
        explicit=stated.goes("сутки","час") or stated.goes("день","час")
        rates={x for a in day_names for b in hour_names for x in stated.rates(a,b)}
        conflict=len(rates)>1 or (bool(connected&hour_names) and explicit is None) or (
            explicit is not None and known is not None and times.minutes("час") is not None and explicit*times.minutes("час")!=known)
        if conflict and (fields=="clock" or request.points or request.lengths):
            return _unknown("clock_cycle","stated_units","длина цикла противоречит опорным часам")
        found=hours._shape(request,hours._ways(request,narrative))
        way=teacher.way(request,frozenset(w for line in narrative for w in line.words),found)
        points=[p for line in (*narrative,request) for p in line.points]
        lengths=[n for line in (*narrative,request) for n in line.lengths]
        if way in ("on","back") and len(points)==1 and points[0][0]=="clock" and len(lengths)==1:
            day=times.minutes("сутки") or times.minutes("день")
            if day is not None and day>0 and points[0][1]<day:
                scale=phase_ticks(day*60,points[0][1]*60,lengths[0]*60)
                if scale is not None:
                    period,den,(x,delta)=scale;radix=MixedRadix((period,))
                    end=radix.shift(radix.unflatten(x),delta*(1 if way=="on" else -1))
                    include=any(v.seconds_explicit for line in (*narrative,request) for v in line.clock_literals)
                    value=format_phase(Fraction(end.phase[0],den),include_seconds=include)
                    return Projection("ready","clock_phase",value+".","MixedRadix","stated_clock_and_duration")
    return None
