"""Shared exact-date sales filters; calendar events are deterministic US dates."""
from datetime import date, timedelta
import pandas as pd
import streamlit as st
from amazon_pipeline import holiday_calendar


def sales_dates(first, last, key, source_events=None):
    first, last = pd.Timestamp(first).date(), pd.Timestamp(last).date()
    events = holiday_calendar(first.year,last.year)
    if source_events is not None and not source_events.empty:
        source_events = source_events[['event','event_date']].copy()
        source_events['event_date']=pd.to_datetime(source_events.event_date)
        source_events['year']=source_events.event_date.dt.year
        source_events['event']=source_events.event.str.replace(r'(?<=[a-z])(?=[A-Z])',' ',regex=True)
        events=pd.concat([events,source_events],ignore_index=True).drop_duplicates(['event','event_date'])
    events['day']=pd.to_datetime(events.event_date).dt.date
    events=events[events.day.between(first,last)]
    a,b=st.columns([1.5,1])
    dates=a.date_input('Date range',value=(first,last),min_value=first,max_value=last,key=key+'_dates')
    event=b.selectbox('Special event',['All dates']+sorted(events.event.unique().tolist()),key=key+'_event')
    if len(dates)!=2: st.info('Select a start and end date.'); st.stop()
    start,end=dates
    if event=='All dates': return start,end,None
    choices=events[events.event==event].sort_values('day',ascending=False)
    c,d=st.columns(2)
    chosen=c.selectbox('Event date',choices.day.drop_duplicates().tolist(),format_func=lambda x:x.strftime('%b %d, %Y'),key=key+'_event_day_'+event)
    days=d.selectbox('Days before and after event',[0,7,14,30],index=2,key=key+'_event_window')
    target_start,target_end=chosen-timedelta(days=days),chosen+timedelta(days=days)
    start,end=max(start,target_start),min(end,target_end)
    if start>end:
        st.warning('The selected event is outside the date range. Expand the date range or select another event.'); st.stop()
    if start!=target_start or end!=target_end: st.warning('Event window is partial because of the selected date range or available historical coverage.')
    st.caption(f'{event}: {chosen:%b %d, %Y} · included dates {start:%b %d, %Y} – {end:%b %d, %Y}. Events may overlap; comparisons are descriptive, not causal.')
    return start,end,chosen


def event_metrics(frame, event_date, date_col, units_col, noun):
    if event_date is None: return
    dates=pd.to_datetime(frame[date_col]).dt.date
    before=frame.loc[dates<event_date,units_col]; day=frame.loc[dates==event_date,units_col]; after=frame.loc[dates>event_date,units_col]
    a,b,c=st.columns(3)
    a.metric(f'{noun} before event',f'{before.sum():,.0f}' if len(before) else 'N/A')
    b.metric(f'{noun} on event day',f'{day.sum():,.0f}' if len(day) else 'N/A')
    c.metric(f'{noun} after event',f'{after.sum():,.0f}' if len(after) else 'N/A')
    st.caption('Before and after values are totals for the included days, not estimates of the causal effect of the event.')
