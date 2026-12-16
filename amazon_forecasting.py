"""Independent Amazon sample forecasts. Fixed historical holiday test; no future leakage."""
import re,time,logging
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from amazon_pipeline import DB,LOG,MODELS,connect,setup,holiday_calendar,DIGITAL
TEST_CUTOFF=pd.Timestamp('2022-11-20') # all four major year-end events are after cutoff
TEST_END=pd.Timestamp('2022-12-25')
DATA_START=pd.Timestamp('2018-01-01')
DAILY_END=pd.Timestamp('2022-12-31')
WEEKLY_END=pd.Timestamp('2022-12-25') # Sunday, last full week before incomplete final week


def eligible(con):
    """Freeze cohort using only trailing 52 weeks before holdout. Metadata from same interval."""
    start=TEST_CUTOFF-pd.Timedelta(days=363)
    sql='''WITH x AS (SELECT * FROM purchases WHERE order_date BETWEEN ? AND ?),
      s AS (SELECT product_id,count(*) purchase_rows,count(DISTINCT date_trunc('week',order_date)) active_weeks,
      count(DISTINCT order_date) active_days,count(*) FILTER(WHERE order_date>=?) recent_records FROM x GROUP BY 1),
      t AS (SELECT product_id,title,count(*) n FROM x WHERE title IS NOT NULL GROUP BY 1,2),
      names AS (SELECT product_id,title FROM t QUALIFY row_number() OVER(PARTITION BY product_id ORDER BY n DESC,title)=1),
      c AS (SELECT product_id,category,count(*) n FROM x WHERE category!='Unclassified' GROUP BY 1,2),
      cats AS (SELECT product_id,category FROM c QUALIFY row_number() OVER(PARTITION BY product_id ORDER BY n DESC,category)=1)
      SELECT s.*,names.title product_name,coalesce(cats.category,'Unclassified') category FROM s LEFT JOIN names USING(product_id) LEFT JOIN cats USING(product_id)
      WHERE s.purchase_rows>=25 AND s.active_weeks>=12 AND s.recent_records>0'''
    p=con.execute(sql,[start.date(),TEST_CUTOFF.date(),(TEST_CUTOFF-pd.Timedelta(days=55)).date()]).fetchdf()
    p['digital_screen']=p.product_name.fillna('').str.contains(DIGITAL,case=False,regex=True)|p.category.str.contains('gift_card|digital|subscription',case=False,regex=True)
    p['weekly_eligible']=p.product_name.notna() & ~p.digital_screen & p.purchase_rows.ge(50)&p.active_weeks.ge(20)
    p['daily_eligible']=p.weekly_eligible & p.purchase_rows.ge(100)&p.active_weeks.ge(26)&p.active_days.ge(60)
    p['reason']=np.select([v.to_numpy(dtype=bool,na_value=False) for v in (p.product_name.isna(),p.digital_screen,p.daily_eligible,p.weekly_eligible)],['Missing title','Digital/gift screening','Daily and weekly','Weekly only'],default='Insufficient purchase history')
    c=con.execute('''SELECT category,sum(purchase_rows) purchase_rows,count(*) active_days FROM daily_category WHERE order_date BETWEEN ? AND ? AND category!='Unclassified' GROUP BY 1 HAVING sum(purchase_rows)>=1000 AND count(*)>=180 ORDER BY 1''',[start.date(),TEST_CUTOFF.date()]).fetchdf()
    return p,c


def event_features(dates):
    events=holiday_calendar(2017,2024)
    dates=pd.DatetimeIndex(dates)
    frame=pd.DataFrame({'month':dates.month,'weekday':dates.day_of_week,'week_of_year':dates.isocalendar().week.to_numpy(dtype='int64'),'time_index':(dates-DATA_START).days},index=dates)
    for ev,grp in events.groupby('event'):
        # signed distance to closest event, capped outside 28 days; known calendar only.
        delta=(dates.to_numpy(dtype='datetime64[D]')[:,None]-grp.event_date.to_numpy(dtype='datetime64[D]')[None,:]).astype('timedelta64[D]').astype(int)
        near=delta[np.arange(len(dates)),np.abs(delta).argmin(axis=1)]
        frame['event_'+re.sub(r'[^a-z]+','_',ev.lower()).strip('_')]=np.where(np.abs(near)<=28,near,99)
    return frame


def make_matrix(con,group,ids,frequency):
    if not ids: return None,None
    if group=='product':
        raw=con.execute('SELECT product_id AS target,order_date,sum(units) units FROM purchases WHERE product_id IN (SELECT unnest(?)) GROUP BY 1,2',[ids]).fetchdf()
    else:
        raw=con.execute('SELECT category AS target,order_date,units FROM daily_category WHERE category IN (SELECT unnest(?))',[ids]).fetchdf()
    raw['date']=pd.to_datetime(raw.order_date)
    if frequency=='weekly':
        raw['date']=raw.date-pd.to_timedelta(raw.date.dt.day_of_week,unit='D'); raw=raw[raw.date<=WEEKLY_END-pd.Timedelta(days=6)]
        dates=pd.date_range(DATA_START,WEEKLY_END-pd.Timedelta(days=6),freq='7D')
    else: dates=pd.date_range(DATA_START,DAILY_END,freq='D')
    grouped=raw.groupby(['target','date']).units.sum().unstack(fill_value=0).reindex(index=ids,columns=dates,fill_value=0).fillna(0).astype('float32')
    # Before first observed purchase is unknown, not a zero-demand training target.
    for i,first in raw.groupby('target').date.min().items(): grouped.loc[i,grouped.columns<first]=np.nan
    return grouped,dates


def spec(freq):
    return ([1,7,14,28,364],[7,28],28) if freq=='daily' else ([1,2,4,13,52],[4,13],4)


def features(hist,ids,calrow,freq):
    lags,windows,_=spec(freq)
    result={'target_code':np.arange(len(ids),dtype='float32')}
    for k,v in calrow.items(): result[k]=np.full(len(ids),v,dtype='float32')
    for lag in lags: result[f'lag_{lag}']=hist[:,-lag] if hist.shape[1]>=lag else np.full(len(ids),np.nan)
    for win in windows:
        h=hist[:,-win:]
        if h.shape[1]<win: result[f'mean_{win}']=np.full(len(ids),np.nan)
        else:
            count=np.isfinite(h).sum(axis=1); result[f'mean_{win}']=np.divide(np.nansum(h,axis=1),count,out=np.full(len(ids),np.nan),where=count>0)
    return pd.DataFrame(result).astype('float32')


def fit(matrix,dates,cutoff,freq):
    ids=list(matrix.index); vals=matrix.to_numpy(dtype='float32'); cal=event_features(dates)
    _,_,warm=spec(freq); X=[]; Y=[]
    for i in range(warm,len(dates)):
        if dates[i]>cutoff: break
        # require an observed history and current valid target, not pre-appearance cells.
        valid=np.isfinite(vals[:,i])&np.isfinite(vals[:,i-warm])
        if not valid.any(): continue
        f=features(vals[:,:i],ids,cal.iloc[i],freq)
        X.append(f.loc[valid]); Y.append(vals[valid,i])
    if not X: raise RuntimeError('No training rows for '+freq)
    x=pd.concat(X,ignore_index=True); y=np.concatenate(Y)
    model=LGBMRegressor(objective='poisson',n_estimators=120,learning_rate=.07,num_leaves=31,n_jobs=4,random_state=42,verbosity=-1,force_col_wise=True)
    model.fit(x,y,categorical_feature=['target_code'])
    return model,len(y)


def predict(matrix,dates,model,origin,steps,freq,group,kind):
    ids=list(matrix.index); idx=dates.get_loc(origin); hist=matrix.to_numpy(dtype='float32')[:,:idx+1].copy()
    step=1 if freq=='daily' else 7
    future=pd.date_range(origin+pd.Timedelta(days=step),periods=steps,freq=f'{step}D'); cal=event_features(future)
    fixed=hist.copy(); rows=[]
    for i,d in enumerate(future):
        f=features(hist,ids,cal.iloc[i],freq); pred=np.maximum(model.predict(f),0)
        if freq=='daily':
            # historical average of matching weekday from the last four weeks, fixed at origin
            offsets=np.arange(1,5)*7-(i%7+1)+1; base=np.nanmean(fixed[:,-offsets],axis=1)
        else: base=np.nanmean(fixed[:,-4:],axis=1)
        actual=matrix[d].to_numpy(dtype=float) if kind=='backtest' else np.full(len(ids),np.nan)
        rows.append(pd.DataFrame({'target_type':group,'target_id':ids,'frequency':freq,'period_start':d,'origin':origin,'kind':kind,'horizon':i+1,'prediction':pred,'baseline':base,'actual':actual}))
        hist=np.column_stack([hist,pred.astype('float32')])
    return pd.concat(rows,ignore_index=True)


def main():
    setup(); logging.basicConfig(level=logging.INFO,format='%(asctime)s | %(message)s',handlers=[logging.StreamHandler(),logging.FileHandler(LOG/'forecasting.log',encoding='utf-8')]); log=logging.getLogger('forecast'); t=time.perf_counter()
    if not DB.exists(): raise FileNotFoundError('Run amazon_pipeline.py first')
    con=connect()
    try:
        p,c=eligible(con); log.info('Weekly eligible named products: %d; daily eligible: %d; eligible categories: %d',p.weekly_eligible.sum(),p.daily_eligible.sum(),len(c))
        if not len(c): raise RuntimeError('No categories met screening')
        outputs=[]; metadata=[]
        for group in ('category','product'):
            for freq in ('weekly','daily'):
                ids=sorted(c.category.tolist()) if group=='category' else sorted(p.loc[p[freq+'_eligible'],'product_id'].tolist())
                if not ids: log.warning('No eligible %s %s series; skipped',group,freq); continue
                matrix,dates=make_matrix(con,group,ids,freq)
                test_origin=TEST_CUTOFF if freq=='daily' else TEST_CUTOFF-pd.Timedelta(days=6)
                final_origin=DAILY_END if freq=='daily' else WEEKLY_END-pd.Timedelta(days=6)
                test_steps=35 if freq=='daily' else 5; future_steps=28 if freq=='daily' else 4
                start=time.perf_counter(); m,n=fit(matrix,dates,test_origin,freq)
                hold=predict(matrix,dates,m,test_origin,test_steps,freq,group,'backtest')
                final,n2=fit(matrix,dates,final_origin,freq)
                forward=predict(matrix,dates,final,final_origin,future_steps,freq,group,'future')
                m.booster_.save_model(str(MODELS/f'{group}_{freq}_test.txt')); final.booster_.save_model(str(MODELS/f'{group}_{freq}_final.txt'))
                outputs.extend([hold,forward]); denominator=hold.actual.abs().sum(); wape=(hold.prediction-hold.actual).abs().sum()/denominator*100 if denominator else np.nan; baseline=(hold.baseline-hold.actual).abs().sum()/denominator*100 if denominator else np.nan
                metadata.append({'target_type':group,'frequency':freq,'targets':len(ids),'test_training_rows':n,'final_training_rows':n2,'test_origin':test_origin,'final_origin':final_origin,'test_periods':test_steps,'forecast_periods':future_steps,'model_wape':wape,'baseline_wape':baseline,'elapsed_seconds':time.perf_counter()-start})
                log.info('%s %s | targets=%d | training rows=%d | test WAPE=%.2f%% baseline=%.2f%%',group,freq,len(ids),n,wape,baseline)
        f=pd.concat(outputs,ignore_index=True); md=pd.DataFrame(metadata)
        if f[['prediction','baseline']].isna().any().any() or not np.isfinite(f[['prediction','baseline']]).all().all() or f[['prediction','baseline']].lt(0).any().any(): raise RuntimeError('Invalid forecast values')
        if f.loc[f.kind=='backtest','actual'].isna().any(): raise RuntimeError('Missing holdout targets')
        if f.duplicated(['target_type','target_id','frequency','kind','period_start']).any(): raise RuntimeError('Duplicate prediction keys')
        con.register('pred_frame',f); con.register('model_frame',md); con.register('eligible_frame',p); con.register('category_frame',c)
        con.execute('BEGIN TRANSACTION').fetchall()
        try:
            con.execute('CREATE OR REPLACE TABLE amazon_forecasts AS SELECT target_type,target_id,frequency,CAST(period_start AS DATE) period_start,CAST(origin AS DATE) origin,kind,horizon,prediction,baseline,actual FROM pred_frame').fetchall()
            con.execute('CREATE OR REPLACE TABLE amazon_model_run AS SELECT * FROM model_frame').fetchall()
            con.execute('CREATE OR REPLACE TABLE forecast_eligibility AS SELECT * FROM eligible_frame').fetchall()
            con.execute('CREATE OR REPLACE TABLE category_eligibility AS SELECT * FROM category_frame').fetchall()
            con.execute('COMMIT').fetchall()
        except Exception: con.execute('ROLLBACK').fetchall(); raise
        log.info('SUCCESS: %d predictions | %.1f seconds',len(f),time.perf_counter()-t)
    finally: con.close()

if __name__=='__main__': main()
