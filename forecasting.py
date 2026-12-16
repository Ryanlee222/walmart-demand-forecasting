"""Pooled weekly LightGBM; fixed-origin recursive 4-week holdout and future forecasts."""
import argparse, time
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from common import connect, DB, MODELS, logger
log=logger('forecasting')
FEATURES=['store_code','item_code','cat_code','week_num','lag1','lag2','lag4','lag13','lag52','mean4','mean13','price_lag']

def features_from_history(hist, codes, week, last_price):
    data=codes[['store_code','item_code','cat_code']].copy().reset_index(drop=True)
    data['week_num']=int(pd.Timestamp(week).isocalendar().week)
    for lag in (1,2,4,13,52): data[f'lag{lag}']=hist[:,-lag] if hist.shape[1]>=lag else np.nan
    for k in (4,13): data[f'mean{k}']=np.mean(hist[:,-k:],axis=1) if hist.shape[1]>=k else np.nan
    data['price_lag']=last_price
    return data[FEATURES].astype('float32')

def fit(con,cutoff,train_weeks,trees):
    q='''WITH f AS (SELECT w.series_id,w.week_start,w.units,
        lag(w.units,1) OVER win lag1,lag(w.units,2) OVER win lag2,
        lag(w.units,4) OVER win lag4,lag(w.units,13) OVER win lag13,lag(w.units,52) OVER win lag52,
        avg(w.units) OVER(PARTITION BY w.series_id ORDER BY w.week_start ROWS BETWEEN 4 PRECEDING AND 1 PRECEDING) mean4,
        avg(w.units) OVER(PARTITION BY w.series_id ORDER BY w.week_start ROWS BETWEEN 13 PRECEDING AND 1 PRECEDING) mean13,
        lag(w.avg_price,1) OVER win price_lag
        FROM weekly_complete w WHERE w.week_start<=? AND w.week_start>=CAST(? AS DATE)-(CAST(? AS INTEGER)*7)
        WINDOW win AS(PARTITION BY w.series_id ORDER BY w.week_start))
        SELECT s.store_code,s.item_code,s.cat_code,week(f.week_start) week_num,
        f.lag1,f.lag2,f.lag4,f.lag13,f.lag52,f.mean4,f.mean13,f.price_lag,f.units
        FROM f JOIN series s USING(series_id)
        WHERE f.week_start>CAST(? AS DATE)-(CAST(? AS INTEGER)*7) AND f.lag52 IS NOT NULL'''
    df=con.execute(q,[cutoff,cutoff,train_weeks+53,cutoff,train_weeks]).fetchdf()
    if df.empty: raise RuntimeError('Not enough complete historical weeks for model training.')
    X=df[FEATURES].astype('float32'); y=df.units.astype('float32')
    log.info('Training through %s: %s rows',cutoff,len(df))
    model=LGBMRegressor(objective='poisson',n_estimators=trees,learning_rate=.08,num_leaves=31,n_jobs=4,random_state=42,verbosity=-1,force_col_wise=True)
    model.fit(X,y,categorical_feature=['store_code','item_code','cat_code'])
    return model,len(df)

def predict_four(con,model,origin,kind):
    codes=con.execute('SELECT series_id,store_code,item_code,cat_code FROM series ORDER BY series_id').fetchdf()
    hist=con.execute('''SELECT series_id,week_start,units,avg_price FROM weekly_complete
      WHERE week_start BETWEEN CAST(? AS DATE)-INTERVAL 51 WEEK AND ? ORDER BY series_id,week_start''',[origin,origin]).fetchdf()
    matrix=hist.pivot(index='series_id',columns='week_start',values='units').reindex(codes.series_id).sort_index(axis=1)
    if matrix.shape[1]!=52 or matrix.isna().any().any(): raise RuntimeError('Missing 52-week history for fixed-origin prediction')
    h=matrix.to_numpy(dtype='float32'); prices=hist[hist.week_start==pd.Timestamp(origin)].set_index('series_id').avg_price.reindex(codes.series_id).to_numpy(dtype='float32')
    base=np.mean(h[:,-4:],axis=1)
    rows=[]
    for step in range(1,5):
        date=pd.Timestamp(origin)+pd.Timedelta(weeks=step)
        X=features_from_history(h,codes,date,prices)
        pred=np.maximum(model.predict(X),0)
        rows.append(pd.DataFrame({'series_id':codes.series_id,'week_start':date,'origin':pd.Timestamp(origin),'horizon':step,'kind':kind,'prediction':pred,'baseline':base}))
        h=np.column_stack([h,pred.astype('float32')])[:,-52:]
    return pd.concat(rows,ignore_index=True)

def metrics(actual,pred):
    a=np.asarray(actual,dtype=float); p=np.asarray(pred,dtype=float); den=np.sum(np.abs(a)); error=p-a
    return {'mae':float(np.mean(np.abs(error))),'wape':float(np.sum(np.abs(error))/den*100) if den else None,'bias':float(np.sum(error)/den*100) if den else None}

def main(train_weeks=52,trees=150):
    if not DB.is_file(): raise FileNotFoundError('Run data_pipeline.py first.')
    t=time.perf_counter(); con=connect()
    try:
        latest=con.execute('SELECT max(week_start) FROM weekly_complete').fetchone()[0]
        cutoff=(pd.Timestamp(latest)-pd.Timedelta(weeks=4)).date()
        evaluation,n1=fit(con,cutoff,train_weeks,trees)
        test=predict_four(con,evaluation,cutoff,'backtest')
        final,n2=fit(con,latest,train_weeks,trees)
        future=predict_four(con,final,latest,'future')
        frames=pd.concat([test,future],ignore_index=True)
        con.register('new_forecasts',frames)
        con.execute('BEGIN TRANSACTION')
        try:
            con.execute('''CREATE OR REPLACE TABLE forecasts AS SELECT f.series_id,CAST(f.week_start AS DATE) week_start,
            CAST(f.origin AS DATE) origin,f.horizon,f.kind,f.prediction,f.baseline,
            CASE WHEN f.kind='backtest' THEN w.units END AS actual FROM new_forecasts f
            LEFT JOIN weekly_complete w ON w.series_id=f.series_id AND w.week_start=CAST(f.week_start AS DATE)''')
            missing=con.execute("SELECT count(*) FROM forecasts WHERE kind='backtest' AND actual IS NULL").fetchone()[0]
            if missing: raise RuntimeError(f'{missing} missing test targets')
            con.execute('''CREATE OR REPLACE TABLE model_run AS SELECT CAST(? AS DATE) evaluation_origin,CAST(? AS DATE) forecast_origin,
               ? AS training_rows_evaluation,? AS training_rows_final,? AS trees,? AS train_weeks,? AS elapsed_seconds''',[cutoff,latest,n1,n2,trees,train_weeks,time.perf_counter()-t])
            evaluation.booster_.save_model(str(MODELS/'backtest_model.txt')); final.booster_.save_model(str(MODELS/'final_model.txt'))
            con.execute('COMMIT')
        except Exception: con.execute('ROLLBACK'); raise
        res=con.execute("SELECT actual,prediction,baseline FROM forecasts WHERE kind='backtest'").fetchdf()
        log.info('Held-out metrics: model=%s baseline=%s',metrics(res.actual,res.prediction),metrics(res.actual,res.baseline))
        log.info('SUCCESS: %s predictions in %.1f seconds',len(frames),time.perf_counter()-t)
    finally: con.close()

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--train-weeks',type=int,default=52); p.add_argument('--trees',type=int,default=150)
    a=p.parse_args(); main(a.train_weeks,a.trees)
