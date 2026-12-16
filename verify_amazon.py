"""Validate source reconciliation and forecast output, without modifying either database."""
import json
import pandas as pd
from amazon_pipeline import DB,LOG,connect

def main():
    if not DB.exists(): raise FileNotFoundError(DB)
    con=connect(read_only=True); results=[]
    def check(label,actual,expected):
        ok=actual==expected; results.append({'check':label,'actual':str(actual),'expected':str(expected),'status':'PASS' if ok else 'FAIL'}); print(f'{"PASS" if ok else "FAIL"} | {label}: {actual} (expected {expected})')
    def scalar(sql): return con.execute(sql).fetchall()[0][0]
    try:
        check('Source rows',scalar('SELECT source_rows FROM pipeline_run'),1850717)
        check('Usable rows from profiling',scalar('SELECT count(*) FROM purchases'),1809830)
        check('Units from profiling',scalar('SELECT sum(units) FROM purchases'),1970291)
        check('Unique product codes from profiling',scalar('SELECT count(*) FROM product_dimension'),922099)
        check('Daily unit reconciliation',scalar('SELECT sum(units) FROM daily_total'),1970291)
        check('Category unit reconciliation',scalar('SELECT sum(units) FROM daily_category'),1970291)
        check('Stored pipeline failures',scalar("SELECT count(*) FROM quality_checks WHERE status='FAIL'"),0)
        check('Participant identifier fields',scalar("SELECT count(*) FROM information_schema.columns WHERE lower(column_name) LIKE '%responseid%'"),0)
        check('Invalid or non-finite predictions',scalar('SELECT count(*) FROM amazon_forecasts WHERE prediction IS NULL OR baseline IS NULL OR NOT isfinite(prediction) OR NOT isfinite(baseline) OR prediction<0 OR baseline<0'),0)
        check('Backtest missing actuals',scalar("SELECT count(*) FROM amazon_forecasts WHERE kind='backtest' AND actual IS NULL"),0)
        check('Forward forecasts with actuals',scalar("SELECT count(*) FROM amazon_forecasts WHERE kind='future' AND actual IS NOT NULL"),0)
        check('Duplicate forecast keys',scalar('SELECT count(*) FROM (SELECT target_type,target_id,frequency,kind,period_start,count(*) n FROM amazon_forecasts GROUP BY 1,2,3,4,5 HAVING count(*)>1)'),0)
        check('Product forecasts outside screened cohort',scalar("""SELECT count(*) FROM amazon_forecasts f LEFT JOIN forecast_eligibility e ON f.target_id=e.product_id WHERE target_type='product' AND (e.product_id IS NULL OR (f.frequency='daily' AND NOT e.daily_eligible) OR (f.frequency='weekly' AND NOT e.weekly_eligible))"""),0)
        check('Incorrect holiday test range',scalar("SELECT count(*) FROM amazon_forecasts WHERE kind='backtest' AND (period_start<DATE '2022-11-21' OR period_start>DATE '2022-12-25')"),0)
        check('Daily holiday test cutoff',scalar("SELECT count(*) FROM amazon_forecasts WHERE kind='backtest' AND frequency='daily' AND origin<>DATE '2022-11-20'"),0)
        check('Weekly holiday test cutoff',scalar("SELECT count(*) FROM amazon_forecasts WHERE kind='backtest' AND frequency='weekly' AND origin<>DATE '2022-11-14'"),0)
        check('Expected prediction count',scalar('SELECT count(*) FROM amazon_forecasts'),scalar('SELECT sum(targets*(test_periods+forecast_periods)) FROM amazon_model_run'))
        check('Invalid per-target horizon',scalar('''SELECT count(*) FROM (SELECT f.target_type,f.target_id,f.frequency,f.kind,count(*) n,min(f.horizon) lo,max(f.horizon) hi,max(CASE WHEN f.kind='backtest' THEN m.test_periods ELSE m.forecast_periods END) expected FROM amazon_forecasts f JOIN amazon_model_run m USING(target_type,frequency) GROUP BY 1,2,3,4 HAVING n<>expected OR lo<>1 OR hi<>expected)'''),0)
        print('\n=== ACTUAL MODEL PERFORMANCE ===')
        print(con.execute('SELECT target_type,frequency,targets,test_training_rows,final_training_rows,model_wape,baseline_wape,elapsed_seconds FROM amazon_model_run ORDER BY 1,2').fetchdf().to_string(index=False))
        print('\n=== PRODUCT FORECAST SCREENING ===')
        print(con.execute('SELECT reason,count(*) products FROM forecast_eligibility GROUP BY 1 ORDER BY 2 DESC').fetchdf().to_string(index=False))
        print('\n=== TOP ELIGIBLE NAMED PRODUCTS (WEEKLY) ===')
        print(con.execute('SELECT product_id,product_name,purchase_rows,active_weeks,daily_eligible FROM forecast_eligibility WHERE weekly_eligible ORDER BY purchase_rows DESC LIMIT 15').fetchdf().to_string(index=False))
    finally: con.close()
    LOG.mkdir(parents=True,exist_ok=True); (LOG/'acceptance_results.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
    print(f'\n{sum(r["status"]=="PASS" for r in results)} / {len(results)} checks passed.')
    if any(r['status']=='FAIL' for r in results): raise SystemExit(1)

if __name__=='__main__': main()
