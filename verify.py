"""Acceptance checks against the user's actual locally ingested M5 data."""
from common import connect, DB
from pathlib import Path
import json, time
from common import LOG

def main():
    checks=[]
    def check(name,actual,expected):
        ok=actual==expected; checks.append({'check':name,'actual':actual,'expected':expected,'pass':ok}); print(f'{"PASS" if ok else "FAIL"} | {name}: {actual} (expected {expected})')
    with connect(read_only=True) as c:
        def n(sql): return c.execute(sql).fetchone()[0]
        check('Daily rows',n('SELECT count(*) FROM daily_sales'),59181090)
        check('Store count',n('SELECT count(DISTINCT store_id) FROM series'),10)
        check('Product count',n('SELECT count(DISTINCT item_id) FROM series'),3049)
        check('Daily/weekly unit reconciliation',n('SELECT sum(units) FROM daily_sales'),n('SELECT sum(units) FROM weekly'))
        check('Backtest rows',n("SELECT count(*) FROM forecasts WHERE kind='backtest'"),121960)
        check('Forward forecast rows',n("SELECT count(*) FROM forecasts WHERE kind='future'"),121960)
        check('Missing or negative predictions',n('SELECT count(*) FROM forecasts WHERE prediction IS NULL OR NOT isfinite(prediction) OR prediction<0'),0)
        check('Backtest missing actuals',n("SELECT count(*) FROM forecasts WHERE kind='backtest' AND actual IS NULL"),0)
        check('Future records incorrectly labeled actual',n("SELECT count(*) FROM forecasts WHERE kind='future' AND actual IS NOT NULL"),0)
        check('Duplicate forecast keys',n('SELECT count(*) FROM (SELECT kind,series_id,week_start FROM forecasts GROUP BY 1,2,3 HAVING count(*)>1)'),0)
        check('Incorrect forecast date/horizon',n("SELECT count(*) FROM forecasts WHERE date_diff('day',origin,week_start) != 7*horizon OR horizon NOT BETWEEN 1 AND 4"),0)
        check('Stored quality failures',n("SELECT count(*) FROM quality_checks WHERE status='FAIL'"),0)
        print('\nModel metrics (held-out store/SKU/week observations)')
        print(c.execute("""SELECT avg(abs(prediction-actual)) MAE,100*sum(abs(prediction-actual))/nullif(sum(abs(actual)),0) WAPE,
        100*sum(prediction-actual)/nullif(sum(abs(actual)),0) bias,100*sum(abs(baseline-actual))/nullif(sum(abs(actual)),0) baseline_WAPE
        FROM forecasts WHERE kind='backtest'""").fetchdf().to_string(index=False))
    (LOG/'acceptance_results.json').write_text(json.dumps(checks,indent=2,default=str),encoding='utf-8')
    if not all(x['pass'] for x in checks): raise SystemExit('One or more acceptance checks failed.')
    print('\nAll automated data and prediction checks passed. Manual dashboard and enterprise SLO checks are separate.')
if __name__=='__main__': main()
