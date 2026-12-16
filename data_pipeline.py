"""M5 batch ingestion; preserves every observed daily cell including zero sales."""
import csv, hashlib, re, time, json, os, traceback
from datetime import datetime, timezone
from common import RAW, PROCESSED, DB, LOG, connect, sqlstr, logger

FILES = ('sales_train_evaluation.csv','calendar.csv','sell_prices.csv')
KEYS = ['id','item_id','dept_id','cat_id','store_id','state_id']
log = logger('pipeline')

def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()

def build():
    start = time.perf_counter()
    run = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    paths = {n:RAW/n for n in FILES}
    missing = [str(p) for p in paths.values() if not p.is_file()]
    if missing: raise FileNotFoundError('Place these extracted files in data/raw:\n'+'\n'.join(missing))
    with paths[FILES[0]].open(newline='',encoding='utf-8-sig') as f: header = next(csv.reader(f))
    days = [c for c in header if re.fullmatch(r'd_\d+',c)]
    if header != KEYS+days or days != [f'd_{i}' for i in range(1,len(days)+1)] or len(days)!=1941:
        raise ValueError('Expected official evaluation file: six ID fields followed by d_1 through d_1941.')
    target = PROCESSED/run; target.mkdir()
    staging = DB.with_name(f'build_{run}.duckdb')
    con = connect(staging)
    checks=[]
    def check(name, actual, expected, passed, detail=''):
        checks.append((name,str(actual),str(expected),'PASS' if passed else 'FAIL',detail))
        log.info('%s: %s (%s)',name,actual,checks[-1][3])
        if not passed: raise ValueError(f'Validation failed: {name}; actual={actual}, expected={expected}')
    def scalar(q, params=None): return con.execute(q,params or []).fetchone()[0]
    try:
        log.info('Starting batch %s',run)
        con.execute('CREATE TABLE source_manifest(file_name VARCHAR, bytes BIGINT, sha256 VARCHAR, classification VARCHAR, run_id VARCHAR)')
        for n,p in paths.items(): con.execute('INSERT INTO source_manifest VALUES (?,?,?,?,?)',[n,p.stat().st_size,digest(p),'Academic use; restricted redistribution',run])
        schema = '{'+','.join(f"'{c}':'{'VARCHAR' if c in KEYS else 'INTEGER'}'" for c in header)+'}'
        con.execute(f"CREATE TABLE raw_sales AS SELECT * FROM read_csv({sqlstr(paths[FILES[0]])}, header=true, auto_detect=false, delim=',', columns={schema})")
        con.execute(f"""CREATE TABLE calendar AS SELECT CAST(date AS DATE) AS sale_date,
            CAST(wm_yr_wk AS INTEGER) AS price_week, CAST(substr(d,3) AS INTEGER) AS day_no,
            event_name_1, event_name_2, CAST(snap_CA AS INTEGER) snap_ca,
            CAST(snap_TX AS INTEGER) snap_tx, CAST(snap_WI AS INTEGER) snap_wi
            FROM read_csv_auto({sqlstr(paths['calendar.csv'])},header=true)""")
        con.execute(f"""CREATE TABLE prices AS SELECT store_id, item_id, CAST(wm_yr_wk AS INTEGER) price_week,
            CAST(sell_price AS DOUBLE) sell_price FROM read_csv_auto({sqlstr(paths['sell_prices.csv'])},header=true)""")
        n=scalar('SELECT count(*) FROM raw_sales')
        check('Store/SKU series count',n,30490,n==30490)
        for col,expected in [('store_id',10),('item_id',3049),('state_id',3)]:
            v=scalar(f'SELECT count(DISTINCT {col}) FROM raw_sales'); check(col+' distinct',v,expected,v==expected)
        v=scalar('SELECT count(*)-count(DISTINCT id) FROM raw_sales'); check('Duplicate sales series IDs',v,0,v==0)
        v=scalar('SELECT count(*) FROM (SELECT store_id,item_id FROM raw_sales GROUP BY 1,2 HAVING count(*)>1)'); check('Duplicate store/SKU keys',v,0,v==0)
        v=scalar('SELECT count(*) FROM raw_sales WHERE '+' OR '.join(f'{k} IS NULL' for k in KEYS)); check('Missing source identifiers',v,0,v==0)
        v=scalar('SELECT count(*)-count(DISTINCT day_no) FROM calendar'); check('Duplicate calendar days',v,0,v==0)
        v=scalar('SELECT count(*) FROM calendar WHERE day_no BETWEEN 1 AND 1941 AND sale_date IS NOT NULL AND price_week IS NOT NULL'); check('Historical day coverage',v,1941,v==1941)
        v=scalar('SELECT count(*) FROM (SELECT store_id,item_id,price_week FROM prices GROUP BY 1,2,3 HAVING count(*)>1)'); check('Duplicate price keys',v,0,v==0)
        v=scalar('SELECT count(*) FROM prices WHERE store_id IS NULL OR item_id IS NULL OR price_week IS NULL OR sell_price IS NULL OR sell_price<=0'); check('Invalid price rows',v,0,v==0)
        con.execute('''CREATE TABLE series AS SELECT id AS series_id,item_id,dept_id,cat_id,store_id,state_id,
            CAST(dense_rank() OVER(ORDER BY store_id) AS INTEGER) AS store_code,
            CAST(dense_rank() OVER(ORDER BY item_id) AS INTEGER) AS item_code,
            CAST(dense_rank() OVER(ORDER BY cat_id) AS INTEGER) AS cat_code
            FROM raw_sales''')
        # Each store is processed separately to bound memory. Paired UNNESTs align day and quantity.
        daylist=','.join(days); nums=','.join(str(i) for i in range(1,len(days)+1))
        stores=[r[0] for r in con.execute('SELECT DISTINCT store_id FROM series ORDER BY 1').fetchall()]
        for store in stores:
            out=target/f'{store}.parquet'
            log.info('Transforming %s',store)
            query=f'''SELECT s.id AS series_id, s.store_id, s.item_id, s.dept_id, s.cat_id, s.state_id,
                c.sale_date, c.price_week, s.day_no, s.units, p.sell_price,
                (c.event_name_1 IS NOT NULL OR c.event_name_2 IS NOT NULL)::INTEGER AS event_day,
                CASE s.state_id WHEN 'CA' THEN c.snap_ca WHEN 'TX' THEN c.snap_tx ELSE c.snap_wi END AS snap_day
                FROM (SELECT {','.join(KEYS)}, unnest([{daylist}]) AS units, unnest([{nums}]) AS day_no
                      FROM raw_sales WHERE store_id={sqlstr(store)}) s
                LEFT JOIN calendar c USING(day_no)
                LEFT JOIN prices p ON p.store_id=s.store_id AND p.item_id=s.item_id AND p.price_week=c.price_week'''
            con.execute(f'COPY ({query}) TO {sqlstr(out)} (FORMAT PARQUET, COMPRESSION ZSTD)')
        con.execute(f'CREATE VIEW daily_sales AS SELECT * FROM read_parquet({sqlstr(target / "*.parquet")})')
        daily=scalar('SELECT count(*) FROM daily_sales'); check('Long-format observation reconciliation',daily,n*len(days),daily==n*len(days))
        v=scalar('SELECT count(*) FROM daily_sales WHERE units IS NULL OR units<0 OR sale_date IS NULL'); check('Invalid daily observations',v,0,v==0)
        missing_price=scalar('SELECT count(*) FROM daily_sales WHERE sell_price IS NULL')
        positive_missing=scalar('SELECT count(*) FROM daily_sales WHERE sell_price IS NULL AND units>0')
        checks.append(('Missing price observations',str(missing_price),'Reported, not imputed','INFO','Missing prices may reflect unavailable products; no zero-price substitution.'))
        checks.append(('Positive sales without price',str(positive_missing),'Investigate if nonzero','WARN' if positive_missing else 'PASS','Revenue excludes missing-price observations.'))
        con.execute('''CREATE TABLE weekly AS SELECT series_id,CAST(date_trunc('week',sale_date) AS DATE) AS week_start,
            SUM(units)::DOUBLE AS units, AVG(sell_price)::DOUBLE AS avg_price,
            SUM(event_day)::INTEGER AS event_days, SUM(snap_day)::INTEGER AS snap_days,
            SUM(units*sell_price)::DOUBLE AS observed_revenue,
            SUM(CASE WHEN sell_price IS NULL THEN units ELSE 0 END)::BIGINT AS units_without_price,
            COUNT(*)::INTEGER AS days_observed FROM daily_sales GROUP BY 1,2''')
        con.execute('''CREATE TABLE weekly_complete AS SELECT * FROM weekly WHERE days_observed=7''')
        v=scalar('SELECT count(*) FROM (SELECT week_start FROM weekly_complete GROUP BY 1 HAVING count(*)!=30490)'); check('Incomplete weekly series coverage',v,0,v==0)
        v=scalar('SELECT sum(units) FROM daily_sales'); w=scalar('SELECT sum(units) FROM weekly'); check('Daily-to-weekly unit reconciliation',w,v,w==v)
        con.execute('''CREATE TABLE sales_summary AS SELECT w.week_start,s.store_id,s.cat_id,
            sum(w.units) AS units,sum(w.observed_revenue) AS revenue,sum(w.units_without_price) AS units_without_price
            FROM weekly w JOIN series s USING(series_id) GROUP BY 1,2,3''')
        con.execute('CREATE TABLE quality_checks(check_name VARCHAR,actual VARCHAR,expected VARCHAR,status VARCHAR,detail VARCHAR)')
        con.executemany('INSERT INTO quality_checks VALUES (?,?,?,?,?)',checks)
        con.execute('CREATE TABLE pipeline_run(run_id VARCHAR, daily_rows BIGINT, weekly_rows BIGINT, complete_weekly_rows BIGINT, elapsed_seconds DOUBLE, first_date DATE, last_date DATE)')
        con.execute('INSERT INTO pipeline_run SELECT ?,?,?,?, ?,min(sale_date),max(sale_date) FROM daily_sales',[run,daily,scalar('SELECT count(*) FROM weekly'),scalar('SELECT count(*) FROM weekly_complete'),time.perf_counter()-start])
        con.execute('DROP TABLE raw_sales')
        con.execute('CHECKPOINT')
        con.close(); con=None
        os.replace(staging,DB)
        log.info('SUCCESS: %s observations; database %s; %.1f seconds',f'{daily:,}',DB,time.perf_counter()-start)
        (LOG/'pipeline_result.json').write_text(json.dumps({'status':'SUCCESS','run_id':run,'checks':checks,'seconds':time.perf_counter()-start},indent=2),encoding='utf-8')
    except Exception:
        log.exception('FAILED; existing published database was not replaced')
        (LOG/'pipeline_result.json').write_text(json.dumps({'status':'FAILED','run_id':run,'checks':checks,'error':traceback.format_exc()},indent=2),encoding='utf-8')
        raise
    finally:
        if con is not None: con.close()

if __name__=='__main__': build()
