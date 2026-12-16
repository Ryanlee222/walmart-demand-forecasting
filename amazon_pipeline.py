"""Build a separate Amazon study-sample database. Never modifies Walmart."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib, time, logging
import numpy as np
import pandas as pd
from common import connect as base_connect
ROOT=Path(__file__).resolve().parent
RAW=ROOT/'data'/'amazon'/'raw'/'amazon-purchases.csv'
DB=ROOT/'database'/'amazon.duckdb'
LOG=ROOT/'logs'/'amazon'
MODELS=ROOT/'models'/'amazon'
COLS={'Order Date':'order_date','Purchase Price Per Unit':'unit_price','Quantity':'units','Shipping Address State':'region','Title':'title','ASIN/ISBN (Product Code)':'product_id','Category':'category'}
DIGITAL=r'\b(?:gift\s*cards?|egift\s*cards?|gift\s*codes?|digital\s*codes?|amazon\s*reload|group\s*gift|email\s*delivery|download\s*code|wedding\s*contribution|digital\s*download|subscription)\b'

def setup():
    for p in (DB.parent,LOG,MODELS): p.mkdir(parents=True,exist_ok=True)

def connect(read_only=False): return base_connect(DB,read_only=read_only)

def holiday_calendar(start=2018,end=2024):
    rows=[]
    for y in range(start,end+1):
        nov=pd.Timestamp(y,11,1); th=nov+pd.Timedelta(days=(3-nov.day_of_week)%7+21)
        rows.extend([(y,'Thanksgiving',th),(y,'Black Friday',th+pd.Timedelta(days=1)),(y,'Cyber Monday',th+pd.Timedelta(days=4)),(y,'Christmas',pd.Timestamp(y,12,25)),(y,"New Year's Day",pd.Timestamp(y,1,1)),(y,'Valentine\'s Day',pd.Timestamp(y,2,14)),(y,'Independence Day',pd.Timestamp(y,7,4)),(y,'Halloween',pd.Timestamp(y,10,31))])
    return pd.DataFrame(rows,columns=['year','event','event_date'])

def normalize(path):
    df=pd.read_csv(path,usecols=list(COLS),dtype='string',keep_default_na=False,encoding='utf-8-sig').rename(columns=COLS)
    for c in ['product_id','title','category','region']:
        df[c]=df[c].str.strip(); df[c]=df[c].mask(df[c].str.lower().isin(['','nan','none','null','n/a']))
    df['order_date']=pd.to_datetime(df.order_date,format='mixed',errors='coerce').dt.normalize()
    df['unit_price']=pd.to_numeric(df.unit_price.str.strip(),errors='coerce')
    df['units']=pd.to_numeric(df.units.str.strip(),errors='coerce')
    valid_date=df.order_date.between(pd.Timestamp('2018-01-01'),pd.Timestamp('2022-12-31'))
    valid_qty=df.units.notna() & np.isfinite(df.units) & df.units.gt(0) & df.units.mod(1).eq(0)
    valid_price=df.unit_price.notna() & np.isfinite(df.unit_price) & df.unit_price.ge(0)
    keep=valid_date & df.product_id.notna() & valid_qty
    metrics={'Source rows':len(df),'Missing or invalid dates':int(df.order_date.isna().sum()),'Dates outside study window':int((df.order_date.notna() & ~valid_date).sum()),'Missing product ID':int(df.product_id.isna().sum()),'Missing title':int(df.title.isna().sum()),'Missing category':int(df.category.isna().sum()),'Missing region':int(df.region.isna().sum()),'Invalid quantity':int((~valid_qty).sum()),'Invalid price':int((~valid_price).sum()),'Excluded purchase rows (union)':int((~keep).sum())}
    df.loc[~valid_price,'unit_price']=pd.NA
    x=df.loc[keep].copy(); x['units']=x.units.astype('int64'); x['unit_price']=x.unit_price.astype('float64')
    x['category']=x.category.fillna('Unclassified'); x['region']=x.region.fillna('Unknown')
    metrics.update({'Usable purchase rows':len(x),'Usable units':int(x.units.sum())})
    return x,metrics

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def main():
    setup(); t=time.perf_counter(); logging.basicConfig(level=logging.INFO,format='%(asctime)s | %(message)s',handlers=[logging.StreamHandler(),logging.FileHandler(LOG/'pipeline.log',encoding='utf-8')]); log=logging.getLogger('amazon')
    if not RAW.is_file(): raise FileNotFoundError(RAW)
    x,metrics=normalize(RAW)
    if x.empty: raise RuntimeError('No valid purchases')
    for k,v in metrics.items(): log.info('%s: %s',k,f'{v:,}')
    stage=DB.with_name('amazon_build.duckdb')
    if stage.exists(): stage.unlink()
    con=base_connect(stage)
    checks=[]
    def check(name,actual,expected,detail=''):
        status='PASS' if actual==expected else 'FAIL'; checks.append((name,str(actual),str(expected),status,detail)); log.info('%s | %s: %s expected %s',status,name,actual,expected)
        if status=='FAIL': raise RuntimeError(name)
    try:
        con.register('clean_frame',x)
        con.execute('''CREATE TABLE purchases AS SELECT CAST(order_date AS DATE) order_date,product_id,title,category,region,units,unit_price,units*unit_price purchase_value FROM clean_frame''').fetchall()
        con.unregister('clean_frame'); del x
        # Canonical display title/category: most frequent nonblank source label; lexical tie-break.
        # No product identity is inferred across retailers. Retain raw labels in purchases.
        con.execute('''CREATE TABLE product_dimension AS WITH t AS (SELECT product_id,title,count(*) n FROM purchases WHERE title IS NOT NULL GROUP BY 1,2),
            best_t AS (SELECT product_id,title FROM t QUALIFY row_number() OVER(PARTITION BY product_id ORDER BY n DESC,title)=1),
            c AS (SELECT product_id,category,count(*) n FROM purchases WHERE category!='Unclassified' GROUP BY 1,2),
            best_c AS (SELECT product_id,category FROM c QUALIFY row_number() OVER(PARTITION BY product_id ORDER BY n DESC,category)=1),
            p AS (SELECT product_id,count(*) purchase_rows,sum(units) units,count(DISTINCT title) title_variants,count(DISTINCT CASE WHEN category!='Unclassified' THEN category END) category_variants FROM purchases GROUP BY 1)
            SELECT p.*,best_t.title product_name,coalesce(best_c.category,'Unclassified') category FROM p LEFT JOIN best_t USING(product_id) LEFT JOIN best_c USING(product_id)''').fetchall()
        con.execute('ALTER TABLE product_dimension ADD COLUMN digital_screen BOOLEAN').fetchall()
        # Screening only; descriptions are not proof of physical stock availability.
        con.execute("UPDATE product_dimension SET digital_screen=regexp_matches(lower(coalesce(product_name,'')),?) OR regexp_matches(lower(category),'gift_card|digital|subscription')",[DIGITAL]).fetchall()
        con.execute('''CREATE TABLE daily_category AS SELECT order_date,category,sum(units) units,count(*) purchase_rows,sum(purchase_value) purchase_value FROM purchases GROUP BY 1,2''').fetchall()
        con.execute('''CREATE TABLE daily_total AS SELECT order_date,sum(units) units,count(*) purchase_rows,sum(purchase_value) purchase_value FROM purchases GROUP BY 1''').fetchall()
        holidays=holiday_calendar(); con.register('holiday_frame',holidays); con.execute('CREATE TABLE holiday_events AS SELECT year,event,CAST(event_date AS DATE) event_date FROM holiday_frame').fetchall(); con.unregister('holiday_frame')
        check('Source row reconciliation',metrics['Usable purchase rows']+metrics['Excluded purchase rows (union)'],metrics['Source rows'])
        check('Stored usable rows',con.execute('SELECT count(*) FROM purchases').fetchall()[0][0],metrics['Usable purchase rows'])
        check('Stored unit reconciliation',con.execute('SELECT sum(units) FROM purchases').fetchall()[0][0],metrics['Usable units'])
        check('Daily unit reconciliation',con.execute('SELECT sum(units) FROM daily_total').fetchall()[0][0],metrics['Usable units'])
        check('Category unit reconciliation',con.execute('SELECT sum(units) FROM daily_category').fetchall()[0][0],metrics['Usable units'])
        check('Invalid stored purchase keys',con.execute('SELECT count(*) FROM purchases WHERE product_id IS NULL OR order_date IS NULL OR units<=0').fetchall()[0][0],0)
        check('Duplicate product dimension keys',con.execute('SELECT count(*)-count(DISTINCT product_id) FROM product_dimension').fetchall()[0][0],0)
        check('Unmatched product dimension records',con.execute('SELECT count(*) FROM purchases p LEFT JOIN product_dimension d USING(product_id) WHERE d.product_id IS NULL').fetchall()[0][0],0)
        check('Participant fields stored',con.execute("SELECT count(*) FROM information_schema.columns WHERE lower(column_name) LIKE '%responseid%'").fetchall()[0][0],0)
        for k,v in metrics.items():
            if k not in ('Source rows','Usable purchase rows','Usable units'): checks.append((k,str(v),'Reported','INFO','Source quality finding; overlapping exclusions are not added together.'))
        for name,sql in [('Products with conflicting titles','SELECT count(*) FROM product_dimension WHERE title_variants>1'),('Products with conflicting categories','SELECT count(*) FROM product_dimension WHERE category_variants>1'),('Products without names','SELECT count(*) FROM product_dimension WHERE product_name IS NULL'),('Digital/gift screening matches','SELECT count(*) FROM product_dimension WHERE digital_screen')]:
            v=con.execute(sql).fetchall()[0][0]; checks.append((name,str(v),'Reported','INFO','Original metadata retained; deterministic display label or unknown.')); log.info('%s: %s',name,v)
        f=pd.DataFrame(checks,columns=['check_name','actual','expected','status','detail']); con.register('quality_frame',f); con.execute('CREATE TABLE quality_checks AS SELECT * FROM quality_frame').fetchall(); con.unregister('quality_frame')
        manifest=pd.DataFrame([{'file_name':RAW.name,'size_bytes':RAW.stat().st_size,'sha256':sha(RAW),'source':'Open e-commerce 1.0, Harvard Dataverse (DOI: 10.7910/DVN/YGLYDY)','processed_utc':datetime.now(timezone.utc).isoformat()}]); con.register('manifest_frame',manifest); con.execute('CREATE TABLE source_manifest AS SELECT * FROM manifest_frame').fetchall(); con.unregister('manifest_frame')
        con.execute('''CREATE TABLE pipeline_run AS SELECT ? AS source_rows,count(*) AS usable_rows,sum(units) AS units,min(order_date) first_date,max(order_date) last_date,count(DISTINCT product_id) products,count(DISTINCT category) categories,? AS elapsed_seconds FROM purchases''',[metrics['Source rows'],time.perf_counter()-t]).fetchall(); con.execute('CHECKPOINT').fetchall()
    finally: con.close()
    stage.replace(DB)
    log.info('SUCCESS: %s | %.1f seconds',DB,time.perf_counter()-t)

if __name__=='__main__': main()
