"""Read-only aggregate profiling of the Amazon purchase history CSV."""
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent
FILE = ROOT / 'data' / 'amazon' / 'raw' / 'amazon-purchases.csv'
COLS = ['Order Date','Purchase Price Per Unit','Quantity','Shipping Address State','Title','ASIN/ISBN (Product Code)','Category']

def run(path):
    df = pd.read_csv(path, usecols=COLS, dtype='string', keep_default_na=False, encoding='utf-8-sig')
    df.columns = [{'Order Date':'date','Purchase Price Per Unit':'price','Quantity':'qty','Shipping Address State':'state','Title':'title','ASIN/ISBN (Product Code)':'product','Category':'category'}[c] for c in df.columns]
    for c in ['product','title','category','state']:
        df[c] = df[c].str.strip()
        df[c] = df[c].mask(df[c].str.lower().isin(['','nan','none','null','n/a']))
    df['date'] = pd.to_datetime(df.date, format='mixed', errors='coerce').dt.normalize()
    df['price'] = pd.to_numeric(df.price.str.strip(), errors='coerce')
    df['qty'] = pd.to_numeric(df.qty.str.strip(), errors='coerce')
    positive = df.qty.notna() & np.isfinite(df.qty) & df.qty.gt(0) & df.qty.mod(1).eq(0)
    valid_price = df.price.notna() & np.isfinite(df.price) & df.price.ge(0)
    valid_date = df.date.notna() & df.date.between(pd.Timestamp('2018-01-01'),pd.Timestamp('2022-12-31'))
    print('\n=== SOURCE QUALITY ===')
    for label, val in [ ('Source purchase rows',len(df)), ('Missing/unparseable dates',df.date.isna().sum()), ('Parsed dates outside 2018–2022',(df.date.notna() & ~valid_date).sum()), ('Missing product code',df['product'].isna().sum()), ('Missing product title',df.title.isna().sum()), ('Missing category',df.category.isna().sum()), ('Missing shipping state',df.state.isna().sum()), ('Invalid or nonpositive/noninteger quantity',(~positive).sum()), ('Negative quantity rows',df.qty.lt(0).sum()), ('Missing, invalid or negative price',(~valid_price).sum()), ('Zero price rows',df.price.eq(0).sum()) ]:
        print(f'{label}: {val:,}')
    # Price validity is independent of unit demand validity. No deduplication of apparently identical orders.
    x = df.loc[valid_date & df['product'].notna() & positive].copy()
    if x.empty: raise ValueError('No valid positive purchase observations.')
    x['qty'] = x.qty.astype('int64')
    x['week'] = x.date - pd.to_timedelta(x.date.dt.weekday, unit='D')
    print('\n=== VALID PURCHASE HISTORY ===')
    print(f'Usable purchase rows: {len(x):,}')
    print(f'Units purchased: {x.qty.sum():,}')
    print(f'Observed date range: {x.date.min():%Y-%m-%d} to {x.date.max():%Y-%m-%d}')
    print(f'Unique product codes: {x["product"].nunique():,}')
    print(f'Unique nonblank categories: {x.category.nunique():,}')
    print(f'Unique nonblank shipping-state values: {x.state.nunique():,}')
    print(f'Products with any nonblank title: {x.loc[x.title.notna(),"product"].nunique():,}')
    print(f'Product codes with multiple distinct nonblank titles: {(x.groupby("product").title.nunique()>1).sum():,}')
    print(f'Product codes with multiple distinct nonblank categories: {(x.groupby("product").category.nunique()>1).sum():,}')
    all_counts=x.groupby('product').size()
    for n in [10,25,50,100,250,500]: print(f'Products with at least {n} purchase records (all years): {(all_counts>=n).sum():,}')
    print('\n=== PURCHASE ROWS AND UNITS BY YEAR ===')
    print(x.groupby(x.date.dt.year).qty.agg(['size','sum']).rename(columns={'size':'purchase_rows','sum':'units'}).to_string())
    print('\n=== TOP 15 CATEGORY LABELS BY PURCHASE ROWS ===')
    print(x.groupby('category',dropna=False).qty.agg(['size','sum']).rename(columns={'size':'purchase_rows','sum':'units'}).sort_values('purchase_rows',ascending=False).head(15).to_string())
    # Conservatively discard the last observed calendar week, reserve the prior four weeks for testing.
    latest_week=x.week.max()-pd.Timedelta(weeks=1)
    train_end=latest_week-pd.Timedelta(weeks=4)
    train_start=train_end-pd.Timedelta(weeks=51)
    t=x.loc[x.week.between(train_start,train_end)].copy()
    recent=t.loc[t.week>=train_end-pd.Timedelta(weeks=7)].groupby('product').size()
    stats=t.groupby('product').agg(records=('qty','size'),units=('qty','sum'),active_weeks=('week','nunique'),active_days=('date','nunique'),named=('title','count'))
    stats['recent_records']=recent.reindex(stats.index,fill_value=0)
    # Only information available before the four-week holdout is used for eligibility.
    print('\n=== FORECAST ELIGIBILITY (PROPOSED SCREENING, TRAINING ONLY) ===')
    print(f'Training window: {train_start:%Y-%m-%d} to {train_end+pd.Timedelta(days=6):%Y-%m-%d}')
    print(f'Held-out evaluation window: {train_end+pd.Timedelta(days=7):%Y-%m-%d} to {latest_week+pd.Timedelta(days=6):%Y-%m-%d}')
    for n,w,d in [(25,12,0),(50,20,0),(100,26,0),(100,26,60),(150,35,90)]:
        eligible=stats[(stats.records>=n)&(stats.active_weeks>=w)&(stats.active_days>=d)&(stats.named>0)&(stats.recent_records>0)]
        print(f'>= {n} purchase rows, >= {w} active weeks, >= {d} active days, named, recent activity: {len(eligible):,} products')
    print('\n=== TOP 15 PRODUCTS BY TRAINING PURCHASE COUNT ===')
    top=stats.sort_values('records',ascending=False).head(15).copy()
    names=t.loc[t['product'].isin(top.index)&t.title.notna()].groupby(['product','title']).size().reset_index(name='n').sort_values(['product','n','title'],ascending=[True,False,True]).drop_duplicates('product').set_index('product').title
    top.insert(0,'title',names.reindex(top.index).str.slice(0,95))
    print(top[['title','records','units','active_weeks','active_days','recent_records']].to_string())
    print('\n=== EVENT COVERAGE (ALL VALID PURCHASES, US CALENDAR) ===')
    daily=x.groupby('date').qty.agg(['size','sum'])
    rows=[]
    for year in sorted(x.date.dt.year.unique()):
        nov=pd.Timestamp(year=int(year),month=11,day=1)
        thanks=nov+pd.Timedelta(days=(3-nov.weekday())%7+21)
        for event,day in [('Thanksgiving',thanks),('Black Friday',thanks+pd.Timedelta(days=1)),('Cyber Monday',thanks+pd.Timedelta(days=4)),('Christmas',pd.Timestamp(year=int(year),month=12,day=25))]:
            start,end=day-pd.Timedelta(days=14),day+pd.Timedelta(days=14)
            if start<x.date.min() or end>x.date.max(): continue
            win=daily.loc[start:end]
            rows.append((int(year),event,day.strftime('%Y-%m-%d'),int(win['size'].sum()),int(win['sum'].sum()),len(win)))
    print(pd.DataFrame(rows,columns=['year','event','date','window_purchase_rows','window_units','observed_purchase_days']).to_string(index=False))
    print('\nNOTE: No purchase record in a period does not establish product availability or zero retailer demand. Counts describe the study sample only. Event windows overlap and must not be summed. No individual participant information is used or displayed.')
    print('\nPROFILE COMPLETE — source file unchanged; no database or model modified.')

if __name__=='__main__':
    if not FILE.is_file(): raise SystemExit(f'File not found: {FILE}')
    run(FILE)
