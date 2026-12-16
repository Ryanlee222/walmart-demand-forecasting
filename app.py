"""Local-only independent retail analytics for Walmart and Amazon."""
import csv, math, time, uuid, hashlib
from product_catalog import FIELDS, load_catalog, validate_catalog, save_catalog, suggested_action
from datetime import datetime, timezone
from html import escape
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
px.defaults.color_discrete_sequence = ['#60a5fa','#f6bf69','#46c4ac','#a78bfa','#f18a9a']
from common import DB as WALMART_DB, LOG as WALMART_LOG, connect as base_connect
from amazon_pipeline import DB as AMAZON_DB, LOG as AMAZON_LOG
from amazon_dashboard import render_amazon
from event_filters import sales_dates, event_metrics

UI_VERSION = '8.0 — Walmart & Amazon Analytics'
st.set_page_config(page_title='AI-Driven Demand Forecasting', page_icon='📈', layout='wide', initial_sidebar_state='expanded')
st.markdown("""
<style>
/* Dark analytics design, matching the GTD reference. */
.stApp {background: #0e1520; color: #e8eef8;}
[data-testid="stHeader"] {background: #0e1520;}
.block-container {padding-top: 2.35rem; padding-bottom: 3rem; max-width: 1440px;}
[data-testid="stSidebar"] {background: #111b29; border-right: 1px solid #263448;}
[data-testid="stSidebar"] [data-testid="stSidebarContent"] {padding-top: 1.1rem;}
[data-testid="stSidebar"] [data-testid="stButton"] button {
    min-height: 42px; border-radius: 6px; border: 1px solid transparent;
    background: transparent; color: #c8d5e7; font-weight: 500;
    justify-content: flex-start; text-align: left; padding: .55rem .85rem;
    box-shadow: none; transition: background .15s ease, border-color .15s ease;
}
[data-testid="stSidebar"] [data-testid="stButton"] button:hover {
    background: #1a2a40; border-color: #31465f; color: #fff;
}
[data-testid="stSidebar"] [data-testid="stButton"] button[kind="primary"],
[data-testid="stSidebar"] [data-testid="stButton"] button[data-testid="stBaseButton-primary"] {
    background: #243c55; border-color: #3c5978; color: #9acbff;
    font-weight: 650;
}
[data-testid="stSidebar"] .st-key-refresh_dashboard button {
    background: #1b293b; border: 1px solid #30435a;
}
[data-testid="stMetric"] {
    background: #141f30; border: 1px solid #26374c;
    border-radius: 10px; padding: 16px 17px; min-height: 105px;
}
[data-testid="stMetricLabel"] {color: #a4b5cc;}
[data-testid="stMetricValue"] {color: #f1f6ff; font-weight: 680; letter-spacing: -.025em;}
h1,h2,h3 {color: #edf4ff; letter-spacing: -.025em;}
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {color: #b1bfd2 !important;}
hr {border-color: #2b394b !important;}
.sidebar-heading {font-size: 2.05rem; font-weight: 780; line-height: 1.16; letter-spacing: -.035em; color: #f1f6ff; margin: 0 0 12px; overflow-wrap: normal;}
.menu-heading {font-size: .70rem; font-weight: 700; letter-spacing: .12em; color: #8fa5c0; text-transform: uppercase; margin: 5px 0 22px; padding-bottom: 8px;}
[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {gap: .65rem;}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {color: #a4b5cc;}
[data-testid="stSidebar"] .st-key-analysis_menu_0 {margin-top: 12px;}
[data-testid="stPlotlyChart"] {border: 1px solid #233247; border-radius: 10px; padding: 5px 10px; background: #111b29;}
.lineage-card {min-height: 132px; background: #141f30; border: 1px solid #2a3b51; border-radius: 10px; padding: 15px 9px; text-align: center; display: flex; flex-direction: column; align-items: center; justify-content: center;}
.lineage-card.last {background: #243c55; border-color: #527da8;}
.lineage-step {font-size: .70rem; color: #83baff; font-weight: 700; letter-spacing: .1em; margin-bottom: 10px;}
.lineage-name {font-size: .91rem; font-weight: 680; color: #edf4ff; margin-bottom: 7px;}
.lineage-detail {font-size: .74rem; color: #b0bfd2; line-height: 1.5;}
.lineage-arrow {color: #78b8ff; font-size: 1.5rem; text-align: center; padding-top: 46px;}
</style>
""", unsafe_allow_html=True)
@st.cache_data(ttl=300,show_spinner=False)
def query(database_path, sql, params=(), revision=0):
    with base_connect(database_path,read_only=True) as con: return con.execute(sql,list(params)).fetchdf()

def q(sql,params=()): return query(str(DB),sql,tuple(params),rev)
def connect(read_only=True): return base_connect(DB,read_only=read_only)
def number(x): return f'{x:,.0f}' if pd.notna(x) else 'N/A'
def money(x): return f'${x:,.2f}' if pd.notna(x) else 'N/A'
def chart(fig):
    # Bold, high-contrast titles across every chart; translate common technical field names.
    title = fig.layout.title.text or ''
    fig.update_layout(title=dict(text=f'<b>{title}</b>', x=0.035, xanchor='left'))
    fig.update_layout(template='plotly_dark', paper_bgcolor='#111b29', plot_bgcolor='#111b29',
        font=dict(color='#c6d4e8', family='Arial, sans-serif', size=12),
        title_font=dict(color='#f1f6ff', size=20, family='Arial, sans-serif'), colorway=['#60a5fa','#f6bf69','#46c4ac','#a78bfa','#f18a9a'],
        margin=dict(l=12,r=12,t=66,b=36), legend_title_text='', height=350,
        hoverlabel=dict(bgcolor='#243c55',font_color='#f1f6ff'))
    fig.update_xaxes(gridcolor='#253346', zerolinecolor='#34465e')
    fig.update_yaxes(gridcolor='#253346', zerolinecolor='#34465e')
    labels = {'week_start':'Week starting','units':'Units sold','revenue':'Estimated sales value ($)','month':'Calendar month','event_week':'Event period','prediction':'Predicted units','item_id':'Product ID','value':'Units','change_units':'Change in units sold','forecast_units':'Predicted units','store_id':'Store','cat_id':'Category','product_label':'Product','chart_label':'Product','prior_units':'Previous four weeks','recent_units':'Latest four weeks','change_pct':'Sales change (%)','forecast_change':'Predicted change in units','units_without_price':'Units without known price','variable':'Comparison'}
    for axis in (fig.layout.xaxis, fig.layout.yaxis):
        if axis.title.text in labels: axis.title.text = labels[axis.title.text]
    legend_names = {'actual':'Actual sales','prediction':'AI prediction','baseline':'Historical average','predicted_units':'AI prediction','baseline_units':'Historical average'}
    for trace in fig.data:
        if trace.name in legend_names: trace.name = legend_names[trace.name]
        if isinstance(trace.hovertemplate,str):
            for raw,label in {**labels,**legend_names}.items():
                trace.hovertemplate=trace.hovertemplate.replace(raw+'=',label+': ').replace('>'+raw+'<','>'+label+'<')
    if any(getattr(trace,'orientation',None)=='h' for trace in fig.data):
        fig.update_layout(height=max(350,90+28*max(len(trace.y) for trace in fig.data)))
        fig.update_yaxes(automargin=True)
    st.plotly_chart(fig, width='stretch', theme=None, config={'displaylogo':False})

def score(frame, col):
    a=frame.actual.to_numpy(dtype=float); p=frame[col].to_numpy(dtype=float); d=np.abs(a).sum()
    return [np.abs(p-a).mean(), np.abs(p-a).sum()/d*100 if d else np.nan, (p-a).sum()/d*100 if d else np.nan]

def pct(v): return f'{v:.2f}%' if pd.notna(v) else 'N/A'

PAGES = ['Executive Overview', 'Sales Analysis', 'Product Action Center', 'AI Forecasting', 'Operational Planning', 'Data Governance']
if 'analysis_page' not in st.session_state or st.session_state.analysis_page not in PAGES:
    st.session_state.analysis_page = PAGES[0]

def navigate(label):
    st.session_state.analysis_page = label

with st.sidebar:
    st.markdown('<div class="sidebar-heading">AI-Driven<br>Demand Forecasting</div>', unsafe_allow_html=True)
    st.caption('Retail Intelligence & Planning')
    st.divider()
    st.markdown('<div class="menu-heading">Analysis Menu</div>', unsafe_allow_html=True)
    for idx, label in enumerate(PAGES):
        st.button(label, key=f'analysis_menu_{idx}', width='stretch',
                  type='primary' if st.session_state.analysis_page == label else 'secondary',
                  on_click=navigate, args=(label,))
    st.divider()
    st.markdown('<div class="menu-heading">Data Source</div>',unsafe_allow_html=True)
    def reset_source():
        for k in list(st.session_state.keys()):
            if k not in ('analysis_page','retail_source') and not k.startswith('analysis_menu_'):
                del st.session_state[k]
    source=st.selectbox('Data source',['Walmart M5','Amazon E-commerce'],key='retail_source',label_visibility='collapsed',on_change=reset_source)
    amazon=source == 'Amazon E-commerce'
    st.caption('Supplementary online purchase sample' if amazon else 'Primary Walmart project dataset')
    st.caption('Historical data only · not a live retail connection.')
    if st.button('Refresh results', key='refresh_dashboard', width='stretch'):
        st.cache_data.clear()
        st.rerun()
    with st.expander('Terms and abbreviations'):
        st.markdown('**AI:** Artificial intelligence.  \n**SKU:** Stock Keeping Unit (product identifier).  \n**UPC:** Universal Product Code (barcode).  \n**M5:** Historical Walmart forecasting dataset.  \n**MAE:** Mean Absolute Error (average error in units).  \n**WAPE:** Weighted Absolute Percentage Error (percentage forecast error).  \n**SQL:** Structured Query Language (database queries).  \n**CSV:** Comma-separated values (data file).  \n**SHA-256:** File integrity fingerprint.  \n**BI:** Business intelligence.')
    st.caption(f'Dashboard UI {UI_VERSION}')

page = st.session_state.analysis_page
DB=AMAZON_DB if amazon else WALMART_DB
LOG=AMAZON_LOG if amazon else WALMART_LOG
if not DB.exists():
    st.title(source)
    st.warning('This data source has not been prepared yet.')
    st.code('python amazon_pipeline.py\npython amazon_forecasting.py' if amazon else 'python data_pipeline.py\npython forecasting.py',language='powershell')
    st.stop()
rev=DB.stat().st_mtime_ns
if amazon:
    render_amazon(page,q,chart,LOG)
    st.stop()
run=q('SELECT * FROM pipeline_run').iloc[0]
record_label='Daily observations'
record_count=run.daily_rows
st.caption(f'ACTIVE DATA SOURCE  ·  {source}  |  {pd.Timestamp(run.first_date):%Y-%m-%d} to {pd.Timestamp(run.last_date):%Y-%m-%d}')
series=q('SELECT series_id,store_id,item_id,dept_id,cat_id,state_id FROM series ORDER BY store_id,item_id')
CATALOG_PATH=DB.parent.parent/'data'/'catalog'/'product_master.csv'
try:
    catalog=load_catalog(CATALOG_PATH, series.item_id.unique())
except Exception as exc:
    st.warning(f'Product catalog could not be loaded: {exc}. Original product identifiers are still available.')
    catalog=pd.DataFrame(columns=FIELDS)
name_map=catalog.set_index('item_id').to_dict('index')


def category_label(value):
    return value.replace('_', ' ').title() if value != 'All categories' else value

def department_label(value):
    if value == 'All departments':
        return value
    cat, sep, group = value.rpartition('_')
    return f'{cat.title()} · Department {group}' if sep else value

def product_label(value):
    if value == 'All products':
        return value
    dept, sep, _ = value.rpartition('_')
    if value in name_map:
        return f"{name_map[value]['product_name']} — {value}"
    return f'{department_label(dept)} — {value} (name unavailable)' if sep else value

def scoped_select(column, label, options, key, formatter=str):
    # Prevent a previously selected child from surviving a parent filter change.
    if key in st.session_state and st.session_state[key] not in options:
        st.session_state[key] = options[0]
    return column.selectbox(label, options, key=key, format_func=formatter)

def product_filters(key, single=False):
    a,b,c,d=st.columns([1,1,1.1,1.85])
    store_options=sorted(series.store_id.unique().tolist())
    if not single: store_options=['All stores']+store_options
    store=scoped_select(a,'Store',store_options,key+'store')
    sf=series if store=='All stores' else series[series.store_id==store]
    category=scoped_select(b,'Category',['All categories']+sorted(sf.cat_id.unique().tolist()),key+'cat',category_label)
    if category!='All categories': sf=sf[sf.cat_id==category]
    dept=scoped_select(c,'Department',['All departments']+sorted(sf.dept_id.unique().tolist()),key+'dept',department_label)
    if dept!='All departments': sf=sf[sf.dept_id==dept]
    products=sorted(sf.item_id.unique().tolist())
    if not single: products=['All products']+products
    item=scoped_select(d,'Product / item ID',products,key+'item',product_label)
    st.caption(f'{sf.item_id.nunique():,} matching products. Product descriptions and identifiers reflect the selected source.')
    return store,category,dept,item,sf

def select_scope(key):
    store,category,dept,item,_=product_filters(key)
    clauses=[]; params=[]
    for col,value,allv in [('store_id',store,'All stores'),('cat_id',category,'All categories'),('dept_id',dept,'All departments'),('item_id',item,'All products')]:
        if value!=allv: clauses.append(f's.{col}=?'); params.append(value)
    return (' AND '.join(clauses) or 'TRUE'),tuple(params)

has_model=bool(q("SELECT count(*) n FROM information_schema.tables WHERE table_name='forecasts'").iloc[0].n)
if page=='Executive Overview':
    st.title('Executive Overview')
    st.caption('Monitor historical retail performance, demand patterns and forecast accuracy across the selected dataset.')
    st.divider()
    totals=q('SELECT sum(units) units,sum(revenue) revenue,sum(units_without_price) missing FROM sales_summary').iloc[0]
    cards=st.columns(4)
    for c,label,val in zip(cards,[record_label,'Stores','Unique products','Historical units sold'],[number(record_count),number(series.store_id.nunique()),number(series.item_id.nunique()),number(totals.units)]): c.metric(label,val)
    st.caption(f'Historical coverage: {pd.Timestamp(run.first_date):%Y-%m-%d} to {pd.Timestamp(run.last_date):%Y-%m-%d}. Records are store/product/day observations, not individual transactions. Online and in-store channels are not separately identified.')
    trend=q('SELECT week_start,sum(units) units FROM sales_summary GROUP BY 1 ORDER BY 1')
    chart(px.line(trend,x='week_start',y='units',title='Historical weekly sales · all stores',labels={'week_start':'Week','units':'Units sold'}))
    a,b=st.columns(2)
    with a:
        stores=q('SELECT store_id,sum(units) units FROM sales_summary GROUP BY 1 ORDER BY 2 DESC')
        chart(px.bar(stores,x='store_id',y='units',title='Volume by store',labels={'store_id':'Store','units':'Units sold'}))
    with b:
        cats=q('SELECT cat_id,sum(units) units FROM sales_summary GROUP BY 1 ORDER BY 2 DESC')
        chart(px.bar(cats,x='cat_id',y='units',title='Volume by product category',labels={'cat_id':'Category','units':'Units sold'}))
    if has_model:
        f=q("SELECT actual,prediction,baseline FROM forecasts WHERE kind='backtest'"); m=score(f,'prediction'); base=score(f,'baseline')
        c1,c2,c3=st.columns(3); c1.metric('AI forecast error',pct(m[1])); c2.metric('Historical average error',pct(base[1])); c3.metric('Forecast bias',pct(m[2])); st.caption('Forecast error uses Weighted Absolute Percentage Error (WAPE): total absolute prediction error divided by total actual sales. Lower is better. Negative bias means the model predicts too few units overall.')
    st.info('Actual inventory levels, purchase orders and payroll are not supplied in the selected analytical data. Operational Planning uses user-entered scenarios only.')

elif page=='Sales Analysis':
    st.title('Sales Analysis')
    st.caption('Explore historical sales by exact dates, products, stores and major shopping events.')
    st.divider()
    where,params=select_scope('sales')
    ev=q("SELECT event_name_1 AS event,sale_date AS event_date FROM calendar WHERE event_name_1 IS NOT NULL UNION SELECT event_name_2,sale_date FROM calendar WHERE event_name_2 IS NOT NULL")
    first,last,event=sales_dates(run.first_date,run.last_date,'m5_sales',ev)
    frame=q(f'''SELECT s.sale_date AS date,sum(s.units) units,sum(s.units*s.sell_price) revenue,
        sum(CASE WHEN s.sell_price IS NULL THEN s.units ELSE 0 END) units_without_price
        FROM daily_sales s WHERE {where} AND s.sale_date BETWEEN ? AND ? GROUP BY 1 ORDER BY 1''',params+(first,last))
    if frame.empty: st.warning('No matching sales.'); st.stop()
    a,b,c=st.columns(3); a.metric('Units sold',number(frame.units.sum())); b.metric('Estimated sales value',money(frame.revenue.sum(min_count=1))); c.metric('Units without price',number(frame.units_without_price.sum()))
    st.caption('Estimated sales value = units × published selling price where available. Not booked revenue or profit.')
    event_metrics(frame,event,'date','units','Units sold')
    gran=st.selectbox('Chart time interval',['Daily','Weekly','Monthly'],index=0 if event else 1,key='m5_sales_interval')
    trend=frame.copy(); trend['date']=pd.to_datetime(trend.date)
    if gran!='Daily':
        trend['date']=trend.date.dt.to_period('W-SUN' if gran=='Weekly' else 'M').dt.start_time
        trend=trend.groupby('date',as_index=False).agg(units=('units','sum'),revenue=('revenue',lambda v:v.sum(min_count=1)))
    fig=px.line(trend,x='date',y='units',title=f'{gran} sales trend',labels={'date':'Date','units':'Units sold'})
    if event and gran=='Daily': fig.add_vline(x=pd.Timestamp(event).timestamp()*1000,line_dash='dash',line_color='#f6bf69')
    chart(fig)
    chart(px.line(trend,x='date',y='revenue',title='Estimated sales value over time',labels={'date':'Date','revenue':'Estimated sales value ($)'}))
    top=q(f'''SELECT s.item_id,sum(s.units) units FROM daily_sales s WHERE {where} AND s.sale_date BETWEEN ? AND ? GROUP BY 1 ORDER BY 2 DESC LIMIT 15''',params+(first,last))
    top['Product']=top.item_id.map(product_label)
    chart(px.bar(top.sort_values('units'),x='units',y='Product',orientation='h',title='Top products by sales in selected period',labels={'units':'Units sold'}))
    st.dataframe(frame.rename(columns={'date':'Date','units':'Units sold','revenue':'Estimated sales value','units_without_price':'Units without known price'}),width='stretch',hide_index=True)

elif page=='Product Action Center':
    st.title('Product Action Center')
    st.caption('Identify high-volume products, changes in historical sales and forecast priorities across the selected retail scope.')
    st.divider()
    where,params=select_scope('intelligence')
    last=pd.Timestamp(q('SELECT max(week_start) AS latest FROM weekly_complete').iloc[0].latest)
    recent_start=(last-pd.Timedelta(weeks=3)).date()
    prior_start=(last-pd.Timedelta(weeks=7)).date()
    recent_end=(last+pd.Timedelta(days=6)).date()
    prior_end=(last-pd.Timedelta(weeks=3)-pd.Timedelta(days=1)).date()
    st.caption(f'Previous four complete weeks: {prior_start:%b %d, %Y} – {prior_end:%b %d, %Y} | Latest four complete weeks: {recent_start:%b %d, %Y} – {recent_end:%b %d, %Y}.')
    ranked=q(f'''SELECT s.item_id,s.cat_id,s.dept_id,
        SUM(CASE WHEN w.week_start < CAST(? AS DATE) THEN w.units ELSE 0 END) AS prior_units,
        SUM(CASE WHEN w.week_start >= CAST(? AS DATE) THEN w.units ELSE 0 END) AS recent_units
        FROM weekly_complete w JOIN series s USING(series_id)
        WHERE w.week_start BETWEEN CAST(? AS DATE) AND CAST(? AS DATE) AND {where}
        GROUP BY 1,2,3''',(recent_start,recent_start,prior_start,last.date())+params)
    if ranked.empty: st.warning('No products match the selected scope.'); st.stop()
    ranked['change_units']=ranked.recent_units-ranked.prior_units
    ranked['change_pct']=np.where(ranked.prior_units>0,ranked.change_units/ranked.prior_units.replace(0,np.nan)*100,np.nan)
    ranked['trend']=np.select([ranked.change_units>0,ranked.change_units<0],['Increasing','Declining'],default='Stable')
    ranked['product_label']=ranked.item_id.map(product_label)
    if has_model:
        pred=q(f'''SELECT s.item_id,SUM(f.prediction) AS forecast_units
            FROM forecasts f JOIN series s USING(series_id)
            WHERE f.kind='future' AND {where} GROUP BY 1''',params)
        ranked=ranked.merge(pred,on='item_id',how='left',validate='one_to_one')
        ranked['forecast_change']=ranked.forecast_units-ranked.recent_units
    if not has_model: ranked['forecast_units']=np.nan
    actions=[suggested_action(r.recent_units,r.forecast_units,r.change_units) for r in ranked.itertuples()]
    ranked['outlook']=[x[0] for x in actions]; ranked['action']=[x[1] for x in actions]
    ranked['identity_status']=np.where(ranked.item_id.isin(name_map),'Catalog name supplied','Name unavailable')
    ranked['product_name']=ranked.item_id.map(lambda v: name_map.get(v,{}).get('product_name','Name unavailable'))
    ranked['chart_label']=ranked.item_id.map(lambda v: f"{name_map[v]['product_name'][:38]} · {name_map[v].get('upc',v)}" if v in name_map else v)
    a,b,c,d=st.columns(4)
    a.metric('Products increasing',number((ranked.change_units>0).sum()))
    b.metric('Products declining',number((ranked.change_units<0).sum()))
    c.metric('Latest 4-week sales',number(ranked.recent_units.sum()))
    d.metric('Next 4-week forecast',number(ranked.forecast_units.sum(min_count=1)) if has_model else 'Not trained')
    st.caption('Historical sales changes use equal four-week windows. Forecast units represent modeled sales demand after the historical cutoff, not current demand or verified stock shortages.')
    st.subheader('Recommended product reviews')
    st.caption('Review flags use predicted sales versus the latest four weeks: a rise of at least 10%, a decline of at least 10%, or otherwise broadly stable. These are proposed screening rules, not verified stock shortages or automatic orders. Without forecasts the flags use historical sales direction.')
    if has_model:
        a,b,c=st.columns(3)
        a.metric('Expected to rise',number(ranked.outlook.isin(['Expected to rise','Check renewed demand']).sum()))
        b.metric('Expected to decline',number(ranked.outlook.eq('Expected to decline').sum()))
        c.metric('Broadly stable',number(ranked.outlook.eq('Broadly stable').sum()))
    st.subheader('Product trend leaders')
    rising=ranked[ranked.change_units>0].nlargest(10,'change_units').sort_values('change_units')
    falling=ranked[ranked.change_units<0].nsmallest(10,'change_units').sort_values('change_units',ascending=False)
    a,b=st.columns(2)
    with a:
        if rising.empty: st.info('No products increased in the selected scope.')
        else: chart(px.bar(rising,x='change_units',y='chart_label',orientation='h',title='Top 10 increasing products',labels={'change_units':'Additional units sold','chart_label':'Product'},hover_data=['prior_units','recent_units','change_pct','product_label'],color_discrete_sequence=['#46c4ac']))
    with b:
        if falling.empty: st.info('No products declined in the selected scope.')
        else: chart(px.bar(falling,x='change_units',y='chart_label',orientation='h',title='Top 10 declining products',labels={'change_units':'Change in units sold','chart_label':'Product'},hover_data=['prior_units','recent_units','change_pct','product_label'],color_discrete_sequence=['#f18a9a']))
    if has_model:
        st.subheader('Forecast priorities')
        st.caption('Review high predicted-volume items first; confirm inventory and inbound orders in Operational Planning before making replenishment decisions.')
        top=ranked.nlargest(15,'forecast_units').sort_values('forecast_units')
        chart(px.bar(top,x='forecast_units',y='chart_label',orientation='h',title='Top 15 products by predicted sales over the next four weeks',labels={'forecast_units':'Predicted units','chart_label':'Product'},hover_data=['recent_units','forecast_change','product_label']))
    st.subheader('Search and compare products')
    a,b,c,d=st.columns([2,1,1.4,1.4])
    text=a.text_input('Search product name, ID, brand or barcode',key='intel_search').strip()
    trend_filter=b.selectbox('Sales trend',['All trends','Increasing','Declining','Stable'],key='intel_trend')
    sort_options={'Highest recent sales':('recent_units',False),'Largest sales increase':('change_units',False),'Largest sales decline':('change_units',True),'Highest growth rate':('change_pct',False)}
    if has_model: sort_options={'Highest forecast demand':('forecast_units',False),**sort_options,'Largest projected increase':('forecast_change',False)}
    sort=c.selectbox('Rank by',list(sort_options),key='intel_sort')
    outlook_filter=d.selectbox('Demand outlook',['All outlooks']+sorted(ranked.outlook.unique().tolist()),key='intel_outlook')
    show=ranked.copy()
    if text:
        searchable=show.product_label+' '+show.item_id.map(lambda v: ' '.join(str(name_map.get(v,{}).get(k,'')) for k in ['brand','upc']))
        show=show[searchable.str.contains(text,case=False,regex=False)]
    if trend_filter!='All trends': show=show[show.trend==trend_filter]
    if outlook_filter!='All outlooks': show=show[show.outlook==outlook_filter]
    col,asc=sort_options[sort]; show=show.sort_values(col,ascending=asc,na_position='last')
    columns=['item_id','product_name','identity_status','prior_units','recent_units','change_units','change_pct','trend','outlook','action']
    if has_model: columns+=['forecast_units','forecast_change']
    display=show[columns].rename(columns={'item_id':'Product ID','product_name':'Product name','identity_status':'Name status','outlook':'Demand outlook','action':'Suggested review','prior_units':'Prior 4 weeks','recent_units':'Latest 4 weeks','change_units':'Unit change','change_pct':'Change (%)','trend':'Sales trend','forecast_units':'Forecast units','forecast_change':'Forecast vs latest'})
    st.caption(f'{len(show):,} matching products. Percentage change is unavailable when prior-period sales were zero; rankings by units avoid exaggerating low-volume changes.')
    st.dataframe(display.round(2),width='stretch',hide_index=True)
    if not show.empty:
        st.subheader('Product performance drill-down')
        chosen=scoped_select(st,'Select a ranked product',show.item_id.tolist(),'intel_detail',product_label)
        history=q(f'''SELECT w.week_start,SUM(w.units) AS units FROM weekly_complete w JOIN series s USING(series_id)
            WHERE {where} AND s.item_id=? AND w.week_start>=CAST(? AS DATE)
            GROUP BY 1 ORDER BY 1''',params+(chosen,(last-pd.Timedelta(weeks=25)).date()))
        history['Series']='Historical sales'
        if has_model:
            future=q(f'''SELECT f.week_start,SUM(f.prediction) AS units FROM forecasts f JOIN series s USING(series_id)
                WHERE f.kind='future' AND {where} AND s.item_id=? GROUP BY 1 ORDER BY 1''',params+(chosen,))
            future['Series']='AI forecast'
            history=pd.concat([history,future],ignore_index=True)
        chart(px.line(history,x='week_start',y='units',color='Series',markers=True,title=f'{escape(name_map.get(chosen,{}).get("product_name",chosen))} · recent sales and forecast',labels={'week_start':'Week','units':'Units'}))
        st.markdown(f"**Suggested review:** {show.loc[show.item_id==chosen,'action'].iloc[0]}")
        stores=sorted(series.loc[series.item_id==chosen,'store_id'].unique().tolist())
        selected_store=st.session_state.get('intelligencestore','All stores')
        handoff_store=scoped_select(st,'Store for inventory review',([selected_store]+[v for v in stores if v!=selected_store]) if selected_store in stores else stores,'handoff_store_'+chosen+'_'+selected_store)
        def open_planning():
            st.session_state.update(operations_store=handoff_store, operations_cat='All categories', operations_dept='All departments', operations_item=chosen, analysis_page='Operational Planning')
        if has_model: st.button('Review this product in Operational Planning',on_click=open_planning,key='open_planning')
        st.caption('Inventory review uses known or explicitly assumed stock inputs. The application cannot determine actual stock shortages from sales alone.')
    st.info('M5 does not disclose product descriptions. Product metadata limitations are documented in Data Governance.')

elif page=='AI Forecasting':
    st.title('AI Demand Forecasting')
    st.caption('Compare AI predictions against actual historical sales and a simple historical average.')
    st.divider()
    if not has_model: st.warning('Run python forecasting.py first.'); st.stop()
    where,params=select_scope('forecast')
    mr=q('SELECT * FROM model_run').iloc[0]
    st.caption(f'LightGBM machine learning model | Four-week predictions | Training observations: {number(mr.training_rows_final)} | Forecast starts after the week of {pd.Timestamp(mr.forecast_origin):%Y-%m-%d}.')
    # Accuracy calculated at the original store/SKU/week grain, not aggregate curves.
    f=q(f'''SELECT f.week_start,f.actual,f.prediction,f.baseline FROM forecasts f JOIN series s USING(series_id)
            WHERE f.kind='backtest' AND {where}''',params)
    if f.empty: st.warning('No matching forecast rows.'); st.stop()
    st.subheader('Product demand outlook — next four weeks')
    outlook=q(f"""WITH latest AS (SELECT max(week_start) cutoff FROM weekly_complete), recent AS (
        SELECT s.item_id,sum(w.units) recent_units FROM weekly_complete w JOIN series s USING(series_id),latest
        WHERE w.week_start BETWEEN latest.cutoff-INTERVAL 3 WEEK AND latest.cutoff AND {where} GROUP BY 1),
        future AS (SELECT s.item_id,sum(f.prediction) predicted_units FROM forecasts f JOIN series s USING(series_id) WHERE f.kind='future' AND {where} GROUP BY 1),
        error AS (SELECT s.item_id,100*sum(abs(f.actual-f.prediction))/nullif(sum(abs(f.actual)),0) forecast_error FROM forecasts f JOIN series s USING(series_id) WHERE f.kind='backtest' AND {where} GROUP BY 1)
        SELECT recent.*,future.predicted_units,error.forecast_error FROM recent JOIN future USING(item_id) LEFT JOIN error USING(item_id)""",params*3)
    outlook['change_units']=outlook.predicted_units-outlook.recent_units
    outlook['change_pct']=100*outlook.change_units/outlook.recent_units.replace(0,np.nan)
    outlook['Product']=outlook.item_id.map(product_label)
    outlook['Suggested review']=[suggested_action(r.recent_units,r.predicted_units,r.change_units)[1] for r in outlook.itertuples()]
    a,b,c=st.columns(3); a.metric('Expected sales units',number(outlook.predicted_units.sum())); b.metric('Expected to rise ≥10%',number((outlook.change_pct>=10).sum())); c.metric('Expected to decline ≥10%',number((outlook.change_pct<=-10).sum()))
    top=outlook.nlargest(10,'predicted_units').sort_values('predicted_units')
    chart(px.bar(top,x='predicted_units',y='Product',orientation='h',title='Products with the highest predicted demand',labels={'predicted_units':'Predicted units'},hover_data=['recent_units','change_pct','forecast_error']))
    st.caption('Forecast error is measured on a four-week historical test; it is not a prediction interval. Review stock and actual incoming orders before changing replenishment.')
    st.dataframe(outlook.sort_values('predicted_units',ascending=False)[['Product','recent_units','predicted_units','change_units','change_pct','forecast_error','Suggested review']].rename(columns={'recent_units':'Latest four weeks','predicted_units':'Predicted four weeks','change_units':'Change (units)','change_pct':'Change (%)','forecast_error':'Historical forecast error (%)'}).round(2),hide_index=True,width='stretch')
    st.subheader('Historical prediction accuracy')
    m=score(f,'prediction'); b=score(f,'baseline')
    x,y,z=st.columns(3); x.metric('Average error (units)',f'{m[0]:.2f}',help='Mean Absolute Error (MAE): average absolute difference between predicted and actual weekly sales for each store/product. Lower is better.'); y.metric('Forecast error (%)',pct(m[1]),help='Weighted Absolute Percentage Error (WAPE): total absolute error divided by total actual sales. Lower is better.'); z.metric('Forecast bias',pct(m[2]),help='Net prediction error divided by total actual sales. Positive means overprediction; negative means underprediction.')
    st.dataframe(pd.DataFrame([m,b],index=['AI model (LightGBM)','Historical average (last four weeks)'],columns=['Average error (units)','Forecast error (%)','Forecast bias (%)']).round(3),width='stretch')
    agg=f.groupby('week_start',as_index=False)[['actual','prediction','baseline']].sum()
    chart(px.line(agg,x='week_start',y=['actual','prediction','baseline'],markers=True,title='Four-week accuracy test: actual sales versus predictions',labels={'value':'Units','week_start':'Week'}))
    fut=q(f'''SELECT f.week_start,sum(f.prediction) predicted_units,sum(f.baseline) baseline_units FROM forecasts f JOIN series s USING(series_id)
       WHERE f.kind='future' AND {where} GROUP BY 1 ORDER BY 1''',params)
    chart(px.line(fut,x='week_start',y=['predicted_units','baseline_units'],markers=True,title='Next four weeks from latest complete historical week'))
    st.dataframe(fut.rename(columns={'week_start':'Week starting','predicted_units':'AI predicted units','baseline_units':'Historical average units'}).round(2),hide_index=True,width='stretch')
    st.caption('The model uses past sales, recent averages, product and store information, seasonal patterns and the latest known prices. Future actual sales were not used when making test predictions. Forecasts follow the selected historical cutoff, not today. This existing weekly Walmart model uses week-of-year seasonality, not explicit event features; exact-date event comparisons are available in Sales Analysis.')
    with st.expander('How to understand forecast accuracy'):
        st.markdown('**Mean Absolute Error (MAE):** average difference in units between actual sales and predictions. **Weighted Absolute Percentage Error (WAPE):** total absolute error divided by total actual sales. **Forecast bias:** net prediction error divided by actual sales; negative means underprediction. Percentage metrics are unavailable when total actual sales are zero. The historical average is a simple comparison model based on the last four weeks.')

elif page=='Operational Planning':
    st.title('Operational Planning')
    st.caption('Evaluate replenishment recommendations, labor costs and inventory scenarios.')
    st.divider()
    st.warning('SIMULATION ONLY — Actual inventory, orders, lead times, labor hours, wages, acquisition costs and waste are not supplied in the analytical data. Inputs below are assumptions, not retailer facts.')
    if not has_model: st.warning('Run python forecasting.py first.'); st.stop()
    store,category,dept,item,subset=product_filters('operations_',single=True)
    sid=subset.loc[subset.item_id==item,'series_id'].iloc[0]
    fut=q("SELECT week_start,prediction FROM forecasts WHERE kind='future' AND series_id=? ORDER BY week_start",(sid,))
    chart(px.bar(fut,x='week_start',y='prediction',title='Forecast demand used by the scenario'))
    st.subheader('Inventory and replenishment')
    a,b,c=st.columns(3); on=a.number_input('Opening stock (units)',min_value=0,value=100); inbound=b.number_input('Inbound units arriving within lead time',min_value=0,value=0); lead=c.selectbox('Lead time (weeks)',[1,2,3,4]);
    a,b,c=st.columns(3); safety=a.number_input('Safety stock (units)',min_value=0,value=20); cost=b.number_input('Assumed unit acquisition cost ($)',min_value=0.0,value=2.0,step=.25); waste=c.number_input('Assumed waste units',min_value=0,value=0)
    demand=float(fut.prediction.iloc[:lead].sum()); available=on+inbound
    shortage=max(0,math.ceil(demand-available)); order=max(0,math.ceil(demand+safety-available)); excess=max(0,available-demand-safety)
    a,b,c,d=st.columns(4); a.metric('Forecast during lead time',number(demand)); b.metric('Projected shortage (units)',number(shortage)); c.metric('Recommended order (units)',number(order)); d.metric('Excess stock value',money(excess*cost))
    st.caption('Suggested order = forecast sales during the delivery wait plus extra safety stock, minus current stock and expected deliveries, rounded up to a whole unit and never below zero. This assumes no other stock movements. Shortages are scenario estimates, not observed stockouts.')
    st.subheader('Labor and operating cost')
    a,b,c=st.columns(3); before=a.number_input('Baseline planning hours / period',min_value=0.,value=30.); after=b.number_input('Scenario planning hours / period',min_value=0.,value=20.); rate=c.number_input('Assumed hourly labor cost ($)',min_value=0.,value=40.)
    a,b,c=st.columns(3); holding=a.number_input('Assumed excess stock holding cost per unit / period ($)',min_value=0.,value=.15); avoid=b.number_input('Assumed avoided inventory loss / period ($)',min_value=0.,value=0.); support=c.number_input('Allocated system operating cost / period ($)',min_value=0.,value=0.)
    labor=(before-after)*rate; waste_cost=waste*cost; holding_cost=excess*holding; benefit=labor+avoid-support
    a,b,c,d=st.columns(4); a.metric('Labor cost difference',money(labor)); b.metric('Scenario waste cost',money(waste_cost)); c.metric('Scenario holding cost',money(holding_cost)); d.metric('Estimated net benefit',money(benefit))
    st.caption('Estimated net benefit = labor savings + assumed avoided inventory losses − system operating cost. Waste/holding are scenario costs, not automatically treated as avoided savings. All monetary inputs must use the same period and avoid double-counting.')
    st.subheader('Planner decision record')
    status=st.radio('Decision',['Approve recommendation','Override recommendation','Defer'],horizontal=True)
    chosen=st.number_input('Planner order quantity',min_value=0,value=int(order),key=f'order_{sid}_{order}') if status=='Override recommendation' else int(order) if status=='Approve recommendation' else None
    reason=st.text_input('Decision note')
    outcome=st.text_input('Optional follow-up outcome (scenario only)')
    if st.button('Save scenario decision'):
        row={'decision_id':str(uuid.uuid4()),'timestamp_utc':datetime.now(timezone.utc).isoformat(),'source':'USER_SCENARIO','store':store,'sku':item,'opening_stock':on,'inbound':inbound,'lead_weeks':lead,'safety_stock':safety,'forecast_units':round(demand,3),'recommended_order':order,'decision':status,'chosen_order':chosen,'note':reason,'outcome':outcome,'baseline_hours':before,'scenario_hours':after,'hourly_rate':rate,'unit_cost':cost,'waste_units':waste,'holding_rate':holding,'avoided_loss':avoid,'operating_cost':support,'net_benefit':benefit}
        path=LOG/'scenario_decisions.csv'; fresh=not path.exists()
        with path.open('a',newline='',encoding='utf-8') as file:
            writer=csv.DictWriter(file,fieldnames=list(row));
            if fresh: writer.writeheader()
            writer.writerow(row)
        st.success('Scenario decision saved locally. No actual purchase order has been placed.')
    path=LOG/'scenario_decisions.csv'
    if path.exists(): st.dataframe(pd.read_csv(path).tail(50),hide_index=True,width='stretch')


else:
    st.title('Data Quality & Governance')
    st.caption('Evaluate data integrity, source provenance, transformation history and pipeline performance.')
    st.divider()
    checks=q('SELECT * FROM quality_checks')
    statuses=checks.status.astype(str).str.upper()
    passed=int(statuses.eq('PASS').sum())
    evaluated=int(statuses.isin(['PASS','FAIL']).sum())
    a,b,c,d=st.columns(4)
    a.metric(record_label,number(record_count))
    b.metric('Complete weekly rows',number(run.complete_weekly_rows))
    c.metric('Validation checks',f'{passed}/{evaluated} passed')
    d.metric('Pipeline duration',f'{run.elapsed_seconds:.1f} sec')
    st.caption('These metrics describe the selected analytical dataset and measured local batch run. Informational entries and warnings are listed separately in Data Validation.')
    st.divider()
    lineage, quality, sources, catalog_tab, operations=st.tabs(['Data Flow & Source Details','Data Validation','Source Inventory','Product Master Data','Monitoring & Limitations'])
    with lineage:
        st.subheader('Data Flow (Data Lineage)')
        st.caption('Follow the data from source files through validation, analytical storage, forecasting and consumption.')
        stages=[('Source','M5 CSV files','Sales · calendar · prices'),
                ('Ingestion','Python / DuckDB','Capture & validation'),
                ('Transformation','DuckDB SQL','Reshape · combine · summarize'),
                ('Destination','Parquet / DuckDB','Daily & weekly data'),
                ('Consumption','LightGBM / Streamlit','Forecasts & analytics')]
        cols=st.columns([1,.16,1,.16,1,.16,1,.16,1])
        for i,(name,tool,detail) in enumerate(stages):
            with cols[i*2]:
                st.markdown(f'<div class="lineage-card {"last" if i==4 else ""}"><div class="lineage-step">{i+1:02d}</div><div class="lineage-name">{name}</div><div class="lineage-detail">{tool}<br>{detail}</div></div>',unsafe_allow_html=True)
            if i<4:
                cols[i*2+1].markdown('<div class="lineage-arrow">→</div>',unsafe_allow_html=True)
        st.markdown('')
        st.dataframe(pd.DataFrame([
            ['Source','sales_train_evaluation.csv / calendar.csv / sell_prices.csv','Original academic data'],
            ['Ingestion','data_pipeline.py','Source checks & SHA-256 manifest'],
            ['Transformation','DuckDB SQL','Store/product/day integration and weekly aggregation'],
            ['Destination','Per-store Parquet / walmart.duckdb',f'{number(record_count)} {record_label.lower()}'],
            ['Forecasting','forecasting.py / LightGBM','Historical accuracy test and four-week forward predictions' if has_model else 'Model not yet trained'],
            ['Product identity','Optional local product master file','Catalog names matched to original identifiers'],
            ['Consumption','app.py / Streamlit / Plotly','Interactive business dashboard and separate operational scenarios']
        ],columns=['Stage','Implementation','Output']),hide_index=True,width='stretch')
        st.caption('Each source is processed independently. M5 sales join calendar and weekly prices. Source fingerprints identify changes; scenario decisions stay separate.')
        st.divider()
        st.subheader('Data Transformation Summary')
        a,b,c=st.columns(3)
        a.metric('Store/product combinations',number(len(series)))
        b.metric(record_label,number(record_count))
        c.metric('Complete weekly records',number(run.complete_weekly_rows))
        if has_model:
            st.subheader('Model run metadata')
            st.dataframe(q('SELECT * FROM model_run').rename(columns={'evaluation_origin':'Accuracy test cutoff week','forecast_origin':'Forecast cutoff week','training_rows_evaluation':'Test model training records','training_rows_final':'Final model training records','trees':'Model decision trees','train_weeks':'Weeks used for training','elapsed_seconds':'Training and prediction time (seconds)'}),hide_index=True,width='stretch')
    with quality:
        st.subheader('Validation Results')
        st.caption('Source integrity, duplicate keys, historical coverage and reconciliation checks for the selected dataset.')
        st.dataframe(checks.rename(columns={'check_name':'Validation check','actual':'Actual result','expected':'Expected result','status':'Status','detail':'Explanation'}),hide_index=True,width='stretch')
    with sources:
        st.subheader('Source Manifest & Provenance')
        st.caption('File fingerprints, size, data classification and processing run identifier.')
        st.dataframe(q('SELECT * FROM source_manifest'),hide_index=True,width='stretch')
        st.info('M5 is historical, academically licensed data with restricted redistribution. It is not a live connection to Walmart.')
        st.subheader('Product Hierarchy')
        a,b,c=st.columns(3)
        a.metric('Categories',number(series.cat_id.nunique()))
        b.metric('Departments',number(series.dept_id.nunique()))
        c.metric('Product identifiers',number(series.item_id.nunique()))
        hierarchy=series.groupby(['cat_id','dept_id'],as_index=False).agg(products=('item_id','nunique'))
        hierarchy.columns=['Category ID','Department ID','Unique products']
        st.dataframe(hierarchy,hide_index=True,width='stretch')
        st.caption('Product identities come from the selected source. No cross-retailer product identity mapping is attempted.')
        st.metric('Available product descriptions',f'{len(catalog):,} / {series.item_id.nunique():,}')
    with catalog_tab:
        st.title('Product Catalog Management')
        st.caption('Connect product identifiers to understandable product names and other business information without altering historical sales or forecasts.')
        st.divider()
        total=series.item_id.nunique(); mapped=len(catalog)
        a,b,c=st.columns(3); a.metric('Products in dataset',number(total)); b.metric('Catalog names supplied',number(mapped)); c.metric('Names unavailable',number(total-mapped))
        st.progress(mapped/total if total else 0.,text=f'{mapped/total*100:.1f}% name coverage' if total else 'No products')
        st.info('M5 has no real product-name lookup. A catalog must contain an authorized mapping to the exact M5 item identifiers. Import validation checks structure and matching identifiers, not the truth of a product name. No names have been invented.')
        st.subheader('Import product master data')
        st.caption('CSV (comma-separated values) columns: item_id, product_name, brand, upc (Universal Product Code / barcode), source. Product ID, name and source are required; brand and barcode are optional. Only import mappings you are permitted to use. Fill in the products you can identify and remove all unused rows before uploading.')
        template=pd.DataFrame({'item_id':sorted(series.item_id.unique()),'product_name':'','brand':'','upc':'','source':''})
        st.download_button('Download blank catalog template',template.to_csv(index=False).encode('utf-8-sig'),file_name='product_master_template.csv',mime='text/csv',key='template')
        uploaded=st.file_uploader('Upload product catalog file',type=['csv'],key='catalog_upload')
        if uploaded is not None:
            try:
                candidate=validate_catalog(uploaded.getvalue(),series.item_id.unique())
            except Exception as exc:
                st.error(f'Import rejected: {exc}')
            else:
                st.success(f'{len(candidate):,} product mappings passed file and identifier checks.')
                st.dataframe(candidate.head(20).rename(columns={'item_id':'Product ID','product_name':'Product name','upc':'Barcode','brand':'Brand','source':'Mapping source'}),hide_index=True,width='stretch')
                agreed=st.checkbox('I confirm I have permission to use these mappings and have checked their source.',key='catalog_confirm')
                if st.button('Save catalog (replace existing mappings)',disabled=not agreed,key='catalog_save'):
                    try:
                        digest=save_catalog(candidate,CATALOG_PATH)
                        with (LOG/'catalog_import.log').open('a',encoding='utf-8') as log:
                            log.write(f'{datetime.now(timezone.utc).isoformat()} | {len(candidate)} rows | SHA-256 {digest}\n')
                    except OSError as exc: st.error(f'Could not save the catalog or import log: {exc}')
                    else: st.rerun()
        st.subheader('Search the product catalog')
        master=series[['item_id','dept_id','cat_id']].drop_duplicates('item_id').merge(catalog,on='item_id',how='left',validate='one_to_one').fillna('')
        master['Name status']=np.where(master.product_name.ne(''),'Catalog name supplied','Name unavailable')
        search=st.text_input('Search name, product ID, brand or barcode',key='catalog_search').strip()
        only=st.selectbox('Name coverage',['All products','Names supplied','Names unavailable'],key='catalog_status')
        if search: master=master[master[['item_id','product_name','brand','upc']].agg(' '.join,axis=1).str.contains(search,case=False,regex=False)]
        if only=='Names supplied': master=master[master.product_name.ne('')]
        if only=='Names unavailable': master=master[master.product_name.eq('')]
        master['product_name']=master.product_name.replace('','Name unavailable')
        st.caption(f'{len(master):,} matching products. Catalog-supplied names are not independently verified by the application.')
        st.dataframe(master.rename(columns={'item_id':'Product ID','product_name':'Product name','brand':'Brand','upc':'Barcode','source':'Mapping source','cat_id':'Category','dept_id':'Department'}),hide_index=True,width='stretch')
        if CATALOG_PATH.exists(): st.caption('Local catalog file fingerprint (SHA-256, a file integrity hash): '+hashlib.sha256(CATALOG_PATH.read_bytes()).hexdigest())
    with operations:
        st.subheader('Query Response Measurement')
        if st.button('Measure five standard summary queries'):
            timings=[]
            with connect(read_only=True) as con:
                for _ in range(5):
                    t=time.perf_counter(); con.execute('SELECT store_id,sum(units) FROM sales_summary GROUP BY 1').fetchall(); timings.append((time.perf_counter()-t)*1000)
            st.write(f'Median database query time: {np.median(timings):.1f} ms. Maximum: {max(timings):.1f} ms. This measures a local database query, not end-to-end dashboard latency or service availability.')
        st.subheader('Local Operational Logs')
        for name in ('pipeline.log','forecasting.log','catalog_import.log'):
            p=LOG/name
            if p.exists():
                with st.expander(name): st.code('\n'.join(p.read_text(encoding='utf-8',errors='replace').splitlines()[-35:]))
        st.info('Restricted academic dataset; keep the app bound to localhost. Production role-based access, encryption, centralized alerts, recovery time and recovery point objectives, and availability require separate deployment and testing. Do not publish raw or derived data files to GitHub.')
