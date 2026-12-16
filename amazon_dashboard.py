"""Amazon study-sample pages, independent from the Walmart database and models."""
from datetime import datetime, timezone
from html import escape
import math, uuid
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from event_filters import sales_dates,event_metrics


def num(x): return f'{x:,.0f}' if pd.notna(x) else 'N/A'
def money(x): return f'${x:,.2f}' if pd.notna(x) else 'N/A'
def pct(x): return f'{x:,.2f}%' if pd.notna(x) else 'N/A'
def cat(x): return str(x).replace('_',' ').title()
def metric_error(f,col):
    d=f.actual.abs().sum()
    return float((f[col]-f.actual).abs().sum()/d*100) if d>0 else np.nan

def show_table(df): st.dataframe(df,hide_index=True,width='stretch')
def chart_name(name,code): return f'{str(name)[:52]} · {code}'

def select_product(q,key,category='All categories',eligible=False):
    term=st.text_input('Search product name or product code',key=key+'_search',placeholder='e.g. bananas, toilet paper, batteries').strip()
    cond=[]; args=[]
    if category!='All categories': cond.append('category=?');args.append(category)
    if term: cond.append("(contains(lower(coalesce(product_name,'')),lower(?)) OR contains(lower(product_id),lower(?)))");args.extend([term,term])
    table='forecast_eligibility' if eligible else 'product_dimension'
    if eligible: cond.append('weekly_eligible')
    w=' AND '.join(cond) or 'TRUE'
    if not term and not eligible: return None
    out=q(f'SELECT product_id,product_name,purchase_rows FROM {table} WHERE {w} ORDER BY purchase_rows DESC,product_id LIMIT 100',args)
    if out.empty: st.info('No matching products.'); return None
    options=out.product_id.tolist(); labels={r.product_id:chart_name(r.product_name if pd.notna(r.product_name) else 'Name unavailable',r.product_id) for r in out.itertuples()}
    if not eligible: options=['All products']+options;labels['All products']='All products (no individual filter)'
    k=key+'_item'
    if k in st.session_state and st.session_state[k] not in options: st.session_state[k]=options[0]
    pid=st.selectbox('Product',options,format_func=lambda x:labels[x],key=k)
    st.caption('Up to 100 matching products, ranked by purchase record count. Enter a more specific search to narrow the list.')
    return None if pid=='All products' else pid


def model_table(q):
    m=q('SELECT * FROM amazon_model_run ORDER BY target_type,frequency')
    m['Comparison']=np.where(m.model_wape<m.baseline_wape,'AI lower error','Historical average lower or equal error')
    return m


def forecast_frame(q,group,freq,ids=None):
    where='target_type=? AND frequency=?';args=[group,freq]
    if ids is not None: where+=' AND target_id=?';args.append(ids)
    return q(f'SELECT * FROM amazon_forecasts WHERE {where} ORDER BY period_start,target_id',args)


def render_amazon(page,q,chart,log_dir):
    run=q('SELECT * FROM pipeline_run').iloc[0]
    has=bool(q("SELECT count(*) n FROM information_schema.tables WHERE table_name='amazon_forecasts'").iloc[0].n)
    first,last=pd.Timestamp(run.first_date),pd.Timestamp(run.last_date)
    st.caption(f'ACTIVE DATA SOURCE · Amazon E-commerce | {first:%Y-%m-%d} to {last:%Y-%m-%d}')
    st.caption('Open e-commerce 1.0 · Research-participant purchase sample, not Amazon-wide sales or Walmart records.')
    st.title('AI Demand Forecasting' if page=='AI Forecasting' else page)
    st.divider()
    if page=='Executive Overview':
        a,b,c,d=st.columns(4);a.metric('Purchase records',num(run.usable_rows));b.metric('Units purchased',num(run.units));c.metric('Unique product codes',num(run.products));d.metric('Category labels',num(q("SELECT count(DISTINCT category) n FROM purchases WHERE category!='Unclassified'").iloc[0].n))
        st.caption('Valid historical records; category labels exclude unclassified purchases. All counts describe the study sample.')
        trend=q("SELECT date_trunc('month',order_date) AS date,sum(units) units FROM daily_total GROUP BY 1 ORDER BY 1")
        chart(px.line(trend,x='date',y='units',title='Monthly online purchase trends',labels={'date':'Month','units':'Units purchased'}))
        a,b=st.columns(2)
        with a:
            x=q('SELECT category,sum(units) units FROM daily_category GROUP BY 1 ORDER BY 2 DESC LIMIT 10');x['Category']=x.category.map(cat)
            chart(px.bar(x.sort_values('units'),x='units',y='Category',orientation='h',title='Most purchased categories',labels={'units':'Units purchased'}))
        with b:
            x=q('SELECT region,sum(units) units FROM purchases GROUP BY 1 ORDER BY 2 DESC LIMIT 10')
            chart(px.bar(x.sort_values('units'),x='units',y='region',orientation='h',title='Top shipping regions',labels={'units':'Units purchased','region':'Shipping region'}))
        if has:
            m=model_table(q);show_table(m[['target_type','frequency','targets','model_wape','baseline_wape','Comparison']].round(2).rename(columns={'target_type':'Forecast level','frequency':'Time interval','targets':'Eligible targets','model_wape':'AI error (%)','baseline_wape':'Historical average error (%)'}))
            st.warning('Individual-product predictions performed worse than the historical average overall. They are experimental forecasts, not reliable ordering instructions.')
    elif page=='Sales Analysis':
        st.caption('Search actual product descriptions, shipping regions, dates and major shopping events.')
        cats=q('SELECT DISTINCT category FROM purchases ORDER BY 1').category.tolist();regions=q('SELECT DISTINCT region FROM purchases ORDER BY 1').region.tolist()
        a,b=st.columns(2);category=a.selectbox('Category',['All categories']+cats,format_func=cat,key='amz_sales_cat');region=b.selectbox('Shipping region',['All regions']+regions,key='amz_sales_region')
        pid=select_product(q,'amz_sales',category)
        start,end,event=sales_dates(first,last,'amz_sales')
        cond=['p.order_date BETWEEN ? AND ?'];args=[start,end]
        if category!='All categories': cond.append('p.category=?');args.append(category)
        if region!='All regions': cond.append('p.region=?');args.append(region)
        if pid: cond.append('p.product_id=?');args.append(pid)
        w=' AND '.join(cond)
        frame=q(f'SELECT p.order_date AS date,sum(p.units) units,count(*) purchase_rows,sum(p.purchase_value) purchase_value FROM purchases p WHERE {w} GROUP BY 1 ORDER BY 1',args)
        if frame.empty: st.info('No purchase records match the selected filters.');return
        a,b,c=st.columns(3);a.metric('Units purchased',num(frame.units.sum()));b.metric('Purchase records',num(frame.purchase_rows.sum()));c.metric('Recorded purchase value',money(frame.purchase_value.sum(min_count=1)))
        st.caption('Purchase value is the recorded price multiplied by quantity. It is not Amazon booked revenue or profit.')
        event_metrics(frame,event,'date','units','Units purchased')
        gran=st.selectbox('Chart time interval',['Daily','Weekly','Monthly'],index=0 if event else 1,key='amz_sales_gran')
        f=frame.copy();f['date']=pd.to_datetime(f.date)
        if gran!='Daily':
            f['date']=f.date.dt.to_period('W-SUN' if gran=='Weekly' else 'M').dt.start_time
            f=f.groupby('date',as_index=False).agg(units=('units','sum'),purchase_value=('purchase_value',lambda v:v.sum(min_count=1)))
        fig=px.line(f,x='date',y='units',title=f'{gran} purchase trend',labels={'date':'Date','units':'Units purchased'})
        if event and gran=='Daily': fig.add_vline(x=pd.Timestamp(event).timestamp()*1000,line_dash='dash',line_color='#f6bf69')
        chart(fig)
        st.caption('Only observed purchase dates are displayed; absence of a record is not evidence of product availability or zero retailer demand.')
        top=q(f'''WITH t AS (SELECT p.product_id,sum(p.units) units,count(*) purchase_rows FROM purchases p WHERE {w} GROUP BY 1 ORDER BY units DESC,product_id LIMIT 20) SELECT t.*,d.product_name FROM t JOIN product_dimension d USING(product_id) ORDER BY units DESC''',args)
        top['Product']=[chart_name(r.product_name if pd.notna(r.product_name) else 'Name unavailable',r.product_id) for r in top.itertuples()]
        chart(px.bar(top.sort_values('units'),x='units',y='Product',orientation='h',title='Top products in the selected period',labels={'units':'Units purchased'},hover_data=['product_name','product_id']))
        show_table(top[['product_name','product_id','units','purchase_rows']].rename(columns={'product_name':'Product name','product_id':'Product code','units':'Units purchased','purchase_rows':'Purchase records'}))
        chart(px.line(f,x='date',y='purchase_value',title='Recorded purchase value over time',labels={'date':'Date','purchase_value':'Purchase value ($)'}))
        show_table(frame.rename(columns={'date':'Date','units':'Units purchased','purchase_rows':'Purchase records','purchase_value':'Recorded purchase value'}))
    elif page=='Product Action Center':
        st.caption('Identify changes in observed online purchases and inspect forecasted product demand where sufficient history exists.')
        if not has: st.warning('Run amazon_forecasting.py first.');return
        start=last-pd.Timedelta(days=55); recent=last-pd.Timedelta(days=27)
        categories=q('SELECT DISTINCT category FROM product_dimension ORDER BY 1').category.tolist()
        category=st.selectbox('Product category',['All categories']+categories,format_func=cat,key='amz_action_cat')
        term=st.text_input('Search product name or code',key='amz_action_search').strip()
        where=['NOT d.digital_screen','d.product_name IS NOT NULL'];params=[recent.date(),recent.date(),start.date(),last.date()]
        if category!='All categories':where.append('d.category=?');params.append(category)
        if term:where.append('(contains(lower(d.product_name),lower(?)) OR contains(lower(d.product_id),lower(?)))');params.extend([term,term])
        ranked=q(f'''WITH h AS (SELECT product_id,sum(CASE WHEN order_date<? THEN units ELSE 0 END) prior_units,sum(CASE WHEN order_date>=? THEN units ELSE 0 END) recent_units FROM purchases WHERE order_date BETWEEN ? AND ? GROUP BY 1), f AS (SELECT target_id,sum(prediction) forecast_units,sum(baseline) average_units FROM amazon_forecasts WHERE target_type='product' AND frequency='weekly' AND kind='future' GROUP BY 1) SELECT h.*,d.product_name,d.category,f.forecast_units,f.average_units FROM h JOIN product_dimension d USING(product_id) LEFT JOIN f ON h.product_id=f.target_id WHERE {' AND '.join(where)}''',params)
        if ranked.empty:st.info('No products match.');return
        ranked['change']=ranked.recent_units-ranked.prior_units
        ranked['growth']=np.where(ranked.prior_units>0,ranked.change/ranked.prior_units*100,np.nan)
        a,b,c=st.columns(3);a.metric('Products with more purchases',num(ranked.change.gt(0).sum()));b.metric('Products with fewer purchases',num(ranked.change.lt(0).sum()));c.metric('Products with weekly forecasts',num(ranked.forecast_units.notna().sum()))
        st.caption(f'Equal 28-day windows: {start:%Y-%m-%d} to {(recent-pd.Timedelta(days=1)):%Y-%m-%d} versus {recent:%Y-%m-%d} to {last:%Y-%m-%d}. Digital/gift screening is heuristic. Changes are observed in the research sample only.')
        for label,subset,color in [('Largest purchase increases',ranked[ranked.change>0].nlargest(12,'change'),'#46c4ac'),('Largest purchase decreases',ranked[ranked.change<0].nsmallest(12,'change'),'#f18a9a')]:
            if not subset.empty:
                subset=subset.copy();subset['Product']=[chart_name(r.product_name,r.product_id) for r in subset.itertuples()]
                chart(px.bar(subset.sort_values('change'),x='change',y='Product',orientation='h',title=label,labels={'change':'Change in purchased units'},hover_data=['product_name','prior_units','recent_units'],color_discrete_sequence=[color]))
        forecast=ranked[ranked.forecast_units.notna()].copy()
        if not forecast.empty:
            # Forecast origin is Dec 25; use the exactly aligned previous four complete weeks, not Dec 31.
            aligned=q("SELECT product_id,sum(units) aligned_units FROM purchases WHERE order_date BETWEEN DATE '2022-11-28' AND DATE '2022-12-25' GROUP BY 1")
            forecast=forecast.merge(aligned,on='product_id',how='left');forecast['aligned_units']=forecast.aligned_units.fillna(0)
            forecast['forecast_change']=forecast.forecast_units-forecast.aligned_units
            forecast['review']=np.where(forecast.forecast_change>0,'Review possible increase',np.where(forecast.forecast_change<0,'Review possible decline','Monitor'))
            st.subheader('Experimental Forecast Priorities')
            st.warning('Product forecasts have high historical errors. Compare with the simple average before reviewing inventory; do not use these as order instructions.')
            show_table(forecast.nlargest(100,'forecast_units')[['product_name','product_id','aligned_units','forecast_units','average_units','forecast_change','review']].round(2).rename(columns={'product_name':'Product name','product_id':'Product code','aligned_units':'Prior four complete weeks','forecast_units':'AI predicted units','average_units':'Historical average prediction','forecast_change':'Predicted change in units','review':'Suggested review'}))
        st.subheader('Searchable Product Rankings')
        sort=st.selectbox('Rank products by',['Latest purchases','Largest increase','Largest decline'],key='amz_action_sort'); field={'Latest purchases':'recent_units','Largest increase':'change','Largest decline':'change'}[sort]
        shown=ranked.sort_values(field,ascending=sort=='Largest decline').head(200)
        show_table(shown[['product_name','product_id','prior_units','recent_units','change','growth']].round(2).rename(columns={'product_name':'Product name','product_id':'Product code','prior_units':'Previous 28 days','recent_units':'Latest 28 days','change':'Unit change','growth':'Change (%)'}))
        st.caption('Top 200 matching records. Growth percentage unavailable when previous purchases were zero.')
        labels={r.product_id:chart_name(r.product_name,r.product_id) for r in shown.itertuples()}
        pid=st.selectbox('Investigate a ranked product',list(labels),format_func=lambda x:labels[x],key='amz_action_detail')
        hist=q("SELECT date_trunc('week',order_date) AS date,sum(units) units FROM purchases WHERE product_id=? AND order_date>=DATE '2022-07-01' GROUP BY 1 ORDER BY 1",[pid]);chart(px.line(hist,x='date',y='units',markers=True,title='Recent recorded weekly purchases',labels={'date':'Week','units':'Units purchased'}))
        if pid in set(forecast.product_id):
            def go():st.session_state.update(analysis_page='Operational Planning',amz_plan_item=pid)
            st.button('Review product in Operational Planning',on_click=go)
    elif page=='AI Forecasting':
        if not has:st.warning('Run amazon_forecasting.py first.');return
        st.caption('Compare actual purchases, AI predictions and a historical-average reference. All predictions refer to the historical study period.')
        a,b=st.columns(2);group=a.selectbox('Forecast level',['category','product'],format_func=lambda x:x.title(),key='amz_fc_group');freq=b.selectbox('Forecast interval',['weekly','daily'],format_func=lambda x:x.title(),key='amz_fc_freq')
        targets=q('SELECT DISTINCT f.target_id,e.product_name FROM amazon_forecasts f LEFT JOIN forecast_eligibility e ON f.target_id=e.product_id WHERE f.target_type=? AND f.frequency=? ORDER BY 1',[group,freq])
        names={r.target_id:cat(r.target_id) if group=='category' else chart_name(r.product_name,r.target_id) for r in targets.itertuples()}
        if not names:st.info('No eligible targets.');return
        opts=['All eligible targets']+list(names);sel=st.selectbox('Category or product',opts,format_func=lambda x:names.get(x,x),key=f'amz_fc_target_{group}_{freq}')
        f=forecast_frame(q,group,freq,None if sel=='All eligible targets' else sel);test=f[f.kind=='backtest'].copy();future=f[f.kind=='future'].copy()
        ai,base=metric_error(test,'prediction'),metric_error(test,'baseline')
        a,b,c=st.columns(3);a.metric('AI forecast error',pct(ai));b.metric('Historical average error',pct(base));c.metric('Eligible targets in view',num(f.target_id.nunique()))
        st.caption('Weighted Absolute Percentage Error (WAPE) = total absolute prediction error divided by actual units. Lower is better; over 100% is possible.')
        if pd.isna(ai):st.warning('Percentage error is undefined: no actual units in this test scope.')
        elif ai>=base:st.warning('AI did not outperform the historical average in this test scope. Treat forecasts as experimental.')
        else:st.info('AI had lower error in this historical test scope; this does not guarantee future accuracy.')
        if freq=='daily':
            options={'All test dates':None,'Thanksgiving':'2022-11-24','Black Friday':'2022-11-25','Cyber Monday':'2022-11-28','Christmas':'2022-12-25'}
            e=st.selectbox('Historical forecast event',list(options),key='amz_fc_event');ed=options[e]
            if ed:
                center=pd.Timestamp(ed);days=st.selectbox('Days before and after event',[0,3,7,14],index=2,key='amz_fc_window')
                date=pd.to_datetime(test.period_start);test=test[date.between(center-pd.Timedelta(days=days),center+pd.Timedelta(days=days))]
                if test.empty:st.info('No held-out test observations for this window.');return
                st.caption(f'Event window clipped to the held-out test: {pd.Timestamp(test.period_start.min()):%Y-%m-%d} – {pd.Timestamp(test.period_start.max()):%Y-%m-%d}. Scores above cover the full selected test scope.')
                a,b=st.columns(2);a.metric('Event-window AI error',pct(metric_error(test,'prediction')));b.metric('Event-window average error',pct(metric_error(test,'baseline')))
        hist=test.groupby('period_start',as_index=False)[['actual','prediction','baseline']].sum();chart(px.line(hist,x='period_start',y=['actual','prediction','baseline'],markers=True,title='Historical accuracy test — actual vs predicted purchases',labels={'period_start':'Date / week start','value':'Units purchased'}))
        forward=future.groupby('period_start',as_index=False)[['prediction','baseline']].sum();chart(px.line(forward,x='period_start',y=['prediction','baseline'],markers=True,title='Forward demand from the historical cutoff',labels={'period_start':'Date / week start','value':'Predicted units'}))
        show_table(forward.round(2).rename(columns={'period_start':'Date / week start','prediction':'AI predicted units','baseline':'Historical average prediction'}))
        if sel=='All eligible targets':
            per=future.groupby('target_id',as_index=False)[['prediction','baseline']].sum();errors=test.groupby('target_id').apply(lambda v:metric_error(v,'prediction'));per['test_error']=per.target_id.map(errors);per['Name']=per.target_id.map(names)
            top=per.nlargest(15,'prediction');chart(px.bar(top.sort_values('prediction'),x='prediction',y='Name',orientation='h',title='Highest predicted demand among eligible targets',labels={'prediction':'Predicted units','Name':'Product or category'}));show_table(per.nlargest(100,'prediction').round(2).rename(columns={'target_id':'Source identifier','prediction':'AI predicted units','baseline':'Historical average prediction','test_error':'Historical test error (%)'}))
        st.caption('Calendar features include distance to major events. Daily and weekly models are separate and may not reconcile exactly. No actual purchases after the historical forecast origin enter recursive predictions. Product and category predictions cover different cohorts; do not add them together.')
    elif page=='Operational Planning':
        if not has:st.warning('Run amazon_forecasting.py first.');return
        st.warning('SIMULATION ONLY — Amazon sample purchases are not retailer-wide demand. Actual stock, lead times, costs and orders are unavailable; no real ordering recommendations are generated.')
        elig=q('SELECT product_id,product_name FROM forecast_eligibility WHERE weekly_eligible ORDER BY purchase_rows DESC');names={r.product_id:chart_name(r.product_name,r.product_id) for r in elig.itertuples()}
        if not names:st.info('No eligible products.');return
        pid=st.selectbox('Product for illustrative scenario',list(names),format_func=lambda x:names[x],key='amz_plan_item')
        f=forecast_frame(q,'product','weekly',pid);hist=f[f.kind=='backtest'];future=f[f.kind=='future'].sort_values('period_start')
        a,b=st.columns(2);a.metric('Product AI historical error',pct(metric_error(hist,'prediction')));b.metric('Product average historical error',pct(metric_error(hist,'baseline')))
        chart(px.bar(future,x='period_start',y=['prediction','baseline'],barmode='group',title='Illustrative weekly purchase predictions',labels={'period_start':'Week starting','value':'Sample units'}))
        a,b,c=st.columns(3);on=a.number_input('Assumed opening stock',min_value=0,value=20);incoming=b.number_input('Assumed inbound units',min_value=0,value=0);lead=c.selectbox('Lead time (weeks)',[1,2,3,4])
        a,b,c=st.columns(3);safety=a.number_input('Assumed safety stock',min_value=0,value=5);unitcost=b.number_input('Assumed unit cost ($)',min_value=0.,value=2.);demand=c.number_input('Assumed lead-time demand (units)',min_value=0.,value=10.)
        st.caption('Enter a scenario demand assumption independently. Sample forecasts are displayed as references only and are not automatically scaled to a retailer.')
        available=on+incoming;order=max(0,math.ceil(demand+safety-available));short=max(0,math.ceil(demand-available));excess=max(0,available-demand-safety)
        a,b,c=st.columns(3);a.metric('Illustrative order quantity',num(order));b.metric('Illustrative shortage',num(short));c.metric('Excess stock value',money(excess*unitcost))
        st.subheader('Labor and cost assumptions')
        a,b,c=st.columns(3);before=a.number_input('Baseline labor hours',min_value=0.,value=30.);after=b.number_input('Scenario labor hours',min_value=0.,value=20.);rate=c.number_input('Hourly labor cost ($)',min_value=0.,value=40.)
        a,b=st.columns(2);loss=a.number_input('Assumed avoided losses ($)',min_value=0.,value=0.);cost=b.number_input('Assumed operating cost ($)',min_value=0.,value=0.)
        benefit=(before-after)*rate+loss-cost;st.metric('Estimated scenario net benefit',money(benefit));st.caption('All labor and cost inputs must cover the same period. No realized savings are inferred.')
        note=st.text_input('Scenario decision note');status=st.selectbox('Decision',['Review further','Accept illustrative quantity','Defer'])
        if st.button('Save scenario decision'):
            path=log_dir/'scenario_decisions.csv';log_dir.mkdir(parents=True,exist_ok=True)
            pd.DataFrame([dict(decision_id=str(uuid.uuid4()),timestamp_utc=datetime.now(timezone.utc).isoformat(),source='AMAZON_SAMPLE_SCENARIO',product_id=pid,opening_stock=on,inbound=incoming,lead_weeks=lead,safety_stock=safety,assumed_demand=demand,illustrative_order=order,net_benefit=benefit,decision=status,note=note)]).to_csv(path,mode='a',header=not path.exists(),index=False)
            st.success('Scenario saved locally. No purchase order was placed.')
        path=log_dir/'scenario_decisions.csv'
        if path.exists():show_table(pd.read_csv(path).tail(30))
    elif page=='Data Governance':
        a,b,c=st.columns(3);a.metric('Valid purchase records',num(run.usable_rows));b.metric('Excluded source records',num(run.source_rows-run.usable_rows));c.metric('Processing duration',f'{run.elapsed_seconds:.1f} sec')
        t1,t2,t3,t4,t5=st.tabs(['Data Flow & Source Details','Data Validation','Product Master Data','Forecast Eligibility','Monitoring & Limitations'])
        with t1:
            st.subheader('Data Flow (Data Lineage)')
            st.markdown('**Amazon purchase CSV → validation and participant-field removal → product descriptions and daily summaries → separate DuckDB database → daily / weekly LightGBM forecasts → dashboard**')
            show_table(q('SELECT * FROM source_manifest'))
            st.caption('Open e-commerce 1.0 · Harvard Dataverse · DOI: 10.7910/DVN/YGLYDY. No Amazon product is linked to an M5 product.')
        with t2:
            show_table(q('SELECT * FROM quality_checks').rename(columns={'check_name':'Validation check','actual':'Actual result','expected':'Expected result','status':'Status','detail':'Explanation'}))
            st.caption('Missing titles, conflicting labels and digital screening are reported as data quality findings, not fabricated corrections.')
        with t3:
            x=q('SELECT count(*) n,count(product_name) named,count(*) FILTER(WHERE title_variants>1) conflicts,count(*) FILTER(WHERE category_variants>1) category_conflicts FROM product_dimension').iloc[0]
            a,b,c=st.columns(3);a.metric('Named products',num(x.named));b.metric('Names unavailable',num(x.n-x.named));c.metric('Conflicting titles',num(x.conflicts))
            st.caption('The most frequent nonblank source description is selected with a deterministic tie-break. This is not independent product identity verification.')
            term=st.text_input('Search product master by name or code',key='amz_gov_search').strip()
            rows=q("SELECT product_id,product_name,category,purchase_rows,title_variants,category_variants,digital_screen FROM product_dimension WHERE contains(lower(coalesce(product_name,'')),lower(?)) OR contains(lower(product_id),lower(?)) ORDER BY purchase_rows DESC,product_id LIMIT 100",[term,term]);show_table(rows.rename(columns={'product_id':'Product code','product_name':'Product name','category':'Category','purchase_rows':'Purchase records','title_variants':'Title variants','category_variants':'Category variants','digital_screen':'Digital/gift screening flag'}))
            st.caption('Up to 100 matching product records; participant identifiers are never displayed.')
        with t4:
            if has:
                show_table(model_table(q).round(2));show_table(q('SELECT reason,count(*) products FROM forecast_eligibility GROUP BY 1 ORDER BY 2 DESC'));st.caption('Screened candidate cohort only, not all product codes. Eligibility is based on pre-test history. Screening criteria do not guarantee forecasting accuracy.')
            else:st.info('Forecasts not yet trained.')
        with t5:
            st.warning('Research sample; sparse product histories; no actual inventory, order, store or labor records. Zero observed sample purchases are not zero retailer demand. Product model accuracy is limited. Production access controls, availability and recovery objectives have not been validated.')
            for name in ('pipeline.log','forecasting.log'):
                p=log_dir/name
                if p.exists():
                    with st.expander(name):st.code('\n'.join(p.read_text(encoding='utf-8',errors='replace').splitlines()[-25:]))
