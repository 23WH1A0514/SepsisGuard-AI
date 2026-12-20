import os
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from records import *

st.set_page_config(page_title='SepsisGuard AI',page_icon='🛡️',layout='wide')
st.markdown("""<style>
.block-container{max-width:1390px;padding-top:3rem}
h1,h2,h3{letter-spacing:-.035em}
[data-testid="stMetric"]{background:white;border:1px solid #dbe7ed;border-radius:15px;padding:14px}
.hero{background:linear-gradient(115deg,#0c2947,#086f72);color:white;padding:clamp(20px,4vw,52px);border-radius:22px;margin:8px 0 22px}
.hero h1{color:white;font-size:clamp(30px,4vw,54px);line-height:1.1;margin:12px 0}
.hero p{max-width:600px;color:#dbf7f6;font-size:17px}
.kicker{font-size:12px;letter-spacing:2px;font-weight:700;color:#82e5d7}
[data-testid="stSidebar"] .stRadio label{padding:5px 0}
</style>""",unsafe_allow_html=True)
teal,navy,red='#008479','#173d60','#c1444a'
pages=['Home','Overview dashboard','Patient records','New patient prediction','Sepsis risk assessment','SHAP explainability','Model performance','Early detection research','Prediction history','About project']
s=st.session_state
local_history=os.environ.get('SEPSISGUARD_LOCAL_HISTORY')=='1'
if not local_history and 'session_db' not in s:
    s.session_db=sqlite3.connect(':memory:',check_same_thread=False)
history_db=DB if local_history else s.session_db

@st.cache_data
def dataset():
    return pd.read_csv(CSV)

@st.cache_resource
def bundle(name,version):
    return load(name)

@st.cache_data(show_spinner=False,max_entries=100)
def contributions(name,version,x):
    m,a=bundle(name,version)
    return explain(m,a,x)

def go_to(i):
    s.page=pages[i]

def choose(row,record):
    s.row=row[FULL].reset_index(drop=True)
    s.record=record
    go_to(4)

def reopen(saved):
    # Earlier restricted entries only stored the seven evaluated fields.
    s.mode=saved['model']
    s.custom=False
    choose(pd.DataFrame(json.loads(saved['inputs'])).reindex(columns=FULL),saved['record'])

def link(label,i,icon):
    st.button(label,on_click=go_to,args=(i,),icon=f':material/{icon}:',width='stretch',key=label)

def cards(pairs):
    for col,(key,value) in zip(st.columns(len(pairs)),pairs):
        col.metric(key,value)

def chart(fig,height=320):
    kind=fig.data[0].type
    margins=dict(l=22,r=22,t=30,b=20)
    if kind not in ('indicator','pie'):
        margins.update(l=70,b=60)
        fig.update_xaxes(automargin=True,title_standoff=10)
        fig.update_yaxes(automargin=True,title_standoff=10)
        if kind=='bar' and fig.data[0].orientation=='h':
            margins['l']=155
        if kind=='heatmap':
            margins['l']=88
            fig.update_layout(coloraxis_showscale=False)
    fig.update_layout(height=height,margin=margins,legend=dict(orientation='h',y=1.02,yanchor='bottom',title_text=''),paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(0,0,0,0)',font_color=navy)
    st.plotly_chart(fig,width='stretch',theme=None)

def frame(table):
    st.dataframe(table,hide_index=True,width='stretch')

def csv_button(label,table,path):
    st.download_button(label,table.to_csv(index=False).encode('utf-8-sig'),path,'text/csv',icon=':material/download:')

try:
    data=dataset()
    results=json.loads((OUT/'results.json').read_text())
    original=baseline()
except (OSError,ValueError,AttributeError) as e:
    st.error(f'Cannot load project files. Check README and training outputs. {e}')
    st.stop()
if 'row' not in s:
    s.row=data.loc[[0],FULL]
    s.record='Synthetic '+str(data.subject_id.iat[0])
if 'next_page' in s:
    go_to(s.pop('next_page'))
with st.sidebar:
    st.title(':material/shield_with_heart: SepsisGuard AI')
    st.caption('ICU RESEARCH   /   SYNTHETIC COHORT')
    page=st.radio('Navigate',pages,key='page',label_visibility='collapsed')
    st.divider()
    st.caption('CURRENT RECORD')
    st.write(s.record)
    name=st.selectbox('Feature set',list(FIELDS),key='mode')
    version=(OUT/(name+'.pt')).stat().st_mtime_ns if (OUT/(name+'.pt')).exists() else 0
    try:
        model,a=bundle(name,version)
    except (OSError,RuntimeError,ValueError) as e:
        st.error(f'Model unavailable. Run train.py. {e}')
        st.stop()
    default=a['threshold']
    st.caption(f'Validation threshold · {default:.6f}')
    custom=st.toggle('Override threshold',key='custom')
    cut=st.slider('Score cutoff',0.,1.,.5,.001,format='%.3f',key='cut') if custom else default
    st.caption(('Local history' if local_history else 'Session-only history')+'  •  CPU inference')
i=pages.index(page)
st.caption('SEPSISGUARD AI   /   '+page.upper())
st.info(NOTICE,icon=':material/science:')
if i:
    st.title(page)
if i in (4,5,7):
    st.caption(f'{s.record}   /   {name}   /   {len(a["fields"])} inputs')
    x=transform(s.row,a)
    risk=float(score(model,x)[0])
    high=risk>=cut
    fields=a['fields']
    obs=s.row[fields].iloc[0].to_numpy(dtype=float)
    table=pd.DataFrame({'Parameter':fields,'Observed':obs,'Model input':np.where(np.isnan(obs),a['median'].numpy(),obs),'Imputed':np.isnan(obs)})
    st.caption('Scores are weighted model outputs, not calibrated probabilities. No forecast horizon is available.')
if i==0:
    st.markdown("""<div class="hero"><div class="kicker">ATTENTION-BASED TRANSFORMER &nbsp; / &nbsp; ICU</div>
    <h1>Explore sepsis risk<br>one record at a time.</h1><p>Run a synthetic assessment, inspect the features behind its score and compare two Transformer models on the same test cohort.</p>
    <svg viewBox="0 0 600 48" width="100%" height="48" aria-hidden="true"><path d="M0 26H128l10 -9 10 9h25l10 16 14 -40 13 33 8 -9h55q15 -22 30 0h297" fill="none" stroke="#66dacc" stroke-width="2"/></svg></div>""",unsafe_allow_html=True)
    cards([('Synthetic records',f'{len(data):,}'),('Positive labels',f'{data.sepsis_label.mean():.0%}'),('Test records',sum(sum(r) for r in results['Snapshot']['matrix'])),('Feature sets',len(results))])
    st.subheader('Start an assessment')
    for col,(title,desc,idx,icon) in zip(st.columns(3),[('Browse records','Search the supplied cohort by synthetic ID.',2,'groups'),('Enter measurements','Use a form or upload a synthetic CSV.',3,'edit_note'),('Review results','Inspect test errors and learning curves.',6,'monitoring')]):
        with col.container(border=True):
            st.subheader(f':material/{icon}:')
            st.write(desc)
            link(title,idx,icon)
elif i==1:
    counts=data.sepsis_label.value_counts()
    cards([('Records',len(data)),('Positive',int(counts[1])),('Negative',int(counts[0])),('Empty cells',int(data.isna().sum().sum()))])
    left,right=st.columns([2,3])
    with left:
        st.subheader('Class balance')
        chart(go.Figure(go.Pie(values=[counts[0],counts[1]],labels=['Negative','Positive'],hole=.66,marker_colors=[teal,red])))
    with right:
        k=st.selectbox('Explore a variable',FULL)
        chart(px.histogram(data,x=k,color=data.sepsis_label.map({0:'Negative',1:'Positive'}),barmode='overlay',color_discrete_map={'Negative':teal,'Positive':red}))
    st.subheader('Missing values by field')
    null=data.isna().sum()
    chart(px.bar(x=null[null>0].index,y=null[null>0],labels={'x':'','y':'Blank cells'},color_discrete_sequence=[navy]))
    st.caption('All 77 source fields included in the audit. Training medians fill missing selected labs.')
elif i==2:
    q=st.text_input('Find a synthetic ID',placeholder='Enter all or part of the number').strip()
    subset=data[data.subject_id.astype(str).str.contains(q,regex=False)]
    st.caption(f'{len(subset):,} matching record'+('s' if len(subset)!=1 else ''))
    if len(subset):
        selected=st.selectbox('Record ID',subset.subject_id.to_list())
        row=subset[subset.subject_id==selected]
        st.button('Assess selected record',type='primary',on_click=choose,args=(row,f'Synthetic {selected}'))
        frame(subset[['subject_id']+FULL+['sepsis_label']])
        with st.expander('All original fields for selected record'):
            frame(row.T.reset_index().set_axis(['Field','Value'],axis=1).astype(str))
    else:
        st.warning('No matching synthetic ID. Clear the search to see all records.')
elif i==3:
    st.write('Use fictional measurements only. Ranges follow the synthetic dataset in its original units. Enter all seven core fields. Blank labs use training medians.')
    manual,filetab=st.tabs(['Manual entry','CSV upload'])
    with manual:
        if name=='Restricted':
            st.caption('Restricted uses only age and vital signs. Optional labs apply when you switch to Snapshot.')
        with st.form('manual'):
            inputs={}
            for start,end,title in [(0,7,'Age & vital signs'),(7,16,'Optional laboratory measurements')]:
                st.subheader(title)
                cols=st.columns(3)
                for j in range(start,end):
                    k=FULL[j]
                    lo,hi=BOUNDS[k]
                    inputs[k]=cols[(j-start)%3].number_input(LABELS[j],value=None,step=1 if j==0 else .001,placeholder=f'{lo} – {hi}',key='in_'+k)
            submit=st.form_submit_button('Run assessment',type='primary')
        if submit:
            try:
                s.row=validate(pd.DataFrame([inputs]))
                s.record='Manual synthetic'
                s.destination=4
            except ValueError as e:
                st.error(str(e))
    with filetab:
        csv_button('Download example CSV',data[FULL].head(3),'example.csv')
        st.caption('Use the template headers or original CSV. Extra original fields are ignored. Limit 5 MB and 5,000 rows.')
        up=st.file_uploader('Synthetic CSV only',type='csv',max_upload_size=5)
        if up:
            try:
                rows=upload(up.getvalue())
                frame(rows)
                idx=st.selectbox('Row number',range(1,len(rows)+1))
                st.button('Assess uploaded row',on_click=choose,args=(rows.iloc[[idx-1]],f'Upload row {idx}'))
            except (ValueError,csv.Error,OverflowError) as e:
                st.error(str(e))
    if 'destination' in s:
        s.next_page=s.pop('destination')
        st.rerun()
elif i==4:
    l,r=st.columns([1.2,1])
    with l:
        fig=go.Figure(go.Indicator(mode='gauge+number',value=risk*100,number={'suffix':'%','valueformat':'.3f'},gauge={'axis':{'range':[0,100]},'bar':{'color':red if high else teal},'steps':[{'range':[0,cut*100],'color':'#cceee8'},{'range':[cut*100,100],'color':'#f7d9d9'}],'threshold':{'value':cut*100,'line':{'width':4,'color':navy}}}))
        chart(fig,300)
    with r:
        (st.error if high else st.success)(('High' if high else 'Low')+' risk · research classification')
        st.write(f'Score **{risk:.8f}** · threshold **{cut:.8f}**')
        st.caption('High when score ≥ threshold. Change the cutoff in the sidebar.')
        if st.button('Save to history',icon=':material/bookmark:',type='primary'):
            try:
                entry_id=save(s.record,name,risk,cut,s.row,history_db)
                st.success(f'Saved entry #{entry_id} '+('locally.' if local_history else 'for this session only.'))
            except sqlite3.Error as e:
                st.error(str(e))
        link('Explain this score',5,'analytics')
        st.download_button('Download patient report',report(s.record,name,risk,cut,table),'assessment.html','text/html')
    st.subheader('Evaluated parameters')
    frame(table)
    link('Change patient',2,'person_search')
elif i==5:
    with st.spinner('Computing permutation SHAP against training examples…'):
        base,values=contributions(name,version,x)
    cards([('Background mean',f'{base:.4%}'),('Net contribution',f'{sum(values)*100:+.3f} pp'),('Model score',f'{risk:.4%}')])
    table['SHAP (pp)']=values*100
    table=table.iloc[np.argsort(-abs(values))]
    top=table.head(10).iloc[::-1]
    st.subheader(f'Top {len(top)} contributions')
    chart(go.Figure(go.Bar(y=top.Parameter,x=top['SHAP (pp)'],orientation='h',marker_color=[red if v>0 else teal for v in top['SHAP (pp)']])).update_xaxes(title='Change in score (percentage points)'),390)
    st.caption('Red raises the score. Teal lowers it. Estimated from 12 permutations and 16 training records. Contributions describe model behavior, not causes.')
    frame(table)
    csv_button('Export contributions',table,'explanation.csv')
elif i==6:
    res=results[name]
    st.subheader(name+' · held-out test set')
    st.warning('Synthetic shortcut risk: lactate alone reached approximately 0.998 ROC-AUC on training rows. Label generation and measurement times are unknown.')
    st.caption('Fixed validation cutoff. Sidebar overrides only affect individual assessments.')
    metrics=res['metrics']
    cards([(k,f'{metrics[k]:.2%}') for k in ['accuracy','precision','recall','F1']])
    cards([(k,f'{metrics[k]:.6f}') for k in ['specificity','ROC_AUC','PR_AUC','AP']])
    l,r=st.columns(2)
    with l:
        st.subheader('Confusion matrix')
        chart(px.imshow(res['matrix'],x=['Predicted −','Predicted +'],y=['Actual −','Actual +'],text_auto=True,color_continuous_scale='Teal',aspect='auto'))
    with r:
        st.subheader('Weighted loss')
        history=pd.DataFrame(res['history'],columns=['Training','Validation'])
        history.index+=1
        chart(px.line(history,labels={'index':'Epoch','value':'Loss'},color_discrete_sequence=[teal,navy]).add_vline(x=res['epoch'],line_dash='dot'))
    for col,key,title,xlabel,ylabel in zip(st.columns(2),['roc','pr'],['ROC curve','Precision–recall'],['False positive rate','Recall'],['True positive rate','Precision']):
        with col:
            st.subheader(title)
            xx,yy=res[key]
            chart(px.line(x=xx,y=yy,labels={'x':xlabel,'y':ylabel},color_discrete_sequence=[teal]))
    st.subheader('Original vs. revised models')
    compare=pd.DataFrame([dict(Model='Original',cutoff=.5,**original)]+[dict(Model=k,cutoff=v['threshold'],**v['metrics']) for k,v in results.items()])
    st.dataframe(compare,hide_index=True,width='stretch',column_config={k:st.column_config.NumberColumn(format='%.6f') for k in compare if k!='Model'})
    st.caption('Original log used preprocessing before splitting and 71 inputs. Its PR curve was not saved. Comparisons are descriptive. PR-AUC uses trapezoidal integration. AP is average precision.')
    csv_button('Export metrics',compare,'comparison.csv')
    st.download_button('Export curves and training results',json.dumps(results),'evaluation.json','application/json')
elif i==7:
    st.warning('Temporal prediction unavailable · No timestamped measurement sequence or sepsis onset labels.')
    st.subheader('Restricted-feature experiment')
    st.write('Compare the same record with and without nine laboratory fields. Both models use summary values from unknown observation windows. Neither measures the first 20% of a stay.')
    summary=[]
    for k in FIELDS:
        m,b=bundle(k,(OUT/(k+'.pt')).stat().st_mtime_ns)
        v=float(score(m,transform(s.row,b))[0])
        summary.append({'Model':k,'Inputs':len(FIELDS[k]),'Score':v,'Validation cutoff':b['threshold'],'Risk':'High' if v>=b['threshold'] else 'Low'})
    frame(pd.DataFrame(summary))
    st.caption('Each model uses its own validation cutoff here, regardless of sidebar override.')
    st.write('Restricted inputs: '+', '.join(SHORT))
    st.write('A genuine forecast requires dated observations, a known prediction time and a later onset label. Final stay duration is unknown during a live stay.')
    link('Assess current feature set',4,'monitor_heart')
elif i==8:
    st.caption('Times are UTC. '+('Stored locally in SQLite.' if local_history else 'Only this session can see these entries. Export before refreshing or closing the tab.'))
    try:
        history=query('SELECT * FROM predictions ORDER BY id DESC',(),history_db)
        if history.empty:
            st.info('No entries saved yet. Open an assessment and choose Save to history.')
            link('Open assessment',4,'monitor_heart')
        else:
            frame(history.drop(columns=['inputs','version']))
            csv_button('Export prediction history',history,'history.csv')
            entry=st.selectbox('View saved inputs for entry',history.id.tolist())
            saved=history.loc[history.id==entry].iloc[0].to_dict()
            frame(pd.DataFrame(json.loads(saved['inputs'])).T.reset_index().set_axis(['Field','Observed'],axis=1))
            st.caption('Reassess the saved inputs with the current model and its validation cutoff. The original entry stays unchanged.')
            st.button('Open assessment',on_click=reopen,args=(saved,),icon=':material/monitor_heart:')
    except sqlite3.Error as e:
        st.error(str(e))
else:
    st.subheader('Early Sepsis Risk Assessment for ICU Patients Using Attention Based Transformer')
    st.write('B.Tech major project · SepsisGuard AI')
    st.markdown((ROOT/'README.md').read_text(encoding='utf8'))
