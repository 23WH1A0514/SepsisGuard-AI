import csv,io,json,sqlite3
from contextlib import closing,nullcontext
from datetime import datetime,timezone
from guard import *

DB=ROOT/'history.sqlite3'
NOTICE='Academic research prototype • Synthetic data only • Not clinically validated. Do not use for diagnosis or care.'

def upload(content):
    if len(content)>5*1024*1024:
        raise ValueError('File exceeds 5 MB.')
    text=content.decode('utf-8-sig')
    reader=csv.reader(io.StringIO(text),strict=True)
    header=next(reader,[])
    if not header or len(set(header))!=len(header) or set(header)-set(pd.read_csv(CSV,nrows=0).columns):
        raise ValueError('Use the template or original schema with unique headers.')
    if any(len(row)!=len(header) for row in reader):
        raise ValueError('Each row must have the same number of fields.')
    return validate(pd.read_csv(io.StringIO(text),keep_default_na=False,na_values=['']))

def query(statement,params=(),db=DB):
    connection = nullcontext(db) if isinstance(db,sqlite3.Connection) else closing(sqlite3.connect(db,timeout=10))
    with connection as con,con:
        con.execute('CREATE TABLE IF NOT EXISTS predictions (id INTEGER PRIMARY KEY, utc TEXT, record TEXT, model TEXT, version TEXT, score REAL, cutoff REAL, category TEXT, inputs TEXT)')
        if statement.startswith('SELECT'):
            return pd.read_sql_query(statement,con,params=params)
        return con.execute(statement,params).lastrowid

def save(record,name,s,cut,row,db=DB):
    stamp=datetime.now(timezone.utc).isoformat(timespec='seconds')
    version=str((OUT/(name+'.pt')).stat().st_mtime_ns)
    return query('INSERT INTO predictions VALUES(NULL,?,?,?,?,?,?,?,?)',
        (stamp,record,name,version,float(s),float(cut),'High' if s>=cut else 'Low',row[FIELDS[name]].to_json(orient='records')),db)

def baseline():
    result=json.loads((OUT/'baseline.json').read_text())
    (tn,fp),(fn,tp)=result['matrix']
    return dict(accuracy=(tn+tp)/(tn+tp+fp+fn),precision=tp/(tp+fp),recall=tp/(tp+fn),specificity=tn/(tn+fp),F1=2*tp/(2*tp+fp+fn),ROC_AUC=result['ROC_AUC'])

def report(record,name,s,cut,table):
    return f"""<!doctype html><meta charset="utf-8"><title>SepsisGuard AI • {record}</title>
    <style>body{{max-width:760px;margin:30px auto;font:15px Arial;color:#123451}}h1,h2{{color:#08796e}}table{{border-collapse:collapse;width:100%}}td,th{{padding:6px;border:1px solid #d0e0ea;text-align:left}}</style>
    <h1>SepsisGuard AI</h1><p>{NOTICE}</p><h2>{record} · {name}</h2>
    <p>{datetime.now(timezone.utc).isoformat(timespec='seconds')} UTC</p>
    <h2>{'High' if s>=cut else 'Low'} risk · score {s:.4%}</h2>
    <p>Threshold {cut:.6%}. Weighted classifier score, not a calibrated probability or temporal forecast.
    Blank observations use training medians.</p>{table.to_html(index=False,na_rep='Missing',border=0)}"""
