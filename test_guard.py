from records import *
from streamlit.testing.v1 import AppTest
from tempfile import TemporaryDirectory
from sklearn.metrics import confusion_matrix

def check():
    raw=pd.read_csv(CSV)
    data=validate(raw)
    assert len(upload(data.head().to_csv(index=False).encode()))==5
    for content in [b'bad',b'age,age\n1,2',data.head().assign(age=-2).to_csv(index=False).encode(),data.head().assign(glucose='abc').to_csv(index=False).encode()]:
        try:
            upload(content)
            raise AssertionError('Invalid CSV accepted')
        except ValueError:
            pass
    splits=pd.read_csv(OUT/'splits.csv')
    assert splits.subject_id.is_unique and splits.subject_id.equals(raw.subject_id)
    results=json.loads((OUT/'results.json').read_text())
    for name in FIELDS:
        model,a=load(name)
        x=transform(data,a)
        idx=splits.split=='test'
        probs=score(model,x[idx.to_numpy()])
        assert confusion_matrix(raw.sepsis_label[idx],probs>=a['threshold']).tolist()==results[name]['matrix']
        assert np.allclose(data.loc[splits.split=='train',FIELDS[name]].median(),a['median'].numpy())
        base,values=explain(model,a,x[:1])
        assert abs(base+sum(values)-score(model,x[:1])[0])<1e-5
        print(name,'SHAP',base,sum(values),flush=True)
    with TemporaryDirectory(dir=ROOT) as tmp:
        db=Path(tmp)/'test.sqlite'
        save('Synthetic',name,probs[0],a['threshold'],data.head(1),db)
        assert len(query('SELECT * FROM predictions',db=db))==1
    app=AppTest.from_file(str(ROOT/'app.py'),default_timeout=180)
    def run():
        app.run()
        assert not app.exception,app.exception
    def button(text):
        next(b for b in app.button if b.label==text).click()
        run()
    run()
    choices=app.radio[0].options
    for page in choices:
        app.radio[0].set_value(page)
        run()
        print(page,'OK',flush=True)
    app.radio[0].set_value(choices[2])
    run()
    app.text_input[0].set_value('37464')
    run()
    button('Assess selected record')
    assert app.radio[0].value==choices[4]
    app.toggle[0].set_value(True)
    run()
    app.slider[0].set_value(.1)
    run()
    app.selectbox(key='mode').select('Restricted')
    run()
    button('Explain this score')
    app.radio[0].set_value(choices[3])
    run()
    button('Run assessment')
    assert app.error
    for k in SHORT:
        app.number_input(key='in_'+k).set_value(data[k].iat[0].item())
    button('Run assessment')
    assert app.radio[0].value==choices[4] and app.session_state['record']=='Manual synthetic'
    from unittest.mock import patch
    import records
    with TemporaryDirectory(dir=ROOT) as tmp:
        db=Path(tmp)/'history.sqlite3'
        original_query=records.query
        with patch.object(records,'query',lambda sql,params=(),*args: original_query(sql,params,db)):
            button('Save to history')
            app.radio[0].set_value(choices[8])
            run()
            assert len(app.dataframe)==2 and len(app.dataframe[0].value)==1
            assert app.dataframe[0].value.iloc[0]['record']=='Manual synthetic'
    assert 'Synthetic' in report('Synthetic',name,.5,.4,data.head(1))
    print('ALL CHECKS PASSED')
if __name__=='__main__':
    check()
