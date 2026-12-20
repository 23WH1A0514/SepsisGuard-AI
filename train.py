import copy,json
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import (roc_auc_score,precision_recall_curve,auc,confusion_matrix,roc_curve,average_precision_score)
from guard import *

def fit(x,y,v,t,cfg):
    torch.manual_seed(42)
    model=Transformer(x.shape[1],*cfg)
    opt=torch.optim.AdamW(model.parameters(),lr=.002)
    loss=nn.BCEWithLogitsLoss(pos_weight=(1-y).sum()/y.sum())
    best=float('inf')
    history=[]
    for epoch in range(24):
        model.train()
        total=0
        for i in torch.randperm(len(y)).split(128):
            opt.zero_grad()
            b=loss(model(x[i]),y[i])
            b.backward()
            opt.step()
            total+=b.item()*len(i)
        model.eval()
        with torch.no_grad():
            val=loss(model(v),t).item()
        history.append([total/len(y),val])
        if val<best-.0001:
            best,at,state=val,epoch,copy.deepcopy(model.state_dict())
        if epoch-at>=4:
            break
    model.load_state_dict(state)
    print(cfg,best,at+1,flush=True)
    return best,model,history,at+1,cfg

def train():
    OUT.mkdir(exist_ok=True)
    raw=pd.read_csv(CSV)
    assert raw.subject_id.is_unique and raw.sepsis_label.isin([0,1]).all()
    data=validate(raw)
    y=raw.sepsis_label.to_numpy(copy=True)
    dev,test=train_test_split(np.arange(len(y)),test_size=.2,stratify=y,random_state=42)
    tr,va=train_test_split(dev,test_size=.1875,stratify=y[dev],random_state=42)
    split=pd.Series('train',index=raw.index)
    split.loc[va]='validation'
    split.loc[test]='test'
    pd.DataFrame({'subject_id':raw.subject_id,'split':split}).to_csv(OUT/'splits.csv',index=False)
    audit={}
    for name,fields in FIELDS.items():
        print(name,flush=True)
        X=data[fields].to_numpy()
        imp=SimpleImputer(strategy='median').fit(X[tr])
        sc=StandardScaler().fit(imp.transform(X[tr]))
        x=torch.Tensor(sc.transform(imp.transform(X)))
        target=torch.Tensor(y)
        trials=[fit(x[tr],target[tr],x[va],target[va],cfg) for cfg in [(16,2,1,.1),(24,4,2,.15)]]
        _,m,h,epoch,cfg=min(trials,key=lambda a:a[0])
        p,r,b=precision_recall_curve(y[va],score(m,x[va]))
        threshold=float(b[np.argmax((2*p*r/(p+r+1e-12))[:-1])])
        path=OUT/(name+'.pt')
        torch.save(dict(weights=m.state_dict(),config=cfg,fields=fields,median=torch.tensor(imp.statistics_),mean=torch.tensor(sc.mean_),scale=torch.tensor(sc.scale_),background=x[tr[:16]],threshold=threshold),path)
        loaded,a=load(name)
        s=score(loaded,transform(data.iloc[test],a))
        np.testing.assert_allclose(s,score(m,x[test]),atol=1e-6)
        z=y[test]
        tn,fp,fn,tp=confusion_matrix(z,s>=threshold).ravel().tolist()
        p,r,_=precision_recall_curve(z,s)
        f,t,_=roc_curve(z,s)
        metrics=dict(accuracy=(tp+tn)/len(z),precision=tp/max(1,tp+fp),recall=tp/(tp+fn),specificity=tn/(tn+fp),F1=2*tp/(2*tp+fp+fn),ROC_AUC=float(roc_auc_score(z,s)),PR_AUC=float(auc(r,p)),AP=float(average_precision_score(z,s)))
        print(metrics,threshold,tn,fp,fn,tp,flush=True)
        audit[name]=dict(metrics=metrics,threshold=threshold,matrix=[[tn,fp],[fn,tp]],history=h,epoch=epoch,config=cfg,trials=[(a[4],a[0]) for a in trials],roc=[f.tolist(),t.tolist()],pr=[r.tolist(),p.tolist()])
    (OUT/'results.json').write_text(json.dumps(audit))

if __name__=='__main__':
    train()
