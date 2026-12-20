from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'models'
CSV = ROOT / 'sepsis_icu_synthetic.csv'
torch.set_num_threads(3)
SHORT = 'age hr_mean sbp_mean dbp_mean temp_celsius_mean spo2_mean respiratory_rate_mean'.split()
FULL = SHORT + 'wbc lactate_mmol creatinine platelet_count bilirubin_total glucose ph_arterial sodium potassium'.split()
FIELDS = {'Snapshot': FULL, 'Restricted': SHORT}
LABELS = ['Age (years)','Heart rate · mean','Systolic BP · mean','Diastolic BP · mean','Temperature · mean (°C)','SpO₂ · mean (%)','Respiratory rate · mean','WBC','Lactate','Creatinine','Platelets','Total bilirubin','Glucose','Arterial pH','Sodium','Potassium']
# Synthetic input domain, not clinical reference intervals
BOUNDS = dict(zip(FULL,[(18,89),(40,240),(49,209),(30,176),(30,50),(83,100),(8,29),(2,50),(.5,15),(1,10),(20,500),(.1,9),(50,306),(6.99,7.51),(124,153),(2.5,6)]))

def validate(df):
    if not 1 <= len(df) <= 5000 or df.columns.duplicated().any():
        raise ValueError('Provide 1–5000 rows with unique column names.')
    missing = set(FULL)-set(df)
    if missing:
        raise ValueError('Missing columns: '+', '.join(sorted(missing)))
    x = df[FULL].copy()
    for k in FULL:
        v = pd.to_numeric(x[k],errors='coerce')
        bad = (~v.between(*BOUNDS[k])) & (x[k].notna() | (k in SHORT))
        if k=='age':
            bad |= v.mod(1).ne(0)
        if bad.any():
            lo,hi=BOUNDS[k]
            field=LABELS[FULL.index(k)]
            location=f' in row {np.flatnonzero(bad)[0]+1}' if len(df)>1 else ''
            kind='a whole number' if k=='age' else 'a number'
            raise ValueError(f'{field}{location} requires {kind} from {lo} to {hi}.')
        x[k]=v
    return x

class Transformer(nn.Module):
    def __init__(self,n,d,h,l,drop):
        super().__init__()
        self.value=nn.Linear(1,d)
        self.identity=nn.Parameter(torch.randn(1,n,d))
        self.cls=nn.Parameter(torch.randn(1,1,d))
        layer=nn.TransformerEncoderLayer(d,h,2*d,drop,batch_first=True,activation='gelu')
        self.encoder=nn.TransformerEncoder(layer,l)
        self.head=nn.Linear(d,1)

    def forward(self,x):
        z=self.value(x.unsqueeze(-1))+self.identity
        z=torch.cat([self.cls.expand(len(x),-1,-1),z],1)
        return self.head(self.encoder(z)[:,0]).flatten()

def load(name):
    a=torch.load(OUT/(name+'.pt'),map_location='cpu',weights_only=True)
    m=Transformer(len(a['fields']),*a['config'])
    m.load_state_dict(a.pop('weights'))
    return m.eval(),a

def transform(df,a):
    x=df[a['fields']].to_numpy(dtype=float)
    return ((np.where(np.isnan(x),a['median'].numpy(),x)-a['mean'].numpy())/a['scale'].numpy()).astype('float32')

@torch.inference_mode()
def score(m,x):
    return m(torch.as_tensor(x,dtype=torch.float32)).sigmoid().numpy()

def explain(m,a,x):
    import shap
    bg=a['background'].numpy()
    explainer=shap.PermutationExplainer(lambda z:score(m,z),bg,seed=42)
    result=explainer(x,max_evals=12*(2*x.shape[1]+1),silent=True)
    return float(result.base_values[0]),result.values[0]
