import os, sys, json, warnings
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
HERE=os.path.dirname(os.path.abspath(__file__)); SUB=os.path.dirname(HERE); KIT=SUB if os.path.isdir(os.path.join(SUB,'data')) else os.path.dirname(SUB)  # top-level or sub-folder layout
sys.path.insert(0,SUB)
import features as F
params=json.load(open(os.path.join(SUB,'model_params.json'))); cal=params['calendar']
lab=pd.read_csv(os.path.join(KIT,'data','train_labels.csv'))
emb=lab.rename(columns={'up_move_pct':'up','down_move_pct':'dn'})[['date','name','up','dn']]
info=F.load_info(os.path.join(KIT,'data','historical_info'),99999999)
hist=F.label_history(info,cal,emb.values.tolist(),99999999)
panel=F.build_panel(info,hist,cal).merge(lab[['date','name','moved','max_move_pct']],on=['date','name'],how='left')
panel['y']=panel.moved.astype(float)
masked=set(int(x) for x in open(os.path.join(KIT,'evaluator','data','masked_train_dates.txt')).read().split())
