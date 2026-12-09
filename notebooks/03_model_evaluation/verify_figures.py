from pathlib import Path
import json,joblib,numpy as np,pandas as pd
from scipy.sparse import load_npz
from sklearn.metrics import confusion_matrix,classification_report
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
e=Path('evidence')
w=Path('../02_text_representation/evidence')
m=json.loads((e/'metrics.json').read_text())
df=pd.read_csv(e/'test_predictions.csv')
lab=pd.read_csv(w/'label_mapping.csv')['product'].tolist()
ids=set()
for s in ['train','validation','test']:
 t=pd.read_csv(w/s/'manifest.csv')
 assert t.complaint_id.is_unique and ids.isdisjoint(t.complaint_id)
 ids.update(t.complaint_id)
 assert (t.label_id==np.load(w/s/'y.npy')).all()
 print(s,t.label_id.value_counts().sort_index().tolist())
assert (df.complaint_id==t.complaint_id).all() and (df.true_label==t.label_id).all()
model=joblib.load(e/'selected_model.joblib')
print(model)
p=model.predict(load_npz(w/'test/tfidf.npz'))
assert (p==df.predicted_label).all()
cm=confusion_matrix(t.label_id,p)
assert np.array_equal(cm,np.loadtxt(e/'confusion.csv',delimiter=','))
assert classification_report(t.label_id,p,target_names=lab,output_dict=True)==m['report']
v=pd.read_csv(e/'validation.csv')
assert np.isclose(v.macro_f1.max(),m['selected']['macro_f1'])
print('verified',cm.trace(),m['report']['macro avg'])
def bars(name,labels,values,fmt,xlim,height):
 fig,ax=plt.subplots(figsize=(8,height))
 b=ax.barh(labels,values,height=.57,color=['#007A78' if x==max(values) else '#365D80' for x in values])
 ax.invert_yaxis()
 ax.set_xlim(0,xlim)
 ax.bar_label(b,fmt=fmt,padding=5,fontsize=10)
 ax.tick_params(length=0,pad=6,labelsize=10,colors='#183044')
 ax.spines[:].set_visible(False)
 ax.set_axisbelow(True)
 ax.grid(axis='x',color='#dfe7ea')
 fig.tight_layout(pad=.35)
 fig.savefig(e/name,dpi=220)
 plt.close(fig)
bars('validation.png',['TF-IDF logistic','TF-IDF SVM','Count Naive Bayes','BERT-Tiny logistic','Majority'],v.iloc[[4,5,1,8,0]].macro_f1.to_list(),'%.4f',.9,2.45)
bars('recall.png',['Checking / savings','Credit / prepaid card','Credit reporting','Debt collection','Money transfers','Mortgage','Payday / title / personal','Student loan','Vehicle loan / lease'],100*cm.diagonal()/cm.sum(axis=1),'%.1f%%',111,3.7)
