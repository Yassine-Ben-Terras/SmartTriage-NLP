"""Reconcile the original archive, held-out feature pipeline and live Flask server."""
import csv, json, hashlib, random, sys, time, platform
from pathlib import Path
from urllib.request import Request, urlopen, ProxyHandler, build_opener
from importlib.metadata import version
import numpy as np
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from pipeline import Router, normalized_tokens, clean_text
from corpus import SOURCE_NAME, source_sha256
n=root/'notebooks'
a=n/'01_corpus_preparation/evidence'
b=n/'02_text_representation/evidence'
c=n/'03_model_evaluation/evidence'
out=n/'04_application_validation'
source=Path(sys.argv[1]) if len(sys.argv)>1 else root/'data'/SOURCE_NAME
csv.field_size_limit(10000000)
def read(file):
    with file.open(encoding='utf-8-sig',newline='') as f:
        yield from csv.DictReader(f)
summary=json.loads((a/'corpus_summary.json').read_text())
digest=source_sha256(source)
assert digest==summary['source_sha256']
cfg=json.loads((root/'bundle/classifier.json').read_text())
for name,h in cfg['upstream_sha256'].items():
    assert source_sha256((c if name.startswith('selected') else b/'artifacts')/name)==h
splits={}
for s in ['train','validation','test']:
    for r in read(b/s/'manifest.csv'):
        k=r['complaint_id']
        assert k not in splits
        splits[k]=(s,r['product'],int(r['label_id']))
assert len(splits)==100000
expected={r['complaint_id']:int(r['predicted_label']) for r in read(c/'test_predictions.csv') if int(r['true_label'])==splits[r['complaint_id']][2]}
assert len(expected)==15000
raw={}
seen=set()
with source.open(encoding='utf-8-sig',newline='') as f:
    rd=csv.reader(f)
    header=next(rd)
    i,j,l=map(header.index,['Complaint ID','Product','Consumer complaint narrative'])
    for count,r in enumerate(rd,1):
        k=r[i]
        if k in splits:
            assert r[j]==splits[k][1] and r[l].strip()
            seen.add(k)
            if k in expected: raw[k]=r[l]
assert seen==set(splits) and count==summary['rows']
print('Archive, IDs and labels verified',count,len(seen),flush=True)
router=Router()
correct=0
over=0
for pos,r in enumerate(read(b/'test/texts.csv'),1):
    k=r['complaint_id']
    clean=clean_text(raw[k])
    assert clean==r['clean_text'],k
    words=list(normalized_tokens(router.nlp.make_doc(clean),router.stop))
    assert ' '.join(words)==r['normalized_text'],k
    pred=router.classify(words)[0]
    assert pred==expected[k],k
    correct+=int(pred==splits[k][2])
    over+=len(raw[k])>50000
    if pos%3000==0: print(pos,flush=True)
assert pos==len(raw)==15000
rng=random.Random(42)
keys=[]
for label in range(9):
    keys.extend(rng.sample(sorted(k for k in raw if splits[k][2]==label and len(raw[k])<=50000),10))
rng.shuffle(keys)
opener=build_opener(ProxyHandler({}))
def post(k):
    body=json.dumps({'text':raw[k]},ensure_ascii=False).encode()
    req=Request('http://127.0.0.1:8766/predict',body,{'Content-Type':'application/json'})
    start=time.perf_counter()
    with opener.open(req,timeout=60) as res:
        data=json.load(res)
    elapsed=(time.perf_counter()-start)*1000
    assert res.status==200 and data['label_id']==expected[k] and data['product']==router.labels[expected[k]]
    assert data['clean_text']==clean_text(raw[k]) and 0<=data['model_score']<=1
    assert all(data['clean_text'][e['start']:e['end']]==e['text'] for e in data['entities'])
    return elapsed
assert over==0
long_keys=[k for k in raw if len(raw[k])>20000]
for k in long_keys: post(k)
post(keys[0])
ms=[post(k) for k in keys]
result=dict(source=source.name,sha256=digest,rows=count,matched_ids=len(seen),verified_exports=cfg['upstream_sha256'],raw_matches=pos,correct=correct,above_limit=over,long_checked=len(long_keys),max_chars=max(map(len,raw.values())),http_matches=len(ms),ms=ms,mean=np.mean(ms),median=np.median(ms),p95=np.percentile(ms,95),maximum=max(ms),python=platform.python_version(),os=platform.system(),versions={k:version(k) for k in ['flask','spacy','numpy']})
(out/'deployment_audit.json').write_text(json.dumps(result,indent=2))
(out/'benchmark.json').write_text(json.dumps(dict(requests=len(ms),transport='HTTP loopback',median_ms=result['median'],mean_ms=result['mean'],p95_ms=result['p95'],max_ms=result['maximum']),indent=2))
print({k:v for k,v in result.items() if k!='ms'})
