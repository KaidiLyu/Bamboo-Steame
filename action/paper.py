"""Equation (3) reference control. Reuse the project's original calibration class.
One original feature corresponds to one spatiotemporal block. No temporal ranking.
"""
from pathlib import Path
import sys,json,argparse
import numpy as np
import torch
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'src' if (HERE/'src').exists() else HERE.parent/'src'))
from conformal_explainer.core import ConformalImageExplainer
from prepare import dump,sha,WEIGHT_SHA
from video import predict,decode,normalize,pretrained,attribute
from experiment import rows_at,index_files
from core import wilson

def original():
    return ConformalImageExplainer(method='pixelwise',alpha=.05,quantile_mode='paper',
                                   percentiles=tuple(range(99,0,-1)),min_component_size=0,smooth_sigma=0)

def phi(w):
    return np.asarray(w,dtype=np.float64).reshape(1,56,7)

def score_clip(w,y,predict_batch,batch=1):
    # A single channel of ones makes a pure indicator grid. Decode it into a
    # mask over the real clip in the callback. Collect equal masks only once.
    requests=[]
    def collect(x):
        requests.append(x[0,0].astype(bool).reshape(8,7,7))
        return np.array([y])
    def fit(fn):
        return original().fit(np.ones((1,1,56,7)),phi(w),fn,original_predictions=np.array([y]))
    fit(collect)
    unique,idx=np.unique(np.array(requests),axis=0,return_inverse=True)
    labels=np.array(predict_batch(unique))
    if labels.shape!=(len(unique),): raise ValueError('Missing outputs')
    lookup={m.tobytes():int(v) for m,v in zip(unique,labels)}
    def replay(x):
        return np.array([lookup[x[0,0].astype(bool).tobytes()]])
    return float(fit(replay).per_image_scores[0]),len(unique)

def fit_scores(scores):
    explainer=original()
    explainer.set_calibration_scores(scores)
    return explainer

def mask(explainer,w):
    return explainer.masks(phi(w)).reshape(8,7,7)

def encode(s): return '-inf' if np.isneginf(s) else float(s)

def diagnostic(out):
    from diagnostic import Direction,sequence
    out.mkdir(exist_ok=True,parents=True)
    model=Direction().eval()
    sc=[];counts=[];test=[]
    # Disjoint deterministic fixtures. No use of test outputs to choose a cutoff.
    for i in range(36):
        x=normalize(sequence(100+i)[np.linspace(0,23,16).round().astype(int),:,16:-16])
        y,w,_=attribute(model,x)
        if i<24:
            v,n=score_clip(w,y,lambda m:predict(model,x,m,4))
            # Independently reproduce equation 3 on the 99 quantile candidates.
            cuts=np.percentile(w.astype(float),np.arange(99,0,-1))
            pred=predict(model,x,w[None]>=cuts[:,None,None,None],4)
            truth=max([c for c,p in zip(cuts,pred) if p==y],default=-np.inf)
            if v!=truth: raise AssertionError((v,truth))
            sc.append(v);counts.append(n)
            if i==23: exp=fit_scores(sc)
        else:
            selected=mask(exp,w)
            assert np.array_equal(selected,w.astype(float)>=exp.calibration_.threshold)
            test.append(dict(id=i+100,volume=float(selected.mean()),hit=predict(model,x,selected[None])[0]==y))
    result=dict(kind='synthetic shape fixtures, directional rule only; no VideoMAE accuracy estimates',
                cal_n=len(sc),test_n=len(test),reference_scores_checked=len(sc),threshold=encode(exp.calibration_.threshold),
                cal_scores=[encode(v) for v in sc],distinct_queries=counts,test=test)
    dump(out/'paper_check.json',result)
    print(len(sc),'independent brute-force checks passed;',len(test),'held-out masks checked')

def recorded(a):
    base=a.out
    net=pretrained(a.weights,a.device)
    dest=base/'paper'
    for stage in ('cal','test'):
        lock=json.loads((base/stage/'lock.json').read_text())
        protocol=lock['protocol']
        if protocol['weights']!=WEIGHT_SHA or protocol['device']!=a.device or protocol['split']!=sha(a.split/'split.csv'):
            raise ValueError('Incompatible runs')
        if stage=='cal':
            ref=protocol
        elif protocol!=ref: raise ValueError('Calibration/test mismatch')
        rows=rows_at(a.split,stage)
        files=index_files(a.videos,rows)
        if len(files)!=len(rows): raise ValueError('Missing videos')
        done=[]
        if stage=='test': exp=fit_scores(scores)
        for row in rows:
            uid=row['id']
            old=json.loads((base/stage/(uid+'.json')).read_text())
            if sha(files[uid])!=old['input_sha256']: raise ValueError('Input changed')
            w=np.load(base/stage/(uid+'.npz'))['weights']
            x=normalize(decode(files[uid])).to(a.device)
            y=old['y']
            fn=lambda m:predict(net,x,m,a.batch)
            entry=dict(id=uid,y=y)
            if stage=='cal':
                v,n=score_clip(w,y,fn,a.batch)
                entry.update(score=encode(v),queries=n)
            else:
                m=mask(exp,w)
                entry.update(hit=fn(m[None])[0]==y,volume=float(m.mean()),full=bool(m.all()))
                np.savez_compressed(dest/('mask_'+uid+'.npz'),mask=m)
            dump(dest/stage/(uid+'.json'),entry)
            done.append(entry)
            print(stage,uid,flush=True)
        if stage=='cal':
            scores=[float(r['score']) for r in done]
            dump(dest/'calibration.json',dict(scores=[encode(v) for v in scores],threshold=encode(fit_scores(scores).calibration_.threshold)))
        else:
            hits=sum(r['hit'] for r in done)
            dump(dest/'summary.json',dict(n=len(done),hit=hits/len(done),wilson=wilson(hits,len(done)),
                volume=float(np.mean([r['volume'] for r in done])),full=float(np.mean([r['full'] for r in done]))))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--diagnostic',action='store_true')
    for arg,default in [('split','official'),('videos','videos'),('weights','pytorch_model.bin'),('out','runs')]:
        p.add_argument('--'+arg,type=Path,default=Path(default))
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--batch',type=int,default=1)
    a=p.parse_args()
    if a.diagnostic: diagnostic(a.out)
    else: recorded(a)
