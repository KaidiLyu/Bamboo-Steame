"""Framewise conformal explanations and a separate, offline temporal ablation."""
import argparse
import csv
from fractions import Fraction
import json
from pathlib import Path
import subprocess
from itertools import chain
import numpy as np
import torch
from skimage.registration import optical_flow_ilk
from scipy.ndimage import zoom

from video_features import ROOT, SIDE, METHODS, frame_features, digest, ffmpeg
from run_cached_conformal_experiments import load_model, predictor_for
from conformal_explainer import ConformalImageExplainer
from conformal_explainer.regions import component_areas, remove_fragments

VARIANTS = ('raw', 'clean', 'temporal')


def restored(cfg, name, rule, variant):
    item = cfg['scores'][f'{name}_{rule}_{variant}']
    model = ConformalImageExplainer(rule, alpha=1-cfg['confidence'], quantile_mode=cfg['quantile_mode'],
             rho=cfg['rho'], baseline=cfg['baseline'], percentiles=cfg['percentiles'],
             smooth_sigma=cfg['smooth_sigma'] if variant=='clean' else 0.,
             min_component_size=cfg['min_size'] if variant=='clean' else 0)
    scores = np.array(item['scores'],dtype=float)
    if len(scores) != cfg['calibration_size']:
        raise ValueError("Bad calibration sample count")
    fit = model.set_calibration_scores(scores)
    np.testing.assert_allclose(fit.threshold,item['threshold'],rtol=1e-7,atol=1e-10)
    return model


def samples(files, groups, cfg):
    models = [restored(cfg,name,rule,mode) for name,rule in groups for mode in VARIANTS[:2]]
    for file in files:
        with np.load(file) as data:
            pairs=[]
            for k,(name,rule) in enumerate(groups):
                attr=data[name]
                seg=data['segments']
                pairs.append(np.stack([model.masks(attr,segmentations=seg)
                                       for model in models[2*k:2*k+2]],axis=1))
            masks=np.stack(pairs,axis=1)
            for rgb,x,label,prob,mask in zip(data['rgb'],data['images'],data['labels'],data['probabilities'],masks):
                gray = np.einsum('ijk,k->ij',rgb,np.array([0.299,0.587,0.114],np.float32))/255
                half = gray.reshape(SIDE//2,2,SIDE//2,2).mean((1,3))
                yield (half,x,int(label),float(prob),mask)


def correspondence(ref, source):
    """For each reference pixel return the nearest source pixel and in-bounds flag."""
    flow=optical_flow_ilk(ref,source,radius=5,num_warp=5,gaussian=False,prefilter=True)
    dense=zoom(flow,(1,2,2),order=1)*2
    grid = np.indices((SIDE,SIDE)) + dense
    valid = ((grid>=0) & (grid<=SIDE-1)).all(0)
    y,x = np.clip(np.rint(grid),0,SIDE-1).astype(np.intp)
    return y,x,valid


def vote(current, earlier, later, valid, minimum):
    """Offline majority of three aligned clean masks, with central-frame fallback."""
    majority=(current & (earlier | later)) | (earlier & later)
    return remove_fragments(np.where(valid,majority,current), minimum)


def overlap(current, warped, valid):
    intersection=(current & warped & valid).sum(axis=(-1,-2))
    union=((current | warped) & valid).sum(axis=(-1,-2))
    return np.divide(intersection,union,out=np.full_like(union,np.nan,dtype=float),where=union>0)


def aligned(samples_iter, minimum):
    prev=None
    last_masks=None
    current=next(samples_iter,None)
    if current is None:
        raise ValueError('Empty sequence')
    for nxt in chain(samples_iter,[None]):
        base=current[4]
        clean=base[:,1]
        extra=clean
        same=prev is not None and prev[2]==current[2]
        if prev is not None:
            py,px,in_prev = correspondence(current[0],prev[0])
        if same and nxt is not None and nxt[2]==current[2]:
            ny,nx,in_next = correspondence(current[0],nxt[0])
            extra=vote(clean,prev[4][:,1,py,px],nxt[4][:,1,ny,nx],in_prev & in_next,minimum)
        masks=np.concatenate([base,extra[:,None]],axis=1)
        iou=None if prev is None else overlap(masks,last_masks[:,:,py,px],in_prev)
        yield current[1],current[2],current[3],masks,iou,same
        prev,current,last_masks=current,nxt,masks


def write_csv(path,rows):
    with path.open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows):
    def avg(key, subset=rows):
        values=[r[key] for r in subset if r[key] is not None]
        return float(np.mean(values)) if values else None
    return dict(frames=len(rows),matched=sum(r['match'] for r in rows),
                fidelity=avg('match'),mean_area=avg('area'),mean_components=avg('components'),
                empty=sum(r['area']==0 for r in rows),full=sum(r['area']==1 for r in rows),
                nonempty_matches=sum(r['match'] and r['area']>0 for r in rows),
                unaligned_iou=avg('unaligned_iou'),mean_abs_area_change=avg('area_change'),
                aligned_iou=avg('aligned_iou'),aligned_pairs=sum(r['aligned_iou'] is not None for r in rows),
                same_class_iou=avg('aligned_iou',[r for r in rows if r['same_class_pair']]))


def analyze(args, cfg, files):
    device=torch.device(args.device)
    predict=predictor_for(load_model(args.checkpoint,device),device)
    groups=[(n,'scaled') for n in args.methods]
    if 'Saliency' in args.methods:
        groups.append(('Saliency','pixelwise'))
    names=[f'{n}_{rule}_{v}' for n,rule in groups for v in VARIANTS]
    rows=[]
    frames=[]
    gen=aligned(samples(files,groups,cfg),cfg['min_size'])
    packed=args.output/'masks.bin'
    previous=None
    with packed.open('wb') as mf:
        for i,(x,label,p,masks,iou,same) in enumerate(gen):
            m=masks.reshape(-1,SIDE,SIDE)
            plain = None if previous is None else overlap(m,previous,True)
            change = None if previous is None else abs(m.mean((1,2))-previous.mean((1,2)))
            previous=m
            np.packbits(m,axis=-1,bitorder='big').tofile(mf)
            images=np.where(m[:,None],x[None],np.float16(cfg['baseline']))
            preds=np.concatenate([predict(images[k:k+args.batch]).argmax(1)
                                  for k in range(0,len(m),args.batch)])
            frame=dict(frame=i,time_s=float(i/args.fps),original=label,original_probability=p)
            frames.append(dict(**frame,variants=[]))
            for v,(key,mask,pred) in enumerate(zip(names,m,preds)):
                counts=component_areas(mask)
                if v%3 and len(counts) and counts.min()<cfg['min_size']:
                    raise AssertionError("A fragment survived cleanup")
                val=None if iou is None else float(iou.flat[v])
                if val is not None and not np.isfinite(val):
                    val=None
                info=dict(masked=int(pred),match=int(pred==label),area=float(mask.mean()),
                          components=len(counts),aligned_iou=val,
                          unaligned_iou=None if plain is None or not np.isfinite(plain[v]) else float(plain[v]),
                          area_change=None if change is None else float(change[v]))
                frames[-1]['variants'].append(info)
                rows.append(dict(**frame,variant=key,**info,same_class_pair=int(same)))
            if (i+1)%16==0:
                print('Evaluated',i+1,flush=True)
    summaries=[dict(variant=key,**summarize(rows[v::len(names)])) for v,key in enumerate(names)]
    write_csv(args.output/'per_frame.csv',rows)
    write_csv(args.output/'summary.csv',summaries)
    meta=dict(input=args.input.name,input_sha256=digest(args.input),fps=str(args.fps),side=SIDE,
        class_names=cfg['classes'],groups=groups,variants=names,calibration_size=cfg['calibration_size'],
        target=cfg['confidence'],mean=cfg['mean'],frames=frames,summary=summaries)
    (args.output/'run.json').write_text(json.dumps(meta,ensure_ascii=False,allow_nan=False))
    return meta


def export_video(args,meta,files):
    """Write input and three masked model views at the requested fps."""
    name=('GradientSHAP' if 'GradientSHAP' in args.methods else args.methods[0])+'_scaled'
    first=meta['variants'].index(name+'_raw')
    n=len(meta['frames'])
    packed=np.memmap(args.output/'masks.bin',mode='r',dtype=np.uint8,
                     shape=(n,len(meta['variants']),SIDE,SIDE//8))
    bg=np.rint(255*np.array(meta['mean'])).astype(np.uint8)
    out=args.output/'input_raw_clean_temporal.mp4'
    cmd=[ffmpeg(),'-nostdin','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24',
         '-s',f'{SIDE*4}x{SIDE}','-r',str(args.fps),'-i','pipe:0','-an','-c:v','libx264',
         '-crf','14','-pix_fmt','yuv420p','-movflags','+faststart',str(out)]
    i=0
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
        try:
            for path in files:
                with np.load(path) as data:
                    for rgb in data['rgb']:
                        masks=np.unpackbits(packed[i,first:first+3],axis=-1,bitorder='big')
                        panels=[rgb]+[np.where(m[...,None],rgb,bg) for m in masks]
                        proc.stdin.write(np.concatenate(panels,axis=1).tobytes())
                        i+=1
        finally:
            proc.stdin.close()
        if proc.wait() or i!=n:
            raise RuntimeError('Video encoding failed')
    print('Video:',out, name, n,'frames')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('input',type=Path)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--config',type=Path,default=ROOT/'configs/video_48.json')
    p.add_argument('--checkpoint',type=Path,default=ROOT/'outputs/imagenette_resnet50_stretch/best.pt')
    p.add_argument('--fastshap',type=Path,default=ROOT/'outputs/cleanup_explainer_retrained/best.pt')
    p.add_argument('--methods',nargs='+',choices=METHODS,default=list(METHODS))
    p.add_argument('--batch',type=int,default=8)
    p.add_argument('--fps',type=Fraction,default=Fraction(10))
    p.add_argument('--limit',type=int,default=0,help='Maximum sampled frames. Zero processes the whole video.')
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    args=p.parse_args()
    if args.batch<1 or args.fps<=0 or args.limit<0 or len(args.methods)!=len(set(args.methods)):
        p.error('Check --batch, --fps, --limit or repeated method.')
    if not args.input.is_file():
        p.error('Input video not found')
    cfg=json.loads(args.config.read_text())
    if digest(args.checkpoint)!=cfg['checkpoint_sha256']:
        p.error('This calibration belongs to another classifier.')
    if 'FastSHAP' in args.methods and digest(args.fastshap)!=cfg['fastsha256']:
        p.error('This calibration belongs to another FastSHAP model.')
    files=list(frame_features(args,cfg))
    meta=analyze(args,cfg,files)
    export_video(args,meta,files)


if __name__=='__main__':
    main()
