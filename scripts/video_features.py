"""Decode one video at fixed timestamps and cache frame-level attributions."""
from pathlib import Path
import os
import sys
import subprocess
import shutil
import json
import hashlib

import numpy as np
import torch
from captum.attr import GradientShap, KernelShap
from skimage.segmentation import slic

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from conformal_explainer.fastshap_original import TruncatedResNet50Explainer
from run_cached_conformal_experiments import load_model
from cache_imagenette_attributions import attribution_pair

SIDE = 224
METHODS = ("FastSHAP", "GradientSHAP", "KernelSHAP", "Saliency", "Input×Gradient")


def digest(path):
    with open(path, 'rb') as f:
        h = hashlib.sha256()
        for part in iter(lambda: f.read(1 << 20), b''):
            h.update(part)
        return h.hexdigest()


def ffmpeg():
    path = os.environ.get("FFMPEG") or shutil.which("ffmpeg")
    if not path:
        try:
            from imageio_ffmpeg import get_ffmpeg_exe
            path = get_ffmpeg_exe()
        except ImportError as e:
            raise RuntimeError('Install ffmpeg or imageio-ffmpeg, or set FFMPEG') from e
    return path


def read_video(path, fps, limit):
    """Resample uniformly. A decode error or partial final frame is fatal."""
    filters = f'fps={fps},scale={SIDE}:{SIDE}:flags=bilinear+accurate_rnd,setsar=1'
    cmd = [ffmpeg(), '-nostdin','-loglevel','error','-xerror','-i',str(path.resolve()),
           '-map','0:v:0','-an','-sn','-vf',filters]
    if limit:
        cmd += ['-frames:v', str(limit)]
    cmd += ['-pix_fmt','rgb24','-f','rawvideo','pipe:1']
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as proc:
        try:
            size = SIDE*SIDE*3
            while True:
                chunk = proc.stdout.read(size)
                if not chunk:
                    break
                if len(chunk) != size:
                    raise RuntimeError("Truncated RGB frame")
                yield np.frombuffer(chunk, dtype=np.uint8).reshape(SIDE,SIDE,3)
            if proc.wait():
                raise RuntimeError('ffmpeg could not decode the input video')
        finally:
            if proc.poll() is None:
                proc.kill()


def batched(items, size):
    batch = []
    for item in items:
        batch.append(item)
        if len(batch) == size:
            yield batch
            batch = []
    if batch:
        yield batch


def frame_features(args, cfg):
    device = torch.device(args.device)
    model = load_model(args.checkpoint, device)
    gshap = GradientShap(model)
    kshap = KernelShap(model)
    if "FastSHAP" in args.methods:
        state = torch.load(args.fastshap, weights_only=False, map_location="cpu")
        fast = TruncatedResNet50Explainer(len(state["class_names"]), imagenet_init=False)
        fast.load_state_dict(state["explainer"])
        fast.to(device, memory_format=torch.channels_last).eval()
        player = int(state["config"]["player_size"])
        del state
    mean = np.array(cfg["mean"], dtype=np.float32)
    std = np.array(cfg["std"], dtype=np.float32)
    count = 0
    args.output.mkdir(parents=True, exist_ok=True)
    cache = args.output / 'features'
    cache.mkdir(exist_ok=True)
    signature = dict(video_sha256=digest(args.input), classifier=digest(args.checkpoint),
                     fast=digest(args.fastshap) if "FastSHAP" in args.methods else None,
                     methods=args.methods, fps=str(args.fps), limit=args.limit, device=args.device,
                     batch=args.batch, feature_code=digest(Path(__file__)), seed=2025,
                     torch_version=str(torch.__version__),mean=cfg['mean'],std=cfg['std'])
    manifest = cache / 'signature.json'
    if manifest.exists() and json.loads(manifest.read_text()) != signature:
        raise ValueError("Input or inference settings changed. Use a new output directory.")
    if not manifest.exists() and any(cache.iterdir()):
        raise ValueError("Missing feature manifest. Select an empty directory.")
    manifest.write_text(json.dumps(signature,indent=2,ensure_ascii=False))
    frames = read_video(args.input, args.fps, args.limit)
    for batch in batched(frames,args.batch):
        dst = cache / f'{count:07d}.npz'
        if dst.exists():
            with np.load(dst) as old:
                if not np.array_equal(old['rgb'],np.stack(batch)):
                    raise ValueError("Decoded video no longer matches cache.")
            count += len(batch)
            yield dst
            continue
        arr = np.stack(batch)
        x = ((arr.astype(np.float32)/255.0 - mean)/std).transpose(0,3,1,2)
        full = torch.as_tensor(x,device=device).contiguous(memory_format=torch.channels_last)
        cached = x.astype(np.float16)
        inputs = torch.as_tensor(cached,device=device,dtype=torch.float32).contiguous(memory_format=torch.channels_last)
        data = {'rgb':arr, 'images':cached}
        with torch.no_grad():
            logits = model(inputs)
            targets = logits.argmax(1)
            data['labels'] = targets.cpu().numpy()
            data['probabilities'] = logits.softmax(1).amax(1).cpu().numpy()
            if 'FastSHAP' in args.methods:
                scores = fast(inputs)[torch.arange(len(batch), device=device),targets]
                data['FastSHAP'] = (torch.nn.functional.interpolate(
                    scores[:,None],size=(SIDE,SIDE),mode='nearest')[:,0]/player).cpu().numpy()
        if 'Saliency' in args.methods or 'Input×Gradient' in args.methods:
            s, ig = attribution_pair(model,full,targets)
            for name, values in [('Saliency',s),('Input×Gradient',ig)]:
                if name in args.methods:
                    data[name] = values.cpu().numpy()
        data['segments'] = np.stack([
            slic(item.astype(np.float32).transpose(1,2,0),n_segments=50,compactness=10,
                 sigma=1,start_label=1) for item in cached]).astype(np.uint16)
        grads, kernels = [], []
        for j in range(len(batch)):
            single = inputs[j:j+1]
            seed = 2025+count+j
            if 'GradientSHAP' in args.methods:
                torch.manual_seed(seed)
                np.random.seed(seed)
                v = gshap.attribute(single, baselines=torch.zeros_like(single),target=targets[j:j+1],
                                    n_samples=5,stdevs=0.)
                grads.append(v.sum(1)[0].detach().cpu().numpy())
            if 'KernelSHAP' in args.methods:
                torch.manual_seed(seed)
                np.random.seed(seed)
                v = kshap.attribute(single.contiguous(),baselines=0.,target=int(targets[j]),
                                    feature_mask=None,n_samples=25,perturbations_per_eval=4,
                                    return_input_shape=False,show_progress=False)
                kernels.append(v.reshape_as(single).sum(1)[0].detach().cpu().numpy())
        if grads:
            data['GradientSHAP'] = np.stack(grads)
        if kernels:
            data['KernelSHAP'] = np.stack(kernels)
        tmp = dst.with_suffix('.tmp')
        with tmp.open('wb') as f:
            np.savez(f,**data)
        tmp.replace(dst)
        count += len(batch)
        print('Extracted',count,'frames',flush=True)
        yield dst
    if not count:
        raise ValueError("No frames at requested rate. Increase --fps or check file.")
