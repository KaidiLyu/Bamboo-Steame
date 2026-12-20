"""Scientific diagnostic chart of response maps and time-dependent masks."""
import sys,json
from pathlib import Path
import numpy as np
import torch
from diagnostic import Direction
from video import expand,normalize,decode
from prepare import table
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib import font_manager
from matplotlib.patches import Rectangle

font='/System/Library/Fonts/Hiragino Sans GB.ttc'
if Path(font).exists():
    font_manager.fontManager.addfont(font)
    mpl.rcParams['font.family']=font_manager.FontProperties(fname=font).get_name()
else: mpl.rcParams['font.family']=['Noto Sans CJK SC','sans-serif']
mpl.rcParams['axes.unicode_minus']=False
base=Path(sys.argv[1]);out=Path(sys.argv[2])
navy='#162d46';teal='#006e67';muted='#496079';gray='#e6edf2';orange='#da7026'
info=json.loads((base/'known_motion/info.json').read_text())
entries=[]
for i in range(12):
    x=normalize(decode(base/f'fixture{i:02}.webm')).double()
    w=np.load(base/'known_motion'/f'{i}.npz')
    still=x[7:8].expand_as(x)
    for g in 'ABCD':
        mask=expand(w[g][None],'cpu')[0]
        def calc(arr): return float(Direction()(arr[None])[0,1])
        z=calc(still*mask)
        entries.append(dict(index=i,group=g,motion=calc(x),static=calc(still),masked=calc(x*mask),
            masked_static=z,reversed_static=calc((still*mask).flip(0)),both=int(z*calc(x)>0)))
        if i==5 and g=='A':
            m=w[g]
            ref=[x,still,still*mask]
            scores=[calc(v) for v in ref]
table(base/'directions.csv',entries)
counts=[sum(r['both'] for r in entries if r['group']==g) for g in 'ABCD']
assert counts==[info['checks']['direction']['static_both'][g] for g in 'ABCD']
fig=plt.figure(figsize=(13,8.35),dpi=155,facecolor='white')
def title(x,y,t,size=12,color=navy,bold=False,align='left'):
    fig.text(x,y,t,va='center',ha=align,color=color,fontsize=size,fontweight='bold' if bold else 'normal')
title(.045,.95,'视频解释的静态对照',23,navy,True)
title(.95,.951,'工程验证    /    12 条合成视频    /    固定方向判别规则',11,teal,True,'right')
title(.045,.888,'把第 8 帧重复 16 次，物体不再移动。沿用原视频选出的掩码，仍可能让判别器读出方向。',13)
title(.045,.828,'样例 06   ·   A 组',11,teal,True)
for i in range(8): title(.236+i*.079,.828,f'T{i+1}',10,muted,False,'center')
title(.905,.828,'方向分数',11,muted,False,'center')
for j,(label,sub) in enumerate([('原始运动','方块向右移动'),('固定画面','重复同一帧'),('固定画面 + 掩码','仅遮挡位置变化')]):
    ypos=.745-.126*j
    title(.045,ypos+.017,label,12,navy,True)
    title(.045,ypos-.021,sub,10,muted)
    title(.905,ypos+.014,f'{scores[j]:+.5f}' if scores[j] else '0',12,teal if j!=1 else muted,True,'center')
    title(.905,ypos-.023,'向右' if j!=1 else '无方向',10,muted,False,'center')
    for i in range(8):
        ax=fig.add_axes([.20+.079*i,ypos-.055,.072,.11])
        signal=(ref[j][i*2,0]>.25).numpy().astype(int)
        if j==2: signal+=np.repeat(np.repeat(m[i],32,0),32,1).astype(int)
        else: signal*=2
        ax.imshow(signal,cmap=ListedColormap([gray if j==2 else navy,navy,'#f5a239']),vmin=0,vmax=2,interpolation='nearest')
        ax.set_axis_off()
title(.045,.403,'每个时段展示第一帧的响应图。橙色代表达到红通道阈值的像素，深蓝为其余可见区域，浅灰为遮挡。',10,muted)
fig.add_artist(plt.Line2D([.045,.95],[.37,.37],lw=1,color='#d1dee5'))
title(.045,.322,'静止画面中，多少条仍能复现正放和倒放的方向？',15,navy,True)
for i,(g,label) in enumerate(zip('ABCD',['逐段选空间','只选时间','全局选块','先时间后空间'])):
    left=.046+i*.231
    title(left,.254,g+'   '+label,11,navy,True)
    title(left+.193,.254,str(counts[i])+' / 12',11,teal,True,'right')
    for k in range(12):
        fig.add_artist(Rectangle((left+k*.0164,.201),.0134,.023,transform=fig.transFigure,
                                 color=teal if k<counts[i] else gray,lw=0))
title(.045,.145,f'A 组有 {counts[0]} 条复现方向。样例 06 的分数从 {scores[0]:+.5f} 降到 {scores[2]:+.5f}，方向虽然相同，信号已经很弱。',11.5)
title(.045,.088,'每格代表一条合成视频。四组归因权重目标均为 50%，未做共形校准。分数为加权水平位置差，正值表示向右。',10,muted)
title(.045,.049,'此图用于检验遮挡逻辑，不能推断预训练 VideoMAE 的动作识别表现。',10,muted)
fig.savefig(out)
