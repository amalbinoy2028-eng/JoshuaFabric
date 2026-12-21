"""Make evidence plots and paired image-level statistics on the development set."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image
r=Path('runs/phase4')
base=Path('runs/box_pilot_01')
def read(path):
    return json.loads(path.read_text())
d=read(r/'manifest.json')
def panel(ax,x,preds,title,score=.5,zoom=None):
    im=Image.open(x['path']).convert('RGB')
    w,h=im.size
    ax.imshow(im)
    for box in x['boxes']:
        a,b,c,e=box
        ax.add_patch(Rectangle((a*w,b*h),(c-a)*w,(e-b)*h,edgecolor='lime',linewidth=2,fill=False))
    for a,b,c,e,s in preds:
        if s>=score:
            ax.add_patch(Rectangle((a*w,b*h),(c-a)*w,(e-b)*h,edgecolor='darkorange',linewidth=1.6,fill=False))
    if zoom:
        a,b,c,e=zoom
        xx,yy=w*(a+c)/2,h*(b+e)/2
        ax.set_xlim(xx-90,xx+90)
        ax.set_ylim(yy+90,yy-90)
    ax.set_title(title,fontsize=10)
    ax.axis('off')
def clean_alert():
    fig,axes=plt.subplots(2,2,figsize=(8,7),layout='constrained')
    before=read(r/'mobile/baseline_clean.json')
    after=read(r/'mobile/clean.json')
    for j,source in enumerate(['WFDD/grid_cloth','WFDD/pink_flower']):
        i=next(i for i,x in enumerate(d['clean']) if x['source']==source and any(b[4]>=.5 for b in (before if j==0 else after)[i]['pred']) and (j==1 or not any(b[4]>=.5 for b in after[i]['pred'])))
        for ax,preds,label in zip(axes[j],[before,after],['Before','After']):
            scores=preds[i]['pred']
            panel(ax,d['clean'][i],scores,label+' | '+source.split('/')[1]+' | '+str(sum(b[4]>=.50 for b in scores))+' alerts')
    fig.suptitle('Faster R-CNN on clean cloth at confidence 0.50')
    fig.savefig(r/'clean.png',dpi=110)
clean_alert()
for name in ['mobile','nano']:
    if not (r/name/'reloaded.json').exists():continue
    before=read(base/name/'reloaded.json')
    after=read(r/name/'reloaded.json')
    count={'better':0,'same':0,'worse':0}
    for a,b in zip(before,after,strict=True):
        assert a['sha']==b['sha']
        v=b['hits'][2]-a['hits'][2]
        count['better' if v>0 else 'same' if v==0 else 'worse']+=1
    print(name,count)
    if not (r/name/'tiled.json').exists():continue
    full=read(r/name/'garment.json')
    tiled=read(r/name/'tiled.json')
    fig,axes=plt.subplots(2,2,figsize=(8,8),layout='constrained')
    from localization_geometry import box_iou
    for j,target in enumerate([True,False]):
        i,g=next(((i,g) for i,x in enumerate(d['extra']) for g in x['boxes'] if any(box_iou(b[:4],g)>=.5 for b in tiled[i]['pred'])==target), (0,d['extra'][0]['boxes'][0]))
        for ax,preds,label in zip(axes[j],[full,tiled],['Full image','Overlapping tiles']):
            panel(ax,d['extra'][i],preds[i]['pred'],label+' | validation image '+str(i),score=.05,zoom=g)
    fig.suptitle(name+' | garment detail (green truth, orange candidates)')
    fig.savefig(r/(name+'_detail.png'),dpi=120)
