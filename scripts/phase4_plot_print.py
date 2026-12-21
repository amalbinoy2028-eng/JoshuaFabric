from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image
from localization_geometry import maximum_cardinality_iou_assignment as match,box_iou
r=Path('runs/phase4')
def read(p):return json.loads(p.read_text())
data=read(r/'manifest.json')
fig,axes=plt.subplots(2,3,figsize=(11,7),layout='constrained')
for row,split in enumerate(['clean','val']):
    for i,(x,p) in enumerate(zip(data[split],read(r/'mobile'/('print_'+split+'.json')),strict=True)):
        if not row:
            if x['source']!='WFDD/pink_flower' or not any(b[4]>=.5 for b in p['pred']):continue
            title='Verified clean floral print'
            box=None
            score=.5
        else:
            mat=[[box_iou(a[:4],b) for b in x['boxes']] for a in p['pred']]
            removed=[(k,j) for k,j,_ in match(mat,.5) if not p['keep'][k]]
            if not removed or p['hits'][2]<=len(match([a for a,ok in zip(mat,p['keep']) if ok],.5)):continue
            box=x['boxes'][removed[0][1]]
            title='Real flaw lost by filtering'
            score=.05
        im=Image.open(x['path']).convert('RGB')
        w,h=im.size
        for col,ax in enumerate(axes[row]):
            ax.imshow(im)
            ax.set_title([title,'Faster R-CNN','After print filter'][col])
            if not col and box:
                a,b,c,d=box
                ax.add_patch(Rectangle((a*w,b*h),(c-a)*w,(d-b)*h,edgecolor='lime',fill=False,linewidth=2))
            if col:
                for (a,b,c,d,s),ok in zip(p['pred'],p['keep']):
                    if s>=score and (col==1 or ok):
                        ax.add_patch(Rectangle((a*w,b*h),(c-a)*w,(d-b)*h,edgecolor='orange',fill=False,linewidth=2))
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_xlabel(f'Image {i} | detector cutoff {score:.2f}')
        print(split,i)
        break
fig.savefig(r/'print_tradeoff.jpg',dpi=105)
