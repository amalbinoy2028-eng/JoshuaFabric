import os
from pathlib import Path
from collections import defaultdict
import hashlib,json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from localization_geometry import maximum_cardinality_iou_assignment as match,box_iou
root=Path(os.environ.get('FABRIC_RUN','runs/box_pilot_01'))
def load(path):
    return json.loads(path.read_text())
data=load(root/'manifest.json')
assert (root/'mobile/parents.json').read_bytes()==(root/'nano/parents.json').read_bytes()
fig,axes=plt.subplots(1,3,figsize=(12,3.7),layout='constrained')
report={}
for name,title,color in [('mobile','Faster R-CNN','#955500'),('nano','RF-DETR Nano','#007b80')]:
    folder=root/name
    history=load(folder/'history.json')
    best=max(history,key=lambda x:(x['metrics'][2],x['metrics'][1]))
    result=report[name]=dict(best=best,sha256=hashlib.sha256((folder/'best.pt').read_bytes()).hexdigest())
    epochs=[h['epoch'] for h in history]
    for ax,vals,metric in zip(axes,[[h['loss'] for h in history],[100*h['metrics'][2]/976 for h in history],[h['metrics'][4] for h in history]],['Loss relative to epoch 1','Recall at IoU 0.50 (%)','Tiny matches at 0.25 (of 36)']):
        if ax==axes[0]: vals=[v/vals[0] for v in vals]
        ax.plot(epochs,vals,'o-',label=title,color=color)
        ax.set(title=metric,xlabel='Epoch',xticks=epochs)
        ax.grid(alpha=.2)
    for split,file in [('val','reloaded'),('extra','garment')]:
        scores=defaultdict(lambda:[0]*7)
        for x,p in zip(data[split],load(folder/(file+'.json')),strict=True):
            assert x['sha']==p['sha']
            totals=[len(x['boxes'])]+[len(match([[box_iou(a[:4],b) for b in x['boxes']] for a in p['pred'][:k]],.5)) for k in [1,5,10,20]]+[p['hits'][1],len(p['pred'])]
            assert totals[4]==p['hits'][2]
            for key in [x['source'],'all']:
                scores[key]=[a+b for a,b in zip(scores[key],totals)]
        result[split]=dict(scores)
    if (folder/'category.json').exists():
        labels=load(folder/'category.json')
        result['classes']={str(i):[len(q),sum(a['decision']>=0 for a in q),sum(a['decision']==i for a in q)] for i in range(4) for q in [[a for a in labels if a['truth']==i]]}
    print(name,result)
axes[0].legend()
fig.savefig(root/'curves.png',dpi=135)
(root/'summary.json').write_text(json.dumps(report,indent=2))
