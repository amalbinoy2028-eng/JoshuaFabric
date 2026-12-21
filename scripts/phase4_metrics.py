"""Evaluate the saved proposal scores independent of detector implementations."""
import sys,json
from pathlib import Path
from collections import defaultdict
from localization_geometry import maximum_cardinality_iou_assignment as match,box_iou
root=Path('runs/phase4')
old=Path('runs/box_pilot_01')
def load(p):
    return json.loads(p.read_text())
d=load(root/'manifest.json')
def counts(truth,preds,t):
    totals=defaultdict(lambda:[0]*8)
    for x,p in zip(truth,preds,strict=True):
        assert p['sha']==x['sha']
        boxes=[b[:4] for b in p['pred'] if b[4]>=t]
        g=x['boxes']
        w,h=x['size']
        tiny=[b for b in g if (b[2]-b[0])*(b[3]-b[1])*w*h<=256]
        mat=[[box_iou(a,b) for b in g] for a in boxes]
        vals=[1,int(bool(boxes)),len(boxes),len(g),len(match(mat,.25)),len(match(mat,.5)),len(tiny),len(match([[box_iou(a,b) for b in tiny] for a in boxes],.25))]
        for k in ('all',x['source']):
            totals[k]=[a+b for a,b in zip(totals[k],vals)]
    return dict(totals)
for name in sys.argv[1:]:
    folder=root/name
    folder.mkdir(exist_ok=True)
    results={}
    for stage,path in [('pilot',old/name),('phase4',folder)]:
        for split,file in [('val','reloaded'),('extra','garment'),('extra','tiled'),('clean','clean')]:
            f=path/(file+'.json') if split!='clean' else folder/('baseline_clean.json' if stage=='pilot' else 'clean.json')
            if not f.exists():continue
            preds=load(f)
            result={str(t):counts(d[split],preds,t) for t in [.05,.5]}
            results[stage+'/'+file]=result
            print(name,stage,file,*[s['all'] for s in result.values()])
    (folder/'scores.json').write_text(json.dumps(results,indent=2))
