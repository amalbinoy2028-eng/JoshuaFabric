"""Development-only clean-image operating points. Do not modify the deployed thresholds."""
import math, json
from phase4_metrics import load,counts,d,root,old
result={}
calibration={'WFDD/grid_cloth','WFDD/yellow_cloth','WFDD/grey_cloth'}
for name in ['mobile','nano']:
    for stage,model,clean in [('pilot',old/name,'baseline_clean'),('phase4',root/name,'clean')]:
        if not (root/name/(clean+'.json')).exists(): continue
        p=load(root/name/(clean+'.json'))
        pairs=list(zip(d['clean'],p,strict=True))
        assert all(x['sha']==y['sha'] for x,y in pairs)
        peaks=sorted((max((b[4] for b in y['pred']),default=0) for x,y in pairs if x['source'] in calibration),reverse=True)
        assert len(peaks)==643
        cutoff=max(.05,math.nextafter(peaks[6],math.inf))
        val=counts(d['val'],load(model/'reloaded.json'),cutoff)['all']
        check=[y for x,y in pairs if x['source'] not in calibration]
        assert len(check)==87
        record=dict(cutoff=cutoff,calibration=sum(s>=cutoff for s in peaks),
            other=sum(any(b[4]>=cutoff for b in y['pred']) for y in check),
            boxes=val[2],hits25=val[4],hits50=val[5],tiny25=val[7])
        print(name,stage,record)
        result[name+'_'+stage]=record
(root/'operating_points.json').write_text(json.dumps(result,indent=2))
