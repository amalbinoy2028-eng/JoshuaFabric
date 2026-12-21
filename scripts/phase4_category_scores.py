"""Score C2 and the stain probe without treating every unmatched proposal as a false alert."""
from pathlib import Path
import json
from collections import Counter
from sklearn.metrics import precision_recall_fscore_support
from localization_geometry import maximum_cardinality_iou_assignment as match,box_iou
r=Path('runs/phase4')
def load(p):
    return json.loads(p.read_text())
data=load(r/'manifest.json')['val']
report={}
for name in ['mobile','nano']:
    d=r/name
    labels=load(d/'category.json')
    known=[a for a in labels if a['truth']<3]
    matched=[a for a in known if a['decision']>=0]
    unknown=[a for a in labels if a['truth']==3 and a['decision']>=0]
    res=dict(known=len(known),localized=len(matched),accepted=sum(x['decision']<3 for x in matched),
             correct=sum(x['truth']==x['decision'] for x in matched),review_truth=len(unknown),
             false_known=sum(x['decision']<3 for x in unknown))
    truth=[x['truth'] for x in matched]
    c2=[x['decision'] for x in matched]
    res['macro_f1_on_matched_known']=precision_recall_fscore_support(truth,c2,labels=[0,1,2],average='macro',zero_division=0)[2]
    if (d/'print_val.json').exists():
        dino=[]
        expected=[]
        by_id={(x['image'],x['instance']):x for x in labels}
        for i,(x,p) in enumerate(zip(data,load(d/'print_val.json'),strict=True)):
            assert x['sha']==p['sha']
            m=[[box_iou(b[:4],a) for a in x['boxes']] for b in p['pred']]
            for pi,gi,v in match(m,.50):
                gt=by_id[i,gi]
                if gt['truth']<3:
                    expected.append(gt['truth']==1)
                    dino.append(p['stain'][pi])
        assert len(expected)==len(truth)
        for key,t,y in [('DINO',expected,dino),('C2',[a==1 for a in truth],[a==1 for a in c2])]:
            res[key]=dict(actual=sum(t),predicted=sum(y),correct=sum(a and b for a,b in zip(t,y)),prf=precision_recall_fscore_support(t,y,average='binary',zero_division=0)[:3])
    report[name]=res
    print(name,res)
(r/'category_scores.json').write_text(json.dumps(report,indent=2))
