import os
"""Check original C2 on matched detector crops. Produce traceable development examples."""
import json,torch,sys
from pathlib import Path
from PIL import Image,ImageDraw
from inspect_fabric import Inspector
from evaluate_localization_geometry import annotations_for,assignment
torch.set_num_threads(3)
root=Path(os.environ.get('FABRIC_RUN','runs/box_pilot_01'))
rows=json.loads((root/'manifest.json').read_text())['val']
c=Inspector('cpu')
assert c.review_index==3 and abs(c.thresholds[1]-.8)<1e-5
names=sys.argv[1:]
preds={n:json.loads((root/n/'reloaded.json').read_text()) for n in names}
cached={}
result={n:[] for n in names}
gallery={}
for i,x in enumerate(rows):
    w,h=x['size']
    truth=annotations_for(x['path'],(w,h))
    im=Image.open(x['path']).convert('RGB')
    cases=set()
    panes=[]
    def panel(title,items,color):
        a=im.copy()
        draw=ImageDraw.Draw(a)
        for b in items:
            draw.rectangle(b,outline=color,width=max(2,w//200))
        a.thumbnail((320,272))
        tile=Image.new('RGB',(330,404),'#101c2b')
        tile.paste(a,((330-a.width)//2,30))
        ImageDraw.Draw(tile).text((8,7),title,fill='white')
        panes.append(tile)
    panel(x['source']+' | original',[],'white')
    panel('Listed boxes',[t['box'] for t in truth],'lime')
    for n in names:
        p=preds[n][i]
        assert p['sha']==x['sha']
        boxes=[dict(box=(a*w,b*h,d*w,e*h)) for a,b,d,e,_ in p['pred']]
        matches={j:(k,v) for k,j,v in assignment(boxes,truth,.5)}
        panel(n+' | top 20 | matched '+str(len(matches))+'/'+str(len(truth)),[b['box'] for b in boxes],'orange')
        for j,t in enumerate(truth):
            label=t['class_id']
            row=dict(image=i,instance=j,truth=label,decision=-1)
            if j in matches:
                k,v=matches[j]
                if n in cached:
                    prior=cached[n][len(result[n])]
                    assert prior['image']==i and prior['instance']==j and prior['iou']==v
                    ix,conf,category=prior['decision'],prior['confidence'],prior['category']
                else:
                    ix,conf,category=c.classify(im,tuple(round(z) for z in boxes[k]['box']))
                row.update(iou=v,decision=ix if c.accepts(ix,conf) else 3,category=category,confidence=conf)
                if label<3 and row['decision']==label:cases.add('correct')
                if label<3 and row['decision']<3 and row['decision']!=label:cases.add('wrong')
            else:
                a,b,d,e=t['box']
                if (d-a)*(e-b)<=256:cases.add('tiny miss')
            result[n].append(row)
            text='missed' if row['decision']<0 else row['category']+' %.2f'%row['confidence']
            if j<6:
                ImageDraw.Draw(panes[-1]).text((8,305+j*15),str(j+1)+' '+text,fill='white')
                ImageDraw.Draw(panes[1]).text((8,305+j*15),str(j+1)+' '+t['source_class'],fill='white')
    if len(truth)>1:cases.add('multiple')
    for case in sorted(cases):
        if case not in gallery:
            g=Image.new('RGB',(330*len(panes),404))
            for j,z in enumerate(panes): g.paste(z,(330*j,0))
            g.save(root/(case.replace(' ','_')+'.jpg'),quality=94)
            gallery[case]=i
for n,r in result.items():
    known=[a for a in r if a['truth']<3]
    print(n,len(known),sum(a['decision']>=0 for a in known),sum(a['decision']==a['truth'] for a in known),flush=True)
    (root/n/'category.json').write_text(json.dumps(r))
(root/'gallery.json').write_text(json.dumps(gallery))
