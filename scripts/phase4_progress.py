"""Refresh the local progress table from completed epochs without touching GPU state."""
import json
from pathlib import Path
from localization_geometry import maximum_cardinality_iou_assignment as match,box_iou
r=Path('runs/phase4')
d=json.loads((r/'manifest.json').read_text())
def hits(predictions):
    total=0
    for row,p in zip(d['val'],predictions,strict=True):
        assert p['sha']==row['sha']
        mat=[[box_iou(b[:4],a) for a in row['boxes']] for b in p['pred'] if b[4]>=.50]
        total+=len(match(mat,.50))
    return total
lines=['# Phase 4 | Validation progress','',
       'Each row uses the same 760 development photos. Strict overlap is IoU 0.50. Tiny defects are at most 256 original pixels in area and use IoU 0.25. The final column doubles as a check against gaining recall by keeping many weak boxes. These are still images. Live reliability remains unverified.','',
       '| Detector | Epoch | Strict / 976 | Tiny / 36 | Boxes | Strict at confidence ≥0.50 |',
       '|---|---:|---:|---:|---:|---:|']
for n,title in [('mobile','Faster R-CNN'),('nano','RF-DETR Nano')]:
    for folder in [Path('runs/box_pilot_01')/n,r/n]:
        if not (folder/'history.json').exists():continue
        for h in json.loads((folder/'history.json').read_text()):
            e=h['epoch']
            if e<3:continue
            a=h['metrics']
            count=hits(json.loads((folder/f'epoch{e}.json').read_text()))
            lines.append(f'| {title} | {e} | {a[2]} ({a[2]/976:.1%}) | {a[4]} | {a[5]} | {count} |')
(r/'PROGRESS.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
print('\n'.join(lines[6:]))
