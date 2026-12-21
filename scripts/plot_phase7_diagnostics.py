"""Plot matched-burden comparisons and stain size/contrast strata."""
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from localization_geometry import box_iou, maximum_cardinality_iou_assignment
from phase7_tiles import OLD, ROOT
from score_phase6_grouped import aligned, read


def contrast(lab, box):
    n = lab.shape[0]
    a,b,c,d=(round(float(x)*n) for x in box)
    c,d=max(a+1,c),max(b+1,d)
    c,d=min(n,c),min(n,d)
    p=max(2,round(max(c-a,d-b)*.5))
    ax,ay,bx,by=max(0,a-p),max(0,b-p),min(n,c+p),min(n,d+p)
    window=lab[ay:by,ax:bx]
    ring=np.ones(window.shape[:2],bool)
    ring[b-ay:d-ay,a-ax:c-ax]=False
    core=lab[b:d,a:c]
    if not core.size or not np.any(ring):
        return 0
    return float(np.linalg.norm(np.median(core.reshape(-1,3),axis=0)-np.median(window[ring],axis=0)))


def main():
    root=ROOT/"inference_experiments/phase6"
    out=ROOT/"visualizations"
    out.mkdir(parents=True,exist_ok=True)
    rows=read(OLD/"stain_pattern_manifest.json")["dev_spot"]
    run=read(root/"scores.json")["modes"]
    pred=read(root/"predictions.json")
    mobile=read(OLD/"matched_roll_alerts.json")["Frozen Mobile"]
    pred["mobile"]={"dev_spot":read(OLD/"mobile/dev_spot_predictions.json")}
    run["mobile"]={str(p["budget"]):p for p in mobile.values()
                   if isinstance(p,dict) and "budget" in p}
    feature_rows=[]
    for row in rows:
        rgb=np.load(row["cache_path"],allow_pickle=False)
        lab=cv2.cvtColor(rgb,cv2.COLOR_RGB2LAB).astype(np.float32)
        w,h=row["size"]
        feature_rows.append([((c-a)*(d-b)*w*h,(c-a)*(d-b),contrast(lab,(a,b,c,d)))
                             for a,b,c,d in row["boxes"]])
    fig,axes=plt.subplots(2,2,figsize=(10,8))
    specs=[([0,256,1024,4096,np.inf],["≤256","257–1k","1k–4k",">4k"],"Original box area (px²)"),
           ([0,.0001,.001,.01,np.inf],["≤0.01%","0.01–0.1%","0.1–1%",">1%"],"Relative box area"),
           ([0,4,10,25,np.inf],["≤4","4–10","10–25",">25"],"Lab median box-to-ring difference")]
    report={}
    for name,scores in run.items():
        points=list(scores.values())
        axes[0,0].plot([100*p["clean_alerts"]/p["clean_images"] for p in points],
                      [100*p["iou50"]/p["spot_targets"] for p in points],marker="o",label=name)
        threshold=scores["7"]["threshold"]
        values=[[] for _ in specs]
        for (row,boxes),features in zip(aligned(rows,pred[name]["dev_spot"]),feature_rows,strict=True):
            active=[p[:4] for p in boxes if p[4]>=threshold]
            matches={j for _,j,_ in maximum_cardinality_iou_assignment(
                [[box_iou(p,t) for t in row["boxes"]] for p in active],.50)}
            for j,entry in enumerate(features):
                for k,v in enumerate(entry):
                    values[k].append((v,j in matches))
        summaries={}
        for values_in_bin,spec,ax in zip(values,specs,list(axes.flat)[1:],strict=True):
            edges,labels,title=spec
            bins=[]
            for a,b in zip(edges,edges[1:]):
                selected=[hit for v,hit in values_in_bin if (v>a or a==0) and v<=b]
                bins.append([sum(selected),len(selected)])
            ax.plot(labels,[100*h/n if n else np.nan for h,n in bins],marker="o",label=name)
            ax.set(xlabel=title,ylabel="Matched recall at IoU .50 (%)")
            summaries[title]=dict(zip(labels,bins,strict=True))
        report[name]=summaries
    axes[0,0].set(xlabel="Clean images flagged (%)",ylabel="Matched recall at IoU .50 (%)")
    for ax in axes.flat:
        ax.grid(alpha=.24)
    axes[0,0].legend()
    fig.tight_layout()
    fig.savefig(out/"spot_diagnostics.png",dpi=150)
    (out/"spot_diagnostics.json").write_text(json.dumps(report,indent=2),encoding="utf-8")


if __name__ == "__main__":
    main()
