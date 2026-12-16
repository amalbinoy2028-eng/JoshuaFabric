"""Build group-safe classifier crops with a corrected FabriD V5 class mapping."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SOURCE_TO_PRODUCT = {1: 0, 3: 1, 2: 2}  # hole, stain, missing yarn -> broad thread-damage family
SOURCE_NAMES = {0:"needle mark",1:"hole",2:"missing yarn",3:"stain"}
PRODUCT_NAMES = ["hole/tear","stain/discolouration","pulled/broken thread"]


def bbox(parts, width, height, padding_fraction=.2, min_padding=6):
    xs = [float(value) * width for value in parts[::2]]
    ys = [float(value) * height for value in parts[1::2]]
    pad = max(min_padding, padding_fraction * max(max(xs)-min(xs),max(ys)-min(ys)))
    return [max(0,int(min(xs)-pad)),max(0,int(min(ys)-pad)),
            min(width,int(max(xs)+pad+1)),min(height,int(max(ys)+pad+1))]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations",type=Path,default=Path("manifests/unet_expanded/fabrid_annotations.json"))
    parser.add_argument("--output-dir",type=Path,default=Path("manifests/classifier_clean_fabrid"))
    args=parser.parse_args()
    annotations=json.loads(args.annotations.read_text(encoding="utf-8"))
    splits={"train":[],"val":[],"test":[]}
    image_split={}
    excluded=Counter()
    class_counts=defaultdict(Counter)
    group_splits=defaultdict(set)
    for item in annotations["accepted_image_annotations"]:
        split={"valid":"val"}.get(item["official_split"],item["official_split"])
        path=Path(item["path"])
        group=path.stem.split(".rf.")[0]
        previous=image_split.get(path)
        if previous is not None and previous!=split:
            raise ValueError(f"Image appears in multiple splits: {path}")
        image_split[path]=split
        group_splits[group].add(split)
        label_path=path.parent.parent/"labels"/f"{path.stem}.txt"
        if not label_path.is_file():
            excluded["missing_label_file"]+=1
            continue
        with Image.open(path) as image:
            width,height=image.size
            image.verify()
        for row_number,line in enumerate(label_path.read_text(encoding="utf-8").splitlines(),1):
            if not line.strip():
                continue
            values=line.split()
            source_id=int(values[0])
            if source_id not in SOURCE_TO_PRODUCT:
                excluded[f"unmapped_source_class:{SOURCE_NAMES.get(source_id,str(source_id))}"]+=1
                continue
            coordinates=values[1:]
            if len(coordinates)<6 or len(coordinates)%2:
                excluded["not_a_polygon"]+=1
                continue
            try:
                box=bbox(coordinates,width,height)
            except (ValueError,IndexError):
                excluded["invalid_polygon"]+=1
                continue
            if box[2]<=box[0] or box[3]<=box[1]:
                excluded["empty_crop"]+=1
                continue
            product_id=SOURCE_TO_PRODUCT[source_id]
            splits[split].append({"path":str(path),"crop":json.dumps(box),"masks":"[]",
                                  "label":product_id,"dataset":"FABRID_V5_CLEAN",
                                  "source_class_id":source_id,"source_class":SOURCE_NAMES[source_id],
                                  "image_group":group,"annotation_row":row_number})
            class_counts[split][PRODUCT_NAMES[product_id]]+=1
    conflicts={group:sorted(splits) for group,splits in group_splits.items() if len(splits)>1}
    if conflicts:
        raise ValueError(f"Source groups crossed splits ({len(conflicts)}): {list(conflicts.items())[:3]}")
    args.output_dir.mkdir(parents=True,exist_ok=True)
    columns=["path","crop","masks","label","dataset","source_class_id","source_class","image_group","annotation_row"]
    summary={"source":"FabriD V5 Mendeley v5 / local YOLO export v10",
             "source_license":"CC BY 4.0","source_split_counts":{},
             "class_map":{str(key):{"source":SOURCE_NAMES[key],"product":PRODUCT_NAMES[value]} for key,value in SOURCE_TO_PRODUCT.items()},
             "excluded_source_classes":{"needle mark":"unknown / needs review; not training a known product class"},
             "crop":"padded axis-aligned bounding rectangle from the original polygon; native image coordinates preserved",
             "split_group":"original image stem before Roboflow .rf suffix; accepted source official split preserved",
             "near_duplicate_screen":"only images already accepted by manifests/unet_expanded/fabrid_annotations.json",
             "excluded_annotation_counts":dict(excluded),"official_group_overlap_count":0}
    for split,records in splits.items():
        destination=args.output_dir/f"{split}_manifest.csv"
        with destination.open("w",encoding="utf-8",newline="") as stream:
            writer=csv.DictWriter(stream,fieldnames=columns); writer.writeheader(); writer.writerows(records)
        summary["source_split_counts"][split]={"crops":len(records),"images":len({r["path"] for r in records}),
            "classes":dict(class_counts[split])}
    (args.output_dir/"preparation_report.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    main()
