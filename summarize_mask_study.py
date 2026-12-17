"""Collect verified, compact numerical results from the long-running study."""
import argparse
import csv
import json
from pathlib import Path


def collect(root, output):
    output.mkdir(parents=True,exist_ok=True)
    records=[]
    for file in sorted((root/"evaluations").rglob("metrics.json")):
        if not (file.parent/"predictions.csv").exists():
            continue
        result=json.loads(file.read_text())
        if "mask" not in result:
            continue
        relative=file.parent.relative_to(root/"evaluations")
        spec=result["mask"]
        for dataset,m in result["datasets"].items():
            for exit in range(4):
                records.append(dict(checkpoint=str(relative.parent),mask=spec["id"],loops=spec["loops"],
                                    layers=spec["layers"],scale=spec["scale"],dataset=dataset,exit=exit+1,
                                    n=m["n"],correct=m["correct"][exit],accuracy=m["accuracy"][exit],
                                    choice_nll=m["choice_nll"][exit],full_nll=m["full_nll"][exit],
                                    predictions_sha256=result["predictions_sha256"]))
    fields="checkpoint mask loops layers scale dataset exit n correct accuracy choice_nll full_nll predictions_sha256".split()
    tmp=output/"accuracy.csv.tmp"
    with tmp.open("w",newline="") as dest:
        writer=csv.DictWriter(dest,fieldnames=fields,lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    tmp.replace(output/"accuracy.csv")
    status=json.loads((root/"queue-state.json").read_text())
    trained={}
    for file in sorted((root/"training").glob("*/complete.json")):
        trained[file.parent.name]=json.loads(file.read_text())
    summary=dict(status=status["status"],current=status.get("current"),revision=status["revision"],
                 queue_total=status["total"],completed_tasks=sum(v["status"]=="done" for v in status["tasks"].values()),
                 trained=trained,metric_rows=len(records))
    tmp=output/"status.tmp"
    tmp.write_text(json.dumps(summary,indent=2)+"\n")
    tmp.replace(output/"status.json")
    print("Collected",len(records),"metric rows",len(trained),"trained runs",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    collect(args.root,args.output)
