"""Compare mapped readouts with actual source, target and base accuracy."""
import argparse
import csv
import statistics
from collections import defaultdict
from pathlib import Path

DOMAINS={"medqa":"medqa","aqua":"aqua","arc":"arc","mmlu_med":"medqa","mmlu_math":"aqua"}
METRICS=("accuracy","mean_full_probability","mean_choice_probability","choice_nll","full_nll")


def run(root, previous):
    with (previous/"full-metrics.csv").open() as f:
        rows=[r for r in csv.DictReader(f) if r["part"] in ("base","full")]
    base={(r["dataset"],r["exit"]):r for r in rows if r["part"]=="base"}
    actual={(r["model"],r["dataset"],r["exit"]):r for r in rows if r["part"]=="full"}
    with (root/"full-metrics.csv").open() as f:
        mapped=list(csv.DictReader(f))
    expected=len({(r["method"],r["seed"]) for r in mapped})
    groups=defaultdict(list)
    for r in mapped:
        d,loop=r["dataset"],r["exit"]
        src=actual[r["source_model"],d,loop];tgt=actual[r["target_model"],d,loop]
        key=r["source_variant"],r["target_variant"],r["decomposition"],d,int(loop)
        data={}
        for measure in METRICS:
            data.update({f"{part}_{measure}":float(row[measure]) for part,row in
                         (("base",base[d,loop]),("source",src),("target",tgt),("mapped",r))})
        groups[key].append(data)
    bench_rows=[]
    for (source,target,mapping,d,loop),values in sorted(groups.items()):
        if len(values)!=expected:
            raise ValueError(f"Incomplete transfer: {source, target, mapping, d, loop}")
        mean={key:statistics.mean(x[key] for x in values) for key in values[0]}
        bench_rows.append(dict(source=source,target=target,mapping=mapping,dataset=d,exit=loop,**mean))
    def export(name,data):
        with (root/name).open("w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(data[0]),lineterminator="\n")
            writer.writeheader();writer.writerows(data)
    export("bench-summary.csv",bench_rows)
    by_pair=defaultdict(list)
    for r in bench_rows:
        if r["target"]=="mixed" or r["target"]==DOMAINS[r["dataset"]]:
            by_pair[r["source"],r["target"],r["mapping"],r["exit"]].append(r)
    summary=[]
    for (source,target,mapping,t),values in sorted(by_pair.items()):
        means={key:statistics.mean(row[key] for row in values)
               for key in (f"{p}_{m}" for p in ("base","source","target","mapped") for m in METRICS)}
        acc=[means[p+"_accuracy"] for p in ("base","source","target","mapped")]
        b,s,y,p=acc
        summary.append(dict(source=source,target=target,mapping=mapping,exit=t,
                            benchmarks=",".join(row["dataset"] for row in values),**means,
                            recovered_target_gain=(p-b)/(y-b) if abs(y-b)>1e-5 else "",
                            recovered_source_gap=(p-s)/(y-s) if y-s>.005 else ""))
    export("target-summary.csv",summary)
    lines=["# Linear transfer: target-domain test", "",
           "Macro mean over target's benchmarks and included training runs. Accuracy, %.", ""]
    for source,target in sorted({(r["source"],r["target"]) for r in summary}):
        lines.extend([f"## {source} → {target}","","| Mapping | Exit | Source | Actual target | Mapped | Recovered gap |",
                      "|---|---:|---:|---:|---:|---:|"])
        for r in summary:
            if r["source"]!=source or r["target"]!=target:
                continue
            vals=[f"{r[p+'_accuracy']*100:.2f}" for p in ("source","target","mapped")]
            gap=r["recovered_source_gap"]
            lines.append("| "+" | ".join([r["mapping"],str(r["exit"]),*vals,
                                          f"{gap*100:.1f}%" if gap!="" else "—"])+" |")
        lines.append("")
    (root/"target-tables.md").write_text("\n".join(lines))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("runs/component-linear-transfer"))
    p.add_argument("--previous",type=Path,default=Path("runs/component-readout"))
    args=p.parse_args();run(args.root,args.previous)
