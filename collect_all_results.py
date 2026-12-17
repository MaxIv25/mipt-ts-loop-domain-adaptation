"""Export a consistent, compact snapshot while both H200 queues are running."""
import argparse
import csv
import datetime as dt
import hashlib
import io
import math
import json
from pathlib import Path

DOMAINS=("medqa","aqua","arc")
BENCHMARKS=("medqa","aqua","arc","mmlu_med","mmlu_math")
TITLE={"medqa":"MedQA","aqua":"AQuA-RAT","arc":"ARC-Challenge",
       "mmlu_med":"MMLU Med","mmlu_math":"MMLU Math"}
MODES={"all":"Standard","dropout":"Loop Dropout","pair":"Fixed Pair",
       "frozen":"Router / frozen experts","joint":"Router / joint"}
PROBABILITY_CACHE={}


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(path, rows, fields):
    with path.open("w",newline="") as dst:
        w=csv.DictWriter(dst,fieldnames=fields,lineterminator="\n",extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def metadata(family,kind,variant,mode,step,tokens,labels,name):
    return dict(family=family,train_set=kind,variant=variant,method=mode,checkpoint=step,
                input_tokens=tokens,answer_labels=labels,run=name)


def mean_answer_probabilities(path, expected_sha, counts):
    """Mean of per-question exp(-NLL), never exp(-mean NLL)."""
    if expected_sha in PROBABILITY_CACHE:
        cached=PROBABILITY_CACHE[expected_sha]
        if {d:z["n"] for d,z in cached.items()}!=counts:
            raise ValueError("Cached probability input count mismatch")
        return cached
    raw=path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=expected_sha:
        raise ValueError(f"Prediction checksum mismatch: {path}")
    sums={}
    for row in csv.DictReader(io.StringIO(raw.decode("utf-8"))):
        values=sums.setdefault(row["dataset"],{"n":0,"choice":[0.0]*4,"full":[0.0]*4})
        values["n"]+=1
        for j in range(4):
            for kind in ("choice","full"):
                nll=float(row[f"l{j+1}_{kind}_nll"])
                if not math.isfinite(nll) or nll<0:
                    raise ValueError(f"Invalid NLL in {path}")
                values[kind][j]+=math.exp(-nll)
    if {d:z["n"] for d,z in sums.items()}!=counts:
        raise ValueError(f"Prediction count differs: {path}")
    for values in sums.values():
        for kind in ("choice","full"):
            values[kind]=[x/values["n"] for x in values[kind]]
    PROBABILITY_CACHE[expected_sha]=sums
    return sums


def parse_mask_file(file,meta,rows,split):
    if not (file.parent/"predictions.csv").exists():
        return
    m=read(file)
    if "mask" not in m:
        return
    spec=m["mask"]
    digest=sha(file)
    probabilities=mean_answer_probabilities(file.parent/"predictions.csv",m["predictions_sha256"],
                                             {d:z["n"] for d,z in m["datasets"].items()})
    for d,z in m["datasets"].items():
        for j in range(4):
            a=z["accuracy"][j]
            if abs(a-z["correct"][j]/z["n"])>1e-12:
                raise ValueError(f"Accuracy mismatch: {file}/{d}")
            rows.append(dict(**meta,split=split,mask=spec["id"],loops=spec["loops"],
                layers=spec["layers"],scale=spec["scale"],benchmark=d,exit=j+1,n=z["n"],
                correct=z["correct"][j],accuracy=a,choice_nll=z["choice_nll"][j],
                full_nll=z["full_nll"][j],mean_choice_probability=probabilities[d]["choice"][j],
                mean_full_probability=probabilities[d]["full"][j],source=str(file),metrics_sha256=digest,
                predictions_sha256=m["predictions_sha256"],
                batch_size=m.get("batch_profile",{}).get("max_batch_size",24),
                reused_from=m.get("reused_from","")))


def legacy(file,meta,rows,split,mask):
    m=read(file)
    for d,z in m["datasets"].items():
        for i in range(4):
            rows.append(dict(**meta,split=split,mask=mask,loops=mask,layers="1"*24,
                scale=1,benchmark=d,exit=i+1,n=z["n"],correct=z["correct"][i],
                accuracy=z["accuracy"][i],source=str(file),metrics_sha256=sha(file)))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mask",type=Path,default=Path("runs/mask-study"))
    p.add_argument("--router",type=Path,default=Path("runs/router-study"))
    p.add_argument("--pilot",type=Path,default=Path("runs/lora-pilot"))
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    cache_path=args.out/"probability_cache.json"
    if cache_path.exists():
        PROBABILITY_CACHE.update(read(cache_path))
    test,dev,train,run_records,routes=[],[],[],[],[]
    selection=read(args.mask/"selection.json")
    old_counts=selection["pilot"]
    old_totals={d:old_counts[d]["tokens"] for d in DOMAINS}
    for variant in (*DOMAINS,"mixed"):
        tokens=sum(old_totals.values()) if variant=="mixed" else old_totals[variant]
        n=3333 if variant=="mixed" else 1111
        count=105 if variant=="mixed" else 35
        for epoch in (1,2,3):
            checkpoint=count*epoch
            meta=metadata("lora","pilot",variant,"all",checkpoint,tokens*epoch,n*epoch,f"old-{variant}-e{epoch}")
            directory=args.mask/"evaluations"/meta["run"]
            existing=list(directory.glob("*/metrics.json"))
            if existing:
                for file in existing:parse_mask_file(file,meta,test,"test")
            elif epoch==3:
                legacy(args.pilot/variant/"metrics.json",meta,test,"test","1111")
        root=args.pilot/variant
        done=read(root/"metrics.json")
        run_records.append(dict(**metadata("lora","pilot",variant,"all",count*3,tokens*3,n*3,
                                          f"old-{variant}-e3"),status="done",source=str(root/"metrics.json")))
        for line in (root/"train.jsonl").read_text().splitlines():
            z=json.loads(line);step=(z["epoch"]-1)*z["steps"]+z["step"]
            train.append(dict(family="lora",train_set="pilot",variant=variant,method="all",
                              run=f"old-{variant}",step=step,epoch=z["epoch"],loss=z["loss"],
                              loss_type="epoch cumulative answer CE"))
        # Original training history records per-exit accuracy; add remeasured
        # fourth-exit CE from convergence.json when possible.
        history=read(root/"history.json")
        for e in history:
            meta=metadata("lora","pilot",variant,"all",e["epoch"]*count,
                          tokens*e["epoch"],n*e["epoch"],f"old-{variant}-e{e['epoch']}")
            for d,z in e["dev"].items():
                for j in range(4):
                    dev.append(dict(**meta,split="dev",mask="1111",loops="1111",layers="1"*24,
                                    scale=1,benchmark=d,exit=j+1,n=z["n"],correct=z["correct"][j],
                                    accuracy=z["accuracy"][j],source=str(root/"history.json"),
                                    metrics_sha256=sha(root/"history.json")))
    # Canonical frozen backbone test record contains all five benchmarks.
    base_file=args.mask/"evaluations/old-mixed-e2/0000/metrics.json"
    parse_mask_file(base_file,metadata("base","none","base","none",0,0,0,"base"),test,"test")
    mask_state=read(args.mask/"queue-state.json")
    task_plan=read(args.mask/"queue.json")
    for task in task_plan["tasks"]:
        if task["action"]!="train":continue
        kind,variant,mode=task["kind"],task["variant"],task["mode"]
        name=f"{kind}-{variant}-{mode}";root=args.mask/"training"/name
        status=mask_state["tasks"].get(task["id"],{}).get("status","queued")
        entry=metadata("lora",kind,variant,mode,"","","",name)
        if not (root/"plan.json").exists():
            run_records.append(dict(**entry,status=status))
            continue
        plan=read(root/"plan.json")
        final=plan["checkpoint_targets"][-1]
        run_records.append(dict(**metadata("lora",kind,variant,mode,final["step"],final["input_tokens"],final["labels"],name),
                                status=status,source=str(root/"plan.json")))
        if (root/"train.jsonl").exists():
            for line in (root/"train.jsonl").read_text().splitlines():
                z=json.loads(line)
                train.append(dict(family="lora",train_set=kind,variant=variant,method=mode,run=name,
                                  step=z["step"],input_tokens=z["tokens"],answer_labels=z["labels"],
                                  loss=z["loss"],mean_loss=z["mean_loss"],loss_type="step answer CE"))
        for c in plan["checkpoint_targets"]:
            m=metadata("lora",kind,variant,mode,c["step"],c["input_tokens"],c["labels"],name)
            for f in (args.mask/"evaluations"/name/f"step-{c['step']:04d}").glob("*/metrics.json"):
                parse_mask_file(f,m,test,"test")
            for f in (root/f"dev-{c['step']:04d}").glob("*/metrics.json"):
                parse_mask_file(f,m,dev,"dev")
    router_state=read(args.router/"queue-state.json")
    for name in router_state["planned"]:
        kind,mode=name.split("-");root=args.router/name
        status=router_state["tasks"].get(name,{}).get("status","queued")
        if not (root/"config.json").exists():
            run_records.append(dict(**metadata("router",kind,"routed",mode,"","","",name),status=status))
            continue
        plan=read(root/"config.json")
        final=plan["targets"][-1]
        run_records.append(dict(**metadata("router",kind,"routed",mode,final["step"],final["tokens"],final["labels"],name),
                                status=status,source=str(root/"config.json")))
        if (root/"train.jsonl").exists():
            for line in (root/"train.jsonl").read_text().splitlines():
                z=json.loads(line)
                train.append(dict(family="router",train_set=kind,variant="routed",method=mode,run=name,
                                  step=z["step"],input_tokens=z["tokens"],answer_labels=z["labels"],
                                  loss=z["loss"],mean_loss=z["mean_loss"],aux=z["aux"],route_accuracy=z["route_accuracy"],
                                  loss_type="teacher CE" if mode=="frozen" else "step answer CE"))
        for c in plan["targets"]:
            m=metadata("router",kind,"routed",mode,c["step"],c["tokens"],c["labels"],name)
            for split,result in (("test",test),("dev",dev)):
                directory=root/f"{split}-{c['step']:04d}"
                for f in directory.glob("*/metrics.json"):
                    parse_mask_file(f,m,result,split)
                if (directory/"routing.json").exists():
                    for d,counts in read(directory/"routing.json").items():
                        for expert,n in counts.items():
                            routes.append(dict(**m,split=split,benchmark=d,expert=expert,count=n,
                                               source=str(directory/"routing.json")))
    # Merge re-evaluated old snapshots with original accuracy, only when no
    # duplicate current test already exists. Add the original remeasured dev CE.
    convergence=Path("results/ouro-1.4b-lora-pilot/convergence.json")
    if convergence.exists():
        c=read(convergence)
        for row in dev:
            if row["run"].startswith("old-") and row["exit"]==4:
                epoch=int(row["run"].rsplit("-e",1)[1])
                row["full_nll"]=c["variants"][row["variant"]][epoch-1]["dev"][row["benchmark"]]["loss"]
                row["loss_source"]=str(convergence)
    fields=["family","train_set","variant","method","run","checkpoint","input_tokens","answer_labels"]
    metric_fields=fields+["split","mask","loops","layers","scale","benchmark","exit","n","correct","accuracy",
                          "choice_nll","full_nll","mean_choice_probability","mean_full_probability","batch_size","source","metrics_sha256","predictions_sha256","reused_from","loss_source"]
    write_csv(args.out/"test_metrics.csv",test,metric_fields)
    write_csv(args.out/"dev_metrics.csv",dev,metric_fields)
    write_csv(args.out/"training_runs.csv",run_records,fields+["status","source"])
    write_csv(args.out/"train_logs.csv",train,fields+["step","epoch","loss","mean_loss","aux","route_accuracy","loss_type"])
    write_csv(args.out/"routing.csv",routes,fields+["split","benchmark","expert","count","source"])
    now=dt.datetime.now(dt.timezone.utc)
    source_rows=[]
    for d,v in selection["pilot"].items():
        source_rows.append(dict(train_set="pilot",domain=d,source=d,raw=v["raw"],selected=v["selected"],
                                tokens=v["tokens"],removed=json.dumps(v["removed"],ensure_ascii=False)))
    for d,v in selection["expanded"].items():
        for source,z in v["source_counts"].items():
            source_rows.append(dict(train_set="expanded",domain=d,source=source,raw=z["raw"],
                                    selected=z["selected"],tokens=z["tokens"],
                                    removed=json.dumps(z["removed"],ensure_ascii=False)))
    write_csv(args.out/"train_sources.csv",source_rows,["train_set","domain","source","raw","selected","tokens","removed"])
    def compact_state(state):
        return dict(status=state["status"],current=state.get("current"),revision=state["revision"],
                    total=state.get("total",len(state.get("planned",[]))),
                    tasks={k:{a:v[a] for a in ("status","elapsed","exit","reason") if a in v}
                           for k,v in state["tasks"].items()})
    summary={"as_of_utc":now.isoformat(),"mask_status":compact_state(mask_state),"router_status":compact_state(router_state),
             "test_rows":len(test),"dev_rows":len(dev),"training_log_rows":len(train),
             "routing_rows":len(routes),"probability_test_rows":sum("mean_choice_probability" in x for x in test),"probability_dev_rows":sum("mean_choice_probability" in x for x in dev),"selection":{k:v for k,v in selection.items() if k!="pilot" and k!="expanded"}}
    (args.out/"snapshot.json").write_text(json.dumps(summary,indent=2)+"\n")
    # Generate one row per checkpoint / mask, four exit accuracies per benchmark.
    groups={}
    probability_groups={}
    for row in test:
        key=(row["family"],row["train_set"],row["run"],row["checkpoint"],row["mask"],row["input_tokens"],row["answer_labels"])
        groups.setdefault(key,{})[(row["benchmark"],row["exit"])]=row["accuracy"]
        probability_groups.setdefault(key,{})[(row["benchmark"],row["exit"])]=row.get("mean_choice_probability")
    lines=["# Срез экспериментов Ouro","",f"МСК {now.astimezone(dt.timezone(dt.timedelta(hours=3))):%d.%m.%Y %H:%M:%S}. Маски и роутеры ещё могут выполняться.",
        "",f"Основная очередь: {sum(x['status']=='done' for x in mask_state['tasks'].values())}/{mask_state['total']} задач. Роутеры: {sum(x['status']=='done' for x in router_state['tasks'].values())}/4.",
        "",f"Тестовые метрики: {len(test)} строк. Dev: {len(dev)} строк. Train log: {len(train)} строк.",
        "", "В каждой ячейке точности после выходов 1 / 2 / 3 / 4, в процентах. Пропуск означает отсутствующий замер на момент среза.",
        "Для frozen-router токены и метки в таблице описывают объём входов для обучения роутера; сами эксперты были обучены ранее.",
        "", "Pilot — по 1 111 уникальных вопросов MedQA, AQuA-RAT и ARC-Challenge. Expanded — исходные train плюс MedMCQA, GSM8K с числовыми вариантами, SciQ и OpenBookQA. Размер пула может превышать фактически использованный бюджет.",
        "", "[Средняя вероятность правильного ответа](probability.md) · [Тестовые метрики](test_metrics.csv) · [Validation](dev_metrics.csv) · [Запуски и бюджеты](training_runs.csv) · [Пулы источников train](train_sources.csv) · [Train loss](train_logs.csv) · [Роутинг](routing.csv)."]
    def cell(data,bench):
        values=[data.get((bench,i)) for i in range(1,5)]
        return " / ".join(f"{100*a:.2f}".replace(".",",") if a is not None else "—" for a in values)
    def render_tables(lines, values_by_group):
        for family,kind in (("base","none"),("lora","pilot"),("lora","expanded"),("router","pilot"),("router","expanded")):
            lines+=["",f"## {family.capitalize()} · {kind}","",
                    "| Run / шаг | Маска | Токены | Ответы | "+" | ".join(TITLE[b] for b in BENCHMARKS)+" |",
                    "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
            entries=[(k,x) for k,x in values_by_group.items() if k[:2]==(family,kind)]
            for k,values in sorted(entries,key=lambda e:(e[0][2],int(e[0][3]),e[0][4])):
                _,_,name,step,mask,tokens,labels=k
                lines.append(f"| {name} / {step} | {mask} | {tokens} | {labels} | "+" | ".join(cell(values,b) for b in BENCHMARKS)+" |")
            if not entries:
                lines.append("| Ожидается | — | — | — | — | — | — | — | — |")
        return lines
    (args.out/"README.md").write_text("\n".join(render_tables(lines,groups))+"\n")
    prob_intro=["# Средняя вероятность правильной буквы","",
                f"МСК {now.astimezone(dt.timezone(dt.timedelta(hours=3))):%d.%m.%Y %H:%M:%S}.",
                "", "В ячейках средние вероятности правильной буквы среди допустимых ответов после лупов 1 / 2 / 3 / 4, в процентах.",
                "Для каждого вопроса вычисляется exp(-choice NLL), затем среднее по вопросам. В CSV также присутствуют вероятности по полному словарю.",
                "Пропуски означают отсутствие per-item NLL или ещё не завершённый замер. Из одного среднего NLL восстановить среднюю вероятность нельзя.",
                "", "[Accuracy](README.md) · [Все тестовые метрики](test_metrics.csv) · [Validation](dev_metrics.csv)."]
    (args.out/"probability.md").write_text("\n".join(render_tables(prob_intro,probability_groups))+"\n")
    cache_pending=cache_path.with_suffix(".tmp")
    cache_pending.write_text(json.dumps(PROBABILITY_CACHE,separators=(",",":"))+"\n")
    cache_pending.replace(cache_path)
    print(json.dumps({k:v for k,v in summary.items() if k.endswith("_rows")},ensure_ascii=False),flush=True)


if __name__=="__main__":
    main()
