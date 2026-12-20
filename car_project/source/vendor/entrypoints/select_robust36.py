#!/usr/bin/env python3
"""Freeze one checkpoint per route using two validation profiles."""
from __future__ import annotations
import argparse, csv, json
from collections import defaultdict
from pathlib import Path

def load(p): return json.loads(Path(p).read_text(encoding="utf-8"))
def result_map(root):
    out={}
    for p in root.glob("*/*/*/rank*_bottom_*/complete.json"):
        x=load(p); r=x["record"]; out[(r["job"],int(r["bottom_steps"]))]=x
    return out

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--manifest",required=True,type=Path); ap.add_argument("--id-root",required=True,type=Path); ap.add_argument("--ood-root",required=True,type=Path); ap.add_argument("--out",required=True,type=Path); a=ap.parse_args()
    records=load(a.manifest)["records"]; ids=result_map(a.id_root); oods=result_map(a.ood_root); grouped=defaultdict(list)
    for r in records:
        k=(r["job"],int(r["bottom_steps"])); i=ids[k]["summary"]; o=oods[k]["summary"]
        x=dict(r); x.update({"id20_goal":int(i.get("goal",0)),"ood20_goal":int(o.get("goal",0)),"robust_min":min(int(i.get("goal",0)),int(o.get("goal",0))),"robust_sum":int(i.get("goal",0))+int(o.get("goal",0))}); grouped[r["job"]].append(x)
    selected=[]
    for job,rows in sorted(grouped.items()): selected.append(max(rows,key=lambda r:(r["robust_min"],r["robust_sum"],r["bottom_steps"])))
    if len(selected)!=36: raise RuntimeError(f"expected 36 routes, got {len(selected)}")
    a.out.mkdir(parents=True,exist_ok=True)
    (a.out/"selected36_manifest.json").write_text(json.dumps({"schema_version":1,"selection_rule":"maximize min(ID20, OOD20); tie maximize sum; tie later checkpoint","record_count":36,"records":selected},ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    with (a.out/"selected36.csv").open("w",newline="",encoding="utf-8-sig") as f:
        fields=["job","scenario","tier","arch","bottom_steps","id20_goal","ood20_goal","robust_min","robust_sum","checkpoint_relpath"]; w=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore"); w.writeheader(); w.writerows(selected)
    print(json.dumps({"selected":36,"manifest":str(a.out/"selected36_manifest.json")}))
if __name__=="__main__": main()
