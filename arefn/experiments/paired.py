"""Recalculate the prespecified S10 paired inference from archived origin losses."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from arefn.data import geometry
from arefn.dataset_tools import task
from arefn.integrity import read_json, sha256
from .bootstrap_math import bootstrap, holm
from .contracts import HERE, csv_result, fresh_output, seal, verify

TASKS = ("ETTh1","ETTm1","Exchange","Weather","AED","KDD18","Oikolab")
COMPARATORS = ("Uniform Retrained","SAN")
METRICS = ("mse","mae")


def evaluate_pair(dataset, comparator, metric, values, g):
    row = dict(dataset=dataset,horizon=g.horizon,comparison=comparator,metric=metric,status="MISSING_OR_BLOCKED")
    if not values:
        return row
    first,stop = g.val_end,g.total-g.horizon+1
    array = np.asarray(values,dtype=np.float64)
    if not np.isfinite(array).all() or not np.array_equal(array[:,0],np.arange(first,stop)):
        raise ValueError(f"Origin or finite identity mismatch: {dataset}/{comparator}/{metric}")
    deltas = array[:,3:6]
    x = deltas.mean(1)
    if not (np.allclose(x,array[:,6],atol=1e-14,rtol=1e-12) and
            np.allclose(x,array[:,1]-array[:,2],atol=1e-14,rtol=1e-12)):
        raise ValueError("Paired seed/mean identity mismatch")
    h,n = g.horizon,len(x)
    baseline = array[:,2].mean()
    row.update(n=n,mean_delta=float(x.mean()),fdam_mean=float(array[:,1].mean()),baseline_mean=float(baseline),
               improvement_pct=float(-100*x.mean()/baseline) if baseline else None,
               complete_blocks=n//h,sensitivity_blocks=n//(2*h), status="DESCRIPTIVE_INSUFFICIENT_BLOCKS")
    if n//h<10 or np.std(x)==0:
        return row
    p, ci, se = bootstrap(x,h,20261128)
    p2,ci2,se2 = bootstrap(x,2*h,20261129)
    row.update(status="EXPLORATORY_TIME_BLOCK_TEST",p_raw=p,ci95_lower=ci[0],ci95_upper=ci[1],bootstrap_se=se,
               p_sensitivity=p2,sensitivity_ci95_lower=ci2[0],sensitivity_ci95_upper=ci2[1],sensitivity_se=se2)
    return row


def adjust(rows):
    for metric in METRICS:
        family=[r for r in rows if r["metric"]==metric]
        if len(family)!=14:
            raise ValueError("The original 14-comparison family is mandatory")
        first=holm([r.get("p_raw",1.) for r in family])
        second=holm([r.get("p_sensitivity",1.) for r in family])
        for row,p,p2 in zip(family,first,second):
            if "p_raw" not in row:
                continue
            row.update(p_holm=float(p),p_sensitivity_holm=float(p2))
            if row["sensitivity_blocks"]<10:
                continue
            consistent=((row["ci95_upper"]<0 and row["sensitivity_ci95_upper"]<0) or
                        (row["ci95_lower"]>0 and row["sensitivity_ci95_lower"]>0))
            row["status"]="NO_ROBUST_DIFFERENCE"
            if p<.05 and p2<.05 and consistent:
                row["status"]="ROBUST_FDAM_LOWER" if row["mean_delta"]<0 else "ROBUST_BASELINE_LOWER"
    return rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paired-csv",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    binding=verify()
    archive=read_json(HERE/"PAIRED_ARCHIVE.json")
    if sha256(args.paired_csv)!=archive["sha256"]:
        raise ValueError("Expected the exact audited S10 paired-loss export")
    indexed=defaultdict(list)
    with args.paired_csv.open(newline="",encoding="utf-8") as source:
        for r in csv.DictReader(source):
            key=(r["dataset"],r["comparison"],r["metric"])
            if key[0] not in TASKS or key[1] not in COMPARATORS or key[2] not in METRICS:
                raise ValueError("Unexpected S10 comparison")
            indexed[key].append([float(r[k]) for k in (
                "origin","fdam","baseline","seed42_delta","seed123_delta","seed999_delta","average_delta")])
    rows=[evaluate_pair(dataset,method,metric,indexed[dataset,method,metric],geometry(task(dataset)))
          for metric in METRICS for dataset in TASKS for method in COMPARATORS]
    output=fresh_output(args.output)
    csv_result(output/"PAIRED_BOOTSTRAP.csv",adjust(rows))
    seal(output,archive_sha256=archive["sha256"],mode="S10_ARCHIVED_LOSSES_ONLY",
         source_binding_sha256=binding, test_forwards=0,training_updates=0)


if __name__=="__main__":
    main()
