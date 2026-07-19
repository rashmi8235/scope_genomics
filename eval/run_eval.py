"""
Orchestrates the full comparison: for each (model, method) pair, runs every question through the
pipeline, scores it against deterministic ground truth, and writes results/{model}_{method}.jsonl.
`--report` then aggregates everything into two paper-style tables:
  1. Table 3 analogue: per-model, per-method mean F1 / RJ / FM.
  2. Table 6 analogue: paired error analysis by intent_category, SCoPE vs CoT, same backbone.

Usage:
  python run_eval.py --model qwen3-32b --method scope   --questions ../questions/full_questions.json --table ../data/genomics_table.csv
  python run_eval.py --model qwen3-32b --method zero_shot --questions ../questions/full_questions.json --table ../data/genomics_table.csv
  python run_eval.py --model qwen3-32b --method cot        --questions ../questions/full_questions.json --table ../data/genomics_table.csv
  python run_eval.py --report --results-dir results
"""
import argparse
import json
import os
import sys

import pandas as pd
from tqdm import tqdm

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scope import pipeline, baselines  # noqa: E402
from eval import metrics, ground_truth  # noqa: E402


def run_single(model, method, questions, df):
    records = []
    for q in tqdm(questions, desc=f"{model}/{method}"):
        gold = ground_truth.build_gold(q, df)
        subset = df[df["gene_symbol"] == q["gene_filter"]].copy()
        if subset.empty:
            continue
        try:
            if method == "scope":
                result = pipeline.run_scope(q["question"], subset, model=model)
            elif method in baselines.BASELINE_FNS:
                fn = baselines.BASELINE_FNS[method]
                if method == "cot":
                    result = fn(q["question"], subset, model, source_column=q.get("source_column", ""))
                else:
                    result = fn(q["question"], subset, model)
            else:
                raise ValueError(f"Unknown method: {method}")
        except Exception as e:  # noqa: BLE001 -- keep going, log the failure per-question
            records.append({"question_id": q["id"], "intent_category": q.get("intent_category"),
                             "error": str(e)})
            continue

        pred_predictions = result.get("predictions", [])
        score = metrics.score_question(pred_predictions, gold)
        records.append({
            "question_id": q["id"],
            "intent_category": q.get("intent_category"),
            "target_field": q.get("target_field"),
            "n_gold": len(gold),
            **score,
        })
    return records


def report(results_dir):
    files = [f for f in os.listdir(results_dir) if f.endswith(".jsonl")]
    if not files:
        print("No result files found in", results_dir)
        return

    # --- Table 3 analogue: per model/method aggregate ---
    print("\n=== Aggregate comparison (Table 3 analogue) ===")
    rows = []
    for f in files:
        model, method = f[:-6].split("__", 1)
        with open(os.path.join(results_dir, f)) as fh:
            recs = [json.loads(line) for line in fh if line.strip()]
        recs = [r for r in recs if "f1" in r]
        agg = metrics.aggregate(recs)
        rows.append({"model": model, "method": method, **agg})
    agg_df = pd.DataFrame(rows).sort_values(["model", "method"])
    print(agg_df.to_string(index=False))
    agg_df.to_csv(os.path.join(results_dir, "aggregate_comparison.csv"), index=False)

    # --- Table 6 analogue: paired error analysis, scope vs cot, same model ---
    print("\n=== Paired error analysis by intent (Table 6 analogue, scope vs cot) ===")
    for model in agg_df["model"].unique():
        scope_path = os.path.join(results_dir, f"{model}__scope.jsonl")
        cot_path = os.path.join(results_dir, f"{model}__cot.jsonl")
        if not (os.path.exists(scope_path) and os.path.exists(cot_path)):
            continue
        with open(scope_path) as fh:
            scope_recs = {json.loads(l)["question_id"]: json.loads(l) for l in fh if l.strip()}
        with open(cot_path) as fh:
            cot_recs = {json.loads(l)["question_id"]: json.loads(l) for l in fh if l.strip()}
        common_ids = set(scope_recs) & set(cot_recs)
        by_intent = {}
        for qid in common_ids:
            s, c = scope_recs[qid], cot_recs[qid]
            if "f1" not in s or "f1" not in c:
                continue
            intent = s.get("intent_category", "unknown")
            by_intent.setdefault(intent, {"n": 0, "d_f1": 0.0, "d_rj": 0.0})
            by_intent[intent]["n"] += 1
            by_intent[intent]["d_f1"] += (s["f1"] - c["f1"])
            by_intent[intent]["d_rj"] += (s["row_jaccard"] - c["row_jaccard"])
        print(f"\n-- model: {model} --")
        for intent, agg in sorted(by_intent.items()):
            n = agg["n"]
            print(f"{intent:35s} n={n:4d}  d_F1={100*agg['d_f1']/n:+.2f}  d_RJ={100*agg['d_rj']/n:+.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="qwen3-32b")
    parser.add_argument("--method", choices=["scope", "zero_shot", "few_shot", "cot"])
    parser.add_argument("--questions", default="../questions/full_questions.json")
    parser.add_argument("--table", default="../data/genomics_table.csv")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.results_dir, exist_ok=True)

    if args.report:
        report(args.results_dir)
    else:
        with open(args.questions) as f:
            questions = json.load(f)
        df = pd.read_csv(args.table)
        records = run_single(args.model, args.method, questions, df)
        out_path = os.path.join(args.results_dir, f"{args.model}__{args.method}.jsonl")
        with open(out_path, "w") as f:
            for r in records:
                f.write(json.dumps(r) + "\n")
        print(f"Wrote {len(records)} records -> {out_path}")
