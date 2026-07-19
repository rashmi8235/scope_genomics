"""
SCoPE pipeline (Section 3 of the paper): executor does row selection, planner produces a
structured plan, executor applies the plan. Implemented as a straight port of the paper's
three-stage flow with no architectural changes -- the point of this experiment is to test the
*same* method on a new domain, not to modify it.
"""
import pandas as pd

from . import prompts
from .llm_client import call_llm, parse_json_response

OVERALL_CONTEXT = (
    "This table records variant- and drug-level pharmacogenomic/clinical evidence: ClinVar "
    "variant pathogenicity records, Open Targets gene-disease associations, and PharmGKB "
    "drug-response annotations, merged one row per evidence record."
)


def _table_csv(df, columns=None):
    view = df[columns] if columns else df
    return view.to_csv(index=False)


def run_row_selection(question, df, model):
    prompt = prompts.SELECTOR_EXECUTOR_PROMPT.format(
        question=question,
        headers_json=list(df.columns),
        table_csv_text=_table_csv(df),
    )
    raw = call_llm(prompt, model=model, max_tokens=768)
    parsed = parse_json_response(raw)
    selected_ids = parsed.get("selected_row_ids", [])
    return df[df["record_id"].isin(selected_ids)].copy()


def run_planner(question, candidate_df, model):
    prompt = prompts.PLANNER_PROMPT.format(
        overall_context=OVERALL_CONTEXT,
        question=question,
        headers_json=list(candidate_df.columns),
        candidate_row_count=len(candidate_df),
        candidate_preview_json=candidate_df.head(10).to_json(orient="records"),
    )
    raw = call_llm(prompt, model=model, max_tokens=1024)
    return parse_json_response(raw)


def run_final_execution(candidate_df, plan, model):
    relevant_cols = [c for c in plan.get("relevant_columns", []) if c in candidate_df.columns]
    if "record_id" not in relevant_cols:
        relevant_cols = ["record_id"] + relevant_cols
    view = candidate_df[relevant_cols] if relevant_cols else candidate_df
    prompt = prompts.PLAN_EXECUTOR_PROMPT.format(
        plan_json=plan,
        candidate_table_csv=_table_csv(view),
    )
    raw = call_llm(prompt, model=model, max_tokens=2048)
    return parse_json_response(raw)


def run_scope(question, df, model="qwen3-32b"):
    """Full three-stage SCoPE pipeline for one question. Returns row-aligned predictions dict."""
    candidate_df = run_row_selection(question, df, model)
    if candidate_df.empty:
        return {"predictions": []}
    plan = run_planner(question, candidate_df, model)
    result = run_final_execution(candidate_df, plan, model)
    result["_plan"] = plan  # kept for error analysis / debugging, stripped before scoring
    return result
