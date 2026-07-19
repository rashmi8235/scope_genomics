"""Zero-shot / few-shot / CoT baselines (paper Appendix A.2), for comparison against SCoPE."""
from . import prompts
from .llm_client import call_llm, parse_json_response


def run_zero_shot(question, df, model):
    prompt = prompts.ZERO_SHOT_PROMPT.format(
        question=question, table_csv_text=df.to_csv(index=False)
    )
    raw = call_llm(prompt, model=model, max_tokens=2048)
    return parse_json_response(raw)


def run_few_shot(question, df, model):
    prompt = prompts.FEW_SHOT_PROMPT.format(
        question=question, table_csv_text=df.to_csv(index=False)
    )
    raw = call_llm(prompt, model=model, max_tokens=2048)
    return parse_json_response(raw)


def run_cot(question, df, model, source_column=""):
    prompt = prompts.COT_PROMPT.format(
        question=question, table_csv_text=df.to_csv(index=False), source_column=source_column
    )
    raw = call_llm(prompt, model=model, max_tokens=2048)
    return parse_json_response(raw)


BASELINE_FNS = {
    "zero_shot": run_zero_shot,
    "few_shot": run_few_shot,
    "cot": run_cot,
}
