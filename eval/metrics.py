"""
Grounded metrics from SCoPE paper Section 4.3, computed after one-to-one row alignment on
record_id.

Table F1  -- primary metric: how well the method recovers the correct value for the correct rows.
Row Jaccard (RJ) -- stricter overlap: intersection-over-union of GROUNDED (row, value) pairs.
Fowlkes-Mallows (FM) -- sqrt(precision * recall) over the same grounded pairs.

All three treat a prediction as "correct" only if both the row is in the gold row set AND the
predicted value matches the gold value (after light normalization), matching the paper's framing:
"errors may arise from incorrect row selection, incorrect source-field grounding, or incorrect
transformation of visible evidence."
"""
import math


def _normalize_value(v):
    if v is None:
        return None
    if isinstance(v, bool):
        return v
    if isinstance(v, list):
        return frozenset(str(x).strip().lower() for x in v)
    return str(v).strip().lower()


def _to_pred_dict(predictions):
    """predictions: list of {'table_row_id':..., 'answer':...} -> {row_id: normalized_value}"""
    return {int(p["table_row_id"]): _normalize_value(p.get("answer")) for p in predictions}


def score_question(pred_predictions, gold_predictions):
    """
    pred_predictions / gold_predictions: list of {'table_row_id':int, 'answer':...}
    Returns dict with f1, row_jaccard, fowlkes_mallows for a single question.
    """
    pred = _to_pred_dict(pred_predictions)
    gold = _to_pred_dict(gold_predictions)

    pred_rows = set(pred.keys())
    gold_rows = set(gold.keys())

    correct_rows = {r for r in (pred_rows & gold_rows) if pred[r] == gold[r]}

    tp = len(correct_rows)
    fp = len(pred_rows) - tp
    fn = len(gold_rows) - tp

    precision = tp / (tp + fp) if (tp + fp) > 0 else (1.0 if not gold_rows else 0.0)
    recall = tp / (tp + fn) if (tp + fn) > 0 else (1.0 if not pred_rows else 0.0)
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    union = len(pred_rows | gold_rows)
    row_jaccard = tp / union if union > 0 else 1.0

    fm = math.sqrt(precision * recall)

    return {"f1": f1, "row_jaccard": row_jaccard, "fowlkes_mallows": fm,
            "tp": tp, "fp": fp, "fn": fn}


def aggregate(question_scores):
    """question_scores: list of per-question score dicts -> mean of each metric (Table F1 etc.)"""
    n = len(question_scores)
    if n == 0:
        return {"f1": 0.0, "row_jaccard": 0.0, "fowlkes_mallows": 0.0, "n": 0}
    return {
        "f1": sum(s["f1"] for s in question_scores) / n * 100,
        "row_jaccard": sum(s["row_jaccard"] for s in question_scores) / n * 100,
        "fowlkes_mallows": sum(s["fowlkes_mallows"] for s in question_scores) / n * 100,
        "n": n,
    }
