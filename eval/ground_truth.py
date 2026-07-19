"""
Deterministic row-level ground-truth derivation, mirroring SCoPE paper Section 2.1:

    "we apply a deterministic row-level reasoning function f to each row to produce the
     ground-truth target value y_i = f(r_i[c_src])"

Each function below is f for one target_field. These are intentionally simple rule-based
normalizers (regex / keyword matching), not LLM calls -- ground truth must be independent of any
model under test, exactly as in the original paper.
"""
import re


def _pathogenicity_class(text):
    if not isinstance(text, str) or not text.strip():
        return None
    t = text.lower()
    if "likely pathogenic" in t:
        return "Likely pathogenic"
    if "pathogenic" in t:
        return "Pathogenic"
    if "likely benign" in t:
        return "Likely benign"
    if "benign" in t:
        return "Benign"
    if "uncertain" in t or "vus" in t:
        return "VUS"
    return None


def _is_high_confidence(text):
    if not isinstance(text, str) or not text.strip():
        return None
    t = text.lower()
    if "practice guideline" in t or "reviewed by expert panel" in t:
        return True
    if "no assertion" in t or "single submitter" in t:
        return False
    return "multiple submitters" in t  # conflicting or concordant multi-submitter counts as True


def _variant_consequence_category(text):
    if not isinstance(text, str) or not text.strip():
        return None
    t = text.lower()
    mapping = [
        ("missense", "missense"),
        ("nonsense", "nonsense"),
        ("stop_gained", "nonsense"),
        ("frameshift", "frameshift"),
        ("splice", "splice"),
        ("synonymous", "synonymous"),
    ]
    for key, label in mapping:
        if key in t:
            return label
    return "other"


def _frequency_bucket(value, low=0.001, high=0.01):
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    if v < low:
        return "rare"
    if v < high:
        return "low-frequency"
    return "common"


def _drug_response_direction(text):
    if not isinstance(text, str) or not text.strip():
        return None
    t = text.lower()
    if any(k in t for k in ["increased risk", "increased exposure", "poor metabolizer",
                              "reduced clearance", "higher plasma"]):
        return "increased"
    if any(k in t for k in ["decreased", "reduced response", "rapid metabolizer",
                              "lower plasma", "reduced efficacy"]):
        return "decreased"
    return "no_effect"


def _requires_dose_adjustment(text):
    if not isinstance(text, str) or not text.strip():
        return None
    t = text.lower()
    return bool(re.search(r"dose (reduction|adjustment|increase)|adjust.*dose|lower.*dose", t))


def _evidence_tier(level):
    if not isinstance(level, str) or not level.strip():
        return None
    l = level.strip().upper()
    if l in {"1A", "1B"}:
        return "strong"
    if l in {"2A", "2B"}:
        return "moderate"
    return "weak"


DISEASE_CATEGORY_KEYWORDS = {
    "oncology": ["cancer", "carcinoma", "tumor", "tumour", "leukemia", "lymphoma", "sarcoma", "neoplasm"],
    "cardiovascular": ["cardio", "heart", "hypertension", "arrhythmia", "thrombo"],
    "neurological": ["neuro", "epilepsy", "alzheimer", "parkinson", "seizure"],
    "metabolic": ["diabetes", "metabolic", "obesity", "lipid"],
}


def _disease_category(name):
    if not isinstance(name, str) or not name.strip():
        return None
    t = name.lower()
    for category, keywords in DISEASE_CATEGORY_KEYWORDS.items():
        if any(k in t for k in keywords):
            return category
    return "other"


DERIVATION_FNS = {
    "pathogenicity_class": ("clinvar_significance_text", _pathogenicity_class),
    "is_high_confidence": ("review_status_text", _is_high_confidence),
    "variant_consequence_category": ("consequence_type", _variant_consequence_category),
    "frequency_bucket": ("gnomad_allele_frequency", _frequency_bucket),
    "drug_response_direction": ("pharmgkb_annotation_text", _drug_response_direction),
    "requires_dose_adjustment": ("pharmgkb_annotation_text", _requires_dose_adjustment),
    "evidence_tier": ("pharmgkb_evidence_level", _evidence_tier),
    "disease_category": ("disease_name", _disease_category),
}


def build_gold(question_spec, df):
    """
    Given a question spec (with gene_filter, target_field[, thresholds]) and the full table,
    returns gold predictions as [{'table_row_id': record_id, 'answer': y}], omitting rows where
    the deterministic function returns None (i.e. no ground truth derivable -- matches the
    paper's null-only answer type).
    """
    target_field = question_spec["target_field"]
    if target_field not in DERIVATION_FNS:
        return []
    src_col, fn = DERIVATION_FNS[target_field]

    subset = df[df["gene_symbol"] == question_spec["gene_filter"]]
    gold = []
    for _, row in subset.iterrows():
        if src_col not in row or row[src_col] is None or (
            isinstance(row[src_col], float) and row[src_col] != row[src_col]  # NaN check
        ):
            continue
        if target_field == "frequency_bucket":
            low, high = question_spec.get("thresholds", (0.001, 0.01))
            y = fn(row[src_col], low=low, high=high)
        else:
            y = fn(row[src_col])
        if y is None:
            continue
        gold.append({"table_row_id": int(row["record_id"]), "answer": y})
    return gold
