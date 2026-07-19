"""
Programmatic augmentation of the seed questions, mirroring SCoPE Section 2.1's approach:

    "For each retained pair (q, s), we generate a new pair (q~, s~) = T(q, s) by applying a single
     atomic edit to the structured query, such as modifying the projection, simplifying predicates,
     swapping attribute values, relaxing thresholds, or changing the evidence field while preserving
     answerability... We keep only read-only variants that execute successfully and return non-empty
     results, then de-duplicate the resulting query patterns and rewrite each retained structured
     query into fluent natural language."

Here each seed question is a small structured spec (gene_filter, source_column, target_field,
answer_type, intent_category) rather than raw SQL, since the genomics table is simpler than SCoPE's
32-column clinical table. Atomic edits:
  1. swap_gene       -- change gene_filter to a different gene present in the table
  2. swap_threshold  -- for bucketing questions, relax/tighten the frequency thresholds
  3. swap_target     -- move to a different target_field that shares the same source_column
                         (only when a same-source alternate target is defined in TARGET_ALIASES)

Every generated variant is checked against the actual table so that only variants with a non-empty
matching row set are kept (the "execute successfully and return non-empty results" check).

Usage:
    python augment.py --seed seed_questions.json --table ../data/genomics_table.csv \
                       --out full_questions.json --target-n 500
"""
import argparse
import copy
import json
import random

import pandas as pd

TARGET_ALIASES = {
    # target_field -> list of alternate target_fields that share the same source_column
    "pathogenicity_class": [],
    "is_high_confidence": [],
    "variant_consequence_category": [],
    "evidence_tier": [],
    "frequency_bucket": [],
    "drug_response_direction": ["requires_dose_adjustment"],
    "requires_dose_adjustment": ["drug_response_direction"],
    "disease_category": [],
}

QUESTION_TEMPLATES = {
    "pathogenicity_class": "For {gene} variants, classify each into a pathogenicity class (Benign, Likely benign, VUS, Likely pathogenic, or Pathogenic) based on the ClinVar significance text.",
    "is_high_confidence": "Among {gene} rows, flag whether the ClinVar record is high-confidence based on its review status text.",
    "variant_consequence_category": "For {gene} variants, categorize the sequence-ontology consequence into missense, nonsense, frameshift, splice, synonymous, or other.",
    "drug_response_direction": "For {gene} rows with a PharmGKB annotation, determine whether the annotated drug response is increased, decreased, or has no effect relative to normal metabolizers.",
    "requires_dose_adjustment": "For {gene} rows, flag whether the PharmGKB annotation text recommends a dose adjustment.",
    "evidence_tier": "For {gene} rows, bucket the raw PharmGKB evidence level string into strong, moderate, or weak evidence tiers.",
    "frequency_bucket": "For {gene} variants, bucket the gnomAD allele frequency into rare (<{low}), low-frequency ({low}-{high}), or common (>{high}).",
    "disease_category": "For {gene} rows, group the associated disease name into a coarse disease category (oncology, cardiovascular, neurological, metabolic, or other).",
    "additional_affected_drugs": "For {gene} rows, list all drugs mentioned in the PharmGKB annotation whose response is affected, beyond the primary drug named in the row.",
}

THRESHOLD_VARIANTS = [(0.001, 0.01), (0.0005, 0.005), (0.002, 0.02), (0.001, 0.05)]


def render_question(spec):
    tmpl = QUESTION_TEMPLATES.get(spec["target_field"])
    if tmpl is None:
        return spec["question"]  # fall back to whatever text is already there
    if spec["target_field"] == "frequency_bucket":
        low, high = spec.get("thresholds", (0.001, 0.01))
        return tmpl.format(gene=spec["gene_filter"], low=low, high=high)
    return tmpl.format(gene=spec["gene_filter"])


def row_matches(row, spec, table_columns):
    if spec["gene_filter"] and row.get("gene_symbol") != spec["gene_filter"]:
        return False
    src = spec["source_column"]
    if src in table_columns and pd.isna(row.get(src)):
        return False
    return True


def has_nonempty_result(spec, df):
    if spec["gene_filter"] not in set(df["gene_symbol"].unique()):
        return False
    subset = df[df["gene_symbol"] == spec["gene_filter"]]
    src = spec["source_column"]
    if src in subset.columns:
        subset = subset[subset[src].notna()]
    return len(subset) > 0


def swap_gene(spec, genes):
    new_spec = copy.deepcopy(spec)
    new_spec["gene_filter"] = random.choice(genes)
    new_spec["question"] = render_question(new_spec)
    new_spec["edit"] = "swap_gene"
    return new_spec


def swap_threshold(spec):
    if spec["target_field"] != "frequency_bucket":
        return None
    new_spec = copy.deepcopy(spec)
    new_spec["thresholds"] = random.choice(THRESHOLD_VARIANTS)
    new_spec["question"] = render_question(new_spec)
    new_spec["edit"] = "swap_threshold"
    return new_spec


def swap_target(spec):
    alts = TARGET_ALIASES.get(spec["target_field"], [])
    if not alts:
        return None
    new_spec = copy.deepcopy(spec)
    new_spec["target_field"] = random.choice(alts)
    new_spec["question"] = render_question(new_spec)
    new_spec["edit"] = "swap_target"
    return new_spec


EDIT_FNS = [swap_gene, swap_threshold, swap_target]


def augment(seed_questions, df, target_n, seed=0):
    random.seed(seed)
    genes = sorted(df["gene_symbol"].dropna().unique().tolist())
    seen_patterns = set()
    kept = []

    def pattern_key(spec):
        return (spec["gene_filter"], spec["source_column"], spec["target_field"],
                spec.get("thresholds"))

    for q in seed_questions:
        key = pattern_key(q)
        if key not in seen_patterns:
            seen_patterns.add(key)
            kept.append(q)

    attempts = 0
    max_attempts = target_n * 20
    while len(kept) < target_n and attempts < max_attempts:
        attempts += 1
        base = random.choice(seed_questions)
        edit_fn = random.choice(EDIT_FNS)
        variant = edit_fn(base, genes) if edit_fn is swap_gene else edit_fn(base)
        if variant is None:
            continue
        if not has_nonempty_result(variant, df):
            continue
        key = pattern_key(variant)
        if key in seen_patterns:
            continue
        seen_patterns.add(key)
        variant["id"] = f"aug_{len(kept):04d}"
        kept.append(variant)

    return kept


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", default="seed_questions.json")
    parser.add_argument("--table", default="../data/genomics_table.csv")
    parser.add_argument("--out", default="full_questions.json")
    parser.add_argument("--target-n", type=int, default=500)
    args = parser.parse_args()

    with open(args.seed) as f:
        seed_questions = json.load(f)
    df = pd.read_csv(args.table)

    full = augment(seed_questions, df, args.target_n)
    with open(args.out, "w") as f:
        json.dump(full, f, indent=2)
    print(f"Seed: {len(seed_questions)}  ->  Augmented total: {len(full)}  -> {args.out}")
