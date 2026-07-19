# Genomics Table Schema

Analogue of SCoPE's clinical-trial table (Table 1 in the paper: 159 rows x 32 columns, one row per
trial-arm evidence record). Here, one row = one (variant, gene, disease, drug) evidence record.

## Visible columns (always shown to the model at inference time)

| Column                  | Source        | Description                                              |
|--------------------------|--------------|------------------------------------------------------------|
| record_id                | generated     | row id, analogous to SCoPE's `__rowid__`                   |
| gene_symbol               | Open Targets  | HGNC gene symbol                                            |
| ensembl_gene_id           | Open Targets  | Ensembl gene id                                              |
| disease_name              | Open Targets  | associated disease/trait name                               |
| efo_id                    | Open Targets  | disease ontology id                                          |
| variant_id                | ClinVar       | rsID or ClinVar VariationID                                  |
| hgvs_c                    | ClinVar       | coding-sequence HGVS notation                                |
| hgvs_p                    | ClinVar       | protein-level HGVS notation                                  |
| consequence_type          | ClinVar       | raw sequence-ontology consequence (e.g. `missense_variant`)  |
| clinvar_significance_text | ClinVar       | free-text clinical significance (evidence field for pathogenicity_class) |
| review_status_text        | ClinVar       | free-text review status (evidence field for is_high_confidence) |
| gnomad_allele_frequency   | ClinVar/gnomAD| continuous allele frequency (evidence field for frequency_bucket) |
| drug_name                 | PharmGKB      | drug implicated in the annotation                            |
| pharmgkb_annotation_text  | PharmGKB      | free-text annotation (evidence field for drug_response_direction, requires_dose_adjustment) |
| pharmgkb_evidence_level   | PharmGKB      | raw evidence level string, e.g. "1A", "3"                    |
| phenotype_category        | PharmGKB      | Efficacy / Toxicity / Dosage / Metabolism / PK-PD             |
| pubmed_ids                 | ClinVar/PharmGKB | supporting citations                                       |

## Hidden target fields (withheld at inference time, used only for scoring — mirrors SCoPE's
withheld `Class of ICI` / `Added Agents` fields)

| Target field              | Answer type | Derived from                | Rule sketch |
|-----------------------------|------------|------------------------------|-------------|
| pathogenicity_class         | string     | clinvar_significance_text    | normalize into {Benign, Likely benign, VUS, Likely pathogenic, Pathogenic} |
| is_high_confidence           | boolean    | review_status_text           | true if "reviewed by expert panel" / "practice guideline"; false if "no assertion" / single submitter |
| variant_consequence_category | string     | consequence_type             | normalize into {missense, nonsense, frameshift, splice, synonymous, other} |
| frequency_bucket             | string     | gnomad_allele_frequency       | bucket into {rare (<0.001), low-frequency (0.001-0.01), common (>0.01)} |
| drug_response_direction      | string     | pharmgkb_annotation_text      | classify into {increased, decreased, no_effect} |
| requires_dose_adjustment     | boolean    | pharmgkb_annotation_text      | true if annotation text recommends dose change |
| evidence_tier                | string     | pharmgkb_evidence_level        | normalize raw level string into {strong (1A/1B), moderate (2A/2B), weak (3/4)} |
| disease_category             | string     | disease_name                  | coarse grouping, e.g. oncology / cardiovascular / neurological / metabolic / other |

This gives the same answer-type diversity as SCoPE (string, boolean, list via multi-drug rows,
null-only for rows with no PharmGKB match) and mirrors two categories the paper flagged as its
weakest (bucketing -> `frequency_bucket`; metadata normalization -> `evidence_tier`), so this
benchmark can directly re-test those failure modes in a new domain.
