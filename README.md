# SCoPE-Genomics: Testing Domain Generalization of Planner-Executor Table Reasoning

Extension of CoRAL-ASU/SCoPE (Roy Chowdhury et al., 2026) to a pharmacogenomics/variant-pathogenicity
table, to test whether the planner-executor gains reported on oncology clinical-trial tables transfer
to a structurally different biomedical domain, using entirely free resources.

## Why this experiment

The SCoPE paper's own Limitations section states:

> "...our benchmark is confined to a single clinical-trial table setting in oncology... broader
> studies across additional clinical domains, schemas, & larger real-world evidence tables would be
> needed to fully establish generality."

This project builds an analogous benchmark from public genomics/pharmacogenomics sources, runs
SCoPE's *exact* pipeline (row selection -> structured planning -> row-level execution) unmodified,
and checks two things:

1. Does the F1 / Row-Jaccard / Fowlkes-Mallows gain over zero-shot and CoT baselines reproduce?
2. Do the same weak spots the paper found (bucketing/discretization, metadata normalization)
   reappear in genomics, or are they oncology-specific artifacts?

## Data sources (all free, no login required for bulk data)

- **Open Targets GraphQL API** (`https://api.platform.opentargets.org/api/v4/graphql`) — gene-disease
  association evidence, target/disease metadata. (Same API used in the IIT Patna disease-gene pipeline.)
- **ClinVar via NCBI E-utilities** (`eutils.ncbi.nlm.nih.gov`) — variant-level clinical significance
  text, review status, consequence type. This is the analogue of SCoPE's "endpoint text" / "treatment
  regimen" free-text evidence fields.
- **PharmGKB clinical annotations** (`https://www.pharmgkb.org/downloads`, public TSV/zip, no auth) —
  drug-gene-phenotype annotation text, evidence level. Analogue of SCoPE's control-arm / add-on-agent
  free text.

## LLM backbones (all free tier, no GPU required)

Groq free tier (`https://console.groq.com`, OpenAI-SDK compatible, no credit card):
- `qwen3-32b` (stand-in for the paper's Qwen3 backbone)
- `openai/gpt-oss-120b` and `openai/gpt-oss-20b` (paper's gpt-oss backbone)
- `llama-3.3-70b-versatile` / successor `qwen3.6-27b` (paper's Llama-3.3 backbone)

Get a free key at console.groq.com and set `GROQ_API_KEY` as an environment variable.
Rate limits are modest (roughly 1,000 requests/day on the 70B-class models) so batch runs need
simple backoff/retry, already implemented in `scope/llm_client.py`.

## Pipeline

```
data/build_table.py        -> data/genomics_table.csv + genomics.sqlite
questions/seed_questions.json  -> hand-authored seed questions (expand this file)
questions/augment.py       -> programmatic atomic-edit augmentation to ~500+ questions
scope/pipeline.py          -> SCoPE row-selection -> planner -> executor (uses scope/prompts.py)
scope/baselines.py         -> zero-shot / few-shot / CoT baselines
eval/metrics.py            -> Table F1, Row Jaccard, Fowlkes-Mallows
eval/run_eval.py           -> orchestrates everything, writes results/*.csv + error analysis
```

## Run order

```bash
pip install -r requirements.txt
export GROQ_API_KEY=your_key_here

python data/build_table.py              # builds the table (run once, cache to disk)
python questions/augment.py             # expands seed_questions.json -> questions/full_questions.json
python eval/run_eval.py --model qwen3-32b --method scope
python eval/run_eval.py --model qwen3-32b --method zero_shot
python eval/run_eval.py --model qwen3-32b --method cot
# repeat --model for gpt-oss-120b, llama-3.3-70b-versatile
python eval/run_eval.py --report          # aggregates results/*.jsonl into a comparison table
```

## Where this environment cannot help directly

This chat sandbox cannot reach `api.platform.opentargets.org`, `eutils.ncbi.nlm.nih.gov`,
`pharmgkb.org`, or `api.groq.com` (network egress is restricted to dev/package domains only), so the
scripts below are written and ready but need to be **run in your own environment** (Kaggle notebook,
Colab, or local machine) where those hosts are reachable — the same setup you already use for the
MambaVision/Kaggle work.
