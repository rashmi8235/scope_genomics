"""
Builds the genomics evidence table used as the benchmark input, analogous to SCoPE's
clinical-trial table (Table 1 in the paper).

Pulls from three free, public sources and merges into one row-per-evidence-record table:
  - Open Targets GraphQL API   -> gene <-> disease association metadata
  - NCBI ClinVar (E-utilities) -> variant-level pathogenicity text, review status, consequence
  - PharmGKB clinical annotations (public TSV download) -> drug-response free text, evidence level

Run in an environment that can reach these hosts (Kaggle / Colab / local) -- this chat sandbox's
network egress does not include them.

Usage:
    python build_table.py --genes BRCA1 BRCA2 EGFR TP53 KRAS --out genomics_table.csv
"""
import argparse
import io
import time
import zipfile
import requests
import pandas as pd
from tqdm import tqdm

OPEN_TARGETS_URL = "https://api.platform.opentargets.org/api/v4/graphql"
CLINVAR_ESEARCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
CLINVAR_ESUMMARY = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"
PHARMGKB_CLINICAL_ANN_ZIP = "https://api.pharmgkb.org/v1/download/file/data/clinicalAnnotations.zip"


# ---------------------------------------------------------------------------
# Open Targets: gene -> disease associations
# ---------------------------------------------------------------------------
OT_QUERY = """
query GeneDiseaseAssoc($geneSymbol: String!) {
  search(queryString: $geneSymbol, entityNames: ["target"]) {
    hits {
      id
      object {
        ... on Target {
          id
          approvedSymbol
          associatedDiseases {
            rows {
              disease { id name }
              score
            }
          }
        }
      }
    }
  }
}
"""

def fetch_open_targets(gene_symbols, top_n_diseases=5):
    records = []
    for gene in tqdm(gene_symbols, desc="Open Targets"):
        resp = requests.post(
            OPEN_TARGETS_URL,
            json={"query": OT_QUERY, "variables": {"geneSymbol": gene}},
            timeout=30,
        )
        resp.raise_for_status()
        hits = resp.json().get("data", {}).get("search", {}).get("hits", [])
        for hit in hits:
            obj = hit.get("object") or {}
            if obj.get("approvedSymbol") != gene:
                continue
            rows = (obj.get("associatedDiseases") or {}).get("rows", [])
            for row in rows[:top_n_diseases]:
                records.append({
                    "gene_symbol": gene,
                    "ensembl_gene_id": obj.get("id"),
                    "disease_name": row["disease"]["name"],
                    "efo_id": row["disease"]["id"],
                    "ot_score": row.get("score"),
                })
            break  # first exact-symbol hit only
        time.sleep(0.2)
    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# ClinVar: variant-level pathogenicity text
# ---------------------------------------------------------------------------
def fetch_clinvar_for_gene(gene_symbol, retmax=20):
    search = requests.get(
        CLINVAR_ESEARCH,
        params={"db": "clinvar", "term": f"{gene_symbol}[gene]", "retmax": retmax, "retmode": "json"},
        timeout=30,
    )
    search.raise_for_status()
    ids = search.json().get("esearchresult", {}).get("idlist", [])
    if not ids:
        return []
    summary = requests.get(
        CLINVAR_ESUMMARY,
        params={"db": "clinvar", "id": ",".join(ids), "retmode": "json"},
        timeout=30,
    )
    summary.raise_for_status()
    result = summary.json().get("result", {})
    records = []
    for vid in ids:
        item = result.get(vid, {})
        if not item:
            continue
        germline = item.get("germline_classification", {}) or {}
        records.append({
            "variant_id": vid,
            "gene_symbol": gene_symbol,
            "hgvs_c": (item.get("variation_set") or [{}])[0].get("cdna_change", ""),
            "hgvs_p": (item.get("variation_set") or [{}])[0].get("aa_change", ""),
            "consequence_type": (item.get("molecular_consequence_list") or [""])[0],
            "clinvar_significance_text": germline.get("description", ""),
            "review_status_text": germline.get("review_status", ""),
            "gnomad_allele_frequency": None,  # left for manual/gnomAD-API enrichment
            "pubmed_ids": ";".join(item.get("supporting_submissions", {}).get("scv", []) or []),
        })
    return records


def fetch_clinvar(gene_symbols):
    all_records = []
    for gene in tqdm(gene_symbols, desc="ClinVar"):
        all_records.extend(fetch_clinvar_for_gene(gene))
        time.sleep(0.4)  # be polite to NCBI (max ~3 req/sec without an API key)
    return pd.DataFrame(all_records)


# ---------------------------------------------------------------------------
# PharmGKB: drug-response annotation text
# ---------------------------------------------------------------------------
def fetch_pharmgkb_clinical_annotations(gene_symbols):
    resp = requests.get(PHARMGKB_CLINICAL_ANN_ZIP, timeout=60)
    resp.raise_for_status()
    zf = zipfile.ZipFile(io.BytesIO(resp.content))
    tsv_name = [n for n in zf.namelist() if n.endswith(".tsv")][0]
    df = pd.read_csv(zf.open(tsv_name), sep="\t")
    df = df[df["Gene"].isin(gene_symbols)] if "Gene" in df.columns else df
    keep_cols = {
        "Gene": "gene_symbol",
        "Drug(s)": "drug_name",
        "Phenotype Category": "phenotype_category",
        "Level of Evidence": "pharmgkb_evidence_level",
        "Summary": "pharmgkb_annotation_text",
        "PMIDs": "pubmed_ids",
    }
    available = {k: v for k, v in keep_cols.items() if k in df.columns}
    df = df[list(available.keys())].rename(columns=available)
    return df


# ---------------------------------------------------------------------------
# Merge
# ---------------------------------------------------------------------------
def build_table(gene_symbols, out_path):
    ot_df = fetch_open_targets(gene_symbols)
    cv_df = fetch_clinvar(gene_symbols)
    pg_df = fetch_pharmgkb_clinical_annotations(gene_symbols)

    # left join clinvar variants onto open-targets gene/disease rows, then left join pharmgkb
    merged = cv_df.merge(ot_df, on="gene_symbol", how="left", suffixes=("", "_ot"))
    merged = merged.merge(pg_df, on="gene_symbol", how="left", suffixes=("", "_pgkb"))
    merged.insert(0, "record_id", range(1, len(merged) + 1))
    merged.to_csv(out_path, index=False)
    print(f"Wrote {len(merged)} rows, {merged.shape[1]} columns -> {out_path}")
    return merged


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--genes", nargs="+", default=[
        "BRCA1", "BRCA2", "EGFR", "TP53", "KRAS", "ALK", "PIK3CA",
        "CYP2D6", "CYP2C19", "TPMT", "DPYD", "VKORC1", "SLCO1B1",
    ])
    parser.add_argument("--out", default="genomics_table.csv")
    args = parser.parse_args()
    build_table(args.genes, args.out)
