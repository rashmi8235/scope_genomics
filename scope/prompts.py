"""
Prompts adapted verbatim in structure from SCoPE paper Appendix A (Prompts A/B/C for the SCoPE
pipeline, Prompts D/E/F for baselines), retargeted from clinical-trial tables to the genomics
evidence table. Keeping the JSON output contracts identical to the paper is what lets us reuse the
paper's evaluation harness (row-aligned predictions) unmodified.
"""

SELECTOR_EXECUTOR_PROMPT = """You are the executor stage of a genomics evidence table reasoning system.
Your current job is only to identify which visible rows satisfy the question.
Do not derive the final answer yet.
Return ONLY valid JSON in this exact shape:
{{"selected_row_ids": [1,2,3], "selection_reason": "...", "needs_derivation": true}}
Rules:
- Use only the visible table content.
- Use the integer "record_id" values from the table.
- If no rows satisfy the question, return {{"selected_row_ids":[], "selection_reason":"...", "needs_derivation":true}}.
- Do not add explanations outside the JSON.

Question: {question}
Visible headers:
{headers_json}
Visible table (CSV):
{table_csv_text}
"""

PLANNER_PROMPT = """You are the planner stage of a genomics evidence hybrid querying system.
Overall context:
{overall_context}
Your job is to understand the essence of the question and help another model derive the answer
implied by the question for each selected row.
The answer may need classification, normalization, extraction, boolean inference, or bucketing.
Focus on what must be derived from visible source values and row context.
Return ONLY valid JSON in this exact shape:
{{
  "task_type": "derive_answer_for_selected_rows",
  "inferred_source_column": "...",
  "derived_field_description": "...",
  "answer_type": "string|boolean|number|list|object",
  "relevant_columns": ["record_id", "..."],
  "row_filter_restatement": "...",
  "derivation_rules": ["...", "..."],
  "normalization_rules": ["...", "..."],
  "output_constraints": ["...", "..."],
  "notes": "..."
}}
Guidance:
- 'inferred_source_column' should name the visible column that most likely contains the source
  evidence the executor should derive from.
- 'relevant_columns' should be a focused subset of the visible headers the executor needs.
- 'derivation_rules' should explain how to derive the target value from that source column.
- 'normalization_rules' should specify canonical labels/formatting when relevant.

Question: {question}
Visible headers:
{headers_json}
Candidate row count: {candidate_row_count}
Candidate preview JSON:
{candidate_preview_json}
"""

PLAN_EXECUTOR_PROMPT = """You are the final executor stage of a genomics evidence table reasoning system.
Use the planner plan and the visible candidate table to derive the answer for each row.
Return ONLY valid JSON in this exact shape:
{{"predictions":[{{"table_row_id": 1, "answer": ...}}]}}
- Return one prediction for each row in the candidate table.
- Use the integer "record_id" values from the candidate table as table_row_id.
- Use the planner's inferred source column and derivation rules when helpful.
- Derive the answer from visible values and visible row context.
- Do not assume the answer already appears verbatim in the table.
- Follow the planner's normalization rules whenever possible.
- Do not add explanations outside the JSON.

Planner plan:
{plan_json}
Candidate table (CSV):
{candidate_table_csv}
"""

ZERO_SHOT_PROMPT = """You are answering a table question using only the visible CSV table below.
The column "record_id" uniquely identifies each visible row.
Use only the visible table content. Do not use outside knowledge.
1. Read the question carefully.
2. Identify which rows satisfy the question's filtering conditions.
3. For each matching row, derive the answer from the visible row content when the question requires
   classification, normalization, extraction, or bucketing.
4. Return ONLY valid JSON in this exact shape:
{{"predictions":[{{"table_row_id": 1, "answer": ...}}]}}
5. Use the integer record_id values from the table as table_row_id.
6. Return one prediction for each row that satisfies the question.
7. If no rows satisfy the question, return {{"predictions":[]}}.
8. The answer may be a string, boolean, number, list, or object.
9. Do not add explanations, markdown, or any text outside the JSON object.

Question: {question}
Visible table (CSV):
{table_csv_text}
"""

COT_PROMPT = """You are an expert table reasoning agent.
The task is to answer genomics/pharmacogenomics questions using only the visible CSV table.
You MUST follow the reasoning scaffold below internally, but do NOT show your work.
Use only the visible table content. Do not use outside knowledge.

STRICT OUTPUT FORMAT:
* Return ONLY valid JSON: {{"predictions":[{{"table_row_id": 1, "answer": ...}}]}}
* Do not output any text before or after the JSON.

TABLE RULES:
* The column "record_id" uniquely identifies each visible row.
* Return one prediction for each row that satisfies the question, using record_id as table_row_id.
* If no rows satisfy the question, return {{"predictions":[]}}.

REASONING SCAFFOLD (internal only, do not reveal):
1. Normalize terms: match question terms to visible headers/values; identify filter conditions.
2. Identify intent: decide whether the answer should be copied, standardized, categorized,
   normalized, bucketed, or inferred from visible row context.
3. Map to visible columns: identify the source column most relevant for derivation: "{source_column}".
4. Select matching rows: keep only rows satisfying all conditions.
5. Derive the answer per row from visible evidence, following any normalization/bucketing implied
   by the question.
6. Emit final JSON only.

Question: {question}
Visible table (CSV):
{table_csv_text}
"""

FEW_SHOT_PROMPT = """You are answering a table question using only the visible CSV table below.
The column "record_id" uniquely identifies each visible row.
Use only the visible table content. Do not use outside knowledge.
Return ONLY valid JSON in this exact shape:
{{"predictions":[{{"table_row_id": 1, "answer": ...}}]}}
Return one prediction for each row that satisfies the question, using record_id as table_row_id.
If no rows satisfy the question, return {{"predictions":[]}}.
The answer may be a string, boolean, number, list, or object.
Do not add explanations.

Here is an example.
Question: For BRCA1 variants, classify each into a pathogenicity class (Benign, Likely benign, VUS,
Likely pathogenic, or Pathogenic) based on the ClinVar significance text.
Visible table (CSV):
record_id,gene_symbol,clinvar_significance_text
501,BRCA1,"Pathogenic; reviewed by expert panel"
502,BRCA1,"Uncertain significance"
503,BRCA1,"Likely benign"
Correct JSON:
{{"predictions":[{{"table_row_id":501,"answer":"Pathogenic"}},{{"table_row_id":502,"answer":"VUS"}},{{"table_row_id":503,"answer":"Likely benign"}}]}}

Now answer the real question.
Question: {question}
Visible table (CSV):
{table_csv_text}
"""
