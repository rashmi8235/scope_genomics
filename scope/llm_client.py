"""
Thin wrapper around Groq's OpenAI-SDK-compatible free-tier API.
Handles the free tier's per-model rate limits (roughly 30 RPM / ~1000 RPD on the 70B+/120B class
models as of mid-2026) with exponential backoff on HTTP 429.

Set GROQ_API_KEY as an environment variable before use.
"""
import json
import os
import time

import requests

GROQ_BASE_URL = "https://api.groq.com/openai/v1/chat/completions"

# Maps the paper's three backbone families to their closest free-tier Groq equivalents.
# NOTE: qwen3-32b and llama-3.3-70b-versatile were deprecated by Groq on 2026-06-17 (both
# return HTTP 404 "model not found" if called). Use the replacements below instead.
MODEL_MAP = {
    "qwen3": "qwen/qwen3.6-27b",
    "gpt-oss": "openai/gpt-oss-120b",
    "gpt-oss-small": "openai/gpt-oss-20b",
    "llama-3.3": "openai/gpt-oss-120b",  # Groq's recommended replacement, no llama-3.3 equivalent left
}


def call_llm(prompt, model="qwen/qwen3.6-27b", max_tokens=2048, temperature=0.0, max_retries=5):
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("Set GROQ_API_KEY as an environment variable first.")

    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": 1.0,
    }

    # Suppress reasoning tokens where possible -- our prompts need clean JSON output, not a
    # visible <think> block, and reasoning tokens burn through the free-tier daily token budget
    # fast across hundreds of pipeline calls. See https://console.groq.com/docs/reasoning.
    if "qwen" in model:
        payload["reasoning_effort"] = "none"  # fully disables reasoning tokens for Qwen3.6
    elif "gpt-oss" in model:
        payload["reasoning_effort"] = "low"   # gpt-oss has no "none"; "low" minimizes it
        payload["include_reasoning"] = False  # strips reasoning field from the response

    for attempt in range(max_retries):
        resp = requests.post(GROQ_BASE_URL, headers=headers, json=payload, timeout=60)
        if resp.status_code == 429:
            wait = int(resp.headers.get("retry-after", 2 ** attempt))
            time.sleep(wait)
            continue
        resp.raise_for_status()
        content = resp.json()["choices"][0]["message"]["content"]
        return content
    raise RuntimeError(f"Exceeded retries for model={model}")


def parse_json_response(raw_text):
    """LLMs occasionally wrap JSON in markdown fences, a <think> block, or add stray text; strip defensively."""
    text = raw_text.strip()

    # strip <think>...</think> reasoning block if present (belt-and-suspenders: reasoning_effort
    # should already suppress this, but keep the strip in case a model still emits one)
    if "<think>" in text and "</think>" in text:
        text = text.split("</think>", 1)[1].strip()

    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:]
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start != -1 and end != -1:
            return json.loads(text[start:end + 1])
        raise
