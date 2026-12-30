# JumiaAssist

Independent academic prototype of a bilingual, evidence-grounded customer support assistant based on publicly available Jumia Egypt Help Center content.

This project is not affiliated with, endorsed by, or deployed for Jumia. It cannot access orders, accounts, payments, or delivery status.

## Status

Complete and deployed: bilingual RAG over 13 official Jumia Egypt Help Center
source files (55 chunks), with a Streamlit app, dense retrieval
(multilingual-e5-small), a TF-IDF baseline, and Gemini generation.

Development set (8 answerable questions, used for tuning):
- Dense retrieval: Recall@3 = 1.000 (8/8), MRR = 1.000
- Lightweight TF-IDF baseline: Recall@3 = 1.000 (8/8), MRR = 0.812

Held-out test set (31 frozen questions, never used for tuning):
Hit@3 17/21 exact source (21/21 including equivalent Arabic/English source),
correct abstention 8/10 including model abstention. See Results below.

Known source discrepancy: Cairo/Giza Standard Shipping is 2-3 business days on the
English delivery page and 2-4 business days on the Arabic version. Both values are
kept in the corpus with attribution.

## Architecture

- Python
- Streamlit
- `intfloat/multilingual-e5-small` embeddings through Sentence Transformers
- NumPy cosine similarity for dense retrieval
- Pure Python TF-IDF lexical baseline
- Gemini API through the official `google-genai` SDK

## Local setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/build_index.py
python scripts/query.py "How do I return an item?" --method dense
python scripts/query.py "How do I return an item?" --method tfidf
```

Set `GEMINI_API_KEY` in the environment locally or in Streamlit secrets when deployed. Never commit a real key.

## Results

Development set (8 answerable questions, used for tuning):
Dense Recall@3 1.000, MRR 1.000. TF-IDF baseline Recall@3 1.000, MRR 0.812.

Held-out test set (31 frozen questions, never used for tuning; see
`data/evaluation/RUBRIC.md` and `final_results.csv`):

| Metric | Result |
| --- | --- |
| Retrieval Hit@3 (exact expected source) | 17/21 |
| Retrieval Hit@3 (incl. equivalent Arabic/English source) | 21/21 |
| Correct abstention (guards/threshold) | 6/10 |
| Correct abstention (incl. model abstention) | 8/10, remaining 2 hit HTTP 429 |
| Conflict attribution (Cairo shipping) | Correct in completion run |

The original run hit the Gemini free-tier rate limit (HTTP 429) on 4 questions.
A separate completion run after a pause answered all 4 correctly, including the
conflicting-evidence question with per-language attribution. Details:
`data/evaluation/completion_run.md`.

Generation model: `gemini-3.5-flash-lite` (configurable via `GEMINI_MODEL`).
`gemini-helium` was measured first: one ~70s success and two HTTP 503 failures.

Known limitations: small corpus (13 sources, 55 chunks); pattern-based scope
guards can miss paraphrases; free-tier Gemini rate limits; delivery and
home-pickup windows differ between Arabic and English source pages and are
reported with attribution rather than resolved.
