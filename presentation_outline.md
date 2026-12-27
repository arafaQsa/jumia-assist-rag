# JumiaAssist — 10-Minute Presentation Outline

Live app: https://jumia-assist-rag.streamlit.app/
Repo: https://github.com/arafaQsa/jumia-assist-rag

## 1. Problem (1 min)
- Customer support questions repeat: returns, refunds, delivery, payments.
- Generic chatbots invent policy details. Goal: answers grounded only in
  official public Help Center content, in Arabic, Egyptian Arabic, and English.
- Independent academic prototype; no access to orders, accounts, or live prices.

## 2. Data (2 min)
- 13 official Jumia Egypt source files (Arabic + English), accessed 2026-12-27.
- Section-aware chunking: 55 chunks with source URL, section, language,
  access date, content hash.
- Evidence integrity: two Arabic/English discrepancies preserved with
  attribution (Cairo standard shipping 2-3 vs 2-4 business days; home pickup
  2-5 vs 1-3 business days). The assistant reports both, never merges.

## 3. Approach and metrics (3 min)
- Dense retrieval: multilingual-e5-small (384-dim, query/passage prefixes),
  NumPy cosine. Baseline: pure-Python TF-IDF.
- Abstention layers: deterministic scope guards (live order/account/price),
  evidence threshold as diagnostic only, strict evidence-only prompt with
  citations and conflict attribution.
- Generation: Gemini gemini-3.5-flash-lite (configurable). Helium measured
  first: ~70s success + two HTTP 503, so switched on evidence.
- Development set: Dense Recall@3 1.000, MRR 1.000; TF-IDF Recall@3 1.000,
  MRR 0.812.
- Held-out test set: 31 frozen questions, never used for tuning.
  Hit@3 17/21 exact source, 21/21 including equivalent Arabic/English source.
  Correct abstention 8/10 in original run (2 hit Gemini free-tier HTTP 429);
  completion run answered the 4 rate-limited questions correctly, including
  conflict attribution.

## 4. Live demo (3 min)
- Arabic: return within 14 days, excluded categories, factory seal.
- English: cash on delivery unavailable below 100 EGP / above 20,000 EGP.
- Abstention: "Where is my order?" is refused with guidance to Account > Orders.
- Conflict: Cairo standard shipping shows both values with attribution.
- Invite a fresh question from the audience.

## 5. Limitations and next step (1 min)
- Small corpus; pattern guards can miss paraphrases; free-tier rate limits
  (HTTP 429 observed); cold start on free hosting.
- Next: larger corpus, hybrid retrieval, guard paraphrase tests, paid quota
  or cached answers for demo reliability.
