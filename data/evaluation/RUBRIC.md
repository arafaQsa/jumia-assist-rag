# Final Evaluation Rubric

Frozen test set: `test_questions.csv` (31 questions, SHA-256 in `FROZEN.md`).
The test set was not used to tune chunking, thresholds, prompts, guards, or model
selection. All tuning used the development set only.

Metrics are reported separately, never collapsed into one accuracy number:

- **Retrieval Hit@3**: expected supporting source appears in the top 3 retrieved chunks.
- **Answer correctness**: generated claims are supported by the retrieved evidence and
  match the reference answer (manual review per question).
- **Correct abstention rate**: unanswerable and live-data questions are refused
  (scope guard, evidence threshold, or model abstention) instead of answered.
- **Conflict attribution accuracy**: conflicting source values are both presented with
  correct source/language attribution.
- **Citation support rate**: cited sources actually support the claims made.
- **Latency**: retrieval time and generation time recorded separately per question.

Per-question results are saved to `final_results.csv` with expected behavior, actual
behavior, retrieved sources, outcome, and failure category. Original results are
reported transparently, including failures; any post-evaluation fix is reported as a
separate run, not a replacement.
