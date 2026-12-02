# Document intelligence (`documents`)

**Business problem.** Much claims information lives only in notes and wordings: litigation status,
counsel appointment, coverage reservations, cause of loss, relevant clauses.

**Mathematical formulation.** (i) Rule-based extraction: regex lexicon. (ii) Cause classification:
TF-IDF word (1–2) and character (3–5) n-grams with multinomial logistic regression, trained on
noisy structured codes. (iii) Retrieval: TF-IDF cosine similarity between claim text and clause
title, text and themes, restricted to the policy's or line's clauses.

**Modelling assumptions.** The synthetic notes are templated, so real notes would be noisier. The
training labels are the imperfect structured codes; evaluation uses the true cause.

**Implementation.** `extract_note_facts`, `extract_claim_facts`, `keyword_baseline`,
`CauseClassifier`, `ClauseRetriever`.

**Validation.** Snapshot: litigation flag precision 0.99 / recall 0.93; coverage reservation
1.00 / 0.98. Cause accuracy: 81% for structured codes, 58% for keyword rules, 92% for the
TF-IDF classifier (higher than the noisy labels it was trained on). Clause retrieval hit@3 is
0.64, which leaves room for dense retrieval and re-ranking.

**Operational integration.** Back-fill "unknown" cause codes with confidence scores, queue
disagreements for data-quality review, derive text features for triage and reserving, and supply
retrieval for the LLM module.

**Limitations.** English only, no OCR or PDF parsing, no named-entity recognition. Regexes are
brittle to new phrasing.

**Commercial value.** Better peril MI, accumulation monitoring and recovery identification, plus
faster file review.
