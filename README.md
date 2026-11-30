# Access-A-Ride Docs Q&A

Ask questions about NYC Access-A-Ride (paratransit) rules and oversight, and get short answers that quote their sources. The assistant reads six public documents: the 2024 rider guide, the federal ADA paratransit rules, and four city and state audits. Code checks that every quote the model gives really appears in the passage it cites.

> **How late can I cancel a trip without a penalty?**
> You can cancel up to two hours before your scheduled pickup time. Cancelling later counts as a late cancellation.
> ✅ "must be cancelled no later than two hours before the scheduled pickup time" (Guide to Access-A-Ride, page 37)

## Results

33 gold questions, hybrid retrieval, 6 passages per question, Claude Haiku 5.5:

| | |
|---|---|
| Correct answers | 31 / 33 (94%) |
| Unanswerable questions correctly declined | 3 / 3 |
| Answers where every quote was found in its source | 90% |
| Quotes not found in the cited passage | 1 of 50 |

Retrieval alone, before any LLM call (30 answerable questions):

| Method | Gold passage in top 6 | MRR |
|---|---|---|
| BM25 (keywords) | 83% | 0.65 |
| Dense (bge-small embeddings) | 87% | 0.63 |
| Hybrid (reciprocal rank fusion) | 90% | 0.73 |

Both wrong answers come from retrieval. "How much does a trip cost?" never reaches the fare page, because the guide words it as "AAR fares are the same as the full fare". In both cases the model said the passages did not contain the answer and did not guess.

## How it works

```
question → BM25 + embeddings → top 6 passages → Claude (JSON: answer, citations[chunk id, quote])
                                                     → code checks each quote against its passage
```

| File | What it does |
|---|---|
| `src/transit_docs_rag/ingest.py` | Splits each PDF page or regulation section into 200-word chunks that keep their page or § number |
| `src/transit_docs_rag/retrieve.py` | BM25, local dense embeddings (fastembed, no API) and hybrid fusion |
| `src/transit_docs_rag/answer.py` | One Claude call with structured output, then quote verification |
| `src/transit_docs_rag/evaluate.py` | Retrieval hit@k and MRR, answer correctness, grounding |
| `evals/gold.yaml` | 33 questions with gold passages and answer patterns |
| `app.py` | Streamlit app that shows each quote with a verified badge and a link to the source |

## Documents

| Document | Source |
|---|---|
| Guide to Access-A-Ride Paratransit Service (MTA, 2024) | [mta.info](https://www.mta.info/document/115671) |
| 49 CFR Part 37 Subpart F, ADA complementary paratransit | [eCFR](https://www.ecfr.gov/current/title-49/subtitle-A/part-37/subpart-F) |
| NYC Comptroller MJ17-086A, AAR complaint handling (2018) | [comptroller.nyc.gov](https://comptroller.nyc.gov/wp-content/uploads/documents/MJ17_086A.pdf) |
| NYC Comptroller 7S11-129F, vendor contracts follow-up (2012) | [comptroller.nyc.gov](https://comptroller.nyc.gov/wp-content/uploads/documents/7S11_129F.pdf) |
| NYS Comptroller 2012-S-12, accident claims | [osc.ny.gov](https://www.osc.ny.gov/files/audits/2017-12/sga-2014-12s12.pdf) |
| NYS Comptroller 2015-S-17, call-center contractor | [osc.ny.gov](https://www.osc.ny.gov/files/audits/2018-01/SGA-2017-15s17.pdf) |

The audits are several years old, so the app is a demo of the method. Riders should check current rules with AAR.

## Run it

Requires [uv](https://docs.astral.sh/uv/) and either the `claude` command logged in with a Claude subscription, or an Anthropic API key in `.env` (see `.env.example`).

```bash
uv sync
uv run pytest -q                                      # 38 offline tests
uv run python -m transit_docs_rag.evaluate --retrieval-only   # free
uv run python -m transit_docs_rag.evaluate --methods hybrid   # 33 Claude calls
uv run streamlit run app.py
```

The first run downloads the embedding model (about 65 MB).

## Author

Ajay Sharma, data analyst at MTA NYC Transit Paratransit. Built only from public documents.
