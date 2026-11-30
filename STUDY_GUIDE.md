# Study guide: Access-A-Ride Docs Q&A

Goal: explain every step in an interview and change it yourself. Read it with the code open.

## 1. RAG in BI terms

RAG (retrieval-augmented generation) means: search first, then let the model answer only from what the search returned. It is the same split you use in reporting. The query decides which rows go into the visual, and the visual only shows those rows. Here, retrieval decides which passages Claude sees, and Claude may only use those passages.

| Term | Plain meaning |
|---|---|
| Chunk | A 200-word slice of a page, tagged with document and page. The unit that gets retrieved and cited. |
| BM25 | Keyword scoring, like a smarter Ctrl+F. Strong on exact terms: "$395,925", "§ 37.131". |
| Embedding | A list of 384 numbers that captures meaning, so "cancel" and "call off" end up close together. |
| Dense retrieval | Rank chunks by how close their embedding is to the question's embedding. |
| Hybrid / RRF | Run both searches, then add up 1/(60 + rank) from each list. Chunks that rank well in both rise to the top. |
| hit@k, MRR | Did a correct passage reach the top k? MRR rewards it for being near the top: rank 1 scores 1, rank 2 scores 0.5. |
| Grounding | Every claim is backed by a quote that really exists in the source. |

## 2. One question, step by step

*"How late can I cancel a trip?"*

1. `retrieve.py` scores all 310 chunks with BM25 and with embeddings, then fuses the two rankings. Page 37 of the guide comes out on top.
2. `answer.py` sends the top 6 chunks, each labeled with its id, to Claude. The JSON schema forces this reply shape: `answerable`, `answer`, and `citations`, each a chunk id with a quote.
3. `quote_in()` lowercases both texts, strips punctuation, and checks that the quote is a substring of the cited chunk. This check is code, so the model cannot talk its way past it.
4. The app shows a ✅ for each verified quote and a ⚠️ when a quote is not found.

## 3. What the eval taught us

- Hybrid retrieval beat each method alone: 90% hit@6 against 83% and 87%. BM25 wins on numbers and section labels, embeddings win on paraphrases.
- The model declined rather than guessed whenever the passages lacked the answer. That held on all 3 unanswerable questions and on both retrieval misses.
- One "failure" was the grader's fault. The audit says "more than 400 percent", the model computed 409% from the audit's own table, and the first gold pattern only accepted "400". Read every failure before trusting a score.

## 4. Things to try

1. Fix the fare miss with query rewriting: ask Claude to rewrite the question in the documents' vocabulary ("cost" becomes "fare") before searching. Re-run the eval and see whether anything else breaks.
2. Change `WORDS` in `ingest.py` to 100, then 400. Re-run `--retrieval-only`. Smaller chunks give more precise citations; bigger chunks carry more context.
3. Add a document. The MTA Board's Transit Committee books have monthly paratransit reports. Write 5 gold questions for it first, then ingest it.
4. Run `--methods bm25 dense hybrid` and compare answer accuracy, not just retrieval.

## 5. Interview questions

**Why not paste all the documents into the prompt?** These ones would fit (about 35k words). A real document set would not, and answers are cheaper and easier to cite when the model sees 6 relevant passages instead of everything. The retrieval eval also shows exactly where a wrong answer started.

**How do you stop hallucinations?** Three layers. The prompt allows only the given passages. The schema forces a citation with a quote for each claim. Code then checks every quote against its source. The eval tracks the grounding rate (90%) and declined answers on purpose with unanswerable questions.

**Why local embeddings?** No API key, no per-call cost, and documents never leave the machine. That matters for internal agency documents. bge-small runs on a laptop CPU.

**How would you run this at a transit agency?** Index the internal policy manuals, contracts and board reports. Re-index when a document changes. Log every question with its answer and citations. Grow the gold set from questions staff actually ask, and re-run the eval before every change.
