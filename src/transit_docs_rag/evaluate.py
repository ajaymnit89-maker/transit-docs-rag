"""Score retrieval and answers on the gold questions.

Retrieval (free, no LLM):  hit@k = a gold source is among the top k chunks,
                           MRR   = 1 / rank of the first gold chunk.
Answers (one LLM call each):
  correct   answerable questions: every `must` regex matches the answer;
            unanswerable ones: the model declined
  grounded  every citation's quote was found in the cited chunk
  cited_gold  at least one citation points to a gold source

Run:  uv run python -m transit_docs_rag.evaluate --retrieval-only
      uv run python -m transit_docs_rag.evaluate --methods hybrid
"""

import argparse
import re
from datetime import datetime
from pathlib import Path

import pandas as pd
import yaml

from transit_docs_rag.answer import DEFAULT_MODEL, ask
from transit_docs_rag.retrieve import METHODS, Retriever

ROOT = Path(__file__).resolve().parents[2]
GOLD = ROOT / "evals" / "gold.yaml"
RESULTS = ROOT / "evals" / "results"


def load_gold() -> list[dict]:
    return yaml.safe_load(GOLD.read_text(encoding="utf-8"))


def is_gold(chunk_id: str, sources: list[str]) -> bool:
    return any(chunk_id.startswith(s + ":") for s in sources)


def first_hit_rank(ids: list[str], sources: list[str]) -> int | None:
    return next((r for r, cid in enumerate(ids, 1) if is_gold(cid, sources)), None)


def answer_correct(item: dict, answerable: bool, answer: str) -> bool:
    if item.get("answerable", True) is False:
        return not answerable
    text = answer.lower()
    return answerable and all(re.search(p, text) for p in item["must"])


def retrieval_eval(retriever: Retriever, k: int) -> pd.DataFrame:
    rows = []
    for item in load_gold():
        if "sources" not in item:
            continue
        for method in METHODS:
            ids = [c["id"] for c in retriever.search(item["question"], k=20, method=method)]
            rank = first_hit_rank(ids, item["sources"])
            rows.append({"id": item["id"], "method": method, "rank": rank,
                         f"hit@{k}": rank is not None and rank <= k,
                         "rr": 1 / rank if rank else 0.0})
    return pd.DataFrame(rows)


def answer_eval(retriever: Retriever, method: str, k: int, model: str) -> pd.DataFrame:
    rows = []
    for item in load_gold():
        res = ask(item["question"], retriever, k=k, method=method, model=model)
        correct = answer_correct(item, res.answerable, res.answer)
        rows.append({
            "id": item["id"], "tags": ",".join(item["tags"]), "method": method, "model": model,
            "correct": correct, "answerable": res.answerable, "grounded": res.grounded,
            "cited_gold": any(is_gold(c["chunk_id"], item.get("sources", [])) for c in res.citations),
            "n_citations": len(res.citations),
            "unverified_quotes": sum(not c["verified"] for c in res.citations),
            "input_tokens": res.input_tokens, "output_tokens": res.output_tokens,
            "answer": res.answer,
        })
        print(f"{item['id']} {'PASS' if correct else 'FAIL'} {'grounded' if res.grounded else ''}")
    return pd.DataFrame(rows)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--k", type=int, default=6)
    p.add_argument("--methods", nargs="+", default=["hybrid"], choices=METHODS)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--retrieval-only", action="store_true")
    args = p.parse_args()

    retriever = Retriever()
    RESULTS.mkdir(parents=True, exist_ok=True)
    stamp = f"{datetime.now():%Y%m%d-%H%M%S}"

    r = retrieval_eval(retriever, args.k)
    r.to_csv(RESULTS / f"{stamp}_retrieval.csv", index=False)
    print(f"\nRetrieval over {r.id.nunique()} answerable questions:")
    print(r.groupby("method")[[f"hit@{args.k}", "rr"]].mean().rename(columns={"rr": "MRR"}).round(3).to_string())
    if args.retrieval_only:
        return

    for method in args.methods:
        a = answer_eval(retriever, method, args.k, args.model)
        a.to_csv(RESULTS / f"{stamp}_answers_{method}_{args.model}.csv", index=False)
        ans = a[a.tags != "unanswerable"]
        print(f"\n[{method}] correct {a.correct.mean():.1%} ({a.correct.sum()}/{len(a)}) | "
              f"grounded {ans.grounded.mean():.1%} | cited a gold source {ans.cited_gold.mean():.1%} | "
              f"tokens in/out {a.input_tokens.sum():,}/{a.output_tokens.sum():,}")
        print(a.groupby(a.tags.str.split(",").str[0]).correct.mean().round(2).to_string())


if __name__ == "__main__":
    main()
