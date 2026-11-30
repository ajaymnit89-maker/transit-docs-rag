"""Answer a question from retrieved chunks, with checkable citations.

Claude must cite chunk ids and copy an exact supporting quote for each claim.
Code (not the model) then checks every quote really appears in the cited
chunk. An answer whose quotes don't check out is flagged as ungrounded.
"""

import json
import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field

from dotenv import load_dotenv

from transit_docs_rag.retrieve import Retriever

load_dotenv()

DEFAULT_MODEL = "claude-haiku-5-5"

SYSTEM = """You answer questions about NYC Access-A-Ride (paratransit) using ONLY \
the numbered source excerpts in the user message.

- Every factual claim must be supported by a citation: the excerpt id and a \
short quote copied word for word from that excerpt (5-30 words).
- If the excerpts do not contain the answer, set answerable to false, say \
what is missing, and give no citations. Do not use outside knowledge.
- Be brief: 1-4 sentences. Plain language for a rider or analyst."""

OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "answerable": {"type": "boolean"},
        "answer": {"type": "string"},
        "citations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"chunk_id": {"type": "string"}, "quote": {"type": "string"}},
                "required": ["chunk_id", "quote"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["answerable", "answer", "citations"],
    "additionalProperties": False,
}


@dataclass
class Result:
    question: str
    answerable: bool = False
    answer: str = ""
    citations: list = field(default_factory=list)  # [{chunk_id, quote, verified}]
    retrieved: list = field(default_factory=list)  # chunk ids, in rank order
    grounded: bool = False  # answerable and every quote verified
    input_tokens: int = 0
    output_tokens: int = 0


def _norm(s: str) -> str:
    # Keep letters, digits, $ and %; PDF text and model quotes differ in quotes/dashes/spacing.
    return " ".join(re.sub(r"[^a-z0-9$%]+", " ", s.lower()).split())


def quote_in(quote: str, text: str) -> bool:
    """True if the quote appears in the text, ignoring case, spacing and punctuation."""
    q = _norm(quote)
    return bool(q) and q in _norm(text)


def format_context(chunks: list[dict]) -> str:
    return "\n\n".join(f"[{c['id']}] {c['title']}, {c['location']}\n{c['text']}" for c in chunks)


def backend() -> str:
    return os.getenv("RAG_BACKEND") or ("api" if os.getenv("ANTHROPIC_API_KEY") else "claude-cli")


def call_llm(prompt: str, model: str) -> tuple[dict, int, int]:
    """Returns (parsed JSON, input tokens, output tokens)."""
    if backend() == "api":
        import anthropic

        resp = anthropic.Anthropic().messages.create(
            model=model, max_tokens=4000, system=SYSTEM,
            messages=[{"role": "user", "content": prompt}],
            output_config={"effort": "low", "format": {"type": "json_schema", "schema": OUTPUT_SCHEMA}},
        )
        if resp.stop_reason == "refusal":
            raise RuntimeError("Model declined the request.")
        text = next(b.text for b in resp.content if b.type == "text")
        u = resp.usage
        return json.loads(text), u.input_tokens + (u.cache_read_input_tokens or 0), u.output_tokens

    # Claude Pro/Max subscription through Claude Code, headless, no tools or plugins.
    cmd = [shutil.which("claude") or "claude", "-p", "--model", model, "--effort", "low",
           "--tools", "", "--strict-mcp-config", "--setting-sources", "project",
           "--no-session-persistence", "--output-format", "json",
           "--system-prompt", SYSTEM, "--json-schema", json.dumps(OUTPUT_SCHEMA)]
    proc = subprocess.run(cmd, input=prompt, capture_output=True, text=True, encoding="utf-8",
                          timeout=300, cwd=tempfile.gettempdir())
    try:
        out = json.loads(proc.stdout)
    except json.JSONDecodeError:
        raise RuntimeError(f"claude CLI failed: {proc.stderr.strip() or proc.stdout[:500]}")
    if out.get("is_error") or "structured_output" not in out:
        raise RuntimeError(f"claude CLI error: {out.get('result') or out.get('subtype')}")
    u = out["usage"]
    tokens_in = u["input_tokens"] + u.get("cache_read_input_tokens", 0) + u.get("cache_creation_input_tokens", 0)
    return out["structured_output"], tokens_in, u["output_tokens"]


def ask(question: str, retriever: Retriever, k: int = 6, method: str = "hybrid",
        model: str = DEFAULT_MODEL) -> Result:
    chunks = retriever.search(question, k=k, method=method)
    by_id = {c["id"]: c for c in chunks}
    prompt = f"Source excerpts:\n\n{format_context(chunks)}\n\nQuestion: {question}"
    out, tin, tout = call_llm(prompt, model)

    res = Result(question, out["answerable"], out["answer"].strip(),
                 retrieved=[c["id"] for c in chunks], input_tokens=tin, output_tokens=tout)
    for cit in out["citations"]:
        chunk = by_id.get(cit["chunk_id"])
        res.citations.append({**cit, "verified": bool(chunk) and quote_in(cit["quote"], chunk["text"])})
    res.grounded = res.answerable and bool(res.citations) and all(c["verified"] for c in res.citations)
    return res
