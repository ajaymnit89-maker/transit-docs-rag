"""Turn the public documents in docs_raw/ into citable text chunks.

Each chunk keeps its document, page (PDFs) or section (regulation), so every
answer can point back to the exact place it came from.

Run:  uv run python -m transit_docs_rag.ingest
"""

import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "docs_raw"
CHUNKS = ROOT / "data" / "chunks.jsonl"

# file name -> (short id, title, public source)
DOCS = {
    "2024 AAR Guide 5.8.pdf": (
        "aar_guide_2024", "Guide to Access-A-Ride Paratransit Service (MTA, 2024)",
        "https://www.mta.info/document/115671"),
    "nyc_comptroller_2018_aar_complaints_MJ17-086A.pdf": (
        "nyc_audit_2018_complaints", "NYC Comptroller audit MJ17-086A: AAR complaint handling (2018)",
        "https://comptroller.nyc.gov/wp-content/uploads/documents/MJ17_086A.pdf"),
    "nyc_comptroller_2012_aar_vendor_followup_7S11-129F.pdf": (
        "nyc_audit_2012_vendors", "NYC Comptroller follow-up audit 7S11-129F: AAR vendor contracts (2012)",
        "https://comptroller.nyc.gov/wp-content/uploads/documents/7S11_129F.pdf"),
    "nys_osc_2014_sga-2014-12s12.pdf": (
        "nys_audit_2012s12_carriers", "NYS Comptroller audit 2012-S-12: paratransit carrier oversight",
        "https://www.osc.ny.gov/files/audits/2017-12/sga-2014-12s12.pdf"),
    "nys_osc_2017_SGA-2017-15s17.pdf": (
        "nys_audit_2015s17_contract", "NYS Comptroller audit 2015-S-17: paratransit contractor oversight",
        "https://www.osc.ny.gov/files/audits/2018-01/SGA-2017-15s17.pdf"),
    "ecfr_49cfr37_subpartF.xml": (
        "cfr_49_37_f", "49 CFR Part 37 Subpart F: Paratransit as a Complement to Fixed Route Service",
        "https://www.ecfr.gov/current/title-49/subtitle-A/part-37/subpart-F"),
}

WORDS, OVERLAP = 200, 40


def clean(text: str) -> str:
    text = text.replace("�", "'").replace(" ", " ")
    text = re.sub(r"\.{4,}", " ... ", text)  # table-of-contents dot leaders
    return re.sub(r"\s+", " ", text).strip()


def split_words(text: str, size: int = WORDS, overlap: int = OVERLAP) -> list[str]:
    words = text.split()
    if len(words) <= size:
        return [text] if words else []
    step = size - overlap
    return [" ".join(words[i:i + size]) for i in range(0, len(words) - overlap, step)]


def pdf_units(path: Path):
    for n, page in enumerate(PdfReader(path).pages, 1):
        yield f"p{n}", f"page {n}", clean(page.extract_text() or "")


def cfr_units(path: Path):
    for section in ET.parse(path).getroot().iter("DIV8"):
        head = clean(section.findtext("HEAD", ""))
        body = clean(" ".join(section.itertext()))
        number = section.get("N", head)
        yield number, f"§ {number}", body  # body already starts with the heading


def build() -> list[dict]:
    chunks = []
    for fname, (doc_id, title, url) in DOCS.items():
        path = RAW / fname
        units = cfr_units(path) if path.suffix == ".xml" else pdf_units(path)
        for unit_id, location, text in units:
            for k, piece in enumerate(split_words(text)):
                chunks.append({"id": f"{doc_id}:{unit_id}:{k}", "doc": doc_id, "title": title,
                               "url": url, "location": location, "text": piece})
    return chunks


def load_chunks() -> list[dict]:
    if not CHUNKS.exists():
        save(build())
    return [json.loads(line) for line in CHUNKS.read_text(encoding="utf-8").splitlines()]


def save(chunks: list[dict]) -> None:
    CHUNKS.parent.mkdir(parents=True, exist_ok=True)
    CHUNKS.write_text("\n".join(json.dumps(c, ensure_ascii=False) for c in chunks), encoding="utf-8")


if __name__ == "__main__":
    chunks = build()
    save(chunks)
    by_doc = {}
    for c in chunks:
        by_doc[c["doc"]] = by_doc.get(c["doc"], 0) + 1
    print(f"{len(chunks)} chunks -> {CHUNKS}")
    for doc, n in by_doc.items():
        print(f"  {doc}: {n}")
