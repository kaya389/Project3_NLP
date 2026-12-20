"""Download the GovReport document, its human-written summary and the Gemma 2 tokenizer.

Output files (all in project3/data):
  document.txt           - the report text. The model gets only this file.
  reference_summary.txt  - the human-written summary. Only ROUGE uses this file.
  document_info.json     - the source, title and date of the report.
  tokenizer.json         - the Gemma 2 tokenizer, to count tokens.
"""
import json
import re
import urllib.request
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
RAW_URL = "https://huggingface.co/datasets/launch/gov_report/resolve/main/data/crs_test.jsonl"
TOKENIZER_URL = "https://huggingface.co/unsloth/gemma-2-2b-it/resolve/main/tokenizer.json"
REPORT_ID = "RS20871"  # CRS report "Iran Sanctions"


def download(url, path):
    """Download the file one time. If the file is already there, do not download it again."""
    if path.exists():
        print(f"Already downloaded: {path.name}")
        return
    print(f"Downloading {url} ...")
    path.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(url, path)
    print(f"Saved: {path} ({path.stat().st_size / 1e6:.1f} MB)")


def clean(text):
    """Put all white space (also line breaks and non-breaking spaces) into single spaces."""
    return " ".join(text.split())


def clean_title(title):
    """Remove a footnote number at the end of a section title (for example 'Compliance59')."""
    return re.sub(r"(?<=[a-z).\"])\d{1,3}$", "", clean(title))


def collect_blocks(section, blocks):
    """Add the section title and the paragraphs of the section, then do the same for each subsection."""
    title = clean_title(section.get("section_title", ""))
    if title:
        blocks.append(title)
    for paragraph in section.get("paragraphs", []):
        if clean(paragraph):
            blocks.append(clean(paragraph))
    for subsection in section.get("subsections", []):
        collect_blocks(subsection, blocks)


def main():
    raw_path = DATA / "raw" / "crs_test.jsonl"
    download(RAW_URL, raw_path)
    download(TOKENIZER_URL, DATA / "tokenizer.json")

    record = None
    with open(raw_path, encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            if item["id"] == REPORT_ID:
                record = item
                break
    if record is None:
        raise SystemExit(f"Report {REPORT_ID} is not in {raw_path}")

    blocks = [clean(record["title"])]
    collect_blocks(record["reports"], blocks)
    document = "\n\n".join(blocks) + "\n"
    summary = "\n\n".join(clean(p) for p in record["summary"] if clean(p)) + "\n"

    (DATA / "document.txt").write_text(document, encoding="utf-8")
    (DATA / "reference_summary.txt").write_text(summary, encoding="utf-8")
    info = {
        "id": record["id"],
        "title": clean(record["title"]),
        "released_date": record.get("released_date", "")[:10],
        "source": "GovReport (Huang et al., NAACL 2021), Hugging Face launch/gov_report, crs_test.jsonl",
        "license": "CC BY 4.0 (dataset); CRS reports are U.S. government works",
        "paragraphs": len(blocks),
        "document_words": len(document.split()),
        "summary_words": len(summary.split()),
    }
    (DATA / "document_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")

    print(json.dumps(info, indent=2))
    print("\nFirst 300 characters of document.txt:\n" + document[:300])


if __name__ == "__main__":
    main()