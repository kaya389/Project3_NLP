"""Shared code for Project 3: settings, Ollama calls, token count, chunks, Map-Reduce and ROUGE."""
import json
import re
import time
import urllib.request
from datetime import datetime
from pathlib import Path

from rouge_score import rouge_scorer
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
RESULTS = HERE / "results"

# Settings. Write all of these values in the report.
OLLAMA = "http://localhost:11434"
MODEL = "gemma2:2b-instruct-q4_K_M"
NUM_CTX = 8192             # Context window of each request. 8192 is also the Gemma 2 maximum.
TEMPERATURE = 0            # 0 = the model always selects the most probable token.
SEED = 42
MAP_NUM_PREDICT = 400      # Maximum output tokens for one chunk summary.
REDUCE_NUM_PREDICT = 1000  # Maximum output tokens for one Reduce step and for the baseline.
FINAL_WORDS = 500          # Target length of the final summary.
GROUP_WORDS = 250          # Target length of an intermediate Reduce summary.
CHUNK_TOKENS = 3000        # Default chunk size (document tokens in one chunk).
KEEP_ALIVE = "15m"         # Keep the model in memory between the requests.
TEMPLATE_TOKENS = 9        # <bos> and the Gemma chat template around one user message.

if not (DATA / "tokenizer.json").exists():
    raise SystemExit("data/tokenizer.json is missing. Run get_document.py first.")
_tokenizer = Tokenizer.from_file(str(DATA / "tokenizer.json")).compile()
_scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)

MAP_PROMPT = """You will summarize one part of a long report. The title of the report is "{title}". This is part {number} of {total}.

Write a summary of this part in 5 to 8 sentences. Keep the important facts: names, laws, dates, numbers and decisions. Use only the information in the text. Do not add other information.

TEXT OF PART {number}:
{chunk}

Now write the summary of part {number}."""

REDUCE_PROMPT = """Below are the summaries of consecutive parts of the report "{title}". They are in the same order as the report.

Combine them into one summary in about {words} words. Include information from the beginning, the middle and the end. Keep the important facts: names, laws, dates and numbers. Do not repeat information. Use only the information in the part summaries. Write plain paragraphs without headings or bullet points.

PART SUMMARIES:
{summaries}

Now write the combined summary."""

BASELINE_PROMPT = """Write a summary of the report "{title}" in about {words} words. Keep the important facts: names, laws, dates and numbers. Use only the information in the text. Write plain paragraphs without headings or bullet points.

TEXT:
{text}

Now write the summary of the report."""


# ---------- Files and tokens ----------

def load_document():
    """Return the document text, the reference summary and the document information."""
    text = (DATA / "document.txt").read_text(encoding="utf-8")
    reference = (DATA / "reference_summary.txt").read_text(encoding="utf-8")
    info = json.loads((DATA / "document_info.json").read_text(encoding="utf-8"))
    return text, reference, info


def token_ids(text):
    """Return the Gemma 2 token ids of the text, without <bos>."""
    return _tokenizer.encode(text, add_special_tokens=False).ids


def decode(ids):
    """Return the text of the token ids."""
    return _tokenizer.decode(ids)


def count_tokens(text):
    """Return the number of Gemma 2 tokens in the text, without <bos>."""
    return len(token_ids(text))


SEPARATOR_TOKENS = count_tokens("\n\n")


# ---------- Ollama ----------

def post(path, payload, timeout=1800):
    """Send a JSON request to Ollama and return the JSON answer."""
    request = urllib.request.Request(
        OLLAMA + path,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def ollama_version():
    """Return the version of the Ollama server."""
    with urllib.request.urlopen(OLLAMA + "/api/version", timeout=10) as response:
        return json.loads(response.read().decode("utf-8"))["version"]


def ask(prompt, num_predict, extra=None):
    """Send the prompt as one user message. Return the answer text and the counters."""
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "keep_alive": KEEP_ALIVE,
        "options": {"num_ctx": NUM_CTX, "temperature": TEMPERATURE,
                    "seed": SEED, "num_predict": num_predict},
    }
    if extra:
        payload.update(extra)
    start = time.time()
    answer = post("/api/chat", payload)
    result = {
        "text": answer["message"]["content"].strip(),
        "prompt_tokens_ollama": answer.get("prompt_eval_count"),
        "output_tokens": answer.get("eval_count"),
        "done_reason": answer.get("done_reason"),
        "seconds": round(time.time() - start, 1),
    }
    if result["done_reason"] == "length":
        print(f"WARNING: the output stopped at num_predict = {num_predict} tokens.")
    return result


def fits(prompt, num_predict):
    """Return True if the prompt, the template and the output fit in NUM_CTX."""
    return count_tokens(prompt) + TEMPLATE_TOKENS + num_predict <= NUM_CTX


# ---------- Chunks ----------

def is_heading(paragraph):
    """Return True for a short line without an end mark, for example a section title."""
    return len(paragraph.split()) <= 15 and not paragraph.endswith((".", "?", "!", ":", ";"))


def paragraph_units(text):
    """Split the text at blank lines. Attach each heading to the paragraph after it."""
    units, headings = [], []
    for paragraph in text.split("\n\n"):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        if is_heading(paragraph):
            headings.append(paragraph)
            continue
        units.append("\n\n".join(headings + [paragraph]))
        headings = []
    if headings:
        units.append("\n\n".join(headings))
    return units


def split_long_unit(unit, max_tokens):
    """Split a unit that is longer than max_tokens at the ends of sentences."""
    parts, current = [], ""
    for sentence in re.split(r"(?<=[.!?])\s+", unit):
        candidate = (current + " " + sentence).strip()
        if current and count_tokens(candidate) > max_tokens:
            parts.append(current)
            current = sentence
        else:
            current = candidate
    if current:
        parts.append(current)
    return parts


def split_into_chunks(text, max_tokens):
    """Put whole paragraphs into chunks. Each chunk has max_tokens tokens or less."""
    units = []
    for unit in paragraph_units(text):
        if count_tokens(unit) > max_tokens:
            units.extend(split_long_unit(unit, max_tokens))
        else:
            units.append(unit)
    if not units:
        return []

    chunks, current, current_tokens = [], [], 0
    for unit in units:
        unit_tokens = count_tokens(unit) + SEPARATOR_TOKENS
        if current and current_tokens + unit_tokens > max_tokens:
            chunks.append("\n\n".join(current))
            current, current_tokens = [], 0
        current.append(unit)
        current_tokens += unit_tokens
    chunks.append("\n\n".join(current))  # A1-LINE: add the last chunk to the list.
    return chunks


def take_beginning(text, max_tokens):
    """Return the first paragraphs (with their headings) that fit in max_tokens tokens."""
    kept, used = [], 0
    for unit in paragraph_units(text):
        unit_tokens = count_tokens(unit) + SEPARATOR_TOKENS
        if used + unit_tokens > max_tokens:
            break
        kept.append(unit)
        used += unit_tokens
    return "\n\n".join(kept)


# ---------- Map-Reduce ----------

def map_phase(chunks, title, show=True):
    """Summarize each chunk alone (Map phase)."""
    results = []
    for number, chunk in enumerate(chunks, start=1):
        prompt = MAP_PROMPT.format(title=title, number=number, total=len(chunks), chunk=chunk)
        if not fits(prompt, MAP_NUM_PREDICT):
            print(f"WARNING: Map prompt {number} does not fit in num_ctx = {NUM_CTX}. "
                  "Ollama will cut it. Use a smaller chunk size.")
        answer = ask(prompt, MAP_NUM_PREDICT)
        answer["chunk_tokens"] = count_tokens(chunk)
        results.append(answer)
        if show:
            start = " ".join(chunk.split()[:12])
            print(f"\n--- Map {number}/{len(chunks)} | chunk {answer['chunk_tokens']} tokens"
                  f" | Ollama prompt {answer['prompt_tokens_ollama']} tokens"
                  f" | output {answer['output_tokens']} tokens | {answer['seconds']} s ---")
            print(f"Chunk starts with: {start} ...")
            print(answer["text"])
    return results


def numbered(summaries, first_number):
    """Write the summaries one after the other, with a part number before each summary."""
    return "\n\n".join(f"Part {first_number + i}: {s}" for i, s in enumerate(summaries))


def make_groups(summaries, title):
    """Put consecutive summaries into groups. The Reduce prompt of each group fits in NUM_CTX."""
    groups, current, first = [], [], 1
    for summary in summaries:
        test = REDUCE_PROMPT.format(title=title, words=GROUP_WORDS,
                                    summaries=numbered(current + [summary], first))
        if current and not fits(test, REDUCE_NUM_PREDICT):
            groups.append(current)
            first += len(current)
            current = []
        current.append(summary)
    groups.append(current)
    return groups


def reduce_phase(summaries, title, words=FINAL_WORDS, level=1, steps=None, show=True):
    """Combine the summaries into one summary (Reduce phase).

    If all summaries do not fit in one window, combine them in groups first,
    then combine the group summaries. Return the final answer and all Reduce steps.
    """
    steps = [] if steps is None else steps
    prompt = REDUCE_PROMPT.format(title=title, words=words, summaries=numbered(summaries, 1))
    if fits(prompt, REDUCE_NUM_PREDICT):
        answer = ask(prompt, REDUCE_NUM_PREDICT)
        answer.update(level=level, inputs=len(summaries), input_tokens=count_tokens(prompt))
        steps.append(answer)
        if show:
            print(f"\n--- Reduce level {level}: {len(summaries)} summaries, "
                  f"{answer['input_tokens']} prompt tokens, {answer['seconds']} s ---")
        return answer, steps

    if show:
        print(f"\nReduce level {level}: {count_tokens(prompt)} tokens do not fit in "
              f"num_ctx = {NUM_CTX}. Combine the summaries in groups first.")
    group_summaries, first = [], 1
    for group in make_groups(summaries, title):
        group_prompt = REDUCE_PROMPT.format(title=title, words=GROUP_WORDS,
                                            summaries=numbered(group, first))
        answer = ask(group_prompt, REDUCE_NUM_PREDICT)
        answer.update(level=level, inputs=len(group), input_tokens=count_tokens(group_prompt))
        steps.append(answer)
        group_summaries.append(answer["text"])
        if show:
            print(f"--- Group of parts {first}-{first + len(group) - 1}: "
                  f"{answer['input_tokens']} prompt tokens, {answer['seconds']} s ---")
        first += len(group)
    return reduce_phase(group_summaries, title, words, level + 1, steps, show)


def map_reduce(text, title, chunk_tokens, words=FINAL_WORDS, show=True):
    """Split the text into chunks, run the Map phase, then the Reduce phase."""
    start = time.time()
    chunks = split_into_chunks(text, chunk_tokens)
    if show:
        print(f"\nChunk size {chunk_tokens} tokens -> {len(chunks)} chunks: "
              f"{[count_tokens(c) for c in chunks]}")
    maps = map_phase(chunks, title, show)
    map_seconds = time.time() - start
    final, steps = reduce_phase([m["text"] for m in maps], title, words, show=show)
    return {
        "chunk_tokens": chunk_tokens,
        "chunks": len(chunks),
        "chunk_token_counts": [count_tokens(c) for c in chunks],
        "map": maps,
        "reduce_steps": steps,
        "final_summary": final["text"],
        "map_seconds": round(map_seconds, 1),
        "total_seconds": round(time.time() - start, 1),
    }


# ---------- ROUGE and results ----------

def rouge(summary, reference):
    """Return ROUGE-1, ROUGE-2 and ROUGE-L (precision, recall, F1) of the summary."""
    scores = _scorer.score(reference, summary)  # score(target, prediction)
    return {name: {"precision": round(s.precision, 4), "recall": round(s.recall, 4),
                   "f1": round(s.fmeasure, 4)} for name, s in scores.items()}


def print_rouge(rows):
    """Print a table. rows is a dict: run name -> ROUGE result."""
    print(f"\n{'Run':<32}{'ROUGE-1 F1':>12}{'ROUGE-2 F1':>12}{'ROUGE-L F1':>12}{'R-1 recall':>12}")
    for name, s in rows.items():
        print(f"{name:<32}{s['rouge1']['f1']:>12.4f}{s['rouge2']['f1']:>12.4f}"
              f"{s['rougeL']['f1']:>12.4f}{s['rouge1']['recall']:>12.4f}")


def settings():
    """Return the settings for the result file."""
    try:
        version = ollama_version()
    except OSError:
        version = "unknown"
    return {"model": MODEL, "ollama_version": version, "num_ctx": NUM_CTX,
            "temperature": TEMPERATURE, "seed": SEED, "map_num_predict": MAP_NUM_PREDICT,
            "reduce_num_predict": REDUCE_NUM_PREDICT, "final_words": FINAL_WORDS,
            "group_words": GROUP_WORDS, "time": datetime.now().isoformat(timespec="seconds")}


def save_result(name, data):
    """Write the settings and the data to results/<name>_<date_time>.json."""
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f"{name}_{datetime.now():%Y%m%d_%H%M%S}.json"
    path.write_text(json.dumps({"settings": settings(), **data}, indent=2, ensure_ascii=False),
                    encoding="utf-8")
    print(f"\nSaved: {path}")
    return path


def latest_full_pipeline():
    """Return the newest pipeline result of the full document, or None."""
    for path in sorted(RESULTS.glob("pipeline_*.json"), reverse=True):
        data = json.loads(path.read_text(encoding="utf-8"))
        if not data.get("part_tokens"):
            return data
    return None