"""
what if input is longer than num_ctx
    ollama doesn't give error, deletes the middle part of prompt
    first num_keep (default 4) + <empty> 1 token --deleting middle-- last (num_ctx - (num_ctx - num_keep) // 2) tokens
        A: instruction + report: + doc, truncate: true
            inst not seen, report not seen fully
        B: report: + doc + inst, truncate=true
            report not seen fully, inst seen
        C: same with b, truncate=false
            http error
"""
import os
import urllib.error
from pathlib import Path

import common

INSTRUCTION = "Summarize the report in 5 sentences."
NUM_KEEP = 4  # Ollama default (api/types.go). Ollama adds 1 for <bos>.


def server_log_lines(word, count=3):
    """Return the last lines of the Ollama server log that contain the word."""
    log = Path(os.environ.get("LOCALAPPDATA", "")) / "Ollama" / "server.log"
    if not log.exists():
        return [f"(no log file at {log})"]
    lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
    return [line for line in lines if word in line][-count:] or ["(no matching line)"]


def main():
    text, _, info = common.load_document() #text, ref, info
    doc_tokens = common.count_tokens(text)
    keep = NUM_KEEP + 1
    kept = common.NUM_CTX - (common.NUM_CTX - keep) // 2
    print(f"Full document: {doc_tokens:,} tokens | num_ctx = {common.NUM_CTX}")
    print(f"Expected: Ollama keeps {kept:,} tokens = the first {keep} + the last {kept - keep:,}.")

    prompts = {
        "A. instruction first": f"{INSTRUCTION}\n\nREPORT:\n{text}",
        "B. instruction last": f"REPORT:\n{text}\n\n{INSTRUCTION}",
    }
    for name, prompt in prompts.items():
        rendered = f"<start_of_turn>user\n{prompt}<end_of_turn>\n<start_of_turn>model\n"
        ids = common.token_ids(rendered)
        tail = common.decode(ids[-(kept - keep):])
        seen_from = 100 * (1 - (kept - keep) / len(ids))
        print(f"\n========== {name} ==========")
        print(f"Prompt: {len(ids) + 1:,} tokens. The model sees only the last "
              f"{100 - seen_from:.1f}% of it, from: \"{' '.join(tail.split()[:20])} ...\"")
        answer = common.ask(prompt, num_predict=300)
        print(f"Ollama prompt_eval_count = {answer['prompt_tokens_ollama']} | {answer['seconds']} s")
        print("Answer:\n" + answer["text"])

    print("\n========== C. instruction last, truncate = false ==========")
    try:
        answer = common.ask(prompts["B. instruction last"], num_predict=300, extra={"truncate": False})
        print("No error. Answer:\n" + answer["text"])
    except urllib.error.HTTPError as error:
        print(f"HTTP {error.code}: {error.read().decode('utf-8', errors='replace')}")

    print("\nOllama server.log:")
    for line in server_log_lines("truncating input prompt"):
        print("  " + line)


if __name__ == "__main__":
    main()

#prompt eval count ~~ 4099 ?