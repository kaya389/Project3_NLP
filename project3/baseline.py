"""Baseline: give the model only the beginning of the document that fits in num_ctx.

The script cuts the document itself, at the end of a paragraph. Then the model
gets one request only. The script compares ROUGE with the newest pipeline result
of the full document.
"""
import common


def main():
    text, reference, info = common.load_document()
    doc_tokens = common.count_tokens(text)

    # Space for the document text = num_ctx - prompt words - template - output.
    empty_prompt = common.BASELINE_PROMPT.format(title=info["title"], words=common.FINAL_WORDS, text="")
    budget = (common.NUM_CTX - common.count_tokens(empty_prompt)
              - common.TEMPLATE_TOKENS - common.REDUCE_NUM_PREDICT)
    beginning = common.take_beginning(text, budget)
    used = common.count_tokens(beginning)
    print(f"Full document: {doc_tokens:,} tokens | num_ctx = {common.NUM_CTX}")
    print(f"Baseline input: the first {used:,} tokens ({100 * used / doc_tokens:.1f}% of the document)")
    print(f"Last words that the model sees: ... {' '.join(beginning.split()[-15:])}")

    prompt = common.BASELINE_PROMPT.format(title=info["title"], words=common.FINAL_WORDS, text=beginning)
    answer = common.ask(prompt, common.REDUCE_NUM_PREDICT)

    print("\n========== BASELINE SUMMARY ==========")
    print(answer["text"])
    print(f"\n({len(answer['text'].split())} words; Ollama prompt "
          f"{answer['prompt_tokens_ollama']} tokens; {answer['seconds']} s)")

    scores = common.rouge(answer["text"], reference)
    rows = {"baseline (truncated beginning)": scores}
    pipeline = common.latest_full_pipeline()
    if pipeline:
        rows[f"map-reduce (chunk {pipeline['run']['chunk_tokens']})"] = pipeline["rouge"]
    common.print_rouge(rows)
    common.save_result("baseline", {"input_tokens": used, "document_tokens": doc_tokens,
                                    "answer": answer, "rouge": scores})


if __name__ == "__main__":
    main()