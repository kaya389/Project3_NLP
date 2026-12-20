"""Main experiment: Map-Reduce summary of the document and ROUGE against the human summary.

Examples:
  py project3\\pipeline.py                                        (full document)
  py project3\\pipeline.py --part-tokens 11000 --chunk-tokens 4000  (only the beginning)

  default chunk: 3000 token * 16 chunk
"""
import argparse

import common


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunk-tokens", type=int, default=common.CHUNK_TOKENS)
    parser.add_argument("--part-tokens", type=int, default=0,
                        help="0 = full document. N = use only the first N tokens.")
    parser.add_argument("--words", type=int, default=common.FINAL_WORDS)
    args = parser.parse_args()

    text, reference, info = common.load_document()
    print(f"Document: {info['title']} ({info['id']})")
    print(f"Full document: {common.count_tokens(text):,} tokens | num_ctx = {common.NUM_CTX}")
    if args.part_tokens:
        text = common.take_beginning(text, args.part_tokens)
        print(f"Part used: the first {common.count_tokens(text):,} tokens")

    run = common.map_reduce(text, info["title"], args.chunk_tokens, args.words)

    print("\n========== FINAL SUMMARY ==========")
    print(run["final_summary"])
    print(f"\n({len(run['final_summary'].split())} words; reference: "
          f"{len(reference.split())} words; map {run['map_seconds']} s; "
          f"total {run['total_seconds']} s)")

    scores = common.rouge(run["final_summary"], reference)
    common.print_rouge({f"map-reduce (chunk {args.chunk_tokens})": scores})
    common.save_result("pipeline", {"part_tokens": args.part_tokens, "run": run, "rouge": scores})


if __name__ == "__main__":
    main()