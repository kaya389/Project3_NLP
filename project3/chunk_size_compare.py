"""Live test: run Map-Reduce on the same part of the document with two chunk sizes.

Example:
  py project3\\chunk_size_compare.py --part-tokens 11000 --sizes 2000 4000
ROUGE uses the reference summary of the full document, because the part has no
reference of its own. Thus the scores are low, but you can compare the two runs.
"""
import argparse

import common


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--part-tokens", type=int, default=11000)
    parser.add_argument("--sizes", type=int, nargs="+", default=[2000, 4000])
    parser.add_argument("--words", type=int, default=300)
    args = parser.parse_args()

    text, reference, info = common.load_document()
    part = common.take_beginning(text, args.part_tokens)
    print(f"Full document: {common.count_tokens(text):,} tokens | num_ctx = {common.NUM_CTX}")
    print(f"Part: the first {common.count_tokens(part):,} tokens")

    runs, rows = {}, {}
    for size in args.sizes:
        print(f"\n################ CHUNK SIZE {size} ################")
        run = common.map_reduce(part, info["title"], size, args.words)
        if run["chunks"] < 3:
            print("WARNING: fewer than 3 chunks. Use a smaller chunk size or a larger part.")
        print("\n========== FINAL SUMMARY ==========")
        print(run["final_summary"])
        run["rouge"] = common.rouge(run["final_summary"], reference)
        runs[size] = run
        rows[f"chunk {size} ({run['chunks']} chunks)"] = run["rouge"]

    common.print_rouge(rows)
    print(f"\n{'Chunk size':<12}{'Chunks':>8}{'Map s':>9}{'Total s':>9}{'Words':>8}")
    for size, run in runs.items():
        print(f"{size:<12}{run['chunks']:>8}{run['map_seconds']:>9}{run['total_seconds']:>9}"
              f"{len(run['final_summary'].split()):>8}")
    common.save_result("chunk_compare", {"part_tokens": args.part_tokens, "runs": runs})


if __name__ == "__main__":
    main()