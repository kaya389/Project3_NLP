"""A1: remove one line of the chunking code and compare the results.

The script reads common.py, removes the line with the "A1-LINE" mark from a copy
in memory and runs Map-Reduce with both versions. The file common.py does not change.

Example:
  py project3\\line_removal.py --part-tokens 11000 --chunk-tokens 4000
"""
import argparse
import re
import types

import common

MARK = "# A1-LINE"


def load_without_marked_line():
    """Return a copy of the common module without the marked line, and the removed line."""
    lines = (common.HERE / "common.py").read_text(encoding="utf-8").splitlines(keepends=True)
    index = next(i for i, line in enumerate(lines) if MARK in line)
    removed = lines.pop(index)
    module = types.ModuleType("common_without_line")
    module.__file__ = str(common.HERE / "common.py")
    exec(compile("".join(lines), "common_without_line.py", "exec"), module.__dict__)
    return module, removed.strip()


def names_and_numbers(text):
    """Return the set of capitalized words and numbers in the text."""
    return set(re.findall(r"\b(?:[A-Z][A-Za-z]{3,}|\d[\d,.]*\d)\b", text))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--part-tokens", type=int, default=11000, help="0 = full document")
    parser.add_argument("--chunk-tokens", type=int, default=4000)
    parser.add_argument("--words", type=int, default=300)
    args = parser.parse_args()

    text, reference, info = common.load_document()
    if args.part_tokens:
        text = common.take_beginning(text, args.part_tokens)
    changed, removed = load_without_marked_line()
    print(f"Removed line: {removed}")

    normal_chunks = common.split_into_chunks(text, args.chunk_tokens)
    changed_chunks = changed.split_into_chunks(text, args.chunk_tokens)
    print(f"With the line   : {len(normal_chunks)} chunks, {sum(map(common.count_tokens, normal_chunks)):,} tokens")
    print(f"Without the line: {len(changed_chunks)} chunks, {sum(map(common.count_tokens, changed_chunks)):,} tokens")
    lost = normal_chunks[len(changed_chunks):]
    lost_text = "\n\n".join(lost)
    if lost:
        print(f"Lost text starts with: {' '.join(lost_text.split()[:20])} ...")
    only_in_lost = names_and_numbers(lost_text) - names_and_numbers("\n\n".join(changed_chunks))

    results, rows = {}, {}
    for name, module in (("with the line", common), ("without the line", changed)):
        print(f"\n################ {name.upper()} ################")
        run = module.map_reduce(text, info["title"], args.chunk_tokens, args.words)
        print("\n========== FINAL SUMMARY ==========")
        print(run["final_summary"])
        found = sorted(t for t in only_in_lost if t in run["final_summary"])
        print(f"\nNames and numbers of the lost text in this summary: {found}")
        run["rouge"] = common.rouge(run["final_summary"], reference)
        run["lost_terms_found"] = found
        results[name], rows[name] = run, run["rouge"]

    common.print_rouge(rows)
    common.save_result("line_removal", {"removed_line": removed, "part_tokens": args.part_tokens,
                                        "chunk_tokens": args.chunk_tokens, "runs": results})


if __name__ == "__main__":
    main()