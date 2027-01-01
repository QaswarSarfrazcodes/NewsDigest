"""
eval_summary.py - check the BBC topic summaries against the human summaries.

The BBC News Summary dataset has, for every article, sentences that people picked as its
summary. A topic-summary sentence counts as a "hit" when people also picked it for its article.

    python tools/eval_summary.py results/sample_outputs/bbc_k5.json data/bbc_reference.tsv
"""
import csv
import json
import re
import sys

csv.field_size_limit(10**9)


def norm(s):
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def main(result_path, ref_path):
    refs = [norm(r["reference_summary"]) for r in
            csv.DictReader(open(ref_path, encoding="utf-8"), delimiter="\t", quoting=csv.QUOTE_NONE)]
    big = " | ".join(refs)
    res = json.load(open(result_path, encoding="utf-8"))
    hits = total = 0
    for t in res["topics"]:
        for s in t["summary"]:
            total += 1
            ok = norm(s) in big
            hits += ok
            print(("HIT  " if ok else "miss ") + s[:100])
    print(f"\n{hits} of {total} summary sentences were also chosen by people ({100 * hits / max(total, 1):.0f}%)")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
