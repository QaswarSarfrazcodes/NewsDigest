"""
prepare_data.py - convert the downloaded datasets into one simple format for the engine.

Output (articles.tsv), one article per line, first line is a header:
    id <TAB> date <TAB> label <TAB> title <TAB> text

Examples:
    python tools/prepare_data.py bbc      datasets/bbc-news-summary.csv       data/bbc.tsv --days 10
    python tools/prepare_data.py bbc_text datasets/bbc-text.csv               data/bbc_text.tsv
    python tools/prepare_data.py agnews   datasets/train.csv                  data/agnews.tsv --days 30
    python tools/prepare_data.py huffpost datasets/News_Category_Dataset_v3.json data/huffpost.tsv
    python tools/prepare_data.py 20ng     datasets/20news-bydate              data/20ng.tsv
    (add --limit 20000 to keep only the first 20000 articles after shuffling)

For "bbc" a second file with the human-written reference summaries is also saved
(data/bbc_reference.tsv) so the summaries can be checked in testing.
"""
import argparse
import csv
import datetime as dt
import html
import json
import os
import random
import re
import sys

csv.field_size_limit(10**9)


def clean(s):
    """One line of plain text: no tabs, no newlines, single spaces."""
    s = html.unescape(s or "")
    s = re.sub(r"<[^>]+>", " ", s)          # drop HTML tags (AG News has some)
    s = s.replace("\t", " ").replace("\r", " ").replace("\n", " ")
    return re.sub(r"\s+", " ", s).strip()


def read_bbc_summary(path):
    """bbc-news-summary.csv: File_path (category), Articles, Summaries.
    Articles look like 'Title..First paragraph...Second paragraph'."""
    rows, refs = [], []
    with open(path, encoding="utf-8") as f:
        for i, r in enumerate(csv.DictReader(f)):
            art = r["Articles"]
            if ".." in art:
                title, body = art.split("..", 1)
            else:
                title, body = art[:80], art
            body = re.sub(r"\.\.+", ". ", body)
            summary = re.sub(r"\.(?=[A-Z\"'])", ". ", r.get("Summaries", ""))
            rows.append({"id": f"bbc{i:05d}", "date": "", "label": r["File_path"],
                         "title": clean(title), "text": clean(body)})
            refs.append((f"bbc{i:05d}", clean(summary)))
    return rows, refs


def read_bbc_text(path):
    """bbc-text.csv: category, text (lowercase). First 10 words used as title."""
    rows = []
    with open(path, encoding="utf-8") as f:
        for i, r in enumerate(csv.DictReader(f)):
            text = clean(r["text"])
            rows.append({"id": f"bbct{i:05d}", "date": "", "label": r["category"],
                         "title": " ".join(text.split()[:10]) + " ...", "text": text})
    return rows


AG_LABELS = {"1": "World", "2": "Sports", "3": "Business", "4": "Sci/Tech"}


def read_agnews(path):
    """AG News train.csv / test.csv: class(1-4), title, description. No header."""
    rows = []
    with open(path, encoding="utf-8") as f:
        for i, r in enumerate(csv.reader(f)):
            if len(r) < 3:
                continue
            fix = lambda s: s.replace("\\", " ").replace(" #39;", "'").replace("#39;", "'") \
                             .replace("quot;", '"').replace("#36;", "$")
            rows.append({"id": f"ag{i:06d}", "date": "", "label": AG_LABELS.get(r[0], r[0]),
                         "title": clean(fix(r[1])), "text": clean(fix(r[2]))})
    return rows


def read_huffpost(path):
    """News_Category_Dataset_v3.json: one JSON object per line, has real dates."""
    rows = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            o = json.loads(line)
            title = clean(o.get("headline", ""))
            desc = clean(o.get("short_description", ""))
            rows.append({"id": f"hp{i:06d}", "date": o.get("date", ""), "label": o.get("category", ""),
                         "title": title, "text": desc if desc else title})
    rows.sort(key=lambda r: (r["date"], r["id"]))
    return rows


def read_20ng(folder):
    """20news-bydate folder (with 20news-bydate-train and -test inside, or one of them)."""
    rows = []
    roots = [os.path.join(folder, d) for d in ("20news-bydate-train", "20news-bydate-test")
             if os.path.isdir(os.path.join(folder, d))] or [folder]
    n = 0
    for root in roots:
        for group in sorted(os.listdir(root)):
            gdir = os.path.join(root, group)
            if not os.path.isdir(gdir):
                continue
            for name in sorted(os.listdir(gdir)):
                with open(os.path.join(gdir, name), encoding="latin-1") as f:
                    raw = f.read()
                head, _, body = raw.partition("\n\n")
                m = re.search(r"^Subject:\s*(.*)$", head, re.M)
                title = re.sub(r"^(Re:\s*)+", "", m.group(1) if m else "", flags=re.I)
                lines = []
                for ln in body.split("\n"):
                    if ln.startswith("--"):          # signature starts
                        break
                    if ln.lstrip().startswith((">", "|", ")", ":")) or re.search(r"(writes|wrote):\s*$", ln):
                        continue
                    lines.append(ln)
                text = clean(" ".join(lines))[:3000]
                if len(text.split()) < 5:
                    continue
                rows.append({"id": f"ng{n:05d}", "date": "", "label": group,
                             "title": clean(title) or "(no subject)", "text": text})
                n += 1
    return rows


def add_fake_dates(rows, days, start="2026-01-01"):
    """Datasets without dates: spread articles over N days so 'follow a topic' can be shown."""
    base = dt.date.fromisoformat(start)
    for i, r in enumerate(rows):
        r["date"] = (base + dt.timedelta(days=i * days // len(rows))).isoformat()


def main():
    ap = argparse.ArgumentParser(description="Convert a news dataset to articles.tsv")
    ap.add_argument("source", choices=["bbc", "bbc_text", "agnews", "huffpost", "20ng"])
    ap.add_argument("input")
    ap.add_argument("output")
    ap.add_argument("--limit", type=int, default=0, help="keep only this many articles")
    ap.add_argument("--days", type=int, default=0, help="give undated articles dates over N days")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    if not os.path.exists(a.input):
        sys.exit(f"error: input not found: {a.input}")

    refs = []
    if a.source == "bbc":
        rows, refs = read_bbc_summary(a.input)
    elif a.source == "bbc_text":
        rows = read_bbc_text(a.input)
    elif a.source == "agnews":
        rows = read_agnews(a.input)
    elif a.source == "huffpost":
        rows = read_huffpost(a.input)
    else:
        rows = read_20ng(a.input)

    rows = [r for r in rows if r["text"]]
    if a.source != "huffpost":            # mix categories so every process gets similar work
        random.Random(a.seed).shuffle(rows)
    if a.limit:
        rows = rows[:a.limit]
    if a.days and a.source != "huffpost":
        add_fake_dates(rows, a.days)

    os.makedirs(os.path.dirname(a.output) or ".", exist_ok=True)
    with open(a.output, "w", encoding="utf-8", newline="") as f:
        f.write("id\tdate\tlabel\ttitle\ttext\n")
        for r in rows:
            f.write("\t".join(r[k] for k in ("id", "date", "label", "title", "text")) + "\n")
    print(f"wrote {len(rows)} articles to {a.output}")

    if refs:
        keep = {r["id"] for r in rows}
        ref_path = os.path.join(os.path.dirname(a.output) or ".", "bbc_reference.tsv")
        with open(ref_path, "w", encoding="utf-8") as f:
            f.write("id\treference_summary\n")
            for i, s in refs:
                if i in keep:
                    f.write(f"{i}\t{s}\n")
        print(f"wrote reference summaries to {ref_path}")


if __name__ == "__main__":
    main()
