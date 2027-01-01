"""SQLite storage: datasets, articles, engine runs, topics."""
import csv
import json
import os
import sqlite3
import sys

import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS datasets (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    path TEXT NOT NULL,
    n_articles INTEGER NOT NULL,
    has_dates INTEGER NOT NULL DEFAULT 0,
    created TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS articles (
    dataset_id INTEGER NOT NULL,
    aid TEXT NOT NULL,
    date TEXT,
    label TEXT,
    title TEXT,
    text TEXT,
    PRIMARY KEY (dataset_id, aid)
);
CREATE INDEX IF NOT EXISTS idx_articles_date ON articles(dataset_id, date);
CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    dataset_id INTEGER NOT NULL,
    day TEXT,                       -- set for daily runs, NULL for a whole-dataset run
    k INTEGER, processes INTEGER, threads INTEGER,
    n_articles INTEGER, iterations INTEGER,
    timing TEXT, created TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS topics (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id INTEGER NOT NULL,
    tid INTEGER, size INTEGER,
    label TEXT, summary TEXT, terms TEXT,
    prev_topic_id INTEGER, prev_similarity REAL
);
CREATE TABLE IF NOT EXISTS topic_articles (
    topic_id INTEGER NOT NULL,
    aid TEXT NOT NULL,
    score REAL,
    position INTEGER
);
CREATE INDEX IF NOT EXISTS idx_ta_topic ON topic_articles(topic_id, position);
"""


def connect():
    con = sqlite3.connect(config.DB_PATH)
    con.row_factory = sqlite3.Row
    return con


def init():
    os.makedirs(os.path.dirname(config.DB_PATH) or ".", exist_ok=True)
    with connect() as con:
        con.executescript(SCHEMA)


def add_dataset(name, tsv_path):
    """Copy every article of an articles.tsv file into the database."""
    csv.field_size_limit(sys.maxsize if sys.maxsize < 2**63 else 2**31 - 1)
    with open(tsv_path, encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE)
        header = next(reader, None)
        if header is None or [h.strip() for h in header[:5]] != ["id", "date", "label", "title", "text"]:
            raise ValueError("file must be an articles.tsv with header: id date label title text")
        rows = [r[:5] for r in reader if len(r) >= 5]
    if not rows:
        raise ValueError("no articles found in file")
    has_dates = int(any(r[1] for r in rows))
    with connect() as con:
        cur = con.execute("INSERT INTO datasets(name, path, n_articles, has_dates) VALUES (?,?,?,?)",
                          (name, os.path.abspath(tsv_path), len(rows), has_dates))
        ds = cur.lastrowid
        con.executemany("INSERT OR REPLACE INTO articles VALUES (?,?,?,?,?,?)",
                        ((ds, r[0], r[1], r[2], r[3], r[4]) for r in rows))
    return ds


def save_run(dataset_id, result, day=None):
    """Store one engine result (the output.json) and return the new run id."""
    with connect() as con:
        cur = con.execute(
            "INSERT INTO runs(dataset_id, day, k, processes, threads, n_articles, iterations, timing) "
            "VALUES (?,?,?,?,?,?,?,?)",
            (dataset_id, day, result["k"], result["processes"], result["threads"],
             result["num_articles"], result["iterations"], json.dumps(result["timing"])))
        run_id = cur.lastrowid
        for t in result["topics"]:
            tc = con.execute(
                "INSERT INTO topics(run_id, tid, size, label, summary, terms) VALUES (?,?,?,?,?,?)",
                (run_id, t["id"], t["size"], " ".join(t["label"]), json.dumps(t["summary"]),
                 json.dumps(t["terms"])))
            topic_id = tc.lastrowid
            con.executemany("INSERT INTO topic_articles VALUES (?,?,?,?)",
                            ((topic_id, a["id"], a["score"], i) for i, a in enumerate(t["articles"])))
    return run_id
