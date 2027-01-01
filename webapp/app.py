"""
NewsDigest web app (Flask).

Start:  python app.py        then open http://127.0.0.1:5000
"""
import csv
import json
import os
import subprocess
import sys
import time

from flask import Flask, abort, flash, redirect, render_template, request, url_for
from werkzeug.utils import secure_filename

import config
import db
import runner
import tracking

app = Flask(__name__)
app.secret_key = os.environ.get("ND_SECRET", "newsdigest-dev-key")
app.config["MAX_CONTENT_LENGTH"] = 500 * 1024 * 1024        # 500 MB upload limit
db.init()
app.jinja_env.filters["fromjson"] = json.loads

SOURCES = {"tsv": "articles.tsv (already prepared)", "bbc": "BBC News Summary CSV",
           "bbc_text": "BBC text CSV", "agnews": "AG News CSV", "huffpost": "HuffPost JSON"}


def int_arg(form, name, default, lo, hi):
    """Read a whole number from a form and keep it inside [lo, hi]."""
    try:
        v = int(form.get(name, default))
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a whole number")
    if not lo <= v <= hi:
        raise ValueError(f"{name} must be between {lo} and {hi}")
    return v


# ---------------- home: datasets and runs ----------------
@app.route("/")
def index():
    with db.connect() as con:
        datasets = con.execute("SELECT * FROM datasets ORDER BY id DESC").fetchall()
        runs = con.execute("SELECT r.*, d.name FROM runs r JOIN datasets d ON d.id=r.dataset_id "
                           "WHERE r.day IS NULL ORDER BY r.id DESC LIMIT 20").fetchall()
        days = con.execute("SELECT d.id, d.name, COUNT(r.id) AS n, MIN(r.day) AS first, MAX(r.day) AS last "
                           "FROM runs r JOIN datasets d ON d.id=r.dataset_id WHERE r.day IS NOT NULL "
                           "GROUP BY d.id ORDER BY d.id DESC").fetchall()
    return render_template("index.html", datasets=datasets, runs=runs, days=days, sources=SOURCES,
                           defaults=dict(k=config.DEFAULT_K, procs=config.DEFAULT_PROCS,
                                         threads=config.DEFAULT_THREADS))


@app.route("/upload", methods=["POST"])
def upload():
    f = request.files.get("file")
    source = request.form.get("source", "tsv")
    name = request.form.get("name", "").strip()
    if not f or not f.filename:
        flash("Please choose a file to upload.", "danger")
        return redirect(url_for("index"))
    if source not in SOURCES:
        flash("Unknown dataset type.", "danger")
        return redirect(url_for("index"))
    os.makedirs(config.UPLOAD_DIR, exist_ok=True)
    raw = os.path.join(config.UPLOAD_DIR, f"{int(time.time())}_{secure_filename(f.filename)}")
    f.save(raw)
    tsv = raw
    if source != "tsv":
        tsv = raw + ".tsv"
        script = os.path.join(config.ROOT, "tools", "prepare_data.py")
        args = [sys.executable, script, source, raw, tsv]
        if source != "huffpost":
            args += ["--days", "10"]
        p = subprocess.run(args, capture_output=True, text=True)
        if p.returncode != 0:
            flash("Could not read this file: " + (p.stderr.strip().splitlines() or ["unknown error"])[-1], "danger")
            return redirect(url_for("index"))
    try:
        ds = db.add_dataset(name or f.filename, tsv)
    except (ValueError, UnicodeDecodeError) as e:
        flash(f"Could not load dataset: {e}", "danger")
        return redirect(url_for("index"))
    flash("Dataset loaded.", "success")
    return redirect(url_for("index", _anchor=f"ds{ds}"))


@app.route("/run", methods=["POST"])
def run():
    try:
        ds = int_arg(request.form, "dataset_id", 0, 1, 10**9)
        k = int_arg(request.form, "k", config.DEFAULT_K, 2, 100)
        procs = int_arg(request.form, "processes", config.DEFAULT_PROCS, 0, 64)
        threads = int_arg(request.form, "threads", config.DEFAULT_THREADS, 1, 64)
    except ValueError as e:
        flash(str(e), "danger")
        return redirect(url_for("index"))
    with db.connect() as con:
        d = con.execute("SELECT * FROM datasets WHERE id=?", (ds,)).fetchone()
    if d is None:
        abort(404)
    try:
        result = runner.run_engine(d["path"], k, procs, threads)
    except runner.EngineError as e:
        flash(str(e), "danger")
        return redirect(url_for("index"))
    run_id = db.save_run(ds, result)
    flash(f"Done in {result['timing']['total']:.2f} s ({result['processes']} processes x "
          f"{result['threads']} threads).", "success")
    return redirect(url_for("show_run", run_id=run_id))


# ---------------- topics ----------------
def topic_cards(con, run_id):
    cards = []
    for t in con.execute("SELECT * FROM topics WHERE run_id=? ORDER BY size DESC", (run_id,)):
        cards.append(dict(t, summary=json.loads(t["summary"])))
    return cards


@app.route("/run/<int:run_id>")
def show_run(run_id):
    with db.connect() as con:
        r = con.execute("SELECT r.*, d.name FROM runs r JOIN datasets d ON d.id=r.dataset_id WHERE r.id=?",
                        (run_id,)).fetchone()
        if r is None:
            abort(404)
        cards = topic_cards(con, run_id)
    return render_template("run.html", run=r, timing=json.loads(r["timing"]), cards=cards)


@app.route("/topic/<int:topic_id>")
def show_topic(topic_id):
    page = max(1, request.args.get("page", 1, type=int))
    per = 50
    with db.connect() as con:
        t = con.execute("SELECT t.*, r.dataset_id, r.day FROM topics t JOIN runs r ON r.id=t.run_id "
                        "WHERE t.id=?", (topic_id,)).fetchone()
        if t is None:
            abort(404)
        arts = con.execute(
            "SELECT a.*, ta.score FROM topic_articles ta JOIN articles a "
            "ON a.aid=ta.aid AND a.dataset_id=? WHERE ta.topic_id=? ORDER BY ta.position LIMIT ? OFFSET ?",
            (t["dataset_id"], topic_id, per, (page - 1) * per)).fetchall()
        story = tracking.chain(con, topic_id) if t["day"] else []
        story = [dict(s, day=con.execute("SELECT day FROM runs WHERE id=?", (s["run_id"],)).fetchone()["day"],
                      summary=json.loads(s["summary"])) for s in story]
    pages = (t["size"] + per - 1) // per
    return render_template("topic.html", t=t, summary=json.loads(t["summary"]), arts=arts,
                           page=page, pages=pages, story=story)


@app.route("/article/<int:dataset_id>/<aid>")
def show_article(dataset_id, aid):
    with db.connect() as con:
        a = con.execute("SELECT * FROM articles WHERE dataset_id=? AND aid=?", (dataset_id, aid)).fetchone()
    if a is None:
        abort(404)
    return render_template("article.html", a=a)


# ---------------- search ----------------
@app.route("/search")
def search():
    q = request.args.get("q", "").strip()
    ds = request.args.get("dataset_id", type=int)
    results = []
    with db.connect() as con:
        datasets = con.execute("SELECT id, name FROM datasets ORDER BY id DESC").fetchall()
        if q:
            if len(q) < 2:
                flash("Type at least 2 letters.", "warning")
            else:
                like = f"%{q}%"
                sql = "SELECT * FROM articles WHERE (title LIKE ? OR text LIKE ?)"
                args = [like, like]
                if ds:
                    sql += " AND dataset_id=?"
                    args.append(ds)
                results = con.execute(sql + " ORDER BY date DESC LIMIT 100", args).fetchall()
    return render_template("search.html", q=q, results=results, datasets=datasets, ds=ds)


# ---------------- daily digest ----------------
@app.route("/daily", methods=["POST"])
def daily():
    """Run the engine once per day (articles of that day only) and link the days together."""
    try:
        ds = int_arg(request.form, "dataset_id", 0, 1, 10**9)
        k = int_arg(request.form, "k", 5, 2, 50)
        n_days = int_arg(request.form, "days", 7, 1, 60)
        procs = int_arg(request.form, "processes", config.DEFAULT_PROCS, 0, 64)
    except ValueError as e:
        flash(str(e), "danger")
        return redirect(url_for("index"))
    start = request.form.get("start", "").strip()
    with db.connect() as con:
        d = con.execute("SELECT * FROM datasets WHERE id=?", (ds,)).fetchone()
        if d is None:
            abort(404)
        q = "SELECT DISTINCT date FROM articles WHERE dataset_id=? AND date<>''"
        args = [ds]
        if start:
            q += " AND date>=?"
            args.append(start)
        all_days = [r["date"] for r in con.execute(q + " ORDER BY date LIMIT ?", args + [n_days])]
    if not all_days:
        flash("This dataset has no dates in that range.", "warning")
        return redirect(url_for("index"))
    os.makedirs(config.WORK_DIR, exist_ok=True)
    prev_run, made = None, []
    for day in all_days:
        with db.connect() as con:
            rows = con.execute("SELECT aid, date, label, title, text FROM articles "
                               "WHERE dataset_id=? AND date=?", (ds, day)).fetchall()
        tsv = os.path.join(config.WORK_DIR, f"day_{ds}_{day}.tsv")
        with open(tsv, "w", encoding="utf-8", newline="") as f:
            f.write("id\tdate\tlabel\ttitle\ttext\n")
            for r in rows:
                f.write("\t".join(r) + "\n")
        try:
            result = runner.run_engine(tsv, min(k, len(rows)), procs, 1)
        except runner.EngineError as e:
            flash(f"{day}: {e}", "danger")
            continue
        finally:
            os.remove(tsv)
        run_id = db.save_run(ds, result, day=day)
        if prev_run:
            with db.connect() as con:
                tracking.link_runs(con, prev_run, run_id)
        prev_run = run_id
        made.append(day)
    if not made:
        return redirect(url_for("index"))
    flash(f"Daily digest ready for {len(made)} days.", "success")
    return redirect(url_for("digest", dataset_id=ds, day=made[-1]))


@app.route("/digest/<int:dataset_id>")
def digest(dataset_id):
    with db.connect() as con:
        d = con.execute("SELECT * FROM datasets WHERE id=?", (dataset_id,)).fetchone()
        if d is None:
            abort(404)
        days = [r["day"] for r in con.execute(
            "SELECT DISTINCT day FROM runs WHERE dataset_id=? AND day IS NOT NULL ORDER BY day", (dataset_id,))]
        if not days:
            flash("No daily digest yet. Use 'Build daily digest' first.", "warning")
            return redirect(url_for("index"))
        day = request.args.get("day") or days[-1]
        r = con.execute("SELECT * FROM runs WHERE dataset_id=? AND day=? ORDER BY id DESC LIMIT 1",
                        (dataset_id, day)).fetchone()
        if r is None:
            abort(404)
        cards = topic_cards(con, r["id"])
        for c in cards:
            if c["prev_topic_id"]:
                p = con.execute("SELECT label FROM topics WHERE id=?", (c["prev_topic_id"],)).fetchone()
                c["prev_label"] = p["label"] if p else ""
    return render_template("digest.html", d=d, days=days, day=day, cards=cards, run=r)


@app.errorhandler(404)
def not_found(e):
    return render_template("message.html", title="Not found", text="That page does not exist."), 404


@app.errorhandler(413)
def too_big(e):
    return render_template("message.html", title="File too large", text="The upload limit is 500 MB."), 413


if __name__ == "__main__":
    app.run(debug=os.environ.get("ND_DEBUG") == "1")
