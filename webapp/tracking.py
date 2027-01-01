"""Follow a topic over days: link each day's topics to the most similar topic of the day before."""
import json
import math

import config


def cosine(a, b):
    """a, b: dicts word -> weight (the 'terms' saved for every topic)."""
    dot = sum(w * b[t] for t, w in a.items() if t in b)
    na = math.sqrt(sum(w * w for w in a.values()))
    nb = math.sqrt(sum(w * w for w in b.values()))
    return dot / (na * nb) if na and nb else 0.0


def link_runs(con, prev_run_id, run_id):
    """Set prev_topic_id for every topic of run_id whose best match in prev_run_id is good enough."""
    prev = [(r["id"], json.loads(r["terms"])) for r in
            con.execute("SELECT id, terms FROM topics WHERE run_id=?", (prev_run_id,))]
    for row in con.execute("SELECT id, terms FROM topics WHERE run_id=?", (run_id,)).fetchall():
        terms = json.loads(row["terms"])
        best, best_sim = None, 0.0
        for pid, pterms in prev:
            s = cosine(terms, pterms)
            if s > best_sim:
                best, best_sim = pid, s
        if best is not None and best_sim >= config.TRACK_THRESHOLD:
            con.execute("UPDATE topics SET prev_topic_id=?, prev_similarity=? WHERE id=?",
                        (best, best_sim, row["id"]))


def chain(con, topic_id):
    """The story of one topic: earlier days first, then later days (following the links)."""
    back, t = [], con.execute("SELECT * FROM topics WHERE id=?", (topic_id,)).fetchone()
    while t is not None:
        back.append(t)
        t = con.execute("SELECT * FROM topics WHERE id=?", (t["prev_topic_id"],)).fetchone() \
            if t["prev_topic_id"] else None
    back.reverse()
    fwd, cur = [], topic_id
    while True:
        nxt = con.execute("SELECT * FROM topics WHERE prev_topic_id=? ORDER BY prev_similarity DESC LIMIT 1",
                          (cur,)).fetchone()
        if nxt is None:
            break
        fwd.append(nxt)
        cur = nxt["id"]
    return back + fwd
