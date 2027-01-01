"""
demo_setup.py - fill the web app database for a demo in one command.

    python tools/demo_setup.py            (from the project folder)

Loads data/bbc.tsv and data/huffpost.tsv, runs the engine on BBC (K=6) and builds a
7-day digest from HuffPost starting 2018-05-01. Then start the app: cd webapp && python app.py
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "webapp"))
os.chdir(os.path.join(ROOT, "webapp"))

import app as webapp  # noqa: E402

client = webapp.app.test_client()


def load(path, name):
    if not os.path.exists(path):
        print("skipping, not found:", path)
        return None
    print("loading", name, "...")
    return webapp.db.add_dataset(name, path)


bbc = load(os.path.join(ROOT, "data", "bbc.tsv"), "BBC News (2,224)")
hp = load(os.path.join(ROOT, "data", "huffpost.tsv"), "HuffPost (209k, dated)")
procs = os.environ.get("ND_PROCS", "2")
if bbc:
    r = client.post("/run", data={"dataset_id": bbc, "k": 6, "processes": procs, "threads": 1})
    print("BBC run:", r.status_code)
if hp:
    r = client.post("/daily", data={"dataset_id": hp, "k": 5, "days": 7, "start": "2018-05-01",
                                    "processes": procs})
    print("HuffPost daily digest:", r.status_code)
print("done. Start the app with:  cd webapp && python app.py")
