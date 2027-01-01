"""Engine tests: parallel results must match the serial version, bad input must fail cleanly.
Run from the project folder:  pytest -v tests"""
import json
import os
import subprocess

import pytest
from conftest import BBC, ENGINE, PARALLEL, ROOT, SERIAL, mpirun, write_tsv


def run_serial(inp, out, k=5, extra=()):
    return subprocess.run([SERIAL, inp, out, "-k", str(k), *extra], capture_output=True, text=True)


def run_parallel(inp, out, np=2, threads=1, k=5, extra=()):
    cmd, env = mpirun(np, threads)
    return subprocess.run(cmd + [PARALLEL, inp, out, "-k", str(k), *extra],
                          capture_output=True, text=True, env=env)


def test_unit_functions(tmp_path):
    exe = str(tmp_path / "test_common")
    subprocess.run(["g++", "-std=c++17", "-I", os.path.join(ENGINE, "src"),
                    os.path.join(ROOT, "tests", "test_common.cpp"), "-o", exe], check=True)
    p = subprocess.run([exe], capture_output=True, text=True)
    assert p.returncode == 0, p.stderr


@pytest.mark.parametrize("np,threads", [(1, 1), (1, 2), (2, 1), (3, 1), (2, 2), (4, 1)])
def test_parallel_matches_serial(tmp_path, have_mpi, np, threads):
    if not os.path.exists(BBC):
        pytest.skip("data/bbc.tsv missing (run tools/prepare_data.py)")
    s_out, p_out = tmp_path / "s.json", tmp_path / "p.json"
    s_as, p_as = tmp_path / "s.txt", tmp_path / "p.txt"
    assert run_serial(BBC, str(s_out), extra=("-assign", str(s_as))).returncode == 0
    r = run_parallel(BBC, str(p_out), np, threads, extra=("-assign", str(p_as)))
    assert r.returncode == 0, r.stderr
    assert s_as.read_text() == p_as.read_text()            # every article in the same cluster
    s, p = json.loads(s_out.read_text()), json.loads(p_out.read_text())
    assert [t["label"] for t in s["topics"]] == [t["label"] for t in p["topics"]]
    assert [t["summary"] for t in s["topics"]] == [t["summary"] for t in p["topics"]]
    assert s["num_articles"] == p["num_articles"] == 2224


def test_output_is_complete(tmp_path):
    out = tmp_path / "o.json"
    assert run_serial(BBC, str(out), k=5).returncode == 0
    d = json.loads(out.read_text())
    assert sum(t["size"] for t in d["topics"]) == d["num_articles"]
    ids = [a["id"] for t in d["topics"] for a in t["articles"]]
    assert len(ids) == len(set(ids))                           # nobody in two topics
    for t in d["topics"]:
        assert len(t["label"]) == 5 and 1 <= len(t["summary"]) <= 3


def test_missing_file(tmp_path, have_mpi):
    assert run_serial("no_such_file.tsv", str(tmp_path / "o.json")).returncode != 0
    assert run_parallel("no_such_file.tsv", str(tmp_path / "o.json")).returncode != 0


def test_empty_and_header_only(tmp_path):
    empty = tmp_path / "empty.tsv"
    empty.write_text("")
    assert run_serial(str(empty), str(tmp_path / "o.json")).returncode != 0
    header = write_tsv(str(tmp_path / "h.tsv"), [])
    assert run_serial(header, str(tmp_path / "o.json")).returncode != 0


def test_more_topics_than_articles(tmp_path, have_mpi):
    rows = [("a1", "", "x", "Cricket", "Pakistan beat England in the cricket final in Lahore."),
            ("a2", "", "x", "Oil", "Oil prices rose again as markets worried about supply."),
            ("a3", "", "x", "Film", "The new film won the best picture award at the festival.")]
    inp = write_tsv(str(tmp_path / "t.tsv"), rows)
    out = tmp_path / "o.json"
    assert run_serial(inp, str(out), k=10).returncode == 0
    assert json.loads(out.read_text())["k"] == 3
    r = run_parallel(inp, str(out), np=4, k=10)              # more processes than articles too
    assert r.returncode == 0, r.stderr
    assert json.loads(out.read_text())["k"] == 3


def test_single_article_and_bad_lines(tmp_path):
    p = tmp_path / "t.tsv"
    p.write_text("id\tdate\tlabel\ttitle\ttext\nbroken line without tabs\n"
                 "a1\t\tx\tOnly one\tJust one article about the economy and inflation in Pakistan.\n",
                 encoding="utf-8")
    out = tmp_path / "o.json"
    r = run_serial(str(p), str(out), k=3)
    assert r.returncode == 0 and "skipping line 2" in r.stderr
    assert json.loads(out.read_text())["num_articles"] == 1


def test_non_english_and_symbols(tmp_path):
    rows = [("u1", "", "x", "اردو خبر", "یہ ایک اردو خبر ہے۔ Lahore weather was hot today."),
            ("u2", "", "x", "Symbols", "$$$ ### @@@ 12345 !!! ??? ..."),
            ("u3", "", "x", "Normal", "Karachi markets closed early because of heavy rain in the city.")]
    inp = write_tsv(str(tmp_path / "t.tsv"), rows)
    out = tmp_path / "o.json"
    assert run_serial(inp, str(out), k=2).returncode == 0
    json.loads(out.read_text(encoding="utf-8"))               # still valid JSON


def test_bad_k(tmp_path):
    assert run_serial(BBC, str(tmp_path / "o.json"), k=0).returncode != 0
