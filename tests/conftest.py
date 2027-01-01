import os
import shutil
import subprocess

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENGINE = os.path.join(ROOT, "engine")
SERIAL = os.path.join(ENGINE, "newsdigest_serial")
PARALLEL = os.path.join(ENGINE, "newsdigest_parallel")
BBC = os.path.join(ROOT, "data", "bbc.tsv")


def mpirun(np, threads=1):
    cmd = ["mpirun", "--bind-to", "none", "--oversubscribe", "-np", str(np)]
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        cmd.insert(1, "--allow-run-as-root")
    return cmd, dict(os.environ, OMP_NUM_THREADS=str(threads))


@pytest.fixture(scope="session")
def have_mpi():
    if not (shutil.which("mpirun") and os.path.exists(PARALLEL)):
        pytest.skip("mpirun or parallel engine not available")


def write_tsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        f.write("id\tdate\tlabel\ttitle\ttext\n")
        for r in rows:
            f.write("\t".join(r) + "\n")
    return path
