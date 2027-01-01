"""Runs the C++ engine as a separate process and reads its output.json."""
import json
import os
import shutil
import subprocess
import time

import config


class EngineError(Exception):
    pass


def build_command(input_tsv, output_json, k, processes, threads):
    if processes >= 1 and os.path.exists(config.PARALLEL_ENGINE) and shutil.which(config.MPI_LAUNCHER):
        return [config.MPI_LAUNCHER, *config.MPI_FLAGS, "-np", str(processes),
                config.PARALLEL_ENGINE, input_tsv, output_json, "-k", str(k)]
    if os.path.exists(config.SERIAL_ENGINE):
        return [config.SERIAL_ENGINE, input_tsv, output_json, "-k", str(k)]
    raise EngineError("engine not found. Build it first (see README): " + config.PARALLEL_ENGINE)


def run_engine(input_tsv, k=config.DEFAULT_K, processes=config.DEFAULT_PROCS, threads=config.DEFAULT_THREADS):
    """Run the engine on one articles.tsv file. Returns the parsed result dict."""
    if not os.path.exists(input_tsv):
        raise EngineError(f"input file not found: {input_tsv}")
    os.makedirs(config.WORK_DIR, exist_ok=True)
    out = os.path.join(config.WORK_DIR, f"result_{int(time.time() * 1000)}.json")
    cmd = build_command(input_tsv, out, k, processes, threads)
    env = dict(os.environ, OMP_NUM_THREADS=str(max(1, threads)))
    if os.name != "nt" and hasattr(os, "geteuid") and os.geteuid() == 0 and "mpirun" in cmd[0]:
        cmd.insert(1, "--allow-run-as-root")          # only needed when running as root (Docker/Colab)
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=config.ENGINE_TIMEOUT)
    except subprocess.TimeoutExpired:
        raise EngineError("engine took too long and was stopped")
    if p.returncode != 0 or not os.path.exists(out):
        msg = (p.stderr or p.stdout or "").strip().splitlines()
        raise EngineError("engine failed: " + (msg[-1] if msg else f"exit code {p.returncode}"))
    with open(out, encoding="utf-8") as f:
        result = json.load(f)
    os.remove(out)
    result["command"] = " ".join(cmd)
    return result
