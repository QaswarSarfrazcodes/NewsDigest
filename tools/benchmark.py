"""
benchmark.py - Phase 6: time, speedup and efficiency on 1, 2, 4, 8 processes/threads
for three input sizes. Writes results/benchmark.csv, results/benchmark.md and PNG graphs.

Run from the project folder (Linux/WSL/Colab):
    python tools/benchmark.py data/agnews.tsv --sizes 10000 50000 120000 --repeats 3

Speedup    = T(serial) / T(parallel)
Efficiency = Speedup / number of workers
Each setting is run --repeats times and the median time is used.
"""
import argparse
import csv
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SERIAL = os.path.join(ROOT, "engine", "newsdigest_serial")
PARALLEL = os.path.join(ROOT, "engine", "newsdigest_parallel")


def subset(src, n, folder):
    """First n articles of src (prepare_data.py already shuffled them)."""
    out = os.path.join(folder, f"subset_{n}.tsv")
    with open(src, encoding="utf-8") as f, open(out, "w", encoding="utf-8") as g:
        for i, line in enumerate(f):
            if i > n:
                break
            g.write(line)
    return out


def run_once(cmd, env, out):
    p = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if p.returncode != 0:
        sys.exit("engine failed:\n" + " ".join(cmd) + "\n" + p.stderr[-2000:])
    with open(out) as f:
        return json.load(f)["timing"]


def mpi_cmd(np):
    cmd = ["mpirun", "--bind-to", "none", "--oversubscribe", "-np", str(np)]
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        cmd.insert(1, "--allow-run-as-root")
    return cmd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input", help="articles.tsv to take the subsets from")
    ap.add_argument("--sizes", type=int, nargs="+", default=[10000, 50000, 120000])
    ap.add_argument("--workers", type=int, nargs="+", default=[1, 2, 4, 8])
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", default=os.path.join(ROOT, "results"))
    ap.add_argument("--plot-only", action="store_true", help="redraw graphs from results/benchmark.csv")
    a = ap.parse_args()
    if a.plot_only:
        with open(os.path.join(a.out, "benchmark.csv")) as f:
            rows = [{k: (v if k == "mode" else float(v) if v else 0.0) for k, v in r.items()}
                    for r in csv.DictReader(f)]
        for r in rows:
            r["size"], r["workers"] = int(r["size"]), int(r["workers"])
        plot(rows, sorted({r["size"] for r in rows}), sorted({r["workers"] for r in rows if r["mode"] != "serial"}), a.out)
        return
    if not shutil.which("mpirun"):
        sys.exit("mpirun not found")
    os.makedirs(a.out, exist_ok=True)
    tmp = tempfile.mkdtemp()
    out_json = os.path.join(tmp, "o.json")
    print(f"machine has {os.cpu_count()} logical cores")

    rows = []
    for n in a.sizes:
        inp = subset(a.input, n, tmp)
        base = [SERIAL, inp, out_json, "-k", str(a.k), "-iters", str(a.iters)]
        settings = [("serial", 1, 1, base, {})]
        for w in a.workers:
            settings.append(("mpi", w, 1, mpi_cmd(w) + [PARALLEL] + base[1:], {"OMP_NUM_THREADS": "1"}))
        for w in a.workers:
            settings.append(("openmp", w, w, mpi_cmd(1) + [PARALLEL] + base[1:], {"OMP_NUM_THREADS": str(w)}))
        for mode, workers, threads, cmd, extra in settings:
            env = dict(os.environ, **extra)
            times = [run_once(cmd, env, out_json) for _ in range(a.repeats)]
            med = {k: statistics.median(t[k] for t in times) for k in times[0]}
            rows.append({"size": n, "mode": mode, "workers": workers, **med})
            print(f"n={n:>7} {mode:>6} workers={workers}: total={med['total']:.3f}s "
                  f"kmeans={med['kmeans']:.3f}s")

    # speedup and efficiency against the serial engine of the same size
    for r in rows:
        t1 = next(x["total"] for x in rows if x["size"] == r["size"] and x["mode"] == "serial")
        r["speedup"] = t1 / r["total"]
        r["efficiency"] = r["speedup"] / r["workers"]

    keys = ["size", "mode", "workers", "read", "distribute", "tfidf", "kmeans", "summary",
            "total", "speedup", "efficiency"]
    with open(os.path.join(a.out, "benchmark.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(r[k], 4) if isinstance(r.get(k), float) else r.get(k, "")) for k in keys})

    with open(os.path.join(a.out, "benchmark.md"), "w") as f:
        f.write(f"Machine: {os.cpu_count()} logical cores. K={a.k}, {a.iters} K-means iterations, "
                f"median of {a.repeats} runs.\n\n")
        f.write("| Articles | Mode | Workers | Time (s) | Speedup | Efficiency |\n|---|---|---|---|---|---|\n")
        for r in rows:
            f.write(f"| {r['size']} | {r['mode']} | {r['workers']} | {r['total']:.3f} | "
                    f"{r['speedup']:.2f} | {r['efficiency']:.2f} |\n")
    plot(rows, a.sizes, a.workers, a.out)
    print("results written to", a.out)


def plot(rows, sizes, workers, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    BLUE, ORANGE, GRAY, TEXT, GRID = "#257de0", "#f47230", "#9a9a9a", "#191919", "#e6e6e6"
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": TEXT,
                         "xtick.color": "#666666", "ytick.color": "#666666"})

    def panel_chart(metric, ylabel, fname, ideal):
        fig, axes = plt.subplots(1, len(sizes), figsize=(4.2 * len(sizes), 3.6), sharey=True)
        axes = axes if len(sizes) > 1 else [axes]
        for ax, n in zip(axes, sizes):
            for mode, color, name in (("mpi", BLUE, "MPI processes"), ("openmp", ORANGE, "OpenMP threads")):
                pts = sorted((r["workers"], r[metric]) for r in rows if r["size"] == n and r["mode"] == mode)
                xs, ys = zip(*pts)
                ax.plot(xs, ys, color=color, lw=2, marker="o", ms=6, label=name,
                        markeredgecolor="white", markeredgewidth=1.5)
                ax.annotate(f"{ys[-1]:.2f}", (xs[-1], ys[-1]), textcoords="offset points",
                            xytext=(6, 0), va="center", fontsize=9, color=TEXT)
            if ideal == "linear":
                ax.plot(workers, workers, color=GRAY, lw=1, ls="--", label="ideal")
            elif ideal == "one":
                ax.axhline(1.0, color=GRAY, lw=1, ls="--", label="ideal")
            ax.set_title(f"{n:,} articles", color=TEXT, fontsize=11)
            ax.set_xlabel("workers")
            ax.set_xticks(workers)
            ax.grid(axis="y", color=GRID, lw=0.8)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
        axes[0].set_ylabel(ylabel)
        axes[0].legend(frameon=False, fontsize=9, loc="upper left")
        fig.tight_layout()
        fig.savefig(os.path.join(out, fname), dpi=150, facecolor="white")
        plt.close(fig)

    panel_chart("speedup", "speedup (x)", "speedup.png", "linear")
    panel_chart("efficiency", "efficiency", "efficiency.png", "one")
    panel_chart("total", "time (seconds)", "time.png", None)

    # where the time goes: serial run of the largest size, one bar per phase
    n = max(sizes)
    s = next(r for r in rows if r["size"] == n and r["mode"] == "serial")
    phases = [p for p in ("read", "tfidf", "kmeans", "summary") if p in s]
    fig, ax = plt.subplots(figsize=(6, 3))
    vals = [s[p] for p in phases]
    ax.barh(phases[::-1], vals[::-1], color=BLUE, height=0.55)
    for i, v in enumerate(vals[::-1]):
        ax.text(v, i, f" {v:.2f} s", va="center", fontsize=9, color=TEXT)
    ax.set_xlabel("seconds")
    ax.set_title(f"Serial engine, {n:,} articles: time per phase", color=TEXT, fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "phases.png"), dpi=150, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
