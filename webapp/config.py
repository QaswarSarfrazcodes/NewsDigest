"""Settings for the web app. Each value can be changed with an environment variable."""
import os
import platform

BASE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(BASE)
IS_WINDOWS = platform.system() == "Windows"
EXE = ".exe" if IS_WINDOWS else ""

DB_PATH = os.environ.get("ND_DB", os.path.join(BASE, "newsdigest.db"))
WORK_DIR = os.environ.get("ND_WORK", os.path.join(BASE, "runs"))          # temp input/output files
UPLOAD_DIR = os.environ.get("ND_UPLOADS", os.path.join(BASE, "uploads"))

SERIAL_ENGINE = os.environ.get("ND_SERIAL", os.path.join(ROOT, "engine", "newsdigest_serial" + EXE))
PARALLEL_ENGINE = os.environ.get("ND_PARALLEL", os.path.join(ROOT, "engine", "newsdigest_parallel" + EXE))

# mpirun on Linux/WSL, mpiexec on Windows (MS-MPI). Extra flags can be added with ND_MPI_FLAGS.
MPI_LAUNCHER = os.environ.get("ND_MPIRUN", "mpiexec" if IS_WINDOWS else "mpirun")
MPI_FLAGS = os.environ.get("ND_MPI_FLAGS", "" if IS_WINDOWS else "--bind-to none --oversubscribe").split()

DEFAULT_K = int(os.environ.get("ND_K", "10"))
DEFAULT_PROCS = int(os.environ.get("ND_PROCS", "2"))
DEFAULT_THREADS = int(os.environ.get("ND_THREADS", "1"))
ENGINE_TIMEOUT = int(os.environ.get("ND_TIMEOUT", "1800"))                # seconds

# day-to-day tracking: topics with term similarity above this are "the same story"
TRACK_THRESHOLD = float(os.environ.get("ND_TRACK", "0.30"))
