# NewsDigest: news clustering and summary app

Group 7, Parallel and Distributed Computing semester project (project 57).
Members: Syeda Sara, Qaswar,Nabeel Ahmed, 

NewsDigest reads thousands of news articles, groups them into topics with K-means on TF-IDF
vectors, and writes a short summary for every topic. The engine is C++ with MPI and OpenMP.
The web app is Python Flask.

## Quick start (Linux, WSL or Colab)

```bash
sudo apt install build-essential openmpi-bin libopenmpi-dev
pip install -r requirements.txt

make -C engine                                   # builds newsdigest_serial and newsdigest_parallel
OMP_NUM_THREADS=2 mpirun --bind-to none -np 2 engine/newsdigest_parallel data/bbc.tsv out.json -k 5

python -m pytest -q tests                        # 19 tests
python tools/demo_setup.py                       # loads BBC + HuffPost into the web app
cd webapp && python app.py                       # open http://127.0.0.1:5000
```

On Windows without WSL see `engine/build_windows.bat` (MS-MPI + Visual Studio).
For Google Colab open `colab/NewsDigest_Colab.ipynb` and upload this zip.

## Folders

| Folder | What is inside |
|---|---|
| `engine/src` | `common.hpp` (shared code), `serial.cpp` (phase 2), `parallel.cpp` (phase 3) |
| `webapp` | Flask app: `app.py`, `db.py`, `runner.py`, `tracking.py`, templates |
| `tools` | `prepare_data.py`, `benchmark.py`, `eval_summary.py`, `demo_setup.py` |
| `tests` | C++ unit tests, engine tests, web app tests (pytest) |
| `data` | the five datasets already converted to `articles.tsv` format |
| `results` | benchmark table and graphs, sample engine outputs |
| `docs` | implementation guide and screenshots |
| `colab` | Google Colab notebook |
