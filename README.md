# Open-set re-identification

Enrol a name with 1–5 images. Upload a query to see the nearest five distinct targets and a **known** or **new** decision. This is a Market-1501 pedestrian research prototype. It has not been evaluated on vessels.

## Run locally

On Windows with Docker Desktop running, double-click **Start-ReID.cmd** to build the app and open the browser. The terminal command below works across platforms. Stop the detached services with `docker compose down`.

**Clear gallery** asks before removing all enrolments from the active database. This leaves original files and model weights untouched. A browser refresh or container restart keeps enrolments. For a practical demo, photograph the same object from two angles. Enrol one view, query the other and then try an unseen object. These object tests illustrate the interface. Use the Market-1501 evaluation for evidence of cross-camera pedestrian performance.


With Docker Desktop running, use `docker compose up` and open [localhost:8080](http://localhost:8080). The first build downloads CPU dependencies. The bundled checkpoint needs no dataset or GPU. Nginx serves the UI and proxies FastAPI. SQLite stores embeddings and thumbnails in the gallery volume. Use `docker compose down` to stop and retain data. Upgrading from v1? Run `docker compose up --build` and re-enrol targets. The original database remains in the volume. Version 2 uses gallery-v2.sqlite to avoid mixing incompatible vectors.

```sh
curl -F "name=Amber" -F "images=@samples/amber.png" http://localhost:8080/targets
curl -F "image=@samples/amber.png" http://localhost:8080/identify
curl http://localhost:8080/health
```

With only Amber enrolled, violet.png and lagoon.png both return new. For invalid input, submit a text file as an image via curl. Use curl.exe in Windows PowerShell. The synthetic PNGs are original test fixtures for the API. Exact repeats check the pipeline, not cross-camera accuracy. For an isolated Docker test on Windows, leave port 8080 free and run `./smoke.ps1`.

## Results

Intel Core i5-13420H, CPU, 128 × 64 RGB, 512 normalized float32 features. Scores are cosine similarities, not probabilities. The closest image per name wins. A distance of 1 minus similarity above the calibrated limit yields **new**.

| Model | Rank-1 | mAP | Strangers accepted | Known rejected |
|---|---:|---:|---:|---:|
| Baseline, no training | 9.62% | 3.18% | 75.09% | 26.29% |
| Your trained model | 58.11% | 34.12% | 41.88% | 34.17% |

The best Kaggle checkpoint (epoch 19 of 20 on a Tesla T4) improved Rank-1 from 23.75% in [v1](experiments/v1/test.json) to 58.11%. At the validation-selected distance limit of 0.26, false links to strangers fell from 708 to 348 of 831. Rejections of known targets rose from 317 to 867 of 2,537. These errors warrant human review. See [raw results](test.json) and [five error captions](failure_notes.txt).

Warm handler latency on six synthetic references was 26.83 ms median and 41.54 ms p95 across 30 requests, excluding HTTP.

Retrieval excludes junk and same-ID same-camera images to avoid rewarding trivial same-view repeats. For open-set scoring, every fourth sorted query identity is removed from the gallery. A wrong name that passes the limit is a retrieval error, not a rejection.

## Reproduce

Use Python 3.12 in a virtual environment. Install CPU PyTorch and torchvision from the [PyTorch index](https://download.pytorch.org/whl/cpu), then `pip install -r requirements.txt`. Run `python -m unittest` and `python benchmark.py` against the bundled checkpoint.

For research use only, run `python download.py` and `python prepare.py` to fetch and verify [Market-1501](https://zheng-lab-anu.github.io/Project/project_reid.html) and torchvision ImageNet weights. Run `python evaluate_gpu.py` to reproduce validation, then `python evaluate_gpu.py --test` for the bundled model. Outputs go in data/recheck. To retrain, import [Kaggle_ReID.ipynb](Kaggle_ReID.ipynb) in a private GPU notebook with Internet enabled. See [training history](history.json), [experiment notes](EXPERIMENT.md), [scaling answers](SCALING.md) and [walkthrough outline](VIDEO.md).

Built with AI assistance for implementation, tests and documentation. The backbone and ImageNet parameters come from torchvision ResNet-18. Dataset images stay outside Git.
