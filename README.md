# Open-set re-identification

Enrol a name with 1–5 images. Upload a query to see the nearest five distinct targets and a **known** or **new** decision. This is a Market-1501 pedestrian research prototype. It has not been evaluated on vessels.

## Run locally

With Docker Desktop running, use `docker compose up` and open [localhost:8080](http://localhost:8080). The first build downloads CPU dependencies. The bundled checkpoint needs no dataset or GPU. Nginx serves the UI and proxies FastAPI. SQLite stores embeddings and thumbnails in the gallery volume. Use `docker compose down` to stop and retain data.

```sh
curl -F "name=Amber" -F "images=@samples/amber.png" http://localhost:8080/targets
curl -F "image=@samples/amber.png" http://localhost:8080/identify
curl http://localhost:8080/health
```

With only Amber enrolled, try violet.png for a new result and lagoon.png for a false match. Use curl.exe in Windows PowerShell. The synthetic PNGs are original test fixtures for the API. Exact repeats check the pipeline, not cross-camera accuracy. For an isolated Docker test on Windows, leave port 8080 free and run `./smoke.ps1`.

## Results

Intel Core i5-13420H, CPU, 128 × 64 RGB, 512 normalized float32 features. Scores are cosine similarities, not probabilities. The closest image per name wins. A distance of 1 minus similarity above the calibrated limit yields **new**.

| Model | Rank-1 | mAP | Strangers accepted | Known rejected |
|---|---:|---:|---:|---:|
| Baseline, no training | 9.62% | 3.18% | 75.09% | 26.29% |
| Your trained model | 23.75% | 10.74% | 85.20% | 12.50% |

The trained model improved retrieval but accepted **708 of 831 strangers** in the larger test gallery. This is unsuitable for automatic identity decisions. The 0.32 limit accepted 24% of validation strangers. We retained that limit to keep the test independent. See [raw results](test.json) and [five error captions](failure_notes.txt).

Warm handler latency on six synthetic references was 48.40 ms median and 68.13 ms p95 across 30 requests, excluding HTTP.

Retrieval excludes junk and same-ID same-camera images to avoid rewarding trivial same-view repeats. For open-set scoring, every fourth sorted query identity is removed from the gallery. A wrong name that passes the limit is a retrieval error, not a rejection.

## Reproduce

Use Python 3.12 in a virtual environment. Install CPU PyTorch and torchvision from the [PyTorch index](https://download.pytorch.org/whl/cpu), then `pip install -r requirements.txt`. Run `python -m unittest` and `python benchmark.py` against the bundled checkpoint.

For research use only, run `python download.py` and `python prepare.py` to fetch and verify [Market-1501](https://zheng-lab-anu.github.io/Project/project_reid.html) and torchvision ImageNet weights. Run `python train.py`, then `python train.py --test`, then `python export_model.py` to replace the bundled model. Start a separate empty gallery for new weights. See [experiment notes](EXPERIMENT.md), [scaling answers](SCALING.md) and [walkthrough outline](VIDEO.md).

Built with AI assistance for implementation, tests and documentation. The backbone and ImageNet parameters come from torchvision ResNet-18. Dataset images stay outside Git.
