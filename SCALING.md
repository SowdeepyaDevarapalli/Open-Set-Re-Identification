# Scaling answers

## 1. Ten million images

Each reference has 512 float32 values. At 4 bytes each, 1,000 vectors occupy 2,048,000 bytes and 10 million occupy 20.48 GB (19.07 GiB), excluding photos, IDs and index overhead. The current SQLite scan would exceed the laptop budget. With 41.54 ms warm p95 on six targets, about 158 ms remains for additional search and transport as a rough budget. I would try FAISS IVF-PQ with 4,096 lists and 64 one-byte codes per vector. Codes take 640 MB, 64-bit IDs another 80 MB and float32 centroids about 8.4 MB. Probing 32 balanced lists examines roughly 78,125 codes. I would rerank 100 candidates using original vectors on SSD. Unprobed lists and quantization can hide true neighbours. Measure recall@5 against exact search and p95 end-to-end latency, including image inference, before promising 200 ms. Increase probes if recall is low and recalibrate the rejection limit after indexing.

## 2. More strangers

With a fixed limit, extra gallery entries give a stranger more chances to match. Treating each original-sized gallery as an independent trial with false acceptance probability p, 100 such galleries give 1 − (1 − p)^100. On validation 2 of 25 strangers passed, so the independence estimate is 1 - 0.92^100, about 99.98%. This is an illustration. Repeated views and visually similar targets correlate the scores. I would sample increasing gallery sizes, hold out stranger identities, and measure false acceptances per query alongside known rejections. Set a new limit on representative validation data for each gallery size. A tighter limit raises the review workload. Route borderline cases to an operator and monitor false alerts per shift.

## 3. Switching models

Keep authorized source images, stable image and identity IDs, preprocessing versions, deletions and a change log. The current demo retains only thumbnails, which lose detail. I would add protected originals before scaling. Snapshot the gallery, keep serving version A, and backfill a separate B index. Dual-write new enrolments and replay deletions and corrections. At an assumed 100 images/s, 10 million images take 100,000 seconds or 27.8 hours. Two full float32 copies need 40.96 GB before overhead. Verify coverage and shadow-test B with its own calibrated limit. Atomically switch the encoder, index and limit together. Keep A current during a rollback window. Without reusable source images, affected targets need re-enrolment.

## 4. Appearance changes

Our 0.26 distance limit rejected 33 of 75 known queries on validation. A repaint or night view may increase the nearest distance beyond the limit or bring another target closer. Today the best reference wins. Adding a second appearance can improve coverage but also increases accidental matches. I would retain the original references, queue suspected changes for review and require independent confirmation from a trusted observation or vessel identifier. Never update a profile from an automatic match alone. Store the new view with timestamp, source, reviewer and version. Test day/night and changed-paint cases separately. Roll back incorrect associations and recheck the limit as the number of references grows.

## 5. Three disconnected sites

Assign each site a unique prefix and each event a unique ID. Keep an append-only log of enrolments, corrections, merges and deletions. Export signed monthly bundles with a per-site sequence manifest. Encrypt for authorized receiving sites using established tools, with keys stored separately from the drive. On import verify signatures, scan files in isolation, reject missing or conflicting records and ignore already imported events. Each batch can have two other recipients, giving 3 × 2 = 6 directed deliveries per cycle. Exchange acknowledgements on the next trip and resend missing events. Flag likely duplicates for human review, keep local names as aliases under a stable canonical ID and record reversible merges. Re-embed locally if model versions differ.
