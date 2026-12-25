# Walkthrough outline (record in your own voice)

- 0:00–0:50. Show a fresh clone and run docker compose up. Explain the first build delay. Cut the wait transparently.
- 0:50–2:00. Open localhost:8080. Enrol a sample, query it, show /health and demonstrate invalid input. With only Amber enrolled, try amber.png (known, 1.000), violet.png (new, about 0.539), then lagoon.png (new, about 0.552, previously a false match at 0.741). These are synthetic objects outside the training domain. Add four more names after this demonstration to show the ranked list. Explain the difference between a similarity and a probability.
- 2:00–3:00. Trace index.html → nginx.conf → identify in app.py → model.py → SQLite → closest references → decision. Explain persistence and what happens with fewer than five names.
- 3:00–4:20. Open train.py and metrics.py. Explain the frozen body, final block, 8 × 4 batch, triplet loss and identity loss. Show training logs, validation-only limit and results. Explain the cost of accepting a stranger.
- 4:20–5:40. Run python review.py after preparing the dataset. Show all five wrong pairs and discuss their captions. Keep the images outside Git.
- 5:40–6:30. Describe AI use accurately. Mention the generated pipeline, tests and documentation. Describe only checks you actually ran or reviewed. Explain the largest remaining failure and what vessel-specific validation would require.
- Upload the recording to an accessible link. Check it signed out. Submit it with the repo and the five form answers.
