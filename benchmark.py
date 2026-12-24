"""Measure warm API calls in an isolated temporary gallery."""
import os
import time
import tempfile
from pathlib import Path
import numpy as np
from fastapi.testclient import TestClient

with tempfile.TemporaryDirectory() as tmp:
    os.environ['DATABASE'] = str(Path(tmp)/'gallery.sqlite')
    from app import app
    with TestClient(app) as client:
        for p in sorted(Path('samples').glob('*.png')):
            sample = (p.name,p.read_bytes(),'image/png')
            client.post('/targets', data={'name':p.stem}, files={'images':sample}).raise_for_status()
        durations = []
        for i in range(33):
            start = time.perf_counter()
            r = client.post('/identify',files={'image':sample})
            durations.append((time.perf_counter()-start)*1000)
            assert r.json()['match'] == p.stem
        print('Six targets, 30 warm requests, in-process CPU, ms p50/p95:',
              np.percentile(durations[3:],[50,95]).round(2))
