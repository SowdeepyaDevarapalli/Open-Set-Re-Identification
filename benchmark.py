"""Measure warm identify handler calls in an isolated temporary gallery."""
import os
import time
import tempfile
from io import BytesIO
from pathlib import Path
import numpy as np
from fastapi import UploadFile, HTTPException

def sample(p):
    return UploadFile(BytesIO(p.read_bytes()),filename=p.name)

with tempfile.TemporaryDirectory() as tmp:
    os.environ['DATABASE'] = str(Path(tmp)/'gallery.sqlite')
    from app import enroll, identify, health, thumbnail
    samples = sorted(Path('samples').glob('*.png'))
    assert identify(sample(samples[0]))['status']=='new'
    try:
        identify(UploadFile(BytesIO(b'bad')))
    except HTTPException as err:
        assert err.status_code==400
    else:
        raise AssertionError('Invalid image accepted')
    for p in samples:
        enroll(p.stem,[sample(p)])
    assert health()['targets']==6
    durations = []
    for i in range(33):
        query = sample(samples[i%6])
        start = time.perf_counter()
        r = identify(query)
        durations.append((time.perf_counter()-start)*1000)
        assert r['match'] == samples[i%6].stem
        assert len(r['closest']) == 5
    assert thumbnail(1).body
    print('Six targets, 30 warm handler calls, CPU, ms p50/p95:',
          np.percentile(durations[3:],[50,95]).round(2))
