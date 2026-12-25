"""Validation only. Each identity is tested once as known and once as absent."""
import json
from pathlib import Path
import numpy as np
from metrics import metadata


def calibrate(paths, vectors, budget=.10):
    labels, cams = np.array([metadata(p) for p in paths]).T
    known, unknown = [], []
    for label in np.unique(labels):
        i = np.flatnonzero(labels == label)[0]
        other = labels != label
        cross = (cams != cams[i]) & ~other
        if not cross.any():
            continue
        distances = 1 - vectors @ vectors[i]
        unknown.append(float(distances[other].min()))
        known.append(float(distances[other | cross].min()))
    if not known:
        raise ValueError('No cross-camera pairs')
    def row(t):
        return dict(limit=float(t), strangers_accepted=float(np.mean(np.array(unknown)<=t)),
                    known_rejected=float(np.mean(np.array(known)>t)))
    curve = [row(i/100) for i in range(101)]
    eligible = [r for r in curve if r['strangers_accepted'] <= budget]
    if not eligible:
        raise ValueError('No feasible threshold')
    best = min(eligible,key=lambda r:(r['known_rejected'],r['strangers_accepted'],r['limit']))
    return dict(**best, identities=len(known), curve=curve)


if __name__ == '__main__':
    from train import files, pid, encode, features, tail, device, torch
    val = set(map(int,Path('val_ids.txt').read_text().split()))
    paths = [p for p in files('bounding_box_train') if pid(p) in val]
    tail.load_state_dict(torch.load('data/tail.pt',map_location=device,weights_only=True))
    report = calibrate(paths,features(encode(paths)))
    Path('calibration_v1.json').write_text(json.dumps(report,indent=2))
    print({k:v for k,v in report.items() if k!='curve'}, report['curve'][32])
