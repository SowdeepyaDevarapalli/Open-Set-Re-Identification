import numpy as np


def metadata(p):
    identity, camera, *_ = p.name.split('_')
    return int(identity), int(camera[1])


def choose(curve):
    # Require at least 50% known coverage, then prioritize fewer false links.
    eligible = [r for r in curve if r['known_rejected'] <= .5]
    return min(eligible, key=lambda r: (2*r['strangers_accepted']+r['known_rejected'],r['limit']))


def evaluate(q, g, features, limit=None):
    labels, cams = np.array([metadata(p) for p in g]).T
    removed = set(sorted({metadata(p)[0] for p in q})[::4])
    retained = ~np.isin(labels, list(removed))
    hits, aps, strangers, known, errors = [], [], [], [], []
    gallery = features[len(q):]
    for start in range(0,len(q),128):
        distances = 1 - features[start:min(start+128,len(q))] @ gallery.T
        for p,d in zip(q[start:],distances):
            pid, cam = metadata(p)
            valid = (labels != -1) & ~((labels == pid) & (cams == cam))
            order = np.argsort(d,kind='stable')
            ranked = order[valid[order]]
            ranks = np.flatnonzero(labels[ranked] == pid)
            if not len(ranks):
                continue
            hits.append(ranks[0] == 0)
            aps.append(np.mean(np.arange(1,len(ranks)+1)/(ranks+1)))
            if ranks[0] and len(errors)<5:
                errors.append([p.name,g[ranked[0]].name])
            best = ranked[retained[ranked]][0]
            (strangers if pid in removed else known).append(float(d[best]))
    def rates(t):
        return dict(limit=float(t),strangers_accepted=float(np.mean(np.array(strangers)<=t)),
                    known_rejected=float(np.mean(np.array(known)>t)))
    result = dict(rank1=float(np.mean(hits)),mAP=float(np.mean(aps)),queries=len(hits),
                  strangers=len(strangers),known=len(known),wrong_pairs=errors)
    if limit is None:
        # An incorrect link costs twice as much as a manual review.
        curve = [rates(t) for t in np.arange(0,1.01,.01)]
        limit = choose(curve)['limit']
        result['curve'] = curve
    result.update(rates(limit))
    print({k:v for k,v in result.items() if k not in ('curve','wrong_pairs')},flush=True)
    return result
