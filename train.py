import random
import json
import sys
from pathlib import Path
from collections import defaultdict
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from model import network, preprocess

torch.set_num_threads(5)
torch.manual_seed(42)
rng = random.Random(42)
device = 'cuda' if torch.cuda.is_available() else 'cpu'
root = next(Path('data').rglob('bounding_box_train')).parent
body, tail = network()
body.to(device)
tail.to(device)


def files(folder):
    return sorted((root/folder).glob('*.jpg'))


def pid(p):
    return int(p.name.split('_')[0])


def camera(p):
    return int(p.name.split('_')[1][1])


@torch.no_grad()
def encode(paths):
    chunks = []
    for i in range(0,len(paths),64):
        batch = []
        for p in paths[i:i+64]:
            with Image.open(p) as im:
                batch.append(preprocess(im.convert('RGB')))
        chunks.append(body(torch.stack(batch).to(device)).cpu())
        if i % 1024 == 0:
            print('Encoded',i,'of',len(paths),flush=True)
    return torch.cat(chunks)


@torch.no_grad()
def features(x):
    tail.eval()
    return torch.cat([F.normalize(tail(b.to(device))).cpu() for b in x.split(128)]).numpy()


def fit(x, ids):
    groups = defaultdict(list)
    for i,label in enumerate(ids):
        groups[label].append(i)
    labels = sorted(groups)
    classifier = torch.nn.Linear(512,len(labels)).to(device)
    opt = torch.optim.Adam([{'params':tail.parameters(),'lr':.0001},
                            {'params':classifier.parameters(),'lr':.001}])
    for epoch in range(4):
        tail.train()
        losses = []
        for _ in range(len(ids)//32):
            chosen = rng.sample(labels,8)
            indices = [i for label in chosen for i in rng.choices(groups[label],k=4)]
            y = torch.tensor([labels.index(k) for k in chosen],device=device).repeat_interleave(4)
            z = tail(x[indices].to(device))
            dist = 1 - F.normalize(z) @ F.normalize(z).T
            same = y[:,None] == y
            pos = dist.masked_fill(~same,-2).amax(1)
            neg = dist.masked_fill(same,2).amin(1)
            loss = F.cross_entropy(classifier(z),y) + F.relu(pos-neg+.3).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        print('Epoch',epoch+1,'loss',np.mean(losses),flush=True)
        torch.save(tail.state_dict(),'data/tail.pt')


if __name__ == '__main__':
    from metrics import evaluate, choose
    if '--test' in sys.argv:
        settings = json.loads(Path('data/v1-validation.json').read_text())
        for entry in settings.values():
            entry.update(choose(entry['curve']))
        Path('data/v1-validation.json').write_text(json.dumps(settings,indent=2))
        body.to(memory_format=torch.channels_last)
        q,g = files('query'),files('bounding_box_test')
        x = encode(q+g)
        results = {}
        for key in ['baseline','trained']:
            if key == 'trained':
                tail.load_state_dict(torch.load('data/tail.pt',map_location=device,weights_only=True))
            results[key] = evaluate(q,g,features(x),settings[key]['limit'])
        Path('data/v1-test.json').write_text(json.dumps(results,indent=2))
    else:
        train,val = [set(map(int,Path(k+'_ids.txt').read_text().split())) for k in ('train','val')]
        assert not train & val
        paths = files('bounding_box_train')
        assert {pid(p) for p in paths} == train | val
        seen = set()
        q,g = [],[]
        for p in paths:
            if pid(p) in val:
                (g if pid(p) in seen else q).append(p)
                seen.add(pid(p))
        v = encode(q+g)
        results = {'baseline':evaluate(q,g,features(v))}
        t = [p for p in paths if pid(p) in train]
        fit(encode(t),[pid(p) for p in t])
        results['trained'] = evaluate(q,g,features(v))
        Path('data/v1-validation.json').write_text(json.dumps(results,indent=2))
