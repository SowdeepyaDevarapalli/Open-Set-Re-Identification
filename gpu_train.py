"""Standalone GPU experiment. Never reads official test images."""
import json
import random
import time
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T
from PIL import Image
from model import network, preprocess
from metrics import evaluate, metadata
from calibrate import calibrate


class Photos(Dataset):
    def __init__(self, paths, transform):
        self.paths, self.transform = paths, transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as image:
            return self.transform(image.convert('RGB'))


def batches(groups, rng):
    keys = sorted(groups)
    for _ in range(sum(map(len, groups.values())) // 64):
        indices = []
        for label in rng.sample(keys, 16):
            pool = groups[label]
            indices.extend(rng.sample(pool,4) if len(pool)>=4 else rng.choices(pool,k=4))
        yield indices


def objective(z, head, y):
    vectors = F.normalize(z.float())
    d = 1 - vectors @ vectors.T
    same = y[:, None] == y
    positive = d.masked_fill(~same,-2).amax(1)
    negative = d.masked_fill(same,2).amin(1)
    return F.cross_entropy(head(z.float()),y,label_smoothing=.1) + F.relu(positive-negative+.3).mean()


def run(out, epochs=20, patience=5):
    if not torch.cuda.is_available():
        raise RuntimeError('Select a GPU accelerator before starting training')
    start = time.monotonic()
    torch.manual_seed(42)
    rng = random.Random(42)
    out = Path(out)
    out.mkdir(exist_ok=True,parents=True)
    train,val = [set(map(int,Path(k+'_ids.txt').read_text().split())) for k in ('train','val')]
    paths = sorted(next(Path('data').rglob('bounding_box_train')).glob('*.jpg'))
    assert not train & val and train | val == {metadata(p)[0] for p in paths}
    ids = {k:i for i,k in enumerate(sorted(train))}
    groups = defaultdict(list)
    t,q,g,seen = [],[],[],set()
    for p in paths:
        label = metadata(p)[0]
        if label in train:
            groups[label].append(len(t))
            t.append(p)
        else:
            (g if label in seen else q).append(p)
            seen.add(label)
    augment = T.Compose([T.Resize((128,64)),T.Pad(6,padding_mode='edge'),
                         T.RandomCrop((128,64)),T.RandomHorizontalFlip(),
                         T.ToTensor(),preprocess.transforms[-1],T.RandomErasing(p=.25)])
    ds = Photos(t,augment)
    validation = DataLoader(Photos(q+g,preprocess),batch_size=128,num_workers=2,pin_memory=True)
    body,tail = network()
    net = nn.Sequential(body,tail).cuda()
    head = nn.Linear(512,len(ids)).cuda()
    opt = torch.optim.AdamW([{'params':body.parameters(),'lr':.00003},
                             {'params':tail.parameters(),'lr':.00015},
                             {'params':head.parameters(),'lr':.001}], weight_decay=.0005)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs)
    scaler = torch.amp.GradScaler('cuda')
    best, history, stale = -1, [], 0
    for epoch in range(1,epochs+1):
        net.train()
        plan = list(batches(groups,rng))
        loader = DataLoader(ds,batch_sampler=plan,num_workers=2,pin_memory=True)
        losses = []
        for images, indices in zip(loader,plan):
            y = torch.tensor([ids[metadata(t[i])[0]] for i in indices],device='cuda')
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda'):
                z = net(images.cuda(non_blocking=True))
            loss = objective(z,head,y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            losses.append(loss.item())
        scheduler.step()
        net.eval()
        with torch.inference_mode():
            vectors = torch.cat([F.normalize(net(x.cuda())).cpu() for x in validation]).numpy()
        decision = calibrate(q+g,vectors)
        retrieval = evaluate(q,g,vectors,decision['limit'])
        record = dict(epoch=epoch,loss=float(np.mean(losses)),rank1=retrieval['rank1'],
                      mAP=retrieval['mAP'],**{k:v for k,v in decision.items() if k!='curve'})
        history.append(record)
        print(record,flush=True)
        (out/'history.json').write_text(json.dumps(history,indent=2))
        score = record['mAP']
        if score > best:
            best, stale = score, 0
            torch.save(dict(body=body.state_dict(),tail=tail.state_dict()),out/'reid.pt')
            (out/'candidate.json').write_text(json.dumps(dict(trained=decision,epoch=epoch,
                retrieval=retrieval,device=torch.cuda.get_device_name(),torch=str(torch.__version__)),indent=2))
        else:
            stale += 1
        if stale >= patience or time.monotonic()-start > 6600:
            break


if __name__ == '__main__':
    run('candidate')
