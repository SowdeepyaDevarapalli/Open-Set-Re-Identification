import hashlib
import random
import zipfile
from pathlib import Path

data = Path('data')
weights = data/'resnet18-f37072fd.pth'

for source,digest in [(weights,'f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec'),
                      (data/'market.zip','416bb77b5a2449b32e936f623cbee58becf1a9e7e936f36380cb8f9ab928fe96')]:
    if hashlib.sha256(source.read_bytes()).hexdigest() != digest:
        raise ValueError(f'Unexpected checksum for {source}')
with zipfile.ZipFile(data/'market.zip') as z:
    for member in z.namelist():
        if member.endswith('.jpg') and Path(member).parent.name in ('bounding_box_train','query','bounding_box_test'):
            z.extract(member, data)
root = next(data.rglob('bounding_box_train'))
ids = sorted({int(p.name[:4]) for p in root.glob('*.jpg')})
assert len(ids) == 751
random.Random(42).shuffle(ids)
for name, group in [('val',ids[:100]),('train',ids[100:])]:
    Path(name+'_ids.txt').write_text(''.join(f'{i}\n' for i in sorted(group)))
print(root, len(ids))



