import hashlib
import random
import zipfile
from pathlib import Path

data = Path('data')
weights = data/'resnet18-f37072fd.pth'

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



