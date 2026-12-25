from pathlib import Path
import json,sys,torch
from train import files, pid, encode, features, body, tail
from metrics import evaluate
from calibrate import calibrate

# Default to the released model. --candidate evaluates a fresh run separately.
fresh = '--candidate' in sys.argv
folder = Path('candidate') if fresh else Path('.')
out = Path('data/recheck')
out.mkdir(parents=True,exist_ok=True)
for split in ('train_ids.txt','val_ids.txt'):
    assert (folder/split).read_text().split()==Path(split).read_text().split()

candidate = json.loads((folder/'candidate.json').read_text())
history = json.loads((folder/'history.json').read_text())
assert max(history,key=lambda r:r['mAP'])['epoch']==candidate['epoch']
state = torch.load((folder if fresh else Path('weights'))/'reid.pt',map_location='cpu',weights_only=True)
body.load_state_dict(state['body'])
tail.load_state_dict(state['tail'])
body.to(memory_format=torch.channels_last)
if '--test' in sys.argv:
    if fresh:
        limit = json.loads((out/'validation.json').read_text())['limit']
    else:
        limit = json.loads(Path('validation.json').read_text())['trained']['limit']
    q,g=files('query'),files('bounding_box_test')
    result=evaluate(q,g,features(encode(q+g)),limit)
    (out/'test.json').write_text(json.dumps(result,indent=2))
else:
    val=set(map(int,Path('val_ids.txt').read_text().split()))
    seen=set()
    q,g=[],[]
    for p in files('bounding_box_train'):
        if pid(p) in val:
            (g if pid(p) in seen else q).append(p)
            seen.add(pid(p))
    vectors=features(encode(q+g))
    result=evaluate(q,g,vectors)
    paired=calibrate(q+g,vectors)
    assert abs(result['mAP']-candidate['retrieval']['mAP'])<.001
    assert result['rank1']==candidate['retrieval']['rank1']
    print('Paired',paired['curve'][round(100*result['limit'])])
    (out/'validation.json').write_text(json.dumps(result,indent=2))
