"""Package only the inference layers and verify them against a fixed input."""
from pathlib import Path
import torch
from model import network

torch.set_num_threads(3)
body, tail = network()
tail.load_state_dict(torch.load('data/tail.pt',map_location='cpu',weights_only=True))
Path('weights').mkdir(exist_ok=True)
target = Path('weights/reid.pt')
torch.save({'body':body.state_dict(),'tail':tail.state_dict()},target)
test_body,test_tail = network(pretrained=False)
state = torch.load(target,map_location='cpu',weights_only=True)
test_body.load_state_dict(state['body'])
test_tail.load_state_dict(state['tail'])
with torch.inference_mode():
    x = torch.linspace(-1,1,3*128*64).reshape(1,3,128,64)
    torch.testing.assert_close(tail(body(x)),test_tail(test_body(x)),atol=0,rtol=0)
print('Verified',target.stat().st_size,'bytes')
