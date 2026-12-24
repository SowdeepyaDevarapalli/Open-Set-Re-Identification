from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

def fetch(url, name, size):
    dest = Path('data')/name
    dest.parent.mkdir(exist_ok=True)
    if dest.exists() and dest.stat().st_size == size:
        return
    step = 2**18
    def chunk(start):
        end = min(size, start+step)-1
        for attempt in range(4):
            try:
                with urlopen(Request(url, headers={'Range':f'bytes={start}-{end}'}),timeout=40) as r:
                    part = r.read()
                    if len(part) != end-start+1 or r.status != 206:
                        raise ValueError('Unexpected download range')
                    return part
            except Exception:
                if attempt == 3:
                    raise
    temp = dest.with_suffix('.chunks')
    with ThreadPoolExecutor(8) as pool, temp.open('wb') as f:
        for block in pool.map(chunk,range(0,size,step)):
            f.write(block)
    temp.replace(dest)

if __name__ == '__main__':
    fetch('https://download.pytorch.org/models/resnet18-f37072fd.pth','resnet18-f37072fd.pth',46830571)
    fetch('https://drive.usercontent.google.com/download?id=0B8-rUzbwVRk0c054eEozWG9COHM&export=download&confirm=t&resourcekey=0-8nyl7K9_x37HlQm34MmrYQ','market.zip',152733771)

