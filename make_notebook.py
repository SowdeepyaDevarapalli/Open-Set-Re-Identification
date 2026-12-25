"""Generate a self-contained Kaggle notebook from the current training sources."""
from pathlib import Path
import json

cells = []
def cell(source):
    cells.append(dict(cell_type='code',metadata={},outputs=[],execution_count=None,
                      source=source.splitlines(keepends=True)))

cell("""import os, torch, sys, tempfile
from pathlib import Path
assert torch.cuda.is_available(), 'Enable a GPU accelerator and Internet, then restart'
print(torch.cuda.get_device_name(), torch.__version__)
work = Path(tempfile.mkdtemp(prefix='market-',dir='/tmp'))
os.chdir(work)
sys.path.insert(0,str(work))
""")
for name in ['download.py','prepare.py','model.py','metrics.py','calibrate.py','gpu_train.py']:
    source = Path(name).read_text(encoding='utf-8-sig')
    if name=='prepare.py':
        source=source.replace("('bounding_box_train','query','bounding_box_test')","('bounding_box_train',)")
    cell('%%writefile '+name+'\n'+source)
cell("""import subprocess, urllib.request, shutil
def execute(script):
    subprocess.run([sys.executable,script],check=True)
Path('data').mkdir(exist_ok=True)
for url,name in [('https://download.pytorch.org/models/resnet18-f37072fd.pth','resnet18-f37072fd.pth'),
 ('https://drive.usercontent.google.com/download?id=0B8-rUzbwVRk0c054eEozWG9COHM&export=download&confirm=t&resourcekey=0-8nyl7K9_x37HlQm34MmrYQ','market.zip')]:
    try:
        urllib.request.urlretrieve(url,Path('data')/name)
    except OSError as exc:
        print(exc)
execute('download.py')
execute('prepare.py')
""")
cell("""from gpu_train import run
out = Path('/kaggle/working/candidate')
run(out)
for name in ('train_ids.txt','val_ids.txt'):
    shutil.copy(name,out/name)
shutil.make_archive('/kaggle/working/reid_candidate','zip',out)
print('Download reid_candidate.zip')
""")
Path('Kaggle_ReID.ipynb').write_text(json.dumps(dict(cells=cells,metadata={'kernelspec':
    dict(display_name='Python 3',language='python',name='python3')},nbformat=4,nbformat_minor=4),indent=1))

