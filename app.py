import hashlib
import io
import json
import os
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np
import torch
from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile, Response
from PIL import Image, ImageOps
from model import network, preprocess

app = FastAPI()
torch.set_num_threads(3)
bundle = Path('weights/reid.pt')
settings = json.loads(Path('validation.json').read_text())
if hashlib.sha256(bundle.read_bytes()).hexdigest() != settings['sha256']:
    raise RuntimeError('Model and validation settings do not match')
body, tail = network(pretrained=False)
checkpoint = torch.load(bundle,map_location='cpu',weights_only=True)
body.load_state_dict(checkpoint['body'])
tail.load_state_dict(checkpoint['tail'])
del checkpoint
limit = settings['trained']['limit']
db = os.getenv('DATABASE','gallery-v2.sqlite')
with closing(sqlite3.connect(db)) as conn:
    conn.execute('CREATE TABLE IF NOT EXISTS photos (id INTEGER PRIMARY KEY, name TEXT, image BLOB, vector BLOB)')


@torch.inference_mode()
def extract(upload):
    raw = upload.file.read(8_000_001)
    if len(raw)>8_000_000:
        raise HTTPException(413,'Each image must be under 8 MB')
    try:
        with Image.open(io.BytesIO(raw)) as original:
            if original.width*original.height > 16000000:
                raise HTTPException(413,'Maximum image size is 16 megapixels')
            im = ImageOps.exif_transpose(original).convert('RGB')
            x = preprocess(im).unsqueeze(0)
            im.thumbnail((256,384))
            preview = io.BytesIO()
            im.save(preview,format='JPEG')
    except (OSError,ValueError,Image.DecompressionBombError):
        raise HTTPException(400,'Cannot read this image')
    z = torch.nn.functional.normalize(tail(body(x)))[0].numpy()
    return preview.getvalue(), z


@app.post('/targets')
def enroll(name: str = Form(...), images: list[UploadFile] = File(...)):
    name = name.strip()
    if not 1 <= len(name) <= 80 or not 1 <= len(images) <= 5:
        raise HTTPException(400,'Enter a name of 1–80 characters and choose 1–5 images')
    rows = [(name,im,z.tobytes()) for im,z in map(extract,images)]
    with closing(sqlite3.connect(db)) as con, con:
        con.execute('BEGIN IMMEDIATE')
        if con.execute('SELECT 1 FROM photos WHERE name=?',(name,)).fetchone():
            raise HTTPException(409,'Name already registered')
        con.executemany('INSERT INTO photos(name,image,vector) VALUES (?,?,?)',rows)
    return {'name':name,'images':len(rows)}


@app.delete('/targets')
def clear_gallery(x_confirm_clear: str = Header(default='')):
    if x_confirm_clear != 'CLEAR':
        raise HTTPException(400, 'Confirmation required')
    with closing(sqlite3.connect(db)) as con, con:
        con.execute('BEGIN IMMEDIATE')
        count = con.execute('SELECT COUNT(DISTINCT name) FROM photos').fetchone()[0]
        con.execute('DELETE FROM photos')
    return {'removed': count}


@app.get('/photos/{key}')
def thumbnail(key:int):
    with closing(sqlite3.connect(db)) as con:
        row = con.execute('SELECT image FROM photos WHERE id=?',(key,)).fetchone()
    if not row:
        raise HTTPException(404,'Unknown photo')
    return Response(row[0],media_type='image/jpeg',headers={'Cache-Control':'no-store'})


@app.post('/identify')
def identify(image: UploadFile = File(...)):
    _,z = extract(image)
    with closing(sqlite3.connect(db)) as con:
        rows = con.execute('SELECT id,name,vector FROM photos').fetchall()
    best = {}
    for key,name,blob in rows:
        score = float(np.clip(z @ np.frombuffer(blob,np.float32),-1,1))
        if name not in best or score > best[name]['score']:
            best[name] = dict(name=name,score=score,url=f'/photos/{key}')
    top = sorted(best.values(),key=lambda item:-item['score'])[:5]
    score = top[0]['score'] if top else None
    match = bool(top and 1-score <= limit)
    return dict(status='known' if match else 'new',match=top[0]['name'] if match else None,
                score=score,closest=top)


@app.get('/health')
def health():
    with closing(sqlite3.connect(db)) as con:
        count = con.execute('SELECT COUNT(DISTINCT name) FROM photos').fetchone()[0]
    return dict(model_version=settings['version'],distance_limit=limit,targets=count)
