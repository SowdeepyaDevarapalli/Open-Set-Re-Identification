"""Create a private local review page. Never commit the data directory."""
import json
from pathlib import Path
from html import escape

root = next(Path('data').rglob('bounding_box_train')).parent
pairs = json.loads(Path('test.json').read_text())['trained']['wrong_pairs']
notes = Path('failure_notes.txt')
captions = notes.read_text(encoding='utf-8-sig').splitlines() if notes.exists() else []
page = """<!doctype html><meta charset="utf-8"><title>Failure analysis</title>
<style>body{font:20px system-ui;background:#162629;color:white;margin:5vw}
section{display:flex;gap:30px;align-items:center;padding:24px;border-top:1px solid #456}
img{height:256px}p{max-width:500px}</style>
<h1>Incorrect first matches</h1><p>Query on the left, nearest candidate on the right.</p>"""
for i,(query,match) in enumerate(pairs):
    caption = captions[i] if i<len(captions) else ''
    page += f'<section>#{i+1}<img src="query/{escape(query)}"><img src="bounding_box_test/{escape(match)}"><p>{escape(caption)}</p></section>'
(root/'review.html').write_text(page,encoding='utf8')
print((root/'review.html').resolve())
