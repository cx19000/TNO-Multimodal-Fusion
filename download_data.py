"""Restore the six source files from the fixed public mirror, verify SHA256."""
from pathlib import Path
from urllib.request import urlopen
import hashlib,json
root=Path(__file__).resolve().parent
manifest=json.loads((root/'provenance.json').read_text(encoding='utf-8'))
for item in manifest:
    p=root/'data'/item['file'];p.parent.mkdir(parents=True,exist_ok=True)
    if not p.exists():
        with urlopen(item['url'],timeout=90) as r:p.write_bytes(r.read())
    assert hashlib.sha256(p.read_bytes()).hexdigest()==item['sha256'], str(p)
    print('Verified',item['file'])
