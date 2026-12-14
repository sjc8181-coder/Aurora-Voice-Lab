from __future__ import annotations

import hashlib
import io
import json
import urllib.request
import zipfile
from pathlib import Path

COMMIT = '51383efd921027683c89e5348211d93ff12ac2a8'
ROOT = Path(__file__).resolve().parents[1] / 'third_party' / 'seed-vc'


if __name__ == '__main__':
    url = f'https://codeload.github.com/Plachtaa/seed-vc/zip/{COMMIT}'
    request = urllib.request.Request(url, headers={'User-Agent': 'AURORA-Voice-Lab/0.2'})
    with urllib.request.urlopen(request, timeout=60) as response:
        data = response.read(80 * 1024 * 1024)
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        for entry in archive.infolist():
            if entry.is_dir():
                continue
            relative = Path(*Path(entry.filename).parts[1:])
            if not relative.parts or any(part in {'..', '.git', 'examples'} for part in relative.parts):
                continue
            destination = (ROOT / relative).resolve()
            if not destination.is_relative_to(ROOT.resolve()):
                raise ValueError('Unsafe archive path')
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(archive.read(entry))
    (ROOT / 'AURORA_SOURCE.json').write_text(json.dumps({'repository': 'https://github.com/Plachtaa/seed-vc',
        'commit': COMMIT, 'archive_sha256': hashlib.sha256(data).hexdigest(), 'license': 'GPL-3.0'}, indent=2), encoding='utf-8')
    print('Installed pinned Seed-VC source:', COMMIT)
