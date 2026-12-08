"""Verify the exact model files and image used by this tutorial."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument('--model-dir', type=Path, required=True)
p.add_argument('--image', required=True)
p.add_argument('--output', type=Path, required=True)
a = p.parse_args()
manifest = json.loads(Path(__file__).with_name('artifacts.json').read_text())
image_id = subprocess.check_output(
    ['docker', 'image', 'inspect', a.image, '--format', '{{.Id}}'], text=True).strip()
if image_id != manifest['image_id']:
    raise SystemExit('Image ID differs from the measured image; inspect the artifact manifest')
expected_names = {r['name'] for r in manifest['files']}
extra = {p.name for p in a.model_dir.iterdir() if p.is_file()} - expected_names
if extra: raise SystemExit('Unexpected model files: '+', '.join(sorted(extra)))
verified = []
for record in manifest['files']:
    name = record['name']
    path = a.model_dir/name
    size = path.stat().st_size
    if size != record['size']: raise SystemExit(f'File size mismatch: {name}')
    sha = hashlib.sha256()
    git = hashlib.sha1(b'blob '+str(size).encode()+b'\0')
    with path.open('rb') as f:
        while block := f.read(8*1024*1024):
            sha.update(block)
            if record['algorithm'] == 'git-blob-sha1': git.update(block)
    actual = sha.hexdigest() if record['algorithm'] == 'sha256' else git.hexdigest()
    if actual != record['digest']: raise SystemExit(f'File hash mismatch: {name}')
    verified.append(dict(name=name, size=size, sha256=sha.hexdigest()))
result = dict(model=manifest['model'], revision=manifest['revision'],
              image_id=image_id, files=verified)
a.output.parent.mkdir(parents=True, exist_ok=True)
a.output.write_text(json.dumps(result, indent=2)+'\n')
print(f'Verified {len(verified)} model files and image {image_id}')
