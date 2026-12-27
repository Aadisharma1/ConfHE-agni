"""Capture actual compiler invocations and dependency linkage after installation."""
import hashlib
import json
from pathlib import Path
import subprocess

root = Path(__file__).resolve().parents[1] / 'build'
prefix = Path.home()/'.local'
protocol = root/'protocol'
manifest = dict(line.split('=', 1) for line in (protocol/'openfhe.flags').read_text().splitlines())
for mode, name in [('quantile', 'confhe_quantile'), ('online', 'confhe_2pc')]:
    binary = prefix/'bin'/name
    manifest[mode + '_sha256'] = hashlib.sha256(binary.read_bytes()).hexdigest()
    links = subprocess.check_output(['ldd', str(binary)], text=True)
    if 'not found' in links:
        raise RuntimeError(links)
    manifest[mode + '_libraries'] = ' '.join(line.strip().split(' (0x')[0] for line in links.splitlines())
for project in ('openfhe', 'protocol'):
    builds = json.loads((root/project/'compile_commands.json').read_text())
    selected = builds[:1] if project == 'openfhe' else builds
    for entry in selected:
        manifest[project + '_' + Path(entry['file']).name] = entry['command']
manifest['hexl_linked'] = any('hexl' in str(value).lower() for value in manifest.values())
manifest['emp_version'] = '0.3.0'
(root/'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
