"""Static source checks. Native builds and device checks are separate."""
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]


def audit():
    native = ROOT/'fhe'/'confhe_quantile'
    files = sorted(native.glob('*')) + sorted((ROOT/'scripts').glob('*.sh'))
    files.append(ROOT/'agni.sh')
    files += sorted((ROOT/'src').rglob('*.py'))
    sources = {path: path.read_text(encoding='utf-8') for path in files}
    for path, text in sources.items():
        if re.search(r'(?i)(?<![a-z0-9_])[a-z]:[/\\]|/(?:mnt/[a-z]|home/[^$]|Users/|root/|opt/|tmp/)', text):
            raise RuntimeError(f'Hardcoded host path in {path.name}')
        if re.search(r'\bsudo\b|\binput\s*\(', text):
            raise RuntimeError(f'Privileged or interactive code in {path.name}')
    cmake = sources[native/'CMakeLists.txt']
    targets = sorted(re.findall(r'add_executable\((\w+)', cmake))
    if targets != ['confhe_2pc', 'confhe_quantile']:
        raise RuntimeError('Incorrect CMake target list')
    for target in targets:
        if f'add_executable({target} entry.cpp)' not in cmake:
            raise RuntimeError('Missing target source')
    for name in ['entry.cpp', 'main.cpp', 'confhe_2pc.cpp']:
        if name not in cmake or not (native/name).is_file():
            raise RuntimeError(f'Missing {name}')
    text = '\n'.join(sources.values())
    for forbidden in ('ReconstructFixture', 'read_fixture', 'centered_count', '->Decrypt('):
        if forbidden in text:
            raise RuntimeError(f'Unexpected plaintext operation {forbidden}')
    print('PASS host-specific paths=0 sudo=0 interactive prompts=0')
    print('PASS CMake targets=' + ','.join(targets) + ' plaintext fixture reconstruction=0')


if __name__ == '__main__':
    audit()
