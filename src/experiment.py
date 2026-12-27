"""Shared split definitions and atomic artifact writes."""
from contextlib import contextmanager
from pathlib import Path
import json
import os
import tempfile

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / 'reference'
COUNTS = {'pathmnist': (89996, 10004, 7180), 'dermamnist': (7007, 1003, 2005),
          'pneumoniamnist': (4708, 524, 624)}
CLASSES = {'pathmnist': 9, 'dermamnist': 7, 'pneumoniamnist': 2}


@contextmanager
def atomic(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        yield temporary
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def save_json(path, record):
    with atomic(path) as tmp:
        tmp.write_text(json.dumps(record, indent=2, allow_nan=False) + '\n', encoding='utf-8')
