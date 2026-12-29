"""One pair of loopback parties at a time, with fail-closed parity and resumable records."""
import argparse
import csv
import hashlib
import json
import math
import os
import platform
from pathlib import Path
import socket
import statistics
import subprocess
import tempfile
import time

import psutil
from .experiment import ROOT, atomic, save_json
from .resources import GIB


def stats(values):
    data = sorted(values)
    return dict(median=statistics.median(data), mean=statistics.mean(data),
                std=statistics.pstdev(data), p95=data[math.ceil(.95*len(data))-1])


def pair(binary, args, timeout):
    with socket.socket() as listener:
        listener.bind(('127.0.0.1', 0))
        port = str(listener.getsockname()[1])
    roles = ('server', 'client')
    processes = {}
    logs = {}
    peak = 0
    deadline = time.monotonic() + timeout
    warning = False
    try:
        for role in roles:
            logs[role] = tempfile.TemporaryFile(mode='w+t')
            processes[role] = subprocess.Popen([str(binary), role, port, *args], stdout=logs[role])
        while True:
            total = psutil.Process().memory_info().rss
            for role, proc in processes.items():
                if proc.poll() not in (0, None):
                    raise RuntimeError(f'{role} failed with exit {proc.returncode}')
                try:
                    total += psutil.Process(proc.pid).memory_info().rss
                except psutil.NoSuchProcess:
                    pass
            peak = max(peak, total)
            if total > 36 * GIB:
                raise MemoryError('Combined RSS exceeded 36 GiB')
            if total > 32 * GIB and not warning:
                print('Warning: combined RSS above 32 GiB', flush=True)
                warning = True
            if all(p.returncode is not None for p in processes.values()):
                break
            if time.monotonic() >= deadline:
                raise TimeoutError('Protocol timeout')
            time.sleep(.05)
        records = {}
        for role in roles:
            logs[role].seek(0)
            records[role] = [json.loads(row) for row in logs[role] if row.strip()]
        for a, b in zip(records['server'], records['client'], strict=True):
            if a['phase'] != b['phase'] or a['sent'] != b['received'] or a['received'] != b['sent']:
                raise RuntimeError('Wire accounting mismatch')
        return records, peak
    finally:
        for proc in processes.values():
            if proc.poll() is None:
                proc.kill()
            proc.wait()
        for log in logs.values():
            log.close()


def measure(binary, c, n, mode, iterations, hi, root):
    from .reference import search, membership, Q0
    quantile = mode == 'quantile'
    margins = []
    expected = search(n, margins=margins)[0] if quantile else membership(hi, c)
    warmup = expected if quantile else membership(hi, c, warmup=True)
    args = [str(n), str(c), str(iterations)]
    if not quantile:
        args.append(str(hi))
    records, peak = pair(binary, args, 7200 + iterations*3600)
    server, client = records['server'], records['client']
    if len(server) != iterations + 2 or server[0]['ring_dimension'] != 65536:
        raise ValueError('Missing iterations or unexpected ring')
    for i, (a, b) in enumerate(zip(server[1:], client[1:], strict=True)):
        wanted = expected if i else warmup
        if a['bits'] != (wanted if quantile else '') or b['bits'] != wanted:
            failure = dict(classes=c, n=n, mode=mode, iteration=i, expected=wanted,
                           client_bits=b['bits'], server_bits=a['bits'])
            if quantile:
                # After the first divergent branch, the search paths are no longer comparable.
                for j, margin in enumerate(margins):
                    if any(r['bits'][j:j+1] != wanted[j] for r in (a, b)):
                        failure.update(round=j+1, fp64_count_minus_target=margin,
                                       within_count_budget=abs(margin) <= .05)
                        break
            path = root / f'parity_failure_{c}_{n}_{mode}.json'
            save_json(path, failure)
            raise RuntimeError(f'Strict parity failed. Details in {path}')
        if (a['iteration'] != i or b['iteration'] != i or a['q0'] != Q0 or b['q0'] != Q0
                or a['rounds'] != (12 if quantile else 1) or a['masked_ct_bytes'] != b['masked_ct_bytes']
                or a['emp_sent'] != b['emp_received'] or a['emp_received'] != b['emp_sent']):
            raise RuntimeError(f'{mode} parity, round or wire failure at iteration {i}')
    summary = dict(classes=c, n=n, mode=mode, security='HEStd_128_classic', depth=27, ring_dimension=server[0]['ring_dimension'], towers=1, iterations=iterations, fp64_parity=True,
                   peak_rss_sampled_bytes=peak, rounds=server[1]['rounds'],
                   comparisons=server[1]['comparisons'], q0=Q0,
                   masked_ct_bytes=server[1]['masked_ct_bytes'])
    for role, rows in records.items():
        summary[role + '_peak_kib'] = max(r['peak_kib'] for r in rows)
        for field in ('sent', 'received', 'eval_key_bytes', 'ms'):
            summary[f'{role}_setup_{field}'] = rows[0][field]
        for field in ('sent', 'received', 'emp_sent', 'emp_received', 'ms', 'emp_ms', 'he_ms'):
            if role == 'client' and field == 'he_ms':
                continue
            for metric, value in stats([r[field] for r in rows[2:]]).items():
                summary[f'{role}_{field}_{metric}'] = value
    if quantile:
        lo, hi = -1., 1.
        for bit in client[-1]['bits']:
            mid = (lo + hi) / 2
            if bit == '1':
                hi = mid
            else:
                lo = mid
    return dict(summary=summary, q_hi=hi, parties=records)


def export(root, result):
    save_json(root/'openfhe_serial.json', result)
    meta = result['build']
    rows = [dict(**case['summary'], core=result['core'], **meta) for case in result['cases']]
    if not rows:
        return
    with atomic(root/'openfhe_serial.csv') as tmp, tmp.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    raw = []
    for case in result['cases']:
        for party, entries in case['parties'].items():
            for row in entries:
                tag = {k: case['summary'][k] for k in ('classes', 'n', 'mode')}
                raw.append(dict(tag, party=party, **row))
    with atomic(root/'openfhe_parties.csv') as tmp, tmp.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in raw for k in r)))
        writer.writeheader()
        writer.writerows(raw)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--smoke-test', action='store_true')
    parser.add_argument('--iterations', '--reps', type=int, default=10)
    parser.add_argument('--bin', type=Path, default=Path.home()/'.local'/'bin')
    parser.add_argument('--output', type=Path, default=ROOT/'results')
    args = parser.parse_args()
    binaries = dict(quantile=args.bin/'confhe_quantile', online=args.bin/'confhe_2pc')
    if args.smoke_test:
        proof = {}
        for mode, binary in binaries.items():
            logs, peak = pair(binary, ['--smoke-test'], 30)
            if logs['client'][-1]['bits'] != '10' or logs['server'][-1]['bits'] != ('10' if mode == 'quantile' else ''):
                raise RuntimeError('Native smoke mismatch')
            proof[mode] = dict(parties=logs, peak_rss_sampled_bytes=peak)
            print(f"{mode}: EMP edges={logs['client'][-1]['edge_checks']} CKKS signs=2 PASS", flush=True)
        save_json(args.output/'native_smoke.json', proof)
        return
    if args.iterations < 1 or len(os.sched_getaffinity(0)) != 1:
        raise RuntimeError('Positive iteration count and one pinned CPU required')
    core = next(iter(os.sched_getaffinity(0)))
    root = args.output
    meta = json.loads((ROOT/'build'/'manifest.json').read_text())
    meta["host"] = platform.node()
    for mode, binary in binaries.items():
        if hashlib.sha256(binary.read_bytes()).hexdigest() != meta[mode + '_sha256']:
            raise ValueError('Binaries differ from setup manifest')
    path = root / 'openfhe_serial.json'
    if path.exists() and not args.resume:
        raise FileExistsError('Use --resume or a fresh --output')
    result = json.loads(path.read_text()) if path.exists() else dict(
        core=core, build=meta, cases=[], host=Path(os.environ['CONFHE_HOST_LOG']).read_text(),
        scope='Loopback application bytes including frames and acknowledgements. One warmup (iteration 0). '
              'Rounds are sequential masked-output batches. Std is population SD. P95 is nearest rank.')
    if result['core'] != core or result['build'] != meta:
        raise ValueError('Core or build changed. Choose a fresh --output')
    completed = {}
    for case in result['cases']:
        s = case['summary']
        if not s['fp64_parity'] or s['iterations'] != args.iterations:
            raise ValueError('Incompatible prior measurement')
        completed[s['classes'], s['n'], s['mode']] = case
    for c in (2, 7, 9):
        for n in (1024, 4096):
            hi = None
            for mode, binary in binaries.items():
                key = (c, n, mode)
                if key in completed:
                    print('SKIP', key, flush=True)
                    case = completed[key]
                else:
                    if psutil.virtual_memory().available < 24 * GIB:
                        raise MemoryError('Less than 24 GiB available')
                    print('START', key, flush=True)
                    case = measure(binary, c, n, mode, args.iterations, hi, root)
                    result['cases'].append(case)
                    export(root, result)
                    print('PASS', key, flush=True)
                hi = case['q_hi']
    export(root, result)


if __name__ == '__main__':
    main()
