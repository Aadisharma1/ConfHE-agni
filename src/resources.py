"""Enforce aggregate process-tree memory limits on the shared host."""
import os
import threading
import time
import psutil

GIB = 1 << 30


def watch_memory():
    proc = psutil.Process()
    def sample():
        warned = False
        while True:
            total = 0
            for child in [proc, *proc.children(recursive=True)]:
                try:
                    total += child.memory_info().rss
                except psutil.NoSuchProcess:
                    continue
            if total > 36 * GIB:
                print('Host RSS exceeded 36 GiB', flush=True)
                os._exit(70)
            if total > 32 * GIB and not warned:
                print('Warning: host RSS exceeded 32 GiB', flush=True)
                warned = True
            time.sleep(.25)
    threading.Thread(target=sample, daemon=True).start()


def verify_cuda():
    import torch
    if not torch.cuda.is_available() or torch.version.cuda != '12.8':
        raise RuntimeError('Agni requires CUDA PyTorch cu128')
    if torch.cuda.get_device_capability() != (12, 0) or 'sm_120' not in torch.cuda.get_arch_list():
        raise RuntimeError('Expected sm_120 device and native PyTorch kernels')
    cap = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1., 30 * GIB / cap), device=0)
    a = torch.ones((512, 512), device='cuda')
    if not torch.all(a @ a == 512).item():
        raise RuntimeError('CUDA matmul failed')
    print(torch.__version__, torch.cuda.get_device_name(), 'sm_120 matmul OK', flush=True)
