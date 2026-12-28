"""Host policy: one budget unit is a CPU mask, 32 GiB of RAM and 8 GiB of VRAM."""

from collections import Counter
from dataclasses import dataclass
from math import isfinite
import os
from pathlib import Path
import shutil
import subprocess


LANES = ('tsc', 'tser', 'm4')
MODES = ('serial', 'static', 'adaptive')
ROTATIONS = tuple(MODES[i:] + MODES[:i] for i in range(len(MODES)))
GIB = 1024 ** 3
GPU_MIB = 8192
RAM_GIB = 32


@dataclass(frozen=True)
class Capacity:
    free_mib: int
    ram_gib: float
    disk_gib: float
    utilization: int

    def available(self, running, *, recovering=False):
        if not (isfinite(self.disk_gib) and isfinite(self.ram_gib) and 0 <= self.utilization <= 100):
            return 0
        if self.disk_gib < (45 if recovering else 40):
            return 0
        # Treat unclassified usage as foreign. Account for observed live reservations
        # once, but reserve their not-yet-consumed remainder before admitting work.
        free_gpu = self.free_mib - (10240 if recovering else GPU_MIB)
        free_ram = self.ram_gib - (40 if recovering else RAM_GIB)
        for used_mib, rss_gib in running:
            free_gpu -= max(0, GPU_MIB - used_mib)
            free_ram -= max(0, RAM_GIB - rss_gib)
        return max(0, min(len(LANES) - len(running), free_gpu // GPU_MIB, int(free_ram // RAM_GIB)))


def cpu_masks():
    # The target host has physical cores 0:24 and 24:48 on two NUMA nodes.
    masks = [frozenset(range(i, i + 6)) | frozenset(range(i + 24, i + 30)) for i in (0, 6, 12)]
    allocated = set().union(*masks)
    if not allocated <= os.sched_getaffinity(0):
        raise RuntimeError('CPU allocation differs from the admitted host')
    siblings = []
    for cpu in sorted(allocated):
        path = Path(f'/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list')
        siblings.append(path.read_text().strip())
    if len(set(siblings)) != 36:
        raise RuntimeError('The CPU masks must select distinct physical cores')
    return masks


def _smi(query):
    return subprocess.check_output(['nvidia-smi', '--query-' + query, '--format=csv,noheader,nounits'],
                                   text=True, timeout=5).strip().splitlines()


def observe(root):
    gpu, = _smi('gpu=memory.free,utilization.gpu')
    free, utilization = map(int, gpu.split(','))
    return host_capacity(root, free, utilization)


def host_capacity(root, free, utilization):
    ram = next(int(line.split()[1]) for line in Path('/proc/meminfo').read_text().splitlines()
               if line.startswith('MemAvailable:'))
    return Capacity(free, ram / 2**20, shutil.disk_usage(root).free / GIB, utilization)


def next_lane(mode, queues, active, charged):
    """Prefer a waiting lane to a second grant, then the least charged lane."""
    if mode not in MODES:
        raise ValueError(mode)
    if mode == 'serial' and active:
        return None
    limit = 2 if mode == 'adaptive' else 1
    counts = Counter(active)
    candidates = [lane for lane in LANES if queues[lane] and counts[lane] < limit]
    if not candidates or len(active) >= len(LANES):
        return None
    if mode == 'serial':
        return candidates[0]
    return min(candidates, key=lambda lane: (counts[lane], charged[lane]))
