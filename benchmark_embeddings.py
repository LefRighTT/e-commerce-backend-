"""Measure cold and warm embedding search in isolated processes."""
import ctypes
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def peak_mib():
    if os.name == "nt":
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        handle = ctypes.windll.kernel32.GetCurrentProcess
        handle.restype = wintypes.HANDLE
        get_info = ctypes.windll.psapi.GetProcessMemoryInfo
        get_info.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
        if not get_info(handle(), ctypes.byref(counters), counters.cb):
            raise OSError("GetProcessMemoryInfo failed")
        return counters.PeakWorkingSetSize / 1024**2
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (1024**2 if sys.platform == "darwin" else 1024)


def worker(mode):
    from app.ml.embeddings import EmbeddingIndex
    from app.ml.vector_cache import CACHE_PATH

    products = json.loads(Path("data/products.json").read_text(encoding="utf-8"))
    products = [{**p, "_id": str(i)} for i, p in enumerate(products)]
    if mode == "cached" and not CACHE_PATH.is_file():
        raise FileNotFoundError("Run python precompute_embeddings.py first")
    baseline = peak_mib()
    index = EmbeddingIndex()
    start = time.perf_counter()
    index.build(products, cache_path=CACHE_PATH if mode == "cached" else None)
    build_ms = (time.perf_counter() - start) * 1000
    after_build = peak_mib()
    start = time.perf_counter()
    results = index.search("something to put on my lips")
    cold_ms = (time.perf_counter() - start) * 1000
    start = time.perf_counter()
    index.search("something to put on my lips")
    warm_ms = (time.perf_counter() - start) * 1000
    return {
        "mode": mode, "products": len(products),
        "baseline_peak_mib": round(baseline, 1),
        "after_build_peak_mib": round(after_build, 1),
        "total_peak_mib": round(peak_mib(), 1),
        "build_ms": round(build_ms, 1), "first_query_ms": round(cold_ms, 1),
        "warm_query_ms": round(warm_ms, 1),
        "top_names": [p["name"] for p in results[:3]],
    }


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
        print(json.dumps(worker(sys.argv[2])))
    else:
        for mode in ("uncached", "cached"):
            output = subprocess.check_output(
                [sys.executable, __file__, "--worker", mode], text=True
            )
            print(output.strip().splitlines()[-1], flush=True)
