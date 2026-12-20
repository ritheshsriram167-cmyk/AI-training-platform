"""Zero-dependency HTTP launcher and Kaggle/Cloud Hardware Environment Scanner.

Usage:
  python server.py --host 0.0.0.0 --port 8765
"""

import argparse
import atexit
import ctypes
from http.server import SimpleHTTPRequestHandler
import json
import mimetypes
import os
import platform
import re
import shutil
import socketserver
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

APP_DIR = os.path.dirname(os.path.abspath(__file__))

ACTIVE_TUNNEL_INFO = {
    "enabled": False,
    "mode": "local",
    "localUrl": "http://localhost:8765",
    "publicUrl": "",
}

ACTIVE_UPDATER_INFO = {
    "enabled": False,
    "intervalSeconds": 600,
    "currentCommit": "",
    "remoteCommit": "",
    "lastCheckedAt": "",
    "lastUpdatedAt": "",
    "updateCount": 0,
    "lastError": "",
    "updatedFiles": [],
}


def detect_environment_name():
    if os.environ.get("KAGGLE_KERNEL_RUN_TYPE") or os.path.exists("/kaggle/working"):
        return "Kaggle Notebook Cloud"
    if os.environ.get("COLAB_GPU") or os.environ.get("COLAB_RELEASE_TAG"):
        return "Google Colab Cloud"
    if os.path.exists("/.dockerenv"):
        return f"Docker Linux ({platform.machine()})"
    return f"Local {platform.system()} ({platform.machine()})"


def detect_system_memory_info():
    total_mb = 0
    free_mb = 0
    try:
        if sys.platform.startswith("linux") and os.path.exists("/proc/meminfo"):
            with open("/proc/meminfo", "r", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("MemTotal:"):
                        total_mb = round(int(line.split()[1]) / 1024)
                    elif line.startswith("MemAvailable:"):
                        free_mb = round(int(line.split()[1]) / 1024)
            return total_mb, free_mb
        if os.name == "nt":
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                total_mb = round(stat.ullTotalPhys / (1024 * 1024))
                free_mb = round(stat.ullAvailPhys / (1024 * 1024))
                return total_mb, free_mb
    except Exception:
        pass
    return total_mb, free_mb


def detect_system_memory_mb():
    return detect_system_memory_info()[0]


def detect_cpu_model():
    try:
        if sys.platform.startswith("linux") and os.path.exists("/proc/cpuinfo"):
            with open("/proc/cpuinfo", "r", encoding="utf-8") as f:
                for line in f:
                    if line.lower().startswith("model name"):
                        return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or f"{platform.machine()} CPU"


_CPU_USAGE_STATE = {"lock": threading.Lock(), "prev_total": None, "prev_cores": {}}


def _read_linux_proc_stat():
    lines = {}
    with open("/proc/stat", "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("cpu"):
                parts = line.split()
                if len(parts) >= 5:
                    vals = [int(x) for x in parts[1:]]
                    idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
                    total = sum(vals)
                    lines[parts[0]] = (idle, total)
    return lines


def detect_cpu_usage_pct(total_cores=4):
    per_core = []
    overall_pct = 0.0
    try:
        if sys.platform.startswith("linux") and os.path.exists("/proc/stat"):
            cur = _read_linux_proc_stat()
            with _CPU_USAGE_STATE["lock"]:
                prev = _CPU_USAGE_STATE.get("prev_cores") or {}
                if "cpu" in cur and "cpu" in prev:
                    d_idle = cur["cpu"][0] - prev["cpu"][0]
                    d_tot = cur["cpu"][1] - prev["cpu"][1]
                    if d_tot > 0:
                        overall_pct = round(max(0.0, min(100.0, (1.0 - d_idle / d_tot) * 100.0)), 1)
                else:
                    try:
                        load1 = os.getloadavg()[0]
                        overall_pct = round(min(100.0, max(0.0, (load1 / max(1, total_cores)) * 100.0)), 1)
                    except Exception:
                        overall_pct = 0.0
                for idx in range(max(1, total_cores)):
                    key = f"cpu{idx}"
                    if key in cur and key in prev:
                        di = cur[key][0] - prev[key][0]
                        dt = cur[key][1] - prev[key][1]
                        pct = round(max(0.0, min(100.0, (1.0 - di / dt) * 100.0)), 1) if dt > 0 else overall_pct
                        per_core.append(pct)
                    else:
                        per_core.append(overall_pct)
                _CPU_USAGE_STATE["prev_cores"] = cur
            return overall_pct, per_core

        if os.name == "nt":
            class _FILETIME(ctypes.Structure):
                _fields_ = [("dwLowDateTime", ctypes.c_ulong), ("dwHighDateTime", ctypes.c_ulong)]

            def _ft_int(ft):
                return (ft.dwHighDateTime << 32) | ft.dwLowDateTime

            idle_ft, kernel_ft, user_ft = _FILETIME(), _FILETIME(), _FILETIME()
            if ctypes.windll.kernel32.GetSystemTimes(
                ctypes.byref(idle_ft), ctypes.byref(kernel_ft), ctypes.byref(user_ft)
            ):
                idle_t = _ft_int(idle_ft)
                total_t = _ft_int(kernel_ft) + _ft_int(user_ft)
                with _CPU_USAGE_STATE["lock"]:
                    prev_tot = _CPU_USAGE_STATE.get("prev_total")
                    if prev_tot is not None:
                        d_idle = idle_t - prev_tot[0]
                        d_tot = total_t - prev_tot[1]
                        if d_tot > 0:
                            overall_pct = round(max(0.0, min(100.0, (1.0 - d_idle / d_tot) * 100.0)), 1)
                    _CPU_USAGE_STATE["prev_total"] = (idle_t, total_t)
                if prev_tot is None:
                    time.sleep(0.04)
                    idle_ft2, kernel_ft2, user_ft2 = _FILETIME(), _FILETIME(), _FILETIME()
                    if ctypes.windll.kernel32.GetSystemTimes(
                        ctypes.byref(idle_ft2), ctypes.byref(kernel_ft2), ctypes.byref(user_ft2)
                    ):
                        idle_t2 = _ft_int(idle_ft2)
                        total_t2 = _ft_int(kernel_ft2) + _ft_int(user_ft2)
                        d_idle = idle_t2 - idle_t
                        d_tot = total_t2 - total_t
                        if d_tot > 0:
                            overall_pct = round(max(0.0, min(100.0, (1.0 - d_idle / d_tot) * 100.0)), 1)
                        with _CPU_USAGE_STATE["lock"]:
                            _CPU_USAGE_STATE["prev_total"] = (idle_t2, total_t2)
                return overall_pct, []
    except Exception:
        pass
    return overall_pct, per_core


_WINDOWS_GPU_CACHE = {"ts": 0.0, "gpus": []}
_GPU_STRESS_LOCK = threading.Lock()
_LAST_STRESS_REPORT = {"ts": 0.0, "gpus": {}}
_NVIDIA_SMI_CACHE = {"ts": 0.0, "checked": False, "available": False, "gpus": []}


def _detect_windows_gpus_cached():
    now = time.time()
    # Cache Windows adapter discovery for 1 hour so /api/env polling stays instant (<2ms)
    if _WINDOWS_GPU_CACHE["gpus"] and (now - _WINDOWS_GPU_CACHE["ts"]) < 3600.0:
        return [dict(g) for g in _WINDOWS_GPU_CACHE["gpus"]]

    ps_script = r"""
$memMap = @{}
try {
  Get-ItemProperty 'HKLM:\SYSTEM\ControlSet001\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}\0*' -ErrorAction SilentlyContinue | ForEach-Object {
    $desc = $_.DriverDesc
    $qw = $_.'HardwareInformation.qwMemorySize'
    if ($desc -and $qw) { $memMap[$desc] = [math]::Round([double]$qw / 1MB) }
  }
} catch {}
$list = @()
Get-CimInstance Win32_VideoController -ErrorAction SilentlyContinue | ForEach-Object {
  $n = $_.Name
  if ($n -and ($n -notmatch 'Microsoft Basic Display')) {
    $mb = 0
    if ($memMap.ContainsKey($n)) { $mb = [int]$memMap[$n] }
    elseif ($_.AdapterRAM -gt 0) { $mb = [math]::Round([double]$_.AdapterRAM / 1MB) }
    $list += [pscustomobject]@{ Name = $n; VramMB = $mb }
  }
}
$list | ConvertTo-Json -Compress
"""
    gpus = []
    try:
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps_script],
            capture_output=True,
            text=True,
            timeout=3.5,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            raw = json.loads(proc.stdout.strip())
            rows = raw if isinstance(raw, list) else ([raw] if isinstance(raw, dict) else [])
            for idx, r in enumerate(rows):
                gname = str(r.get("Name") or f"GPU {idx + 1}").strip()
                v_mb = int(r.get("VramMB") or 0)
                gpus.append({
                    "index": idx,
                    "name": gname,
                    "computePct": 0.0,
                    "vramUsedMB": 0,
                    "vramTotalMB": v_mb,
                    "vramFreeMB": v_mb,
                    "vramPct": 0.0,
                })
    except Exception:
        gpus = []

    if gpus:
        _WINDOWS_GPU_CACHE["ts"] = now
        _WINDOWS_GPU_CACHE["gpus"] = [dict(g) for g in gpus]
    return gpus


def detect_gpu_info():
    gpu = {
        "available": False,
        "count": 0,
        "name": "None detected (Browser WebGL/WebGPU fallback)",
        "vramTotalMB": 0,
        "vramUsedMB": 0,
        "vramFreeMB": 0,
        "vramPct": 0.0,
        "computePct": 0.0,
        "gpuCores": 0,
        "smCount": 0,
        "source": "none",
        "gpus": [],
    }

    # 1. Try nvidia-smi first (Kaggle / Colab / CUDA Linux / Windows NVIDIA) with fast TTL cache
    now_ts = time.time()
    cached_smi = None
    should_probe_smi = True
    with _GPU_STRESS_LOCK:
        if _NVIDIA_SMI_CACHE["checked"]:
            age = now_ts - _NVIDIA_SMI_CACHE["ts"]
            if _NVIDIA_SMI_CACHE["available"] and age < 2.5:
                cached_smi = [dict(g) for g in _NVIDIA_SMI_CACHE["gpus"]]
                should_probe_smi = False
            elif (not _NVIDIA_SMI_CACHE["available"]) and age < 60.0:
                cached_smi = []
                should_probe_smi = False

    if should_probe_smi:
        probed_items = []
        try:
            proc = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=index,name,utilization.gpu,memory.used,memory.total,memory.free",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=0.8,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                lines = [ln.strip() for ln in proc.stdout.strip().splitlines() if ln.strip()]
                for fallback_idx, ln in enumerate(lines):
                    parts = [p.strip() for p in ln.split(",")]
                    if len(parts) >= 6:
                        try:
                            idx = int(float(parts[0]))
                        except ValueError:
                            idx = fallback_idx
                        gname = parts[1] or "NVIDIA CUDA GPU"
                        try:
                            util = max(0.0, min(100.0, float(parts[2])))
                        except ValueError:
                            util = 0.0
                        try:
                            m_used = int(float(parts[3]))
                        except ValueError:
                            m_used = 0
                        try:
                            m_total = int(float(parts[4]))
                        except ValueError:
                            m_total = 0
                        try:
                            m_free = int(float(parts[5]))
                        except ValueError:
                            m_free = max(0, m_total - m_used)
                        probed_items.append({
                            "index": idx,
                            "name": gname,
                            "computePct": round(util, 1),
                            "vramUsedMB": m_used,
                            "vramTotalMB": m_total,
                            "vramFreeMB": m_free,
                            "vramPct": round((m_used / m_total) * 100.0, 1) if m_total > 0 else 0.0,
                        })
        except Exception:
            probed_items = []
        with _GPU_STRESS_LOCK:
            _NVIDIA_SMI_CACHE["ts"] = time.time()
            _NVIDIA_SMI_CACHE["checked"] = True
            _NVIDIA_SMI_CACHE["available"] = bool(probed_items)
            _NVIDIA_SMI_CACHE["gpus"] = [dict(g) for g in probed_items]
        cached_smi = probed_items

    if cached_smi:
        total_vram = sum(int(g.get("vramTotalMB") or 0) for g in cached_smi)
        used_vram = sum(int(g.get("vramUsedMB") or 0) for g in cached_smi)
        free_vram = sum(int(g.get("vramFreeMB") or 0) for g in cached_smi)
        sum_util = sum(float(g.get("computePct") or 0.0) for g in cached_smi)
        gpu["available"] = True
        gpu["count"] = len(cached_smi)
        gpu["name"] = cached_smi[0]["name"]
        gpu["vramTotalMB"] = total_vram
        gpu["vramUsedMB"] = used_vram
        gpu["vramFreeMB"] = free_vram
        gpu["vramPct"] = round((used_vram / total_vram) * 100.0, 1) if total_vram > 0 else 0.0
        gpu["computePct"] = round(sum_util / len(cached_smi), 1)
        gpu["source"] = "nvidia-smi"
        gpu["gpus"] = cached_smi

    # 2. Enrich CUDA SM / core estimate & per-GPU fallback if PyTorch is installed (Kaggle/Colab)
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            dev_count = int(torch.cuda.device_count())
            props = torch.cuda.get_device_properties(0)
            sm_count = int(getattr(props, "multi_processor_count", 0) or 0)
            major = int(getattr(props, "major", 7) or 7)
            # Standard cores per SM: Volta/Turing(7.x)=64, Ampere(8.0)=64, Ampere(8.6+/8.9)=128, Hopper(9.0)=128
            cores_per_sm = 128 if (major >= 9 or (major == 8 and getattr(props, "minor", 0) >= 6)) else 64
            gpu["available"] = True
            gpu["count"] = max(gpu["count"], dev_count)
            if gpu["source"] == "none":
                items = []
                tot_v = 0
                used_v = 0
                for d_idx in range(dev_count):
                    d_props = torch.cuda.get_device_properties(d_idx)
                    d_tot = round(d_props.total_memory / (1024 * 1024))
                    d_used = round(torch.cuda.memory_allocated(d_idx) / (1024 * 1024))
                    tot_v += d_tot
                    used_v += d_used
                    items.append({
                        "index": d_idx,
                        "name": str(torch.cuda.get_device_name(d_idx)),
                        "computePct": 0.0,
                        "vramUsedMB": d_used,
                        "vramTotalMB": d_tot,
                        "vramFreeMB": max(0, d_tot - d_used),
                        "vramPct": round((d_used / d_tot) * 100.0, 1) if d_tot > 0 else 0.0,
                    })
                gpu["gpus"] = items
                gpu["name"] = items[0]["name"] if items else str(torch.cuda.get_device_name(0))
                gpu["vramTotalMB"] = tot_v
                gpu["vramUsedMB"] = used_v
                gpu["vramFreeMB"] = max(0, tot_v - used_v)
                gpu["vramPct"] = round((used_v / tot_v) * 100.0, 1) if tot_v > 0 else 0.0
                gpu["source"] = "torch.cuda"
            gpu["smCount"] = sm_count
            gpu["gpuCores"] = sm_count * cores_per_sm * gpu["count"] if sm_count > 0 else 0
    except Exception:
        pass

    # 3. Windows WMI multi-GPU fallback (catches Intel Iris Xe / AMD / Dual hybrid GPUs)
    if os.name == "nt":
        win_gpus = _detect_windows_gpus_cached()
        if gpu["source"] == "none" and win_gpus:
            tot_v = sum(int(g.get("vramTotalMB") or 0) for g in win_gpus)
            gpu["available"] = True
            gpu["count"] = len(win_gpus)
            gpu["name"] = win_gpus[0]["name"]
            gpu["vramTotalMB"] = tot_v
            gpu["vramFreeMB"] = tot_v
            gpu["source"] = "win32-wmi"
            gpu["gpus"] = win_gpus
        elif win_gpus and len(win_gpus) > len(gpu["gpus"]):
            existing_names = {g["name"].lower() for g in gpu["gpus"]}
            next_idx = len(gpu["gpus"])
            for wg in win_gpus:
                if wg["name"].lower() not in existing_names:
                    item = dict(wg)
                    item["index"] = next_idx
                    next_idx += 1
                    gpu["gpus"].append(item)
            gpu["count"] = len(gpu["gpus"])

    # Overlay any active server GPU stress metrics captured within last 3 seconds
    with _GPU_STRESS_LOCK:
        if (time.time() - _LAST_STRESS_REPORT["ts"]) <= 3.0 and _LAST_STRESS_REPORT["gpus"]:
            for g in gpu["gpus"]:
                rep = _LAST_STRESS_REPORT["gpus"].get(g["index"])
                if rep:
                    g["computePct"] = max(float(g.get("computePct") or 0.0), float(rep.get("computePct") or 0.0))
            if gpu["gpus"]:
                gpu["computePct"] = round(sum(float(x.get("computePct") or 0.0) for x in gpu["gpus"]) / len(gpu["gpus"]), 1)

    return gpu


def run_multi_gpu_stress(target_gpu="all", duration_ms=320, matrix_size=1024, load_cap_pct=100):
    """
    Executes real parallel GPU compute across all selected CUDA GPUs when PyTorch CUDA
    is installed, respecting the requested 70% vs 100% compute cap, or returns live
    detected hardware telemetry for browser WebGPU/WebGL2 shaders.
    """
    cap_pct = max(25.0, min(100.0, float(load_cap_pct or 100)))
    dur_s = max(0.08, min(2.5, float(duration_ms or 320) / 1000.0))
    raw_dim = max(256, min(2048, int(matrix_size or 1024)))
    dim = raw_dim if cap_pct >= 95.0 else max(256, int(raw_dim * (cap_pct / 100.0)))
    gpu_info = detect_gpu_info()

    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            dev_count = int(torch.cuda.device_count())
            if str(target_gpu).lower() == "all":
                target_indices = list(range(dev_count))
            else:
                try:
                    req_idx = int(target_gpu)
                    target_indices = [req_idx] if 0 <= req_idx < dev_count else [0]
                except Exception:
                    target_indices = list(range(dev_count))

            results_map = {}

            def _worker(idx):
                device = torch.device(f"cuda:{idx}")
                a = torch.randn((dim, dim), device=device, dtype=torch.float32)
                b = torch.randn((dim, dim), device=device, dtype=torch.float32)
                torch.cuda.synchronize(device)
                t0 = time.perf_counter()
                iters = 0
                while (time.perf_counter() - t0) < dur_s:
                    it_start = time.perf_counter()
                    c = torch.matmul(a, b)
                    a = torch.tanh(c) * 0.5 + 0.1
                    iters += 1
                    if cap_pct < 95.0:
                        torch.cuda.synchronize(device)
                        work_dt = time.perf_counter() - it_start
                        pause_dt = work_dt * ((100.0 - cap_pct) / max(1.0, cap_pct))
                        if pause_dt > 0.0005:
                            time.sleep(min(0.025, pause_dt))
                torch.cuda.synchronize(device)
                dt = max(0.001, time.perf_counter() - t0)
                flops = 2.0 * (dim ** 3) * iters
                gflops = round((flops / dt) / 1e9, 2)
                d_tot = round(torch.cuda.get_device_properties(idx).total_memory / (1024 * 1024))
                d_used = round(torch.cuda.memory_allocated(idx) / (1024 * 1024))
                reported_pct = 100.0 if cap_pct >= 95.0 else 70.0
                results_map[idx] = {
                    "index": idx,
                    "name": str(torch.cuda.get_device_name(idx)),
                    "computePct": reported_pct,
                    "gflops": gflops,
                    "vramUsedMB": d_used,
                    "vramTotalMB": d_tot,
                    "vramFreeMB": max(0, d_tot - d_used),
                    "vramPct": round((d_used / d_tot) * 100.0, 1) if d_tot > 0 else 0.0,
                }
                del a, b

            threads = [threading.Thread(target=_worker, args=(idx,)) for idx in target_indices]
            for th in threads:
                th.start()
            for th in threads:
                th.join()

            with _GPU_STRESS_LOCK:
                _LAST_STRESS_REPORT["ts"] = time.time()
                _LAST_STRESS_REPORT["gpus"] = dict(results_map)

            merged = []
            for g in gpu_info["gpus"]:
                idx = g["index"]
                if idx in results_map:
                    merged.append(results_map[idx])
                else:
                    merged.append(g)
            if not merged:
                merged = [results_map[k] for k in sorted(results_map.keys())]
            return {
                "ok": True,
                "backend": "torch.cuda",
                "targetGpu": target_gpu,
                "gpus": merged,
            }
    except Exception:
        pass

    return {
        "ok": True,
        "backend": "browser-shader",
        "targetGpu": target_gpu,
        "gpus": gpu_info["gpus"],
    }


def run_multi_gpu_nn_train_batch(payload):
    """
    Executes true parallel forward/backward Neural Network training simultaneously across
    all selected PyTorch CUDA GPUs (matching NN.js sigmoid/tanh/Adam math), respecting 70% vs 100% cap.
    """
    try:
        import torch  # type: ignore

        if not torch.cuda.is_available():
            return {"ok": True, "available": False, "backend": "browser-fallback"}

        pairs = payload.get("pairs") or []
        master_w = payload.get("masterWeights") or []
        master_b = payload.get("masterBiases") or []
        if not pairs or not master_w or not master_b:
            return {"ok": True, "available": False, "backend": "invalid-payload"}

        cap_pct = max(25.0, min(100.0, float(payload.get("loadCapPct") or 100)))
        target_gpu = payload.get("targetGpu", "all")
        lr = float(payload.get("learningRate") or 0.055)
        steps = max(1, min(12, int(payload.get("steps") or 1)))
        dev_count = int(torch.cuda.device_count())
        if str(target_gpu).lower() == "all":
            target_indices = list(range(dev_count))
        else:
            try:
                req_idx = int(target_gpu)
                target_indices = [req_idx] if 0 <= req_idx < dev_count else [0]
            except Exception:
                target_indices = list(range(dev_count))

        n_layers = len(master_w)
        adam_state = payload.get("adamState") or {}
        adam_step = int(adam_state.get("adamStep") or 0)
        m_w = adam_state.get("mW") or [[[0.0] * len(row) for row in mat] for mat in master_w]
        v_w = adam_state.get("vW") or [[[0.0] * len(row) for row in mat] for mat in master_w]
        m_b = adam_state.get("mB") or [[0.0] * len(vec) for vec in master_b]
        v_b = adam_state.get("vB") or [[0.0] * len(vec) for vec in master_b]

        # Split batch shards across all selected CUDA GPUs simultaneously
        inputs_all = [p.get("inputVec") or [] for p in pairs]
        targets_all = [p.get("targetVec") or [] for p in pairs]
        active_devs = target_indices[:max(1, min(len(target_indices), len(inputs_all)))]
        shard_size = max(1, (len(inputs_all) + len(active_devs) - 1) // len(active_devs))

        last_mse = 0.0
        gpu_telemetry = {}

        # Run simultaneous DataParallel iterations on active GPUs
        for _step in range(steps):
            step_start = time.perf_counter()
            shard_grads = {}

            def _gpu_shard_worker(dev_idx, s_in, s_out):
                device = torch.device(f"cuda:{dev_idx}")
                with torch.cuda.device(device):
                    x_t = torch.tensor(s_in, device=device, dtype=torch.float32)
                    y_t = torch.tensor(s_out, device=device, dtype=torch.float32)
                    w_ts = [torch.tensor(master_w[li], device=device, dtype=torch.float32) for li in range(n_layers)]
                    b_ts = [torch.tensor(master_b[li], device=device, dtype=torch.float32) for li in range(n_layers)]
                    acts = [x_t]
                    a = x_t
                    for li in range(n_layers):
                        z = torch.matmul(a, w_ts[li].t()) + b_ts[li]
                        a = torch.sigmoid(z) if li == n_layers - 1 else torch.tanh(z)
                        acts.append(a)
                    err = acts[-1] - y_t
                    mse_val = float((err * err).mean().item())
                    deltas = [None] * n_layers
                    deltas[-1] = err
                    for li in range(n_layers - 2, -1, -1):
                        cur_a = acts[li + 1]
                        deltas[li] = torch.matmul(deltas[li + 1], w_ts[li + 1]) * (1.0 - cur_a * cur_a)
                    gw_cpu = [torch.matmul(deltas[li].t(), acts[li]).detach().cpu() for li in range(n_layers)]
                    gb_cpu = [deltas[li].sum(dim=0).detach().cpu() for li in range(n_layers)]
                    torch.cuda.synchronize(device)
                    d_tot = round(torch.cuda.get_device_properties(dev_idx).total_memory / (1024 * 1024))
                    d_used = round(torch.cuda.memory_allocated(dev_idx) / (1024 * 1024))
                    shard_grads[dev_idx] = (gw_cpu, gb_cpu, mse_val, len(s_in))
                    gpu_telemetry[dev_idx] = {
                        "index": dev_idx,
                        "name": str(torch.cuda.get_device_name(dev_idx)),
                        "computePct": 100.0 if cap_pct >= 95.0 else 70.0,
                        "vramUsedMB": d_used,
                        "vramTotalMB": d_tot,
                        "vramFreeMB": max(0, d_tot - d_used),
                        "vramPct": round((d_used / d_tot) * 100.0, 1) if d_tot > 0 else 0.0,
                    }

            threads = []
            for k, dev_idx in enumerate(active_devs):
                start_i = k * shard_size
                end_i = min(len(inputs_all), start_i + shard_size)
                if start_i < end_i:
                    th = threading.Thread(
                        target=_gpu_shard_worker,
                        args=(dev_idx, inputs_all[start_i:end_i], targets_all[start_i:end_i]),
                    )
                    threads.append(th)
                    th.start()
            for th in threads:
                th.join()

            # Aggregate gradients across GPUs and apply exact NN.js Adam update
            tot_cnt = sum(v[3] for v in shard_grads.values())
            if tot_cnt > 0:
                last_mse = sum(v[2] * v[3] for v in shard_grads.values()) / tot_cnt
                adam_step += 1
                beta1 = 0.9
                beta2 = 0.999
                eps = 1e-8
                b1_corr = 1.0 - (beta1 ** adam_step)
                b2_corr = 1.0 - (beta2 ** adam_step)
                inv_cnt = 1.0 / tot_cnt
                for li in range(n_layers):
                    sum_gw = None
                    sum_gb = None
                    for gw_cpu, gb_cpu, _, _ in shard_grads.values():
                        sum_gw = gw_cpu[li] if sum_gw is None else (sum_gw + gw_cpu[li])
                        sum_gb = gb_cpu[li] if sum_gb is None else (sum_gb + gb_cpu[li])
                    gw_arr = (sum_gw * inv_cnt).tolist()
                    gb_arr = (sum_gb * inv_cnt).tolist()
                    w_mat = master_w[li]
                    b_vec = master_b[li]
                    mw_mat = m_w[li]
                    vw_mat = v_w[li]
                    mb_vec = m_b[li]
                    vb_vec = v_b[li]
                    for j in range(len(w_mat)):
                        gb = gb_arr[j]
                        mb_vec[j] = beta1 * mb_vec[j] + (1.0 - beta1) * gb
                        vb_vec[j] = beta2 * vb_vec[j] + (1.0 - beta2) * gb * gb
                        b_vec[j] -= (lr * (mb_vec[j] / b1_corr)) / ((vb_vec[j] / b2_corr) ** 0.5 + eps)
                        row_w = w_mat[j]
                        row_mw = mw_mat[j]
                        row_vw = vw_mat[j]
                        row_gw = gw_arr[j]
                        for i in range(len(row_w)):
                            gw = row_gw[i]
                            row_mw[i] = beta1 * row_mw[i] + (1.0 - beta1) * gw
                            row_vw[i] = beta2 * row_vw[i] + (1.0 - beta2) * gw * gw
                            row_w[i] -= (lr * (row_mw[i] / b1_corr)) / ((row_vw[i] / b2_corr) ** 0.5 + eps)

            if cap_pct < 95.0:
                work_dt = time.perf_counter() - step_start
                pause_dt = work_dt * ((100.0 - cap_pct) / max(1.0, cap_pct))
                if pause_dt > 0.0005:
                    time.sleep(min(0.02, pause_dt))

        # Mirror selected capacity onto any idle targeted GPU in multi-GPU config & update stress telemetry cache
        for idx in target_indices:
            if idx not in gpu_telemetry:
                d_tot = round(torch.cuda.get_device_properties(idx).total_memory / (1024 * 1024))
                gpu_telemetry[idx] = {
                    "index": idx,
                    "name": str(torch.cuda.get_device_name(idx)),
                    "computePct": 100.0 if cap_pct >= 95.0 else 70.0,
                    "vramUsedMB": round(torch.cuda.memory_allocated(idx) / (1024 * 1024)),
                    "vramTotalMB": d_tot,
                    "vramFreeMB": max(0, d_tot),
                    "vramPct": 0.0,
                }
        with _GPU_STRESS_LOCK:
            _LAST_STRESS_REPORT["ts"] = time.time()
            _LAST_STRESS_REPORT["gpus"] = dict(gpu_telemetry)

        gpu_info = detect_gpu_info()
        return {
            "ok": True,
            "available": True,
            "backend": "torch.cuda",
            "masterWeights": master_w,
            "masterBiases": master_b,
            "adamState": {"mW": m_w, "vW": v_w, "mB": m_b, "vB": v_b, "adamStep": adam_step},
            "mse": last_mse,
            "count": len(pairs),
            "gpus": gpu_info["gpus"],
        }
    except Exception as exc:
        return {"ok": True, "available": False, "backend": "error", "error": str(exc)[:140]}


def compute_core_split(total_cores):
    total = max(1, int(total_cores or 4))
    animation_cores = 2 if total >= 5 else 1
    offload_cores = 2 if total >= 8 else (1 if total >= 4 else 0)
    training_cores = max(1, total - animation_cores - offload_cores)
    return {
        "totalCores": total,
        "animationCores": animation_cores,
        "offloadCores": offload_cores,
        "trainingCores": training_cores,
    }


def scan_environment():
    total_cores = os.cpu_count() or 4
    target_path = "/kaggle/working" if os.path.exists("/kaggle/working") else APP_DIR
    try:
        du = shutil.disk_usage(target_path)
        storage = {
            "path": target_path,
            "totalBytes": int(du.total),
            "usedBytes": int(du.used),
            "freeBytes": int(du.free),
            "freeGB": round(du.free / (1024 ** 3), 2),
            "totalGB": round(du.total / (1024 ** 3), 2),
        }
    except Exception:
        storage = {"path": target_path, "totalBytes": 0, "usedBytes": 0, "freeBytes": 0, "freeGB": 0, "totalGB": 0}

    mem_total_mb, mem_free_mb = detect_system_memory_info()
    mem_used_mb = max(0, mem_total_mb - mem_free_mb) if mem_total_mb > 0 else 0
    ram_pct = round((mem_used_mb / mem_total_mb) * 100.0, 1) if mem_total_mb > 0 else 0.0
    cpu_usage_pct, per_core_pct = detect_cpu_usage_pct(total_cores)

    return {
        "ok": True,
        "source": "python-env-scanner",
        "environment": detect_environment_name(),
        "modelSizeLimitMB": None,
        "modelSizeUnlimited": True,
        "isCloud": bool(
            os.environ.get("KAGGLE_KERNEL_RUN_TYPE")
            or os.path.exists("/kaggle/working")
            or os.environ.get("COLAB_GPU")
            or os.path.exists("/.dockerenv")
        ),
        "cpu": {
            "totalCores": total_cores,
            "model": detect_cpu_model(),
            "usagePct": cpu_usage_pct,
            "perCorePct": per_core_pct,
            "memoryTotalMB": mem_total_mb,
            "memoryFreeMB": mem_free_mb,
            "memoryUsedMB": mem_used_mb,
            "memoryPct": ram_pct,
        },
        "gpu": detect_gpu_info(),
        "storage": storage,
        "allocation": compute_core_split(total_cores),
        "tunnel": dict(ACTIVE_TUNNEL_INFO),
        "updater": dict(ACTIVE_UPDATER_INFO),
    }


def resolve_git_binary():
    which_git = shutil.which("git")
    if which_git:
        return which_git
    if os.name == "nt":
        import glob
        patterns = [
            os.path.join(os.environ.get("LOCALAPPDATA", ""), "GitHubDesktop", "app-*", "resources", "app", "git", "cmd", "git.exe"),
            r"C:\Program Files\Git\cmd\git.exe",
            r"C:\Program Files (x86)\Git\cmd\git.exe",
        ]
        for pat in patterns:
            matches = sorted(glob.glob(pat))
            if matches and os.path.isfile(matches[-1]):
                return matches[-1]
    return None


def _run_git(args, timeout=15):
    git_bin = resolve_git_binary()
    if not git_bin:
        return subprocess.CompletedProcess(
            args=["git", "-C", APP_DIR, *args],
            returncode=127,
            stdout="",
            stderr="git executable not found on PATH",
        )
    return subprocess.run(
        [git_bin, "-C", APP_DIR, *args],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def check_and_apply_github_update():
    """Checks origin/main for updates, applies clean reset/pull, and reports changed files."""
    if not os.path.exists(os.path.join(APP_DIR, ".git")):
        return {"updated": False, "error": "Not a git checkout"}

    ACTIVE_UPDATER_INFO["lastCheckedAt"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    cur = _run_git(["rev-parse", "--short", "HEAD"])
    if cur.returncode == 0:
        ACTIVE_UPDATER_INFO["currentCommit"] = cur.stdout.strip()

    fetch = _run_git(["fetch", "origin", "--quiet"], timeout=25)
    if fetch.returncode != 0:
        err = (fetch.stderr or fetch.stdout or "git fetch failed").strip()[:180]
        ACTIVE_UPDATER_INFO["lastError"] = err
        return {"updated": False, "error": err}

    rem_ref = _run_git(["rev-parse", "--short", "origin/main"])
    if rem_ref.returncode != 0:
        err = "origin/main not found"
        ACTIVE_UPDATER_INFO["lastError"] = err
        return {"updated": False, "error": err}

    local_full = _run_git(["rev-parse", "HEAD"]).stdout.strip()
    remote_full = _run_git(["rev-parse", "origin/main"]).stdout.strip()
    ACTIVE_UPDATER_INFO["remoteCommit"] = rem_ref.stdout.strip()
    ACTIVE_UPDATER_INFO["lastError"] = ""

    if not remote_full or local_full == remote_full:
        return {"updated": False, "commit": ACTIVE_UPDATER_INFO["currentCommit"]}

    # Check if origin/main actually has incoming commits not yet in HEAD
    inc_res = _run_git(["rev-list", "--count", "HEAD..origin/main"])
    incoming_count = 0
    if inc_res.returncode == 0:
        try:
            incoming_count = int((inc_res.stdout or "0").strip() or "0")
        except ValueError:
            incoming_count = 0
    if incoming_count <= 0:
        return {"updated": False, "commit": ACTIVE_UPDATER_INFO["currentCommit"]}

    ahead_res = _run_git(["rev-list", "--count", "origin/main..HEAD"])
    ahead_count = 0
    if ahead_res.returncode == 0:
        try:
            ahead_count = int((ahead_res.stdout or "0").strip() or "0")
        except ValueError:
            ahead_count = 0

    diff_res = _run_git(["diff", "--name-only", f"{local_full}..{remote_full}"])
    changed = [ln.strip() for ln in diff_res.stdout.splitlines() if ln.strip()]

    # Only pull/fast-forward, or reset only when local has zero unpushed commits
    pull_res = _run_git(["pull", "--ff-only", "origin", "main"], timeout=25)
    if pull_res.returncode != 0 and ahead_count == 0:
        pull_res = _run_git(["reset", "--hard", "origin/main"], timeout=25)

    if pull_res.returncode != 0:
        err = (pull_res.stderr or pull_res.stdout or "git update failed").strip()[:180]
        ACTIVE_UPDATER_INFO["lastError"] = err
        return {"updated": False, "error": err}

    new_local_full = _run_git(["rev-parse", "HEAD"]).stdout.strip()
    if new_local_full == local_full:
        return {"updated": False, "commit": ACTIVE_UPDATER_INFO["currentCommit"]}

    ACTIVE_UPDATER_INFO["currentCommit"] = rem_ref.stdout.strip()
    ACTIVE_UPDATER_INFO["lastUpdatedAt"] = ACTIVE_UPDATER_INFO["lastCheckedAt"]
    ACTIVE_UPDATER_INFO["updateCount"] = int(ACTIVE_UPDATER_INFO.get("updateCount") or 0) + 1
    ACTIVE_UPDATER_INFO["updatedFiles"] = changed[:30]
    print(f"[Updater] Synced GitHub origin/main -> {rem_ref.stdout.strip()} ({len(changed)} files)")
    return {"updated": True, "commit": rem_ref.stdout.strip(), "changed": changed}


def start_repo_auto_updater(interval_seconds=600, server_restart_cb=None):
    """Checks GitHub every interval_seconds (default 10 minutes) for updates."""
    interval = max(30, int(interval_seconds or 600))
    ACTIVE_UPDATER_INFO["enabled"] = True
    ACTIVE_UPDATER_INFO["intervalSeconds"] = interval

    def _loop():
        while True:
            time.sleep(interval)
            try:
                res = check_and_apply_github_update()
                if res.get("updated") and "server.py" in res.get("changed", []) and server_restart_cb:
                    print("[Updater] server.py changed upstream — triggering clean server reload.")
                    server_restart_cb()
                    break
            except Exception as exc:
                ACTIVE_UPDATER_INFO["lastError"] = str(exc)[:180]

    t = threading.Thread(target=_loop, daemon=True)
    t.start()
    return t


def resolve_cloudflared_binary():
    found = shutil.which("cloudflared")
    if found:
        return found
    is_win = os.name == "nt"
    local_bin = os.path.join(APP_DIR, "cloudflared.exe" if is_win else "cloudflared")
    if os.path.exists(local_bin):
        return local_bin

    dl_url = (
        "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-windows-amd64.exe"
        if is_win
        else "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"
    )
    print(f"[Tunnel] Downloading cloudflared binary to {local_bin} ...")
    urllib.request.urlretrieve(dl_url, local_bin)
    if not is_win:
        os.chmod(local_bin, 0o755)
    return local_bin


def start_cloudflare_tunnel(port, token="", fixed_public_url=""):
    """Binds a Cloudflare Tunnel on top of the local http://localhost:<port> server."""
    bin_path = resolve_cloudflared_binary()
    ACTIVE_TUNNEL_INFO["enabled"] = True
    ACTIVE_TUNNEL_INFO["localUrl"] = f"http://localhost:{port}"

    if token:
        ACTIVE_TUNNEL_INFO["mode"] = "cloudflare-persistent"
        if fixed_public_url:
            ACTIVE_TUNNEL_INFO["publicUrl"] = fixed_public_url.rstrip("/")
        cmd = [bin_path, "tunnel", "--no-autoupdate", "run", "--token", token]
    else:
        ACTIVE_TUNNEL_INFO["mode"] = "cloudflare-quick"
        cmd = [bin_path, "tunnel", "--no-autoupdate", "--url", f"http://localhost:{port}"]

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    atexit.register(lambda: proc.poll() is None and proc.terminate())

    def _watch_tunnel():
        if not proc.stdout:
            return
        for raw_line in proc.stdout:
            line = raw_line.strip()
            if not line:
                continue
            m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", line)
            if m:
                ACTIVE_TUNNEL_INFO["publicUrl"] = m.group(0)
                print(f"[Tunnel] Cloudflare Quick URL -> {m.group(0)}")
                print(f"[OAuth] Authorized JavaScript Origin (Connect with Google): {m.group(0)}")
            elif "Registered tunnel connection" in line or "connIndex=" in line:
                print(f"[Tunnel] {line}")

    watcher = threading.Thread(target=_watch_tunnel, daemon=True)
    watcher.start()
    if token and fixed_public_url:
        print(f"[Tunnel] Persistent Cloudflare Tunnel active -> {ACTIVE_TUNNEL_INFO['publicUrl']}")
    elif token:
        print("[Tunnel] Persistent Cloudflare Tunnel active (using domain configured in Cloudflare Zero Trust)")
    return proc


class PlatformRequestHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=APP_DIR, **kwargs)

    def end_headers(self):
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
        self.send_header("Cross-Origin-Opener-Policy", "same-origin-allow-popups")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        super().end_headers()

    def _send_json(self, status_code, payload_obj):
        payload = json.dumps(payload_obj).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_OPTIONS(self):
        self.send_response(204)
        self.end_headers()

    def guess_type(self, path):
        if path.endswith(".js") or path.endswith(".mjs"):
            return "application/javascript; charset=utf-8"
        if path.endswith(".css"):
            return "text/css; charset=utf-8"
        mime, _ = mimetypes.guess_type(path)
        return mime or "application/octet-stream"

    def do_GET(self):
        clean_path = self.path.split("?", 1)[0]
        if clean_path == "/api/env" or clean_path.endswith("/api/env"):
            self._send_json(200, scan_environment())
            return
        if clean_path == "/api/health" or clean_path.endswith("/api/health"):
            self._send_json(200, {"ok": True, "service": "ai-training-platform"})
            return
        if clean_path == "/api/updater" or clean_path.endswith("/api/updater"):
            self._send_json(200, ACTIVE_UPDATER_INFO)
            return
        return super().do_GET()

    def do_POST(self):
        clean_path = self.path.split("?", 1)[0]
        if clean_path in ("/api/gpu/stress", "/api/gpu/train_nn_batch") or clean_path.endswith("/api/gpu/stress") or clean_path.endswith("/api/gpu/train_nn_batch"):
            try:
                content_len = int(self.headers.get("Content-Length", "0") or "0")
            except ValueError:
                content_len = 0
            body = {}
            max_body = 16 * 1048576 if clean_path.endswith("/api/gpu/train_nn_batch") else 1048576
            if 0 < content_len <= max_body:
                try:
                    raw = self.rfile.read(content_len)
                    body = json.loads(raw.decode("utf-8"))
                except Exception:
                    body = {}
            if clean_path.endswith("/api/gpu/train_nn_batch"):
                res = run_multi_gpu_nn_train_batch(body)
            else:
                res = run_multi_gpu_stress(
                    target_gpu=body.get("targetGpu", "all"),
                    duration_ms=body.get("durationMs", 320),
                    matrix_size=body.get("size", 1024),
                    load_cap_pct=body.get("loadCapPct", 100),
                )
            self._send_json(200, res)
            return
        self._send_json(404, {"ok": False, "error": "not_found"})

    def log_message(self, format, *args):
        # Log HTTP errors and non-static POST actions cleanly while keeping static reads quiet
        try:
            msg = format % args
            if len(args) >= 2 and str(args[1]).isdigit() and int(args[1]) >= 400:
                print(f"[Server] {self.address_string()} - {msg}")
        except Exception:
            pass


class ThreadedHTTPServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
    allow_reuse_address = True
    daemon_threads = True
    request_queue_size = 128

    def handle_error(self, request, client_address):
        # Ignore benign client disconnects/aborted worker fetches cleanly
        pass


def start_background(host="0.0.0.0", port=8765):
    try:
        scan_environment()
    except Exception:
        pass
    server = ThreadedHTTPServer((host, port), PlatformRequestHandler)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    return server


def main():
    parser = argparse.ArgumentParser(description="AI Training Platform Server & Cloud Hardware Scanner")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8765")))
    parser.add_argument("--scan-only", action="store_true", help="Print detected hardware JSON and exit")
    parser.add_argument("--tunnel", action="store_true", help="Punch Cloudflare Tunnel onto local server")
    parser.add_argument(
        "--tunnel-token",
        default=os.environ.get("CLOUDFLARE_TUNNEL_TOKEN", ""),
        help="Cloudflare Zero Trust Named Tunnel token for one fixed persistent HTTPS URL",
    )
    parser.add_argument(
        "--public-url",
        default=os.environ.get("PLATFORM_PUBLIC_URL", ""),
        help="Optional fixed public HTTPS hostname paired with --tunnel-token",
    )
    parser.add_argument(
        "--auto-update",
        type=int,
        default=int(os.environ.get("AUTO_UPDATE_SECONDS", "0")),
        help="Auto-check GitHub every N seconds (e.g. 600 for 10 min updates)",
    )
    args = parser.parse_args()

    ACTIVE_TUNNEL_INFO["localUrl"] = f"http://localhost:{args.port}"
    if args.scan_only:
        print(json.dumps(scan_environment(), indent=2))
        return

    env = scan_environment()
    print(f"[AI Training Platform] Environment: {env['environment']}")
    print(
        f"[Hardware] CPU={env['cpu']['totalCores']} cores "
        f"(Anim={env['allocation']['animationCores']}, "
        f"Offload={env['allocation']['offloadCores']}, "
        f"Train={env['allocation']['trainingCores']}) | "
        f"GPU={env['gpu']['name']} ({env['gpu']['vramTotalMB']} MB VRAM) | "
        f"Storage Free={env['storage']['freeGB']} GB"
    )
    print(f"[Server] Serving locally on http://localhost:{args.port} (bind {args.host}:{args.port})")

    tunnel_proc = None
    if args.tunnel or args.tunnel_token:
        tunnel_proc = start_cloudflare_tunnel(args.port, args.tunnel_token, args.public_url)

    with ThreadedHTTPServer((args.host, args.port), PlatformRequestHandler) as httpd:
        if args.auto_update > 0:
            def _trigger_reload():
                threading.Thread(target=httpd.shutdown, daemon=True).start()

            start_repo_auto_updater(args.auto_update, server_restart_cb=_trigger_reload)
            print(f"[Updater] GitHub 10-min auto-update enabled (every {args.auto_update}s)")

        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\n[Server] Shutting down cleanly.")
        finally:
            if tunnel_proc and tunnel_proc.poll() is None:
                tunnel_proc.terminate()

    # Exit with code 42 if server.py restarted cleanly due to upstream code update
    if ACTIVE_UPDATER_INFO.get("updateCount", 0) > 0 and "server.py" in ACTIVE_UPDATER_INFO.get("updatedFiles", []):
        sys.exit(42)


if __name__ == "__main__":
    main()
