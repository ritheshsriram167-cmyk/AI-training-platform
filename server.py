"""Zero-dependency HTTP launcher and Kaggle/Cloud Hardware Environment Scanner.

Usage:
  python server.py --host 0.0.0.0 --port 8765
"""

import argparse
import atexit
import ctypes
from http.server import SimpleHTTPRequestHandler
import html as html_lib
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
                return overall_pct, []
    except Exception:
        pass
    return overall_pct, per_core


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

    # 1. Try nvidia-smi first (Kaggle / Colab / CUDA Linux / Windows)
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,name,utilization.gpu,memory.used,memory.total,memory.free",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            lines = [ln.strip() for ln in proc.stdout.strip().splitlines() if ln.strip()]
            total_vram = 0
            used_vram = 0
            free_vram = 0
            sum_util = 0.0
            gpu_items = []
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
                    total_vram += m_total
                    used_vram += m_used
                    free_vram += m_free
                    sum_util += util
                    gpu_items.append({
                        "index": idx,
                        "name": gname,
                        "computePct": round(util, 1),
                        "vramUsedMB": m_used,
                        "vramTotalMB": m_total,
                        "vramFreeMB": m_free,
                        "vramPct": round((m_used / m_total) * 100.0, 1) if m_total > 0 else 0.0,
                    })
            if gpu_items:
                gpu["available"] = True
                gpu["count"] = len(gpu_items)
                gpu["name"] = gpu_items[0]["name"]
                gpu["vramTotalMB"] = total_vram
                gpu["vramUsedMB"] = used_vram
                gpu["vramFreeMB"] = free_vram
                gpu["vramPct"] = round((used_vram / total_vram) * 100.0, 1) if total_vram > 0 else 0.0
                gpu["computePct"] = round(sum_util / len(gpu_items), 1)
                gpu["source"] = "nvidia-smi"
                gpu["gpus"] = gpu_items
    except Exception:
        pass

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

    return gpu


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

    diff_res = _run_git(["diff", "--name-only", f"{local_full}..{remote_full}"])
    changed = [ln.strip() for ln in diff_res.stdout.splitlines() if ln.strip()]

    # Only pull/fast-forward or reset cleanly when no local dirty user edits block update
    pull_res = _run_git(["pull", "--ff-only", "origin", "main"], timeout=25)
    if pull_res.returncode != 0:
        pull_res = _run_git(["reset", "--hard", "origin/main"], timeout=25)

    if pull_res.returncode != 0:
        err = (pull_res.stderr or pull_res.stdout or "git update failed").strip()[:180]
        ACTIVE_UPDATER_INFO["lastError"] = err
        return {"updated": False, "error": err}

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
                print(f"[OAuth] Authorized Redirect URI (Redirect Fallback): {m.group(0)}/api/oauth/callback")
            elif "Registered tunnel connection" in line or "connIndex=" in line:
                print(f"[Tunnel] {line}")

    watcher = threading.Thread(target=_watch_tunnel, daemon=True)
    watcher.start()
    if token and fixed_public_url:
        print(f"[Tunnel] Persistent Cloudflare Tunnel active -> {ACTIVE_TUNNEL_INFO['publicUrl']}")
    elif token:
        print("[Tunnel] Persistent Cloudflare Tunnel active (using domain configured in Cloudflare Zero Trust)")
    return proc


_OAUTH_SESSION_FILE = os.path.join(os.path.expanduser("~"), ".neural_platform_oauth_session.json")
_OAUTH_PENDING_FILE = os.path.join(os.path.expanduser("~"), ".neural_platform_oauth_pending.json")

_OAUTH_STATE = {
    "lock": threading.RLock(),
    "pending_auth": {},
    "pending_results": {},
    "session": None,
    "last_error": "",
    "devices": {},
}


def _save_json_secret_file(path, data):
    try:
        tmp = f"{path}.tmp"
        with open(tmp, "w", encoding="utf-8") as fp:
            json.dump(data, fp)
        os.replace(tmp, path)
        if os.name != "nt":
            os.chmod(path, 0o600)
    except Exception:
        pass


def _load_json_secret_file(path):
    try:
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as fp:
                data = json.load(fp)
            if isinstance(data, dict):
                return data
    except Exception:
        pass
    return None


def _remove_file_quiet(path):
    try:
        if os.path.exists(path):
            os.remove(path)
    except Exception:
        pass


def _post_oauth_form(url, form_dict, timeout=15):
    encoded = urllib.parse.urlencode(form_dict).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=encoded,
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return 200, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        err_txt = err.read().decode("utf-8", errors="replace")
        try:
            err_json = json.loads(err_txt)
        except Exception:
            err_json = {"error": f"http_{err.code}", "error_description": err_txt[:220]}
        return err.code, err_json
    except Exception as exc:
        return 502, {"error": "oauth_network_error", "error_description": str(exc)[:220]}


def _format_oauth_error(err_code, err_desc="", redirect_uri="", flow="web"):
    code = str(err_code or "").strip()
    desc = str(err_desc or "").strip()
    if code == "access_denied":
        return "Error 403 (access_denied): Add your Gmail under Google Cloud Console -> Audience -> Test users."
    if code == "redirect_uri_mismatch":
        return f"Redirect URI mismatch: Copy and add exact URI {redirect_uri} under Authorized redirect URIs in Google Cloud Credentials."
    if code == "invalid_client":
        if flow == "device":
            return "Invalid Client ID/Secret for Device Flow: Create an OAuth Client ID of type 'TVs and Limited Input devices' (or use Web Redirect above with a Web Client ID)."
        return "Invalid Client ID or Client Secret (invalid_client). Check both keys in Google Cloud Credentials."
    if code == "unauthorized_client":
        if flow == "device":
            return "Client ID is not configured as 'TVs and Limited Input devices'. Either create a TVs/Limited Input Client ID for Device Link, or use Web Redirect with your Web Client ID."
        return "OAuth client is not authorized for this grant type. Check Client type in Google Cloud Credentials."
    if code == "invalid_scope":
        return "Requested scope rejected for Device Flow. Use https://www.googleapis.com/auth/drive.file only."
    return desc or code or "OAuth authentication failed"


def _store_oauth_session(client_id, client_secret, token_data):
    expires_in = int(token_data.get("expires_in") or 3500)
    with _OAUTH_STATE["lock"]:
        prev_sess = _OAUTH_STATE.get("session") or _load_json_secret_file(_OAUTH_SESSION_FILE) or {}
        prev_refresh = prev_sess.get("refresh_token", "")
        sess_obj = {
            "client_id": client_id,
            "client_secret": client_secret,
            "access_token": token_data.get("access_token", ""),
            "refresh_token": token_data.get("refresh_token") or prev_refresh,
            "expires_at": time.time() + max(60, expires_in),
            "scope": token_data.get("scope", ""),
        }
        _OAUTH_STATE["session"] = sess_obj
        _OAUTH_STATE["last_error"] = ""
        _save_json_secret_file(_OAUTH_SESSION_FILE, sess_obj)


def _get_or_refresh_session():
    with _OAUTH_STATE["lock"]:
        if not _OAUTH_STATE.get("session"):
            loaded = _load_json_secret_file(_OAUTH_SESSION_FILE)
            if loaded and loaded.get("access_token"):
                _OAUTH_STATE["session"] = loaded
        sess = dict(_OAUTH_STATE["session"]) if _OAUTH_STATE.get("session") else None
    if not sess or not sess.get("access_token"):
        return None
    if time.time() > sess.get("expires_at", 0) - 30:
        if sess.get("refresh_token") and sess.get("client_id") and sess.get("client_secret"):
            status_code, res = _post_oauth_form(
                "https://oauth2.googleapis.com/token",
                {
                    "client_id": sess["client_id"],
                    "client_secret": sess["client_secret"],
                    "grant_type": "refresh_token",
                    "refresh_token": sess["refresh_token"],
                },
            )
            if status_code == 200 and res.get("access_token"):
                _store_oauth_session(sess["client_id"], sess["client_secret"], res)
                with _OAUTH_STATE["lock"]:
                    sess = dict(_OAUTH_STATE["session"])
            else:
                err_msg = _format_oauth_error(res.get("error", "refresh_failed"), res.get("error_description", ""), "", "web")
                with _OAUTH_STATE["lock"]:
                    _OAUTH_STATE["session"] = None
                    _OAUTH_STATE["last_error"] = err_msg
                _remove_file_quiet(_OAUTH_SESSION_FILE)
                return None
        else:
            with _OAUTH_STATE["lock"]:
                _OAUTH_STATE["session"] = None
            _remove_file_quiet(_OAUTH_SESSION_FILE)
            return None
    return {
        "access_token": sess["access_token"],
        "expires_in": max(60, int(sess.get("expires_at", time.time() + 3500) - time.time())),
        "client_id": sess.get("client_id", ""),
        "scope": sess.get("scope", ""),
    }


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

    def _read_json_body(self):
        try:
            length = int(self.headers.get("Content-Length", "0") or "0")
        except ValueError:
            return None, ("invalid_content_length", 400)
        if length <= 0 or length > 32768:
            return None, ("invalid_payload_size", 400)
        try:
            data = json.loads(self.rfile.read(length).decode("utf-8"))
            return data, None
        except Exception:
            return None, ("invalid_json", 400)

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
        if clean_path == "/api/oauth/session/status" or clean_path.endswith("/api/oauth/session/status"):
            query = urllib.parse.urlparse(self.path).query
            qs = urllib.parse.parse_qs(query, keep_blank_values=True)
            req_state = (qs.get("state") or [""])[0].strip()
            if req_state:
                with _OAUTH_STATE["lock"]:
                    res_entry = _OAUTH_STATE["pending_results"].get(req_state)
                    is_pending = req_state in _OAUTH_STATE["pending_auth"]
                if res_entry:
                    if res_entry.get("status") == "error":
                        self._send_json(200, {"ok": False, **res_entry})
                        return
                    if res_entry.get("status") == "ready":
                        sess = _get_or_refresh_session()
                        if sess:
                            self._send_json(200, {"ok": True, "status": "ready", **sess})
                            return
                if is_pending:
                    self._send_json(200, {"ok": True, "status": "pending"})
                    return
            sess = _get_or_refresh_session()
            if sess:
                self._send_json(200, {"ok": True, "status": "ready", **sess})
                return
            with _OAUTH_STATE["lock"]:
                last_err = _OAUTH_STATE.get("last_error", "")
            if last_err:
                self._send_json(200, {"ok": False, "status": "error", "error": "oauth_callback_error", "error_description": last_err})
                return
            self._send_json(200, {"ok": True, "status": "idle"})
            return

        if clean_path == "/api/oauth/callback" or clean_path.endswith("/api/oauth/callback"):
            query = urllib.parse.urlparse(self.path).query
            qs = urllib.parse.parse_qs(query, keep_blank_values=True)
            code = (qs.get("code") or [""])[0]
            state_val = (qs.get("state") or [""])[0]
            err = (qs.get("error") or [""])[0]
            err_desc = (qs.get("error_description") or [""])[0]

            server_exchanged = False
            friendly_err = ""
            pending_cfg = None
            if state_val:
                with _OAUTH_STATE["lock"]:
                    if state_val not in _OAUTH_STATE["pending_auth"]:
                        disk_pending = _load_json_secret_file(_OAUTH_PENDING_FILE)
                        if isinstance(disk_pending, dict):
                            for pk, pv in disk_pending.items():
                                _OAUTH_STATE["pending_auth"].setdefault(pk, pv)
                    pending_cfg = _OAUTH_STATE["pending_auth"].pop(state_val, None)
                    _save_json_secret_file(_OAUTH_PENDING_FILE, _OAUTH_STATE["pending_auth"])

            if err:
                friendly_err = _format_oauth_error(err, err_desc, pending_cfg.get("redirect_uri", "") if pending_cfg else "", "web")
                with _OAUTH_STATE["lock"]:
                    _OAUTH_STATE["last_error"] = friendly_err
                    if state_val:
                        _OAUTH_STATE["pending_results"][state_val] = {"status": "error", "error": err, "error_description": friendly_err}
            elif code and pending_cfg:
                st_code, tok_res = _post_oauth_form(
                    "https://oauth2.googleapis.com/token",
                    {
                        "client_id": pending_cfg["client_id"],
                        "client_secret": pending_cfg["client_secret"],
                        "code": code,
                        "redirect_uri": pending_cfg["redirect_uri"],
                        "grant_type": "authorization_code",
                    },
                )
                granted_scope = str(tok_res.get("scope") or "").lower()
                if st_code == 200 and tok_res.get("access_token") and granted_scope and "drive" not in granted_scope:
                    friendly_err = (
                        "Google Drive permission checkbox was NOT ticked during Google sign-in. "
                        "Click Connect Google Drive (Web) again and tick the Google Drive access checkbox."
                    )
                    with _OAUTH_STATE["lock"]:
                        _OAUTH_STATE["last_error"] = friendly_err
                        _OAUTH_STATE["pending_results"][state_val] = {
                            "status": "error",
                            "error": "insufficient_scope",
                            "error_description": friendly_err,
                        }
                elif st_code == 200 and tok_res.get("access_token"):
                    _store_oauth_session(pending_cfg["client_id"], pending_cfg["client_secret"], tok_res)
                    with _OAUTH_STATE["lock"]:
                        _OAUTH_STATE["pending_results"][state_val] = {"status": "ready"}
                    server_exchanged = True
                else:
                    raw_err = tok_res.get("error", "token_exchange_failed")
                    friendly_err = _format_oauth_error(raw_err, tok_res.get("error_description", ""), pending_cfg["redirect_uri"], "web")
                    with _OAUTH_STATE["lock"]:
                        _OAUTH_STATE["last_error"] = friendly_err
                        _OAUTH_STATE["pending_results"][state_val] = {"status": "error", "error": raw_err, "error_description": friendly_err}
            elif code and not pending_cfg:
                friendly_err = (
                    "OAuth callback arrived, but its pending login session expired or server restarted mid-login. "
                    "Please click Connect Google Drive (Web) again."
                )
                with _OAUTH_STATE["lock"]:
                    _OAUTH_STATE["last_error"] = friendly_err
                    if state_val:
                        _OAUTH_STATE["pending_results"][state_val] = {
                            "status": "error",
                            "error": "session_expired",
                            "error_description": friendly_err,
                        }

            cb_data = {
                "type": "nn_oauth_callback",
                "code": code,
                "state": state_val,
                "error": err,
                "error_description": friendly_err or err_desc,
                "serverExchanged": server_exchanged,
            }
            safe_json = json.dumps(cb_data).replace("<", "\\u003c")
            if err or friendly_err:
                status_msg = f"Authorization Error: {html_lib.escape(friendly_err or err)}"
            elif server_exchanged:
                status_msg = "Google Drive Connected! Opening workspace..."
            else:
                status_msg = "Completing Google Drive authorization..."
            page = (
                "<!DOCTYPE html><html><head><meta charset='utf-8'><title>Google Drive Connection</title></head>"
                "<body style='background:#050507;color:#f5f5f7;font-family:system-ui,sans-serif;padding:32px;max-width:560px;margin:0 auto'>"
                f"<h3 id='cb-status'>{status_msg}</h3>"
                "<p style='color:#aeaeb2'>Returning to AI Training Platform... <a href='/' style='color:#58a6ff'>Click here if not redirected</a>.</p>"
                "<script>(function(){"
                f"var d={safe_json};"
                "var hashStr=window.location.hash?window.location.hash.slice(1):'';"
                "if(hashStr){try{history.replaceState(null,'',window.location.pathname+window.location.search);}catch(_){}"
                "var hp=new URLSearchParams(hashStr);"
                "if(hp.get('access_token'))d.access_token=hp.get('access_token');"
                "if(hp.get('expires_in'))d.expires_in=hp.get('expires_in');"
                "if(hp.get('scope'))d.scope=hp.get('scope');"
                "if(hp.get('state')&&!d.state)d.state=hp.get('state');"
                "if(hp.get('error'))d.error=hp.get('error');"
                "if(hp.get('error_description'))d.error_description=hp.get('error_description');}"
                "var baseRoot=window.location.pathname.replace(/\\/api\\/oauth\\/callback\\/?$/,'/')||'/';"
                "function finishNav(){"
                "try{if(window.opener&&!window.opener.closed){window.opener.postMessage(d,window.location.origin);"
                "setTimeout(function(){window.close();},350);return;}}catch(_){}"
                "window.location.replace(baseRoot+'?oauth_connected=1');}"
                "if(d.access_token){"
                "var sc=(d.scope||'').toLowerCase();"
                "var payload={access_token:d.access_token,expires_in:d.expires_in||3500,scope:d.scope||'',state:d.state||''};"
                "if(sc&&sc.indexOf('drive')===-1){payload={error:'insufficient_scope',error_description:'Google Drive permission checkbox was NOT ticked during sign-in.',state:d.state||''};d.error='insufficient_scope';d.error_description=payload.error_description;}"
                "fetch(baseRoot+'api/oauth/session/token',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)})"
                ".catch(function(){}).then(function(){"
                "var el=document.getElementById('cb-status');"
                "if(d.error){if(el)el.textContent='Authorization Error: '+(d.error_description||d.error);}else{if(el)el.textContent='Google Drive Connected! Opening workspace...';}"
                "finishNav();});return;}"
                "if(d.error){var el=document.getElementById('cb-status');if(el)el.textContent='Authorization Error: '+(d.error_description||d.error);"
                "fetch(baseRoot+'api/oauth/session/token',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({error:d.error,error_description:d.error_description||'',state:d.state||''})}).catch(function(){}).then(finishNav);return;}"
                "if(d.serverExchanged||d.code){finishNav();return;}"
                "var el=document.getElementById('cb-status');if(el)el.textContent='No authorization token found. Please return and try Connect with Google again.';"
                "})();</script></body></html>"
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(page)))
            self.end_headers()
            self.wfile.write(page)
            return
        return super().do_GET()

    def do_POST(self):
        clean_path = self.path.split("?", 1)[0]

        if clean_path == "/api/oauth/session/clear" or clean_path.endswith("/api/oauth/session/clear"):
            with _OAUTH_STATE["lock"]:
                _OAUTH_STATE["session"] = None
                _OAUTH_STATE["last_error"] = ""
                _OAUTH_STATE["pending_auth"].clear()
                _OAUTH_STATE["pending_results"].clear()
                _OAUTH_STATE["devices"].clear()
            _remove_file_quiet(_OAUTH_SESSION_FILE)
            _remove_file_quiet(_OAUTH_PENDING_FILE)
            self._send_json(200, {"ok": True})
            return

        req_body, err_info = self._read_json_body()
        if err_info:
            self._send_json(err_info[1], {"ok": False, "error": err_info[0]})
            return

        client_id = str(req_body.get("clientId") or req_body.get("client_id") or "").strip()
        client_secret = str(req_body.get("clientSecret") or req_body.get("client_secret") or "").strip()

        if clean_path == "/api/oauth/session/token" or clean_path.endswith("/api/oauth/session/token"):
            tok = str(req_body.get("access_token") or req_body.get("accessToken") or "").strip()
            exp = int(req_body.get("expires_in") or req_body.get("expiresIn") or 3500)
            scope_val = str(req_body.get("scope") or "").strip()
            state_val = str(req_body.get("state") or "").strip()
            err_val = str(req_body.get("error") or "").strip()
            err_desc = str(req_body.get("error_description") or req_body.get("errorDescription") or "").strip()
            if err_val:
                friendly = _format_oauth_error(err_val, err_desc, "", "web")
                with _OAUTH_STATE["lock"]:
                    _OAUTH_STATE["last_error"] = friendly
                    if state_val:
                        _OAUTH_STATE["pending_results"][state_val] = {
                            "status": "error",
                            "error": err_val,
                            "error_description": friendly,
                        }
                self._send_json(200, {"ok": False, "status": "error", "error": err_val, "error_description": friendly})
                return
            if not tok:
                self._send_json(400, {"ok": False, "error": "missing_token", "error_description": "Missing Google access token."})
                return
            if scope_val and "drive" not in scope_val.lower():
                friendly = (
                    "Google Drive permission checkbox was NOT ticked during Google sign-in. "
                    "Click Connect with Google again and check the Drive access permission box."
                )
                with _OAUTH_STATE["lock"]:
                    _OAUTH_STATE["last_error"] = friendly
                    if state_val:
                        _OAUTH_STATE["pending_results"][state_val] = {
                            "status": "error",
                            "error": "insufficient_scope",
                            "error_description": friendly,
                        }
                self._send_json(400, {"ok": False, "status": "error", "error": "insufficient_scope", "error_description": friendly})
                return
            pending_cid = client_id
            if not pending_cid and state_val:
                with _OAUTH_STATE["lock"]:
                    pending_cfg = _OAUTH_STATE["pending_auth"].pop(state_val, None)
                    if pending_cfg:
                        pending_cid = pending_cfg.get("client_id", "")
                        _save_json_secret_file(_OAUTH_PENDING_FILE, _OAUTH_STATE["pending_auth"])
            _store_oauth_session(pending_cid, "", {"access_token": tok, "expires_in": exp, "scope": scope_val})
            if state_val:
                with _OAUTH_STATE["lock"]:
                    _OAUTH_STATE["pending_results"][state_val] = {"status": "ready"}
            self._send_json(200, {"ok": True, "status": "ready"})
            return

        if clean_path == "/api/oauth/session/start" or clean_path.endswith("/api/oauth/session/start"):
            redirect_uri = str(req_body.get("redirectUri") or req_body.get("redirect_uri") or "").strip()
            state_val = str(req_body.get("state") or "").strip()
            scope = str(req_body.get("scope") or "https://www.googleapis.com/auth/drive.file").strip()
            if not client_id:
                self._send_json(400, {"ok": False, "error": "missing_client_id", "error_description": "Google OAuth Client ID is required."})
                return
            if not state_val:
                state_val = f"st_{int(time.time()*1000)}"
            now = time.time()
            with _OAUTH_STATE["lock"]:
                for k in list(_OAUTH_STATE["pending_auth"].keys()):
                    if now - _OAUTH_STATE["pending_auth"][k].get("created_at", 0) > 900:
                        _OAUTH_STATE["pending_auth"].pop(k, None)
                _OAUTH_STATE["pending_auth"][state_val] = {
                    "client_id": client_id,
                    "client_secret": client_secret,
                    "redirect_uri": redirect_uri,
                    "scope": scope,
                    "created_at": now,
                }
                _OAUTH_STATE["pending_results"].pop(state_val, None)
                _OAUTH_STATE["last_error"] = ""
                _save_json_secret_file(_OAUTH_PENDING_FILE, _OAUTH_STATE["pending_auth"])
            if client_secret:
                params = urllib.parse.urlencode({
                    "client_id": client_id,
                    "redirect_uri": redirect_uri,
                    "response_type": "code",
                    "scope": scope,
                    "access_type": "offline",
                    "prompt": "consent",
                    "include_granted_scopes": "true",
                    "state": state_val,
                })
            else:
                params = urllib.parse.urlencode({
                    "client_id": client_id,
                    "redirect_uri": redirect_uri,
                    "response_type": "token",
                    "scope": scope,
                    "prompt": "consent",
                    "include_granted_scopes": "true",
                    "state": state_val,
                })
            self._send_json(200, {
                "ok": True,
                "state": state_val,
                "flow": "code" if client_secret else "token",
                "authUrl": f"https://accounts.google.com/o/oauth2/v2/auth?{params}",
            })
            return

        if clean_path == "/api/oauth/device/start" or clean_path.endswith("/api/oauth/device/start"):
            if not client_id or not client_secret:
                self._send_json(400, {"ok": False, "error": "missing_credentials", "error_description": "Both Client ID and Client Secret are required."})
                return
            st_code, res = _post_oauth_form(
                "https://oauth2.googleapis.com/device/code",
                {
                    "client_id": client_id,
                    "scope": "https://www.googleapis.com/auth/drive.file",
                },
            )
            if st_code != 200 or not res.get("device_code"):
                raw_err = res.get("error", "device_start_failed")
                msg = _format_oauth_error(raw_err, res.get("error_description", ""), "", "device")
                self._send_json(400, {"ok": False, "error": raw_err, "error_description": msg})
                return
            dev_code = res["device_code"]
            with _OAUTH_STATE["lock"]:
                _OAUTH_STATE["devices"][dev_code] = {
                    "client_id": client_id,
                    "client_secret": client_secret,
                }
            self._send_json(200, {
                "ok": True,
                "device_code": dev_code,
                "user_code": res.get("user_code", ""),
                "verification_url": res.get("verification_url") or "https://www.google.com/device",
                "expires_in": int(res.get("expires_in") or 1800),
                "interval": max(5, int(res.get("interval") or 5)),
            })
            return

        if clean_path == "/api/oauth/device/poll" or clean_path.endswith("/api/oauth/device/poll"):
            dev_code = str(req_body.get("deviceCode") or req_body.get("device_code") or "").strip()
            with _OAUTH_STATE["lock"]:
                dev_cfg = _OAUTH_STATE["devices"].get(dev_code)
            cid = client_id or (dev_cfg.get("client_id") if dev_cfg else "")
            csec = client_secret or (dev_cfg.get("client_secret") if dev_cfg else "")
            if not dev_code or not cid or not csec:
                self._send_json(400, {"ok": False, "status": "error", "error_description": "Device flow session missing."})
                return
            st_code, res = _post_oauth_form(
                "https://oauth2.googleapis.com/token",
                {
                    "client_id": cid,
                    "client_secret": csec,
                    "device_code": dev_code,
                    "grant_type": "urn:ietf:params:oauth:grant-type:device_code",
                },
            )
            if st_code == 200 and res.get("access_token"):
                with _OAUTH_STATE["lock"]:
                    _OAUTH_STATE["devices"].pop(dev_code, None)
                _store_oauth_session(cid, csec, res)
                self._send_json(200, {
                    "ok": True,
                    "status": "ready",
                    "access_token": res["access_token"],
                    "expires_in": int(res.get("expires_in") or 3500),
                })
                return
            err_code = str(res.get("error") or "")
            if err_code in ("authorization_pending", "slow_down"):
                self._send_json(200, {"ok": True, "status": "pending", "slowDown": err_code == "slow_down"})
                return
            with _OAUTH_STATE["lock"]:
                _OAUTH_STATE["devices"].pop(dev_code, None)
            msg = _format_oauth_error(err_code, res.get("error_description", ""), "", "device")
            self._send_json(200, {"ok": False, "status": "error", "error": err_code, "error_description": msg})
            return

        if clean_path != "/api/oauth/token" and not clean_path.endswith("/api/oauth/token"):
            self._send_json(404, {"ok": False, "error": "not_found"})
            return

        refresh_token = str(req_body.get("refreshToken") or req_body.get("refresh_token") or "").strip()
        code = str(req_body.get("code") or "").strip()
        redirect_uri = str(req_body.get("redirectUri") or req_body.get("redirect_uri") or "").strip()

        if not client_id or not client_secret:
            self._send_json(400, {"ok": False, "error": "missing_credentials", "error_description": "Both Client ID and Client Secret are required."})
            return

        form = {"client_id": client_id, "client_secret": client_secret}
        if refresh_token:
            form["grant_type"] = "refresh_token"
            form["refresh_token"] = refresh_token
        elif code and redirect_uri:
            form["grant_type"] = "authorization_code"
            form["code"] = code
            form["redirect_uri"] = redirect_uri
        else:
            self._send_json(400, {"ok": False, "error": "missing_grant", "error_description": "Provide authorization code + redirectUri."})
            return

        st_code, data = _post_oauth_form("https://oauth2.googleapis.com/token", form)
        if st_code == 200 and data.get("access_token"):
            _store_oauth_session(client_id, client_secret, data)
            self._send_json(200, {"ok": True, **data})
            return
        raw_err = data.get("error", "token_exchange_failed")
        self._send_json(400, {"ok": False, **data, "error_description": _format_oauth_error(raw_err, data.get("error_description", ""), redirect_uri, "web")})

    def log_message(self, format, *args):
        # Quiet clean request logging unless needed
        pass


class ThreadedHTTPServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
    allow_reuse_address = True
    daemon_threads = True
    request_queue_size = 128

    def handle_error(self, request, client_address):
        # Ignore benign client disconnects/aborted worker fetches cleanly
        pass


def start_background(host="0.0.0.0", port=8765):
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
