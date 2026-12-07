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


def detect_gpu_info():
    gpu = {
        "available": False,
        "count": 0,
        "name": "None detected (Browser WebGL/WebGPU fallback)",
        "vramTotalMB": 0,
        "vramFreeMB": 0,
        "gpuCores": 0,
        "smCount": 0,
        "source": "none",
    }

    # 1. Try nvidia-smi first (Kaggle / Colab / CUDA Linux / Windows)
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.free",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            lines = [ln.strip() for ln in proc.stdout.strip().splitlines() if ln.strip()]
            first_parts = [p.strip() for p in lines[0].split(",")]
            total_vram = 0
            free_vram = 0
            for ln in lines:
                parts = [p.strip() for p in ln.split(",")]
                if len(parts) >= 3:
                    try:
                        total_vram += int(float(parts[1]))
                        free_vram += int(float(parts[2]))
                    except ValueError:
                        pass
            gpu["available"] = True
            gpu["count"] = len(lines)
            gpu["name"] = first_parts[0] if first_parts else "NVIDIA CUDA GPU"
            gpu["vramTotalMB"] = total_vram
            gpu["vramFreeMB"] = free_vram
            gpu["source"] = "nvidia-smi"
    except Exception:
        pass

    # 2. Enrich CUDA SM / core estimate if PyTorch is installed in runtime (e.g. Kaggle/Colab)
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            sm_count = int(getattr(props, "multi_processor_count", 0) or 0)
            major = int(getattr(props, "major", 7) or 7)
            # Standard cores per SM: Volta/Turing(7.x)=64, Ampere(8.0)=64, Ampere(8.6+/8.9)=128, Hopper(9.0)=128
            cores_per_sm = 128 if (major >= 9 or (major == 8 and getattr(props, "minor", 0) >= 6)) else 64
            gpu["available"] = True
            gpu["count"] = max(gpu["count"], int(torch.cuda.device_count()))
            if gpu["source"] == "none":
                gpu["name"] = str(torch.cuda.get_device_name(0))
                gpu["vramTotalMB"] = round(props.total_memory / (1024 * 1024))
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
            "memoryTotalMB": mem_total_mb,
            "memoryFreeMB": mem_free_mb,
        },
        "gpu": detect_gpu_info(),
        "storage": storage,
        "allocation": compute_core_split(total_cores),
        "tunnel": dict(ACTIVE_TUNNEL_INFO),
        "updater": dict(ACTIVE_UPDATER_INFO),
    }


def _run_git(args, timeout=15):
    return subprocess.run(
        ["git", "-C", APP_DIR, *args],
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
                print(f"[OAuth] Add origin cleanly (no trailing slash): {m.group(0)}")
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
        if clean_path == "/api/oauth/callback" or clean_path.endswith("/api/oauth/callback"):
            query = urllib.parse.urlparse(self.path).query
            qs = urllib.parse.parse_qs(query, keep_blank_values=True)
            cb_data = {
                "type": "nn_oauth_callback",
                "code": (qs.get("code") or [""])[0],
                "state": (qs.get("state") or [""])[0],
                "error": (qs.get("error") or [""])[0],
                "error_description": (qs.get("error_description") or [""])[0],
            }
            safe_json = json.dumps(cb_data).replace("<", "\\u003c")
            status_msg = (
                f"Authorization failed: {html_lib.escape(cb_data['error'])}"
                if cb_data["error"]
                else ("Authorization code received cleanly — connecting..." if cb_data["code"] else "No authorization code found.")
            )
            page = (
                "<!DOCTYPE html><html><head><meta charset='utf-8'><title>OAuth Callback</title></head>"
                "<body style='background:#050507;color:#f5f5f7;font-family:system-ui,sans-serif;padding:28px'>"
                f"<h3>{status_msg}</h3><p id='msg'>You can close this tab if it does not close automatically.</p>"
                f"<script>(function(){{var d={safe_json};if(window.opener&&!window.opener.closed){{"
                "window.opener.postMessage(d,window.location.origin);setTimeout(function(){window.close();},250);"
                "}else if(d.code){var p=document.createElement('p');p.textContent='Auth Code: '+d.code;document.body.appendChild(p);}"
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
        if clean_path != "/api/oauth/token" and not clean_path.endswith("/api/oauth/token"):
            self._send_json(404, {"ok": False, "error": "not_found"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0") or "0")
        except ValueError:
            self._send_json(400, {"ok": False, "error": "invalid_content_length"})
            return
        if length <= 0 or length > 32768:
            self._send_json(400, {"ok": False, "error": "invalid_payload_size"})
            return
        raw = self.rfile.read(length)
        try:
            req_body = json.loads(raw.decode("utf-8"))
        except Exception:
            self._send_json(400, {"ok": False, "error": "invalid_json"})
            return

        client_id = str(req_body.get("clientId") or req_body.get("client_id") or "").strip()
        client_secret = str(req_body.get("clientSecret") or req_body.get("client_secret") or "").strip()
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
            self._send_json(400, {"ok": False, "error": "missing_grant", "error_description": "Provide refreshToken or authorization code + redirectUri."})
            return

        encoded = urllib.parse.urlencode(form).encode("utf-8")
        token_req = urllib.request.Request(
            "https://oauth2.googleapis.com/token",
            data=encoded,
            headers={"Content-Type": "application/x-www-form-urlencoded"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(token_req, timeout=15) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            self._send_json(200, {"ok": True, **data})
        except urllib.error.HTTPError as err:
            err_txt = err.read().decode("utf-8", errors="replace")
            try:
                err_json = json.loads(err_txt)
            except Exception:
                err_json = {"error": f"http_{err.code}", "error_description": err_txt[:220]}
            self._send_json(400, {"ok": False, **err_json})
        except Exception as exc:
            self._send_json(502, {"ok": False, "error": "token_exchange_failed", "error_description": str(exc)[:220]})

    def log_message(self, format, *args):
        # Quiet clean request logging unless needed
        pass


class ThreadedHTTPServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
    allow_reuse_address = True
    daemon_threads = True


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
