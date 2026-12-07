# AI Training Platform (Neural Networks · Token Chatbot · Image Recognition & Compression)

Client-first AI training, visualization, and personal **Google Drive** workspace designed to run anywhere: **Kaggle Notebooks**, **Google Colab**, **GitHub Pages**, or **local desktop** via a single `git clone`.

## Features
- **All-in-One Model Suite**:
  - **Text / Q&A Neural Network** & **Numeric / Data MLP** (8/16/32/64-bit weights, epoch chart, auto-adjust segments)
  - **Image Recognition** (pixel grid spatial classifier)
  - **Image Compression Autoencoder** (tight bottleneck compression + reconstructed grid & PSNR / compression ratio metrics)
  - **Token-Based Next-Word Chatbot** (Progressive `1→5`-gram cycles, penalty/reward correction, live Me vs. Background chat)
- **Cloud / Kaggle Hardware Environment Scanner**:
  - Scans CPU cores, GPU / CUDA VRAM (via `nvidia-smi` / `torch.cuda` / WebGPU & WebGL fallback), and disk/Drive storage.
  - Strictly partitions CPU lanes into **2 Dedicated Animation Cores** (`OffscreenCanvas` 60fps HiDPI), **Offload & Drive Sync Cores**, and **Remaining Training Workers**.
- **Personal Cloud Storage via Client ID & Client Secret (OAuth 2.0 Key Exchange)**:
  - Enter **only** your Google Cloud **Client ID** and **Client Secret** (`Verify` + live ping check `logs/ping_health.json` + **Available Storage Dashboard**). Supports both **Web Client Redirect OAuth** (with server-side callback exchange) and **Device Code OAuth** (zero Redirect URI required for Kaggle dynamic tunnel URLs), persisting the server-side refresh session automatically.
  - Runs everything cleanly **locally** for maximum training speed and flushes batched updates, checkpoints, and status logs into `NeuralPlatform_DB/` **every 10 minutes**.

---

## Quick Start on Kaggle Notebook (Free Cloud)

Run this single self-healing cell in a Kaggle Notebook (with **Internet = ON** in Kaggle Settings) to clone the repository, check for `server.py`, continuously auto-update from GitHub **every 10 minutes** (restarting `server.py` automatically if updated and repairing the tunnel if needed), scan CPU/GPU/VRAM/storage, and output your live clickable HTTPS URL:

```python
import os, re, shutil, socket, subprocess, sys, threading, time, urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
from IPython.display import HTML, display

REPO_URL = "https://github.com/ritheshsriram167-cmyk/AI-training-platform.git"
BRANCH = "main"
WORKDIR = "/kaggle/working/ai-platform" if os.path.exists("/kaggle/working") else "./ai-platform"
UPDATE_INTERVAL_SEC = 600  # 10 minutes

# 0. Clean up any server, tunnel, waiter, or supervisor from a previous cell run (prevents Errno 98)
prev_cleanup = globals().get("_AI_PLATFORM_CLEANUP")
if callable(prev_cleanup):
    try:
        prev_cleanup()
    except Exception:
        pass

for pattern in ("server.py", "cloudflared"):
    try:
        subprocess.run(["pkill", "-f", pattern], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception:
        pass
time.sleep(0.5)

def _pick_open_port(preferred=8765, max_tries=35):
    for p in range(preferred, preferred + max_tries):
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        if os.name != "nt":
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind(("0.0.0.0", p))
            return p
        except OSError:
            continue
        finally:
            try:
                s.close()
            except Exception:
                pass
    raise RuntimeError(f"No open TCP port found in range {preferred}-{preferred + max_tries - 1}")

PORT = _pick_open_port(8765)

# 1. Clone or sync repository cleanly without crashing on empty/README-only remote
if os.path.exists(os.path.join(WORKDIR, ".git")):
    subprocess.run(["git", "-C", WORKDIR, "fetch", "origin"], check=False)
    subprocess.run(["git", "-C", WORKDIR, "reset", "--hard", f"origin/{BRANCH}"], check=False)
else:
    if os.path.exists(WORKDIR):
        shutil.rmtree(WORKDIR)
    subprocess.run(["git", "clone", REPO_URL, WORKDIR], check=True)

os.chdir(WORKDIR)

# 2. Download cloudflared binary for HTTPS tunnel over localhost:{PORT}
cf_bin = os.path.join(WORKDIR, "cloudflared")
if not os.path.exists(cf_bin):
    urllib.request.urlretrieve(
        "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64",
        cf_bin,
    )
    os.chmod(cf_bin, 0o755)

class _ReusableWaitServer(HTTPServer):
    allow_reuse_address = True

def _ensure_fallback_waiter():
    """Temporary fallback page on PORT if GitHub hasn't received the full repo push yet."""
    class _WaitHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            files = ", ".join(sorted(os.listdir(WORKDIR)))
            html = (
                f"<html><body style='background:#050507;color:#f5f5f7;font-family:sans-serif;padding:32px'>"
                f"<h2>Waiting for Repository Files on GitHub</h2>"
                f"<p>Currently in <code>{REPO_URL}</code>: <code>{files}</code></p>"
                f"<p>Click <b>Push origin</b> in <b>GitHub Desktop</b> on your laptop. Kaggle checks every 30s and boots automatically every 10 minutes once pushed.</p>"
                f"</body></html>"
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.end_headers()
            self.wfile.write(html)
        def log_message(self, *args):
            pass
    srv = _ReusableWaitServer(("0.0.0.0", PORT), _WaitHandler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv

# 3. Start either full server.py (with hardware scan & 10-min updater) or temporary waiting page
stop_event = threading.Event()
server_state = {"proc": None, "wait_srv": None, "tunnel": None}

def _stop_waiter():
    srv = server_state.get("wait_srv")
    if srv:
        try:
            srv.shutdown()
            srv.server_close()
        except Exception:
            pass
        server_state["wait_srv"] = None
        time.sleep(0.3)

def _cleanup_all():
    stop_event.set()
    _stop_waiter()
    for key in ("proc", "tunnel"):
        p = server_state.get(key)
        if p and p.poll() is None:
            try:
                p.terminate()
                p.wait(timeout=3)
            except Exception:
                try:
                    p.kill()
                except Exception:
                    pass
        server_state[key] = None

globals()["_AI_PLATFORM_CLEANUP"] = _cleanup_all

def _start_platform_server():
    if os.path.exists(os.path.join(WORKDIR, "server.py")):
        _stop_waiter()
        subprocess.run([sys.executable, "server.py", "--scan-only"], check=False)
        server_state["proc"] = subprocess.Popen(
            [sys.executable, "server.py", "--host", "0.0.0.0", "--port", str(PORT), "--auto-update", str(UPDATE_INTERVAL_SEC)]
        )
        return True
    else:
        print(f"[Notice] server.py not yet pushed to {REPO_URL} (found: {os.listdir(WORKDIR)}).")
        print("[Notice] Click 'Push origin' in GitHub Desktop — background supervisor is watching for updates!")
        if not server_state["wait_srv"]:
            server_state["wait_srv"] = _ensure_fallback_waiter()
        return False

_start_platform_server()
time.sleep(1.5)

# 4. Launch Cloudflare Tunnel onto localhost:{PORT} (keeps tunnel running even across server.py restarts)
tunnel = subprocess.Popen(
    [cf_bin, "tunnel", "--no-autoupdate", "--url", f"http://localhost:{PORT}"],
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
    bufsize=1,
)
server_state["tunnel"] = tunnel
url_box = {"url": None}
ready_ev = threading.Event()

def _drain_tunnel():
    for line in tunnel.stdout:
        m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", line)
        if m and not url_box["url"]:
            url_box["url"] = m.group(0)
            ready_ev.set()

threading.Thread(target=_drain_tunnel, daemon=True).start()
ready_ev.wait(timeout=30)

# 5. Background 10-minute GitHub Auto-Updater & Self-Healing Supervisor (checks every 30s until server.py exists, then every 10 minutes)
def _supervisor_loop():
    while not stop_event.is_set():
        wait_sec = UPDATE_INTERVAL_SEC if os.path.exists(os.path.join(WORKDIR, "server.py")) else 30
        if stop_event.wait(timeout=wait_sec):
            break
        try:
            subprocess.run(["git", "-C", WORKDIR, "fetch", "origin", "--quiet"], check=False)
            cur = subprocess.check_output(["git", "-C", WORKDIR, "rev-parse", "HEAD"], text=True).strip()
            rem = subprocess.check_output(["git", "-C", WORKDIR, "rev-parse", f"origin/{BRANCH}"], text=True).strip()
            proc = server_state["proc"]
            needs_boot = (proc is None and os.path.exists(os.path.join(WORKDIR, "server.py"))) or (proc is not None and proc.poll() is not None)
            if cur != rem:
                changed = subprocess.check_output(["git", "-C", WORKDIR, "diff", "--name-only", f"{cur}..{rem}"], text=True).splitlines()
                subprocess.run(["git", "-C", WORKDIR, "reset", "--hard", f"origin/{BRANCH}"], check=False)
                print(f"[GitHub Sync] Updated {cur[:7]} -> {rem[:7]} ({len(changed)} files)")
                if proc is None or "server.py" in changed or proc.poll() is not None:
                    if proc and proc.poll() is None:
                        proc.terminate()
                        proc.wait(timeout=5)
                    _start_platform_server()
            elif needs_boot:
                _start_platform_server()
        except Exception as exc:
            print("[Supervisor] Recovering check:", exc)

threading.Thread(target=_supervisor_loop, daemon=True).start()

if url_box["url"]:
    u = url_box["url"]
    print(f"Platform Live URL (port {PORT}):", u)
    print("Authorized JavaScript origin (no trailing /):", u)
    display(HTML(f'<h3>AI Training Platform Live: <a href="{u}" target="_blank">{u}</a></h3>'))
else:
    print(f"Tunnel pending — check Kaggle Settings -> Internet ON. Local server: http://localhost:{PORT}")
```

---

## One-Command Local-First + Cloudflare Tunnel (`localhost:8765` -> Tunnel)

Every environment (Laptop OR Kaggle) binds **first** on `http://localhost:8765`, and `server.py --tunnel` punches Cloudflare directly to that same local server:

- **Quick Tunnel (zero account, random HTTPS URL per run)**:
  ```bash
  python server.py --port 8765 --tunnel
  ```
- **Persistent Fixed Cloudflare URL (recommended — same URL every restart on Laptop & Kaggle)**:
  1. In Cloudflare Zero Trust → Tunnels, create a Named Tunnel pointing `http://localhost:8765` to your chosen hostname (e.g. `https://ai.yourdomain.com`) and copy the tunnel token.
  2. Run anywhere:
     ```bash
     python server.py --port 8765 --tunnel --tunnel-token YOUR_CLOUDFLARE_TOKEN
     ```
- **Alternative Zero-Domain Fixed HTTPS Origin**: Enable **GitHub Pages** on `https://ritheshsriram167-cmyk.github.io/AI-training-platform/` (permanent free HTTPS URL) so your Google OAuth origin never changes!

---

## Google Cloud OAuth Setup (Free $0 · Client ID & Client Secret Only)

1. Open [Google Auth Platform / Audience](https://console.cloud.google.com/auth/audience) (or [OAuth Consent](https://console.cloud.google.com/apis/consent)) → select **External** → fill App Name & Email → under **Test users**, add your Gmail address *(if you skip this, Google blocks sign-in with `Error 403: access_denied`)*.
2. Enable **Google Drive API**: [drive.googleapis.com](https://console.cloud.google.com/apis/library/drive.googleapis.com).
3. Choose either connection method in [Credentials → Create Credentials → OAuth client ID](https://console.cloud.google.com/apis/credentials) using **ONLY Client ID + Client Secret**:
   - **Option A — Web Application (Desktop or Fixed/Current Kaggle URL)**:
     - Application type: **Web application**
     - Under **Authorized redirect URIs**, add `http://localhost:8765/api/oauth/callback` (desktop) or copy `<YOUR_CURRENT_HTTPS_ORIGIN>/api/oauth/callback` shown in the login modal when running on Kaggle Cloudflare Tunnel.
     - Click **Connect with Client ID & Secret**.
   - **Option B — Device Code (Recommended on Kaggle — Zero Redirect URI Needed)**:
     - Application type: **TVs and Limited Input devices** *(works with `drive.file` without updating changing `trycloudflare.com` URLs)*.
     - Paste **Client ID** & **Client Secret** and click **Device Code (No URL Needed)** → open `https://www.google.com/device` and enter the shown 8-character code.
4. On Google's `"Google hasn't verified this app"` warning screen (normal for personal Testing apps), click **Advanced → Go to <App Name> (unsafe) → Continue** and grant Drive access. After connecting once, the server saves your refresh token automatically (`~/.neural_platform_oauth_session.json`) for zero-popup reloads.

---

## Local Run

```bash
python server.py --port 8765
```

Open `http://localhost:8765`, enter **only** your **Client ID** and **Client Secret** (or click **Run Locally Only**), and start training.
