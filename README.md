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
- **Personal Cloud Storage via Client ID (Zero Custom Backend)**:
  - Enter your Client ID cleanly via **Connect with ID** (`Verify ID` + live ping check `logs/ping_health.json` + **Available Storage Dashboard**).
  - Runs everything cleanly **locally** for maximum training speed and flushes batched updates, checkpoints, and status logs into `NeuralPlatform_DB/` **every 10 minutes**.

---

## Quick Start on Kaggle Notebook (Free Cloud)

Run this single self-healing cell in a Kaggle Notebook (with **Internet = ON** in Kaggle Settings) to clone the repository, check for `server.py`, continuously auto-update from GitHub **every 10 minutes** (restarting `server.py` automatically if updated and repairing the tunnel if needed), scan CPU/GPU/VRAM/storage, and output your live clickable HTTPS URL:

```python
import os, re, shutil, subprocess, sys, threading, time, urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
from IPython.display import HTML, display

REPO_URL = "https://github.com/ritheshsriram167-cmyk/AI-training-platform.git"
BRANCH = "main"
WORKDIR = "/kaggle/working/ai-platform" if os.path.exists("/kaggle/working") else "./ai-platform"
PORT = 8765
UPDATE_INTERVAL_SEC = 600  # 10 minutes

# 1. Clone or sync repository cleanly without crashing on empty/README-only remote
if os.path.exists(os.path.join(WORKDIR, ".git")):
    subprocess.run(["git", "-C", WORKDIR, "fetch", "origin"], check=False)
    subprocess.run(["git", "-C", WORKDIR, "reset", "--hard", f"origin/{BRANCH}"], check=False)
else:
    if os.path.exists(WORKDIR):
        shutil.rmtree(WORKDIR)
    subprocess.run(["git", "clone", REPO_URL, WORKDIR], check=True)

os.chdir(WORKDIR)

# 2. Download cloudflared binary for HTTPS tunnel over localhost:8765
cf_bin = os.path.join(WORKDIR, "cloudflared")
if not os.path.exists(cf_bin):
    urllib.request.urlretrieve(
        "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64",
        cf_bin,
    )
    os.chmod(cf_bin, 0o755)

def _ensure_fallback_waiter():
    """Temporary fallback page on port 8765 if GitHub hasn't received the full repo push yet."""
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
    srv = HTTPServer(("0.0.0.0", PORT), _WaitHandler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv

# 3. Start either full server.py (with hardware scan & 10-min updater) or temporary waiting page
server_state = {"proc": None, "wait_srv": None}

def _start_platform_server():
    if os.path.exists(os.path.join(WORKDIR, "server.py")):
        if server_state["wait_srv"]:
            try:
                server_state["wait_srv"].shutdown()
            except Exception:
                pass
            server_state["wait_srv"] = None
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

# 4. Launch Cloudflare Tunnel onto localhost:8765 (keeps tunnel running even across server.py restarts)
tunnel = subprocess.Popen(
    [cf_bin, "tunnel", "--no-autoupdate", "--url", f"http://localhost:{PORT}"],
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
    bufsize=1,
)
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
    while True:
        wait_sec = UPDATE_INTERVAL_SEC if os.path.exists(os.path.join(WORKDIR, "server.py")) else 30
        time.sleep(wait_sec)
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
    print("Platform Live URL:", u)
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

## Google Cloud OAuth Setup (Free $0 · Required Once for Google Drive Storage)

1. Open [Google Auth Platform / Consent](https://console.cloud.google.com/apis/consent) → select **External** → fill App Name & Email → add your Gmail under **Test users** *(complete this BEFORE creating the Client ID so creation succeeds!)*.
2. Enable **Google Drive API**: [drive.googleapis.com](https://console.cloud.google.com/apis/library/drive.googleapis.com).
3. Go to **Credentials → Create Credentials → OAuth client ID** → **Web application**: [apis/credentials](https://console.cloud.google.com/apis/credentials).
4. Add your browser URLs to **Authorized JavaScript origins** (leave **Authorized redirect URIs** EMPTY!):
   - `http://localhost:8765` *(exact, NO trailing slash `/`)*
   - Plus your fixed Cloudflare / GitHub Pages HTTPS origin once deployed.
5. Paste the `*.apps.googleusercontent.com` **Client ID** into the login box and click **Connect with ID** (or **Run Locally Only**).

---

## Local Run

```bash
python server.py --port 8765
```

Open `http://localhost:8765`, enter your Client ID and click **Connect with ID** (or **Run Locally Only**), and start training.
