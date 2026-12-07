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

Run this single cell in a Kaggle Notebook (with **Internet = ON** in Kaggle Notebook Settings) to clone the repository, scan Kaggle CPU/GPU/VRAM/storage, start `server.py` locally, and generate your live HTTPS URL:

```python
import os, re, shutil, subprocess, sys, threading, time, urllib.request
from IPython.display import HTML, display

REPO_URL = "https://github.com/ritheshsriram167-cmyk/AI-training-platform.git"
WORKDIR = "/kaggle/working/ai-platform" if os.path.exists("/kaggle/working") else "./ai-platform"
PORT = 8765

# 1. Clone or pull latest repository
if os.path.exists(os.path.join(WORKDIR, ".git")):
    subprocess.run(["git", "-C", WORKDIR, "pull", "--ff-only"], check=True)
else:
    if os.path.exists(WORKDIR):
        shutil.rmtree(WORKDIR)
    subprocess.run(["git", "clone", REPO_URL, WORKDIR], check=True)

os.chdir(WORKDIR)

# 2. Scan Kaggle CPU / GPU / VRAM / Storage hardware
subprocess.run([sys.executable, "server.py", "--scan-only"], check=True)

# 3. Start unified local platform server on localhost:8765
subprocess.Popen([sys.executable, "server.py", "--host", "0.0.0.0", "--port", str(PORT)])
time.sleep(1.5)

# 4. Install cloudflared & punch public HTTPS tunnel onto localhost:8765
cf_bin = os.path.join(WORKDIR, "cloudflared")
if not os.path.exists(cf_bin):
    urllib.request.urlretrieve(
        "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64",
        cf_bin,
    )
    os.chmod(cf_bin, 0o755)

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

if url_box["url"]:
    u = url_box["url"]
    print("Platform Live URL:", u)
    print("Authorized JavaScript origin (no trailing /):", u)
    display(HTML(f'<h3>AI Training Platform Live: <a href="{u}" target="_blank">{u}</a></h3>'))
else:
    print(f"Tunnel pending/failed — check Kaggle Settings -> Internet ON. Local server: http://localhost:{PORT}")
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
