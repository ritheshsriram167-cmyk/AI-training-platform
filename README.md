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
- **Personal Google Drive Database (Zero Custom Backend)**:
  - One-click **Connect with Google** OAuth 2.0 authentication (Google Identity Services + Drive API v3).
  - Creates and syncs a private `NeuralPlatform_DB/` folder (`projects/`, `datasets/`, `logs/`) directly in your Google Drive, updating **status logs and checkpoints every 10 minutes**, plus on pause/refresh recovery.

---

## Quick Start on Kaggle Notebook (Free Cloud)

Run this in a Kaggle Notebook code cell (enable GPU / Internet in Kaggle Notebook Settings):

```python
!git clone https://github.com/ritheshsriram167-cmyk/AI-training-platform.git ai-platform
%cd ai-platform
!python server.py --scan-only
```

Launch the background server & expose an HTTPS Kaggle URL (required for Google OAuth popup + browser access from anywhere):

```python
import subprocess, time, re, urllib.request, os

# 1. Start the zero-dependency AI platform server
subprocess.Popen(["python", "server.py", "--host", "0.0.0.0", "--port", "8765"])
time.sleep(1.5)

# 2. Download cloudflared binary for instant free HTTPS tunnel (zero account required)
if not os.path.exists("cloudflared"):
    urllib.request.urlretrieve(
        "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64",
        "cloudflared",
    )
    os.chmod("cloudflared", 0o755)

tunnel = subprocess.Popen(
    ["./cloudflared", "tunnel", "--url", "http://localhost:8765"],
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
)
for _ in range(40):
    line = tunnel.stdout.readline()
    m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", line)
    if m:
        print("Public HTTPS URL:", m.group(0))
        print("Add this URL to Google Cloud Console -> Authorized JavaScript origins if using OAuth.")
        break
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
5. Paste the `*.apps.googleusercontent.com` **Client ID** into the login box and click **Connect with Google**.

---

## Local Run

```bash
python server.py --port 8765
```

Open `http://localhost:8765`, connect with Google, and start training.
