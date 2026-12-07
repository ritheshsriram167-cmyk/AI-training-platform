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
!git clone <YOUR_GITHUB_REPO_URL> ai-platform
%cd ai-platform
!python server.py --scan-only
```

Launch the background server & expose a public/local URL (using Kaggle Notebook proxy or Cloudflare Quick Tunnel):

```python
import subprocess, time
from IPython.display import HTML, display

subprocess.Popen(["python", "server.py", "--host", "0.0.0.0", "--port", "8765"])
time.sleep(2)
print("Local Kaggle server running on http://localhost:8765")
```

For external browser access with Google OAuth support on Kaggle/Colab, expose port `8765` over HTTPS (e.g. Cloudflare Tunnel `cloudflared tunnel --url http://localhost:8765` or ngrok) and add that `https://...` origin to your Google OAuth **Authorized JavaScript origins**.

---

## Google Cloud OAuth Setup (Required Once for Google Drive Storage)

1. Open [Google Cloud Console → APIs & Services](https://console.cloud.google.com/).
2. Enable **Google Drive API**.
3. Create an **OAuth 2.0 Client ID** (`Web application`).
4. Add your app URLs to **Authorized JavaScript origins**, e.g.:
   - `http://localhost:8765`
   - Your GitHub Pages / Kaggle HTTPS tunnel URL
5. Copy the `*.apps.googleusercontent.com` Client ID and either:
   - Paste it directly into the **Connect with Google → Setup Client ID** box on the login screen, **or**
   - Set `defaultClientId` in `gdrive-config.js` before pushing.

---

## Local Run

```bash
python server.py --port 8765
```

Open `http://localhost:8765`, connect with Google, and start training.
