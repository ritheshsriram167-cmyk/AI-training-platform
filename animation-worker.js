/* Dedicated CPU Worker Thread for Razor-Sharp HiDPI Canvas Animations */
'use strict';

importScripts('renderer.js');

const {
  computeEffectiveDpr,
  renderNeuralFrame,
  renderChatbotFrame,
} = self.CanvasRenderer;

let nnCanvas = null;
let cbCanvas = null;
let nnCtx = null;
let cbCtx = null;

let activeTarget = 'nn'; // 'nn' | 'chatbot'
let nnSnapshot = {
  width: 600,
  height: 400,
  dpr: 2,
  nodes: [],
  edges: [],
  radius: 16,
  weights: null,
  biases: null,
  precisionBits: 16,
  showWeightsBias: false,
  hoverNode: null,
  anim: null,
};

let cbSnapshot = {
  width: 640,
  height: 360,
  dpr: 2,
  vocabCount: 0,
  segmentsCount: 0,
  step: null,
  anim: null,
};

let lastNnPhaseSeq = -1;
let lastCbPhaseSeq = -1;
let rafRunning = false;
let lastDrawAt = 0;
let workerMaxDpr = 3;

function scheduleLoopIfNeeded() {
  const animating = Boolean(
    (activeTarget === 'nn' && nnSnapshot.anim) ||
    (activeTarget === 'chatbot' && cbSnapshot.anim)
  );
  if (animating && !rafRunning) {
    rafRunning = true;
    self.requestAnimationFrame(tickFrame);
  }
}

function drawCurrentFrame(now) {
  lastDrawAt = now || performance.now();
  if (activeTarget === 'chatbot') {
    if (cbCanvas && cbCtx) {
      renderChatbotFrame(cbCtx, cbSnapshot, now);
    }
  } else {
    if (nnCanvas && nnCtx) {
      renderNeuralFrame(nnCtx, nnSnapshot, now);
    }
  }
}

function tickFrame(now) {
  const stillAnimating = Boolean(
    (activeTarget === 'nn' && nnSnapshot.anim) ||
    (activeTarget === 'chatbot' && cbSnapshot.anim)
  );
  if (!stillAnimating) {
    drawCurrentFrame(now);
    rafRunning = false;
    return;
  }
  // Pace calm slow animations at ~32 FPS to keep CPU load minimal on Kaggle/Cloud
  if (now - lastDrawAt >= 28) {
    drawCurrentFrame(now);
  }
  self.requestAnimationFrame(tickFrame);
}

function applyCanvasSize(canvas, ctx, width, height, rawDpr, maxDprOverride = null) {
  if (!canvas || !ctx) return { width, height, dpr: 2 };
  const w = Math.max(1, Math.round(width));
  const h = Math.max(1, Math.round(height));
  const cap = maxDprOverride === 2 ? 2 : workerMaxDpr === 2 ? 2 : 3;
  const dpr = Math.min(cap, computeEffectiveDpr(rawDpr));
  const physW = Math.max(1, Math.round(w * dpr));
  const physH = Math.max(1, Math.round(h * dpr));
  if (canvas.width !== physW || canvas.height !== physH) {
    canvas.width = physW;
    canvas.height = physH;
  }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { width: w, height: h, dpr };
}

self.onmessage = function (e) {
  const msg = e.data || {};

  if (msg.type === 'init') {
    if (msg.maxDpr === 2 || msg.maxDpr === 3) workerMaxDpr = msg.maxDpr;
    nnCanvas = msg.nnCanvas || null;
    cbCanvas = msg.cbCanvas || null;
    nnCtx = nnCanvas ? nnCanvas.getContext('2d', { alpha: false }) : null;
    cbCtx = cbCanvas ? cbCanvas.getContext('2d', { alpha: false }) : null;
    if (nnCtx) {
      nnCtx.imageSmoothingEnabled = true;
      if ('imageSmoothingQuality' in nnCtx) nnCtx.imageSmoothingQuality = 'high';
    }
    if (cbCtx) {
      cbCtx.imageSmoothingEnabled = true;
      if ('imageSmoothingQuality' in cbCtx) cbCtx.imageSmoothingQuality = 'high';
    }
    self.postMessage({ type: 'ready' });
    return;
  }

  if (msg.type === 'resize') {
    if (msg.maxDpr === 2 || msg.maxDpr === 3) workerMaxDpr = msg.maxDpr;
    if (msg.target === 'nn' && nnCanvas && nnCtx) {
      const sz = applyCanvasSize(nnCanvas, nnCtx, msg.width, msg.height, msg.dpr, msg.maxDpr);
      nnSnapshot.width = sz.width;
      nnSnapshot.height = sz.height;
      nnSnapshot.dpr = sz.dpr;
    } else if (msg.target === 'chatbot' && cbCanvas && cbCtx) {
      const sz = applyCanvasSize(cbCanvas, cbCtx, msg.width, msg.height, msg.dpr, msg.maxDpr);
      cbSnapshot.width = sz.width;
      cbSnapshot.height = sz.height;
      cbSnapshot.dpr = sz.dpr;
    }
    drawCurrentFrame(performance.now());
    return;
  }

  if (msg.type === 'sync_nn') {
    activeTarget = 'nn';
    const prevLocalStart = nnSnapshot.anim?.localStartTime;
    nnSnapshot = {
      ...nnSnapshot,
      ...msg.snapshot,
    };
    if (nnSnapshot.anim) {
      const seq = nnSnapshot.anim.phaseSeq || 0;
      if (seq !== lastNnPhaseSeq || !prevLocalStart) {
        lastNnPhaseSeq = seq;
        nnSnapshot.anim.localStartTime =
          performance.now() - Math.max(0, Number(nnSnapshot.anim.mainElapsedMs) || 0);
      } else {
        nnSnapshot.anim.localStartTime = prevLocalStart;
      }
    } else {
      lastNnPhaseSeq = -1;
    }
    drawCurrentFrame(performance.now());
    scheduleLoopIfNeeded();
    return;
  }

  if (msg.type === 'sync_chatbot') {
    activeTarget = 'chatbot';
    const prevLocalStart = cbSnapshot.anim?.localStartTime;
    cbSnapshot = {
      ...cbSnapshot,
      ...msg.snapshot,
    };
    if (cbSnapshot.anim) {
      const seq = cbSnapshot.anim.phaseSeq || 0;
      if (seq !== lastCbPhaseSeq || !prevLocalStart) {
        lastCbPhaseSeq = seq;
        cbSnapshot.anim.localStartTime =
          performance.now() - Math.max(0, Number(cbSnapshot.anim.mainElapsedMs) || 0);
      } else {
        cbSnapshot.anim.localStartTime = prevLocalStart;
      }
    } else {
      lastCbPhaseSeq = -1;
    }
    drawCurrentFrame(performance.now());
    scheduleLoopIfNeeded();
  }
};
