(function (root, factory) {
  if (typeof module === 'object' && module.exports) {
    module.exports = factory();
  } else {
    root.CanvasRenderer = factory();
  }
})(typeof globalThis !== 'undefined' ? globalThis : this, function () {
  'use strict';

  const NN_COLORS = {
    input: '#ff3b30',
    hidden: '#ffd60a',
    output: '#0a84ff',
    edgeDefault: 'rgba(255, 255, 255, 0.24)',
    edgePos: 'rgba(130, 195, 255, 0.56)',
    edgeNeg: 'rgba(255, 130, 120, 0.50)',
    forwardPulse: '#ffffff',
    backwardPulse: '#ff9f0a',
  };

  /**
   * Ensures backing buffer uses supersampled HiDPI density (at least 2x, up to 3x)
   * so curved neuron rings, edges, and text stay silky smooth at any OS display scaling.
   */
  function computeEffectiveDpr(rawDpr) {
    const dpr = Number(rawDpr) || 1;
    return Math.min(3, Math.max(2, dpr));
  }

  function formatWeightText(val, bits) {
    const decimals = bits >= 64 ? 12 : bits >= 32 ? 6 : bits >= 16 ? 4 : 2;
    const num = Number(val);
    if (!Number.isFinite(num)) return '0';
    return num.toFixed(decimals);
  }

  function evalCubicCoord(p0, p1, p2, p3, t) {
    const u = 1 - t;
    return (
      u * u * u * p0 +
      3 * u * u * t * p1 +
      3 * u * t * t * p2 +
      t * t * t * p3
    );
  }

  function evalEdgePosition(edge, t, useCurved) {
    const sx = Number(edge.from.x) || 0;
    const sy = Number(edge.from.y) || 0;
    const tx = Number(edge.to.x) || 0;
    const ty = Number(edge.to.y) || 0;
    if (!useCurved) {
      return {
        x: sx + (tx - sx) * t,
        y: sy + (ty - sy) * t,
      };
    }
    const ctrlOffset = (tx - sx) * 0.44;
    return {
      x: evalCubicCoord(sx, sx + ctrlOffset, tx - ctrlOffset, tx, t),
      y: evalCubicCoord(sy, sy, ty, ty, t),
    };
  }

  function hexToRgba(hex, alpha) {
    const clean = String(hex || '').replace('#', '');
    if (clean.length !== 6) return `rgba(255, 255, 255, ${alpha})`;
    const r = parseInt(clean.slice(0, 2), 16);
    const g = parseInt(clean.slice(2, 4), 16);
    const b = parseInt(clean.slice(4, 6), 16);
    return `rgba(${r}, ${g}, ${b}, ${alpha})`;
  }

  // Pre-rendered supersampled circle sprite cache to avoid per-frame gradient shaders
  const nodeSpriteCache = new Map();
  let cachedBgWidth = 0;
  let cachedBgHeight = 0;
  let cachedBgGrad = null;

  function createOffscreenSpriteCanvas(pxW, pxH) {
    if (typeof OffscreenCanvas !== 'undefined') {
      return new OffscreenCanvas(pxW, pxH);
    }
    if (typeof document !== 'undefined' && document.createElement) {
      const c = document.createElement('canvas');
      c.width = pxW;
      c.height = pxH;
      return c;
    }
    return null;
  }

  function getCachedNodeSprite(nodeColor, ringColor, radius, isHighlighted) {
    const scale = 3;
    const pad = Math.ceil(isHighlighted ? 7 : 4);
    const logicalSize = Math.ceil((radius + pad) * 2);
    const key = `${nodeColor}|${ringColor}|${radius.toFixed(1)}|${isHighlighted ? 1 : 0}`;
    const existing = nodeSpriteCache.get(key);
    if (existing) return existing;

    const canvas = createOffscreenSpriteCanvas(logicalSize * scale, logicalSize * scale);
    if (!canvas) return null;
    const sctx = canvas.getContext('2d');
    if (!sctx) return null;

    if (nodeSpriteCache.size >= 48) {
      nodeSpriteCache.clear();
    }

    sctx.setTransform(scale, 0, 0, scale, 0, 0);
    sctx.imageSmoothingEnabled = true;
    if ('imageSmoothingQuality' in sctx) sctx.imageSmoothingQuality = 'high';
    sctx.lineCap = 'round';
    sctx.lineJoin = 'round';

    const cx = logicalSize / 2;
    const cy = logicalSize / 2;
    const rimWidth = isHighlighted
      ? Math.max(2.6, Math.min(3.4, radius * 0.24))
      : Math.max(1.75, Math.min(2.75, radius * 0.19));

    // Soft ambient halo
    sctx.beginPath();
    sctx.arc(cx, cy, radius + (isHighlighted ? 4.2 : 1.6), 0, Math.PI * 2);
    sctx.fillStyle = hexToRgba(ringColor, isHighlighted ? 0.22 : 0.08);
    sctx.fill();

    // Smooth dark translucent core
    if (typeof sctx.createRadialGradient === 'function') {
      const coreGrad = sctx.createRadialGradient(
        cx - radius * 0.25,
        cy - radius * 0.28,
        Math.max(1, radius * 0.12),
        cx,
        cy,
        radius
      );
      coreGrad.addColorStop(0, hexToRgba(nodeColor, 0.22));
      coreGrad.addColorStop(0.55, '#0b0d14');
      coreGrad.addColorStop(1, '#06070b');
      sctx.fillStyle = coreGrad;
    } else {
      sctx.fillStyle = '#090b12';
    }
    sctx.beginPath();
    sctx.arc(cx, cy, Math.max(1, radius - rimWidth * 0.25), 0, Math.PI * 2);
    sctx.fill();

    // Smooth perimeter stroke
    sctx.beginPath();
    sctx.arc(cx, cy, radius, 0, Math.PI * 2);
    sctx.strokeStyle = ringColor;
    sctx.lineWidth = rimWidth;
    sctx.stroke();

    // Subtle specular highlight arc
    if (radius >= 8) {
      sctx.beginPath();
      sctx.arc(cx, cy, Math.max(1, radius - rimWidth * 0.72), -Math.PI * 0.8, -Math.PI * 0.2);
      sctx.strokeStyle = 'rgba(255, 255, 255, 0.24)';
      sctx.lineWidth = 0.9;
      sctx.stroke();
    }

    const entry = { canvas, size: logicalSize, half: logicalSize / 2 };
    nodeSpriteCache.set(key, entry);
    return entry;
  }

  function drawRoundedRectPath(ctx, x, y, w, h, r) {
    const rad = Math.min(r, w / 2, h / 2);
    ctx.beginPath();
    ctx.moveTo(x + rad, y);
    ctx.lineTo(x + w - rad, y);
    ctx.quadraticCurveTo(x + w, y, x + w, y + rad);
    ctx.lineTo(x + w, y + h - rad);
    ctx.quadraticCurveTo(x + w, y + h, x + w - rad, y + h);
    ctx.lineTo(x + rad, y + h);
    ctx.quadraticCurveTo(x, y + h, x, y + h - rad);
    ctx.lineTo(x, y + rad);
    ctx.quadraticCurveTo(x, y, x + rad, y);
    ctx.closePath();
  }

  /** Smooth anti-aliased glowing pulse dot without pixel stair-stepping. */
  function drawCrispPulseBead(ctx, x, y, r, color) {
    const px = Number(x) || 0;
    const py = Number(y) || 0;
    ctx.save();
    ctx.beginPath();
    ctx.arc(px, py, r * 2.25, 0, Math.PI * 2);
    ctx.fillStyle = color;
    ctx.globalAlpha = 0.2;
    ctx.fill();

    ctx.beginPath();
    ctx.arc(px, py, r, 0, Math.PI * 2);
    ctx.globalAlpha = 1;
    ctx.fill();
    ctx.restore();
  }

  /**
   * Renders a silky anti-aliased HiDPI 2D frame of the Neural Network canvas.
   */
  function renderNeuralFrame(ctx, snapshot, now) {
    if (!ctx || !snapshot) return;
    const {
      width = 600,
      height = 400,
      nodes = [],
      edges = [],
      radius = 16,
      weights = null,
      biases = null,
      precisionBits = 16,
      showWeightsBias = false,
      hoverNode = null,
      anim = null,
    } = snapshot;

    ctx.clearRect(0, 0, width, height);
    ctx.imageSmoothingEnabled = true;
    if ('imageSmoothingQuality' in ctx) ctx.imageSmoothingQuality = 'high';
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';

    if (typeof ctx.createRadialGradient === 'function') {
      if (!cachedBgGrad || cachedBgWidth !== width || cachedBgHeight !== height) {
        cachedBgWidth = width;
        cachedBgHeight = height;
        cachedBgGrad = ctx.createRadialGradient(
          width * 0.5,
          height * 0.45,
          Math.min(width, height) * 0.08,
          width * 0.5,
          height * 0.5,
          Math.max(width, height) * 0.78
        );
        cachedBgGrad.addColorStop(0, '#090b11');
        cachedBgGrad.addColorStop(1, '#020204');
      }
      ctx.fillStyle = cachedBgGrad;
    } else {
      ctx.fillStyle = '#05060a';
    }
    ctx.fillRect(0, 0, width, height);

    if (!weights || !nodes.length) return;

    const numLayers = nodes.length;
    const showAllWeights = showWeightsBias && edges.length <= 48;
    const useCurvedEdges = edges.length <= 360;

    const isHighlighted = (edge) =>
      hoverNode &&
      ((edge.layer === hoverNode.layer && edge.fromIdx === hoverNode.index) ||
        (edge.layer + 1 === hoverNode.layer && edge.toIdx === hoverNode.index));

    // 1. Smooth anti-aliased connection curves
    ctx.save();
    for (let e = 0; e < edges.length; e++) {
      const edge = edges[e];
      const w = weights[edge.layer]?.[edge.toIdx]?.[edge.fromIdx] ?? 0;
      const highlighted = isHighlighted(edge);
      const sx = Number(edge.from.x) || 0;
      const sy = Number(edge.from.y) || 0;
      const tx = Number(edge.to.x) || 0;
      const ty = Number(edge.to.y) || 0;

      ctx.beginPath();
      ctx.moveTo(sx, sy);
      if (useCurvedEdges && tx - sx >= 28 && typeof ctx.bezierCurveTo === 'function') {
        const ctrlOffset = (tx - sx) * 0.44;
        ctx.bezierCurveTo(sx + ctrlOffset, sy, tx - ctrlOffset, ty, tx, ty);
      } else {
        ctx.lineTo(tx, ty);
      }

      if (highlighted) {
        ctx.strokeStyle = 'rgba(255, 255, 255, 0.88)';
        ctx.globalAlpha = 1;
        ctx.lineWidth = 2.1;
      } else if (showWeightsBias) {
        const mag = Math.min(1, Math.abs(w) / 2.2);
        ctx.strokeStyle = w >= 0 ? NN_COLORS.edgePos : NN_COLORS.edgeNeg;
        ctx.globalAlpha = hoverNode ? 0.24 : 0.46 + mag * 0.46;
        ctx.lineWidth = 1.15 + mag * 1.3;
      } else {
        ctx.strokeStyle = NN_COLORS.edgeDefault;
        ctx.globalAlpha = hoverNode ? 0.22 : 0.85;
        ctx.lineWidth = 1.25;
      }
      ctx.stroke();
    }
    ctx.restore();

    // 2. Smooth 60fps+ signal pulses along exact edge paths
    let activeLayerPulse = null;
    if (anim) {
      const elapsed = Math.max(0, (now || performance.now()) - (anim.localStartTime || 0));
      const numWeightLayers = Math.max(1, numLayers - 1);

      if (anim.phase === 'forward') {
        const totalDur = anim.forwardDur || Math.max(420, numWeightLayers * 320);
        const progress = Math.min(1, elapsed / totalDur);
        const exactLayer = progress * numWeightLayers;
        const activeWeightLayer = Math.min(numWeightLayers - 1, Math.floor(exactLayer));
        const localT = exactLayer - activeWeightLayer;
        activeLayerPulse = {
          layer: Math.min(numLayers - 1, Math.round(exactLayer)),
          color: NN_COLORS.forwardPulse,
        };

        const beadR = Math.max(2.6, radius * 0.17);
        for (let e = 0; e < edges.length; e++) {
          const edge = edges[e];
          if (edge.layer !== activeWeightLayer) continue;
          const pt = evalEdgePosition(edge, localT, useCurvedEdges && edge.to.x - edge.from.x >= 28);
          drawCrispPulseBead(ctx, pt.x, pt.y, beadR, NN_COLORS.forwardPulse);
        }
      } else if (anim.phase === 'backward') {
        const totalDur = anim.backwardDur || Math.max(500, numWeightLayers * 380);
        const progress = Math.min(1, elapsed / totalDur);
        const exactLayerFromEnd = progress * numWeightLayers;
        const revIdx = Math.min(numWeightLayers - 1, Math.floor(exactLayerFromEnd));
        const activeWeightLayer = numWeightLayers - 1 - revIdx;
        const localT = 1 - (exactLayerFromEnd - revIdx);
        activeLayerPulse = {
          layer: activeWeightLayer,
          color: NN_COLORS.backwardPulse,
        };

        const beadR = Math.max(2.6, radius * 0.17);
        for (let e = 0; e < edges.length; e++) {
          const edge = edges[e];
          if (edge.layer !== activeWeightLayer) continue;
          const pt = evalEdgePosition(edge, localT, useCurvedEdges && edge.to.x - edge.from.x >= 28);
          drawCrispPulseBead(ctx, pt.x, pt.y, beadR, NN_COLORS.backwardPulse);
        }
      }
    }

    // 3. Sharp Weight Labels
    if (showWeightsBias) {
      const weightFontSize = precisionBits >= 64 ? 8.5 : precisionBits >= 32 ? 9.5 : 10.5;
      ctx.save();
      ctx.font = `600 ${weightFontSize}px "JetBrains Mono", Consolas, monospace`;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';

      for (let e = 0; e < edges.length; e++) {
        const edge = edges[e];
        const highlighted = isHighlighted(edge);
        const denseSampled = !showAllWeights && !hoverNode && edge.fromIdx === 0 && edge.toIdx < 4;
        if (!showAllWeights && !highlighted && !denseSampled) continue;
        if (hoverNode && !highlighted) continue;

        const w = weights[edge.layer]?.[edge.toIdx]?.[edge.fromIdx] ?? 0;
        const text = formatWeightText(w, precisionBits);
        const labelPos = evalEdgePosition(
          edge,
          edge.labelT,
          useCurvedEdges && edge.to.x - edge.from.x >= 28
        );
        const tx = Math.round(labelPos.x);
        const ty = Math.round(labelPos.y);

        const metrics = ctx.measureText(text);
        const boxW = Math.ceil(metrics.width + 10);
        const boxH = Math.ceil(weightFontSize + 6);

        drawRoundedRectPath(ctx, tx - boxW / 2, ty - boxH / 2, boxW, boxH, 4);
        ctx.fillStyle = 'rgba(8, 10, 15, 0.94)';
        ctx.fill();
        ctx.strokeStyle = 'rgba(255, 255, 255, 0.16)';
        ctx.lineWidth = 0.85;
        ctx.stroke();

        ctx.fillStyle = highlighted ? '#ffffff' : w >= 0 ? '#a6d6ff' : '#ffaca6';
        ctx.fillText(text, tx, ty + 0.5);
      }
      ctx.restore();
    }

    // 4. Refined Smooth Vector Neuron Circles (Anti-aliased core + glass ring + outer halo)
    for (let l = 0; l < numLayers; l++) {
      const layerNodes = nodes[l];
      for (let i = 0; i < layerNodes.length; i++) {
        const node = layerNodes[i];
        const actualIdx = node.actualIndex !== undefined ? node.actualIndex : i;
        const nx = Number(node.x) || 0;
        const ny = Number(node.y) || 0;
        const isHovered = hoverNode && hoverNode.layer === l && hoverNode.index === actualIdx;
        const isPulsed = activeLayerPulse && activeLayerPulse.layer === l;
        const ringColor = isPulsed ? activeLayerPulse.color : node.color;
        const sprite = typeof ctx.drawImage === 'function'
          ? getCachedNodeSprite(node.color, ringColor, radius, isHovered || isPulsed)
          : null;

        if (sprite) {
          ctx.drawImage(sprite.canvas, nx - sprite.half, ny - sprite.half, sprite.size, sprite.size);
        } else {
          const rimWidth = isHovered || isPulsed
            ? Math.max(2.6, Math.min(3.4, radius * 0.24))
            : Math.max(1.75, Math.min(2.75, radius * 0.19));

          ctx.save();
          ctx.beginPath();
          ctx.arc(nx, ny, radius + (isHovered || isPulsed ? 4.2 : 1.6), 0, Math.PI * 2);
          ctx.fillStyle = hexToRgba(ringColor, isHovered || isPulsed ? 0.2 : 0.08);
          ctx.fill();

          if (typeof ctx.createRadialGradient === 'function') {
            const coreGrad = ctx.createRadialGradient(
              nx - radius * 0.25,
              ny - radius * 0.28,
              Math.max(1, radius * 0.12),
              nx,
              ny,
              radius
            );
            coreGrad.addColorStop(0, hexToRgba(node.color, 0.22));
            coreGrad.addColorStop(0.55, '#0b0d14');
            coreGrad.addColorStop(1, '#06070b');
            ctx.fillStyle = coreGrad;
          } else {
            ctx.fillStyle = '#090b12';
          }
          ctx.beginPath();
          ctx.arc(nx, ny, Math.max(1, radius - rimWidth * 0.25), 0, Math.PI * 2);
          ctx.fill();

          ctx.beginPath();
          ctx.arc(nx, ny, radius, 0, Math.PI * 2);
          ctx.strokeStyle = ringColor;
          ctx.globalAlpha = 1;
          ctx.lineWidth = rimWidth;
          ctx.stroke();

          if (radius >= 8) {
            ctx.beginPath();
            ctx.arc(nx, ny, Math.max(1, radius - rimWidth * 0.72), -Math.PI * 0.8, -Math.PI * 0.2);
            ctx.strokeStyle = 'rgba(255, 255, 255, 0.24)';
            ctx.lineWidth = 0.9;
            ctx.stroke();
          }
          ctx.restore();
        }

        if (showWeightsBias && l > 0 && radius >= 8 && biases && biases[l - 1]) {
          const b = biases[l - 1][actualIdx] ?? 0;
          const biasText = `b:${formatWeightText(b, precisionBits)}`;
          const biasFontSize = precisionBits >= 64 ? 8.5 : radius < 13 ? 9 : 10.5;
          ctx.save();
          ctx.font = `600 ${biasFontSize}px "JetBrains Mono", Consolas, monospace`;
          ctx.textAlign = 'center';
          ctx.textBaseline = 'top';
          ctx.fillStyle = '#d1d1d6';
          ctx.fillText(biasText, nx, Math.round(ny + radius + (radius < 13 ? 4 : 6)));
          ctx.restore();
        }
      }
      if (layerNodes.length > 0 && layerNodes[0].layerTotalCount > layerNodes.length) {
        const lastNode = layerNodes[layerNodes.length - 1];
        ctx.save();
        ctx.font = '600 10px "JetBrains Mono", Consolas, monospace';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'top';
        ctx.fillStyle = '#aeaeb2';
        ctx.fillText(
          `${layerNodes[0].layerTotalCount} nodes (${layerNodes.length} shown)`,
          Math.round(lastNode.x),
          Math.round(lastNode.y + radius + 18)
        );
        ctx.restore();
      }
    }
  }

  /**
   * Renders a razor-sharp word pill without fuzzy Gaussian shadowBlur smears.
   */
  function drawSharpWordPill(ctx, cx, cy, text, opts = {}) {
    const {
      stroke = '#ffd60a',
      fill = '#09090d',
      textColor = '#ffffff',
      fontSize = 16,
      tagText = '',
      tagColor = '#9e9ea6',
      strikeThrough = false,
      highlight = false,
      minWidth = 84,
      padY = 20,
      padX = 32,
      stageWidth = 0,
    } = opts;

    const x = Math.round(cx);
    const y = Math.round(cy);

    ctx.save();
    ctx.font = `700 ${fontSize}px "Inter", "Segoe UI", system-ui, sans-serif`;
    const measured = Math.ceil(ctx.measureText(text).width);
    const w = Math.max(minWidth, measured + padX);
    const h = fontSize + padY;
    const left = Math.round(x - w / 2) + 0.5;
    const top = Math.round(y - h / 2) + 0.5;

    if (highlight) {
      drawRoundedRectPath(ctx, left - 3, top - 3, w + 6, h + 6, 13);
      ctx.strokeStyle = stroke;
      ctx.globalAlpha = 0.28;
      ctx.lineWidth = 2.5;
      ctx.stroke();
      ctx.globalAlpha = 1;
    }

    drawRoundedRectPath(ctx, left, top, w, h, 10);
    ctx.fillStyle = fill;
    ctx.fill();
    ctx.lineWidth = highlight ? 2.2 : 1.75;
    ctx.strokeStyle = stroke;
    ctx.stroke();

    ctx.fillStyle = textColor;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(text, x, y + 0.5);

    if (strikeThrough) {
      const tw = measured + 10;
      ctx.strokeStyle = '#ff453a';
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      ctx.moveTo(Math.round(x - tw / 2), y);
      ctx.lineTo(Math.round(x + tw / 2), y);
      ctx.stroke();
    }

    if (tagText) {
      let tagFont = 11;
      ctx.font = `700 ${tagFont}px "JetBrains Mono", Consolas, monospace`;
      let tagW = ctx.measureText(tagText).width;
      const maxTagAvail = stageWidth > 40 ? stageWidth - 20 : 0;
      if (maxTagAvail > 0 && tagW > maxTagAvail) {
        tagFont = Math.max(8, Math.floor((tagFont * maxTagAvail) / tagW));
        ctx.font = `700 ${tagFont}px "JetBrains Mono", Consolas, monospace`;
        tagW = ctx.measureText(tagText).width;
      }
      let tagX = x;
      if (stageWidth > 40) {
        const minCenterX = Math.ceil(tagW / 2) + 10;
        const maxCenterX = Math.floor(stageWidth - tagW / 2) - 10;
        if (minCenterX <= maxCenterX) {
          tagX = Math.max(minCenterX, Math.min(maxCenterX, x));
        } else {
          tagX = Math.round(stageWidth / 2);
        }
      }
      ctx.fillStyle = tagColor;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'bottom';
      ctx.fillText(tagText, tagX, Math.round(top - 8));
    }

    ctx.restore();
    return { w, h, left, top, right: left + w, bottom: top + h, centerY: y };
  }

  /**
   * Renders the razor-sharp Word Prediction & Penalty Animation on the pure black Chatbot stage.
   */
  function renderChatbotFrame(ctx, snapshot, now) {
    if (!ctx || !snapshot) return;
    const {
      width = 640,
      height = 360,
      vocabCount = 0,
      segmentsCount = 0,
      contextWindow = 5,
      totalTokens = 0,
      step = null,
      anim = null,
    } = snapshot;

    ctx.clearRect(0, 0, width, height);
    ctx.fillStyle = '#000000';
    ctx.fillRect(0, 0, width, height);

    // Top Header Banner (Crisp Monochrome + Status Badge)
    const tokenBadgeCount = totalTokens > 0 ? totalTokens : vocabCount;
    const headerMsg = anim
      ? anim.type === 'chatbot_train'
        ? `PASS ${(anim.passIdx || 0) + 1}/${anim.totalPasses || 1} · ${anim.statusLabel || 'PREDICT & PENALIZE WORDS'}`
        : 'LIVE NEXT-WORD TOKEN PREDICTION'
      : `CONTEXT ${contextWindow}-WORD · ${tokenBadgeCount} TOKENS · ${vocabCount} VOCAB · ${segmentsCount} SEGS`;

    ctx.save();
    let hdrFont = 11.5;
    ctx.font = `700 ${hdrFont}px "JetBrains Mono", Consolas, monospace`;
    const maxHdrW = Math.max(120, width - 24);
    let hdrTextW = ctx.measureText(headerMsg).width;
    if (hdrTextW > maxHdrW - 18) {
      hdrFont = Math.max(8, Math.floor((hdrFont * (maxHdrW - 18)) / hdrTextW * 10) / 10);
      ctx.font = `700 ${hdrFont}px "JetBrains Mono", Consolas, monospace`;
      hdrTextW = ctx.measureText(headerMsg).width;
    }
    const hdrW = Math.min(maxHdrW, Math.max(Math.min(260, maxHdrW), hdrTextW + 24));
    const hdrX = Math.round(width / 2 - hdrW / 2) + 0.5;
    drawRoundedRectPath(ctx, hdrX, 12.5, hdrW, 25, 999);
    ctx.fillStyle = '#0c0c10';
    ctx.fill();
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.16)';
    ctx.lineWidth = 1;
    ctx.stroke();

    ctx.fillStyle = 'rgba(255, 255, 255, 0.85)';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(headerMsg, Math.round(width / 2), 25.5);
    ctx.restore();

    if (!step) {
      drawSharpWordPill(ctx, width / 2, height * 0.44, 'Context Words → Next Word', {
        stroke: '#30d158',
        fontSize: 16,
        tagText: 'NO NEURAL NETWORK · WORD TOKEN PREDICTION + PENALTY',
        tagColor: '#aeaeb2',
        highlight: true,
        stageWidth: width,
      });
      return;
    }

    const prefixTokens =
      Array.isArray(step.prefixTokens) && step.prefixTokens.length > 0 ? step.prefixTokens : ['...'];
    const beforeWord = step.beforePredicted || '(none)';
    const targetWord = step.targetToken || step.afterPredicted || '(none)';
    const phase = anim ? anim.phase : step.hit === false ? 'idle_corrected' : 'idle_hit';
    const elapsed = anim ? Math.max(0, (now || performance.now()) - (anim.localStartTime || 0)) : 0;

    const statusTagText =
      phase === 'predict'
        ? 'PREDICTING NEXT WORD'
        : phase === 'penalize'
          ? `WRONG (EXPECT "${targetWord}") · PENALIZING`
          : step.hit === false
            ? `PENALIZED "${beforeWord}" → CORRECT WORD ✓`
            : 'RIGHT WORD MATCHED ✓ (+REWARD)';
    const statusTagColor =
      phase === 'predict' ? '#ffd60a' : phase === 'penalize' ? '#ff5a50' : '#30d158';

    ctx.save();
    let stFont = 11;
    ctx.font = `700 ${stFont}px "JetBrains Mono", Consolas, monospace`;
    let stW = ctx.measureText(statusTagText).width;
    const maxStW = Math.max(120, width - 20);
    if (stW > maxStW) {
      stFont = Math.max(8, Math.floor((stFont * maxStW) / stW * 10) / 10);
      ctx.font = `700 ${stFont}px "JetBrains Mono", Consolas, monospace`;
    }
    ctx.fillStyle = statusTagColor;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(statusTagText, Math.round(width / 2), 52);
    ctx.restore();

    const leftCenterX = Math.round(Math.max(66, Math.min(130, width * 0.24)));
    const rightCenterX = Math.round(Math.min(width - 72, Math.max(leftCenterX + 146, width * 0.76)));
    const candidateSectionH = (step.candidates && step.candidates.length > 0) ? 62 : 12;
    const barTopLimit = Math.round(Math.max(152, height - candidateSectionH));
    const centerY = Math.round(Math.max(122, Math.min(barTopLimit - 32, height * 0.43)));

    // Draw dynamic Unlimited Context Words (compact ellipsis chip when exceeding visible rows) cleanly above candidate cards
    const totalCtxCount = prefixTokens.length;
    const maxVisibleCtx = height < 310 ? 5 : 7;
    const shownContext =
      totalCtxCount > maxVisibleCtx
        ? [`+${totalCtxCount - (maxVisibleCtx - 1)} earlier`, ...prefixTokens.slice(-(maxVisibleCtx - 1))]
        : prefixTokens;
    const isDenseCtx = shownContext.length >= 4;
    const pillPadY = isDenseCtx ? (height < 310 ? 8 : 11) : 18;
    const ctxTopMargin = 88;
    const maxStackH = Math.max(76, barTopLimit - 24 - ctxTopMargin);
    const pillSpacingY = isDenseCtx
      ? Math.min(32, Math.max(20, Math.floor(maxStackH / Math.max(1, shownContext.length))))
      : Math.min(44, Math.max(32, Math.floor(maxStackH / Math.max(1, shownContext.length))));
    const halfSpan = ((shownContext.length - 1) * pillSpacingY) / 2;
    const maxCenterForBottom = barTopLimit - 28 - halfSpan;
    const minCenterForTop = ctxTopMargin + halfSpan;
    const safeMidY = Math.round(
      Math.max(minCenterForTop, Math.min(centerY, maxCenterForBottom))
    );
    const firstCtxY = safeMidY - halfSpan;

    const activeOrderNum = step.orderUsed || totalCtxCount;
    const cycleTag =
      step.targetOrder && step.targetOrder !== activeOrderNum
        ? `CYCLE ${step.targetOrder}-GRAM · CONTEXT (${totalCtxCount})`
        : `${totalCtxCount}-GRAM CONTEXT WORDS`;

    ctx.save();
    let cyFont = 10.5;
    ctx.font = `700 ${cyFont}px "JetBrains Mono", Consolas, monospace`;
    let cyW = ctx.measureText(cycleTag).width;
    const maxCyAvail = Math.max(100, Math.round(width * 0.56));
    if (cyW > maxCyAvail) {
      cyFont = Math.max(8, Math.floor((cyFont * maxCyAvail) / cyW * 10) / 10);
      ctx.font = `700 ${cyFont}px "JetBrains Mono", Consolas, monospace`;
      cyW = ctx.measureText(cycleTag).width;
    }
    const minLeftCenter = Math.ceil(cyW / 2) + 10;
    const cycleTagX = Math.max(minLeftCenter, leftCenterX);
    ctx.fillStyle = '#ff8a82';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'bottom';
    ctx.fillText(cycleTag, cycleTagX, Math.round(firstCtxY - (isDenseCtx ? 13 : 18)));
    ctx.restore();

    let maxLeftEdge = leftCenterX + 50;
    let maxPillBottom = centerY + 20;
    const contextAnchors = [];
    for (let i = 0; i < shownContext.length; i++) {
      const py = Math.round(firstCtxY + i * pillSpacingY);
      const box = drawSharpWordPill(ctx, leftCenterX, py, shownContext[i], {
        stroke: '#ff453a',
        fontSize: isDenseCtx ? (height < 310 ? 11.5 : 13) : shownContext.length > 2 ? 14.5 : 16,
        padY: pillPadY,
        padX: isDenseCtx ? 20 : 32,
        highlight: phase === 'predict',
        minWidth: isDenseCtx ? 84 : 96,
      });
      if (box.right > maxLeftEdge) maxLeftEdge = box.right;
      if (box.bottom > maxPillBottom) maxPillBottom = box.bottom;
      contextAnchors.push({ x: box.right, y: py });
    }

    // Draw Target / Predicted Word Pill on Right (status badge sits cleanly above at y=52)
    let rightBox;
    if (phase === 'predict') {
      rightBox = drawSharpWordPill(ctx, rightCenterX, centerY, beforeWord, {
        stroke: '#ffd60a',
        fontSize: 18,
        highlight: true,
        minWidth: 112,
        stageWidth: width,
      });
    } else if (phase === 'penalize') {
      rightBox = drawSharpWordPill(ctx, rightCenterX, centerY, beforeWord, {
        stroke: '#ff453a',
        textColor: '#ffb4ae',
        fill: '#190808',
        fontSize: 18,
        strikeThrough: true,
        highlight: true,
        minWidth: 112,
        stageWidth: width,
      });
    } else {
      rightBox = drawSharpWordPill(ctx, rightCenterX, centerY, targetWord, {
        stroke: '#30d158',
        textColor: '#ffffff',
        fill: '#07140b',
        fontSize: 18,
        highlight: true,
        minWidth: 112,
        stageWidth: width,
      });
    }

    // Crisp connecting tracks between every context word pill & the right target word pill
    const endX = Math.round(rightBox.left - 8);
    ctx.save();
    ctx.lineWidth = 2;
    ctx.strokeStyle =
      phase === 'penalize'
        ? 'rgba(255, 69, 58, 0.72)'
        : phase === 'predict'
          ? 'rgba(255, 255, 255, 0.42)'
          : 'rgba(48, 209, 88, 0.62)';

    for (let i = 0; i < contextAnchors.length; i++) {
      const a = contextAnchors[i];
      ctx.beginPath();
      ctx.moveTo(Math.round(a.x + 6), a.y);
      ctx.lineTo(endX, centerY);
      ctx.stroke();
    }

    // Directional crisp arrowhead at target end
    const arrowDir = phase === 'penalize' ? -1 : 1;
    const tipX = phase === 'penalize' ? Math.round(maxLeftEdge + 8) : endX;
    const tipY = phase === 'penalize' ? contextAnchors[0].y : centerY;
    ctx.fillStyle =
      phase === 'penalize' ? '#ff9f0a' : phase === 'predict' ? '#ffffff' : '#30d158';
    ctx.beginPath();
    ctx.moveTo(tipX, tipY);
    ctx.lineTo(tipX - arrowDir * 8, tipY - 5);
    ctx.lineTo(tipX - arrowDir * 8, tipY + 5);
    ctx.closePath();
    ctx.fill();
    ctx.restore();

    // Animated signal dot along primary track
    if (anim) {
      const midAnchor = contextAnchors[Math.floor(contextAnchors.length / 2)] || contextAnchors[0];
      const sx = Math.round(midAnchor.x + 8);
      const sy = midAnchor.y;
      const ex = endX - 6;
      const ey = centerY;

      if (phase === 'predict') {
        const t = Math.min(1, elapsed / (anim.predictDur || 240));
        drawCrispPulseBead(ctx, sx + (ex - sx) * t, sy + (ey - sy) * t, 5.5, '#ffffff');
      } else if (phase === 'penalize') {
        const t = Math.min(1, elapsed / (anim.penalizeDur || 280));
        const px = ex + (sx - ex) * t;
        const py = ey + (sy - ey) * t;
        drawCrispPulseBead(ctx, px, py, 6, '#ff9f0a');

        ctx.save();
        ctx.font = '700 12px "JetBrains Mono", Consolas, monospace';
        ctx.fillStyle = '#ff9f0a';
        ctx.textAlign = 'center';
        ctx.fillText('← PENALIZE', Math.round((sx + ex) / 2), Math.round(Math.min(sy, ey) - 18));
        ctx.restore();
      } else if (phase === 'correct') {
        const t = Math.min(1, elapsed / (anim.correctDur || 240));
        drawCrispPulseBead(ctx, sx + (ex - sx) * t, sy + (ey - sy) * t, 5.5, '#30d158');
      }
    }

    // Bottom Word Probability Ranking Chips (Crisp high-contrast words + meters)
    const candidates = step.candidates || [];
    if (candidates.length > 0) {
      const topC = candidates.slice(0, 5);
      const barTopY = Math.round(
        Math.min(height - 44, Math.max(centerY + 56, maxPillBottom + 24, height * 0.72))
      );

      ctx.save();
      ctx.font = '700 11px "JetBrains Mono", Consolas, monospace';
      ctx.textAlign = 'center';
      ctx.fillStyle = 'rgba(255, 255, 255, 0.56)';
      ctx.fillText('CANDIDATE NEXT-WORD WEIGHTS', Math.round(width / 2), barTopY - 14);

      const chipW = Math.min(138, Math.max(88, Math.floor((width - 72) / topC.length) - 10));
      const gap = 10;
      const totalRowW = topC.length * chipW + (topC.length - 1) * gap;
      const startX = Math.round((width - totalRowW) / 2);

      for (let i = 0; i < topC.length; i++) {
        const c = topC[i];
        const cx = startX + i * (chipW + gap) + 0.5;
        const cy = barTopY + 0.5;
        const isWin = i === 0;
        const frac = Math.min(1, Math.max(0.06, (c.pct || 0) / 100));

        drawRoundedRectPath(ctx, cx, cy, chipW, 38, 8);
        ctx.fillStyle = isWin ? '#09140d' : '#0b0c10';
        ctx.fill();
        ctx.lineWidth = isWin ? 1.5 : 1;
        ctx.strokeStyle = isWin ? '#30d158' : 'rgba(255, 255, 255, 0.2)';
        ctx.stroke();

        // Progress bar along bottom inside chip
        const meterW = Math.max(6, Math.round((chipW - 10) * frac));
        drawRoundedRectPath(ctx, cx + 5, cy + 28, meterW, 5, 2.5);
        ctx.fillStyle = isWin ? '#30d158' : '#0a84ff';
        ctx.fill();

        ctx.fillStyle = '#ffffff';
        ctx.textAlign = 'left';
        ctx.textBaseline = 'middle';
        ctx.font = '700 12.5px "Inter", "Segoe UI", sans-serif';
        const wordClip = c.token.length > 9 ? `${c.token.slice(0, 8)}..` : c.token;
        ctx.fillText(wordClip, Math.round(cx + 8), Math.round(cy + 14));

        ctx.fillStyle = isWin ? '#30d158' : '#64b5ff';
        ctx.textAlign = 'right';
        ctx.font = '700 11.5px "JetBrains Mono", Consolas, monospace';
        ctx.fillText(`${c.pct}%`, Math.round(cx + chipW - 8), Math.round(cy + 14));
      }
      ctx.restore();
    }
  }

  return {
    computeEffectiveDpr,
    renderNeuralFrame,
    renderChatbotFrame,
  };
});
