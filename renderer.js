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
   * Ensures backing buffer uses at least 2x pixel density (up to 3x) so lines,
   * hollow neuron circles, and text stay razor-sharp even on 1x / 1.25x Windows scaling.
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

  function snapCoord(v) {
    return Math.round(v * 2) / 2;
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

  /** Crisp luminous pulse dot using double concentric circle instead of blurry shadowBlur. */
  function drawCrispPulseBead(ctx, x, y, r, color) {
    const px = snapCoord(x);
    const py = snapCoord(y);
    ctx.save();
    ctx.beginPath();
    ctx.arc(px, py, r * 2.1, 0, Math.PI * 2);
    ctx.fillStyle = color;
    ctx.globalAlpha = 0.24;
    ctx.fill();

    ctx.beginPath();
    ctx.arc(px, py, r, 0, Math.PI * 2);
    ctx.globalAlpha = 1;
    ctx.fill();
    ctx.restore();
  }

  /**
   * Renders a sharp HiDPI 2D frame of the Neural Network canvas.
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
    ctx.fillStyle = '#000000';
    ctx.fillRect(0, 0, width, height);

    if (!weights || !nodes.length) return;

    const numLayers = nodes.length;
    const showAllWeights = showWeightsBias && edges.length <= 48;

    const isHighlighted = (edge) =>
      hoverNode &&
      ((edge.layer === hoverNode.layer && edge.fromIdx === hoverNode.index) ||
        (edge.layer + 1 === hoverNode.layer && edge.toIdx === hoverNode.index));

    // 1. Sharp connection lines
    ctx.save();
    for (let e = 0; e < edges.length; e++) {
      const edge = edges[e];
      const w = weights[edge.layer]?.[edge.toIdx]?.[edge.fromIdx] ?? 0;
      const highlighted = isHighlighted(edge);

      ctx.beginPath();
      ctx.moveTo(snapCoord(edge.from.x), snapCoord(edge.from.y));
      ctx.lineTo(snapCoord(edge.to.x), snapCoord(edge.to.y));

      if (highlighted) {
        ctx.strokeStyle = 'rgba(255, 255, 255, 0.88)';
        ctx.globalAlpha = 1;
        ctx.lineWidth = 2.0;
      } else if (showWeightsBias) {
        const mag = Math.min(1, Math.abs(w) / 2.2);
        ctx.strokeStyle = w >= 0 ? NN_COLORS.edgePos : NN_COLORS.edgeNeg;
        ctx.globalAlpha = hoverNode ? 0.25 : 0.48 + mag * 0.46;
        ctx.lineWidth = 1.05 + mag * 1.35;
      } else {
        ctx.strokeStyle = NN_COLORS.edgeDefault;
        ctx.globalAlpha = hoverNode ? 0.22 : 1;
        ctx.lineWidth = 1.2;
      }
      ctx.stroke();
    }
    ctx.restore();

    // 2. Smooth 60fps+ signal pulses along edges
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
          const px = edge.from.x + (edge.to.x - edge.from.x) * localT;
          const py = edge.from.y + (edge.to.y - edge.from.y) * localT;
          drawCrispPulseBead(ctx, px, py, beadR, NN_COLORS.forwardPulse);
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
          const px = edge.from.x + (edge.to.x - edge.from.x) * localT;
          const py = edge.from.y + (edge.to.y - edge.from.y) * localT;
          drawCrispPulseBead(ctx, px, py, beadR, NN_COLORS.backwardPulse);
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
        const tx = Math.round(edge.from.x + (edge.to.x - edge.from.x) * edge.labelT);
        const ty = Math.round(edge.from.y + (edge.to.y - edge.from.y) * edge.labelT);

        const metrics = ctx.measureText(text);
        const boxW = Math.ceil(metrics.width + 8);
        const boxH = Math.ceil(weightFontSize + 5);

        ctx.fillStyle = '#000000';
        ctx.fillRect(tx - boxW / 2, ty - boxH / 2, boxW, boxH);
        ctx.strokeStyle = 'rgba(255, 255, 255, 0.14)';
        ctx.lineWidth = 0.75;
        ctx.strokeRect(tx - boxW / 2, ty - boxH / 2, boxW, boxH);

        ctx.fillStyle = highlighted ? '#ffffff' : w >= 0 ? '#a6d6ff' : '#ffaca6';
        ctx.fillText(text, tx, ty + 0.5);
      }
      ctx.restore();
    }

    // 4. Crisp Hollow Neuron Circles
    for (let l = 0; l < numLayers; l++) {
      const layerNodes = nodes[l];
      for (let i = 0; i < layerNodes.length; i++) {
        const node = layerNodes[i];
        const actualIdx = node.actualIndex !== undefined ? node.actualIndex : i;
        const nx = snapCoord(node.x);
        const ny = snapCoord(node.y);
        const isHovered = hoverNode && hoverNode.layer === l && hoverNode.index === actualIdx;
        const isPulsed = activeLayerPulse && activeLayerPulse.layer === l;

        ctx.save();
        if (isHovered || isPulsed) {
          ctx.beginPath();
          ctx.arc(nx, ny, radius + 3, 0, Math.PI * 2);
          ctx.strokeStyle = isPulsed ? activeLayerPulse.color : node.color;
          ctx.globalAlpha = 0.28;
          ctx.lineWidth = 2.5;
          ctx.stroke();
        }

        ctx.beginPath();
        ctx.arc(nx, ny, radius, 0, Math.PI * 2);
        ctx.strokeStyle = node.color;
        ctx.globalAlpha = 1;
        ctx.lineWidth = isHovered || isPulsed ? 3.0 : Math.min(2.4, Math.max(1.3, radius * 0.24));
        ctx.stroke();
        ctx.restore();

        if (showWeightsBias && l > 0 && radius >= 8 && biases && biases[l - 1]) {
          const b = biases[l - 1][actualIdx] ?? 0;
          const biasText = `b:${formatWeightText(b, precisionBits)}`;
          const biasFontSize = precisionBits >= 64 ? 8.5 : radius < 13 ? 9 : 10.5;
          ctx.save();
          ctx.font = `600 ${biasFontSize}px "JetBrains Mono", Consolas, monospace`;
          ctx.textAlign = 'center';
          ctx.textBaseline = 'top';
          ctx.fillStyle = '#d1d1d6';
          ctx.fillText(biasText, nx, Math.round(ny + radius + (radius < 13 ? 3 : 5)));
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
      ctx.font = `700 11px "JetBrains Mono", Consolas, monospace`;
      ctx.fillStyle = tagColor;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'bottom';
      ctx.fillText(tagText, x, Math.round(top - 8));
    }

    ctx.restore();
    return { w, h, left, top, right: left + w, centerY: y };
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
    ctx.font = '700 11.5px "JetBrains Mono", Consolas, monospace';
    const hdrW = Math.min(width - 32, Math.max(260, ctx.measureText(headerMsg).width + 32));
    const hdrX = Math.round(width / 2 - hdrW / 2) + 0.5;
    drawRoundedRectPath(ctx, hdrX, 14.5, hdrW, 26, 999);
    ctx.fillStyle = '#0c0c10';
    ctx.fill();
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.16)';
    ctx.lineWidth = 1;
    ctx.stroke();

    ctx.fillStyle = 'rgba(255, 255, 255, 0.85)';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(headerMsg, Math.round(width / 2), 28);
    ctx.restore();

    if (!step) {
      drawSharpWordPill(ctx, width / 2, height * 0.44, 'Context Words → Next Word', {
        stroke: '#30d158',
        fontSize: 16,
        tagText: 'NO NEURAL NETWORK · WORD TOKEN PREDICTION + PENALTY',
        tagColor: '#aeaeb2',
        highlight: true,
      });
      return;
    }

    const prefixTokens =
      Array.isArray(step.prefixTokens) && step.prefixTokens.length > 0 ? step.prefixTokens : ['...'];
    const beforeWord = step.beforePredicted || '(none)';
    const targetWord = step.targetToken || step.afterPredicted || '(none)';
    const phase = anim ? anim.phase : step.hit === false ? 'idle_corrected' : 'idle_hit';
    const elapsed = anim ? Math.max(0, (now || performance.now()) - (anim.localStartTime || 0)) : 0;

    const leftCenterX = Math.round(Math.max(115, width * 0.25));
    const rightCenterX = Math.round(Math.min(width - 125, width * 0.74));
    const centerY = Math.round(Math.max(122, height * 0.43));

    // Draw Context Words (capped up to 5 previous words) as razor-sharp word chips on the left
    const shownContext = prefixTokens.slice(-5);
    const isDenseCtx = shownContext.length >= 4;
    const barTopLimit = Math.round(Math.max(centerY + 58, height * 0.72));
    const maxStackH = Math.max(110, barTopLimit - 82);
    const pillSpacingY = isDenseCtx
      ? Math.min(34, Math.max(26, Math.floor(maxStackH / Math.max(1, shownContext.length))))
      : Math.min(46, Math.max(36, Math.floor((height * 0.34) / Math.max(1, shownContext.length))));
    const safeMidY = isDenseCtx
      ? Math.round(Math.max(66 + ((shownContext.length - 1) * pillSpacingY) / 2, Math.min(centerY, barTopLimit - 36 - ((shownContext.length - 1) * pillSpacingY) / 2)))
      : centerY;
    const firstCtxY = safeMidY - ((shownContext.length - 1) * pillSpacingY) / 2;

    const activeOrderNum = step.orderUsed || shownContext.length;
    const cycleTag =
      step.targetOrder && step.targetOrder !== activeOrderNum
        ? `CYCLE ${step.targetOrder}-GRAM · CONTEXT (${shownContext.length})`
        : `${shownContext.length}-GRAM CONTEXT WORDS`;

    ctx.save();
    ctx.font = '700 10.5px "JetBrains Mono", Consolas, monospace';
    ctx.fillStyle = '#ff8a82';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'bottom';
    ctx.fillText(cycleTag, leftCenterX, Math.round(firstCtxY - (isDenseCtx ? 18 : 24)));
    ctx.restore();

    let maxLeftEdge = leftCenterX + 50;
    const contextAnchors = [];
    for (let i = 0; i < shownContext.length; i++) {
      const py = Math.round(firstCtxY + i * pillSpacingY);
      const box = drawSharpWordPill(ctx, leftCenterX, py, shownContext[i], {
        stroke: '#ff453a',
        fontSize: isDenseCtx ? 13 : shownContext.length > 2 ? 14.5 : 16,
        padY: isDenseCtx ? 12 : 20,
        padX: isDenseCtx ? 24 : 32,
        highlight: phase === 'predict',
        minWidth: isDenseCtx ? 88 : 96,
      });
      if (box.right > maxLeftEdge) maxLeftEdge = box.right;
      contextAnchors.push({ x: box.right, y: py });
    }

    // Draw Target / Predicted Word Pill on Right
    let rightBox;
    if (phase === 'predict') {
      rightBox = drawSharpWordPill(ctx, rightCenterX, centerY, beforeWord, {
        stroke: '#ffd60a',
        fontSize: 18,
        tagText: 'PREDICTING NEXT WORD',
        tagColor: '#ffd60a',
        highlight: true,
        minWidth: 118,
      });
    } else if (phase === 'penalize') {
      rightBox = drawSharpWordPill(ctx, rightCenterX, centerY, beforeWord, {
        stroke: '#ff453a',
        textColor: '#ffb4ae',
        fill: '#190808',
        fontSize: 18,
        tagText: `WRONG (EXPECT "${targetWord}") · PENALIZING`,
        tagColor: '#ff5a50',
        strikeThrough: true,
        highlight: true,
        minWidth: 118,
      });
    } else {
      const tagLabel =
        step.hit === false
          ? `PENALIZED "${beforeWord}" → CORRECT WORD ✓`
          : 'RIGHT WORD MATCHED ✓ (+REWARD)';
      rightBox = drawSharpWordPill(ctx, rightCenterX, centerY, targetWord, {
        stroke: '#30d158',
        textColor: '#ffffff',
        fill: '#07140b',
        fontSize: 18,
        tagText: tagLabel,
        tagColor: '#30d158',
        highlight: true,
        minWidth: 118,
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
      const barTopY = Math.round(Math.max(centerY + 62, height * 0.72));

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
