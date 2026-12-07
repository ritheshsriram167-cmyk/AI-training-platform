(function (root, factory) {
  if (typeof module === 'object' && module.exports) {
    module.exports = factory();
  } else {
    root.NeuralCore = factory();
  }
})(typeof globalThis !== 'undefined' ? globalThis : this, function () {
  'use strict';

  function sigmoid(z) {
    if (z < -45) return 0;
    if (z > 45) return 1;
    return 1 / (1 + Math.exp(-z));
  }

  function tanhAct(z) {
    if (z < -20) return -1;
    if (z > 20) return 1;
    return Math.tanh(z);
  }

  function isNumericList(raw) {
    const trimmed = String(raw || '').trim();
    if (!trimmed) return false;
    const parts = trimmed.split(/[\s,;]+/).filter(Boolean);
    return parts.length > 0 && parts.every((p) => /^-?\d+(\.\d+)?$/.test(p));
  }

  function parseNumericList(raw) {
    return String(raw)
      .trim()
      .split(/[\s,;]+/)
      .filter(Boolean)
      .map(Number);
  }

  function roundVec(vec, digits = 3) {
    const factor = Math.pow(10, digits);
    return vec.map((v) => Math.round(v * factor) / factor);
  }

  function hashTokenScalar(token) {
    let hash = 2166136261;
    for (let i = 0; i < token.length; i++) {
      hash ^= token.charCodeAt(i);
      hash = Math.imul(hash, 16777619);
    }
    const unit = (hash >>> 0) / 4294967295;
    return 0.06 + unit * 0.88;
  }

  function tokenizeText(raw) {
    const trimmed = String(raw ?? '').trim();
    if (!trimmed) return [];
    if (isNumericList(trimmed)) {
      return trimmed.split(/[\s,;]+/).filter(Boolean);
    }
    const matches = trimmed.toLowerCase().match(/[a-z0-9']+|[^\s\w]/g);
    return matches ? matches : [trimmed.toLowerCase()];
  }

  function encodeSingleWordChars(word, targetDim, isTarget) {
    const vector = new Array(targetDim).fill(0);
    const charBreakdown = [];
    const normalized = word.toLowerCase();

    for (let i = 0; i < normalized.length; i++) {
      const code = normalized.charCodeAt(i);
      let val;
      if (code >= 97 && code <= 122) {
        val = 0.08 + ((code - 97) / 25) * 0.84;
      } else if (code >= 48 && code <= 57) {
        val = 0.08 + ((code - 48) / 9) * 0.84;
      } else {
        val = 0.08 + (((code * 31) % 97) / 96) * 0.84;
      }
      charBreakdown.push({
        char: word[i],
        code,
        num: Math.round(val * 1000) / 1000,
      });
    }

    if (charBreakdown.length <= targetDim) {
      for (let i = 0; i < targetDim; i++) {
        if (i < charBreakdown.length) {
          vector[i] = charBreakdown[i].num;
        } else {
          vector[i] = isTarget ? 0.08 : 0.0;
        }
      }
      if (isTarget && charBreakdown.length < targetDim) {
        vector[targetDim - 1] = 0.08 + ((normalized.length % 10) / 10) * 0.25;
      }
    } else {
      const acc = new Array(targetDim).fill(0);
      const weights = new Array(targetDim).fill(0);
      for (let i = 0; i < charBreakdown.length; i++) {
        const slot = i % targetDim;
        const mix = ((i + 1) * 0.37) % 1;
        const shifted = 0.08 + (((charBreakdown[i].num + mix) % 1) * 0.84);
        const w = 1 + i / charBreakdown.length;
        acc[slot] += shifted * w;
        weights[slot] += w;
      }
      for (let s = 0; s < targetDim; s++) {
        const rawSlot = weights[s] > 0 ? acc[s] / weights[s] : 0.5;
        vector[s] = Math.min(0.94, Math.max(0.06, rawSlot));
      }
    }

    return { vector, charBreakdown };
  }

  /**
   * Tokenizes and encodes text or numeric input into a fixed-length vector of size `dim`.
   */
  function encodeTextToVector(raw, dim, options = {}) {
    const { isTarget = false } = options;
    const targetDim = Math.max(1, Number(dim) || 1);
    const trimmed = String(raw ?? '').trim();

    if (!trimmed) {
      return {
        vector: new Array(targetDim).fill(isTarget ? 0.5 : 0),
        mode: 'empty',
        tokens: [],
        tokenNumbers: [],
      };
    }

    const tokens = tokenizeText(trimmed);

    if (isNumericList(trimmed)) {
      const nums = parseNumericList(trimmed);
      const vector = new Array(targetDim).fill(0);
      for (let i = 0; i < targetDim; i++) {
        let v = i < nums.length ? nums[i] : 0;
        if (isTarget) {
          if (v < 0 || v > 1) {
            v = sigmoid(v);
          }
          v = Math.min(0.98, Math.max(0.02, v));
        } else if (Math.abs(v) > 1) {
          v = tanhAct(v / 10);
        }
        vector[i] = v;
      }
      return {
        vector: roundVec(vector, 4),
        mode: 'numeric',
        tokens,
        tokenNumbers: roundVec(nums, 4),
      };
    }

    const tokenNumbers = tokens.map((tok) => Math.round(hashTokenScalar(tok) * 10000) / 10000);
    let vector;

    if (tokens.length <= 1) {
      const wordRes = encodeSingleWordChars(tokens[0] || trimmed, targetDim, isTarget);
      vector = wordRes.vector;
    } else {
      vector = new Array(targetDim).fill(isTarget ? 0.08 : 0.0);
      if (tokens.length <= targetDim) {
        for (let i = 0; i < tokens.length; i++) {
          vector[i] = tokenNumbers[i];
        }
      } else {
        const acc = new Array(targetDim).fill(0);
        const weights = new Array(targetDim).fill(0);
        for (let i = 0; i < tokenNumbers.length; i++) {
          const slot = i % targetDim;
          const posMix = ((i + 1) * 0.29) % 1;
          const val = 0.06 + (((tokenNumbers[i] + posMix) % 1) * 0.88);
          const w = 1 + i / tokenNumbers.length;
          acc[slot] += val * w;
          weights[slot] += w;
        }
        for (let s = 0; s < targetDim; s++) {
          const avg = weights[s] > 0 ? acc[s] / weights[s] : 0.5;
          vector[s] = Math.min(0.94, Math.max(0.06, avg));
        }
      }
    }

    if (isTarget) {
      let hash = 2166136261;
      const norm = trimmed.toLowerCase();
      for (let i = 0; i < norm.length; i++) {
        hash ^= norm.charCodeAt(i);
        hash = Math.imul(hash, 16777619);
      }
      for (let s = 0; s < targetDim; s++) {
        const h = ((hash >>> ((s * 7) % 24)) & 0xff) / 255;
        const blended = vector[s] * 0.72 + (0.08 + h * 0.84) * 0.28;
        vector[s] = Math.min(0.94, Math.max(0.06, blended));
      }
    }

    return {
      vector: roundVec(vector, 4),
      mode: 'text',
      tokens,
      tokenNumbers,
    };
  }

  class NeuralNetwork {
    constructor(layerSizes, precisionBits = 16) {
      this.precisionBits = getPrecisionSpec(precisionBits).bits;
      this.setArchitecture(layerSizes);
    }

    setArchitecture(layerSizes) {
      if (!Array.isArray(layerSizes) || layerSizes.length < 2) {
        throw new Error('Neural network requires at least input and output layers.');
      }
      this.layerSizes = layerSizes.map((n) => Math.max(1, Math.floor(Number(n) || 1)));
      this.masterWeights = [];
      this.masterBiases = [];
      this.weights = [];
      this.biases = [];
      this.initParameters();
    }

    initParameters() {
      this.masterWeights = [];
      this.masterBiases = [];
      this.weights = [];
      this.biases = [];
      this.mW = [];
      this.vW = [];
      this.mB = [];
      this.vB = [];
      this.adamStep = 0;

      for (let l = 0; l < this.layerSizes.length - 1; l++) {
        const inSize = this.layerSizes[l];
        const outSize = this.layerSizes[l + 1];
        const scale = Math.sqrt(2 / (inSize + outSize));
        const wMat = [];
        const bVec = [];
        const mwMat = [];
        const vwMat = [];
        const mbVec = [];
        const vbVec = [];
        for (let j = 0; j < outSize; j++) {
          const row = [];
          const mRow = [];
          const vRow = [];
          for (let i = 0; i < inSize; i++) {
            row.push((Math.random() * 2 - 1) * scale);
            mRow.push(0);
            vRow.push(0);
          }
          wMat.push(row);
          mwMat.push(mRow);
          vwMat.push(vRow);
          bVec.push((Math.random() * 2 - 1) * 0.25);
          mbVec.push(0);
          vbVec.push(0);
        }
        this.masterWeights.push(wMat);
        this.masterBiases.push(bVec);
        this.mW.push(mwMat);
        this.vW.push(vwMat);
        this.mB.push(mbVec);
        this.vB.push(vbVec);
      }

      this.applyPrecision(this.precisionBits);
    }

    setPrecision(bits) {
      this.precisionBits = getPrecisionSpec(bits).bits;
      this.applyPrecision(this.precisionBits);
    }

    applyPrecision(bits = this.precisionBits) {
      const activeBits = getPrecisionSpec(bits).bits;
      this.precisionBits = activeBits;
      this.weights = this.masterWeights.map((mat) =>
        mat.map((row) => row.map((w) => quantizeValue(w, activeBits)))
      );
      this.biases = this.masterBiases.map((vec) =>
        vec.map((b) => quantizeValue(b, activeBits))
      );
    }

    static fromExport(modelData) {
      const sizes = modelData.architecture?.layerSizes || modelData.layerSizes;
      const bits = Number(modelData.precision?.bits) || 16;
      const nn = new NeuralNetwork(sizes, bits);
      if (
        Array.isArray(modelData.weights) &&
        Array.isArray(modelData.biases) &&
        modelData.weights.length === nn.masterWeights.length &&
        modelData.biases.length === nn.masterBiases.length
      ) {
        nn.masterWeights = modelData.weights.map((mat) => mat.map((row) => row.map(Number)));
        nn.masterBiases = modelData.biases.map((vec) => vec.map(Number));
        nn.applyPrecision(bits);
      }
      return nn;
    }

    forwardWithParams(inputVector, weightMatrices, biasVectors) {
      const expectedIn = this.layerSizes[0];
      const a0 = new Array(expectedIn).fill(0);
      for (let i = 0; i < expectedIn; i++) {
        a0[i] = Number(inputVector[i]) || 0;
      }

      const activations = [a0];
      const numWeightLayers = weightMatrices.length;

      for (let l = 0; l < numWeightLayers; l++) {
        const prev = activations[l];
        const wMat = weightMatrices[l];
        const bVec = biasVectors[l];
        const isOutput = l === numWeightLayers - 1;
        const next = new Array(wMat.length);

        for (let j = 0; j < wMat.length; j++) {
          let sum = Number(bVec[j]) || 0;
          const row = wMat[j];
          for (let i = 0; i < prev.length; i++) {
            sum += row[i] * prev[i];
          }
          if (!Number.isFinite(sum)) sum = 0;
          next[j] = isOutput ? sigmoid(sum) : tanhAct(sum);
        }
        activations.push(next);
      }

      return {
        activations,
        output: activations[activations.length - 1],
      };
    }

    forward(inputVector) {
      return this.forwardWithParams(inputVector, this.weights, this.biases);
    }

    trainStep(inputVector, targetVector, learningRate = 0.05, skipQuantize = false) {
      const { activations } = this.forwardWithParams(
        inputVector,
        this.masterWeights,
        this.masterBiases
      );
      const numWeightLayers = this.masterWeights.length;
      const deltas = new Array(numWeightLayers);

      const outLayerIdx = numWeightLayers - 1;
      const outAct = activations[activations.length - 1];
      const outDelta = new Array(outAct.length);
      let mse = 0;

      for (let j = 0; j < outAct.length; j++) {
        const rawT = Number(targetVector?.[j]);
        const target = Number.isFinite(rawT) ? rawT : 0;
        const err = outAct[j] - target;
        mse += err * err;
        outDelta[j] = err;
      }
      mse /= Math.max(1, outAct.length);
      deltas[outLayerIdx] = outDelta;

      for (let l = outLayerIdx - 1; l >= 0; l--) {
        const nextW = this.masterWeights[l + 1];
        const nextDelta = deltas[l + 1];
        const curAct = activations[l + 1];
        const curDelta = new Array(curAct.length);

        for (let i = 0; i < curAct.length; i++) {
          let sum = 0;
          for (let j = 0; j < nextDelta.length; j++) {
            sum += nextW[j][i] * nextDelta[j];
          }
          curDelta[i] = sum * (1 - curAct[i] * curAct[i]);
        }
        deltas[l] = curDelta;
      }

      this.adamStep += 1;
      const beta1 = 0.9;
      const beta2 = 0.999;
      const eps = 1e-8;
      const b1Corr = 1 - Math.pow(beta1, this.adamStep);
      const b2Corr = 1 - Math.pow(beta2, this.adamStep);

      for (let l = 0; l < numWeightLayers; l++) {
        const prevAct = activations[l];
        const delta = deltas[l];
        const wMat = this.masterWeights[l];
        const bVec = this.masterBiases[l];
        const mwMat = this.mW[l];
        const vwMat = this.vW[l];
        const mbVec = this.mB[l];
        const vbVec = this.vB[l];

        for (let j = 0; j < wMat.length; j++) {
          const gb = delta[j];
          mbVec[j] = beta1 * mbVec[j] + (1 - beta1) * gb;
          vbVec[j] = beta2 * vbVec[j] + (1 - beta2) * gb * gb;
          const mbHat = mbVec[j] / b1Corr;
          const vbHat = vbVec[j] / b2Corr;
          bVec[j] -= (learningRate * mbHat) / (Math.sqrt(vbHat) + eps);

          for (let i = 0; i < prevAct.length; i++) {
            const gw = gb * prevAct[i];
            mwMat[j][i] = beta1 * mwMat[j][i] + (1 - beta1) * gw;
            vwMat[j][i] = beta2 * vwMat[j][i] + (1 - beta2) * gw * gw;
            const mwHat = mwMat[j][i] / b1Corr;
            const vwHat = vwMat[j][i] / b2Corr;
            wMat[j][i] -= (learningRate * mwHat) / (Math.sqrt(vwHat) + eps);
          }
        }
      }

      if (!skipQuantize) {
        this.applyPrecision(this.precisionBits);
      }

      return {
        mse,
        rmse: Math.sqrt(mse),
        output: outAct,
      };
    }

    resetAdamState() {
      this.adamStep = 0;
      this.mW = this.masterWeights.map((mat) => mat.map((row) => new Array(row.length).fill(0)));
      this.vW = this.masterWeights.map((mat) => mat.map((row) => new Array(row.length).fill(0)));
      this.mB = this.masterBiases.map((vec) => new Array(vec.length).fill(0));
      this.vB = this.masterBiases.map((vec) => new Array(vec.length).fill(0));
    }

    exportAdamState() {
      return {
        mW: this.mW,
        vW: this.vW,
        mB: this.mB,
        vB: this.vB,
        adamStep: this.adamStep,
      };
    }

    importAdamState(adamState) {
      if (!adamState) return;
      if (Array.isArray(adamState.mW) && adamState.mW.length === this.masterWeights.length) {
        this.mW = adamState.mW;
        this.vW = adamState.vW;
        this.mB = adamState.mB;
        this.vB = adamState.vB;
        this.adamStep = Number(adamState.adamStep) || 0;
      }
    }

    computeBatchGradients(pairs) {
      const numWeightLayers = this.masterWeights.length;
      const gradW = this.masterWeights.map((mat) => mat.map((row) => new Array(row.length).fill(0)));
      const gradB = this.masterBiases.map((vec) => new Array(vec.length).fill(0));
      let totalMse = 0;
      const count = pairs.length;

      for (let p = 0; p < count; p++) {
        const pair = pairs[p];
        const { activations } = this.forwardWithParams(
          pair.inputVec,
          this.masterWeights,
          this.masterBiases
        );
        const deltas = new Array(numWeightLayers);
        const outLayerIdx = numWeightLayers - 1;
        const outAct = activations[activations.length - 1];
        const outDelta = new Array(outAct.length);
        let mse = 0;

        for (let j = 0; j < outAct.length; j++) {
          const rawT = Number(pair.targetVec?.[j]);
          const target = Number.isFinite(rawT) ? rawT : 0;
          const err = outAct[j] - target;
          mse += err * err;
          outDelta[j] = err;
        }
        totalMse += mse / Math.max(1, outAct.length);
        deltas[outLayerIdx] = outDelta;

        for (let l = outLayerIdx - 1; l >= 0; l--) {
          const nextW = this.masterWeights[l + 1];
          const nextDelta = deltas[l + 1];
          const curAct = activations[l + 1];
          const curDelta = new Array(curAct.length);

          for (let i = 0; i < curAct.length; i++) {
            let sum = 0;
            for (let j = 0; j < nextDelta.length; j++) {
              sum += nextW[j][i] * nextDelta[j];
            }
            curDelta[i] = sum * (1 - curAct[i] * curAct[i]);
          }
          deltas[l] = curDelta;
        }

        for (let l = 0; l < numWeightLayers; l++) {
          const prevAct = activations[l];
          const delta = deltas[l];
          const gWMat = gradW[l];
          const gBVec = gradB[l];
          for (let j = 0; j < gWMat.length; j++) {
            const d = delta[j];
            gBVec[j] += d;
            for (let i = 0; i < prevAct.length; i++) {
              gWMat[j][i] += d * prevAct[i];
            }
          }
        }
      }

      return { gradW, gradB, totalMse, count };
    }

    applyAccumulatedGradients(gradW, gradB, count, learningRate = 0.05, skipQuantize = false) {
      if (!count || count <= 0) return;
      const numWeightLayers = this.masterWeights.length;
      this.adamStep += 1;
      const beta1 = 0.9;
      const beta2 = 0.999;
      const eps = 1e-8;
      const b1Corr = 1 - Math.pow(beta1, this.adamStep);
      const b2Corr = 1 - Math.pow(beta2, this.adamStep);
      const invCount = 1 / count;

      for (let l = 0; l < numWeightLayers; l++) {
        const wMat = this.masterWeights[l];
        const bVec = this.masterBiases[l];
        const mwMat = this.mW[l];
        const vwMat = this.vW[l];
        const mbVec = this.mB[l];
        const vbVec = this.vB[l];
        const gWMat = gradW[l];
        const gBVec = gradB[l];

        for (let j = 0; j < wMat.length; j++) {
          const gb = gBVec[j] * invCount;
          mbVec[j] = beta1 * mbVec[j] + (1 - beta1) * gb;
          vbVec[j] = beta2 * vbVec[j] + (1 - beta2) * gb * gb;
          const mbHat = mbVec[j] / b1Corr;
          const vbHat = vbVec[j] / b2Corr;
          bVec[j] -= (learningRate * mbHat) / (Math.sqrt(vbHat) + eps);

          for (let i = 0; i < wMat[j].length; i++) {
            const gw = gWMat[j][i] * invCount;
            mwMat[j][i] = beta1 * mwMat[j][i] + (1 - beta1) * gw;
            vwMat[j][i] = beta2 * vwMat[j][i] + (1 - beta2) * gw * gw;
            const mwHat = mwMat[j][i] / b1Corr;
            const vwHat = vwMat[j][i] / b2Corr;
            wMat[j][i] -= (learningRate * mwHat) / (Math.sqrt(vwHat) + eps);
          }
        }
      }

      if (!skipQuantize) {
        this.applyPrecision(this.precisionBits);
      }
    }

    trainBatch(pairs, epochs = 60, learningRate = 0.05) {
      if (!Array.isArray(pairs) || pairs.length === 0) return null;
      let lastLoss = 0;
      for (let e = 0; e < epochs; e++) {
        let totalMse = 0;
        for (let p = 0; p < pairs.length; p++) {
          const res = this.trainStep(pairs[p].inputVec, pairs[p].targetVec, learningRate, true);
          totalMse += res.mse;
        }
        lastLoss = totalMse / pairs.length;
      }
      this.applyPrecision(this.precisionBits);
      return {
        mse: lastLoss,
        rmse: Math.sqrt(lastLoss),
      };
    }
  }

  const VALIDATION_TOLERANCES = {
    strict: { rmse: 0.08, maxDiff: 0.12, numericRmse: 0.08, numericMax: 0.1 },
    standard: { rmse: 0.15, maxDiff: 0.22, numericRmse: 0.14, numericMax: 0.16 },
    relaxed: { rmse: 0.22, maxDiff: 0.32, numericRmse: 0.2, numericMax: 0.26 },
  };

  function decodeOutput(outputVec, vocabEntries, expectedRaw, outputDim, options = {}) {
    const tol = VALIDATION_TOLERANCES[options.tolerance] || VALIDATION_TOLERANCES.standard;
    const rounded = roundVec(outputVec, 3);
    const trimmedExpected = String(expectedRaw ?? '').trim();

    if (trimmedExpected && isNumericList(trimmedExpected)) {
      const targetInfo = encodeTextToVector(trimmedExpected, outputDim, { isTarget: true });
      let sumSq = 0;
      let maxDiff = 0;
      for (let i = 0; i < outputDim; i++) {
        const diff = Math.abs(outputVec[i] - targetInfo.vector[i]);
        sumSq += diff * diff;
        if (diff > maxDiff) maxDiff = diff;
      }
      const rmse = Math.sqrt(sumSq / Math.max(1, outputDim));
      const isCorrect = maxDiff <= tol.numericMax && rmse <= tol.numericRmse;
      return {
        predictedLabel: `[${rounded.join(', ')}]`,
        rawVector: rounded,
        rmse: Math.round(rmse * 1000) / 1000,
        hasExpected: true,
        isCorrect,
      };
    }

    let bestEntry = null;
    let bestRmse = Infinity;
    let bestMaxDiff = Infinity;

    for (const entry of vocabEntries) {
      if (!entry || !Array.isArray(entry.targetVec) || entry.targetVec.length !== outputDim) continue;
      let sumSq = 0;
      let maxDiff = 0;
      for (let i = 0; i < outputDim; i++) {
        const diff = Math.abs(outputVec[i] - entry.targetVec[i]);
        sumSq += diff * diff;
        if (diff > maxDiff) maxDiff = diff;
      }
      const rmse = Math.sqrt(sumSq / Math.max(1, outputDim));
      if (rmse < bestRmse) {
        bestRmse = rmse;
        bestMaxDiff = maxDiff;
        bestEntry = entry;
      }
    }

    const confidentMatch = Boolean(bestEntry && bestRmse <= tol.rmse && bestMaxDiff <= tol.maxDiff);
    const predictedLabel = confidentMatch
      ? bestEntry.outputRaw
      : bestEntry
        ? `Uncertain (near "${bestEntry.outputRaw}")`
        : `[${rounded.join(', ')}]`;

    let isCorrect = null;
    const hasExpected = Boolean(trimmedExpected);
    if (hasExpected) {
      const targetInfo = encodeTextToVector(trimmedExpected, outputDim, { isTarget: true });
      let expSq = 0;
      let expMax = 0;
      for (let i = 0; i < outputDim; i++) {
        const diff = Math.abs(outputVec[i] - targetInfo.vector[i]);
        expSq += diff * diff;
        if (diff > expMax) expMax = diff;
      }
      const expRmse = Math.sqrt(expSq / Math.max(1, outputDim));
      if (bestEntry) {
        isCorrect =
          confidentMatch &&
          bestEntry.outputRaw.trim().toLowerCase() === trimmedExpected.toLowerCase() &&
          expRmse <= tol.rmse;
      } else {
        isCorrect = expRmse <= tol.rmse && expMax <= tol.maxDiff;
      }
    }

    return {
      predictedLabel,
      rawVector: rounded,
      rmse: Number.isFinite(bestRmse) ? Math.round(bestRmse * 1000) / 1000 : null,
      hasExpected,
      isCorrect,
    };
  }

  function splitDatasetForValidation(pairs, splitMode = 'all') {
    if (!Array.isArray(pairs) || pairs.length === 0) {
      return { trainPairs: [], valPairs: [] };
    }
    if (splitMode === 'split-80-20' && pairs.length >= 2) {
      const valCount = Math.max(1, Math.round(pairs.length * 0.2));
      const splitIdx = pairs.length - valCount;
      return {
        trainPairs: pairs.slice(0, splitIdx),
        valPairs: pairs.slice(splitIdx),
      };
    }
    return {
      trainPairs: pairs.slice(),
      valPairs: pairs.slice(),
    };
  }

  function parseCsvLine(line) {
    const result = [];
    let current = '';
    let inQuotes = false;
    for (let i = 0; i < line.length; i++) {
      const ch = line[i];
      if (ch === '"') {
        if (inQuotes && line[i + 1] === '"') {
          current += '"';
          i++;
        } else {
          inQuotes = !inQuotes;
        }
      } else if (ch === ',' && !inQuotes) {
        result.push(current.trim());
        current = '';
      } else {
        current += ch;
      }
    }
    result.push(current.trim());
    return result;
  }

  function normalizePairValue(val) {
    if (Array.isArray(val)) return val.join(', ');
    if (val === null || val === undefined) return '';
    return String(val).trim();
  }

  function extractSamplesFromJson(parsed) {
    // Parallel arrays: { inputs: [...], outputs: [...] } or { questions: [...], answers: [...] }
    if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) {
      const inArr =
        parsed.inputs || parsed.questions || parsed.prompts || parsed.x;
      const outArr =
        parsed.outputs || parsed.answers || parsed.responses || parsed.targets || parsed.labels || parsed.y;

      if (Array.isArray(inArr) && Array.isArray(outArr)) {
        const count = Math.min(inArr.length, outArr.length);
        const samples = [];
        for (let i = 0; i < count; i++) {
          const inp = normalizePairValue(inArr[i]);
          const out = normalizePairValue(outArr[i]);
          if (inp && out) samples.push({ input: inp, output: out });
        }
        return samples;
      }
    }

    let list = null;
    if (Array.isArray(parsed)) {
      list = parsed;
    } else if (parsed && typeof parsed === 'object') {
      const container =
        parsed.data ||
        parsed.samples ||
        parsed.rows ||
        parsed.dataset ||
        parsed.questions ||
        parsed.items ||
        parsed.pairs ||
        parsed.examples;
      if (Array.isArray(container)) {
        list = container;
      } else {
        list = [parsed];
      }
    }

    if (!Array.isArray(list)) {
      throw new Error('JSON must contain input/output pairs.');
    }

    return list
      .map((item) => {
        if (Array.isArray(item) && item.length >= 2) {
          return {
            input: normalizePairValue(item[0]),
            output: normalizePairValue(item[1]),
          };
        }
        if (item && typeof item === 'object') {
          const keys = Object.keys(item);
          const inKey =
            keys.find((k) => /^(input|inputs|x|text|question|questions|prompt|prompts|message)$/i.test(k)) ||
            keys[0];
          const outKey =
            keys.find((k) => /^(output|outputs|y|target|targets|label|labels|answer|answers|response|responses)$/i.test(k)) ||
            keys[1];
          if (inKey !== undefined && outKey !== undefined && inKey !== outKey) {
            return {
              input: normalizePairValue(item[inKey]),
              output: normalizePairValue(item[outKey]),
            };
          }
        }
        return null;
      })
      .filter((row) => row && row.input !== '' && row.output !== '');
  }

  function summarizeSamples(samples) {
    let totalInputTokens = 0;
    let totalOutputTokens = 0;
    const uniqueInputs = new Set();
    const uniqueOutputs = new Set();

    const tokenizedSamples = samples.map((s, idx) => {
      const inputTokens = tokenizeText(s.input);
      const outputTokens = tokenizeText(s.output);
      totalInputTokens += inputTokens.length;
      totalOutputTokens += outputTokens.length;
      uniqueInputs.add(s.input.toLowerCase());
      uniqueOutputs.add(s.output.toLowerCase());
      return {
        index: idx,
        input: s.input,
        output: s.output,
        inputTokens,
        outputTokens,
      };
    });

    return {
      samples: tokenizedSamples,
      totalQuestions: tokenizedSamples.length,
      totalInputs: tokenizedSamples.length,
      totalOutputs: tokenizedSamples.length,
      uniqueInputsCount: uniqueInputs.size,
      uniqueOutputsCount: uniqueOutputs.size,
      totalInputTokens,
      totalOutputTokens,
    };
  }

  function parseUploadedFile(filename, content) {
    const ext = String(filename || '').toLowerCase().split('.').pop();
    const text = String(content || '').trim();
    if (!text) {
      throw new Error('Uploaded file is empty.');
    }

    if (ext === 'json' || text.startsWith('[') || text.startsWith('{')) {
      const parsed = JSON.parse(text);

      // Detect exported trained model JSON
      if (
        parsed &&
        typeof parsed === 'object' &&
        !Array.isArray(parsed) &&
        Array.isArray(parsed.weights) &&
        Array.isArray(parsed.biases) &&
        (Array.isArray(parsed.layerSizes) || Array.isArray(parsed.architecture?.layerSizes))
      ) {
        return {
          kind: 'model',
          model: parsed,
        };
      }

      const rawSamples = extractSamplesFromJson(parsed);
      return {
        kind: 'dataset',
        ...summarizeSamples(rawSamples),
      };
    }

    if (ext === 'csv' || text.includes(',')) {
      const lines = text.split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
      if (lines.length === 0) {
        return { kind: 'dataset', ...summarizeSamples([]) };
      }
      const rows = lines.map(parseCsvLine);
      let startIdx = 0;
      let inCol = 0;
      let outCol = 1;

      const first = rows[0];
      const hasHeader =
        first.length >= 2 &&
        first.some((cell) =>
          /^(input|inputs|x|text|question|questions|prompt|message|output|outputs|y|target|label|answer|response)$/i.test(
            cell
          )
        );

      if (hasHeader) {
        startIdx = 1;
        const foundIn = first.findIndex((c) =>
          /^(input|inputs|x|text|question|questions|prompt|message)$/i.test(c)
        );
        const foundOut = first.findIndex((c) =>
          /^(output|outputs|y|target|label|answer|response)$/i.test(c)
        );
        if (foundIn !== -1) inCol = foundIn;
        if (foundOut !== -1) outCol = foundOut;
      }

      const rawSamples = [];
      for (let i = startIdx; i < rows.length; i++) {
        const r = rows[i];
        if (r.length >= 2 && r[inCol] !== '' && r[outCol] !== '') {
          rawSamples.push({ input: r[inCol], output: r[outCol] });
        }
      }
      return {
        kind: 'dataset',
        ...summarizeSamples(rawSamples),
      };
    }

    throw new Error('Unsupported file type. Please upload a .json or .csv file.');
  }

  function parseDatasetFile(filename, content) {
    const res = parseUploadedFile(filename, content);
    if (res.kind === 'dataset') return res.samples;
    return [];
  }

  const PRECISION_MODES = {
    8: { bits: 8, decimals: 2, label: '8-bit (2 decimals)', bytesPerParam: 1 },
    16: { bits: 16, decimals: 4, label: '16-bit (4 decimals)', bytesPerParam: 2 },
    32: { bits: 32, decimals: 6, label: '32-bit (6 decimals)', bytesPerParam: 4 },
    64: { bits: 64, decimals: 15, label: '64-bit (Full decimals)', bytesPerParam: 8 },
  };

  function getPrecisionSpec(bits) {
    return PRECISION_MODES[Number(bits)] || PRECISION_MODES[16];
  }

  function quantizeValue(val, bits) {
    const spec = getPrecisionSpec(bits);
    const num = Number(val) || 0;
    if (spec.bits >= 64) return num;
    return Number(num.toFixed(spec.decimals));
  }

  function formatByteSize(bytes) {
    const abs = Math.abs(bytes);
    if (abs < 1024) return `${Math.round(bytes)} B`;
    if (abs < 1024 * 1024) return `${(bytes / 1024).toFixed(2)} KB`;
    if (abs < 1024 * 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
    return `${(bytes / (1024 * 1024 * 1024)).toFixed(2)} GB`;
  }

  function utf8ByteLength(str) {
    if (typeof TextEncoder !== 'undefined') {
      return new TextEncoder().encode(str).length;
    }
    if (typeof Buffer !== 'undefined') {
      return Buffer.byteLength(str, 'utf8');
    }
    return str.length;
  }

  function formatPrecisionDisplay(val, bits) {
    const spec = getPrecisionSpec(bits);
    const num = Number(val) || 0;
    if (spec.bits >= 64) {
      return num.toFixed(12);
    }
    return num.toFixed(spec.decimals);
  }

  function allocateComputeCores(envOrCores) {
    const isObj = envOrCores && typeof envOrCores === 'object';
    const rawCores = isObj ? envOrCores.totalCores ?? envOrCores.cpuCores : envOrCores;
    const totalCores = Number.isFinite(Number(rawCores)) && Number(rawCores) >= 2 ? Math.floor(Number(rawCores)) : 4;
    const offloadEnabled = isObj && envOrCores.offloadEnabled === false ? false : true;
    const animationCores = totalCores >= 5 ? 2 : 1;
    const rawOffload = totalCores >= 8 ? 2 : totalCores >= 4 ? 1 : 0;
    const offloadCores = offloadEnabled ? rawOffload : 0;
    const trainingCores = Math.max(1, totalCores - animationCores - offloadCores);

    const gpuInfo = isObj ? envOrCores.gpu || {} : {};
    const cpuInfo = isObj ? envOrCores.cpu || {} : {};
    const storageInfo = isObj ? envOrCores.storage || {} : {};
    const gpuAvailable = Boolean(gpuInfo.available);
    const gpuCount = gpuAvailable ? Math.max(1, Number(gpuInfo.count) || 1) : 0;
    const vramTotalMB = Number(gpuInfo.vramTotalMB) || 0;
    const vramUsedMB = Number(gpuInfo.vramUsedMB) || 0;
    const vramFreeMB = Number(gpuInfo.vramFreeMB) || (vramTotalMB > 0 ? Math.max(0, vramTotalMB - vramUsedMB) : 0);
    const memoryTotalMB = Number(isObj ? envOrCores.memoryTotalMB ?? cpuInfo.memoryTotalMB : 0) || 0;
    const memoryFreeMB = Number(isObj ? envOrCores.memoryFreeMB ?? cpuInfo.memoryFreeMB : 0) || 0;
    const memoryUsedMB =
      Number(isObj ? envOrCores.memoryUsedMB ?? cpuInfo.memoryUsedMB : 0) ||
      (memoryTotalMB > 0 && memoryFreeMB >= 0 ? Math.max(0, memoryTotalMB - memoryFreeMB) : 0);
    const gpus =
      Array.isArray(gpuInfo.gpus) && gpuInfo.gpus.length > 0
        ? gpuInfo.gpus.map((g, idx) => ({
            index: Number.isFinite(Number(g.index)) ? Number(g.index) : idx,
            name: g.name || gpuInfo.name || `GPU ${idx + 1}`,
            computePct: Number(g.computePct) || 0,
            vramUsedMB: Number(g.vramUsedMB) || 0,
            vramTotalMB: Number(g.vramTotalMB) || 0,
            vramFreeMB: Number(g.vramFreeMB) || 0,
            vramPct: Number(g.vramPct) || 0,
          }))
        : gpuAvailable
          ? [
              {
                index: 0,
                name: gpuInfo.name || 'Browser WebGL/WebGPU',
                computePct: Number(gpuInfo.computePct) || 0,
                vramUsedMB,
                vramTotalMB,
                vramFreeMB,
                vramPct: vramTotalMB > 0 ? Math.round((vramUsedMB / vramTotalMB) * 1000) / 10 : 0,
              },
            ]
          : [];

    return {
      totalCores,
      animationCores,
      offloadCores,
      trainingCores,
      offloadEnabled,
      environment: isObj ? envOrCores.environment || 'Browser Runtime' : 'Browser Runtime',
      isCloud: Boolean(isObj && envOrCores.isCloud),
      cpuModel: (isObj ? envOrCores.cpuModel : '') || cpuInfo.model || 'Host CPU',
      cpuUsagePct: Number(isObj ? envOrCores.cpuUsagePct ?? cpuInfo.usagePct : 0) || 0,
      perCorePct: Array.isArray(isObj ? envOrCores.perCorePct ?? cpuInfo.perCorePct : null)
        ? (envOrCores.perCorePct || cpuInfo.perCorePct).map((x) => Number(x) || 0)
        : [],
      memoryTotalMB,
      memoryFreeMB,
      memoryUsedMB,
      memoryPct: memoryTotalMB > 0 ? Math.round((memoryUsedMB / memoryTotalMB) * 1000) / 10 : 0,
      gpuAvailable,
      gpuCount,
      gpuName: gpuInfo.name || 'Browser WebGL/WebGPU',
      gpuCores: Number(gpuInfo.gpuCores) || 0,
      gpuComputePct: Number(gpuInfo.computePct) || 0,
      vramTotalMB,
      vramUsedMB,
      vramFreeMB,
      vramPct: Number(gpuInfo.vramPct) || (vramTotalMB > 0 ? Math.round((vramUsedMB / vramTotalMB) * 1000) / 10 : 0),
      gpus,
      storageFreeBytes: Number(storageInfo.freeBytes) || 0,
      storageTotalBytes: Number(storageInfo.totalBytes) || 0,
    };
  }

  function deduplicateVocab(vocabEntries) {
    const map = new Map();
    for (let i = 0; i < vocabEntries.length; i++) {
      const e = vocabEntries[i];
      if (!e || !e.outputRaw || !Array.isArray(e.targetVec)) continue;
      const key = String(e.outputRaw).trim().toLowerCase();
      if (!map.has(key)) {
        map.set(key, e);
      }
    }
    return Array.from(map.values());
  }

  function exportNetworkModel(network, meta = {}) {
    const layerSizes = network.layerSizes.slice();
    const spec = getPrecisionSpec(meta.bits ?? network.precisionBits ?? 16);
    const sourceW = network.masterWeights || network.weights;
    const sourceB = network.masterBiases || network.biases;

    const quantizedWeights = sourceW.map((mat) =>
      mat.map((row) => row.map((w) => quantizeValue(w, spec.bits)))
    );
    const quantizedBiases = sourceB.map((vec) =>
      vec.map((b) => quantizeValue(b, spec.bits))
    );

    const rawPairs = meta.trainedPairs || [];
    const trainedPairs = new Array(rawPairs.length);
    for (let i = 0; i < rawPairs.length; i++) {
      const p = rawPairs[i];
      const inStr = p.inputRaw || p.input || '';
      const outStr = p.outputRaw || p.output || '';
      trainedPairs[i] = {
        input: inStr,
        output: outStr,
        inputTokens: Array.isArray(p.inputTokens) ? p.inputTokens : tokenizeText(inStr),
        outputTokens: Array.isArray(p.outputTokens) ? p.outputTokens : tokenizeText(outStr),
        inputVector: Array.isArray(p.inputVec)
          ? p.inputVec
          : encodeTextToVector(inStr, layerSizes[0], { isTarget: false }).vector,
        targetVector: Array.isArray(p.targetVec)
          ? p.targetVec
          : encodeTextToVector(outStr, layerSizes[layerSizes.length - 1], { isTarget: true }).vector,
      };
    }

    return {
      type: 'neural-network-model',
      version: 1,
      projectName: meta.projectName || 'Neural Network Project',
      projectType: meta.projectType || 'text',
      precision: {
        bits: spec.bits,
        decimals: spec.decimals,
        label: spec.label,
      },
      trainedAt: new Date().toISOString(),
      architecture: {
        inputNeurons: layerSizes[0],
        hiddenLayers: layerSizes.slice(1, -1),
        outputNeurons: layerSizes[layerSizes.length - 1],
        layerSizes,
      },
      weights: quantizedWeights,
      biases: quantizedBiases,
      trainedPairs,
    };
  }

  function estimatePairsJsonBytes(rawPairs, inDim, outDim) {
    if (!Array.isArray(rawPairs) || rawPairs.length === 0) return 0;
    const sampleLimit = 120;
    const sampleCount = Math.min(rawPairs.length, sampleLimit);
    const step = rawPairs.length <= sampleLimit ? 1 : rawPairs.length / sampleLimit;
    let totalSampleBytes = 0;

    for (let s = 0; s < sampleCount; s++) {
      const p = rawPairs[Math.min(rawPairs.length - 1, Math.floor(s * step))];
      const inStr = p.inputRaw || p.input || '';
      const outStr = p.outputRaw || p.output || '';
      const obj = {
        input: inStr,
        output: outStr,
        inputTokens: Array.isArray(p.inputTokens) ? p.inputTokens : tokenizeText(inStr),
        outputTokens: Array.isArray(p.outputTokens) ? p.outputTokens : tokenizeText(outStr),
        inputVector: Array.isArray(p.inputVec)
          ? p.inputVec
          : encodeTextToVector(inStr, inDim, { isTarget: false }).vector,
        targetVector: Array.isArray(p.targetVec)
          ? p.targetVec
          : encodeTextToVector(outStr, outDim, { isTarget: true }).vector,
      };
      // +4 accounts for indentation and comma per array entry in pretty JSON
      totalSampleBytes += utf8ByteLength(JSON.stringify(obj, null, 2)) + 4;
    }

    const avgBytesPerItem = totalSampleBytes / sampleCount;
    return Math.round(avgBytesPerItem * rawPairs.length);
  }

  const MAX_MODEL_BYTES = Number.POSITIVE_INFINITY; // Unlimited model size (20 MB limit removed)

  function formatMegabytes(bytes) {
    const b = Math.max(0, Number(bytes) || 0);
    if (b === 0) return '0.00 MB';
    const mb = b / (1024 * 1024);
    if (mb < 0.0001) return `${mb.toFixed(5)} MB`;
    if (mb < 0.01) return `${mb.toFixed(4)} MB`;
    if (mb < 1) return `${mb.toFixed(3)} MB`;
    if (mb < 1024) return `${mb.toFixed(2)} MB`;
    return `${(mb / 1024).toFixed(2)} GB (${mb.toFixed(1)} MB)`;
  }

  function estimateArchitectureDownloadBytes(layerSizes, bits = 16, pairsBytes = 0) {
    const spec = getPrecisionSpec(bits);
    let weights = 0;
    let biases = 0;
    for (let l = 0; l < layerSizes.length - 1; l++) {
      weights += layerSizes[l] * layerSizes[l + 1];
      biases += layerSizes[l + 1];
    }
    const charsPerWeight = spec.bits >= 64 ? 22 : spec.decimals + 7;
    const paramJsonBytes = (weights + biases) * charsPerWeight;
    return 480 + paramJsonBytes + pairsBytes;
  }

  function computeNetworkStorageStats(network, bits = 16, meta = {}) {
    const layerSizes = network.layerSizes;
    const neurons = layerSizes.reduce((acc, n) => acc + n, 0);
    const biases = layerSizes.slice(1).reduce((acc, n) => acc + n, 0);
    let weights = 0;
    for (let l = 0; l < layerSizes.length - 1; l++) {
      weights += layerSizes[l] * layerSizes[l + 1];
    }
    const totalParams = weights + biases;
    const activeSpec = getPrecisionSpec(bits);
    const rawBytes = totalParams * activeSpec.bytesPerParam;

    const pairsBytes = estimatePairsJsonBytes(
      meta.trainedPairs || [],
      layerSizes[0],
      layerSizes[layerSizes.length - 1]
    );
    const baseMeta = { ...meta, trainedPairs: [] };

    // Use exact export string length for <=25k params; fast O(layers) estimator for multi-MB unlimited networks
    let downloadBytes;
    let perTier;
    if (totalParams <= 25000) {
      const activeExport = exportNetworkModel(network, { ...baseMeta, bits: activeSpec.bits });
      downloadBytes = utf8ByteLength(JSON.stringify(activeExport, null, 2)) + pairsBytes;
      perTier = [8, 16, 32, 64].map((b) => {
        const s = getPrecisionSpec(b);
        const exp = exportNetworkModel(network, { ...baseMeta, bits: b });
        return {
          bits: b,
          decimals: s.decimals,
          label: s.label,
          rawBytes: totalParams * s.bytesPerParam,
          downloadBytes: utf8ByteLength(JSON.stringify(exp, null, 2)) + pairsBytes,
        };
      });
    } else {
      downloadBytes = estimateArchitectureDownloadBytes(layerSizes, activeSpec.bits, pairsBytes);
      perTier = [8, 16, 32, 64].map((b) => {
        const s = getPrecisionSpec(b);
        return {
          bits: b,
          decimals: s.decimals,
          label: s.label,
          rawBytes: totalParams * s.bytesPerParam,
          downloadBytes: estimateArchitectureDownloadBytes(layerSizes, b, pairsBytes),
        };
      });
    }

    const downloadMB = downloadBytes / (1024 * 1024);
    return {
      neurons,
      biases,
      weights,
      totalParams,
      bits: activeSpec.bits,
      decimals: activeSpec.decimals,
      rawBytes,
      rawMB: rawBytes / (1024 * 1024),
      downloadBytes,
      downloadMB,
      maxBytes: MAX_MODEL_BYTES,
      isUnlimited: true,
      exceedsLimit: false,
      usagePercent: downloadBytes === 0 ? 0 : Math.min(100, Math.log10(1 + downloadMB) * 38),
      perTier,
    };
  }

  const NETWORK_TYPE_SPECS = {
    text: {
      id: 'text',
      label: 'Text / Q&A',
      description: 'Tokenizes text inputs and expected outputs for question-answer learning.',
      inputCount: 3,
      hiddenLayerCount: 1,
      hiddenCounts: [4],
      outputCount: 2,
      bestReason: 'Best balanced 3-4-2 MLP for word and question token mappings.',
    },
    numeric: {
      id: 'numeric',
      label: 'Numeric / Data',
      description: 'Processes numeric vectors and structured CSV/JSON rows.',
      inputCount: 3,
      hiddenLayerCount: 2,
      hiddenCounts: [5, 3],
      outputCount: 2,
      bestReason: 'Best 3-5-3-2 two-hidden-layer MLP for continuous numeric patterns.',
    },
    image: {
      id: 'image',
      label: 'Image Recognition',
      description: 'Extracts spatial pixel intensities from uploaded images or existing image models.',
      inputCount: 9,
      hiddenLayerCount: 2,
      hiddenCounts: [6, 4],
      outputCount: 3,
      bestReason: 'Best 9-6-4-3 deep feature MLP (3x3 spatial pixel grid -> 2 feature layers -> classes).',
    },
    'image-compress': {
      id: 'image-compress',
      label: 'Image Compression',
      description: 'Autoencoder neural compressor packing pixel grids through a narrow latent bottleneck.',
      inputCount: 16,
      hiddenLayerCount: 3,
      hiddenCounts: [8, 4, 8],
      outputCount: 16,
      bestReason: 'Best 16-8-4-8-16 Autoencoder: compresses 4x4 pixel grid into 4 latent units (4.0x ratio).',
    },
  };

  function scoreExistingNetworkForType(proj, targetType) {
    if (!proj || !proj.network) return -1;
    let score = 0;
    if (proj.projectType === targetType) score += 50;
    if (proj.hasTrained) score += 40;
    const sizes = proj.network.layerSizes || [];
    const hiddenCount = Math.max(0, sizes.length - 2);
    score += Math.min(20, hiddenCount * 8);
    if ((targetType === 'image' || targetType === 'image-compress') && sizes[0] >= 9) score += 25;
    score += Math.min(15, (proj.sessionPairs?.length || 0) * 3 + (proj.uploadedSamples?.length || 0) * 2);
    return score;
  }

  function selectBestNetworkForType(projectType, existingProjects = []) {
    const spec = NETWORK_TYPE_SPECS[projectType] || NETWORK_TYPE_SPECS.text;
    let bestExisting = null;
    let bestScore = -1;

    for (const proj of existingProjects) {
      const s = scoreExistingNetworkForType(proj, spec.id);
      if (s > bestScore) {
        bestScore = s;
        bestExisting = proj;
      }
    }

    return {
      spec,
      bestExisting,
      bestScore,
    };
  }

  function createPretrainedImageNetwork() {
    const nn = new NeuralNetwork([9, 6, 4, 3]);
    const prototypes = [
      {
        inputRaw: '0.1, 0.9, 0.1, 0.9, 0.1, 0.9, 0.1, 0.9, 0.1',
        outputRaw: 'circle',
        inputVec: [0.1, 0.9, 0.1, 0.9, 0.1, 0.9, 0.1, 0.9, 0.1],
      },
      {
        inputRaw: '0.1, 0.9, 0.1, 0.9, 0.9, 0.9, 0.1, 0.9, 0.1',
        outputRaw: 'cross',
        inputVec: [0.1, 0.9, 0.1, 0.9, 0.9, 0.9, 0.1, 0.9, 0.1],
      },
      {
        inputRaw: '0.1, 0.1, 0.1, 0.9, 0.9, 0.9, 0.1, 0.1, 0.1',
        outputRaw: 'line',
        inputVec: [0.1, 0.1, 0.1, 0.9, 0.9, 0.9, 0.1, 0.1, 0.1],
      },
    ].map((p) => ({
      ...p,
      targetVec: encodeTextToVector(p.outputRaw, 3, { isTarget: true }).vector,
    }));

    nn.resetAdamState();
    for (let ep = 0; ep < 240; ep++) {
      const g = nn.computeBatchGradients(prototypes);
      nn.applyAccumulatedGradients(g.gradW, g.gradB, g.count, 0.068, ep < 239);
    }
    return {
      network: nn,
      sessionPairs: prototypes.map((p) => ({ inputRaw: p.inputRaw, outputRaw: p.outputRaw })),
    };
  }

  /**
   * Builds a pre-initialized 16-8-4-8-16 Autoencoder Image Compression starter model (4:1 bottleneck).
   */
  function createPretrainedImageCompressionNetwork() {
    const nn = new NeuralNetwork([16, 8, 4, 8, 16], 16);
    const patterns = [
      [0.9, 0.9, 0.9, 0.9, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.9, 0.9, 0.9, 0.9], // horizontal bands
      [0.9, 0.2, 0.2, 0.9, 0.9, 0.2, 0.2, 0.9, 0.9, 0.2, 0.2, 0.9, 0.9, 0.2, 0.2, 0.9], // vertical stripes
      [0.9, 0.2, 0.9, 0.2, 0.2, 0.9, 0.2, 0.9, 0.9, 0.2, 0.9, 0.2, 0.2, 0.9, 0.2, 0.9], // checkerboard
      [0.9, 0.3, 0.1, 0.1, 0.3, 0.9, 0.3, 0.1, 0.1, 0.3, 0.9, 0.3, 0.1, 0.1, 0.3, 0.9], // diagonal beam
    ];
    const pairs = patterns.map((vec) => {
      const str = vec.map((v) => v.toFixed(2)).join(', ');
      return {
        inputRaw: str,
        outputRaw: str,
        inputVec: vec.slice(),
        targetVec: vec.slice(),
      };
    });
    nn.resetAdamState();
    for (let ep = 0; ep < 180; ep++) {
      const g = nn.computeBatchGradients(pairs);
      nn.applyAccumulatedGradients(g.gradW, g.gradB, g.count, 0.065, ep < 179);
    }
    return {
      network: nn,
      sessionPairs: pairs.map((p) => ({ inputRaw: p.inputRaw, outputRaw: p.outputRaw })),
    };
  }

  /**
   * Computes autoencoder bottleneck compression ratio, latent code, MSE, and PSNR (dB).
   */
  function computeCompressionMetrics(network, inputVector, outputVector = null, activations = null) {
    const sizes = network?.layerSizes || [16, 4, 16];
    const inDim = Math.max(1, sizes[0] || 16);
    const hiddenSizes = sizes.slice(1, -1);
    let bottleneckDim = inDim;
    let bottleneckLayerIdx = 0;
    for (let i = 0; i < hiddenSizes.length; i++) {
      if (hiddenSizes[i] < bottleneckDim) {
        bottleneckDim = hiddenSizes[i];
        bottleneckLayerIdx = i + 1;
      }
    }
    const fw =
      outputVector && activations
        ? { output: outputVector, activations }
        : network.forward(inputVector);
    const out = fw.output || [];
    const latent = (fw.activations && fw.activations[bottleneckLayerIdx]) || [];

    let sumSq = 0;
    for (let i = 0; i < inDim; i++) {
      const diff = (Number(inputVector[i]) || 0) - (Number(out[i]) || 0);
      sumSq += diff * diff;
    }
    const mse = sumSq / inDim;
    const rmse = Math.sqrt(mse);
    const psnr = mse <= 1e-8 ? 99.9 : Math.round(10 * Math.log10(1 / mse) * 10) / 10;
    const ratio = Math.round((inDim / Math.max(1, bottleneckDim)) * 100) / 100;
    const savedPct = Math.max(0, Math.round((1 - bottleneckDim / inDim) * 1000) / 10);

    return {
      inputDim: inDim,
      bottleneckDim,
      ratio,
      savedPct,
      rmse: Math.round(rmse * 10000) / 10000,
      psnr,
      latentCode: roundVec(latent, 3),
      reconstructed: roundVec(out, 3),
    };
  }

  /** Computes structural weight statistics across all layers of a NeuralNetwork instance. */
  function computeWeightMetrics(network) {
    if (!network || !Array.isArray(network.masterWeights)) {
      return {
        meanAbsWeight: 0,
        maxAbsWeight: 0,
        deadWeightRatio: 0,
        heavyWeightRatio: 0,
        totalWeights: 0,
      };
    }
    let sumAbs = 0;
    let maxAbs = 0;
    let deadCount = 0;
    let heavyCount = 0;
    let total = 0;

    for (let l = 0; l < network.masterWeights.length; l++) {
      const mat = network.masterWeights[l];
      for (let j = 0; j < mat.length; j++) {
        const row = mat[j];
        for (let i = 0; i < row.length; i++) {
          const a = Math.abs(row[i]);
          sumAbs += a;
          if (a > maxAbs) maxAbs = a;
          if (a < 0.025) deadCount += 1;
          if (a > 2.4) heavyCount += 1;
          total += 1;
        }
      }
    }

    return {
      meanAbsWeight: total > 0 ? sumAbs / total : 0,
      maxAbsWeight: maxAbs,
      deadWeightRatio: total > 0 ? deadCount / total : 0,
      heavyWeightRatio: total > 0 ? heavyCount / total : 0,
      totalWeights: total,
    };
  }

  /** Evaluates model accuracy, MSE, and hidden-layer saturation across a stratified sample of pairs. */
  function evaluateNetworkDataset(network, pairs, vocab, outputCount, tolerance = 'standard') {
    if (!network || !Array.isArray(pairs) || pairs.length === 0) {
      return {
        accuracyPct: 0,
        passed: 0,
        totalEvaluated: 0,
        mse: 0,
        avgRmse: 0,
        saturationRatio: 0,
      };
    }

    const maxSample = 200;
    const stride = pairs.length > maxSample ? Math.max(1, Math.floor(pairs.length / maxSample)) : 1;
    const compactVocab = deduplicateVocab(vocab && vocab.length > 0 ? vocab : pairs);

    let passed = 0;
    let totalMse = 0;
    let totalRmse = 0;
    let evaluated = 0;
    let satHiddenCount = 0;
    let totalHiddenCount = 0;

    for (let i = 0; i < pairs.length && evaluated < maxSample; i += stride) {
      const p = pairs[i];
      const fw = network.forwardWithParams(p.inputVec, network.masterWeights, network.masterBiases);
      const out = fw.output;

      for (let l = 1; l < fw.activations.length - 1; l++) {
        const actVec = fw.activations[l];
        for (let k = 0; k < actVec.length; k++) {
          totalHiddenCount += 1;
          if (Math.abs(actVec[k]) > 0.96) satHiddenCount += 1;
        }
      }

      let sampleMse = 0;
      for (let j = 0; j < out.length; j++) {
        const rawT = Number(p.targetVec?.[j]);
        const target = Number.isFinite(rawT) ? rawT : 0;
        const err = out[j] - target;
        sampleMse += err * err;
      }
      totalMse += sampleMse / Math.max(1, out.length);

      const dec = decodeOutput(out, compactVocab, p.outputRaw, outputCount, { tolerance });
      if (dec.isCorrect) passed += 1;
      totalRmse += dec.rmse || 0;
      evaluated += 1;
    }

    const accuracyPct = evaluated > 0 ? Math.round((passed / evaluated) * 1000) / 10 : 0;
    return {
      accuracyPct,
      passed,
      totalEvaluated: evaluated,
      mse: evaluated > 0 ? totalMse / evaluated : 0,
      avgRmse: evaluated > 0 ? totalRmse / evaluated : 0,
      saturationRatio: totalHiddenCount > 0 ? satHiddenCount / totalHiddenCount : 0,
    };
  }

  /** Computes an adjusted hidden-layer segment based on current weights, accuracy, saturation, and dataset size. */
  function recommendSegmentAdjustment(options) {
    const {
      layerSizes,
      precisionBits = 16,
      weightMetrics,
      evalMetrics,
      datasetSize = 1,
      samplePairCount = 0,
    } = options;

    const inCount = layerSizes[0];
    const outCount = layerSizes[layerSizes.length - 1];
    const curHidden = layerSizes.slice(1, -1);
    const acc = evalMetrics?.accuracyPct ?? 0;
    const mse = evalMetrics?.mse ?? 0;
    const sat = evalMetrics?.saturationRatio ?? 0;
    const meanAbsW = weightMetrics?.meanAbsWeight ?? 0;
    const heavyRatio = weightMetrics?.heavyWeightRatio ?? 0;
    const deadRatio = weightMetrics?.deadWeightRatio ?? 0;

    let nextHidden = curHidden.slice();
    let reinitNeeded = false;
    let reason = '';

    if (acc < 90 || mse > 0.015) {
      if (datasetSize >= 8 && nextHidden.length < 2) {
        const first = Math.min(20, Math.max(inCount + 3, (nextHidden[0] || 4) + 2, 6));
        const second = Math.min(16, Math.max(outCount + 2, Math.round(first * 0.72), 4));
        nextHidden = [first, second];
        reason = `Added 2nd hidden segment (${acc}% acc, MSE ${mse.toFixed(4)})`;
      } else if (nextHidden.length === 0) {
        nextHidden = [Math.min(16, Math.max(inCount + 2, outCount + 2, 4))];
        reason = `Inserted hidden segment for low accuracy (${acc}%)`;
      } else {
        const capBonus = datasetSize >= 80 ? 4 : datasetSize >= 15 ? 3 : 2;
        nextHidden = nextHidden.map((h, idx) =>
          Math.min(24, idx === 0 ? h + capBonus : h + Math.max(1, Math.floor(capBonus / 2)))
        );
        if (nextHidden.every((h, idx) => h === curHidden[idx])) {
          nextHidden[0] = Math.min(24, nextHidden[0] + 2);
        }
        reason = `Expanded hidden segment (${acc}% acc, MSE ${mse.toFixed(4)})`;
      }
      reinitNeeded = true;
    } else if ((heavyRatio > 0.26 || sat > 0.34) && acc < 98) {
      nextHidden =
        nextHidden.length > 0
          ? nextHidden.map((h, idx) => (idx === 0 ? Math.min(24, h + 2) : h))
          : [Math.min(16, Math.max(inCount + 2, 4))];
      reinitNeeded = true;
      reason = `Rebalanced saturated weights (${Math.round(sat * 100)}% sat, |W| ${meanAbsW.toFixed(2)})`;
    } else if (acc >= 95 && deadRatio > 0.35 && nextHidden.some((h) => h > 4)) {
      nextHidden = nextHidden.map((h) => Math.max(3, h - 1));
      reason = `Trimmed redundant segment (${Math.round(deadRatio * 100)}% low |W|) at ${acc}% acc`;
    } else if (acc < 98 && nextHidden.length > 0 && nextHidden[0] < 18) {
      nextHidden[0] = Math.min(20, nextHidden[0] + 1);
      reason = `Fine-tuned segment width (+1 neuron) to boost ${acc}% acc`;
    } else {
      reason = `Segment balanced (${acc}% acc, |W| ${meanAbsW.toFixed(2)}) — running epoch refinement`;
    }

    const candidate = [inCount, ...nextHidden, outCount];

    const changed =
      candidate.length !== layerSizes.length ||
      candidate.some((v, idx) => v !== layerSizes[idx]);

    return {
      prevLayerSizes: layerSizes.slice(),
      nextLayerSizes: candidate,
      nextHiddenLayerCount: nextHidden.length,
      nextHiddenCounts: nextHidden.slice(),
      changed,
      reinitNeeded,
      reason,
      weightMetrics,
      evalMetrics,
    };
  }

  return {
    NeuralNetwork,
    tokenizeText,
    encodeTextToVector,
    decodeOutput,
    splitDatasetForValidation,
    VALIDATION_TOLERANCES,
    parseUploadedFile,
    parseDatasetFile,
    summarizeSamples,
    exportNetworkModel,
    allocateComputeCores,
    deduplicateVocab,
    PRECISION_MODES,
    getPrecisionSpec,
    quantizeValue,
    formatPrecisionDisplay,
    formatByteSize,
    formatMegabytes,
    MAX_MODEL_BYTES,
    estimateArchitectureDownloadBytes,
    computeNetworkStorageStats,
    NETWORK_TYPE_SPECS,
    selectBestNetworkForType,
    createPretrainedImageNetwork,
    createPretrainedImageCompressionNetwork,
    computeCompressionMetrics,
    computeWeightMetrics,
    evaluateNetworkDataset,
    recommendSegmentAdjustment,
    roundVec,
    isNumericList,
  };
});
