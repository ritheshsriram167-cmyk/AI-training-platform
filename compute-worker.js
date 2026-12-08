/* Dedicated Background CPU Worker for Neural Network Training, Encoding & Validation */
'use strict';

importScripts('nn.js');
importScripts('chatbot.js');

const {
  NeuralNetwork,
  encodeTextToVector,
  decodeOutput,
  parseUploadedFile,
  deduplicateVocab,
  computeWeightMetrics,
  evaluateNetworkDataset,
} = self.NeuralCore;

const {
  segmentRawText,
  TokenChatbotModel,
} = self.TokenChatbotCore;

self.onmessage = function (e) {
  const msg = e.data || {};
  const { id, task, payload } = msg;

  try {
    if (task === 'parse_file') {
      const parsed = parseUploadedFile(payload.filename, payload.content);
      self.postMessage({ id, ok: true, result: parsed });
      return;
    }

    if (task === 'encode_shard') {
      const { items, startIdx, inputCount, outputCount } = payload;
      const encoded = new Array(items.length);
      for (let i = 0; i < items.length; i++) {
        const s = items[i];
        const inTrim = String(s.input ?? '').trim();
        const outTrim = String(s.output ?? '').trim();
        encoded[i] = {
          origIdx: startIdx + i,
          inputRaw: inTrim,
          outputRaw: outTrim,
          inputVec: encodeTextToVector(inTrim, inputCount, { isTarget: false }).vector,
          targetVec: encodeTextToVector(outTrim, outputCount, { isTarget: true }).vector,
        };
      }
      self.postMessage({ id, ok: true, result: encoded });
      return;
    }

    if (task === 'train_question') {
      const {
        layerSizes,
        precisionBits,
        masterWeights,
        masterBiases,
        adamState,
        curPair,
        replayPairs,
        epochs,
      } = payload;

      const nn = new NeuralNetwork(layerSizes, precisionBits);
      nn.masterWeights = masterWeights;
      nn.masterBiases = masterBiases;
      nn.importAdamState(adamState);

      let lastMse = 0;
      if (replayPairs && replayPairs.length > 0) {
        const batch = [curPair, ...replayPairs];
        const steps = Math.max(2, Math.min(10, Number(epochs) || 6));
        for (let st = 0; st < steps; st++) {
          const g = nn.computeBatchGradients(batch);
          nn.applyAccumulatedGradients(g.gradW, g.gradB, g.count, 0.035, true);
          lastMse = g.count > 0 ? g.totalMse / g.count : 0;
        }
      } else if ((Number(epochs) || 0) >= 50) {
        for (let ep = 0; ep < epochs; ep++) {
          lastMse = nn.trainStep(curPair.inputVec, curPair.targetVec, 0.06, true).mse;
        }
      } else {
        const steps = Math.max(1, Math.min(4, Number(epochs) || 2));
        for (let st = 0; st < steps; st++) {
          lastMse = nn.trainStep(curPair.inputVec, curPair.targetVec, 0.03, true).mse;
        }
      }
      nn.applyPrecision(precisionBits);

      self.postMessage({
        id,
        ok: true,
        result: {
          workerId: payload.workerId ?? 0,
          masterWeights: nn.masterWeights,
          masterBiases: nn.masterBiases,
          weights: nn.weights,
          biases: nn.biases,
          adamState: nn.exportAdamState(),
          mse: lastMse,
        },
      });
      return;
    }

    if (task === 'compute_grad_shard') {
      const {
        layerSizes,
        precisionBits,
        masterWeights,
        masterBiases,
        shardPairs,
      } = payload;

      const nn = new NeuralNetwork(layerSizes, precisionBits);
      nn.masterWeights = masterWeights;
      nn.masterBiases = masterBiases;

      const gradRes = nn.computeBatchGradients(shardPairs);
      self.postMessage({
        id,
        ok: true,
        result: {
          workerId: payload.workerId ?? 0,
          gradW: gradRes.gradW,
          gradB: gradRes.gradB,
          totalMse: gradRes.totalMse,
          count: gradRes.count,
        },
      });
      return;
    }

    if (task === 'train_shard') {
      const {
        layerSizes,
        precisionBits,
        masterWeights,
        masterBiases,
        adamState,
        resetAdam,
        shardPairs,
        epochs,
        learningRate,
      } = payload;

      const nn = new NeuralNetwork(layerSizes, precisionBits);
      nn.masterWeights = masterWeights.map((m) => m.map((r) => r.slice()));
      nn.masterBiases = masterBiases.map((v) => v.slice());
      if (resetAdam) {
        nn.resetAdamState();
      } else {
        nn.importAdamState(adamState);
      }

      let lastMse = 0;
      const lr = learningRate || 0.065;

      if (shardPairs.length > 1) {
        for (let ep = 0; ep < epochs; ep++) {
          const g = nn.computeBatchGradients(shardPairs);
          nn.applyAccumulatedGradients(g.gradW, g.gradB, g.count, lr, true);
          lastMse = g.count > 0 ? g.totalMse / g.count : 0;
        }
      } else if (shardPairs.length === 1) {
        for (let ep = 0; ep < epochs; ep++) {
          lastMse = nn.trainStep(shardPairs[0].inputVec, shardPairs[0].targetVec, lr, true).mse;
        }
      }
      nn.applyPrecision(precisionBits);

      self.postMessage({
        id,
        ok: true,
        result: {
          workerId: payload.workerId ?? 0,
          masterWeights: nn.masterWeights,
          masterBiases: nn.masterBiases,
          weights: nn.weights,
          biases: nn.biases,
          adamState: nn.exportAdamState(),
          avgMse: lastMse,
          processed: shardPairs.length,
        },
      });
      return;
    }

    if (task === 'train_epoch_step') {
      const {
        layerSizes,
        precisionBits,
        masterWeights,
        masterBiases,
        adamState,
        resetAdam,
        trainPairs,
        evalPairs,
        vocab,
        outputCount,
        tolerance,
        subSteps,
        learningRate,
      } = payload;

      const nn = new NeuralNetwork(layerSizes, precisionBits);
      nn.masterWeights = masterWeights;
      nn.masterBiases = masterBiases;
      if (resetAdam) {
        nn.resetAdamState();
      } else {
        nn.importAdamState(adamState);
      }

      const steps = Math.max(1, Number(subSteps) || 14);
      const lr = learningRate || 0.065;
      if (trainPairs.length === 1) {
        for (let st = 0; st < steps; st++) {
          nn.trainStep(trainPairs[0].inputVec, trainPairs[0].targetVec, lr, true);
        }
      } else if (trainPairs.length > 1) {
        for (let st = 0; st < steps; st++) {
          const g = nn.computeBatchGradients(trainPairs);
          nn.applyAccumulatedGradients(g.gradW, g.gradB, g.count, lr, true);
        }
      }
      nn.applyPrecision(precisionBits);

      const weightMetrics = computeWeightMetrics(nn);
      const evalMetrics = evaluateNetworkDataset(
        nn,
        evalPairs && evalPairs.length > 0 ? evalPairs : trainPairs,
        vocab || trainPairs,
        outputCount,
        tolerance || 'standard'
      );

      self.postMessage({
        id,
        ok: true,
        result: {
          workerId: payload.workerId ?? 0,
          masterWeights: nn.masterWeights,
          masterBiases: nn.masterBiases,
          weights: nn.weights,
          biases: nn.biases,
          adamState: nn.exportAdamState(),
          weightMetrics,
          evalMetrics,
        },
      });
      return;
    }

    if (task === 'validate_shard') {
      const {
        layerSizes,
        precisionBits,
        masterWeights,
        masterBiases,
        valShard,
        vocab,
        outputCount,
        tolerance,
      } = payload;

      const nn = new NeuralNetwork(layerSizes, precisionBits);
      nn.masterWeights = masterWeights;
      nn.masterBiases = masterBiases;
      nn.applyPrecision(precisionBits);

      const compactVocab = deduplicateVocab(vocab);
      const rows = new Array(valShard.length);
      let passed = 0;
      let sumRmse = 0;
      let rmseCount = 0;

      for (let i = 0; i < valShard.length; i++) {
        const pair = valShard[i];
        const outRes = nn.forward(pair.inputVec);
        const decoded = decodeOutput(outRes.output, compactVocab, pair.outputRaw, outputCount, {
          tolerance,
        });
        const ok = Boolean(decoded.isCorrect);
        if (ok) passed++;
        if (typeof decoded.rmse === 'number') {
          sumRmse += decoded.rmse;
          rmseCount++;
        }
        rows[i] = {
          origIdx: pair.origIdx,
          inputRaw: pair.inputRaw,
          expectedRaw: pair.outputRaw,
          predictedLabel: decoded.predictedLabel,
          rawVector: decoded.rawVector,
          rmse: decoded.rmse,
          isCorrect: ok,
        };
      }

      self.postMessage({
        id,
        ok: true,
        result: {
          workerId: payload.workerId ?? 0,
          rows,
          passed,
          sumRmse,
          rmseCount,
        },
      });
      return;
    }

    if (task === 'chatbot_segment') {
      const { filename, content, segmentMode } = payload;
      const res = segmentRawText(filename, content, { segmentMode: segmentMode || 'sentences' });
      self.postMessage({ id, ok: true, result: res });
      return;
    }

    if (task === 'chatbot_train_batch') {
      const { exportedState, segments, penaltyRule, targetOrder, cascadeBelow, verifyUntilExact } = payload;
      const model = TokenChatbotModel.fromExport(exportedState);
      if (penaltyRule) model.penaltyRule = penaltyRule;
      let sampleStep = null;
      let lastRollout = null;
      let segHits = 0;
      let segPenalties = 0;
      let exactSentences = 0;
      for (let i = 0; i < segments.length; i++) {
        const seg = segments[i];
        const useVerify = verifyUntilExact !== false;
        const res = useVerify
          ? model.trainSegmentUntilExact(seg, {
              penaltyRule: model.penaltyRule,
              maxVerifyPasses: 8,
              targetOrder,
            })
          : model.trainSegment(seg, {
              recordSteps: i === segments.length - 1,
              penaltyRule: model.penaltyRule,
              targetOrder,
              cascadeBelow: cascadeBelow !== false,
            });
        segHits += res.segHits || 0;
        segPenalties += res.segPenalties || 0;
        if (res.exactSentenceMatch) exactSentences += 1;
        if (i === segments.length - 1) {
          lastRollout = res;
          const stepList = res.chainSteps || res.steps || [];
          if (stepList.length > 0) {
            const penStep = stepList.find((s) => !s.hit);
            sampleStep = penStep || stepList[stepList.length - 1];
          }
        }
      }
      self.postMessage({
        id,
        ok: true,
        result: {
          exportedState: model.exportState(),
          segHits,
          segPenalties,
          exactSentences,
          sampleStep,
          lastRollout,
        },
      });
      return;
    }

    if (task === 'cpu_stress_shard') {
      const iters = Math.max(10000, Math.min(2000000, Number(payload?.iterations) || 220000));
      let acc = Number(payload?.seed) || 0.37;
      for (let i = 1; i <= iters; i++) {
        acc = Math.sin(acc + i * 0.00013) * Math.cos(acc * 0.71) + 0.5001;
      }
      self.postMessage({
        id,
        ok: true,
        result: {
          workerId: payload?.workerId ?? 0,
          ops: iters * 4,
          ok: Number.isFinite(acc),
        },
      });
      return;
    }

    self.postMessage({ id, ok: false, error: `Unknown worker task: ${task}` });
  } catch (err) {
    self.postMessage({ id, ok: false, error: err?.message || String(err) });
  }
};
