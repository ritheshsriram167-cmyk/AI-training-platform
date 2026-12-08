(function (root, factory) {
  if (typeof module === 'object' && module.exports) {
    module.exports = factory();
  } else {
    root.TokenChatbotCore = factory();
  }
})(typeof globalThis !== 'undefined' ? globalThis : this, function () {
  'use strict';

  const MAX_CHATBOT_BYTES = Number.POSITIVE_INFINITY; // Unlimited chatbot corpus & model size
  const MAX_NGRAM_ORDER = Number.POSITIVE_INFINITY; // Unlimited N-grams up to full sentence context
  const UNLIMITED_HARD_SANITY_CAP = 64; // Bounds internal array sizes for huge paragraphs cleanly
  const DEFAULT_MAX_REPLY_TOKENS = 16; // Default generated continuation tokens per chat reply

  const NGRAM_MODE_SPECS = {
    '1': { id: '1', maxOrder: 1, unlimited: false, progressive: false, shortLabel: '1-Gram', label: '1-Gram (Unigram · 1 Word)' },
    '2': { id: '2', maxOrder: 2, unlimited: false, progressive: true, shortLabel: 'Bigram (2)', label: 'Bigram (2 Words + Below)' },
    '3': { id: '3', maxOrder: 3, unlimited: false, progressive: true, shortLabel: 'Trigram (3)', label: 'Trigram (3 Words + Below)' },
    '4': { id: '4', maxOrder: 4, unlimited: false, progressive: true, shortLabel: '4-Gram', label: '4-Gram (4 Words + Below)' },
    '5': { id: '5', maxOrder: 5, unlimited: false, progressive: true, shortLabel: '5-Gram', label: '5-Gram (5 Words + Below)' },
    all5: { id: 'all5', maxOrder: 5, unlimited: false, progressive: true, shortLabel: 'All 1→5', label: 'All-On Progressive (Cycles 1→5)' },
    unlimited: { id: 'unlimited', maxOrder: Number.POSITIVE_INFINITY, unlimited: true, progressive: true, shortLabel: 'Unlimited ∞', label: 'Unlimited N-Grams (1→Full · Exact)' },
  };

  function clampNgramOrder(val) {
    if (val === Number.POSITIVE_INFINITY || String(val).toLowerCase() === 'unlimited') {
      return Number.POSITIVE_INFINITY;
    }
    const n = Number(val);
    if (!Number.isFinite(n)) return 3;
    return Math.min(UNLIMITED_HARD_SANITY_CAP, Math.max(1, Math.round(n)));
  }

  function resolveNgramCyclePlan(orderModeOrNum = 'unlimited', progressiveOverride = null, maxSegmentLen = 8) {
    const rawKey = String(orderModeOrNum ?? 'unlimited');
    const spec = NGRAM_MODE_SPECS[rawKey];
    const isUnlimited = spec ? Boolean(spec.unlimited) : rawKey === 'unlimited' || orderModeOrNum === Number.POSITIVE_INFINITY;
    const finiteCeiling = isUnlimited
      ? Math.min(UNLIMITED_HARD_SANITY_CAP, Math.max(5, Number(maxSegmentLen) ? Number(maxSegmentLen) - 1 : 6))
      : spec
        ? spec.maxOrder
        : clampNgramOrder(orderModeOrNum);
    const maxOrder = isUnlimited ? Number.POSITIVE_INFINITY : finiteCeiling;
    const progressive =
      isUnlimited || rawKey === 'all5'
        ? true
        : progressiveOverride !== null && progressiveOverride !== undefined
          ? Boolean(progressiveOverride)
          : spec
            ? spec.progressive
            : finiteCeiling >= 2;
    const cycles = [];
    if (progressive && finiteCeiling > 1) {
      for (let c = 1; c <= finiteCeiling; c++) cycles.push(c);
    } else {
      cycles.push(Math.max(1, finiteCeiling));
    }
    return {
      modeKey: spec ? spec.id : isUnlimited ? 'unlimited' : String(finiteCeiling),
      maxOrder,
      finiteCeiling,
      isUnlimited,
      progressive,
      cycles,
      label: spec ? spec.label : isUnlimited ? 'Unlimited N-Grams (1→Full · Exact)' : `${finiteCeiling}-Gram`,
    };
  }

  const PENALTY_PROFILES = {
    standard: { id: 'standard', label: 'Standard (+2 Reward / -2 Penalty)', reward: 2.0, penalty: 2.0 },
    strict: { id: 'strict', label: 'Strict (+3 Reward / -4 Penalty)', reward: 3.0, penalty: 4.0 },
    gentle: { id: 'gentle', label: 'Gentle (+1.5 Reward / -1 Penalty)', reward: 1.5, penalty: 1.0 },
  };

  /**
   * Splits raw text into clean canonical word & punctuation tokens.
   */
  function tokenizeWords(text) {
    const cleaned = String(text ?? '')
      .toLowerCase()
      .replace(/[\r\n]+/g, ' ')
      .trim();
    if (!cleaned) return [];
    const matches = cleaned.match(/[a-z0-9]+(?:['’-][a-z0-9]+)*|[.,!?;:]/g);
    return matches ? matches.map((t) => t.replace(/’/g, "'")) : [];
  }

  /**
   * Formats token array back into natural spaced English text.
   */
  function formatTokensToText(tokens) {
    if (!Array.isArray(tokens) || tokens.length === 0) return '';
    let out = '';
    for (let i = 0; i < tokens.length; i++) {
      const tok = tokens[i];
      if (!tok) continue;
      if (/^[.,!?;:]$/.test(tok)) {
        out += tok;
      } else {
        out += (out ? ' ' : '') + tok;
      }
    }
    return out;
  }

  /**
   * Extracts raw text / Q&A strings from .txt, .md, .json, or .csv content and splits
   * them into trainable segments with context-to-next-word step count metadata.
   */
  function segmentRawText(filename, content, options = {}) {
    const {
      segmentMode = 'sentences', // 'sentences' | 'window-8' | 'window-14'
      maxSegments = 12000,
    } = options;

    const lowerName = String(filename || '').toLowerCase();
    let normalizedBlocks = [];

    if (lowerName.endsWith('.json') || content.trim().startsWith('[') || content.trim().startsWith('{')) {
      try {
        const parsed = JSON.parse(content);
        const list = Array.isArray(parsed)
          ? parsed
          : Array.isArray(parsed.data)
            ? parsed.data
            : Array.isArray(parsed.examples)
              ? parsed.examples
              : Array.isArray(parsed.trainedPairs)
                ? parsed.trainedPairs
                : null;
        if (list) {
          for (const item of list) {
            if (typeof item === 'string') {
              normalizedBlocks.push(item);
            } else if (item && typeof item === 'object') {
              const q = item.input ?? item.question ?? item.prompt ?? item.user ?? item.q ?? '';
              const a = item.output ?? item.answer ?? item.reply ?? item.response ?? item.a ?? '';
              const textField = item.text ?? item.body ?? item.content ?? '';
              if (q && a) {
                normalizedBlocks.push(`${String(q).trim()} ${String(a).trim()}`);
              } else if (textField) {
                normalizedBlocks.push(String(textField).trim());
              } else if (q) {
                normalizedBlocks.push(String(q).trim());
              }
            }
          }
        } else if (parsed && typeof parsed === 'object' && typeof parsed.text === 'string') {
          normalizedBlocks.push(parsed.text);
        }
      } catch (_) {
        // Fall through to plain text segmentation
      }
    }

    if (normalizedBlocks.length === 0) {
      normalizedBlocks = [String(content ?? '')];
    }

    const segments = [];
    const windowMatch = /^window-(\d+)$/.exec(segmentMode);
    const windowSize = windowMatch ? Math.max(4, parseInt(windowMatch[1], 10)) : 0;

    function buildSegmentEntry(index, rawToks, qToks = null, aToks = null) {
      const hasQA = Array.isArray(qToks) && qToks.length > 0 && Array.isArray(aToks) && aToks.length > 0;
      const questionTokens = hasQA ? qToks : rawToks.slice(0, 1);
      const targetTokens = hasQA ? aToks : rawToks.slice(1);
      const fullTokens = hasQA ? [...questionTokens, ...targetTokens] : rawToks;
      return {
        index,
        text: formatTokensToText(fullTokens),
        tokens: fullTokens,
        questionText: formatTokensToText(questionTokens),
        questionTokens,
        targetText: formatTokensToText(targetTokens),
        targetTokens,
        hasExplicitQA: hasQA,
      };
    }

    // Parse explicit Q->A pairs stored as "question -> answer" in blocks when present
    if (normalizedBlocks.length === 1 && windowSize === 0) {
      const rawLines = String(normalizedBlocks[0]).split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
      const qaArrowLines = rawLines.filter((l) => /^.+?\s*(?:->|=>|\t)\s*.+$/.test(l));
      if (qaArrowLines.length > 0 && qaArrowLines.length === rawLines.length) {
        for (const ln of qaArrowLines) {
          if (segments.length >= maxSegments) break;
          const m = ln.match(/^(.+?)\s*(?:->|=>|\t)\s*(.+)$/);
          if (m) {
            const qt = tokenizeWords(m[1]);
            const at = tokenizeWords(m[2]);
            if (qt.length >= 1 && at.length >= 1) {
              segments.push(buildSegmentEntry(segments.length, [...qt, ...at], qt, at));
            }
          }
        }
      }
    }

    if (segments.length > 0) {
      // Skip re-chunking explicit Q->A lines
    } else if (windowSize > 0) {
      const allTokens = [];
      for (const blk of normalizedBlocks) {
        const toks = tokenizeWords(blk);
        for (const t of toks) allTokens.push(t);
      }
      const stride = Math.max(2, windowSize - 1);
      for (let i = 0; i < allTokens.length - 1 && segments.length < maxSegments; i += stride) {
        const slice = allTokens.slice(i, i + windowSize);
        if (slice.length >= 2) {
          segments.push(buildSegmentEntry(segments.length, slice));
        }
      }
    } else {
      // Split by newlines or sentence punctuation while keeping Q? A. pairs and full sentences intact
      for (const blk of normalizedBlocks) {
        const qaObjStr = String(blk || '').trim();
        const rawParts = qaObjStr
          .split(/(?<=[.!\n])\s+|\r?\n+/)
          .map((s) => s.trim())
          .filter(Boolean);

        for (const part of rawParts) {
          if (segments.length >= maxSegments) break;
          const qSplit = part.match(/^(.+?\?)\s+(.+)$/);
          if (qSplit) {
            const qt = tokenizeWords(qSplit[1]);
            const at = tokenizeWords(qSplit[2]);
            if (qt.length >= 1 && at.length >= 1) {
              segments.push(buildSegmentEntry(segments.length, [...qt, ...at], qt, at));
              continue;
            }
          }
          const toks = tokenizeWords(part);
          if (toks.length < 2) continue;

          if (toks.length <= 48) {
            segments.push(buildSegmentEntry(segments.length, toks));
          } else {
            for (let i = 0; i < toks.length - 1 && segments.length < maxSegments; i += 24) {
              const sub = toks.slice(i, i + 28);
              if (sub.length >= 2) {
                segments.push(buildSegmentEntry(segments.length, sub));
              }
            }
          }
        }
      }
    }

    // Fallback if text has single lines or very long continuous words without punctuation
    if (segments.length === 0 && normalizedBlocks.length > 0) {
      const toks = tokenizeWords(normalizedBlocks.join(' '));
      for (let i = 0; i < toks.length - 1 && segments.length < maxSegments; i += 10) {
        const sub = toks.slice(i, i + 12);
        if (sub.length >= 2) {
          segments.push(buildSegmentEntry(segments.length, sub));
        }
      }
    }

    const vocabSet = new Set();
    let totalTokens = 0;
    let totalTransitions = 0;
    for (const seg of segments) {
      totalTokens += seg.tokens.length;
      totalTransitions += Math.max(0, seg.tokens.length - 1);
      for (const t of seg.tokens) vocabSet.add(t);
    }

    return {
      segments,
      segmentCount: segments.length,
      totalTokens,
      totalTransitions,
      vocabSize: vocabSet.size,
    };
  }

  /**
   * Variable-Order Word N-Gram Token Predictor with Explicit Penalty & Correction Learning.
   * No neural layers, no numeric activation matrices: transitions directly operate on word tokens.
   */
  class TokenChatbotModel {
    constructor(options = {}) {
      const plan = resolveNgramCyclePlan(
        options.orderMode ?? (options.maxOrder === 0 ? 'unlimited' : options.maxOrder) ?? 'unlimited',
        options.progressiveCycles
      );
      this.isUnlimited = Boolean(plan.isUnlimited || options.orderMode === 'unlimited' || options.maxOrder === Number.POSITIVE_INFINITY);
      this.maxOrder = this.isUnlimited ? Number.POSITIVE_INFINITY : plan.maxOrder;
      this.orderMode = plan.modeKey;
      this.progressiveCycles = plan.progressive;
      this.penaltyRule = PENALTY_PROFILES[options.penaltyRule]?.id || 'standard';
      // tables[contextKey] = { [nextWord]: numericScore }
      this.tables = Object.create(null);
      this.unigramCounts = Object.create(null);
      this.orderStats = TokenChatbotModel.createEmptyOrderStats();
      this.totalChecks = 0;
      this.correctCount = 0;
      this.penaltyCount = 0;
      this.correctionsCount = 0;
      this.vocabCount = 0;
    }

    static createEmptyOrderStats() {
      const stats = {};
      for (let o = 1; o <= 5; o++) {
        stats[o] = { checks: 0, hits: 0, penalties: 0 };
      }
      return stats;
    }

    getContextKey(prefixTokens, order) {
      if (!Array.isArray(prefixTokens) || prefixTokens.length < order || order <= 0) {
        return null;
      }
      return prefixTokens.slice(prefixTokens.length - order).join('\u0001');
    }

    recordVocab(tok) {
      if (!tok) return;
      if (!Object.prototype.hasOwnProperty.call(this.unigramCounts, tok)) {
        this.unigramCounts[tok] = 0;
        this.vocabCount += 1;
      }
      this.unigramCounts[tok] += 1;
    }

    adjustTransitionScore(contextKey, nextToken, delta) {
      if (!contextKey || !nextToken) return 0;
      let bucket = this.tables[contextKey];
      if (!bucket) {
        bucket = Object.create(null);
        this.tables[contextKey] = bucket;
      }
      const prev = Number(bucket[nextToken]) || 0;
      const nextVal = Math.max(-25, Math.min(250, prev + delta));
      bucket[nextToken] = Math.round(nextVal * 1000) / 1000;
      return bucket[nextToken];
    }

    /**
     * Combines matching N-gram contexts (capped up to 5 words down to 1-gram) to predict the next word.
     * Supports evaluating at a specific progressive cycle `targetOrder` or combined backoff across `1..maxOrder`.
     */
    predictNext(prefixInput, options = {}) {
      const prefixTokens = Array.isArray(prefixInput)
        ? prefixInput
        : tokenizeWords(prefixInput);
      const {
        forbidTokens = null,
        recentTokens = null,
        targetOrder = null,
        strictOrder = false,
      } = options;

      const requestedCap = targetOrder
        ? clampNgramOrder(targetOrder)
        : this.isUnlimited || this.orderMode === 'unlimited'
          ? prefixTokens.length
          : clampNgramOrder(this.maxOrder);
      const maxAvail = Math.min(requestedCap, prefixTokens.length);
      const aggregated = Object.create(null);
      let matchedOrder = 0;
      let matchedTransitions = 0;

      // Track highest order bucket explicitly to boost longer-context matches (up to unlimited words)
      for (let order = maxAvail; order >= 1; order--) {
        const key = this.getContextKey(prefixTokens, order);
        const bucket = key ? this.tables[key] : null;
        if (!bucket) continue;
        const keys = Object.keys(bucket);
        if (keys.length === 0) continue;

        let hasPositiveInBucket = false;
        for (let i = 0; i < keys.length; i++) {
          if ((Number(bucket[keys[i]]) || 0) > -10 && (!forbidTokens || !forbidTokens.has(keys[i]))) {
            hasPositiveInBucket = true;
            break;
          }
        }
        if (!hasPositiveInBucket) continue;

        if (order > matchedOrder) matchedOrder = order;
        const expOrder = Math.min(order - 1, 14);
        const orderMultiplier =
          strictOrder && targetOrder
            ? order === maxAvail
              ? 12.0
              : Math.pow(2.4, expOrder) * 0.12
            : Math.pow(4.0, expOrder);

        for (let i = 0; i < keys.length; i++) {
          const tok = keys[i];
          if (forbidTokens && forbidTokens.has(tok)) continue;
          const rawScore = Number(bucket[tok]) || 0;
          if (rawScore <= -10) continue;
          aggregated[tok] = (aggregated[tok] || 0) + rawScore * orderMultiplier;
          matchedTransitions += 1;
        }
      }

      // Soft repetition guard during multi-word generation
      if (recentTokens && recentTokens.length > 0) {
        const recentTail = recentTokens.slice(-3);
        for (const rTok of recentTail) {
          if (Object.prototype.hasOwnProperty.call(aggregated, rTok) && !/^[.,!?]$/.test(rTok)) {
            aggregated[rTok] *= 0.35;
          }
        }
      }

      const candidateEntries = Object.keys(aggregated)
        .map((token) => ({ token, rawScore: aggregated[token] }))
        .filter((item) => item.rawScore > 0)
        .sort((a, b) => b.rawScore - a.rawScore);

      // Fallback to most common unigram if prefix was completely unseen
      if (candidateEntries.length === 0) {
        const unigrams = Object.keys(this.unigramCounts)
          .filter((tok) => (!forbidTokens || !forbidTokens.has(tok)) && !/^[.,!?;:]$/.test(tok))
          .map((token) => ({ token, rawScore: this.unigramCounts[token] * 0.25 }))
          .sort((a, b) => b.rawScore - a.rawScore)
          .slice(0, 5);
        if (unigrams.length === 0) {
          return {
            predictedToken: '',
            confidence: 0,
            candidates: [],
            matchedOrder: 0,
            matchedTransitions: 0,
          };
        }
        const tot = unigrams.reduce((s, x) => s + Math.max(0.01, x.rawScore), 0);
        const top = unigrams.map((x) => ({
          token: x.token,
          score: Math.round(x.rawScore * 100) / 100,
          pct: Math.round((Math.max(0.01, x.rawScore) / tot) * 100),
        }));
        return {
          predictedToken: top[0].token,
          confidence: top[0].pct,
          candidates: top,
          matchedOrder: 0,
          matchedTransitions: 0,
        };
      }

      const top5 = candidateEntries.slice(0, 5);
      const sumTop = top5.reduce((s, c) => s + Math.max(0.001, c.rawScore), 0);
      const candidates = top5.map((c) => ({
        token: c.token,
        score: Math.round(c.rawScore * 100) / 100,
        pct: Math.max(1, Math.round((Math.max(0.001, c.rawScore) / sumTop) * 100)),
      }));

      return {
        predictedToken: candidates[0].token,
        confidence: candidates[0].pct,
        candidates,
        matchedOrder,
        matchedTransitions,
      };
    }

    /**
     * Trains a single (prefix -> targetToken) next-word step for progressive cycle `targetOrder` (1..5):
     * 1. Evaluates prediction using up to `activeOrder` previous words
     * 2. Checks if predicted === targetToken
     * 3. If WRONG -> penalizes the wrong prediction and reinforces the right word at `activeOrder` (and below if cascadeBelow)
     * 4. Re-checks to confirm the updated prediction
     */
    trainNextTokenStep(prefixTokens, targetToken, profileOverride = null, stepOptions = {}) {
      if (!Array.isArray(prefixTokens) || prefixTokens.length === 0 || !targetToken) {
        return null;
      }

      const { targetOrder = null, cascadeBelow = true } = stepOptions;
      const requestedOrder = targetOrder
        ? clampNgramOrder(targetOrder)
        : this.isUnlimited || this.orderMode === 'unlimited'
          ? prefixTokens.length
          : clampNgramOrder(this.maxOrder);
      const maxAvail = Math.min(requestedOrder, prefixTokens.length);
      const usedPrefix = prefixTokens.slice(prefixTokens.length - maxAvail);

      const prof =
        PENALTY_PROFILES[profileOverride || this.penaltyRule] || PENALTY_PROFILES.standard;
      this.recordVocab(usedPrefix[usedPrefix.length - 1]);
      this.recordVocab(targetToken);

      const beforePred = this.predictNext(usedPrefix, {
        targetOrder: requestedOrder,
        strictOrder: Boolean(targetOrder),
      });
      const predicted = beforePred.predictedToken;
      const isHit = predicted === targetToken;
      const minOrderToUpdate = cascadeBelow ? 1 : maxAvail;

      this.totalChecks += 1;
      if (!this.orderStats[maxAvail]) {
        this.orderStats[maxAvail] = { checks: 0, hits: 0, penalties: 0 };
      }
      this.orderStats[maxAvail].checks += 1;

      if (isHit) {
        this.correctCount += 1;
        this.orderStats[maxAvail].hits += 1;
        for (let order = minOrderToUpdate; order <= maxAvail; order++) {
          const key = this.getContextKey(usedPrefix, order);
          const weightFactor =
            order === maxAvail ? 0.75 + 0.35 * order : (0.35 + 0.15 * order);
          this.adjustTransitionScore(key, targetToken, prof.reward * weightFactor);
        }
        const afterPred = this.predictNext(usedPrefix, {
          targetOrder: requestedOrder,
          strictOrder: Boolean(targetOrder),
        });
        return {
          hit: true,
          penalizedToken: '',
          beforePredicted: predicted,
          afterPredicted: afterPred.predictedToken,
          targetToken,
          prefixTokens: usedPrefix,
          orderUsed: maxAvail,
          targetOrder: requestedOrder,
          candidates: afterPred.candidates,
          accuracyPct: this.getAccuracyPct(),
          orderAccuracyPct: this.getOrderAccuracyPct(maxAvail),
        };
      }

      // Wrong prediction: Penalize predicted word & Correct toward targetToken
      this.penaltyCount += 1;
      this.correctionsCount += 1;
      this.orderStats[maxAvail].penalties += 1;

      for (let order = minOrderToUpdate; order <= maxAvail; order++) {
        const key = this.getContextKey(usedPrefix, order);
        const isPrimary = order === maxAvail;
        if (predicted) {
          const penScale = isPrimary ? 0.85 + 0.25 * order : 0.35 * (order / Math.max(1, maxAvail));
          this.adjustTransitionScore(key, predicted, -prof.penalty * penScale);
        }
        const fixScale = isPrimary
          ? prof.reward + prof.penalty * (0.72 * order)
          : (prof.reward + prof.penalty * 0.45) * (order / Math.max(1, maxAvail));
        this.adjustTransitionScore(key, targetToken, fixScale);
      }

      const afterPred = this.predictNext(usedPrefix, {
        targetOrder: requestedOrder,
        strictOrder: Boolean(targetOrder),
      });
      return {
        hit: false,
        penalizedToken: predicted || '(none)',
        beforePredicted: predicted || '(none)',
        afterPredicted: afterPred.predictedToken,
        targetToken,
        prefixTokens: usedPrefix,
        orderUsed: maxAvail,
        targetOrder: requestedOrder,
        candidates: afterPred.candidates,
        accuracyPct: this.getAccuracyPct(),
        orderAccuracyPct: this.getOrderAccuracyPct(maxAvail),
      };
    }

    /**
     * Trains an entire segment of tokens sequentially at a target N-gram order (1..5),
     * returning the step log for animated replay or summary.
     */
    trainSegment(segmentTokensOrObj, options = {}) {
      const segObj = Array.isArray(segmentTokensOrObj)
        ? { tokens: segmentTokensOrObj, questionTokens: segmentTokensOrObj.slice(0, 1), targetTokens: segmentTokensOrObj.slice(1) }
        : segmentTokensOrObj;
      const segmentTokens = segObj?.tokens || [];
      const {
        recordSteps = false,
        penaltyRule = null,
        targetOrder = null,
        cascadeBelow = true,
      } = options;
      const steps = recordSteps ? [] : null;
      let segHits = 0;
      let segPenalties = 0;
      const rawCap = targetOrder
        ? clampNgramOrder(targetOrder)
        : this.isUnlimited || this.orderMode === 'unlimited'
          ? Math.max(1, segmentTokens.length - 1)
          : clampNgramOrder(this.maxOrder);
      const ctxOrder = Number.isFinite(rawCap) ? rawCap : Math.max(1, segmentTokens.length - 1);

      for (let t = 1; t < segmentTokens.length; t++) {
        const start = Math.max(0, t - ctxOrder);
        const prefix = segmentTokens.slice(start, t);
        const target = segmentTokens[t];
        const res = this.trainNextTokenStep(prefix, target, penaltyRule, {
          targetOrder: ctxOrder,
          cascadeBelow,
        });
        if (res) {
          if (res.hit) segHits += 1;
          else segPenalties += 1;
          if (steps) {
            steps.push({
              ...res,
              prefixTokens: res.prefixTokens ? res.prefixTokens.slice() : prefix.slice(),
              targetToken: target,
              questionText: segObj?.questionText || '',
              expectedSentence: segObj?.targetText || formatTokensToText(segmentTokens.slice(1)),
            });
          }
        }
      }

      return {
        stepCount: Math.max(0, segmentTokens.length - 1),
        segHits,
        segPenalties,
        targetOrder: ctxOrder,
        steps,
      };
    }

    /**
     * Autoregressive "Verify-Until-Exact-Sentence" trainer:
     * 1. Displays the Question/Seed first, then progressively predicts Word 1, Word 2 (Bigram+),
     *    Word 3 (Trigram+), ..., Word N (Unlimited N-Grams) up to the complete output sentence.
     * 2. Penalizes any wrong predicted word and boosts the expected word cleanly, repeating
     *    rollout verification until all words of the full sentence match accurately (or max passes).
     */
    trainSegmentUntilExact(segmentObj, options = {}) {
      const tokens = Array.isArray(segmentObj) ? segmentObj : segmentObj?.tokens || [];
      if (tokens.length < 2) {
        return { exactSentenceMatch: false, passesUsed: 0, chainSteps: [], segHits: 0, segPenalties: 0 };
      }
      const qToks = Array.isArray(segmentObj?.questionTokens) && segmentObj.questionTokens.length > 0
        ? segmentObj.questionTokens
        : tokens.slice(0, 1);
      const targetToks = Array.isArray(segmentObj?.targetTokens) && segmentObj.targetTokens.length > 0
        ? segmentObj.targetTokens
        : tokens.slice(1);
      const {
        penaltyRule = null,
        maxVerifyPasses = 10,
        targetOrder = null,
      } = options;

      let totalHits = 0;
      let totalPenalties = 0;
      let passesUsed = 0;
      let exactSentenceMatch = false;
      let finalChainSteps = [];
      let lastGenerated = [];

      for (let pass = 1; pass <= maxVerifyPasses; pass++) {
        passesUsed = pass;
        // Phase A: Teach progressive individual Bigram (2), Trigram (3), and Full-Context transitions
        const effCap = targetOrder && Number.isFinite(Number(targetOrder))
          ? Number(targetOrder)
          : this.isUnlimited || this.orderMode === 'unlimited'
            ? tokens.length - 1
            : clampNgramOrder(this.maxOrder);
        if (pass === 1) {
          const warmupOrders = [2, 3];
          if (effCap > 3) warmupOrders.push(effCap);
          for (const ord of warmupOrders) {
            const ordCap = Math.min(effCap, ord);
            if (ordCap >= 2) {
              const rWarm = this.trainSegment(tokens, { targetOrder: ordCap, cascadeBelow: true, penaltyRule });
              totalHits += rWarm.segHits;
              totalPenalties += rWarm.segPenalties;
            }
          }
        }

        // Phase B: Autoregressive Rollout from Question -> 1st word -> 2nd (Bigram+) -> 3rd (Trigram+) -> ... -> Nth word
        const curPrefix = qToks.slice();
        const generated = [];
        const chainSteps = [];
        let allMatched = true;

        for (let i = 0; i < targetToks.length; i++) {
          const expectedTok = targetToks[i];
          const winLimit = Math.min(effCap, curPrefix.length);
          const windowPrefix = curPrefix.slice(curPrefix.length - winLimit);
          const pred = this.predictNext(windowPrefix);
          const predictedTok = pred.predictedToken || '';
          const stepHit = predictedTok === expectedTok;
          if (!stepHit) allMatched = false;

          if (!stepHit) {
            const fixStep = this.trainNextTokenStep(windowPrefix, expectedTok, penaltyRule, {
              targetOrder: winLimit,
              cascadeBelow: true,
            });
            if (fixStep) {
              if (fixStep.hit) totalHits += 1;
              else totalPenalties += 1;
            }
            curPrefix.push(expectedTok);
            generated.push(predictedTok || expectedTok);
          } else {
            this.trainNextTokenStep(windowPrefix, expectedTok, penaltyRule, {
              targetOrder: winLimit,
              cascadeBelow: false,
            });
            totalHits += 1;
            curPrefix.push(expectedTok);
            generated.push(predictedTok);
          }

          const usedLen = Math.max(1, windowPrefix.length);
          const gramTag = usedLen === 1 ? '1-Gram' : usedLen === 2 ? 'Bigram' : usedLen === 3 ? 'Trigram' : `${usedLen}-Gram`;
          chainSteps.push({
            stepIndex: i + 1,
            orderUsed: usedLen,
            targetOrder: winLimit,
            gramLabel: gramTag,
            prefixTokens: windowPrefix.slice(),
            beforePredicted: predictedTok || '(none)',
            targetToken: expectedTok,
            afterPredicted: expectedTok,
            hit: stepHit,
            candidates: pred.candidates || [],
            generatedSoFar: formatTokensToText(generated),
          });
        }

        finalChainSteps = chainSteps;
        lastGenerated = generated;
        if (allMatched) {
          exactSentenceMatch = true;
          break;
        }
      }

      return {
        exactSentenceMatch,
        passesUsed,
        questionText: formatTokensToText(qToks),
        expectedText: formatTokensToText(targetToks),
        generatedText: formatTokensToText(lastGenerated),
        chainSteps: finalChainSteps,
        segHits: totalHits,
        segPenalties: totalPenalties,
      };
    }

    /**
     * Generates outputs individually with Bigram (2), Trigram (3), and Unlimited N-Grams (1->Full)
     * plus the exact step-by-step prediction trace for the top display panel.
     */
    evaluatePromptWithGrams(promptText, expectedText = '') {
      const promptTokens = tokenizeWords(promptText);
      const expectedTokens = tokenizeWords(expectedText);
      if (promptTokens.length === 0) {
        return {
          questionText: '',
          bigramText: '',
          trigramText: '',
          unlimitedText: '',
          expectedText: formatTokensToText(expectedTokens),
          exactMatch: false,
          chainSteps: [],
          highestOrder: 0,
        };
      }

      const rolloutWithOrder = (fixedOrder = null, limitCount = null) => {
        const capCount = limitCount || (expectedTokens.length > 0 ? expectedTokens.length : DEFAULT_MAX_REPLY_TOKENS);
        const ctx = promptTokens.slice();
        const gen = [];
        const steps = [];
        let maxOrd = 0;

        for (let i = 0; i < capCount; i++) {
          const pred = fixedOrder
            ? this.predictNext(ctx.slice(-fixedOrder), { targetOrder: fixedOrder, strictOrder: true, recentTokens: gen })
            : this.predictNext(ctx, { recentTokens: gen });
          if (!pred.predictedToken) break;
          const tok = pred.predictedToken;
          gen.push(tok);
          if ((pred.matchedOrder || 0) > maxOrd) maxOrd = pred.matchedOrder || 0;
          const expTok = expectedTokens[i] || null;
          steps.push({
            stepIndex: i + 1,
            prefixTokens: ctx.slice(),
            predictedToken: tok,
            expectedToken: expTok,
            hit: expTok ? tok === expTok : true,
            confidence: pred.confidence,
            matchedOrder: pred.matchedOrder || Math.min(ctx.length, fixedOrder || ctx.length),
            candidates: pred.candidates || [],
            generatedSoFar: formatTokensToText(gen),
          });
          ctx.push(tok);
          if (!expectedTokens.length && (tok === '.' || tok === '!' || tok === '?') && gen.length >= 2) {
            break;
          }
        }
        return { text: formatTokensToText(gen), tokens: gen, steps, maxOrd };
      };

      const bi = rolloutWithOrder(2);
      const tri = rolloutWithOrder(3);
      const unlim = rolloutWithOrder(this.isUnlimited || this.orderMode === 'unlimited' ? null : clampNgramOrder(this.maxOrder));
      const exactMatch =
        expectedTokens.length > 0 &&
        unlim.tokens.length === expectedTokens.length &&
        unlim.tokens.every((t, idx) => t === expectedTokens[idx]);

      return {
        questionText: formatTokensToText(promptTokens),
        bigramText: bi.text,
        trigramText: tri.text,
        unlimitedText: unlim.text,
        expectedText: formatTokensToText(expectedTokens),
        exactMatch,
        chainSteps: unlim.steps,
        highestOrder: unlim.maxOrd,
      };
    }

    /**
     * Manually penalizes a wrong reply token after a prompt and teaches the right next word.
     */
    applyManualPenaltyAndCorrection(promptText, wrongTokenRaw, rightWordRaw) {
      const prefix = tokenizeWords(promptText);
      const rightTokens = tokenizeWords(rightWordRaw);
      const wrongTokens = tokenizeWords(wrongTokenRaw);
      if (prefix.length === 0 || rightTokens.length === 0) return null;

      const wrongTok = wrongTokens[0] || '';
      const prof = PENALTY_PROFILES[this.penaltyRule] || PENALTY_PROFILES.standard;
      const winLimit = this.isUnlimited || this.orderMode === 'unlimited' ? UNLIMITED_HARD_SANITY_CAP : clampNgramOrder(this.maxOrder);
      const ctxTokens = prefix.slice(-winLimit);
      const maxAvail = Math.min(winLimit, ctxTokens.length);

      for (let i = 0; i < rightTokens.length; i++) {
        const target = rightTokens[i];
        this.recordVocab(target);
        const curPrefix = [...ctxTokens, ...rightTokens.slice(0, i)].slice(-winLimit);
        const avail = Math.min(winLimit, curPrefix.length);
        for (let order = 1; order <= avail; order++) {
          const key = this.getContextKey(curPrefix, order);
          if (i === 0 && wrongTok && wrongTok !== target) {
            this.adjustTransitionScore(key, wrongTok, -(prof.penalty * 2.0));
          }
          this.adjustTransitionScore(key, target, prof.reward * 2.5);
        }
      }

      if (wrongTok) this.penaltyCount += 1;
      this.correctionsCount += 1;

      const updatedPred = this.predictNext(ctxTokens.slice(-maxAvail));
      return {
        promptTokens: ctxTokens,
        penalizedToken: wrongTok || '(unmatched)',
        correctedTo: rightTokens[0],
        afterPredicted: updatedPred.predictedToken,
        candidates: updatedPred.candidates,
      };
    }

    /**
     * Generates a multi-word chatbot response starting from `promptText`, predicting token by token.
     */
    generateReply(promptText, maxTokens = DEFAULT_MAX_REPLY_TOKENS) {
      const promptTokens = tokenizeWords(promptText);
      if (promptTokens.length === 0) {
        return { replyText: '', generatedTokens: [] };
      }

      const ctxLimit = this.isUnlimited || this.orderMode === 'unlimited' ? UNLIMITED_HARD_SANITY_CAP : clampNgramOrder(this.maxOrder);
      const context = promptTokens.slice(-ctxLimit);
      const generated = [];
      const trace = [];

      for (let step = 0; step < maxTokens; step++) {
        const pred = this.predictNext(context, { recentTokens: generated });
        if (!pred.predictedToken) break;
        const tok = pred.predictedToken;
        generated.push(tok);
        trace.push({
          token: tok,
          confidence: pred.confidence,
          matchedOrder: pred.matchedOrder,
          candidates: pred.candidates,
        });
        context.push(tok);
        if (context.length > ctxLimit) {
          context.shift();
        }
        // Stop cleanly at end-of-sentence punctuation once at least 1 content word was produced
        if ((tok === '.' || tok === '!' || tok === '?') && generated.length >= 2) {
          break;
        }
      }

      return {
        replyText: formatTokensToText(generated),
        generatedTokens: trace,
      };
    }

    getAccuracyPct() {
      if (this.totalChecks <= 0) return 0;
      return Math.round((this.correctCount / this.totalChecks) * 1000) / 10;
    }

    getOrderAccuracyPct(order) {
      const st = this.orderStats?.[Math.max(1, Math.round(Number(order) || 1))];
      if (!st || st.checks <= 0) return 0;
      return Math.round((st.hits / st.checks) * 1000) / 10;
    }

    getTransitionCount() {
      let count = 0;
      const ctxKeys = Object.keys(this.tables);
      for (let i = 0; i < ctxKeys.length; i++) {
        count += Object.keys(this.tables[ctxKeys[i]]).length;
      }
      return count;
    }

    /**
     * Extracts active context window size, unique vocabulary tokens, corpus/segment token count,
     * learned transition counts, and per-order N-gram breakdown from the chatbot model.
     */
    getModelSummary(segments = null) {
      const perOrderTransitions = {};
      const ctxKeys = Object.keys(this.tables);
      let totalTransitions = 0;
      let highestPopulatedOrder = 0;

      for (let i = 0; i < ctxKeys.length; i++) {
        const key = ctxKeys[i];
        const ord = Math.max(1, key.split('\u0001').length);
        const len = Object.keys(this.tables[key]).length;
        if (len > 0) {
          perOrderTransitions[ord] = (perOrderTransitions[ord] || 0) + len;
          totalTransitions += len;
          if (ord > highestPopulatedOrder) highestPopulatedOrder = ord;
        }
      }

      const segmentTokenCount = Array.isArray(segments)
        ? segments.reduce((sum, seg) => sum + (Array.isArray(seg?.tokens) ? seg.tokens.length : 0), 0)
        : 0;

      const maxStatKey = Math.max(
        5,
        highestPopulatedOrder,
        ...Object.keys(this.orderStats || {}).map((k) => Number(k) || 0)
      );
      const perOrder = {};
      for (let o = 1; o <= maxStatKey; o++) {
        const st = this.orderStats?.[o] || { checks: 0, hits: 0, penalties: 0 };
        perOrder[o] = {
          order: o,
          transitions: perOrderTransitions[o] || 0,
          checks: st.checks || 0,
          hits: st.hits || 0,
          penalties: st.penalties || 0,
          accuracyPct: st.checks > 0 ? Math.round((st.hits / st.checks) * 1000) / 10 : 0,
        };
      }

      const isUnlimitedMode = Boolean(this.isUnlimited || this.orderMode === 'unlimited' || !Number.isFinite(this.maxOrder));
      const contextWindow = isUnlimitedMode
        ? Math.max(highestPopulatedOrder, 5)
        : clampNgramOrder(this.maxOrder);
      return {
        contextWindow,
        isUnlimitedGrams: isUnlimitedMode,
        maxCapOrder: isUnlimitedMode ? Number.POSITIVE_INFINITY : contextWindow,
        activeLearnedOrder: highestPopulatedOrder,
        progressive: Boolean(this.progressiveCycles),
        orderMode: this.orderMode || (isUnlimitedMode ? 'unlimited' : String(contextWindow)),
        vocabTokens: this.vocabCount,
        segmentTokenCount,
        totalChecks: this.totalChecks,
        totalTransitions,
        maxReplyTokens: DEFAULT_MAX_REPLY_TOKENS,
        accuracyPct: this.getAccuracyPct(),
        perOrder,
      };
    }

    exportState() {
      return {
        kind: 'token-chatbot-v3',
        maxOrder: this.isUnlimited ? 0 : this.maxOrder,
        isUnlimited: Boolean(this.isUnlimited),
        orderMode: this.orderMode,
        progressiveCycles: this.progressiveCycles,
        penaltyRule: this.penaltyRule,
        tables: this.tables,
        unigramCounts: this.unigramCounts,
        orderStats: this.orderStats,
        totalChecks: this.totalChecks,
        correctCount: this.correctCount,
        penaltyCount: this.penaltyCount,
        correctionsCount: this.correctionsCount,
        vocabCount: this.vocabCount,
      };
    }

    static fromExport(data) {
      const model = new TokenChatbotModel({
        orderMode: data?.isUnlimited ? 'unlimited' : (data?.orderMode ?? (data?.maxOrder === 0 ? 'unlimited' : data?.maxOrder) ?? 'unlimited'),
        maxOrder: data?.isUnlimited || data?.maxOrder === 0 ? Number.POSITIVE_INFINITY : (data?.maxOrder || 5),
        progressiveCycles: data?.progressiveCycles,
        penaltyRule: data?.penaltyRule || 'standard',
      });
      if (data && typeof data === 'object') {
        if (data.tables && typeof data.tables === 'object') {
          const clonedTables = Object.create(null);
          const ctxKeys = Object.keys(data.tables);
          for (let i = 0; i < ctxKeys.length; i++) {
            const k = ctxKeys[i];
            const srcBucket = data.tables[k];
            if (!srcBucket || typeof srcBucket !== 'object') continue;
            const dstBucket = Object.create(null);
            const tokKeys = Object.keys(srcBucket);
            for (let j = 0; j < tokKeys.length; j++) {
              dstBucket[tokKeys[j]] = Number(srcBucket[tokKeys[j]]) || 0;
            }
            clonedTables[k] = dstBucket;
          }
          model.tables = clonedTables;
        }
        if (data.unigramCounts && typeof data.unigramCounts === 'object') {
          const clonedUnigrams = Object.create(null);
          const uKeys = Object.keys(data.unigramCounts);
          for (let i = 0; i < uKeys.length; i++) {
            clonedUnigrams[uKeys[i]] = Number(data.unigramCounts[uKeys[i]]) || 0;
          }
          model.unigramCounts = clonedUnigrams;
        }
        if (data.orderStats && typeof data.orderStats === 'object') {
          const stats = TokenChatbotModel.createEmptyOrderStats();
          for (const k of Object.keys(data.orderStats)) {
            const o = Number(k);
            const srcSt = data.orderStats[k];
            if (o >= 1 && srcSt && typeof srcSt === 'object') {
              stats[o] = {
                checks: Number(srcSt.checks) || 0,
                hits: Number(srcSt.hits) || 0,
                penalties: Number(srcSt.penalties) || 0,
              };
            }
          }
          model.orderStats = stats;
        }
        model.totalChecks = Number(data.totalChecks) || 0;
        model.correctCount = Number(data.correctCount) || 0;
        model.penaltyCount = Number(data.penaltyCount) || 0;
        model.correctionsCount = Number(data.correctionsCount) || 0;
        model.vocabCount =
          Number(data.vocabCount) || Object.keys(model.unigramCounts).length;
      }
      return model;
    }
  }

  function estimateChatbotStorageStats(model, segmentsCount = 0) {
    const vocabCount = model ? model.vocabCount : 0;
    const transitions = model ? model.getTransitionCount() : 0;
    const estimatedBytes = Math.round(vocabCount * 28 + transitions * 36 + segmentsCount * 96 + 512);
    const estimatedMB = estimatedBytes / (1024 * 1024);
    return {
      vocabCount,
      transitions,
      estimatedBytes,
      estimatedMB,
      maxBytes: MAX_CHATBOT_BYTES,
      isUnlimited: true,
      exceedsLimit: false,
      usagePercent: estimatedBytes === 0 ? 0 : Math.min(100, Math.log10(1 + estimatedMB) * 38),
    };
  }

  return {
    MAX_CHATBOT_BYTES,
    MAX_NGRAM_ORDER,
    NGRAM_MODE_SPECS,
    PENALTY_PROFILES,
    clampNgramOrder,
    resolveNgramCyclePlan,
    tokenizeWords,
    formatTokensToText,
    segmentRawText,
    TokenChatbotModel,
    estimateChatbotStorageStats,
  };
});
