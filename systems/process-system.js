(function (root, factory) {
  if (typeof module === 'object' && module.exports) {
    module.exports = factory();
  } else {
    root.ProcessPerformanceSystemModule = factory();
  }
})(typeof globalThis !== 'undefined' ? globalThis : this, function () {
  'use strict';

  /**
   * Process & Performance Management System:
   * Coordinates active compute processes (training, validation, auto-adjust, load tests),
   * enforces the 70% vs 100% performance ceiling, and streams process health metrics.
   */
  class ProcessPerformanceSystem {
    constructor() {
      this.id = 'process';
      this.name = 'Process & Perf Manager';
      this.kernel = null;
      this.activeProcess = 'idle';
      this.loadCapPct = 70;
      this.workerCount = 4;
      this.busyWorkers = 0;
      this.opsPerSec = 0;
      this.trainingSpeed = 'max';
      this.batchSize = 'auto';
      this.stageLabel = 'Idle';
      this.activeGpuCount = 0;
      this.healthState = 'OPTIMAL';
      this.history = [];
    }

    attachKernel(kernel) {
      this.kernel = kernel;
    }

    onBridgeMessage(pkt) {
      if (pkt?.action === 'cap_updated') {
        this.loadCapPct = Number(pkt.payload?.loadCapPct) >= 95 ? 100 : 70;
      }
      return { ok: true };
    }

    reportProcessState({ activeProcess, loadCapPct, workerCount, busyWorkers, opsPerSec, trainingSpeed, batchSize, stageLabel, activeGpuCount } = {}) {
      if (activeProcess !== undefined) this.activeProcess = activeProcess || 'idle';
      if (loadCapPct !== undefined) this.loadCapPct = Number(loadCapPct) >= 95 ? 100 : 70;
      if (workerCount !== undefined) this.workerCount = Math.max(1, Number(workerCount) || 1);
      if (busyWorkers !== undefined) this.busyWorkers = Math.max(0, Number(busyWorkers) || 0);
      if (opsPerSec !== undefined) this.opsPerSec = Math.max(0, Number(opsPerSec) || 0);
      if (trainingSpeed !== undefined) this.trainingSpeed = String(trainingSpeed || 'max');
      if (batchSize !== undefined) this.batchSize = String(batchSize || 'auto');
      if (stageLabel !== undefined) this.stageLabel = String(stageLabel || 'Idle');
      if (activeGpuCount !== undefined) this.activeGpuCount = Math.max(0, Number(activeGpuCount) || 0);

      this.healthState =
        this.busyWorkers >= this.workerCount && this.loadCapPct >= 95 ? 'MAX PUSH' : 'SMOOTH';

      if (this.kernel?.bridge) {
        this.kernel.bridge.emit('process<->resource', this.id, 'resource', 'perf_tick', {
          activeProcess: this.activeProcess,
          loadCapPct: this.loadCapPct,
          busyWorkers: this.busyWorkers,
          workerCount: this.workerCount,
          trainingSpeed: this.trainingSpeed,
          batchSize: this.batchSize,
          activeGpuCount: this.activeGpuCount,
          summary: `${this.activeProcess} · ${this.trainingSpeed}x B:${this.batchSize} · ${this.activeGpuCount}G/${this.busyWorkers}W @ ${this.loadCapPct}%`,
        });
      }
    }

    getStatus() {
      const mOps = this.opsPerSec > 0 ? ` · ${(this.opsPerSec / 1e6).toFixed(1)}M ops/s` : '';
      const spd = this.trainingSpeed === 'max' ? 'MAX' : `${this.trainingSpeed}x`;
      return {
        id: this.id,
        name: this.name,
        state: this.activeProcess === 'idle' ? 'STANDBY' : 'ACTIVE',
        role: 'Independent Background Trainer & Speed/Batch',
        summary: `${this.activeProcess} (${this.loadCapPct}% Cap · Speed ${spd} · Batch ${this.batchSize} · ${this.activeGpuCount}G/${this.workerCount}W)${mOps}`,
      };
    }
  }

  return { ProcessPerformanceSystem };
});
