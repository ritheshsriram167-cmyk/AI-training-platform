(function (root, factory) {
  if (typeof module === 'object' && module.exports) {
    module.exports = factory();
  } else {
    root.GraphicsProcessingSystemModule = factory();
  }
})(typeof globalThis !== 'undefined' ? globalThis : this, function () {
  'use strict';

  /**
   * Graphics Processing System:
   * Dedicated to calm, slow constant-rate animations on the Animation CPU core
   * (~32 FPS) completely decoupled from compute speed while keeping NN shapes/animations intact.
   */
  class GraphicsProcessingSystem {
    constructor() {
      this.id = 'graphics';
      this.name = 'Graphics Processing System';
      this.kernel = null;
      this.dedicatedThread = false;
      this.targetFps = 32;
      this.maxDpr = 3;
      this.activeAnimationType = 'idle';
      this.lastReportedFps = 0;
      this.loadTestActive = false;
      this.skippedCount = 0;
      this.liveStageTarget = 'Idle';
    }

    attachKernel(kernel) {
      this.kernel = kernel;
    }

    onBridgeMessage(pkt) {
      const { action, payload } = pkt || {};
      if (action === 'set_cloud_profile') {
        this.maxDpr = payload?.isCloud ? 2 : 3;
      } else if (action === 'anim_state_changed') {
        this.activeAnimationType = payload?.type || 'idle';
      }
      return { ok: true };
    }

    configure({ dedicatedThread, isCloud, loadTestActive, fps, skippedCount, liveStageTarget } = {}) {
      if (typeof dedicatedThread === 'boolean') this.dedicatedThread = dedicatedThread;
      if (typeof isCloud === 'boolean') this.maxDpr = isCloud ? 2 : 3;
      if (typeof loadTestActive === 'boolean') this.loadTestActive = loadTestActive;
      if (Number.isFinite(Number(fps))) this.lastReportedFps = Number(fps);
      if (Number.isFinite(Number(skippedCount))) this.skippedCount = Math.max(0, Number(skippedCount));
      if (liveStageTarget !== undefined) this.liveStageTarget = String(liveStageTarget || 'Idle');
      if (this.kernel?.bridge) {
        this.kernel.bridge.emit('graphics<->resource', this.id, 'resource', 'graphics_telemetry', {
          targetFps: this.targetFps,
          maxDpr: this.maxDpr,
          dedicatedThread: this.dedicatedThread,
          skippedCount: this.skippedCount,
          summary: `Fixed Calm Anim (${this.liveStageTarget} · Skipped ${this.skippedCount})`,
        });
      }
    }

    setAnimationState(animType) {
      const next = animType || 'idle';
      if (next !== this.activeAnimationType) {
        this.activeAnimationType = next;
        this.kernel?.notifyChange();
      }
    }

    getStatus() {
      const modeLbl = this.dedicatedThread ? 'OffscreenCPU Thread' : 'Main Canvas 2D';
      return {
        id: this.id,
        name: this.name,
        state: this.loadTestActive ? 'STRESS' : 'ACTIVE',
        role: 'Independent Fixed-Rate Skippable Animator (~32 FPS)',
        summary: `${modeLbl} · ${this.activeAnimationType} (${this.liveStageTarget} · Skipped ${this.skippedCount})`,
      };
    }
  }

  return { GraphicsProcessingSystem };
});
