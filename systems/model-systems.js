(function (root, factory) {
  if (typeof module === 'object' && module.exports) {
    module.exports = factory();
  } else {
    root.ModelSystemsModule = factory();
  }
})(typeof globalThis !== 'undefined' ? globalThis : this, function () {
  'use strict';

  /**
   * Independent Neural Network Model System:
   * Manages neural network projects, requests CPU + GPU workers only while active,
   * and immediately suspends (0% allocated compute) when switched to Token mode.
   */
  class NeuralModelSystem {
    constructor() {
      this.id = 'neural-model';
      this.name = 'Neural Network System';
      this.kernel = null;
      this.active = true;
      this.projectName = 'Project 1';
      this.architecture = '3-4-2';
      this.paramCount = 26;
      this.trainingState = 'idle';
    }

    attachKernel(kernel) {
      this.kernel = kernel;
    }

    activate() {
      this.active = true;
      if (this.kernel?.bridge) {
        this.kernel.bridge.request('resource<->model', this.id, 'resource', 'request_resources', {
          status: 'ACTIVE',
          summary: `${this.name} requested compute/GPU pool`,
        });
      }
    }

    suspend() {
      this.active = false;
      this.trainingState = 'suspended';
      if (this.kernel?.bridge) {
        this.kernel.bridge.request('resource<->model', this.id, 'resource', 'release_resources', {
          summary: `${this.name} suspended (unused resources freed)`,
        });
      }
    }

    updateModelMeta({ projectName, architecture, paramCount, trainingState } = {}) {
      if (projectName !== undefined) this.projectName = projectName;
      if (architecture !== undefined) this.architecture = architecture;
      if (Number.isFinite(Number(paramCount))) this.paramCount = Number(paramCount);
      if (trainingState !== undefined) this.trainingState = trainingState;
    }

    onBridgeMessage(pkt) {
      if (pkt?.action === 'external_data_ready' && this.active) {
        return { ok: true, acceptedBy: this.id };
      }
      return { ok: true };
    }

    getStatus() {
      return {
        id: this.id,
        name: this.name,
        state: this.active ? 'ACTIVE' : 'SUSPENDED',
        role: 'Feedforward / Autoencoder Engine',
        summary: this.active
          ? `${this.projectName} [${this.architecture}] · ${this.trainingState}`
          : 'Suspended · 0% CPU / 0 GPU spent',
      };
    }
  }

  /**
   * Independent Token-Based Model System:
   * Manages non-NN N-gram word prediction & penalty learning, suspends cleanly when NN runs,
   * and frees GPU shaders when active (using CPU workers only).
   */
  class TokenModelSystem {
    constructor() {
      this.id = 'token-model';
      this.name = 'Token-Based System';
      this.kernel = null;
      this.active = false;
      this.projectName = 'Chatbot';
      this.vocabCount = 0;
      this.segmentsCount = 0;
      this.trainingState = 'suspended';
    }

    attachKernel(kernel) {
      this.kernel = kernel;
    }

    activate() {
      this.active = true;
      if (this.kernel?.bridge) {
        this.kernel.bridge.request('resource<->model', this.id, 'resource', 'request_resources', {
          status: 'ACTIVE',
          gpuCount: 0,
          gpuSharePct: 0,
          summary: `${this.name} requested CPU workers (0 GPU overhead)`,
        });
      }
    }

    suspend() {
      this.active = false;
      this.trainingState = 'suspended';
      if (this.kernel?.bridge) {
        this.kernel.bridge.request('resource<->model', this.id, 'resource', 'release_resources', {
          summary: `${this.name} suspended (0% compute spent)`,
        });
      }
    }

    updateModelMeta({ projectName, vocabCount, segmentsCount, trainingState } = {}) {
      if (projectName !== undefined) this.projectName = projectName;
      if (Number.isFinite(Number(vocabCount))) this.vocabCount = Number(vocabCount);
      if (Number.isFinite(Number(segmentsCount))) this.segmentsCount = Number(segmentsCount);
      if (trainingState !== undefined) this.trainingState = trainingState;
    }

    onBridgeMessage(pkt) {
      if (pkt?.action === 'external_data_ready' && this.active) {
        return { ok: true, acceptedBy: this.id };
      }
      return { ok: true };
    }

    getStatus() {
      return {
        id: this.id,
        name: this.name,
        state: this.active ? 'ACTIVE' : 'SUSPENDED',
        role: 'Token N-Gram & Penalty Engine',
        summary: this.active
          ? `${this.projectName} · ${this.vocabCount} vocab · ${this.segmentsCount} segs`
          : 'Suspended · 0% CPU / 0 Workers spent',
      };
    }
  }

  return {
    NeuralModelSystem,
    TokenModelSystem,
  };
});
