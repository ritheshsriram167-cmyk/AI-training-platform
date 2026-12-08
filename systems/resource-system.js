(function (root, factory) {
  if (typeof module === 'object' && module.exports) {
    module.exports = factory();
  } else {
    root.ResourceManagementSystemModule = factory();
  }
})(typeof globalThis !== 'undefined' ? globalThis : this, function () {
  'use strict';

  /**
   * Resource Management System:
   * - Splits CPU cores (Animation, Offload, Active Model Compute), GPUs, and memory budgets
   * - Reclaims resources from unused subsystems (0% allocated when inactive/suspended)
   * - Enforces global 70% Smooth default vs 100% Max Push hardware cap
   */
  class ResourceManagementSystem {
    constructor() {
      this.id = 'resource';
      this.name = 'Resource Management System';
      this.kernel = null;
      this.rawEnv = {
        totalCores: 4,
        cpuModel: 'Host CPU',
        cpuUsagePct: 0,
        perCorePct: [],
        memoryTotalMB: 0,
        memoryFreeMB: 0,
        memoryUsedMB: 0,
        gpus: [],
        gpuAvailable: false,
        gpuCount: 0,
        vramTotalMB: 0,
        offloadEnabled: true,
        isCloud: false,
      };
      this.loadCapPct = 70;
      this.hardwareMode = 'cpu-gpu-all';
      this.activeModelId = 'neural-model';
      this.allocations = new Map([
        ['graphics', { status: 'ACTIVE', cpuCores: 1, gpuCount: 0, cpuSharePct: 0, gpuSharePct: 0 }],
        ['neural-model', { status: 'ACTIVE', cpuCores: 2, gpuCount: 1, cpuSharePct: 70, gpuSharePct: 70 }],
        ['token-model', { status: 'SUSPENDED', cpuCores: 0, gpuCount: 0, cpuSharePct: 0, gpuSharePct: 0 }],
        ['storage', { status: 'STANDBY', cpuCores: 1, gpuCount: 0, cpuSharePct: 5, gpuSharePct: 0 }],
        ['plugin', { status: 'STANDBY', cpuCores: 0, gpuCount: 0, cpuSharePct: 0, gpuSharePct: 0 }],
      ]);
    }

    attachKernel(kernel) {
      this.kernel = kernel;
      this._recomputeAllocations('boot');
    }

    onBridgeMessage(pkt) {
      const { action, from, payload } = pkt || {};
      if (action === 'request_resources') {
        return this.grantRequest(from, payload);
      }
      if (action === 'release_resources') {
        return this.releaseSubsystem(from);
      }
      if (action === 'set_load_cap') {
        return this.setLoadCap(payload?.loadCapPct);
      }
      if (action === 'set_hardware_mode') {
        return this.setHardwareMode(payload?.hardwareMode, payload?.gpuCount);
      }
      return { ok: true };
    }

    updateEnvironment(env) {
      if (!env || typeof env !== 'object') return;
      this.rawEnv = { ...this.rawEnv, ...env };
      this._recomputeAllocations('env_update');
    }

    setLoadCap(pct) {
      const next = Number(pct) >= 95 ? 100 : 70;
      if (next !== this.loadCapPct) {
        this.loadCapPct = next;
        this._recomputeAllocations(`cap_${next}`);
        if (this.kernel?.bridge) {
          this.kernel.bridge.emit('process<->resource', this.id, 'process', 'cap_updated', {
            loadCapPct: next,
            summary: `Global load cap set to ${next}%`,
          });
        }
      }
      return this.loadCapPct;
    }

    setHardwareMode(mode, _gpuCount = null) {
      this.hardwareMode = mode || 'cpu-gpu-all';
      this._recomputeAllocations(`hw_${this.hardwareMode}`);
      return this.hardwareMode;
    }

    /**
     * Reclaims compute resources immediately from suspended model engines so an unused
     * Neural or Token system spends ZERO CPU workers and ZERO GPU budget.
     */
    reclaimInactiveModels(activeModelId, inactiveModelId) {
      this.activeModelId = activeModelId;
      if (inactiveModelId) {
        this.allocations.set(inactiveModelId, {
          status: 'SUSPENDED',
          cpuCores: 0,
          gpuCount: 0,
          cpuSharePct: 0,
          gpuSharePct: 0,
          reason: 'Suspended while unused (0% waste)',
        });
      }
      this._recomputeAllocations(`model_switch:${activeModelId}`);
      if (this.kernel?.bridge) {
        this.kernel.bridge.emit('resource<->model', this.id, activeModelId, 'allocation_granted', {
          allocation: this.allocations.get(activeModelId),
          suspended: inactiveModelId,
          summary: `Allocated resources to ${activeModelId}; reclaimed 100% from ${inactiveModelId}`,
        });
      }
    }

    grantRequest(subsystemId, spec = {}) {
      const existing = this.allocations.get(subsystemId) || {
        status: 'ACTIVE',
        cpuCores: 0,
        gpuCount: 0,
        cpuSharePct: 0,
        gpuSharePct: 0,
      };
      const updated = {
        ...existing,
        status: spec.status || 'ACTIVE',
        cpuCores: Number.isFinite(Number(spec.cpuCores)) ? Number(spec.cpuCores) : existing.cpuCores,
        gpuCount: Number.isFinite(Number(spec.gpuCount)) ? Number(spec.gpuCount) : existing.gpuCount,
        cpuSharePct: Number.isFinite(Number(spec.cpuSharePct))
          ? Math.min(this.loadCapPct, Number(spec.cpuSharePct))
          : existing.cpuSharePct,
        gpuSharePct: Number.isFinite(Number(spec.gpuSharePct))
          ? Math.min(this.loadCapPct, Number(spec.gpuSharePct))
          : existing.gpuSharePct,
      };
      this.allocations.set(subsystemId, updated);
      this.kernel?.notifyChange();
      return { ok: true, allocation: updated };
    }

    releaseSubsystem(subsystemId) {
      this.allocations.set(subsystemId, {
        status: 'SUSPENDED',
        cpuCores: 0,
        gpuCount: 0,
        cpuSharePct: 0,
        gpuSharePct: 0,
        reason: 'Idle released',
      });
      this.kernel?.notifyChange();
      return { ok: true };
    }

    _recomputeAllocations() {
      const totCores = Math.max(1, Number(this.rawEnv.totalCores) || 4);
      const animCores = Number(this.rawEnv.animationCores) || (totCores >= 5 ? 2 : 1);
      const offloadCores = this.rawEnv.offloadEnabled
        ? Number(this.rawEnv.offloadCores ?? (totCores >= 8 ? 2 : totCores >= 4 ? 1 : 0))
        : 0;
      const computeCores = Math.max(1, totCores - animCores - offloadCores);
      const cappedComputeCores =
        this.loadCapPct >= 95 ? computeCores : Math.max(1, Math.round(computeCores * 0.7));

      const gpuCount = Number(this.rawEnv.gpuCount) || (Array.isArray(this.rawEnv.gpus) ? this.rawEnv.gpus.length : 0);
      const activeGpuAllowed =
        this.activeModelId === 'neural-model'
          ? this.hardwareMode === 'cpu-only'
            ? 0
            : this.hardwareMode === 'cpu-gpu-1'
              ? Math.min(1, gpuCount)
              : gpuCount
          : 0;

      this.allocations.set('graphics', {
        status: 'ACTIVE',
        cpuCores: animCores,
        gpuCount: 0,
        cpuSharePct: Math.round((animCores / totCores) * 100),
        gpuSharePct: 0,
      });

      this.allocations.set('storage', {
        status: 'ACTIVE',
        cpuCores: offloadCores,
        gpuCount: 0,
        cpuSharePct: offloadCores > 0 ? Math.round((offloadCores / totCores) * 100) : 0,
        gpuSharePct: 0,
      });

      this.allocations.set(this.activeModelId, {
        status: 'ACTIVE',
        cpuCores: cappedComputeCores,
        maxCpuCores: computeCores,
        gpuCount: activeGpuAllowed,
        cpuSharePct: this.loadCapPct,
        gpuSharePct: activeGpuAllowed > 0 ? this.loadCapPct : 0,
      });

      const inactiveId = this.activeModelId === 'neural-model' ? 'token-model' : 'neural-model';
      this.allocations.set(inactiveId, {
        status: 'SUSPENDED',
        cpuCores: 0,
        maxCpuCores: 0,
        gpuCount: 0,
        cpuSharePct: 0,
        gpuSharePct: 0,
        reason: `Paused while ${this.activeModelId} runs`,
      });
    }

    /**
     * Returns explicit per-CPU-core breakdown for the top Sidebar Specs Sheet so the user
     * can clearly see every CPU slot (e.g. CPU 1..N) and its role + utilization.
     */
    getCpuCoreSheet(activeTrainingPct = 0, gfxPct = 0) {
      const totCores = Math.max(1, Number(this.rawEnv.totalCores) || 4);
      const animCores = Number(this.rawEnv.animationCores) || (totCores >= 5 ? 2 : 1);
      const offloadCores = this.rawEnv.offloadEnabled
        ? Number(this.rawEnv.offloadCores ?? (totCores >= 8 ? 2 : totCores >= 4 ? 1 : 0))
        : 0;
      const perCore = Array.isArray(this.rawEnv.perCorePct) ? this.rawEnv.perCorePct : [];
      const activeAlloc = this.allocations.get(this.activeModelId) || { cpuCores: 1 };
      const rows = [];

      for (let i = 0; i < totCores; i++) {
        let role = 'Compute';
        let active = i - animCores - offloadCores < (activeAlloc.cpuCores || 1);
        let fallbackLoad = active ? activeTrainingPct : 0;
        if (i < animCores) {
          role = 'Anim/GFX';
          active = true;
          fallbackLoad = gfxPct;
        } else if (i < animCores + offloadCores) {
          role = 'Offload/IO';
          active = Boolean(this.rawEnv.offloadEnabled);
          fallbackLoad = active ? Math.round(activeTrainingPct * 0.2) : 0;
        }
        const hwVal = Number(perCore[i]);
        const pct = Number.isFinite(hwVal) && hwVal > 0 ? Math.min(100, Math.round(Math.max(hwVal, fallbackLoad))) : Math.min(100, Math.round(fallbackLoad));
        rows.push({
          coreIndex: i + 1,
          label: `CPU ${i + 1}`,
          role,
          active,
          pct,
        });
      }
      return rows;
    }

    getAllocation(subsystemId) {
      return this.allocations.get(subsystemId) || null;
    }

    getStatus() {
      const activeAlloc = this.allocations.get(this.activeModelId) || { cpuCores: 0, gpuCount: 0 };
      const suspendedId = this.activeModelId === 'neural-model' ? 'token-model' : 'neural-model';
      return {
        id: this.id,
        name: this.name,
        state: 'ACTIVE',
        role: 'CPU/GPU/RAM Split & Idle Reclaim',
        loadCapPct: this.loadCapPct,
        summary: `Cap ${this.loadCapPct}% · ${activeAlloc.cpuCores}W / ${activeAlloc.gpuCount} GPU -> ${this.activeModelId} · ${suspendedId} @ 0%`,
        allocations: Object.fromEntries(this.allocations),
      };
    }
  }

  return { ResourceManagementSystem };
});
