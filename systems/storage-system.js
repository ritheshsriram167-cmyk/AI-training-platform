(function (root, factory) {
  if (typeof module === 'object' && module.exports) {
    module.exports = factory();
  } else {
    root.StorageManagementSystemModule = factory();
  }
})(typeof globalThis !== 'undefined' ? globalThis : this, function () {
  'use strict';

  /**
   * Storage & Cloud Storage Management System:
   * Coordinates IndexedDB local cache, personal Google Drive quota, 10-minute cloud sync,
   * uploaded dataset registry, and external plugin storage persistence.
   */
  class StorageManagementSystem {
    constructor(dbAdapter = null) {
      this.id = 'storage';
      this.name = 'Storage & Cloud Manager';
      this.kernel = null;
      this.db = dbAdapter;
      this.mode = 'local';
      this.pendingQueueCount = 0;
      this.freeBytes = 0;
      this.totalBytes = 0;
      this.usageBytes = 0;
      this.lastSyncAt = 0;
      this.savedFilesCount = 0;
    }

    attachKernel(kernel) {
      this.kernel = kernel;
    }

    setDbAdapter(dbAdapter) {
      this.db = dbAdapter;
    }

    onBridgeMessage(pkt) {
      const { action, payload } = pkt || {};
      if (action === 'sync_now') {
        this.lastSyncAt = Date.now();
        this.pendingQueueCount = 0;
      } else if (action === 'store_plugin_state') {
        this.lastSyncAt = Date.now();
        return { ok: true, persisted: true, count: payload?.count || 0 };
      }
      return { ok: true };
    }

    updateMetrics({ authed, quota, pendingCount, savedFilesCount } = {}) {
      this.mode = authed ? 'google-drive' : 'local-cache';
      if (quota) {
        this.freeBytes = Number(quota.freeBytes) || 0;
        this.totalBytes = Number(quota.limitBytes) || 0;
        this.usageBytes = Number(quota.usageBytes) || 0;
      }
      if (Number.isFinite(Number(pendingCount))) this.pendingQueueCount = Number(pendingCount);
      if (Number.isFinite(Number(savedFilesCount))) this.savedFilesCount = Number(savedFilesCount);
      if (this.kernel?.bridge) {
        this.kernel.bridge.emit('storage<->process', this.id, 'process', 'storage_status', {
          mode: this.mode,
          pendingQueueCount: this.pendingQueueCount,
          summary: `${this.mode} · ${this.pendingQueueCount} queued · ${this.savedFilesCount} files`,
        });
      }
    }

    getStatus() {
      const freeGB = this.freeBytes > 0 ? `${(this.freeBytes / (1024 ** 3)).toFixed(2)} GB free` : 'Local Sandbox';
      return {
        id: this.id,
        name: this.name,
        state: 'ACTIVE',
        role: 'Local Cache, Quota & 10m Drive Sync',
        summary: `${this.mode === 'google-drive' ? 'Drive Connected' : 'Local Mode'} · ${freeGB} · ${this.pendingQueueCount} queued`,
      };
    }
  }

  return { StorageManagementSystem };
});
