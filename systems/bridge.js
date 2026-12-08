(function (root, factory) {
  if (typeof module === 'object' && module.exports) {
    module.exports = factory();
  } else {
    root.PlatformBridgeOS = factory();
  }
})(typeof globalThis !== 'undefined' ? globalThis : this, function () {
  'use strict';

  /**
   * Multi-channel Communication Bridge linking independent OS-style subsystems.
   * Tracks bridge health, message counts, and ordered event trace without polling loops.
   */
  class CommunicationBridge {
    constructor() {
      this.channels = new Map();
      this.subsystems = new Map();
      this.stats = new Map();
      this.eventLog = [];
      this.maxLogEntries = 48;
      this.subscribers = new Set();

      const defaultChannels = [
        'main<->all',
        'resource<->model',
        'graphics<->resource',
        'process<->resource',
        'storage<->process',
        'plugin<->model',
        'plugin<->storage',
      ];
      for (const ch of defaultChannels) {
        this.registerChannel(ch);
      }
    }

    registerChannel(channelName) {
      const name = String(channelName || '').trim();
      if (!name) return;
      if (!this.channels.has(name)) {
        this.channels.set(name, new Set());
      }
      if (!this.stats.has(name)) {
        this.stats.set(name, {
          name,
          messages: 0,
          lastAction: 'ready',
          lastFrom: '-',
          lastTo: '-',
          lastAt: 0,
        });
      }
    }

    registerSubsystem(id, handlerFn = null) {
      this.subsystems.set(id, {
        id,
        handlerFn: typeof handlerFn === 'function' ? handlerFn : null,
      });
    }

    subscribe(channelName, handlerFn) {
      this.registerChannel(channelName);
      if (typeof handlerFn !== 'function') return () => {};
      const set = this.channels.get(channelName);
      set.add(handlerFn);
      return () => set.delete(handlerFn);
    }

    subscribeMonitor(listenerFn) {
      if (typeof listenerFn !== 'function') return () => {};
      this.subscribers.add(listenerFn);
      return () => this.subscribers.delete(listenerFn);
    }

    _notifyMonitor(evt) {
      for (const fn of this.subscribers) {
        try {
          fn(evt, this.getBridgeSnapshot());
        } catch (_) {}
      }
    }

    emit(channelName, fromSystem, toSystem, action, payload = {}) {
      this.registerChannel(channelName);
      const now = Date.now();
      const packet = {
        id: `msg_${now}_${Math.floor(Math.random() * 10000)}`,
        channel: channelName,
        from: fromSystem || 'main',
        to: toSystem || '*',
        action: action || 'signal',
        payload,
        ts: now,
      };

      const st = this.stats.get(channelName);
      st.messages += 1;
      st.lastAction = packet.action;
      st.lastFrom = packet.from;
      st.lastTo = packet.to;
      st.lastAt = now;

      this.eventLog.unshift({
        channel: packet.channel,
        from: packet.from,
        to: packet.to,
        action: packet.action,
        summary: payload && payload.summary ? String(payload.summary) : packet.action,
        ts: now,
      });
      if (this.eventLog.length > this.maxLogEntries) {
        this.eventLog.length = this.maxLogEntries;
      }

      const listeners = this.channels.get(channelName);
      if (listeners) {
        for (const fn of listeners) {
          try {
            fn(packet);
          } catch (_) {}
        }
      }

      if (toSystem && toSystem !== '*' && this.subsystems.has(toSystem)) {
        const sub = this.subsystems.get(toSystem);
        if (sub?.handlerFn) {
          try {
            sub.handlerFn(packet);
          } catch (_) {}
        }
      }

      this._notifyMonitor(packet);
      return packet;
    }

    request(channelName, fromSystem, toSystem, action, payload = {}) {
      this.registerChannel(channelName);
      const packet = this.emit(channelName, fromSystem, toSystem, action, payload);
      const target = this.subsystems.get(toSystem);
      if (target?.handlerFn) {
        try {
          return target.handlerFn(packet);
        } catch (err) {
          return { ok: false, error: err?.message || 'Bridge RPC failed' };
        }
      }
      return { ok: true, delivered: true };
    }

    getBridgeSnapshot() {
      const channels = Array.from(this.stats.values()).map((s) => ({ ...s }));
      const totalMessages = channels.reduce((sum, c) => sum + c.messages, 0);
      return {
        channelCount: channels.length,
        totalMessages,
        channels,
        recentEvents: this.eventLog.slice(0, 12),
      };
    }
  }

  /**
   * Main System Kernel: coordinates all independent subsystems, enforces active vs suspended
   * model isolation, and aggregates system health across the platform.
   */
  class MainSystemKernel {
    constructor(bridge = null) {
      this.id = 'main';
      this.name = 'Main System Kernel';
      this.bridge = bridge || new CommunicationBridge();
      this.registry = new Map();
      this.activeModelSystemId = 'neural-model';
      this.bootedAt = Date.now();
      this.kernelSubscribers = new Set();

      this.bridge.registerSubsystem(this.id, (pkt) => this._handleMessage(pkt));
      this.bridge.subscribeMonitor(() => this._notifyKernel());
    }

    registerSubsystem(subsystem) {
      if (!subsystem || !subsystem.id) return;
      this.registry.set(subsystem.id, subsystem);
      this.bridge.registerSubsystem(
        subsystem.id,
        typeof subsystem.onBridgeMessage === 'function'
          ? (pkt) => subsystem.onBridgeMessage(pkt, this)
          : null
      );
      if (typeof subsystem.attachKernel === 'function') {
        subsystem.attachKernel(this);
      }
      this.bridge.emit('main<->all', this.id, subsystem.id, 'subsystem_registered', {
        summary: `${subsystem.name || subsystem.id} attached`,
      });
      this._notifyKernel();
    }

    getSubsystem(id) {
      return this.registry.get(id) || null;
    }

    subscribe(fn) {
      if (typeof fn !== 'function') return () => {};
      this.kernelSubscribers.add(fn);
      return () => this.kernelSubscribers.delete(fn);
    }

    _notifyKernel() {
      const snap = this.getSnapshot();
      for (const fn of this.kernelSubscribers) {
        try {
          fn(snap);
        } catch (_) {}
      }
    }

    _handleMessage(pkt) {
      if (pkt.action === 'request_model_switch' && pkt.payload?.mode) {
        this.switchActiveModelMode(pkt.payload.mode);
      }
      this._notifyKernel();
    }

    /**
     * Switches between Neural Network System and Token Model System cleanly, notifying
     * ResourceManager so the unused model system is suspended with 0% allocated resources.
     */
    switchActiveModelMode(projectTypeOrMode) {
      const isToken =
        projectTypeOrMode === 'chatbot' ||
        projectTypeOrMode === 'token' ||
        projectTypeOrMode === 'token-model';
      const targetId = isToken ? 'token-model' : 'neural-model';
      const inactiveId = isToken ? 'neural-model' : 'token-model';
      this.activeModelSystemId = targetId;

      const targetSys = this.registry.get(targetId);
      const inactiveSys = this.registry.get(inactiveId);

      if (inactiveSys && typeof inactiveSys.suspend === 'function') {
        inactiveSys.suspend();
      }
      if (targetSys && typeof targetSys.activate === 'function') {
        targetSys.activate();
      }

      const resSys = this.registry.get('resource');
      if (resSys && typeof resSys.reclaimInactiveModels === 'function') {
        resSys.reclaimInactiveModels(targetId, inactiveId);
      }

      this.bridge.emit('main<->all', this.id, '*', 'model_mode_switched', {
        activeModelSystemId: targetId,
        suspendedModelSystemId: inactiveId,
        summary: `${targetId} ACTIVE · ${inactiveId} SUSPENDED (0% resources)`,
      });
      this._notifyKernel();
      return { activeModelSystemId: targetId, suspendedModelSystemId: inactiveId };
    }

    notifyChange() {
      this._notifyKernel();
    }

    getSnapshot() {
      const subsystems = [];
      for (const sys of this.registry.values()) {
        if (typeof sys.getStatus === 'function') {
          subsystems.push(sys.getStatus());
        } else {
          subsystems.push({
            id: sys.id,
            name: sys.name || sys.id,
            state: 'ACTIVE',
            role: 'Subsystem',
            summary: 'Ready',
          });
        }
      }
      return {
        kernelId: this.id,
        uptimeMs: Date.now() - this.bootedAt,
        activeModelSystemId: this.activeModelSystemId,
        subsystems,
        bridge: this.bridge.getBridgeSnapshot(),
      };
    }
  }

  return {
    CommunicationBridge,
    MainSystemKernel,
  };
});
