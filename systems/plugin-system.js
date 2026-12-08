(function (root, factory) {
  if (typeof module === 'object' && module.exports) {
    module.exports = factory();
  } else {
    root.ExternalPluginSystemModule = factory();
  }
})(typeof globalThis !== 'undefined' ? globalThis : this, function () {
  'use strict';

  const DEFAULT_BUILTIN_PLUGINS = [
    {
      id: 'ext-file-bridge',
      name: 'External Multi-Format File Bridge',
      version: '1.0.0',
      category: 'file-importer',
      description: 'Imports external .tsv, .jsonl, .md, .yaml, .log, .csv, .json, and .txt files into active Model Systems.',
      installed: true,
      enabled: true,
      builtin: true,
      config: { delimiter: 'auto' },
    },
    {
      id: 'text-normalizer-filter',
      name: 'Input Normalization Filter',
      version: '1.0.0',
      category: 'preprocessor',
      description: 'Cleans whitespace, strips control characters, and standardizes key/value delimiters on imported outside data.',
      installed: true,
      enabled: false,
      builtin: true,
      config: { lowercase: false, stripExtraSpaces: true },
    },
    {
      id: 'webhook-output-bridge',
      name: 'External Board / Webhook Exporter',
      version: '1.0.0',
      category: 'output-bridge',
      description: 'Packages predictions & stats cleanly as external JSON packets or sends them to a configured endpoint URL.',
      installed: false,
      enabled: false,
      builtin: true,
      config: { webhookUrl: '' },
    },
  ];

  /**
   * External Plugin System:
   * Manages installable plugins, outside-file adapters (.tsv/.jsonl/.yaml/.md/.log/.txt/.csv/.json),
   * input preprocessors, and external output/webhook bridges via platform communication bridges.
   */
  class ExternalPluginSystem {
    constructor() {
      this.id = 'plugin';
      this.name = 'Plugin & Outside Bridge';
      this.kernel = null;
      this.plugins = new Map();
      this.externalHistory = [];
      for (const p of DEFAULT_BUILTIN_PLUGINS) {
        this.plugins.set(p.id, { ...p, config: { ...(p.config || {}) } });
      }
    }

    attachKernel(kernel) {
      this.kernel = kernel;
      this._syncResourceFootprint();
    }

    onBridgeMessage(pkt) {
      if (pkt?.action === 'prediction_emitted') {
        this.recordExternalDispatch('prediction', pkt.payload);
      }
      return { ok: true };
    }

    _syncResourceFootprint() {
      const enabledCount = this.listPlugins().filter((p) => p.installed && p.enabled).length;
      if (this.kernel?.bridge) {
        this.kernel.bridge.request('resource<->model', this.id, 'resource', 'request_resources', {
          status: enabledCount > 0 ? 'ACTIVE' : 'STANDBY',
          cpuCores: 0,
          gpuCount: 0,
          cpuSharePct: enabledCount > 0 ? Math.min(10, enabledCount * 3) : 0,
          summary: `${enabledCount} external plugin(s) active`,
        });
        this.kernel.bridge.emit('plugin<->storage', this.id, 'storage', 'store_plugin_state', {
          count: this.plugins.size,
          enabledCount,
          summary: `Plugin registry synced (${enabledCount} active)`,
        });
      }
    }

    listPlugins() {
      return Array.from(this.plugins.values()).map((p) => ({
        ...p,
        config: { ...(p.config || {}) },
      }));
    }

    installPlugin(manifestOrId) {
      if (typeof manifestOrId === 'string') {
        const existing = this.plugins.get(manifestOrId);
        if (!existing) return { ok: false, error: 'Plugin not found' };
        existing.installed = true;
        existing.enabled = true;
        this._syncResourceFootprint();
        this.kernel?.notifyChange();
        return { ok: true, plugin: { ...existing } };
      }

      const raw = manifestOrId && typeof manifestOrId === 'object' ? manifestOrId : null;
      if (!raw || !raw.name) {
        return { ok: false, error: 'Invalid plugin manifest: missing "name"' };
      }
      const cleanId =
        String(raw.id || raw.name)
          .toLowerCase()
          .replace(/[^a-z0-9-_]+/g, '-')
          .replace(/^-|-$/g, '') || `plugin-${Date.now()}`;

      const entry = {
        id: cleanId,
        name: String(raw.name).slice(0, 64),
        version: String(raw.version || '1.0.0').slice(0, 20),
        category: String(raw.category || 'custom-extension').slice(0, 32),
        description: String(raw.description || 'Custom external plugin package').slice(0, 180),
        installed: true,
        enabled: true,
        builtin: false,
        config: raw.config && typeof raw.config === 'object' ? { ...raw.config } : {},
      };
      this.plugins.set(cleanId, entry);
      this.recordExternalDispatch('install', { pluginId: cleanId, name: entry.name });
      this._syncResourceFootprint();
      this.kernel?.notifyChange();
      return { ok: true, plugin: { ...entry } };
    }

    togglePlugin(pluginId, enabledOverride = null) {
      const p = this.plugins.get(pluginId);
      if (!p) return { ok: false, error: 'Unknown plugin' };
      if (!p.installed) p.installed = true;
      p.enabled = enabledOverride !== null ? Boolean(enabledOverride) : !p.enabled;
      this._syncResourceFootprint();
      this.kernel?.notifyChange();
      return { ok: true, plugin: { ...p } };
    }

    uninstallPlugin(pluginId) {
      const p = this.plugins.get(pluginId);
      if (!p) return { ok: false, error: 'Unknown plugin' };
      if (p.builtin) {
        p.installed = false;
        p.enabled = false;
      } else {
        this.plugins.delete(pluginId);
      }
      this._syncResourceFootprint();
      this.kernel?.notifyChange();
      return { ok: true };
    }

    configurePlugin(pluginId, nextCfg = {}) {
      const p = this.plugins.get(pluginId);
      if (!p) return { ok: false, error: 'Unknown plugin' };
      p.config = { ...(p.config || {}), ...(nextCfg || {}) };
      this._syncResourceFootprint();
      this.kernel?.notifyChange();
      return { ok: true, plugin: { ...p } };
    }

    applyTextTransforms(rawStr) {
      let val = String(rawStr ?? '');
      const norm = this.plugins.get('text-normalizer-filter');
      if (norm && norm.installed && norm.enabled) {
        val = val.replace(/[\u0000-\u001F\u007F]/g, ' ');
        if (norm.config?.stripExtraSpaces !== false) {
          val = val.replace(/\s+/g, ' ').trim();
        }
        if (norm.config?.lowercase) {
          val = val.toLowerCase();
        }
      }
      return val;
    }

    /**
     * Parses external files (.tsv, .jsonl, .yaml/.yml, .md, .log, .txt, .csv, .json)
     * cleanly through enabled file-adapter plugins and emits onto the plugin<->model bridge.
     */
    processOutsideFile(filename, content, targetMode = 'neural') {
      const text = String(content || '');
      const lower = String(filename || 'external.txt').toLowerCase();
      const lines = text.split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
      const pairs = [];
      let rawTextOut = '';

      if (lower.endsWith('.jsonl') || lower.endsWith('.ndjson')) {
        for (const ln of lines) {
          try {
            const obj = JSON.parse(ln);
            const inp = obj.input ?? obj.question ?? obj.prompt ?? obj.q ?? obj.x;
            const out = obj.output ?? obj.answer ?? obj.completion ?? obj.a ?? obj.y;
            if (inp !== undefined && out !== undefined) {
              pairs.push({
                input: this.applyTextTransforms(inp),
                output: this.applyTextTransforms(out),
              });
            }
          } catch (_) {}
        }
        rawTextOut = lines.join('\n');
      } else if (lower.endsWith('.tsv')) {
        for (let i = 0; i < lines.length; i++) {
          const cols = lines[i].split('\t');
          if (i === 0 && /input|question|prompt/i.test(cols[0] || '') && /output|answer|target/i.test(cols[1] || '')) {
            continue;
          }
          if (cols.length >= 2) {
            pairs.push({
              input: this.applyTextTransforms(cols[0]),
              output: this.applyTextTransforms(cols[1]),
            });
          }
        }
        rawTextOut = lines.map((l) => l.replace(/\t+/g, ' ')).join('\n');
      } else if (lower.endsWith('.yaml') || lower.endsWith('.yml')) {
        let pendingQ = null;
        for (const ln of lines) {
          const qm = ln.match(/^-?\s*(?:input|question|prompt)\s*:\s*(.+)$/i);
          const am = ln.match(/^-?\s*(?:output|answer|target)\s*:\s*(.+)$/i);
          const kv = ln.match(/^([^:#-]+):\s+(.+)$/);
          if (qm) {
            pendingQ = qm[1].replace(/^['"]|['"]$/g, '');
          } else if (am && pendingQ !== null) {
            pairs.push({
              input: this.applyTextTransforms(pendingQ),
              output: this.applyTextTransforms(am[1].replace(/^['"]|['"]$/g, '')),
            });
            pendingQ = null;
          } else if (kv) {
            pairs.push({
              input: this.applyTextTransforms(kv[1]),
              output: this.applyTextTransforms(kv[2]),
            });
          }
        }
        rawTextOut = lines.join('\n');
      } else {
        for (const ln of lines) {
          const arrowMatch = ln.match(/^(.+?)\s*(?:->|=>|\|)\s*(.+)$/);
          if (arrowMatch) {
            pairs.push({
              input: this.applyTextTransforms(arrowMatch[1]),
              output: this.applyTextTransforms(arrowMatch[2]),
            });
          }
        }
        rawTextOut = this.applyTextTransforms(text);
      }

      const targetSys = targetMode === 'chatbot' ? 'token-model' : 'neural-model';
      if (this.kernel?.bridge) {
        this.kernel.bridge.emit('plugin<->model', this.id, targetSys, 'external_data_ready', {
          filename,
          pairCount: pairs.length,
          charCount: rawTextOut.length,
          summary: `Ingested "${filename}" (${pairs.length} pairs / ${rawTextOut.length} chars) -> ${targetSys}`,
        });
      }
      this.recordExternalDispatch('outside_file', { filename, pairCount: pairs.length, targetSys });
      return { ok: true, filename, pairs, rawText: rawTextOut };
    }

    recordExternalDispatch(kind, info) {
      this.externalHistory.unshift({
        kind,
        info,
        ts: Date.now(),
      });
      if (this.externalHistory.length > 20) {
        this.externalHistory.length = 20;
      }
    }

    getStatus() {
      const enabledCount = this.listPlugins().filter((p) => p.installed && p.enabled).length;
      return {
        id: this.id,
        name: this.name,
        state: enabledCount > 0 ? 'ACTIVE' : 'STANDBY',
        role: 'External Plugins & Outside File Adapters',
        summary: `${enabledCount}/${this.plugins.size} active · ${this.externalHistory.length} ext events`,
      };
    }
  }

  return { ExternalPluginSystem, DEFAULT_BUILTIN_PLUGINS };
});
