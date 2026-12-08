/**
 * Personal Google Drive Database & Official OAuth 2.0 Client (GAPI + GIS Quickstart)
 * Reference: https://developers.google.com/workspace/drive/api/quickstart/js
 *
 * Stores workspace projects, datasets, recovery checkpoints, and 10-min status logs in
 * the user's private Google Drive folder (`NeuralPlatform_DB/`):
 *   NeuralPlatform_DB/
 *     meta.json
 *     projects/proj_<id>.json
 *     datasets/file_<id>.json
 *     logs/checkpoint_recovery.json
 *     logs/status_logs_10min.json
 */
(function (root, factory) {
  if (typeof module === 'object' && module.exports) {
    module.exports = factory();
  } else {
    root.NeuralDB = factory();
  }
})(typeof globalThis !== 'undefined' ? globalThis : this, function () {
  'use strict';

  const globalScope =
    typeof globalThis !== 'undefined'
      ? globalThis
      : typeof window !== 'undefined'
        ? window
        : {};

  const LEGACY_DB_NAME = 'NeuralNetSimDB';
  const LEGACY_SYNC_KEY = 'nn_sim_sync_recovery_v1';
  const CLIENT_ID_SESSION_KEY = 'nn_oauth_client_id_cfg';
  const API_KEY_SESSION_KEY = 'nn_oauth_api_key_cfg';

  const DISCOVERY_DOC = 'https://www.googleapis.com/discovery/v1/apis/drive/v3/rest';
  const DRIVE_API_BASE = 'https://www.googleapis.com/drive/v3';
  const DRIVE_UPLOAD_BASE = 'https://www.googleapis.com/upload/drive/v3';
  const DEFAULT_SCOPES = 'https://www.googleapis.com/auth/drive.file';

  let customTransport = null; // Optional mock override for automated unit tests
  let accessToken = '';
  let tokenExpiresAt = 0;
  let currentUser = null;
  let driveQuota = {
    limitBytes: 0,
    usageBytes: 0,
    usageInDriveBytes: 0,
    usageInTrashBytes: 0,
    freeBytes: 0,
    updatedAt: null,
  };
  let activeClientId = '';
  let activeApiKey = '';
  let appFolderName = 'NeuralPlatform_DB';

  // Official GAPI & GIS Quickstart state
  let gapiInited = false;
  let gisInited = false;
  let gapiLoadFailed = false;
  let gisLoadFailed = false;
  let gapiInitError = '';
  let gapiInitPromise = null;
  let tokenClient = null;
  let tokenClientClientId = '';
  let tokenClientScope = '';
  let activeAuthRequest = null; // { resolve, reject, timerId }
  const sdkListeners = new Set();

  const folderIds = {
    root: null,
    projects: null,
    datasets: null,
    logs: null,
  };

  // Cache filename -> drive fileId per folder key
  const fileIndex = {
    root: new Map(),
    projects: new Map(),
    datasets: new Map(),
    logs: new Map(),
  };

  let cachedMeta = Object.create(null);
  let cachedRecovery = null;
  let cachedLogs = [];
  let lastLogStatus = { ok: true, lastLoggedAt: null, error: '' };
  let lastPingStatus = {
    responding: false,
    latencyMs: 0,
    testedAt: null,
    message: 'Not tested yet',
  };
  let writeChain = Promise.resolve();

  function enqueueWrite(fn) {
    const next = writeChain.then(fn, fn);
    writeChain = next.catch(() => {});
    return next;
  }

  function getFetchFn() {
    if (customTransport && typeof customTransport.fetch === 'function') {
      return customTransport.fetch;
    }
    return typeof fetch === 'function' ? fetch.bind(globalThis) : null;
  }

  function getOriginUrl() {
    try {
      if (
        typeof window !== 'undefined' &&
        window.location &&
        window.location.origin &&
        window.location.origin !== 'null'
      ) {
        return window.location.origin;
      }
    } catch (_) {}
    return 'http://localhost:8765';
  }

  function getScopes() {
    return String(globalScope.GDRIVE_APP_CONFIG?.scopes || DEFAULT_SCOPES).trim();
  }

  function getDiscoveryDoc() {
    return String(globalScope.GDRIVE_APP_CONFIG?.discoveryDoc || DISCOVERY_DOC).trim();
  }

  function getConfiguredClientId() {
    if (activeClientId) return activeClientId;
    try {
      if (typeof window !== 'undefined' && window.location && window.location.search) {
        const params = new URLSearchParams(window.location.search);
        const qId = (params.get('client_id') || '').trim();
        if (qId) return qId;
      }
    } catch (_) {}
    if (globalScope.GDRIVE_APP_CONFIG?.defaultClientId) {
      return String(globalScope.GDRIVE_APP_CONFIG.defaultClientId).trim();
    }
    try {
      if (typeof sessionStorage !== 'undefined') {
        const sId = sessionStorage.getItem(CLIENT_ID_SESSION_KEY);
        if (sId) return sId.trim();
      }
    } catch (_) {}
    return '';
  }

  function setConfiguredClientId(clientId) {
    activeClientId = String(clientId || '').trim();
    try {
      if (typeof sessionStorage !== 'undefined') {
        if (activeClientId) sessionStorage.setItem(CLIENT_ID_SESSION_KEY, activeClientId);
        else sessionStorage.removeItem(CLIENT_ID_SESSION_KEY);
      }
    } catch (_) {}
    if (!activeClientId) {
      tokenClient = null;
      tokenClientClientId = '';
      tokenClientScope = '';
    } else if (gisInited) {
      prepareTokenClient(activeClientId);
    }
    notifySdkStatus();
    return activeClientId;
  }

  function getConfiguredApiKey() {
    if (activeApiKey) return activeApiKey;
    if (globalScope.GDRIVE_APP_CONFIG?.defaultApiKey) {
      return String(globalScope.GDRIVE_APP_CONFIG.defaultApiKey).trim();
    }
    try {
      if (typeof sessionStorage !== 'undefined') {
        const k = sessionStorage.getItem(API_KEY_SESSION_KEY);
        if (k) return k.trim();
      }
    } catch (_) {}
    return '';
  }

  function setConfiguredApiKey(apiKey) {
    const next = String(apiKey || '').trim();
    const changed = next !== activeApiKey;
    activeApiKey = next;
    try {
      if (typeof sessionStorage !== 'undefined') {
        if (activeApiKey) sessionStorage.setItem(API_KEY_SESSION_KEY, activeApiKey);
        else sessionStorage.removeItem(API_KEY_SESSION_KEY);
      }
    } catch (_) {}
    if (changed) {
      gapiInitError = '';
      if (globalScope.gapi?.client) {
        gapiInited = false;
        initializeGapiClient().catch(() => {});
      }
    }
    notifySdkStatus();
    return activeApiKey;
  }

  function getSdkStatus() {
    return {
      gapiInited,
      gisInited,
      gapiLoadFailed,
      gisLoadFailed,
      gapiInitError,
      tokenClientReady: Boolean(tokenClient),
      ready: gisInited && !gapiInitError,
      originUrl: getOriginUrl(),
      scopes: getScopes(),
    };
  }

  function notifySdkStatus() {
    const snap = getSdkStatus();
    for (const fn of sdkListeners) {
      try {
        fn(snap);
      } catch (_) {}
    }
  }

  function onSdkStatusChange(fn) {
    if (typeof fn !== 'function') return () => {};
    sdkListeners.add(fn);
    try {
      fn(getSdkStatus());
    } catch (_) {}
    return () => sdkListeners.delete(fn);
  }

  function formatGapiInitError(err) {
    const rawMsg =
      err?.result?.error?.message ||
      err?.message ||
      (typeof err === 'string' ? err : JSON.stringify(err || {}));
    const msg = String(rawMsg || 'Failed to initialize Google Drive GAPI client.');
    if (/referer|referrer|API_KEY_HTTP_REFERRER_BLOCKED|API_KEY_SERVICE_BLOCKED|API key not valid/i.test(msg)) {
      return `API Key restriction blocked access from ${getOriginUrl()}: ${msg}. Click Clear Key under Optional API Key (no API Key is needed for OAuth) or update HTTP referrer / API restrictions in Google Cloud Console.`;
    }
    return `Google API client init error: ${msg}`;
  }

  /**
   * Official Quickstart callback after https://apis.google.com/js/api.js loads.
   */
  function gapiLoaded() {
    gapiLoadFailed = false;
    if (!globalScope.gapi || typeof globalScope.gapi.load !== 'function') return;
    globalScope.gapi.load('client', initializeGapiClient);
  }

  /**
   * Official Quickstart gapi.client.init({ discoveryDocs }) setup.
   * Omits apiKey unless user explicitly enters one so API-key restrictions never block Drive.
   */
  async function initializeGapiClient() {
    if (gapiInitPromise) return gapiInitPromise;
    if (!globalScope.gapi?.client?.init) return false;
    gapiInitPromise = (async () => {
      try {
        const initCfg = {
          discoveryDocs: [getDiscoveryDoc()],
        };
        const apiKey = getConfiguredApiKey();
        if (apiKey) {
          initCfg.apiKey = apiKey;
        }
        await globalScope.gapi.client.init(initCfg);
        gapiInited = true;
        gapiInitError = '';
        if (accessToken && globalScope.gapi.client.setToken) {
          globalScope.gapi.client.setToken({ access_token: accessToken });
        }
        return true;
      } catch (err) {
        gapiInited = false;
        gapiInitError = formatGapiInitError(err);
        return false;
      } finally {
        gapiInitPromise = null;
        notifySdkStatus();
      }
    })();
    return gapiInitPromise;
  }

  /**
   * Prepares GIS TokenClient cleanly whenever Client ID or GIS load state updates,
   * so clicking Connect triggers tokenClient.requestAccessToken() purely synchronously.
   */
  function prepareTokenClient(clientIdOverride = null) {
    const cid = String(clientIdOverride ?? getConfiguredClientId()).trim();
    const scopes = getScopes();
    const oauth2 = globalScope.google?.accounts?.oauth2;
    if (!oauth2 || typeof oauth2.initTokenClient !== 'function' || !cid) {
      return null;
    }
    if (tokenClient && tokenClientClientId === cid && tokenClientScope === scopes) {
      return tokenClient;
    }
    tokenClient = oauth2.initTokenClient({
      client_id: cid,
      scope: scopes,
      callback: (resp) => handleTokenClientResponse(resp),
      error_callback: (err) => handleTokenClientError(err),
    });
    tokenClientClientId = cid;
    tokenClientScope = scopes;
    notifySdkStatus();
    return tokenClient;
  }

  /**
   * Official Quickstart callback after https://accounts.google.com/gsi/client loads.
   */
  function gisLoaded() {
    gisLoadFailed = false;
    gisInited = Boolean(globalScope.google?.accounts?.oauth2?.initTokenClient);
    const cid = getConfiguredClientId();
    if (gisInited && cid) {
      prepareTokenClient(cid);
    }
    notifySdkStatus();
  }

  function onGapiScriptError() {
    gapiLoadFailed = true;
    notifySdkStatus();
  }

  function onGisScriptError() {
    gisLoadFailed = true;
    notifySdkStatus();
  }

  function clearActiveAuthRequest() {
    if (activeAuthRequest?.timerId) {
      clearTimeout(activeAuthRequest.timerId);
    }
    const prev = activeAuthRequest;
    activeAuthRequest = null;
    return prev;
  }

  function formatGisPopupError(kindRaw) {
    const kind = String(kindRaw || 'popup_error').trim();
    if (kind === 'popup_failed_to_open') {
      return `Browser blocked the Google sign-in popup for ${getOriginUrl()}. Allow popups for this site and click Connect with Google again.`;
    }
    if (kind === 'popup_closed') {
      return `Google sign-in popup was closed before finishing. Ensure ${getOriginUrl()} is added under Authorized JavaScript origins in Google Cloud Console and your Gmail is in Audience -> Test users, then try again.`;
    }
    return `Google sign-in popup error (${kind}). Ensure ${getOriginUrl()} matches Authorized JavaScript origins in Google Cloud Console.`;
  }

  function handleTokenClientError(err) {
    const pending = clearActiveAuthRequest();
    if (!pending) return;
    const out = new Error(formatGisPopupError(err?.type || err?.message));
    out.gisPopupError = String(err?.type || '');
    pending.reject(out);
  }

  async function handleTokenClientResponse(resp) {
    const pending = clearActiveAuthRequest();
    if (!pending) return;

    try {
      if (!resp || resp.error) {
        const errCode = String(resp?.error || '');
        if (errCode === 'access_denied') {
          throw new Error(
            'Error 403 (access_denied): App is in Testing mode — add your Gmail under Google Cloud Console -> Audience -> Test users and click Save.'
          );
        }
        if (errCode === 'origin_mismatch' || errCode === 'redirect_uri_mismatch') {
          throw new Error(
            `Error 400 (${errCode}): Add ${getOriginUrl()} (exact URL, no path) under Authorized JavaScript origins in Google Cloud Credentials.`
          );
        }
        throw new Error(resp?.error_description || errCode || 'Google authorization was cancelled.');
      }
      if (!resp.access_token) {
        throw new Error('Google did not return an access token.');
      }
      const oauth2 = globalScope.google?.accounts?.oauth2;
      const hasDriveScope =
        oauth2 && typeof oauth2.hasGrantedAllScopes === 'function'
          ? oauth2.hasGrantedAllScopes(resp, DEFAULT_SCOPES)
          : !resp.scope || String(resp.scope).toLowerCase().includes('drive');
      if (!hasDriveScope) {
        throw new Error(
          'Google Drive permission checkbox was NOT ticked during sign-in. Click Connect with Google again and check the Drive access box.'
        );
      }

      if (globalScope.gapi?.client?.setToken) {
        globalScope.gapi.client.setToken(resp);
      }

      const conn = await finalizeTokenConnection(resp);
      pending.resolve(conn);
    } catch (err) {
      pending.reject(err);
    }
  }

  /** Removes any legacy local system IndexedDB or localStorage state completely. */
  async function purgeLegacyLocalStorage() {
    try {
      if (typeof localStorage !== 'undefined') {
        localStorage.removeItem(LEGACY_SYNC_KEY);
      }
    } catch (_) {}
    try {
      if (typeof indexedDB !== 'undefined' && typeof indexedDB.deleteDatabase === 'function') {
        await new Promise((resolve) => {
          const req = indexedDB.deleteDatabase(LEGACY_DB_NAME);
          req.onsuccess = () => resolve(true);
          req.onerror = () => resolve(false);
          req.onblocked = () => resolve(false);
        });
      }
    } catch (_) {}
  }

  function isAuthenticated() {
    return Boolean(accessToken && currentUser && currentUser.email);
  }

  function getCurrentUser() {
    return currentUser ? { ...currentUser } : null;
  }

  function emptyQuotaState() {
    return {
      limitBytes: 0,
      usageBytes: 0,
      usageInDriveBytes: 0,
      usageInTrashBytes: 0,
      freeBytes: 0,
      updatedAt: null,
    };
  }

  function updateDriveQuotaFromAbout(about) {
    const sq = about?.storageQuota || {};
    const limitBytes = Number(sq.limit) || 0;
    const usageInDriveBytes = Number(sq.usageInDrive) || 0;
    const usageInTrashBytes = Number(sq.usageInDriveTrash) || 0;
    const usageBytes = Number(sq.usage) || usageInDriveBytes + usageInTrashBytes;
    driveQuota = {
      limitBytes,
      usageBytes,
      usageInDriveBytes,
      usageInTrashBytes,
      freeBytes: limitBytes > 0 ? Math.max(0, limitBytes - usageBytes) : 0,
      updatedAt: new Date().toISOString(),
    };
    return getDriveQuota();
  }

  function getDriveQuota() {
    return { ...driveQuota };
  }

  function resetMemoryState() {
    accessToken = '';
    tokenExpiresAt = 0;
    currentUser = null;
    driveQuota = emptyQuotaState();
    folderIds.root = null;
    folderIds.projects = null;
    folderIds.datasets = null;
    folderIds.logs = null;
    fileIndex.root.clear();
    fileIndex.projects.clear();
    fileIndex.datasets.clear();
    fileIndex.logs.clear();
    cachedMeta = Object.create(null);
    cachedRecovery = null;
    cachedLogs = [];
    lastLogStatus = { ok: true, lastLoggedAt: null, error: '' };
    lastPingStatus = {
      responding: false,
      latencyMs: 0,
      testedAt: null,
      message: 'Not connected',
    };
    if (globalScope.gapi?.client?.setToken) {
      try {
        globalScope.gapi.client.setToken('');
      } catch (_) {}
    }
  }

  function validateAuthHeader() {
    if (!accessToken) {
      throw new Error('Not signed in to Google Drive');
    }
    return { Authorization: `Bearer ${accessToken}` };
  }

  function formatDriveApiError(status, parsedMsg, rawTxt = '') {
    const msg = String(parsedMsg || rawTxt || `HTTP ${status}`);
    if (status === 401) {
      resetMemoryState();
      return new Error('Google Drive session expired. Click Connect with Google again.');
    }
    if (status === 403 && /referer|referrer|API_KEY_HTTP_REFERRER_BLOCKED|API_KEY_SERVICE_BLOCKED|API key/i.test(msg)) {
      return new Error(
        `API Key restriction blocked Drive request on ${getOriginUrl()}: ${msg}. Clear Optional API Key (OAuth needs no API Key) or add ${getOriginUrl()}/* in Google Cloud Console.`
      );
    }
    if (status === 403 && /has not been used in project\s+(\d+)/i.test(msg)) {
      const projNum = msg.match(/has not been used in project\s+(\d+)/i)?.[1] || '';
      const cidProj = (getConfiguredClientId().match(/^(\d+)-/) || [])[1] || '';
      const mismatchNote =
        cidProj && projNum && cidProj !== projNum
          ? ` (Note: current Client ID #${cidProj} vs API project #${projNum})`
          : '';
      return new Error(
        `Google Drive API is disabled on project ${projNum}${mismatchNote}. Open https://console.cloud.google.com/apis/api/drive.googleapis.com/overview?project=${projNum}, click ENABLE, wait 2–5 min, then click Connect with Google again.`
      );
    }
    if (status === 403 && /insufficient|ACCESS_TOKEN_SCOPE_INSUFFICIENT/i.test(rawTxt + ' ' + msg)) {
      return new Error(
        'Google Drive permission checkbox was not checked on Google consent screen. Click Connect with Google again and tick the Drive access box.'
      );
    }
    return new Error(`Google Drive API error (${status}): ${msg.slice(0, 260)}`);
  }

  function extractGapiError(err) {
    const status = Number(err?.status || err?.result?.error?.code || 0);
    const msg = err?.result?.error?.message || err?.body || err?.message || 'Drive API error';
    return formatDriveApiError(status || 400, msg, JSON.stringify(err?.result || ''));
  }

  function useGapiDrive() {
    return Boolean(!customTransport && gapiInited && globalScope.gapi?.client?.drive);
  }

  async function driveJsonFetch(url, options = {}) {
    const fetchFn = getFetchFn();
    if (!fetchFn) throw new Error('Fetch API unavailable');
    const headers = {
      ...validateAuthHeader(),
      ...(options.headers || {}),
    };
    const res = await fetchFn(url, { ...options, headers });
    if (!res.ok) {
      const txt = await res.text().catch(() => '');
      let parsedMsg = txt;
      try {
        const parsed = JSON.parse(txt);
        if (parsed?.error?.message) parsedMsg = parsed.error.message;
      } catch (_) {}
      throw formatDriveApiError(res.status, parsedMsg, txt);
    }
    const ct = res.headers?.get?.('content-type') || '';
    if (res.status === 204) return null;
    if (ct.includes('application/json') || !options.expectText) {
      return res.json();
    }
    return res.text();
  }

  async function driveAboutGet(fields = 'storageQuota(limit,usage,usageInDrive,usageInDriveTrash),user') {
    if (useGapiDrive()) {
      try {
        const resp = await globalScope.gapi.client.drive.about.get({ fields });
        return resp.result;
      } catch (err) {
        if (err?.status || err?.result?.error) {
          throw extractGapiError(err);
        }
      }
    }
    return driveJsonFetch(`${DRIVE_API_BASE}/about?fields=${encodeURIComponent(fields)}`);
  }

  function escapeDriveQuery(val) {
    return String(val || '').replace(/\\/g, '\\\\').replace(/'/g, "\\'");
  }

  async function listFolderFiles(parentId, mimeFilter = null) {
    const qParts = [`'${escapeDriveQuery(parentId)}' in parents`, 'trashed = false'];
    if (mimeFilter) {
      qParts.push(`mimeType = '${escapeDriveQuery(mimeFilter)}'`);
    }
    const q = qParts.join(' and ');
    const fields = 'nextPageToken,files(id,name,mimeType,size,modifiedTime)';
    const items = [];
    let pageToken = '';
    const seenPageTokens = new Set();
    let pageCount = 0;
    do {
      if (pageToken) {
        if (seenPageTokens.has(pageToken) || pageCount >= 250) break;
        seenPageTokens.add(pageToken);
      }
      pageCount += 1;
      let data;
      if (useGapiDrive()) {
        try {
          const req = {
            q,
            fields,
            pageSize: 100,
            spaces: 'drive',
          };
          if (pageToken) req.pageToken = pageToken;
          const resp = await globalScope.gapi.client.drive.files.list(req);
          data = resp.result;
        } catch (err) {
          if (err?.status || err?.result?.error) throw extractGapiError(err);
          throw err;
        }
      } else {
        const params = new URLSearchParams({
          q,
          fields,
          pageSize: '100',
          spaces: 'drive',
        });
        if (pageToken) params.set('pageToken', pageToken);
        data = await driveJsonFetch(`${DRIVE_API_BASE}/files?${params.toString()}`);
      }
      if (Array.isArray(data?.files)) items.push(...data.files);
      pageToken = data?.nextPageToken || '';
    } while (pageToken);
    return items;
  }

  async function findOrCreateFolder(name, parentId = null) {
    const qParts = [
      `name = '${escapeDriveQuery(name)}'`,
      `mimeType = 'application/vnd.google-apps.folder'`,
      'trashed = false',
    ];
    if (parentId) {
      qParts.push(`'${escapeDriveQuery(parentId)}' in parents`);
    } else {
      qParts.push(`'root' in parents`);
    }
    const q = qParts.join(' and ');

    let searchRes;
    if (useGapiDrive()) {
      try {
        const resp = await globalScope.gapi.client.drive.files.list({
          q,
          fields: 'files(id,name)',
          pageSize: 5,
          spaces: 'drive',
        });
        searchRes = resp.result;
      } catch (err) {
        if (err?.status || err?.result?.error) throw extractGapiError(err);
        throw err;
      }
    } else {
      const params = new URLSearchParams({
        q,
        fields: 'files(id,name)',
        pageSize: '5',
        spaces: 'drive',
      });
      searchRes = await driveJsonFetch(`${DRIVE_API_BASE}/files?${params.toString()}`);
    }

    if (Array.isArray(searchRes?.files) && searchRes.files.length > 0) {
      return searchRes.files[0].id;
    }

    const body = {
      name,
      mimeType: 'application/vnd.google-apps.folder',
      ...(parentId ? { parents: [parentId] } : {}),
    };

    if (useGapiDrive()) {
      try {
        const createdResp = await globalScope.gapi.client.drive.files.create({
          resource: body,
          fields: 'id,name',
        });
        return createdResp.result.id;
      } catch (err) {
        if (err?.status || err?.result?.error) throw extractGapiError(err);
        throw err;
      }
    }

    const created = await driveJsonFetch(`${DRIVE_API_BASE}/files?fields=id,name`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    });
    return created.id;
  }

  let pendingFolderTreePromise = null;

  async function ensureFolderTree() {
    if (!accessToken) throw new Error('Google OAuth token missing');
    if (folderIds.root && folderIds.projects && folderIds.datasets && folderIds.logs) {
      return folderIds;
    }
    if (pendingFolderTreePromise) {
      return pendingFolderTreePromise;
    }
    pendingFolderTreePromise = (async () => {
      const rootName =
        globalScope.GDRIVE_APP_CONFIG?.appFolderName || appFolderName || 'NeuralPlatform_DB';
      folderIds.root = await findOrCreateFolder(rootName, null);
      const [projId, dataId, logsId] = await Promise.all([
        findOrCreateFolder('projects', folderIds.root),
        findOrCreateFolder('datasets', folderIds.root),
        findOrCreateFolder('logs', folderIds.root),
      ]);
      folderIds.projects = projId;
      folderIds.datasets = dataId;
      folderIds.logs = logsId;

      const [rootFiles, projFiles, dataFiles, logFiles] = await Promise.all([
        listFolderFiles(folderIds.root),
        listFolderFiles(folderIds.projects),
        listFolderFiles(folderIds.datasets),
        listFolderFiles(folderIds.logs),
      ]);

      fileIndex.root.clear();
      fileIndex.projects.clear();
      fileIndex.datasets.clear();
      fileIndex.logs.clear();

      for (const f of rootFiles) {
        if (f.mimeType !== 'application/vnd.google-apps.folder') fileIndex.root.set(f.name, f.id);
      }
      for (const f of projFiles) fileIndex.projects.set(f.name, f.id);
      for (const f of dataFiles) fileIndex.datasets.set(f.name, f.id);
      for (const f of logFiles) fileIndex.logs.set(f.name, f.id);

      return folderIds;
    })();
    try {
      return await pendingFolderTreePromise;
    } finally {
      pendingFolderTreePromise = null;
    }
  }

  async function downloadJsonFile(fileId) {
    if (!fileId) return null;
    return driveJsonFetch(`${DRIVE_API_BASE}/files/${encodeURIComponent(fileId)}?alt=media`);
  }

  async function upsertJsonFile(folderKey, filename, payloadObj, options = {}) {
    await ensureFolderTree();
    const parentId = folderIds[folderKey];
    const indexMap = fileIndex[folderKey];
    const existingId = indexMap.get(filename);
    const jsonBody = JSON.stringify(payloadObj);

    const metadata = existingId
      ? { name: filename, mimeType: 'application/json' }
      : { name: filename, parents: [parentId], mimeType: 'application/json' };

    const fetchFn = getFetchFn();
    if (!fetchFn) throw new Error('Fetch API unavailable');

    const bodyBytes =
      typeof TextEncoder !== 'undefined' ? new TextEncoder().encode(jsonBody).length : jsonBody.length;

    // Resumable upload for >4 MB models/corpora so Unlimited MB saves never hit 5 MB multipart limit
    if (bodyBytes > 4 * 1024 * 1024 && !customTransport) {
      const initUrl = existingId
        ? `${DRIVE_UPLOAD_BASE}/files/${encodeURIComponent(existingId)}?uploadType=resumable&fields=id,name,modifiedTime`
        : `${DRIVE_UPLOAD_BASE}/files?uploadType=resumable&fields=id,name,modifiedTime`;
      const initRes = await fetchFn(initUrl, {
        method: existingId ? 'PATCH' : 'POST',
        headers: {
          ...validateAuthHeader(),
          'Content-Type': 'application/json; charset=UTF-8',
          'X-Upload-Content-Type': 'application/json; charset=UTF-8',
          'X-Upload-Content-Length': String(bodyBytes),
        },
        body: JSON.stringify(metadata),
      });
      if (!initRes.ok) {
        const txt = await initRes.text().catch(() => '');
        throw formatDriveApiError(initRes.status, txt, txt);
      }
      const uploadUri = initRes.headers?.get?.('Location');
      if (!uploadUri) throw new Error('Drive resumable upload missing Location URI');

      const putRes = await fetchFn(uploadUri, {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json; charset=UTF-8' },
        body: jsonBody,
      });
      if (!putRes.ok) {
        const txt = await putRes.text().catch(() => '');
        throw formatDriveApiError(putRes.status, txt, txt);
      }
      const saved = await putRes.json();
      if (saved?.id) indexMap.set(filename, saved.id);
      return saved;
    }

    const boundary = `nn_drive_boundary_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`;
    const multipartBody =
      `--${boundary}\r\n` +
      `Content-Type: application/json; charset=UTF-8\r\n\r\n` +
      `${JSON.stringify(metadata)}\r\n` +
      `--${boundary}\r\n` +
      `Content-Type: application/json; charset=UTF-8\r\n\r\n` +
      `${jsonBody}\r\n` +
      `--${boundary}--`;

    const url = existingId
      ? `${DRIVE_UPLOAD_BASE}/files/${encodeURIComponent(existingId)}?uploadType=multipart&fields=id,name,modifiedTime`
      : `${DRIVE_UPLOAD_BASE}/files?uploadType=multipart&fields=id,name,modifiedTime`;

    const multipartBytes =
      typeof TextEncoder !== 'undefined'
        ? new TextEncoder().encode(multipartBody).length
        : multipartBody.length;

    const res = await fetchFn(url, {
      method: existingId ? 'PATCH' : 'POST',
      keepalive: Boolean(options.keepalive && multipartBytes < 60000),
      headers: {
        ...validateAuthHeader(),
        'Content-Type': `multipart/related; boundary=${boundary}`,
      },
      body: multipartBody,
    });

    if (!res.ok) {
      const txt = await res.text().catch(() => '');
      let parsedMsg = txt;
      try {
        const parsed = JSON.parse(txt);
        if (parsed?.error?.message) parsedMsg = parsed.error.message;
      } catch (_) {}
      throw formatDriveApiError(res.status, parsedMsg, txt);
    }
    const saved = await res.json();
    if (saved?.id) indexMap.set(filename, saved.id);
    return saved;
  }

  async function deleteIndexedFile(folderKey, filename) {
    await ensureFolderTree();
    const indexMap = fileIndex[folderKey];
    const fileId = indexMap.get(filename);
    if (!fileId) return false;
    if (useGapiDrive()) {
      try {
        await globalScope.gapi.client.drive.files.delete({ fileId });
        indexMap.delete(filename);
        return true;
      } catch (err) {
        if (err?.status || err?.result?.error) throw extractGapiError(err);
      }
    }
    await driveJsonFetch(`${DRIVE_API_BASE}/files/${encodeURIComponent(fileId)}`, {
      method: 'DELETE',
    });
    indexMap.delete(filename);
    return true;
  }

  async function finalizeTokenConnection(tokenRes) {
    if (!tokenRes || !tokenRes.access_token) {
      throw new Error('OAuth response did not contain a valid access token.');
    }
    const grantedScope = String(tokenRes.scope || '').toLowerCase();
    if (grantedScope && !grantedScope.includes('drive')) {
      throw new Error(
        'Google Drive permission checkbox was not checked on the consent screen. Re-connect and check the Drive access permission box.'
      );
    }

    accessToken = tokenRes.access_token;
    tokenExpiresAt = Date.now() + (Number(tokenRes.expires_in) || 3500) * 1000;

    if (!customTransport && globalScope.gapi?.client) {
      if (!gapiInited && !gapiInitError) {
        await initializeGapiClient().catch(() => {});
      }
      if (gapiInitError) {
        resetMemoryState();
        throw new Error(gapiInitError);
      }
      if (globalScope.gapi.client.setToken) {
        globalScope.gapi.client.setToken(tokenRes);
      }
    }

    try {
      const about = await driveAboutGet('storageQuota(limit,usage,usageInDrive,usageInDriveTrash),user');

      currentUser = {
        email: about?.user?.emailAddress || 'google-drive-user',
        name: about?.user?.displayName || about?.user?.emailAddress || 'Google Drive User',
        picture: about?.user?.photoLink || '',
        sub: '',
      };

      updateDriveQuotaFromAbout(about);

      await ensureFolderTree();
      await purgeLegacyLocalStorage();

      const ping = await pingDriveConnection();
      await Promise.all([
        loadMetaSnapshot().catch(() => null),
        loadRecoveryFromDrive().catch(() => null),
        loadLogsFromDrive().catch(() => null),
      ]);
      await appendStatusLog({
        reason: 'session-connect',
        pingResponding: Boolean(ping?.responding),
        pingLatencyMs: ping?.latencyMs || 0,
      }).catch(() => null);

      return {
        user: getCurrentUser(),
        quota: getDriveQuota(),
        ping,
        folderId: folderIds.root,
      };
    } catch (err) {
      resetMemoryState();
      throw err;
    }
  }

  /**
   * Connects to Google Drive strictly following the official Google Drive JS Quickstart:
   * - Synchronously calls tokenClient.requestAccessToken() inside user gesture
   * - Uses google.accounts.oauth2.initTokenClient + gapi.client.setToken()
   * - Supports mock transport in Node unit tests cleanly
   */
  function connectWithGoogle(options = {}) {
    const clientId = setConfiguredClientId(options.clientId ?? getConfiguredClientId());
    if (options.apiKey !== undefined) {
      setConfiguredApiKey(options.apiKey);
    }

    if (customTransport && typeof customTransport.requestToken === 'function') {
      return Promise.resolve()
        .then(() =>
          customTransport.requestToken({
            clientId,
            apiKey: getConfiguredApiKey(),
            scope: getScopes(),
          })
        )
        .then((tokRes) => finalizeTokenConnection(tokRes));
    }

    if (!clientId) {
      return Promise.reject(new Error('Google OAuth Client ID is required.'));
    }

    if (gapiInitError) {
      return Promise.reject(new Error(gapiInitError));
    }

    const oauth2 = globalScope.google?.accounts?.oauth2;
    if (!oauth2 || typeof oauth2.initTokenClient !== 'function') {
      return Promise.reject(
        new Error(
          gisLoadFailed
            ? 'Failed to load Google Identity Services (https://accounts.google.com/gsi/client). Disable ad/tracker blockers or check internet connection, then refresh.'
            : 'Google Identity Services SDK is still loading. Wait 1–2 seconds until the badge shows SDKs Ready, then click Connect with Google.'
        )
      );
    }

    const client = prepareTokenClient(clientId);
    if (!client) {
      return Promise.reject(new Error('Unable to initialize Google TokenClient for this Client ID.'));
    }

    clearActiveAuthRequest();

    return new Promise((resolve, reject) => {
      const timerId = setTimeout(() => {
        const cur = clearActiveAuthRequest();
        if (cur) {
          cur.reject(new Error('Google sign-in popup timed out before finishing. Click Connect with Google again.'));
        }
      }, 120000);

      activeAuthRequest = { resolve, reject, timerId };

      client.callback = (resp) => handleTokenClientResponse(resp);

      try {
        // Exact official Quickstart prompt rule:
        // https://developers.google.com/workspace/drive/api/quickstart/js
        const hasToken = Boolean(globalScope.gapi?.client?.getToken?.());
        if (!hasToken) {
          client.requestAccessToken({ prompt: 'consent' });
        } else {
          client.requestAccessToken({ prompt: '' });
        }
      } catch (err) {
        clearActiveAuthRequest();
        reject(err);
      }
    });
  }

  /**
   * Pings Drive API to verify storageQuota + read/write connectivity (`logs/ping_health.json`).
   */
  async function pingDriveConnection(customMsg = 'PING -> AI_TRAINING_PLATFORM_READY') {
    if (!accessToken) {
      lastPingStatus = {
        responding: false,
        latencyMs: 0,
        testedAt: new Date().toISOString(),
        message: 'Not signed in',
      };
      return { ...lastPingStatus };
    }
    const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
    try {
      const about = await driveAboutGet('storageQuota(limit,usage,usageInDrive,usageInDriveTrash),user');
      updateDriveQuotaFromAbout(about);
      const pingPayload = {
        pingMessage: customMsg,
        clientTimestamp: new Date().toISOString(),
        email: currentUser?.email || about?.user?.emailAddress || '',
      };
      const saved = await enqueueWrite(() =>
        upsertJsonFile('logs', 'ping_health.json', pingPayload)
      );
      const t1 = typeof performance !== 'undefined' ? performance.now() : Date.now();
      const latencyMs = Math.max(1, Math.round(t1 - t0));
      lastPingStatus = {
        responding: Boolean(saved && saved.id),
        latencyMs,
        testedAt: pingPayload.clientTimestamp,
        message: saved?.id ? `Responding (${latencyMs} ms)` : 'No file ID returned',
        fileId: saved?.id || null,
      };
      return { ...lastPingStatus };
    } catch (err) {
      const t1 = typeof performance !== 'undefined' ? performance.now() : Date.now();
      lastPingStatus = {
        responding: false,
        latencyMs: Math.max(1, Math.round(t1 - t0)),
        testedAt: new Date().toISOString(),
        message: err?.message || 'Google Drive did not respond',
      };
      return { ...lastPingStatus };
    }
  }

  function getPingStatus() {
    return { ...lastPingStatus };
  }

  async function refreshDriveQuota() {
    if (!accessToken) return getDriveQuota();
    const about = await driveAboutGet('storageQuota(limit,usage,usageInDrive,usageInDriveTrash),user');
    if (about?.user?.emailAddress && currentUser) {
      currentUser.email = about.user.emailAddress;
    }
    return updateDriveQuotaFromAbout(about);
  }

  /**
   * Official Quickstart handleSignoutClick pattern: google.accounts.oauth2.revoke + gapi.client.setToken('')
   */
  async function signOut() {
    clearActiveAuthRequest();
    const gapiTok = globalScope.gapi?.client?.getToken?.();
    const tok = gapiTok?.access_token || accessToken;
    resetMemoryState();
    if (!customTransport && tok && globalScope.google?.accounts?.oauth2?.revoke) {
      await new Promise((resolve) => {
        let done = false;
        const finish = () => {
          if (!done) {
            done = true;
            resolve();
          }
        };
        setTimeout(finish, 1200);
        try {
          globalScope.google.accounts.oauth2.revoke(tok, finish);
        } catch (_) {
          finish();
        }
      });
    }
    await purgeLegacyLocalStorage();
  }

  async function loadMetaSnapshot() {
    const id = fileIndex.root.get('meta.json');
    if (!id) {
      cachedMeta = Object.create(null);
      return cachedMeta;
    }
    const data = await downloadJsonFile(id).catch(() => null);
    cachedMeta = data && typeof data === 'object' ? { ...data } : Object.create(null);
    return cachedMeta;
  }

  async function loadRecoveryFromDrive() {
    const id = fileIndex.logs.get('checkpoint_recovery.json');
    if (!id) {
      cachedRecovery = null;
      return null;
    }
    cachedRecovery = await downloadJsonFile(id).catch(() => null);
    return cachedRecovery;
  }

  async function loadLogsFromDrive() {
    const id = fileIndex.logs.get('status_logs_10min.json');
    if (!id) {
      cachedLogs = [];
      return cachedLogs;
    }
    const data = await downloadJsonFile(id).catch(() => null);
    cachedLogs = Array.isArray(data?.entries) ? data.entries : [];
    return cachedLogs;
  }

  async function openDB() {
    if (!isAuthenticated()) return null;
    return ensureFolderTree();
  }

  async function getAllProjects() {
    if (!isAuthenticated()) return [];
    await ensureFolderTree();
    const entries = Array.from(fileIndex.projects.entries()).filter(
      ([name]) => name.startsWith('proj_') && name.endsWith('.json')
    );
    const loaded = await Promise.all(entries.map(([, id]) => downloadJsonFile(id).catch(() => null)));
    const rows = loaded.filter((r) => r && r.id);
    rows.sort((a, b) => (b.orderTime || 0) - (a.orderTime || 0));
    return rows;
  }

  async function saveProjectRecord(record, options = {}) {
    if (!isAuthenticated() || !record || !record.id) return null;
    return enqueueWrite(() =>
      upsertJsonFile('projects', `proj_${record.id}.json`, record, options)
    );
  }

  async function deleteProjectRecord(projectId) {
    if (!isAuthenticated() || !projectId) return false;
    return enqueueWrite(() => deleteIndexedFile('projects', `proj_${projectId}.json`));
  }

  async function getAllUploadedFiles() {
    if (!isAuthenticated()) return [];
    await ensureFolderTree();
    const entries = Array.from(fileIndex.datasets.entries()).filter(
      ([name]) => name.startsWith('file_') && name.endsWith('.json')
    );
    const loaded = await Promise.all(entries.map(([, id]) => downloadJsonFile(id).catch(() => null)));
    const rows = loaded.filter((r) => r && r.id);
    rows.sort((a, b) => (b.uploadedAt || 0) - (a.uploadedAt || 0));
    return rows;
  }

  async function saveUploadedFileRecord(fileRecord) {
    if (!isAuthenticated() || !fileRecord || !fileRecord.id) return null;
    return enqueueWrite(() =>
      upsertJsonFile('datasets', `file_${fileRecord.id}.json`, fileRecord)
    );
  }

  async function deleteUploadedFileRecord(fileId) {
    if (!isAuthenticated() || !fileId) return false;
    return enqueueWrite(() => deleteIndexedFile('datasets', `file_${fileId}.json`));
  }

  async function getMeta(key) {
    if (!isAuthenticated()) return undefined;
    if (Object.keys(cachedMeta).length === 0 && fileIndex.root.has('meta.json')) {
      await loadMetaSnapshot();
    }
    return cachedMeta[key];
  }

  async function setMeta(key, value) {
    if (!isAuthenticated()) return null;
    cachedMeta[key] = value;
    const snap = { ...cachedMeta, updatedAt: Date.now() };
    return enqueueWrite(() => upsertJsonFile('root', 'meta.json', snap));
  }

  function saveSyncRecovery(snapshot, options = {}) {
    cachedRecovery = snapshot ? { ...snapshot, updatedAt: Date.now() } : null;
    if (!isAuthenticated() || !cachedRecovery) return false;
    enqueueWrite(() =>
      upsertJsonFile('logs', 'checkpoint_recovery.json', cachedRecovery, options)
    );
    return true;
  }

  function loadSyncRecovery() {
    return cachedRecovery;
  }

  function clearSyncRecovery() {
    cachedRecovery = null;
    if (!isAuthenticated()) return;
    enqueueWrite(() => deleteIndexedFile('logs', 'checkpoint_recovery.json')).catch(() => {});
  }

  async function appendStatusLog(entry) {
    if (!isAuthenticated() || !entry) return null;
    if (cachedLogs.length === 0 && fileIndex.logs.has('status_logs_10min.json')) {
      await loadLogsFromDrive().catch(() => null);
    }
    const logItem = {
      timestamp: new Date().toISOString(),
      epochMs: Date.now(),
      email: currentUser?.email || '',
      ...entry,
    };
    cachedLogs.push(logItem);
    if (cachedLogs.length > 200) {
      cachedLogs = cachedLogs.slice(-200);
    }
    const payload = {
      schema: 'neural-platform-drive-logs-v1',
      accountEmail: currentUser?.email || '',
      updatedAt: logItem.timestamp,
      count: cachedLogs.length,
      entries: cachedLogs,
    };
    try {
      await enqueueWrite(() => upsertJsonFile('logs', 'status_logs_10min.json', payload));
      lastLogStatus = { ok: true, lastLoggedAt: logItem.timestamp, error: '' };
    } catch (err) {
      lastLogStatus = {
        ok: false,
        lastLoggedAt: lastLogStatus.lastLoggedAt,
        error: err?.message || 'Drive status log write failed',
      };
      throw err;
    }
    return logItem;
  }

  function getLogStatus() {
    return { ...lastLogStatus, count: cachedLogs.length };
  }

  function getRecentLogs() {
    return cachedLogs.slice();
  }

  function getDatabaseSummary() {
    return {
      authenticated: isAuthenticated(),
      user: getCurrentUser(),
      quota: getDriveQuota(),
      folderName: globalScope.GDRIVE_APP_CONFIG?.appFolderName || appFolderName,
      rootFolderId: folderIds.root,
      projectFilesCount: fileIndex.projects.size,
      datasetFilesCount: fileIndex.datasets.size,
      logEntriesCount: cachedLogs.length,
    };
  }

  function setMockTransport(transport) {
    customTransport = transport || null;
  }

  // Expose exact global onload callbacks required by Official Google Drive JS Quickstart
  if (typeof window !== 'undefined') {
    window.gapiLoaded = gapiLoaded;
    window.gisLoaded = gisLoaded;
    if (window.gapi && typeof window.gapi.load === 'function') {
      gapiLoaded();
    }
    if (window.google?.accounts?.oauth2?.initTokenClient) {
      gisLoaded();
    }
  }

  return {
    DISCOVERY_DOC,
    DEFAULT_SCOPES,
    gapiLoaded,
    gisLoaded,
    onGapiScriptError,
    onGisScriptError,
    initializeGapiClient,
    prepareTokenClient,
    getSdkStatus,
    onSdkStatusChange,
    purgeLegacyLocalStorage,
    getConfiguredClientId,
    setConfiguredClientId,
    getConfiguredApiKey,
    setConfiguredApiKey,
    getOriginUrl,
    connectWithGoogle,
    connectWithCredentials: connectWithGoogle,
    pingDriveConnection,
    getPingStatus,
    refreshDriveQuota,
    signOut,
    isAuthenticated,
    getCurrentUser,
    getDriveQuota,
    getDatabaseSummary,
    openDB,
    getAllProjects,
    saveProjectRecord,
    deleteProjectRecord,
    getAllUploadedFiles,
    saveUploadedFileRecord,
    deleteUploadedFileRecord,
    getMeta,
    setMeta,
    saveSyncRecovery,
    loadSyncRecovery,
    clearSyncRecovery,
    appendStatusLog,
    getLogStatus,
    getRecentLogs,
    setMockTransport,
  };
});
