/**
 * Personal Google Drive Database & OAuth 2.0 Client (Zero Local Persistence / Zero Backend)
 * Replaces local IndexedDB/localStorage project/file storage with private user Google Drive folders:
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

  const DRIVE_API_BASE = 'https://www.googleapis.com/drive/v3';
  const DRIVE_UPLOAD_BASE = 'https://www.googleapis.com/upload/drive/v3';
  const OAUTH_AUTH_URL = 'https://accounts.google.com/o/oauth2/v2/auth';
  const OAUTH_TOKEN_URL = 'https://oauth2.googleapis.com/token';
  const OAUTH_REVOKE_URL = 'https://oauth2.googleapis.com/revoke';
  const USERINFO_URL = 'https://www.googleapis.com/oauth2/v3/userinfo';
  const DEFAULT_SCOPES = 'https://www.googleapis.com/auth/drive.file';

  let customTransport = null; // Optional fetch/OAuth mock override for tests
  let accessToken = '';
  let tokenExpiresAt = 0;
  let currentUser = null;
  let driveQuota = { limitBytes: 0, usageBytes: 0, freeBytes: 0 };
  let activeClientId = '';
  let activeClientSecret = '';
  let activeRefreshToken = '';
  let refreshInFlight = null;
  let appFolderName = 'NeuralPlatform_DB';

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

  // In-memory snapshot of Drive meta & recent logs for zero-latency reads
  let cachedMeta = Object.create(null);
  let cachedRecovery = null;
  let cachedLogs = [];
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
    return activeClientId;
  }

  function getConfiguredClientSecret() {
    if (activeClientSecret) return activeClientSecret;
    if (globalScope.GDRIVE_APP_CONFIG?.defaultClientSecret) {
      return String(globalScope.GDRIVE_APP_CONFIG.defaultClientSecret).trim();
    }
    return '';
  }

  function setConfiguredClientSecret(clientSecret) {
    activeClientSecret = String(clientSecret || '').trim();
    return activeClientSecret;
  }

  function getConfiguredRefreshToken() {
    if (activeRefreshToken) return activeRefreshToken;
    if (globalScope.GDRIVE_APP_CONFIG?.defaultRefreshToken) {
      return String(globalScope.GDRIVE_APP_CONFIG.defaultRefreshToken).trim();
    }
    return '';
  }

  function setConfiguredRefreshToken(refreshToken) {
    activeRefreshToken = String(refreshToken || '').trim();
    return activeRefreshToken;
  }

  function getOriginUrl() {
    try {
      if (typeof window !== 'undefined' && window.location && window.location.origin && window.location.origin !== 'null') {
        return window.location.origin;
      }
    } catch (_) {}
    return 'http://localhost:8765';
  }

  function getRedirectUri() {
    return `${getOriginUrl()}/api/oauth/callback`;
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

  function getDriveQuota() {
    return { ...driveQuota };
  }

  function resetMemoryState() {
    accessToken = '';
    tokenExpiresAt = 0;
    currentUser = null;
    driveQuota = { limitBytes: 0, usageBytes: 0, freeBytes: 0 };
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
    lastPingStatus = {
      responding: false,
      latencyMs: 0,
      testedAt: null,
      message: 'Not connected',
    };
  }

  function validateAuthHeader() {
    if (!accessToken) {
      throw new Error('Not signed in to Google Drive');
    }
    return { Authorization: `Bearer ${accessToken}` };
  }

  async function exchangeTokenWithCredentials(payload) {
    const fetchFn = getFetchFn();
    if (!fetchFn) throw new Error('Fetch API unavailable');

    const { clientId, clientSecret, refreshToken, code, redirectUri } = payload;
    let resData = null;

    // 1. Prefer server.py OAuth proxy (/api/oauth/token) so Client Secret never hits cross-origin restrictions
    let triedServer = false;
    try {
      const resp = await fetchFn('api/oauth/token', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ clientId, clientSecret, refreshToken, code, redirectUri }),
      });
      if (resp.status !== 404 && resp.status !== 405 && resp.status !== 501) {
        triedServer = true;
        resData = await resp.json().catch(() => null);
      }
    } catch (_) {
      triedServer = false;
    }

    // 2. Direct OAuth 2.0 token endpoint fallback when served from a static host without server.py
    if (!triedServer) {
      const form = new URLSearchParams({ client_id: clientId, client_secret: clientSecret });
      if (refreshToken) {
        form.set('grant_type', 'refresh_token');
        form.set('refresh_token', refreshToken);
      } else if (code && redirectUri) {
        form.set('grant_type', 'authorization_code');
        form.set('code', code);
        form.set('redirect_uri', redirectUri);
      }
      const directResp = await fetchFn(OAUTH_TOKEN_URL, {
        method: 'POST',
        headers: { 'Content-Type': 'application/x-www-form-urlencoded' },
        body: form.toString(),
      });
      resData = await directResp.json().catch(() => null);
    }

    if (!resData || resData.error || !resData.access_token) {
      const errCode = String(resData?.error || '');
      const errDesc = String(resData?.error_description || '');
      if (errCode === 'invalid_client') {
        throw new Error('Invalid Client ID or Client Secret (OAuth invalid_client). Verify both keys in Google Cloud Credentials.');
      }
      if (errCode === 'redirect_uri_mismatch') {
        throw new Error(`Redirect URI mismatch — add ${redirectUri || getRedirectUri()} under Authorized redirect URIs in Google Cloud Credentials.`);
      }
      if (errCode === 'invalid_grant') {
        throw new Error('Refresh token or authorization code is expired/invalid (invalid_grant). Clear Refresh Token to re-authorize.');
      }
      if (errCode === 'access_denied') {
        throw new Error('Error 403 (access_denied): App is in Testing mode — add your email under Audience → Test users.');
      }
      throw new Error(errDesc || errCode || 'OAuth token exchange failed with Client ID & Secret.');
    }

    return resData;
  }

  async function refreshAccessToken() {
    if (refreshInFlight) return refreshInFlight;
    const fetchFn = getFetchFn();
    const clientId = getConfiguredClientId();
    const clientSecret = getConfiguredClientSecret();
    const refreshToken = getConfiguredRefreshToken();

    refreshInFlight = (async () => {
      try {
        // 1. Prefer server.py managed refresh (keeps refresh token on server side safely)
        if (fetchFn && !customTransport) {
          const stResp = await fetchFn('api/oauth/session/status').catch(() => null);
          if (stResp && stResp.ok) {
            const st = await stResp.json().catch(() => null);
            if (st?.status === 'ready' && st.access_token) {
              accessToken = st.access_token;
              tokenExpiresAt = Date.now() + (Number(st.expires_in) || 3500) * 1000;
              return true;
            }
          }
        }
        // 2. Client fallback if internal refresh token present
        if (!clientId || !clientSecret || !refreshToken) return false;
        const tokenRes = await exchangeTokenWithCredentials({
          clientId,
          clientSecret,
          refreshToken,
        });
        accessToken = tokenRes.access_token;
        tokenExpiresAt = Date.now() + (Number(tokenRes.expires_in) || 3500) * 1000;
        if (tokenRes.refresh_token) setConfiguredRefreshToken(tokenRes.refresh_token);
        return true;
      } catch (_) {
        return false;
      } finally {
        refreshInFlight = null;
      }
    })();
    return refreshInFlight;
  }

  async function ensureFreshAccessToken() {
    if (!accessToken) return;
    if (tokenExpiresAt > 0 && Date.now() > tokenExpiresAt - 90000) {
      await refreshAccessToken();
    }
  }

  async function driveJsonFetch(url, options = {}) {
    const fetchFn = getFetchFn();
    if (!fetchFn) throw new Error('Fetch API unavailable');
    await ensureFreshAccessToken();
    const headers = {
      ...validateAuthHeader(),
      ...(options.headers || {}),
    };
    let res = await fetchFn(url, { ...options, headers });
    if (res.status === 401 && !options._retriedRefresh) {
      const refreshed = await refreshAccessToken();
      if (refreshed) {
        res = await fetchFn(url, {
          ...options,
          _retriedRefresh: true,
          headers: { ...validateAuthHeader(), ...(options.headers || {}) },
        });
      }
    }
    if (res.status === 401) {
      resetMemoryState();
      throw new Error('Google Drive session expired. Reconnect with your Client ID.');
    }
    if (!res.ok) {
      const txt = await res.text().catch(() => '');
      let parsedMsg = txt;
      try {
        const parsed = JSON.parse(txt);
        if (parsed?.error?.message) parsedMsg = parsed.error.message;
      } catch (_) {}
      if (res.status === 403 && /has not been used in project\s+(\d+)/i.test(parsedMsg)) {
        const projNum = parsedMsg.match(/has not been used in project\s+(\d+)/i)?.[1] || '';
        const cidProj = (getConfiguredClientId().match(/^(\d+)-/) || [])[1] || '';
        const mismatchNote = cidProj && projNum && cidProj !== projNum
          ? ` (Note: current Client ID #${cidProj} vs API project #${projNum})`
          : '';
        throw new Error(
          `Google Drive API is disabled on project ${projNum}${mismatchNote}. Open https://console.cloud.google.com/apis/api/drive.googleapis.com/overview?project=${projNum}, click ENABLE, wait 2–5 min, then click Connect with Google again.`
        );
      }
      if (res.status === 403 && /insufficient|ACCESS_TOKEN_SCOPE_INSUFFICIENT/i.test(txt)) {
        throw new Error(
          'Google Drive permission checkbox was not checked on Google consent screen. Click Connect with Google again and tick the Drive access box.'
        );
      }
      throw new Error(`Google Drive API error (${res.status}): ${String(parsedMsg).slice(0, 260)}`);
    }
    const ct = res.headers?.get?.('content-type') || '';
    if (res.status === 204) return null;
    if (ct.includes('application/json') || !options.expectText) {
      return res.json();
    }
    return res.text();
  }

  function escapeDriveQuery(val) {
    return String(val || '').replace(/\\/g, '\\\\').replace(/'/g, "\\'");
  }

  async function listFolderFiles(parentId, mimeFilter = null) {
    const qParts = [`'${escapeDriveQuery(parentId)}' in parents`, 'trashed = false'];
    if (mimeFilter) {
      qParts.push(`mimeType = '${escapeDriveQuery(mimeFilter)}'`);
    }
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
      const params = new URLSearchParams({
        q: qParts.join(' and '),
        fields: 'nextPageToken,files(id,name,mimeType,size,modifiedTime)',
        pageSize: '100',
        spaces: 'drive',
      });
      if (pageToken) params.set('pageToken', pageToken);
      const data = await driveJsonFetch(`${DRIVE_API_BASE}/files?${params.toString()}`);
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
    const params = new URLSearchParams({
      q: qParts.join(' and '),
      fields: 'files(id,name)',
      pageSize: '5',
      spaces: 'drive',
    });
    const searchRes = await driveJsonFetch(`${DRIVE_API_BASE}/files?${params.toString()}`);
    if (Array.isArray(searchRes?.files) && searchRes.files.length > 0) {
      return searchRes.files[0].id;
    }

    const body = {
      name,
      mimeType: 'application/vnd.google-apps.folder',
      ...(parentId ? { parents: [parentId] } : {}),
    };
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

      // Warm folder indexes cleanly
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
    await ensureFreshAccessToken();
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

    // Use Drive Resumable Upload for >4 MB models/corpora so Unlimited MB saves never hit 5 MB multipart limit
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
      if (initRes.status === 401) {
        resetMemoryState();
        throw new Error('Google session expired');
      }
      if (!initRes.ok) {
        const txt = await initRes.text().catch(() => '');
        throw new Error(`Drive resumable init failed (${initRes.status}): ${txt.slice(0, 180)}`);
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
        throw new Error(`Drive resumable PUT failed (${putRes.status}): ${txt.slice(0, 180)}`);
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

    if (res.status === 401) {
      resetMemoryState();
      throw new Error('Google session expired');
    }
    if (!res.ok) {
      const txt = await res.text().catch(() => '');
      throw new Error(`Drive upload failed (${res.status}): ${txt.slice(0, 180)}`);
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
    if (tokenRes.refresh_token) {
      setConfiguredRefreshToken(tokenRes.refresh_token);
    }

    try {
      // Fetch Drive /about first (authorized by drive.file); only query USERINFO_URL when email is missing & scoped
      const about = await driveJsonFetch(`${DRIVE_API_BASE}/about?fields=storageQuota,user`);
      let profile = null;
      const scopeLower = String(tokenRes.scope || '').toLowerCase();
      if (!about?.user?.emailAddress && (scopeLower.includes('userinfo') || scopeLower.includes('openid'))) {
        profile = await driveJsonFetch(USERINFO_URL).catch(() => null);
      }

      currentUser = {
        email: profile?.email || about?.user?.emailAddress || 'google-drive-user',
        name: profile?.name || about?.user?.displayName || profile?.email || about?.user?.emailAddress || 'Google Drive User',
        picture: profile?.picture || about?.user?.photoLink || '',
        sub: profile?.sub || '',
      };

      const sq = about?.storageQuota || {};
      const limitBytes = Number(sq.limit) || 0;
      const usageBytes = Number(sq.usage) || 0;
      driveQuota = {
        limitBytes,
        usageBytes,
        freeBytes: limitBytes > 0 ? Math.max(0, limitBytes - usageBytes) : 0,
      };

      await ensureFolderTree();
      await purgeLegacyLocalStorage();

      // Verify Google Drive is actively responding by sending a real ping payload
      const ping = await pingDriveConnection();
      await Promise.all([
        loadMetaSnapshot().catch(() => null),
        loadRecoveryFromDrive().catch(() => null),
        loadLogsFromDrive().catch(() => null),
      ]);

      // Persist validated token on server.py ONLY after Drive & ping checks succeed cleanly
      if (ping?.responding) {
        await saveServerTokenSession(tokenRes);
      }

      return {
        user: getCurrentUser(),
        quota: getDriveQuota(),
        ping,
        folderId: folderIds.root,
      };
    } catch (err) {
      resetMemoryState();
      const fetchFn = getFetchFn();
      if (fetchFn && !customTransport) {
        await fetchFn('api/oauth/session/clear', { method: 'POST' }).catch(() => null);
      }
      throw err;
    }
  }

  async function restoreServerOAuthSession() {
    const fetchFn = getFetchFn();
    if (!fetchFn || (customTransport && typeof customTransport.fetch !== 'function')) return null;
    try {
      const resp = await fetchFn('api/oauth/session/status');
      if (!resp.ok) return null;
      const st = await resp.json().catch(() => null);
      if (st?.status === 'error') {
        return {
          restoreError: st.error_description || st.error || 'Google Drive login failed.',
        };
      }
      if (st?.status === 'ready' && st.access_token) {
        if (st.client_id) setConfiguredClientId(st.client_id);
        return await finalizeTokenConnection(st);
      }
    } catch (err) {
      return {
        restoreError: err?.message || 'Drive connection check failed after Google login.',
      };
    }
    return null;
  }

  async function saveServerTokenSession(tokenObj) {
    const fetchFn = getFetchFn();
    if (!fetchFn || customTransport || !tokenObj?.access_token) return;
    await fetchFn('api/oauth/session/token', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        client_id: getConfiguredClientId(),
        access_token: tokenObj.access_token,
        expires_in: Number(tokenObj.expires_in) || 3500,
        scope: tokenObj.scope || '',
      }),
    }).catch(() => null);
  }

  async function waitForGisOAuthReady(timeoutMs = 3500) {
    const deadline = Date.now() + timeoutMs;
    while (Date.now() < deadline) {
      if (globalScope.google?.accounts?.oauth2?.initTokenClient) {
        return globalScope.google.accounts.oauth2;
      }
      await new Promise((r) => setTimeout(r, 80));
    }
    return null;
  }

  function startGisTokenRequest(oauth2, clientId, scopes) {
    return new Promise((resolve, reject) => {
      let settled = false;
      const timerId = setTimeout(() => {
        if (!settled) {
          settled = true;
          const out = new Error('Google sign-in popup timed out or did not finish. Use Open Here (Same Tab) below.');
          out.gisPopupBlocked = true;
          reject(out);
        }
      }, 120000);
      const doneResolve = (val) => {
        clearTimeout(timerId);
        resolve(val);
      };
      const doneReject = (err) => {
        clearTimeout(timerId);
        reject(err);
      };
      try {
        // Official Google Drive JS Quickstart pattern: initTokenClient + synchronous requestAccessToken
        const client = oauth2.initTokenClient({
          client_id: clientId,
          scope: scopes,
          callback: (resp) => {
            if (settled) return;
            settled = true;
            if (!resp || resp.error) {
              const errCode = String(resp?.error || '');
              if (errCode === 'access_denied') {
                doneReject(
                  new Error(
                    'Error 403 (access_denied): Add your Gmail under Google Cloud Console -> Audience -> Test users.'
                  )
                );
                return;
              }
              doneReject(new Error(resp?.error_description || errCode || 'Google authorization was cancelled.'));
              return;
            }
            if (!resp.access_token) {
              doneReject(new Error('Google did not return an access token.'));
              return;
            }
            const hasDriveScope =
              typeof oauth2.hasGrantedAllScopes === 'function'
                ? oauth2.hasGrantedAllScopes(resp, 'https://www.googleapis.com/auth/drive.file')
                : (!resp.scope || String(resp.scope).toLowerCase().includes('drive'));
            if (!hasDriveScope) {
              doneReject(
                new Error(
                  'Google Drive permission checkbox was NOT ticked during sign-in. Re-connect and check the Drive access box.'
                )
              );
              return;
            }
            doneResolve(resp);
          },
          error_callback: (err) => {
            if (settled) return;
            settled = true;
            const kind = String(err?.type || err?.message || 'popup_error');
            const out = new Error(
              kind === 'popup_failed_to_open'
                ? 'Browser blocked the Google sign-in popup. Click Open Here (Same Tab) below.'
                : kind === 'popup_closed'
                  ? 'Google sign-in popup was closed before completing login. Click Open Here (Same Tab) or try again.'
                  : `Google sign-in popup error (${kind}).`
            );
            out.gisPopupBlocked = true;
            doneReject(out);
          },
        });
        client.requestAccessToken({ prompt: 'consent' });
      } catch (err) {
        if (!settled) {
          settled = true;
          err.gisPopupBlocked = true;
          doneReject(err);
        }
      }
    });
  }

  function requestGisAccessToken(clientId, scopes) {
    const immediateOauth2 = globalScope.google?.accounts?.oauth2?.initTokenClient
      ? globalScope.google.accounts.oauth2
      : null;
    if (immediateOauth2) {
      return startGisTokenRequest(immediateOauth2, clientId, scopes);
    }
    return waitForGisOAuthReady(2200).then((oauth2) => {
      if (!oauth2) {
        const err = new Error('Google Identity Services script unavailable (offline or blocked).');
        err.gisUnavailable = true;
        throw err;
      }
      return startGisTokenRequest(oauth2, clientId, scopes);
    });
  }

  function buildDirectTokenAuthUrl({ clientId, scopes, redirectUri, stateNonce = '' }) {
    const state = stateNonce || `${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 10)}`;
    const qs = new URLSearchParams({
      client_id: clientId,
      redirect_uri: redirectUri,
      response_type: 'token',
      scope: scopes,
      prompt: 'consent',
      include_granted_scopes: 'true',
      state,
    });
    return { authUrl: `${OAUTH_AUTH_URL}?${qs.toString()}`, state };
  }

  async function buildRedirectTokenAuthUrl({ clientId, scopes, redirectUri, stateNonce = '' }) {
    const fetchFn = getFetchFn();
    const state = stateNonce || `${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 10)}`;
    if (fetchFn && !customTransport) {
      const startResp = await fetchFn('api/oauth/session/start', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          clientId,
          redirectUri,
          state,
          scope: scopes,
        }),
      }).catch(() => null);
      if (startResp && startResp.ok) {
        const startData = await startResp.json().catch(() => null);
        if (startData?.authUrl) return { authUrl: startData.authUrl, state };
      }
    }
    return buildDirectTokenAuthUrl({ clientId, scopes, redirectUri, stateNonce: state });
  }

  async function runServerBackedWebOAuth({ clientId, clientSecret = '', scopes, redirectUri, sameTab = false, onAuthUrl = null }) {
    const fetchFn = getFetchFn();
    if (!fetchFn) throw new Error('Fetch API unavailable');

    const { authUrl, state: stateNonce } = await buildRedirectTokenAuthUrl({
      clientId,
      scopes,
      redirectUri,
    });

    if (sameTab && typeof window !== 'undefined') {
      if (typeof onAuthUrl === 'function') onAuthUrl(authUrl, stateNonce, false);
      window.location.href = authUrl;
      return new Promise(() => {}); // Page navigates cleanly to Google consent & bounces back via /api/oauth/callback
    }

    const authTab = typeof window !== 'undefined' ? window.open(authUrl, '_blank') : null;
    if (typeof onAuthUrl === 'function') {
      onAuthUrl(authUrl, stateNonce, !authTab);
    }

    // Wait via BOTH postMessage AND server polling (resilient even when Google clears window.opener)
    return new Promise((resolve, reject) => {
      let settled = false;
      let pollId = null;
      let msgHandler = null;
      let timeoutId = null;

      const cleanup = () => {
        if (pollId) clearInterval(pollId);
        if (timeoutId) clearTimeout(timeoutId);
        if (msgHandler && typeof window !== 'undefined') {
          window.removeEventListener('message', msgHandler);
        }
      };

      const finishOk = (tokenRes) => {
        if (settled) return;
        settled = true;
        cleanup();
        try {
          if (authTab && !authTab.closed) authTab.close();
        } catch (_) {}
        resolve(tokenRes);
      };

      const finishErr = (err) => {
        if (settled) return;
        settled = true;
        cleanup();
        reject(err);
      };

      msgHandler = async (ev) => {
        if (typeof window === 'undefined' || ev.origin !== window.location.origin) return;
        const d = ev.data;
        if (!d || d.type !== 'nn_oauth_callback') return;
        if (d.state && d.state !== stateNonce) return;
        if (d.error) {
          finishErr(new Error(d.error_description || d.error));
          return;
        }
        if (d.access_token) {
          finishOk({ access_token: d.access_token, expires_in: d.expires_in, scope: d.scope });
          return;
        }
        if (d.serverExchanged) {
          const st = await fetchFn(`api/oauth/session/status?state=${encodeURIComponent(stateNonce)}`).then((r) => r.json()).catch(() => null);
          if (st?.status === 'ready' && st.access_token) {
            finishOk(st);
            return;
          }
        }
        if (d.code && clientSecret) {
          try {
            const tok = await exchangeTokenWithCredentials({
              clientId,
              clientSecret,
              code: d.code,
              redirectUri,
            });
            finishOk(tok);
          } catch (err) {
            finishErr(err);
          }
        }
      };

      if (typeof window !== 'undefined') {
        window.addEventListener('message', msgHandler);
      }

      pollId = setInterval(async () => {
        try {
          const stResp = await fetchFn(`api/oauth/session/status?state=${encodeURIComponent(stateNonce)}`);
          if (!stResp.ok) return;
          const st = await stResp.json().catch(() => null);
          if (!st) return;
          if (st.status === 'ready' && st.access_token) {
            finishOk(st);
          } else if (st.status === 'error') {
            finishErr(new Error(st.error_description || st.error || 'Google authorization failed.'));
          }
        } catch (_) {}
      }, 900);

      timeoutId = setTimeout(() => {
        finishErr(new Error('Authorization timed out (3 min). Approve Google access in the tab or use Open Here (Same Tab).'));
      }, 180000);
    });
  }

  /**
   * Connects to personal Google Drive using ONLY Client ID (GIS popup primary,
   * OAuth token redirect fallback, or custom mock transport in tests).
   */
  async function connectWithCredentials(options = {}) {
    const clientId = setConfiguredClientId(options.clientId ?? getConfiguredClientId());
    const clientSecret = setConfiguredClientSecret(options.clientSecret ?? '');
    const redirectUri = String(options.redirectUri || getRedirectUri()).trim();
    const scopes = globalScope.GDRIVE_APP_CONFIG?.scopes || DEFAULT_SCOPES;

    if (!customTransport && !clientId) {
      throw new Error('Google OAuth Client ID is required.');
    }

    if (typeof options.onFallbackUrl === 'function' && !customTransport) {
      const syncFallback = buildDirectTokenAuthUrl({ clientId, scopes, redirectUri });
      options.onFallbackUrl(syncFallback.authUrl);
      buildRedirectTokenAuthUrl({ clientId, scopes, redirectUri, stateNonce: syncFallback.state })
        .then(({ authUrl }) => options.onFallbackUrl(authUrl))
        .catch(() => {});
    }

    let tokenRes = null;
    if (customTransport && typeof customTransport.requestToken === 'function') {
      tokenRes = await customTransport.requestToken({
        clientId,
        clientSecret,
        redirectUri,
        scope: scopes,
      });
    } else if (options.useRedirectFlow || options.sameTab) {
      tokenRes = await runServerBackedWebOAuth({
        clientId,
        clientSecret,
        scopes,
        redirectUri,
        sameTab: Boolean(options.sameTab),
        onAuthUrl: options.onAuthUrl,
      });
    } else {
      try {
        tokenRes = await requestGisAccessToken(clientId, scopes);
      } catch (err) {
        if (err?.gisUnavailable) {
          tokenRes = await runServerBackedWebOAuth({
            clientId,
            clientSecret,
            scopes,
            redirectUri,
            sameTab: false,
            onAuthUrl: options.onAuthUrl,
          });
        } else {
          throw err;
        }
      }
    }

    return finalizeTokenConnection(tokenRes);
  }

  function connectWithGoogle(options = {}) {
    return connectWithCredentials(options);
  }

  /**
   * Scans Google Drive connectivity by refreshing storageQuota and sending a real
   * test ping JSON message (`logs/ping_health.json`) to verify Drive responds cleanly.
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
      const about = await driveJsonFetch(`${DRIVE_API_BASE}/about?fields=storageQuota,user`);
      const sq = about?.storageQuota || {};
      const limitBytes = Number(sq.limit) || 0;
      const usageBytes = Number(sq.usage) || 0;
      driveQuota = {
        limitBytes,
        usageBytes,
        freeBytes: limitBytes > 0 ? Math.max(0, limitBytes - usageBytes) : 0,
      };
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
    const about = await driveJsonFetch(`${DRIVE_API_BASE}/about?fields=storageQuota`);
    const sq = about?.storageQuota || {};
    const limitBytes = Number(sq.limit) || 0;
    const usageBytes = Number(sq.usage) || 0;
    driveQuota = {
      limitBytes,
      usageBytes,
      freeBytes: limitBytes > 0 ? Math.max(0, limitBytes - usageBytes) : 0,
    };
    return getDriveQuota();
  }

  async function signOut() {
    const tok = accessToken;
    resetMemoryState();
    activeClientSecret = '';
    activeRefreshToken = '';
    try {
      const fetchFn = getFetchFn();
      if (fetchFn && !customTransport) {
        await fetchFn('api/oauth/session/clear', { method: 'POST' }).catch(() => {});
        if (tok) {
          await fetchFn(`${OAUTH_REVOKE_URL}?token=${encodeURIComponent(tok)}`, { method: 'POST' }).catch(() => {});
        }
      }
    } catch (_) {}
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
    const entries = Array.from(fileIndex.projects.entries()).filter(([name]) =>
      name.startsWith('proj_') && name.endsWith('.json')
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
    const entries = Array.from(fileIndex.datasets.entries()).filter(([name]) =>
      name.startsWith('file_') && name.endsWith('.json')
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
    await enqueueWrite(() => upsertJsonFile('logs', 'status_logs_10min.json', payload));
    return logItem;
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

  return {
    purgeLegacyLocalStorage,
    getConfiguredClientId,
    setConfiguredClientId,
    getConfiguredClientSecret,
    setConfiguredClientSecret,
    getConfiguredRefreshToken,
    setConfiguredRefreshToken,
    getOriginUrl,
    getRedirectUri,
    restoreServerOAuthSession,
    connectWithCredentials,
    connectWithGoogle,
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
    getRecentLogs,
    setMockTransport,
  };
});
