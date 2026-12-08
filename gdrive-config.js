(function (root) {
  'use strict';

  /**
   * Official Google Drive API JavaScript Quickstart Configuration (GIS + GAPI).
   * Reference: https://developers.google.com/workspace/drive/api/quickstart/js
   *
   * Uses OAuth 2.0 Client ID only (no Client Secret and no API Key required by default,
   * avoiding API key HTTP-referrer or service restriction errors on localhost/tunnels).
   */
  root.GDRIVE_APP_CONFIG = {
    authMode: 'gis_gapi_quickstart',
    defaultClientId: '',
    defaultApiKey: '', // Leave empty unless explicitly using an unrestricted/localhost-whitelisted API Key
    discoveryDoc: 'https://www.googleapis.com/discovery/v1/apis/drive/v3/rest',
    appFolderName: 'NeuralPlatform_DB',
    autoSyncIntervalMs: 10 * 60 * 1000, // 10 minutes
    scopes: 'https://www.googleapis.com/auth/drive.file',
  };
})(typeof globalThis !== 'undefined' ? globalThis : window);
