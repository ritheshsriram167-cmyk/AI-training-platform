(function (root) {
  'use strict';

  /**
   * Public Google OAuth & Drive DB configuration (zero custom backend required).
   * Paste your Google Cloud OAuth 2.0 Web Client ID below OR directly inside the
   * "Connect with Google" setup panel in the web UI.
   */
  root.GDRIVE_APP_CONFIG = {
    defaultClientId: '',
    appFolderName: 'NeuralPlatform_DB',
    autoSyncIntervalMs: 10 * 60 * 1000, // 10 minutes
    scopes: [
      'https://www.googleapis.com/auth/drive.file',
      'https://www.googleapis.com/auth/userinfo.email',
      'https://www.googleapis.com/auth/userinfo.profile',
    ].join(' '),
  };
})(typeof globalThis !== 'undefined' ? globalThis : window);
