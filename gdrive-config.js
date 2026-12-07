(function (root) {
  'use strict';

  /**
   * Public Google OAuth 2.0 (Client ID + Client Secret) & Drive DB configuration.
   * Enter your Google Cloud OAuth Client ID and Client Secret directly in the
   * "Connect with Client ID & Secret" login screen (never commit real secrets).
   */
  root.GDRIVE_APP_CONFIG = {
    authMode: 'client_secret_oauth',
    defaultClientId: '',
    defaultClientSecret: '',
    defaultRefreshToken: '',
    appFolderName: 'NeuralPlatform_DB',
    autoSyncIntervalMs: 10 * 60 * 1000, // 10 minutes
    scopes: [
      'https://www.googleapis.com/auth/drive.file',
      'https://www.googleapis.com/auth/userinfo.email',
      'https://www.googleapis.com/auth/userinfo.profile',
    ].join(' '),
  };
})(typeof globalThis !== 'undefined' ? globalThis : window);
