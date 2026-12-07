(function (root) {
  'use strict';

  /**
   * Public Google OAuth 2.0 (Client ID Only) & Drive DB configuration.
   * Enter your Google Cloud OAuth Client ID directly in the
   * "Connect with Google" login screen (no Client Secret required).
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
