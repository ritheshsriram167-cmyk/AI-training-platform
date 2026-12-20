(function () {
  'use strict';

  const {
    NeuralNetwork,
    tokenizeText,
    encodeTextToVector,
    decodeOutput,
    splitDatasetForValidation,
    parseUploadedFile,
    exportNetworkModel,
    allocateComputeCores,
    deduplicateVocab,
    formatPrecisionDisplay,
    formatByteSize,
    formatMegabytes,
    MAX_MODEL_BYTES,
    estimateArchitectureDownloadBytes,
    computeNetworkStorageStats,
    NETWORK_TYPE_SPECS,
    selectBestNetworkForType,
    createPretrainedImageNetwork,
    createPretrainedImageCompressionNetwork,
    computeCompressionMetrics,
    computeWeightMetrics,
    evaluateNetworkDataset,
    recommendSegmentAdjustment,
    roundVec,
  } = window.NeuralCore;

  const {
    MAX_CHATBOT_BYTES,
    MAX_NGRAM_ORDER,
    resolveNgramCyclePlan,
    tokenizeWords,
    formatTokensToText,
    segmentRawText,
    TokenChatbotModel,
    estimateChatbotStorageStats,
  } = window.TokenChatbotCore;

  const {
    computeEffectiveDpr,
    renderNeuralFrame,
    renderChatbotFrame,
  } = window.CanvasRenderer;

  const DB = window.NeuralDB;

  const COLORS = {
    input: '#ff3b30',
    hidden: '#ffd60a',
    output: '#0a84ff',
    edgeDefault: 'rgba(255, 255, 255, 0.2)',
    edgePos: 'rgba(130, 195, 255, 0.48)',
    edgeNeg: 'rgba(255, 130, 120, 0.42)',
    forwardPulse: '#ffffff',
    backwardPulse: '#ff9f0a',
  };

  const DATASET_WINDOW_SIZE = 22;
  const VALIDATION_DISPLAY_LIMIT = 60;

  let computeAllocation = allocateComputeCores(
    typeof navigator !== 'undefined' ? navigator.hardwareConcurrency : 4
  );

  const state = {
    leftSidebarOpen: true,
    sidebarOpen: true,
    specsPanelOpen: true,
    offloadEnabled: true,
    computeLoadCapPct: 70,
    trainingSpeed: (typeof localStorage !== 'undefined' && localStorage.getItem('nn_train_speed')) || 'max',
    trainingBatchSize: (typeof localStorage !== 'undefined' && localStorage.getItem('nn_train_batch')) || 'auto',
    bgTrain: null,
    lastRawEnv: null,
    showWeightsBias: false,
    projects: [],
    savedFiles: [],
    activeProjectId: null,
    nextProjectNum: 1,
    pendingDeleteProjectId: null,
    modalSelectedType: 'text',
    anim: null,
    hoverNode: null,
    layout: { nodes: [], edges: [], radius: 18 },
    renderedWindow: null,
    lastDbSaveTime: 0,
    lastSyncSaveTime: 0,
    renderRevision: 0,
    chartTab: 'output',
    modalChatbotOnly: false,
    chatbotRenderedWindow: null,
    envScan: null,
    driveSyncIntervalMs:
      (typeof window !== 'undefined' && window.GDRIVE_APP_CONFIG?.autoSyncIntervalMs) || 600000,
    driveSyncNextAt: 0,
    driveSyncTimerId: null,
    driveCountdownTimerId: null,
    driveSyncBusy: false,
    driveLocalMode: false,
    driveDirtyProjects: new Set(),
    driveDirtyFiles: new Set(),
    driveDeletedProjects: new Set(),
    driveDeletedFiles: new Set(),
    driveDirtyMeta: false,
    localRecoverySnapshot: null,
  };

  // DOM Elements
  const body = document.body;
  const inputNeuronsEl = document.getElementById('input-neurons-count');
  const hiddenLayersEl = document.getElementById('hidden-layers-count');
  const hiddenLayersInputsEl = document.getElementById('hidden-layers-inputs');
  const toggleHiddenLayersBtn = document.getElementById('toggle-hidden-layers-btn');
  const hiddenLayersChevron = document.getElementById('hidden-layers-chevron');
  const hiddenLayersBtnLabel = document.getElementById('hidden-layers-btn-label');
  const hiddenLayersDrawer = document.getElementById('hidden-layers-drawer');
  const hiddenLayersDrawerCount = document.getElementById('hidden-layers-drawer-count');
  const addHiddenLayerBtn = document.getElementById('add-hidden-layer-btn');
  const removeHiddenLayerBtn = document.getElementById('remove-hidden-layer-btn');
  const closeHiddenLayersDrawerBtn = document.getElementById('close-hidden-layers-drawer-btn');
  const outputNeuronsEl = document.getElementById('output-neurons-count');
  const topResumeBtn = document.getElementById('top-resume-btn');
  const toggleWeightsBtn = document.getElementById('toggle-weights-btn');
  const downloadModelBtn = document.getElementById('download-model-btn');
  const toggleLeftSidebarBtn = document.getElementById('toggle-left-sidebar-btn');
  const toggleSidebarBtn = document.getElementById('toggle-sidebar-btn');
  const leftSidebar = document.getElementById('left-sidebar');
  const sidebar = document.getElementById('sidebar');
  const sidebarInnerEl = document.getElementById('sidebar-inner');
  const stage = document.getElementById('network-stage');
  const canvas = document.getElementById('nn-canvas');
  const emptyProjectsOverlay = document.getElementById('empty-projects-overlay');
  const emptyCreateBtn = document.getElementById('empty-create-btn');

  const newProjectBtn = document.getElementById('new-project-btn');
  const newChatbotBtn = document.getElementById('new-chatbot-btn');
  const newModelBtn = document.getElementById('new-model-btn');
  const projectsListEl = document.getElementById('projects-list');
  const activeProjectBadgeEl = document.getElementById('active-project-badge');

  // Left Project Sidebar Size (Unlimited MB), Bit Precision & CPU Compute Dashboard DOM
  const projectSizePanel = document.getElementById('project-size-panel');
  const sizeCostBadge = document.getElementById('size-cost-badge');
  const sizeNeuronsVal = document.getElementById('size-neurons-val');
  const sizeBiasesVal = document.getElementById('size-biases-val');
  const sizeWeightsVal = document.getElementById('size-weights-val');
  const sizeCostNote = document.getElementById('size-cost-note');
  const precisionBitsSelect = document.getElementById('precision-bits-select');
  const sizeTotalParamsVal = document.getElementById('size-total-params-val');
  const sizeRawVal = document.getElementById('size-raw-val');
  const sizeDownloadVal = document.getElementById('size-download-val');
  const nnContextWindowVal = document.getElementById('nn-context-window-val');
  const sizeCapText = document.getElementById('size-cap-text');
  const sizeCapBar = document.getElementById('size-cap-bar');
  const sizeLimitAlert = document.getElementById('size-limit-alert');
  const stageStatParams = document.getElementById('stage-stat-params');
  const stageStatLimit = document.getElementById('stage-stat-limit');
  const stageStatContext = document.getElementById('stage-stat-context');
  const stageStatStatus = document.getElementById('stage-stat-status');
  const rightModelLimitBadge = document.getElementById('right-model-limit-badge');
  const rightStatContext = document.getElementById('right-stat-context');
  const rightStatParams = document.getElementById('right-stat-params');
  const rightStatTrained = document.getElementById('right-stat-trained');
  const precisionTiersList = document.getElementById('precision-tiers-list');
  const computeTotalBadge = document.getElementById('compute-total-badge');
  const workerCoresGridEl = document.getElementById('worker-cores-grid');
  const computeSyncPctEl = document.getElementById('compute-sync-pct');
  const computeSyncBarEl = document.getElementById('compute-sync-bar');
  const computeLiveStatusEl = document.getElementById('compute-live-status');
  const autoAdjustSegmentBtn = document.getElementById('auto-adjust-segment-btn');
  const segmentHealthBadge = document.getElementById('segment-health-badge');
  const segmentAdjustNote = document.getElementById('segment-adjust-note');

  // Saved Uploaded JSON Files Library (Right Sidebar Top)
  const savedFilesCountEl = document.getElementById('saved-files-count');
  const savedFilesListEl = document.getElementById('saved-files-list');

  const imageInputSectionEl = document.getElementById('image-input-section');
  const imageUploadInput = document.getElementById('image-upload-input');
  const imagePreviewCanvas = document.getElementById('image-preview-canvas');
  const imageReconstructedCanvas = document.getElementById('image-reconstructed-canvas');
  const imageStatusEl = document.getElementById('image-status');

  // Google Drive Auth, Account Bar & Cloud Scanner DOM
  const driveAccountBar = document.getElementById('drive-account-bar');
  const driveUserEmailEl = document.getElementById('drive-user-email');
  const topDriveFreePill = document.getElementById('top-drive-free-pill');
  const driveSyncTimerEl = document.getElementById('drive-sync-timer');
  const driveSyncNowBtn = document.getElementById('drive-sync-now-btn');
  const driveSignoutBtn = document.getElementById('drive-signout-btn');
  const toggleSpecsBtn = document.getElementById('toggle-specs-btn');
  const specsToggleChevron = document.getElementById('specs-toggle-chevron');
  const specsDashboardBody = document.getElementById('specs-dashboard-body');
  const cpuCoresSheetEl = document.getElementById('cpu-cores-sheet');
  const specsModelActiveTag = document.getElementById('specs-model-active-tag');
  const leftDeckTabBtns = Array.from(document.querySelectorAll('#left-deck-tabs [data-left-tab]'));
  const leftDeckPanels = Array.from(document.querySelectorAll('[data-left-panel]'));
  const rightDeckTabBtns = Array.from(document.querySelectorAll('#right-deck-tabs [data-right-tab]'));
  const rightDeckPanels = Array.from(document.querySelectorAll('[data-right-panel]'));
  const tabRightFilesBtn = document.getElementById('tab-right-files');
  const systemsKernelBadge = document.getElementById('systems-kernel-badge');
  const systemsListGrid = document.getElementById('systems-list-grid');
  const bridgesMsgTotalPill = document.getElementById('bridges-msg-total-pill');
  const bridgesListGrid = document.getElementById('bridges-list-grid');
  const bridgeEventLogEl = document.getElementById('bridge-event-log');
  const pluginsActivePill = document.getElementById('plugins-active-pill');
  const pluginsListEl = document.getElementById('plugins-list');
  const pluginOutsideFileInput = document.getElementById('plugin-outside-file-input');
  const pluginOutsideStatusEl = document.getElementById('plugin-outside-status');
  const pluginManifestInput = document.getElementById('plugin-manifest-input');
  const installCustomPluginBtn = document.getElementById('install-custom-plugin-btn');
  const pluginExportPacketBtn = document.getElementById('plugin-export-packet-btn');
  const pluginInstallStatusEl = document.getElementById('plugin-install-status');
  const toggleDriveDashBtn = document.getElementById('toggle-drive-dash-btn');
  const driveDashChevron = document.getElementById('drive-dash-chevron');
  const driveDashBody = document.getElementById('drive-dash-body');
  const toggleGpuLoadtestBtn = document.getElementById('toggle-gpu-loadtest-btn');
  const gpuLoadtestChevron = document.getElementById('gpu-loadtest-chevron');
  const gpuLoadtestBody = document.getElementById('gpu-loadtest-body');
  const gpuBackendPill = document.getElementById('gpu-backend-pill');
  const computeHardwareSelect = document.getElementById('compute-hardware-select');
  const loadCapPill = document.getElementById('load-cap-pill');
  const loadCap70Btn = document.getElementById('load-cap-70-btn');
  const loadCap100Btn = document.getElementById('load-cap-100-btn');
  const gpuEnableBtn = document.getElementById('gpu-enable-btn');
  const gpuDisableBtn = document.getElementById('gpu-disable-btn');
  const gpuTargetSelect = document.getElementById('gpu-target-select');
  const loadtestGpuChk = document.getElementById('loadtest-gpu-chk');
  const loadtestGfxChk = document.getElementById('loadtest-gfx-chk');
  const loadtestCpuChk = document.getElementById('loadtest-cpu-chk');
  const loadtestDurationSelect = document.getElementById('loadtest-duration-select');
  const loadtestStartBtn = document.getElementById('loadtest-start-btn');
  const loadtestSummaryPill = document.getElementById('loadtest-summary-pill');
  const loadtestGpuStatus = document.getElementById('loadtest-gpu-status');
  const loadtestGfxStatus = document.getElementById('loadtest-gfx-status');
  const loadtestCpuStatus = document.getElementById('loadtest-cpu-status');
  const toggleModelSizeBtn = document.getElementById('toggle-model-size-btn');
  const modelSizeChevron = document.getElementById('model-size-chevron');
  const modelSizeBody = document.getElementById('model-size-body');
  const toggleCbDashBtn = document.getElementById('toggle-cb-dash-btn');
  const cbDashChevron = document.getElementById('cb-dash-chevron');
  const cbDashBody = document.getElementById('cb-dash-body');
  const toggleTopStatsBtn = document.getElementById('toggle-top-stats-btn');
  const topStatsChevron = document.getElementById('top-stats-chevron');
  const topStatsBody = document.getElementById('top-stats-body');
  const topStatsSummaryPill = document.getElementById('top-stats-summary-pill');
  const toggleRightStatsBtn = document.getElementById('toggle-right-stats-btn');
  const rightStatsChevron = document.getElementById('right-stats-chevron');
  const rightStatsBody = document.getElementById('right-stats-body');
  const toggleSavedFilesBtn = document.getElementById('toggle-saved-files-btn');
  const savedFilesChevron = document.getElementById('saved-files-chevron');
  const savedFilesBody = document.getElementById('saved-files-body');
  const toggleNnDatasetBtn = document.getElementById('toggle-nn-dataset-btn');
  const nnDatasetChevron = document.getElementById('nn-dataset-chevron');
  const nnDatasetBody = document.getElementById('nn-dataset-body');
  const toggleNnTrainBtn = document.getElementById('toggle-nn-train-btn');
  const nnTrainChevron = document.getElementById('nn-train-chevron');
  const nnTrainBody = document.getElementById('nn-train-body');
  const toggleTestingAreaBtn = document.getElementById('toggle-testing-area-btn');
  const testingAreaChevron = document.getElementById('testing-area-chevron');
  const testingAreaBody = document.getElementById('testing-area-body');
  const offloadModePill = document.getElementById('offload-mode-pill');
  const offloadEnableBtn = document.getElementById('offload-enable-btn');
  const offloadDisableBtn = document.getElementById('offload-disable-btn');
  const gfxUsageVal = document.getElementById('gfx-usage-val');
  const gfxUsageBar = document.getElementById('gfx-usage-bar');
  const cpuUsageVal = document.getElementById('cpu-usage-val');
  const cpuUsageBar = document.getElementById('cpu-usage-bar');
  const memVramVal = document.getElementById('mem-vram-val');
  const memVramBar = document.getElementById('mem-vram-bar');
  const memRamVal = document.getElementById('mem-ram-val');
  const memRamBar = document.getElementById('mem-ram-bar');
  const perGpuBarsList = document.getElementById('per-gpu-bars-list');
  const specGpuCountVal = document.getElementById('spec-gpu-count-val');
  const specGpuNameSub = document.getElementById('spec-gpu-name-sub');
  const specVramVal = document.getElementById('spec-vram-val');
  const specVramSub = document.getElementById('spec-vram-sub');
  const specCpuCoresVal = document.getElementById('spec-cpu-cores-val');
  const specCpuModelSub = document.getElementById('spec-cpu-model-sub');
  const specRamVal = document.getElementById('spec-ram-val');
  const specDiskSub = document.getElementById('spec-disk-sub');
  const envPlatformBadge = document.getElementById('env-platform-badge');
  const rescanEnvBtn = document.getElementById('rescan-env-btn');
  const envDriveQuotaVal = document.getElementById('env-drive-quota-val');
  const drivePingBadge = document.getElementById('drive-ping-badge');
  const drivePingBtn = document.getElementById('drive-ping-btn');
  const driveUsedTotalVal = document.getElementById('drive-used-total-val');
  const driveSyncPolicyLabel = document.getElementById('drive-sync-policy-label');
  const drivePendingVal = document.getElementById('drive-pending-val');
  const driveQuotaBar = document.getElementById('drive-quota-bar');
  const drivePingDetail = document.getElementById('drive-ping-detail');
  const driveDashboardSyncBtn = document.getElementById('drive-dashboard-sync-btn');
  const googleAuthOverlay = document.getElementById('google-auth-overlay');
  const authClientCheckBadge = document.getElementById('auth-client-check-badge');
  const authEnvBadge = document.getElementById('auth-env-badge');
  const authEnvSummary = document.getElementById('auth-env-summary');
  const googleClientIdInput = document.getElementById('google-client-id-input');
  const googleApiKeyInput = document.getElementById('google-api-key-input');
  const googleClearApiKeyBtn = document.getElementById('google-clear-apikey-btn');
  const copyRedirectUriBtn = document.getElementById('copy-redirect-uri-btn');
  const googleSaveClientIdBtn = document.getElementById('google-save-client-id-btn');
  const googleClearIdBtn = document.getElementById('google-clear-id-btn');
  const authOriginCode = document.getElementById('auth-origin-code');
  const googleAuthStatus = document.getElementById('google-auth-status');
  const googleAuthError = document.getElementById('google-auth-error');
  const googleConnectBtn = document.getElementById('google-connect-btn');
  const enterLocalModeBtn = document.getElementById('enter-local-mode-btn');

  const fileUploadInput = document.getElementById('file-upload-input');
  const clearFileBtn = document.getElementById('clear-file-btn');
  const fileStatusEl = document.getElementById('file-status');
  const datasetSummaryEl = document.getElementById('dataset-summary');
  const countQuestionsEl = document.getElementById('count-questions');
  const countInputsEl = document.getElementById('count-inputs');
  const countOutputsEl = document.getElementById('count-outputs');
  const tokensTotalNoteEl = document.getElementById('tokens-total-note');
  const datasetItemsListEl = document.getElementById('dataset-items-list');
  const datasetRollingTrackEl = document.getElementById('dataset-rolling-track');

  // Testing & Validation Options DOM
  const validationOptionsPanel = document.getElementById('validation-options-panel');
  const validationSplitSelect = document.getElementById('validation-split-select');
  const validationToleranceSelect = document.getElementById('validation-tolerance-select');
  const autoTestCheckbox = document.getElementById('auto-test-checkbox');
  const runValidationBtn = document.getElementById('run-validation-btn');

  const inputField = document.getElementById('input-field');
  const expectedOutputField = document.getElementById('expected-output-field');
  const inputTokensCode = document.getElementById('input-tokens-code');
  const inputNumbersCode = document.getElementById('input-numbers-code');
  const outputTokensCode = document.getElementById('output-tokens-code');
  const outputNumbersCode = document.getElementById('output-numbers-code');

  const startBtn = document.getElementById('start-btn');
  const resumeBtn = document.getElementById('resume-btn');
  const testBtn = document.getElementById('test-btn');

  // Testing Area DOM
  const testingAreaEl = document.getElementById('testing-area');
  const validationScoreBadge = document.getElementById('validation-score-badge');
  const validationResultsBox = document.getElementById('validation-results-box');
  const validationSummaryNote = document.getElementById('validation-summary-note');
  const validationResultsList = document.getElementById('validation-results-list');
  const predictionPanel = document.getElementById('prediction-panel');
  const predModeLabel = document.getElementById('pred-mode-label');
  const predStatusBadge = document.getElementById('pred-status-badge');
  const predOutputText = document.getElementById('pred-output-text');
  const predOutputVector = document.getElementById('pred-output-vector');
  const outputChartPanel = document.getElementById('output-chart-panel');
  const chartMetaBadge = document.getElementById('chart-meta-badge');
  const chartTabOutput = document.getElementById('chart-tab-output');
  const chartTabEpochs = document.getElementById('chart-tab-epochs');
  const sidebarOutputChart = document.getElementById('sidebar-output-chart');
  const chartFooterLegend = document.getElementById('chart-footer-legend');

  // Token-Based Chatbot DOM (Separate UI, No Neural Network Elements)
  const chatbotTopSummary = document.getElementById('chatbot-top-summary');
  const cbAccBadge = document.getElementById('cb-acc-badge');
  const cbVocabVal = document.getElementById('cb-vocab-val');
  const cbSegmentsVal = document.getElementById('cb-segments-val');
  const cbPenaltiesVal = document.getElementById('cb-penalties-val');
  const cbTransitionsVal = document.getElementById('cb-transitions-val');
  const cbContextWindowVal = document.getElementById('cb-context-window-val');
  const cbTotalTokensVal = document.getElementById('cb-total-tokens-val');
  const cbParamsMbVal = document.getElementById('cb-params-mb-val');
  const cbTrainedSummaryBox = document.getElementById('cb-trained-summary-box');
  const cbSummaryWindowBadge = document.getElementById('cb-summary-window-badge');
  const cbTrainedSummaryMain = document.getElementById('cb-trained-summary-main');
  const cbTrainedSummaryDetails = document.getElementById('cb-trained-summary-details');
  const cbChecksVal = document.getElementById('cb-checks-val');
  const cbCapText = document.getElementById('cb-cap-text');
  const cbCapBar = document.getElementById('cb-cap-bar');
  const cbSyncPct = document.getElementById('cb-sync-pct');
  const cbSyncBar = document.getElementById('cb-sync-bar');
  const cbLiveStatus = document.getElementById('cb-live-status');
  const chatbotCanvas = document.getElementById('chatbot-canvas');
  const cbStageModePill = document.getElementById('cb-stage-mode-pill');
  const chatbotChatLogEl = document.getElementById('chatbot-chat-log');
  const savedFilesTitleEl = document.getElementById('saved-files-title');
  const cbFileUploadInput = document.getElementById('cb-file-upload-input');
  const cbClearFileBtn = document.getElementById('cb-clear-file-btn');
  const cbFileStatusEl = document.getElementById('cb-file-status');
  const cbRawTextInput = document.getElementById('cb-raw-text-input');
  const cbApplyTextBtn = document.getElementById('cb-apply-text-btn');
  const cbSegmentsSummaryEl = document.getElementById('cb-segments-summary');
  const cbCountSegmentsEl = document.getElementById('cb-count-segments');
  const cbCountWordsEl = document.getElementById('cb-count-words');
  const cbCountAccEl = document.getElementById('cb-count-acc');
  const cbTokensNoteEl = document.getElementById('cb-tokens-note');
  const cbSegmentsListEl = document.getElementById('cb-segments-list');
  const cbSegmentsTrackEl = document.getElementById('cb-segments-track');
  const cbSegmentModeSelect = document.getElementById('cb-segment-mode-select');
  const cbContextOrderSelect = document.getElementById('cb-context-order-select');
  const cbProgressiveCyclesCheckbox = document.getElementById('cb-progressive-cycles-checkbox');
  const cbPenaltyRuleSelect = document.getElementById('cb-penalty-rule-select');
  const cbEpochsSelect = document.getElementById('cb-epochs-select');
  const cbTrainBtn = document.getElementById('cb-train-btn');
  const cbResumeBtn = document.getElementById('cb-resume-btn');
  const cbChatInput = document.getElementById('cb-chat-input');
  const cbExpectedInput = document.getElementById('cb-expected-input');
  const cbPredictBtn = document.getElementById('cb-predict-btn');
  const cbReplyBtn = document.getElementById('cb-reply-btn');
  const cbDisplayQuestion = document.getElementById('cb-display-question');
  const cbSentenceVerifyBadge = document.getElementById('cb-sentence-verify-badge');
  const cbDisplayBigram = document.getElementById('cb-display-bigram');
  const cbDisplayTrigram = document.getElementById('cb-display-trigram');
  const cbDisplayGenerated = document.getElementById('cb-display-generated');
  const cbDisplayExpected = document.getElementById('cb-display-expected');
  const cbPredBox = document.getElementById('cb-pred-box');
  const cbPredMode = document.getElementById('cb-pred-mode');
  const cbPredBadge = document.getElementById('cb-pred-badge');
  const cbPredText = document.getElementById('cb-pred-text');
  const cbPredCandidates = document.getElementById('cb-pred-candidates');
  const cbCorrectInput = document.getElementById('cb-correct-input');
  const cbPenalizeBtn = document.getElementById('cb-penalize-btn');
  const nnWeightsStatusNote = document.getElementById('nn-weights-status-note');
  const clearWeightsBtn = document.getElementById('clear-weights-btn');
  const cbWeightsStatusNote = document.getElementById('cb-weights-status-note');
  const cbClearWeightsBtn = document.getElementById('cb-clear-weights-btn');
  const clearWeightsModal = document.getElementById('clear-weights-modal');
  const clearWeightsDesc = document.getElementById('clear-weights-desc');
  const cancelClearWeightsBtn = document.getElementById('cancel-clear-weights-btn');
  const confirmClearWeightsBtn = document.getElementById('confirm-clear-weights-btn');
  const newProjectTitleEl = document.getElementById('new-project-title');
  const modalTypeField = document.getElementById('modal-type-field');
  const bestNetworkBox = document.getElementById('best-network-box');
  const bestNetworkHeaderLabel = document.getElementById('best-network-header-label');

  // New Project Modal DOM
  const newProjectModal = document.getElementById('new-project-modal');
  const newProjectNameInput = document.getElementById('new-project-name-input');
  const typeCardButtons = Array.from(document.querySelectorAll('#network-type-options .type-card'));
  const bestArchTag = document.getElementById('best-arch-tag');
  const bestArchReason = document.getElementById('best-arch-reason');
  const existingNetworkSection = document.getElementById('existing-network-section');
  const existingNetworkSelect = document.getElementById('existing-network-select');
  const cancelNewProjectBtn = document.getElementById('cancel-new-project-btn');
  const confirmNewProjectBtn = document.getElementById('confirm-new-project-btn');

  // Delete Confirmation Modal DOM
  const deleteConfirmModal = document.getElementById('delete-confirm-modal');
  const deleteTargetName = document.getElementById('delete-target-name');
  const cancelDeleteBtn = document.getElementById('cancel-delete-btn');
  const confirmDeleteBtn = document.getElementById('confirm-delete-btn');

  // =========================================================================
  // Modular Multi-System OS Kernel & Communication Bridges
  // =========================================================================
  const { CommunicationBridge, MainSystemKernel } =
    (typeof window !== 'undefined' && window.PlatformBridgeOS) || {
      CommunicationBridge: class { constructor() {} emit() {} request() {} registerSubsystem() {} subscribeMonitor() {} getBridgeSnapshot() { return { channelCount: 0, totalMessages: 0, channels: [], recentEvents: [] }; } },
      MainSystemKernel: class { constructor(b) { this.bridge = b; this.activeModelSystemId = 'neural-model'; } registerSubsystem() {} subscribe() { return () => {}; } switchActiveModelMode() {} notifyChange() {} getSnapshot() { return { subsystems: [], bridge: { channelCount: 0, totalMessages: 0, channels: [], recentEvents: [] } }; } },
    };
  const { ResourceManagementSystem } =
    (typeof window !== 'undefined' && window.ResourceManagementSystemModule) || {
      ResourceManagementSystem: class { constructor() { this.id = 'resource'; } updateEnvironment() {} setLoadCap() {} setHardwareMode() {} getCpuCoreSheet() { return []; } getStatus() { return { id: 'resource', state: 'ACTIVE', summary: '' }; } },
    };
  const { GraphicsProcessingSystem } =
    (typeof window !== 'undefined' && window.GraphicsProcessingSystemModule) || {
      GraphicsProcessingSystem: class { constructor() { this.id = 'graphics'; } configure() {} setAnimationState() {} getStatus() { return { id: 'graphics', state: 'ACTIVE', summary: '' }; } },
    };
  const { ProcessPerformanceSystem } =
    (typeof window !== 'undefined' && window.ProcessPerformanceSystemModule) || {
      ProcessPerformanceSystem: class { constructor() { this.id = 'process'; } reportProcessState() {} getStatus() { return { id: 'process', state: 'STANDBY', summary: '' }; } },
    };
  const { StorageManagementSystem } =
    (typeof window !== 'undefined' && window.StorageManagementSystemModule) || {
      StorageManagementSystem: class { constructor() { this.id = 'storage'; } updateMetrics() {} getStatus() { return { id: 'storage', state: 'ACTIVE', summary: '' }; } },
    };
  const { NeuralModelSystem, TokenModelSystem } =
    (typeof window !== 'undefined' && window.ModelSystemsModule) || {
      NeuralModelSystem: class { constructor() { this.id = 'neural-model'; this.active = true; } activate() { this.active = true; } suspend() { this.active = false; } updateModelMeta() {} getStatus() { return { id: 'neural-model', state: 'ACTIVE', summary: '' }; } },
      TokenModelSystem: class { constructor() { this.id = 'token-model'; this.active = false; } activate() { this.active = true; } suspend() { this.active = false; } updateModelMeta() {} getStatus() { return { id: 'token-model', state: 'SUSPENDED', summary: '' }; } },
    };
  const { ExternalPluginSystem } =
    (typeof window !== 'undefined' && window.ExternalPluginSystemModule) || {
      ExternalPluginSystem: class { constructor() { this.id = 'plugin'; } listPlugins() { return []; } applyTextTransforms(v) { return v; } processOutsideFile() { return { ok: false, pairs: [], rawText: '' }; } installPlugin() { return { ok: false }; } togglePlugin() {} uninstallPlugin() {} getStatus() { return { id: 'plugin', state: 'STANDBY', summary: '' }; } },
    };

  const bridgeOS = new CommunicationBridge();
  const kernelOS = new MainSystemKernel(bridgeOS);
  const resourceSys = new ResourceManagementSystem();
  const graphicsSys = new GraphicsProcessingSystem();
  const processSys = new ProcessPerformanceSystem();
  const storageSys = new StorageManagementSystem(DB);
  const nnModelSys = new NeuralModelSystem();
  const tokenModelSys = new TokenModelSystem();
  const pluginSys = new ExternalPluginSystem();

  kernelOS.registerSubsystem(resourceSys);
  kernelOS.registerSubsystem(graphicsSys);
  kernelOS.registerSubsystem(processSys);
  kernelOS.registerSubsystem(storageSys);
  kernelOS.registerSubsystem(nnModelSys);
  kernelOS.registerSubsystem(tokenModelSys);
  kernelOS.registerSubsystem(pluginSys);

  let activeLeftTab = 'projects';
  let activeRightTab = 'train';

  function setLeftTab(tabName) {
    activeLeftTab = tabName || 'projects';
    for (const btn of leftDeckTabBtns) {
      const match = btn.dataset.leftTab === activeLeftTab;
      btn.classList.toggle('active', match);
      btn.setAttribute('aria-selected', String(match));
    }
    for (const panel of leftDeckPanels) {
      panel.hidden = panel.dataset.leftPanel !== activeLeftTab;
    }
    if (activeLeftTab === 'systems') {
      renderSystemsAndBridgesUI();
    } else if (activeLeftTab === 'cloud') {
      renderDriveStorageDashboardUI();
      renderPluginsPanelUI();
    }
  }

  function setRightTab(tabName) {
    activeRightTab = tabName || 'train';
    for (const btn of rightDeckTabBtns) {
      const match = btn.dataset.rightTab === activeRightTab;
      btn.classList.toggle('active', match);
      btn.setAttribute('aria-selected', String(match));
    }
    for (const panel of rightDeckPanels) {
      panel.hidden = panel.dataset.rightPanel !== activeRightTab;
    }
    if (activeRightTab === 'results') {
      const proj = typeof getActiveProject === 'function' ? getActiveProject() : null;
      if (proj && typeof renderSidebarOutputChart === 'function') {
        renderSidebarOutputChart(proj);
      }
    }
  }

  if (typeof window !== 'undefined') {
    window.PlatformOS = {
      kernel: kernelOS,
      bridge: bridgeOS,
      resource: resourceSys,
      graphics: graphicsSys,
      process: processSys,
      storage: storageSys,
      neuralModel: nnModelSys,
      tokenModel: tokenModelSys,
      plugins: pluginSys,
      setLeftTab,
      setRightTab,
    };
  }

  let lastSyncedModelMode = '';
  function syncActiveModelSystem(proj) {
    const isToken = Boolean(proj && proj.projectType === 'chatbot');
    const mode = isToken ? 'chatbot' : 'neural';
    if (mode !== lastSyncedModelMode) {
      lastSyncedModelMode = mode;
      kernelOS.switchActiveModelMode(mode);
    }
    if (specsModelActiveTag) {
      specsModelActiveTag.textContent = isToken ? 'Token Active · NN 0%' : 'Neural Active · Token 0%';
      specsModelActiveTag.className = 'compute-pill ok';
    }
    if (proj) {
      if (isToken) {
        tokenModelSys.updateModelMeta({
          projectName: proj.name,
          vocabCount: proj.chatbotModel?.vocabCount || 0,
          segmentsCount: proj.chatbotSegments?.length || 0,
          trainingState: proj.trainingStatus || 'idle',
        });
      } else if (proj.network) {
        const totParams =
          proj.network.weights.reduce((s, m) => s + m.length * (m[0]?.length || 0), 0) +
          proj.network.biases.reduce((s, v) => s + v.length, 0);
        nnModelSys.updateModelMeta({
          projectName: proj.name,
          architecture: proj.network.layerSizes.join('-'),
          paramCount: totParams,
          trainingState: proj.trainingStatus || 'idle',
        });
      }
    }
  }

  function renderCpuCoresSheet(cpuTrainPct = 0, gfxPct = 0) {
    if (!cpuCoresSheetEl) return;
    const rows = resourceSys.getCpuCoreSheet(cpuTrainPct, gfxPct);
    if (cpuCoresSheetEl.children.length !== rows.length) {
      cpuCoresSheetEl.innerHTML = '';
      for (const r of rows) {
        const chip = document.createElement('div');
        chip.className = 'cpu-core-chip';
        const top = document.createElement('div');
        top.className = 'cpu-core-top';
        const lbl = document.createElement('span');
        const val = document.createElement('span');
        top.appendChild(lbl);
        top.appendChild(val);
        const roleEl = document.createElement('span');
        roleEl.className = 'cpu-core-role';
        chip.appendChild(top);
        chip.appendChild(roleEl);
        cpuCoresSheetEl.appendChild(chip);
      }
    }
    rows.forEach((r, idx) => {
      const chip = cpuCoresSheetEl.children[idx];
      if (!chip) return;
      const roleCls = r.role.includes('Anim')
        ? 'role-anim'
        : r.role.includes('Offload')
          ? 'role-offload'
          : 'role-compute';
      chip.className = `cpu-core-chip ${roleCls}${r.active ? '' : ' is-idle'}`;
      const top = chip.children[0];
      const roleEl = chip.children[1];
      if (top) {
        top.children[0].textContent = r.label;
        top.children[1].textContent = r.active ? `${r.pct}%` : '0%';
      }
      if (roleEl) {
        roleEl.textContent = r.active ? r.role : 'Idle';
      }
    });
  }

  function renderSystemsAndBridgesUI() {
    if (!systemsListGrid && !bridgesListGrid) return;
    const snap = kernelOS.getSnapshot();
    const subs = snap.subsystems || [];
    const activeCount = subs.filter((s) => s.state !== 'SUSPENDED').length;

    if (systemsKernelBadge) {
      systemsKernelBadge.textContent = `${activeCount}/${subs.length} Active · Kernel OK`;
    }
    if (systemsListGrid) {
      systemsListGrid.innerHTML = '';
      for (const s of subs) {
        const card = document.createElement('div');
        card.className = 'system-card';
        const head = document.createElement('div');
        head.className = 'system-card-head';
        const nameEl = document.createElement('span');
        nameEl.className = 'system-card-name';
        nameEl.textContent = s.name || s.id;
        const badgeEl = document.createElement('span');
        const stLower = String(s.state || 'ACTIVE').toLowerCase();
        badgeEl.className = `system-state-pill state-${stLower === 'suspended' ? 'suspended' : stLower === 'standby' ? 'standby' : stLower === 'stress' ? 'stress' : 'active'}`;
        badgeEl.textContent = s.state || 'ACTIVE';
        head.appendChild(nameEl);
        head.appendChild(badgeEl);

        const sumEl = document.createElement('div');
        sumEl.className = 'system-card-summary';
        sumEl.textContent = `${s.role ? `${s.role} · ` : ''}${s.summary || 'Ready'}`;

        card.appendChild(head);
        card.appendChild(sumEl);
        systemsListGrid.appendChild(card);
      }
    }

    const br = snap.bridge || { totalMessages: 0, channels: [], recentEvents: [] };
    if (bridgesMsgTotalPill) {
      bridgesMsgTotalPill.textContent = `${br.totalMessages || 0} msgs`;
    }
    if (bridgesListGrid) {
      bridgesListGrid.innerHTML = '';
      for (const ch of br.channels || []) {
        const row = document.createElement('div');
        row.className = 'bridge-row';
        const head = document.createElement('div');
        head.className = 'bridge-row-head';
        const nm = document.createElement('span');
        nm.className = 'bridge-row-name';
        nm.textContent = ch.name;
        const cnt = document.createElement('code');
        cnt.className = 'compute-pill';
        cnt.textContent = `${ch.messages} pkts`;
        head.appendChild(nm);
        head.appendChild(cnt);
        const meta = document.createElement('div');
        meta.className = 'bridge-row-meta';
        meta.textContent = `Last: ${ch.lastAction || 'idle'} (${ch.lastFrom} -> ${ch.lastTo})`;
        row.appendChild(head);
        row.appendChild(meta);
        bridgesListGrid.appendChild(row);
      }
    }
    if (bridgeEventLogEl) {
      const evs = br.recentEvents || [];
      if (evs.length === 0) {
        bridgeEventLogEl.innerHTML = '<div class="muted-note">Bridges online and ready</div>';
      } else {
        bridgeEventLogEl.innerHTML = '';
        for (const ev of evs.slice(0, 8)) {
          const ln = document.createElement('div');
          ln.className = 'bridge-log-line';
          ln.textContent = `[${ev.channel}] ${ev.from} -> ${ev.to}: ${ev.summary}`;
          ln.title = ln.textContent;
          bridgeEventLogEl.appendChild(ln);
        }
      }
    }
  }

  function scheduleSystemsPanelRefresh() {
    if (activeLeftTab !== 'systems') return;
    if (scheduleSystemsPanelRefresh._timer) return;
    scheduleSystemsPanelRefresh._timer = setTimeout(() => {
      scheduleSystemsPanelRefresh._timer = 0;
      if (activeLeftTab === 'systems') renderSystemsAndBridgesUI();
    }, 180);
  }

  function renderPluginsPanelUI() {
    if (!pluginsListEl) return;
    const list = pluginSys.listPlugins();
    const enabledCount = list.filter((p) => p.installed && p.enabled).length;
    if (pluginsActivePill) {
      pluginsActivePill.textContent = `${enabledCount} Active`;
      pluginsActivePill.className = `compute-pill ${enabledCount > 0 ? 'ok' : ''}`;
    }
    pluginsListEl.innerHTML = '';
    for (const p of list) {
      const card = document.createElement('div');
      card.className = 'plugin-card';

      const head = document.createElement('div');
      head.className = 'plugin-card-head';
      const title = document.createElement('span');
      title.className = 'plugin-card-name';
      title.textContent = `${p.name} (v${p.version})`;
      const st = document.createElement('span');
      st.className = `system-state-pill ${p.installed && p.enabled ? 'state-active' : p.installed ? 'state-standby' : 'state-suspended'}`;
      st.textContent = p.installed && p.enabled ? 'ACTIVE' : p.installed ? 'INSTALLED' : 'AVAILABLE';
      head.appendChild(title);
      head.appendChild(st);

      const desc = document.createElement('div');
      desc.className = 'plugin-card-desc';
      desc.textContent = p.description;

      const actions = document.createElement('div');
      actions.className = 'plugin-actions-row';
      const toggleBtn = document.createElement('button');
      toggleBtn.type = 'button';
      toggleBtn.className = 'clear-btn env-rescan-btn';
      toggleBtn.textContent = !p.installed ? 'Install' : p.enabled ? 'Disable' : 'Enable';
      toggleBtn.addEventListener('click', () => {
        if (!p.installed) pluginSys.installPlugin(p.id);
        else pluginSys.togglePlugin(p.id);
        renderPluginsPanelUI();
        scheduleSystemsPanelRefresh();
      });
      actions.appendChild(toggleBtn);

      if (p.installed && !p.builtin) {
        const rmBtn = document.createElement('button');
        rmBtn.type = 'button';
        rmBtn.className = 'danger-btn drive-mini-btn';
        rmBtn.textContent = 'Uninstall';
        rmBtn.addEventListener('click', () => {
          pluginSys.uninstallPlugin(p.id);
          renderPluginsPanelUI();
          scheduleSystemsPanelRefresh();
        });
        actions.appendChild(rmBtn);
      }

      card.appendChild(head);
      card.appendChild(desc);
      card.appendChild(actions);
      pluginsListEl.appendChild(card);
    }
  }

  // =========================================================================
  // Dedicated Background Compute Pool (Separated from 60fps Animation Thread)
  // =========================================================================
  function createComputePool(initialAllocation) {
    let alloc = initialAllocation;
    let workerCount = Math.max(1, alloc.trainingCores || 1);
    let offloadCount = alloc.offloadEnabled ? Math.max(0, alloc.offloadCores || 0) : 0;
    let loadCapPct = 70;
    let workers = [];
    let workerAvailable = false;
    let nextMsgId = 1;
    let rrIndex = 0;
    let offloadRrIndex = 0;
    const pending = new Map();
    const busyWorkers = new Set();
    const OFFLOAD_TASKS = new Set(['parse_file', 'encode_shard', 'chatbot_segment']);
    const activeFallbackTasks = new Map();
    let fallbackTaskSeq = 1;
    let notifyCooldownTimer = 0;
    let lastNotifyMs = 0;

    function flushLaneActivity() {
      notifyCooldownTimer = 0;
      lastNotifyMs = typeof performance !== 'undefined' ? performance.now() : Date.now();
      renderWorkerCoreLanes(busyWorkers);
      if (typeof renderLiveTelemetryBars === 'function') {
        renderLiveTelemetryBars();
      }
    }

    function notifyLaneActivity() {
      const now = typeof performance !== 'undefined' ? performance.now() : Date.now();
      const elapsed = now - lastNotifyMs;
      if (elapsed >= 150) {
        if (notifyCooldownTimer) {
          clearTimeout(notifyCooldownTimer);
          notifyCooldownTimer = 0;
        }
        flushLaneActivity();
      } else if (!notifyCooldownTimer) {
        notifyCooldownTimer = setTimeout(flushLaneActivity, Math.max(24, 150 - elapsed));
      }
    }

    function getBusyMetrics() {
      let trainBusy = 0;
      let offloadBusy = 0;
      for (const [, entry] of pending) {
        if (OFFLOAD_TASKS.has(entry.task)) offloadBusy += 1;
        else trainBusy += 1;
      }
      for (const [, taskName] of activeFallbackTasks) {
        if (OFFLOAD_TASKS.has(taskName)) offloadBusy += 1;
        else trainBusy += 1;
      }
      return { totalBusy: trainBusy + offloadBusy, trainBusy, offloadBusy };
    }

    function createOneWorker(wIdx) {
      const w = new Worker('compute-worker.js');
      w.onmessage = (ev) => {
        const { id, ok, result, error } = ev.data || {};
        const entry = pending.get(id);
        if (!entry) return;
        pending.delete(id);
        busyWorkers.delete(entry.workerIdx);
        notifyLaneActivity();
        if (ok) entry.resolve(result);
        else entry.reject(new Error(error || 'Worker task error'));
      };
      const handleWorkerFailure = () => {
        const idx = workers.indexOf(w);
        if (idx !== -1) workers.splice(idx, 1);
        try {
          w.terminate();
        } catch (_) {}
        for (const [id, entry] of pending) {
          if (entry.workerRef === w) {
            pending.delete(id);
            busyWorkers.delete(entry.workerIdx);
            entry.reject(new Error('Worker fallback activated'));
          }
        }
        workerAvailable = workers.length > 0;
        workerCount = workers.length;
        notifyLaneActivity();
      };
      w.onerror = handleWorkerFailure;
      w.onmessageerror = handleWorkerFailure;
      return w;
    }

    function initWorkers() {
      if (typeof Worker === 'undefined') return false;
      try {
        workerCount = Math.max(1, alloc.trainingCores || 1);
        offloadCount = alloc.offloadEnabled ? Math.max(0, alloc.offloadCores || 0) : 0;
        const desiredTotal = workerCount + offloadCount;
        for (let i = 0; i < desiredTotal; i++) {
          workers.push(createOneWorker(i));
        }
        workerAvailable = workers.length > 0;
        return workerAvailable;
      } catch (_) {
        terminateAll();
        return false;
      }
    }

    function terminateAll() {
      for (const w of workers) {
        try {
          w.terminate();
        } catch (_) {}
      }
      workers = [];
      workerAvailable = false;
      workerCount = 0;
      busyWorkers.clear();
      notifyLaneActivity();
      for (const [, entry] of pending) {
        entry.reject(new Error('Worker fallback activated'));
      }
      pending.clear();
    }

    function resizeAllocation(newAllocation) {
      alloc = newAllocation;
      workerCount = Math.max(1, newAllocation.trainingCores || 1);
      offloadCount = newAllocation.offloadEnabled ? Math.max(0, newAllocation.offloadCores || 0) : 0;
      const desired = workerCount + offloadCount;
      if (typeof Worker === 'undefined') return;
      try {
        while (workers.length < desired) {
          workers.push(createOneWorker(workers.length));
        }
        workerAvailable = workers.length > 0;
        notifyLaneActivity();
      } catch (_) {}
    }

    initWorkers();

    function yieldFrame() {
      return new Promise((resolve) => setTimeout(resolve, 0));
    }

    async function runFallbackTask(task, payload) {
      await yieldFrame();
      if (task === 'parse_file') {
        return parseUploadedFile(payload.filename, payload.content);
      }
      if (task === 'encode_shard') {
        const { items, startIdx, inputCount, outputCount } = payload;
        const out = new Array(items.length);
        for (let i = 0; i < items.length; i++) {
          if (i > 0 && i % 250 === 0) await yieldFrame();
          const s = items[i];
          const inTrim = String(s.input ?? '').trim();
          const outTrim = String(s.output ?? '').trim();
          out[i] = {
            origIdx: startIdx + i,
            inputRaw: inTrim,
            outputRaw: outTrim,
            inputVec: encodeTextToVector(inTrim, inputCount, { isTarget: false }).vector,
            targetVec: encodeTextToVector(outTrim, outputCount, { isTarget: true }).vector,
          };
        }
        return out;
      }
      if (task === 'train_question') {
        const {
          layerSizes,
          precisionBits,
          masterWeights,
          masterBiases,
          adamState,
          curPair,
          replayPairs,
          epochs,
        } = payload;
        const nn = new NeuralNetwork(layerSizes, precisionBits);
        nn.masterWeights = masterWeights;
        nn.masterBiases = masterBiases;
        nn.importAdamState(adamState);
        let lastMse = 0;
        if (replayPairs && replayPairs.length > 0) {
          const batch = [curPair, ...replayPairs];
          const steps = Math.max(2, Math.min(10, Number(epochs) || 6));
          for (let st = 0; st < steps; st++) {
            const g = nn.computeBatchGradients(batch);
            nn.applyAccumulatedGradients(g.gradW, g.gradB, g.count, 0.035, true);
            lastMse = g.count > 0 ? g.totalMse / g.count : 0;
          }
        } else if ((Number(epochs) || 0) >= 50) {
          for (let ep = 0; ep < epochs; ep++) {
            if (ep > 0 && ep % 25 === 0) await yieldFrame();
            lastMse = nn.trainStep(curPair.inputVec, curPair.targetVec, 0.06, true).mse;
          }
        } else {
          const steps = Math.max(1, Math.min(4, Number(epochs) || 2));
          for (let st = 0; st < steps; st++) {
            lastMse = nn.trainStep(curPair.inputVec, curPair.targetVec, 0.03, true).mse;
          }
        }
        nn.applyPrecision(precisionBits);
        return {
          masterWeights: nn.masterWeights,
          masterBiases: nn.masterBiases,
          weights: nn.weights,
          biases: nn.biases,
          adamState: nn.exportAdamState(),
          mse: lastMse,
        };
      }
      if (task === 'compute_grad_shard') {
        const {
          layerSizes,
          precisionBits,
          masterWeights,
          masterBiases,
          shardPairs,
          workerId,
        } = payload;
        const nn = new NeuralNetwork(layerSizes, precisionBits);
        nn.masterWeights = masterWeights;
        nn.masterBiases = masterBiases;
        const { gradW, gradB, totalMse, count } = nn.computeBatchGradients(shardPairs || []);
        return {
          workerId: workerId ?? 0,
          gradW,
          gradB,
          totalMse,
          count,
          processed: count,
        };
      }
      if (task === 'train_shard') {
        const {
          layerSizes,
          precisionBits,
          masterWeights,
          masterBiases,
          adamState,
          resetAdam,
          shardPairs,
          epochs,
          learningRate,
          workerId,
        } = payload;
        const nn = new NeuralNetwork(layerSizes, precisionBits);
        nn.masterWeights = masterWeights.map((m) => m.map((r) => r.slice()));
        nn.masterBiases = masterBiases.map((v) => v.slice());
        if (resetAdam) {
          nn.resetAdamState();
        } else {
          nn.importAdamState(adamState);
        }
        let lastMse = 0;
        const lr = learningRate || 0.065;
        if (shardPairs.length > 1) {
          for (let ep = 0; ep < epochs; ep++) {
            if (ep > 0 && ep % 25 === 0) await yieldFrame();
            const g = nn.computeBatchGradients(shardPairs);
            nn.applyAccumulatedGradients(g.gradW, g.gradB, g.count, lr, true);
            lastMse = g.count > 0 ? g.totalMse / g.count : 0;
          }
        } else if (shardPairs.length === 1) {
          for (let ep = 0; ep < epochs; ep++) {
            lastMse = nn.trainStep(shardPairs[0].inputVec, shardPairs[0].targetVec, lr, true).mse;
          }
        }
        nn.applyPrecision(precisionBits);
        return {
          workerId: workerId ?? 0,
          masterWeights: nn.masterWeights,
          masterBiases: nn.masterBiases,
          weights: nn.weights,
          biases: nn.biases,
          adamState: nn.exportAdamState(),
          avgMse: lastMse,
          processed: shardPairs.length,
        };
      }
      if (task === 'train_epoch_step') {
        const {
          layerSizes,
          precisionBits,
          masterWeights,
          masterBiases,
          adamState,
          resetAdam,
          trainPairs,
          evalPairs,
          vocab,
          outputCount,
          tolerance,
          subSteps,
          learningRate,
          workerId,
        } = payload;
        const nn = new NeuralNetwork(layerSizes, precisionBits);
        nn.masterWeights = masterWeights;
        nn.masterBiases = masterBiases;
        if (resetAdam) {
          nn.resetAdamState();
        } else {
          nn.importAdamState(adamState);
        }
        const steps = Math.max(1, Number(subSteps) || 14);
        const lr = learningRate || 0.065;
        if (trainPairs.length === 1) {
          for (let st = 0; st < steps; st++) {
            nn.trainStep(trainPairs[0].inputVec, trainPairs[0].targetVec, lr, true);
          }
        } else if (trainPairs.length > 1) {
          for (let st = 0; st < steps; st++) {
            if (st > 0 && st % 6 === 0) await yieldFrame();
            const g = nn.computeBatchGradients(trainPairs);
            nn.applyAccumulatedGradients(g.gradW, g.gradB, g.count, lr, true);
          }
        }
        nn.applyPrecision(precisionBits);
        return {
          workerId: workerId ?? 0,
          masterWeights: nn.masterWeights,
          masterBiases: nn.masterBiases,
          weights: nn.weights,
          biases: nn.biases,
          adamState: nn.exportAdamState(),
          weightMetrics: computeWeightMetrics(nn),
          evalMetrics: evaluateNetworkDataset(
            nn,
            evalPairs && evalPairs.length > 0 ? evalPairs : trainPairs,
            vocab || trainPairs,
            outputCount,
            tolerance || 'standard'
          ),
        };
      }
      if (task === 'validate_shard') {
        const {
          layerSizes,
          precisionBits,
          masterWeights,
          masterBiases,
          valShard,
          vocab,
          outputCount,
          tolerance,
          workerId,
        } = payload;
        const nn = new NeuralNetwork(layerSizes, precisionBits);
        nn.masterWeights = masterWeights;
        nn.masterBiases = masterBiases;
        nn.applyPrecision(precisionBits);
        const compactVocab = deduplicateVocab(vocab);
        const rows = new Array(valShard.length);
        let passed = 0;
        let sumRmse = 0;
        let rmseCount = 0;
        for (let i = 0; i < valShard.length; i++) {
          if (i > 0 && i % 120 === 0) await yieldFrame();
          const pair = valShard[i];
          const outRes = nn.forward(pair.inputVec);
          const decoded = decodeOutput(outRes.output, compactVocab, pair.outputRaw, outputCount, {
            tolerance,
          });
          const ok = Boolean(decoded.isCorrect);
          if (ok) passed++;
          if (typeof decoded.rmse === 'number') {
            sumRmse += decoded.rmse;
            rmseCount++;
          }
          rows[i] = {
            origIdx: pair.origIdx,
            inputRaw: pair.inputRaw,
            expectedRaw: pair.outputRaw,
            predictedLabel: decoded.predictedLabel,
            rawVector: decoded.rawVector,
            rmse: decoded.rmse,
            isCorrect: ok,
          };
        }
        return { workerId: workerId ?? 0, rows, passed, sumRmse, rmseCount };
      }
      if (task === 'chatbot_segment') {
        const { filename, content, segmentMode } = payload;
        return segmentRawText(filename, content, { segmentMode: segmentMode || 'sentences' });
      }
      if (task === 'chatbot_train_batch') {
        const { exportedState, segments, penaltyRule, targetOrder, cascadeBelow, verifyUntilExact } = payload;
        const model = TokenChatbotModel.fromExport(exportedState);
        if (penaltyRule) model.penaltyRule = penaltyRule;
        let sampleStep = null;
        let lastRollout = null;
        let segHits = 0;
        let segPenalties = 0;
        let exactSentences = 0;
        for (let i = 0; i < segments.length; i++) {
          if (i > 0 && i % 40 === 0) await yieldFrame();
          const useVerify = verifyUntilExact !== false;
          const res = useVerify
            ? model.trainSegmentUntilExact(segments[i], {
                penaltyRule: model.penaltyRule,
                maxVerifyPasses: 8,
                targetOrder,
              })
            : model.trainSegment(segments[i], {
                recordSteps: i === segments.length - 1,
                penaltyRule: model.penaltyRule,
                targetOrder,
                cascadeBelow: cascadeBelow !== false,
              });
          segHits += res.segHits || 0;
          segPenalties += res.segPenalties || 0;
          if (res.exactSentenceMatch) exactSentences += 1;
          if (i === segments.length - 1) {
            lastRollout = res;
            const stepList = res.chainSteps || res.steps || [];
            if (stepList.length > 0) {
              sampleStep = stepList.find((s) => !s.hit) || stepList[stepList.length - 1];
            }
          }
        }
        return {
          exportedState: model.exportState(),
          segHits,
          segPenalties,
          exactSentences,
          sampleStep,
          lastRollout,
        };
      }
      if (task === 'cpu_stress_shard') {
        const iters = Math.max(10000, Math.min(2000000, Number(payload?.iterations) || 120000));
        let acc = Number(payload?.seed) || 0.37;
        for (let i = 1; i <= iters; i++) {
          acc = Math.sin(acc + i * 0.00013) * Math.cos(acc * 0.71) + 0.5001;
        }
        return { workerId: payload?.workerId ?? 0, ops: iters * 4, ok: Number.isFinite(acc) };
      }
      throw new Error(`Unknown fallback task: ${task}`);
    }

    async function runTask(task, payload, workerIdxOverride = null) {
      if (!workerAvailable || workers.length === 0) {
        const fid = fallbackTaskSeq++;
        activeFallbackTasks.set(fid, task);
        notifyLaneActivity();
        try {
          return await runFallbackTask(task, payload);
        } finally {
          activeFallbackTasks.delete(fid);
          notifyLaneActivity();
        }
      }
      const trainLimit = Math.max(1, Math.min(workers.length, workerCount || workers.length));
      const isOffload = OFFLOAD_TASKS.has(task);
      let wIdx;
      if (isOffload && offloadCount > 0 && workers.length > trainLimit && workerIdxOverride === null) {
        const offAvail = Math.min(offloadCount, workers.length - trainLimit);
        wIdx = trainLimit + (offloadRrIndex++ % Math.max(1, offAvail));
      } else {
        wIdx =
          workerIdxOverride !== null
            ? workerIdxOverride % trainLimit
            : rrIndex++ % trainLimit;
      }
      const worker = workers[wIdx];
      const id = nextMsgId++;

      busyWorkers.add(wIdx);
      notifyLaneActivity();

      return new Promise((resolve, reject) => {
        pending.set(id, { resolve, reject, workerIdx: wIdx, workerRef: worker, task });
        try {
          worker.postMessage({ id, task, payload: { ...payload, workerId: wIdx } });
        } catch (_) {
          pending.delete(id);
          busyWorkers.delete(wIdx);
          notifyLaneActivity();
          terminateAll();
          runFallbackTask(task, payload).then(resolve, reject);
        }
      }).catch((err) => {
        if (err && err.message === 'Worker fallback activated') {
          return runFallbackTask(task, payload);
        }
        throw err;
      });
    }

    function setLoadCapPct(pct) {
      loadCapPct = Number(pct) >= 95 ? 100 : 70;
    }

    function runShards(task, items, buildPayloadFn) {
      if (!items || items.length === 0) return Promise.resolve([]);
      const poolLimit = Math.max(1, Math.min(workers.length, workerCount || workers.length));
      const capLimit =
        loadCapPct >= 95 ? poolLimit : Math.max(1, Math.round(poolLimit * 0.7));
      const numWorkers = workerAvailable ? Math.min(capLimit, items.length) : 1;
      const chunkSize = Math.ceil(items.length / numWorkers);
      const promises = [];

      for (let w = 0; w < numWorkers; w++) {
        const startIdx = w * chunkSize;
        const slice = items.slice(startIdx, startIdx + chunkSize);
        if (slice.length === 0) continue;
        promises.push(runTask(task, buildPayloadFn(slice, startIdx, w), w));
      }
      return Promise.all(promises);
    }

    return {
      get allocation() {
        return alloc;
      },
      resizeAllocation,
      setLoadCapPct,
      getLoadCapPct() {
        return loadCapPct;
      },
      get isThreaded() {
        return workerAvailable;
      },
      get activeWorkerCount() {
        return workerAvailable ? Math.max(1, Math.min(workers.length, workerCount || workers.length)) : 1;
      },
      get busyMetrics() {
        return getBusyMetrics();
      },
      runTask,
      runShards,
    };
  }

  let computePool = createComputePool(computeAllocation);

  // =========================================================================
  // Dedicated Animation CPU Core (OffscreenCanvas Worker + HiDPI Fallback)
  // =========================================================================
  function createAnimationEngine() {
    let worker = null;
    let isDedicatedThread = false;
    let nnCtxFallback = null;
    let cbCtxFallback = null;
    let maxDprCap = 3;

    let nnSize = { width: 640, height: 400, dpr: computeEffectiveDpr(window.devicePixelRatio) };
    let cbSize = { width: 640, height: 360, dpr: computeEffectiveDpr(window.devicePixelRatio) };

    let nnPhaseSeq = 0;
    let lastNnPhaseKey = '';
    let lastNnSyncKey = '';

    let cbPhaseSeq = 0;
    let lastCbPhaseKey = '';
    let lastCbSyncKey = '';

    const canTransfer =
      typeof OffscreenCanvas !== 'undefined' &&
      typeof Worker !== 'undefined' &&
      typeof canvas.transferControlToOffscreen === 'function';

    if (canTransfer) {
      try {
        const nnOffscreen = canvas.transferControlToOffscreen();
        const transfers = [nnOffscreen];
        let cbOffscreen = null;
        if (chatbotCanvas && typeof chatbotCanvas.transferControlToOffscreen === 'function') {
          cbOffscreen = chatbotCanvas.transferControlToOffscreen();
          transfers.push(cbOffscreen);
        }
        worker = new Worker('animation-worker.js');
        worker.postMessage({ type: 'init', nnCanvas: nnOffscreen, cbCanvas: cbOffscreen, maxDpr: maxDprCap }, transfers);
        isDedicatedThread = true;
      } catch (_) {
        worker = null;
        isDedicatedThread = false;
      }
    }

    if (!isDedicatedThread) {
      nnCtxFallback = canvas.getContext('2d', { alpha: false });
      cbCtxFallback = chatbotCanvas ? chatbotCanvas.getContext('2d', { alpha: false }) : null;
    }

    function applyFallbackResize(targetCanvas, targetCtx, width, height) {
      if (!targetCanvas || !targetCtx) return { width, height, dpr: 2 };
      const w = Math.max(1, Math.round(width));
      const h = Math.max(1, Math.round(height));
      const dpr = Math.min(maxDprCap, computeEffectiveDpr(window.devicePixelRatio));
      const pw = Math.max(1, Math.round(w * dpr));
      const ph = Math.max(1, Math.round(h * dpr));
      if (targetCanvas.width !== pw || targetCanvas.height !== ph) {
        targetCanvas.width = pw;
        targetCanvas.height = ph;
      }
      targetCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
      targetCtx.imageSmoothingEnabled = true;
      if ('imageSmoothingQuality' in targetCtx) targetCtx.imageSmoothingQuality = 'high';
      targetCtx.lineCap = 'round';
      targetCtx.lineJoin = 'round';
      return { width: w, height: h, dpr };
    }

    function setMaxDpr(cap) {
      const nextCap = cap === 2 ? 2 : 3;
      if (nextCap !== maxDprCap) {
        maxDprCap = nextCap;
        resize('nn', nnSize.width, nnSize.height);
        resize('chatbot', cbSize.width, cbSize.height);
      }
    }

    function resize(target, width, height) {
      const dpr = Math.min(maxDprCap, computeEffectiveDpr(window.devicePixelRatio));
      const w = Math.max(1, Math.round(width));
      const h = Math.max(1, Math.round(height));
      if (target === 'nn') {
        nnSize = { width: w, height: h, dpr };
        lastNnSyncKey = '';
      } else {
        cbSize = { width: w, height: h, dpr };
        lastCbSyncKey = '';
      }

      if (isDedicatedThread && worker) {
        worker.postMessage({ type: 'resize', target, width: w, height: h, dpr, maxDpr: maxDprCap });
      } else if (target === 'nn') {
        nnSize = applyFallbackResize(canvas, nnCtxFallback, w, h);
      } else {
        cbSize = applyFallbackResize(chatbotCanvas, cbCtxFallback, w, h);
      }
    }

    function syncNeural(proj, now, force = false) {
      const anim = state.anim && !isChatbotProject(proj) ? state.anim : null;
      const phaseKey = anim ? `${anim.type}|${anim.phase}|${anim.startTime}` : '';
      if (phaseKey !== lastNnPhaseKey) {
        lastNnPhaseKey = phaseKey;
        nnPhaseSeq += 1;
      }

      const hoverKey = state.hoverNode ? `${state.hoverNode.layer}:${state.hoverNode.index}` : '';
      const syncKey = `${phaseKey}|rev:${state.renderRevision}|wb:${state.showWeightsBias}|bits:${proj?.precisionBits || 16}|hov:${hoverKey}|w:${nnSize.width}|h:${nnSize.height}|id:${proj?.id || ''}`;

      if (isDedicatedThread && worker) {
        // Avoid redundant worker IPC during intermediate smooth pulse frames when nothing changed
        if (!force && anim && syncKey === lastNnSyncKey) {
          return;
        }
        lastNnSyncKey = syncKey;
        worker.postMessage({
          type: 'sync_nn',
          snapshot: {
            width: state.layout.width || nnSize.width,
            height: state.layout.height || nnSize.height,
            nodes: state.layout.nodes,
            edges: state.layout.edges,
            radius: state.layout.radius,
            weights: proj?.network ? proj.network.weights : null,
            biases: proj?.network ? proj.network.biases : null,
            precisionBits: proj?.precisionBits || 16,
            showWeightsBias: state.showWeightsBias,
            hoverNode: state.hoverNode,
            anim: anim
              ? {
                  type: anim.type,
                  phase: anim.phase,
                  forwardDur: anim.forwardDur,
                  backwardDur: anim.backwardDur,
                  mainElapsedMs: Math.max(0, (now || performance.now()) - anim.startTime),
                  phaseSeq: nnPhaseSeq,
                }
              : null,
          },
        });
      } else if (nnCtxFallback) {
        renderNeuralFrame(
          nnCtxFallback,
          {
            width: state.layout.width || nnSize.width,
            height: state.layout.height || nnSize.height,
            nodes: state.layout.nodes,
            edges: state.layout.edges,
            radius: state.layout.radius,
            weights: proj?.network ? proj.network.weights : null,
            biases: proj?.network ? proj.network.biases : null,
            precisionBits: proj?.precisionBits || 16,
            showWeightsBias: state.showWeightsBias,
            hoverNode: state.hoverNode,
            anim: anim
              ? {
                  ...anim,
                  localStartTime: anim.startTime,
                }
              : null,
          },
          now
        );
      }
    }

    function syncChatbot(proj, now, force = false) {
      const anim =
        state.anim && (state.anim.type === 'chatbot_train' || state.anim.type === 'chatbot_test')
          ? state.anim
          : null;
      const step = anim?.currentStep || proj?.chatbotLastStep || null;
      const phaseKey = anim ? `${anim.type}|${anim.phase}|${anim.startTime}` : '';
      if (phaseKey !== lastCbPhaseKey) {
        lastCbPhaseKey = phaseKey;
        cbPhaseSeq += 1;
      }

      const stepKey = step
        ? `${(step.prefixTokens || []).join(' ')}>${step.beforePredicted}>${step.targetToken}>${step.hit}>o:${step.targetOrder || 0}`
        : '';
      const cbSummary = proj?.chatbotModel
        ? proj.chatbotModel.getModelSummary(proj.chatbotSegments)
        : { contextWindow: proj?.chatbotOrder || 5, segmentTokenCount: 0 };
      const syncKey = `${phaseKey}|${stepKey}|lbl:${anim?.statusLabel || ''}|cw:${cbSummary.contextWindow}|tk:${cbSummary.segmentTokenCount}|v:${proj?.chatbotModel?.vocabCount || 0}|s:${proj?.chatbotSegments?.length || 0}|w:${cbSize.width}|h:${cbSize.height}`;

      if (isDedicatedThread && worker) {
        if (!force && anim && syncKey === lastCbSyncKey) {
          return;
        }
        lastCbSyncKey = syncKey;
        worker.postMessage({
          type: 'sync_chatbot',
          snapshot: {
            width: cbSize.width,
            height: cbSize.height,
            vocabCount: proj?.chatbotModel?.vocabCount || 0,
            segmentsCount: proj?.chatbotSegments?.length || 0,
            contextWindow: cbSummary.contextWindow,
            totalTokens: cbSummary.segmentTokenCount || proj?.chatbotModel?.vocabCount || 0,
            step,
            anim: anim
              ? {
                  type: anim.type,
                  phase: anim.phase,
                  passIdx: (state.bgTrain && state.bgTrain.passIdx) ?? anim.passIdx ?? 0,
                  totalPasses: (state.bgTrain && state.bgTrain.totalPasses) ?? anim.totalPasses ?? 1,
                  statusLabel: anim.statusLabel || '',
                  predictDur: anim.predictDur,
                  penalizeDur: anim.penalizeDur,
                  correctDur: anim.correctDur,
                  mainElapsedMs: Math.max(0, (now || performance.now()) - anim.startTime),
                  phaseSeq: cbPhaseSeq,
                }
              : null,
          },
        });
      } else if (cbCtxFallback) {
        renderChatbotFrame(
          cbCtxFallback,
          {
            width: cbSize.width,
            height: cbSize.height,
            vocabCount: proj?.chatbotModel?.vocabCount || 0,
            segmentsCount: proj?.chatbotSegments?.length || 0,
            contextWindow: cbSummary.contextWindow,
            totalTokens: cbSummary.segmentTokenCount || proj?.chatbotModel?.vocabCount || 0,
            step,
            anim: anim
              ? {
                  ...anim,
                  localStartTime: anim.startTime,
                }
              : null,
          },
          now
        );
      }
    }

    return {
      isDedicatedThread,
      setMaxDpr,
      resize,
      syncNeural,
      syncChatbot,
    };
  }

  const animEngine = createAnimationEngine();

  function renderWorkerCoreLanes(activeSet = new Set()) {
    if (!workerCoresGridEl) return;
    const count = computePool.allocation.trainingCores;
    if (workerCoresGridEl.children.length !== count) {
      workerCoresGridEl.innerHTML = '';
      for (let i = 0; i < count; i++) {
        const pill = document.createElement('span');
        pill.className = 'worker-pill';
        pill.textContent = `W${i + 1}`;
        workerCoresGridEl.appendChild(pill);
      }
    }
    for (let i = 0; i < count; i++) {
      const pill = workerCoresGridEl.children[i];
      if (pill) {
        pill.classList.toggle('active', activeSet.has(i));
      }
    }
  }

  function updateSyncedCompletionUI(completed, total) {
    if (!computeSyncPctEl || !computeSyncBarEl) return;
    if (!total || total <= 0) {
      computeSyncPctEl.textContent = '0%';
      computeSyncBarEl.style.width = '0%';
      return;
    }
    const clamped = Math.min(total, Math.max(0, completed));
    const pct = Math.round((clamped / total) * 100);
    computeSyncPctEl.textContent = `${clamped} / ${total} (${pct}%)`;
    computeSyncBarEl.style.width = `${pct}%`;
  }

  function updateComputePanelUI(liveStatusText = null) {
    const a = computePool.allocation;
    if (computeTotalBadge) computeTotalBadge.textContent = `${a.totalCores} Cores`;
    renderWorkerCoreLanes();

    if (computeLiveStatusEl) {
      if (liveStatusText) {
        computeLiveStatusEl.textContent = liveStatusText;
      } else {
        computeLiveStatusEl.textContent = computePool.isThreaded
          ? `Separated: ${a.animationCores} Anim + ${a.offloadCores} Offload + ${a.trainingCores} Train · ${a.gpuCount || 0} GPU`
          : 'Separated async compute ready';
      }
    }
    renderEnvironmentScannerUI();
  }

  const GPUEngine = typeof window !== 'undefined' ? window.GPUEngine : null;

  function applyLoadCapMode(capPct) {
    const normalized = Number(capPct) >= 95 ? 100 : 70;
    state.computeLoadCapPct = normalized;
    computePool.setLoadCapPct(normalized);
    resourceSys.setLoadCap(normalized);
    if (GPUEngine?.configure) {
      GPUEngine.configure({ loadCapPct: normalized });
    }
    renderGpuConfigAndLoadTestUI();
    scheduleTelemetryRefresh();
    scheduleSystemsPanelRefresh();
  }

  function syncSpeedAndBatchSelects() {
    if (typeof document === 'undefined') return;
    document.querySelectorAll('[data-speed-sync]').forEach((el) => {
      if (el.value !== String(state.trainingSpeed)) el.value = String(state.trainingSpeed);
    });
    document.querySelectorAll('[data-batch-sync]').forEach((el) => {
      if (el.value !== String(state.trainingBatchSize)) el.value = String(state.trainingBatchSize);
    });
  }

  function setTrainingSpeedAndBatch(speedVal, batchVal) {
    if (speedVal !== undefined && speedVal !== null) {
      const s = String(speedVal);
      state.trainingSpeed = s === '1' || s === '2' || s === '4' || s === 'max' ? s : 'max';
      try { if (typeof localStorage !== 'undefined') localStorage.setItem('nn_train_speed', state.trainingSpeed); } catch (_) {}
    }
    if (batchVal !== undefined && batchVal !== null) {
      const b = String(batchVal);
      state.trainingBatchSize = b === 'auto' || Number(b) >= 1 ? b : 'auto';
      try { if (typeof localStorage !== 'undefined') localStorage.setItem('nn_train_batch', state.trainingBatchSize); } catch (_) {}
    }
    syncSpeedAndBatchSelects();
    scheduleTelemetryRefresh();
    scheduleSystemsPanelRefresh();
  }

  function resolveSpeedAndBatch(totalItems = 1) {
    const total = Math.max(1, Number(totalItems) || 1);
    const capPct = state.computeLoadCapPct >= 95 ? 100 : 70;
    const speedKey = String(state.trainingSpeed || 'max');
    const speedMult = speedKey === 'max' ? 8 : Math.max(1, Number(speedKey) || 4);
    const batchRaw = String(state.trainingBatchSize || 'auto');
    const explicitBatch = batchRaw !== 'auto' ? Math.max(1, Number(batchRaw) || 64) : 0;

    // Auto batch scales cleanly with hardware cap and speed; explicit selection respects user's chosen batch size
    const nnBatchSize =
      explicitBatch > 0
        ? Math.min(total, explicitBatch)
        : capPct >= 95
          ? Math.min(512, Math.max(32, Math.ceil(total / 4)))
          : Math.min(256, Math.max(16, Math.ceil(total / 8)));
    const innerSteps =
      speedKey === 'max'
        ? capPct >= 95
          ? 6
          : 4
        : Math.max(1, Math.min(6, speedMult));
    const cbChunkSize =
      explicitBatch > 0
        ? Math.max(8, explicitBatch * Math.min(4, speedMult))
        : Math.max(24, speedMult * (capPct >= 95 ? 48 : 24));
    const yieldMs = speedKey === 'max' || speedMult >= 4 ? 0 : speedMult === 2 ? 4 : 10;

    return {
      capPct,
      speedKey,
      speedMult,
      batchRaw,
      explicitBatch,
      nnBatchSize,
      cbChunkSize,
      innerSteps,
      yieldMs,
    };
  }

  function renderGpuConfigAndLoadTestUI(snap = null) {
    const engineSnap = snap || (GPUEngine ? GPUEngine.getSnapshot() : null);
    if (!engineSnap) return;
    const cfg = engineSnap.config || {};
    const lt = engineSnap.loadTest || {};
    const gpus = Array.isArray(cfg.gpus) ? cfg.gpus : [];
    const capPct = state.computeLoadCapPct >= 95 || Number(cfg.loadCapPct) >= 95 ? 100 : 70;

    if (gpuBackendPill) {
      gpuBackendPill.textContent = cfg.enabled ? cfg.backendLabel || 'GPU Ready' : 'CPUs Only';
      gpuBackendPill.className = `compute-pill ${cfg.enabled ? 'ok' : ''}`;
    }
    if (loadCapPill) {
      loadCapPill.textContent = capPct >= 95 ? '100% Max Push' : '70% Smooth';
      loadCapPill.className = `compute-pill ${capPct >= 95 ? 'err' : 'ok'}`;
    }
    if (loadCap70Btn) {
      const is70 = capPct < 95;
      loadCap70Btn.classList.toggle('active', is70);
      loadCap70Btn.setAttribute('aria-pressed', String(is70));
    }
    if (loadCap100Btn) {
      const is100 = capPct >= 95;
      loadCap100Btn.classList.toggle('active', is100);
      loadCap100Btn.classList.toggle('max-mode', is100);
      loadCap100Btn.setAttribute('aria-pressed', String(is100));
    }
    if (computeHardwareSelect) {
      const allOpt = computeHardwareSelect.querySelector('option[value="cpu-gpu-all"]');
      if (allOpt) {
        allOpt.textContent = gpus.length >= 2 ? `CPUs + ${gpus.length} GPUs (Multi-GPU)` : 'CPUs + All GPUs';
      }
      const singleOpt = computeHardwareSelect.querySelector('option[value="cpu-gpu-1"]');
      if (singleOpt) {
        singleOpt.textContent = gpus[0]?.name ? `CPUs + 1 GPU (${gpus[0].name})` : 'CPUs + 1 GPU (GPU 1)';
      }
      const modeVal = !cfg.enabled
        ? 'cpu-only'
        : String(cfg.targetMode) === '0'
          ? 'cpu-gpu-1'
          : 'cpu-gpu-all';
      if (computeHardwareSelect.value !== modeVal) {
        computeHardwareSelect.value = modeVal;
      }
    }
    if (gpuEnableBtn) {
      gpuEnableBtn.classList.toggle('active', Boolean(cfg.enabled));
      gpuEnableBtn.setAttribute('aria-pressed', String(Boolean(cfg.enabled)));
    }
    if (gpuDisableBtn) {
      gpuDisableBtn.classList.toggle('active', !cfg.enabled);
      gpuDisableBtn.classList.toggle('off-mode', !cfg.enabled);
      gpuDisableBtn.setAttribute('aria-pressed', String(!cfg.enabled));
    }
    if (gpuTargetSelect) {
      const expectedCount = 1 + gpus.length;
      if (gpuTargetSelect.options.length !== expectedCount) {
        gpuTargetSelect.innerHTML = '';
        const allOpt = document.createElement('option');
        allOpt.value = 'all';
        allOpt.textContent = gpus.length > 1 ? `All GPUs (${gpus.length} Multi-GPU)` : 'All GPUs (Auto)';
        gpuTargetSelect.appendChild(allOpt);
        gpus.forEach((g, idx) => {
          const opt = document.createElement('option');
          opt.value = String(idx);
          opt.textContent = `GPU ${idx + 1}: ${g.name}`;
          gpuTargetSelect.appendChild(opt);
        });
      }
      gpuTargetSelect.value = String(cfg.targetMode || 'all');
      gpuTargetSelect.disabled = !cfg.enabled;
    }

    if (loadtestStartBtn) {
      loadtestStartBtn.textContent = lt.running ? 'Stop Load Test' : 'Start Load Test';
      loadtestStartBtn.classList.toggle('running', Boolean(lt.running));
    }
    if (loadtestSummaryPill) {
      if (lt.running) {
        loadtestSummaryPill.textContent = 'MAX STRESS RUNNING';
        loadtestSummaryPill.className = 'compute-pill ok';
      } else if (lt.overallOk === true) {
        loadtestSummaryPill.textContent = 'ALL SYSTEMS PASS';
        loadtestSummaryPill.className = 'compute-pill ok';
      } else if (lt.overallOk === false) {
        loadtestSummaryPill.textContent = 'CHECK FAILED';
        loadtestSummaryPill.className = 'compute-pill err';
      } else {
        loadtestSummaryPill.textContent = 'IDLE';
        loadtestSummaryPill.className = 'compute-pill';
      }
    }

    const applySubStatus = (el, sub) => {
      if (!el || !sub) return;
      el.textContent = sub.detail || sub.status || 'Ready';
      el.className =
        sub.ok === true ? 'pass' : sub.ok === false ? 'fail' : sub.status === 'ACTIVE' ? 'active' : '';
    };
    if (lt.subsystems) {
      applySubStatus(loadtestGpuStatus, lt.subsystems.gpu);
      applySubStatus(loadtestGfxStatus, lt.subsystems.gfx);
      applySubStatus(loadtestCpuStatus, lt.subsystems.cpu);
    }
  }

  function renderEnvironmentScannerUI() {
    const a = computePool.allocation;
    const tot = Math.max(1, a.totalCores || 4);

    const gpuLabel = a.gpuAvailable
      ? `${a.gpuCount || 1} GPU · ${a.gpuName}${a.vramTotalMB ? ` · ${(a.vramTotalMB / 1024).toFixed(1)} GB VRAM` : ''}${a.gpuCores ? ` (${a.gpuCores} CUDA cores)` : ''}`
      : `${a.gpuName || 'Browser WebGL'}`;
    const storageText =
      a.storageFreeBytes > 0
        ? `${formatByteSize(a.storageFreeBytes)} free${a.storageTotalBytes ? ` / ${formatByteSize(a.storageTotalBytes)}` : ''}`
        : 'Browser Sandbox Quota';

    if (specGpuCountVal) {
      specGpuCountVal.textContent = a.gpuAvailable
        ? `${a.gpuCount || 1} GPU${(a.gpuCount || 1) > 1 ? 's' : ''}`
        : '0 Dedicated GPU';
    }
    if (specGpuNameSub) {
      specGpuNameSub.textContent = a.gpuAvailable
        ? `${a.gpuName}${a.gpuCores ? ` (${a.gpuCores} cores)` : ''}`
        : `${a.gpuName || 'Browser WebGL Fallback'}`;
    }
    if (specVramVal) {
      specVramVal.textContent = a.vramTotalMB > 0
        ? `${(a.vramTotalMB / 1024).toFixed(2)} GB VRAM`
        : 'Shared GPU';
    }
    if (specVramSub) {
      specVramSub.textContent = a.vramTotalMB > 0
        ? `${a.vramFreeMB > 0 ? `${(a.vramFreeMB / 1024).toFixed(2)} GB free` : `${a.vramTotalMB} MB total`}`
        : (a.gpuAvailable ? 'WebGPU / WebGL2 active' : 'Uses System RAM / CPU');
    }
    if (specCpuCoresVal) {
      specCpuCoresVal.textContent = `${a.totalCores} CPU Cores`;
    }
    if (specCpuModelSub) {
      specCpuModelSub.textContent = a.cpuModel || a.environment || 'Host CPU';
    }
    if (specRamVal) {
      specRamVal.textContent = a.memoryTotalMB > 0
        ? `${(a.memoryTotalMB / 1024).toFixed(1)} GB RAM`
        : 'Browser RAM';
    }
    if (specDiskSub) {
      specDiskSub.textContent = a.storageFreeBytes > 0
        ? `${formatByteSize(a.storageFreeBytes)} disk free`
        : storageText;
    }

    if (envPlatformBadge) {
      envPlatformBadge.textContent = `${a.environment || 'Browser'} · ${a.gpuCount || 0}G/${tot}C`;
    }
    if (authEnvBadge) authEnvBadge.textContent = `${a.environment} · ${tot} CPU · ${a.gpuCount || 0} GPU`;
    if (authEnvSummary) {
      authEnvSummary.textContent = `CPUs: ${tot} cores (${a.animationCores} Anim, ${a.offloadCores} Offload, ${a.trainingCores} Train) · GPUs: ${a.gpuCount || 0} (${gpuLabel}) · Storage: ${storageText}`;
    }
    renderLiveTelemetryBars();
    renderDriveStorageDashboardUI();
  }

  let serverEnvReachable = true;

  function scheduleTelemetryRefresh() {
    if (scheduleTelemetryRefresh._timer) return;
    scheduleTelemetryRefresh._timer = setTimeout(() => {
      scheduleTelemetryRefresh._timer = 0;
      renderLiveTelemetryBars();
    }, 140);
  }

  function applyFlowBar(textEl, barEl, pctValue, displayText = null, baseClass = '') {
    const clamped = Math.max(0, Math.min(100, Number(pctValue) || 0));
    if (textEl) {
      textEl.textContent = displayText !== null ? displayText : `${Math.round(clamped)}%`;
    }
    if (barEl) {
      barEl.style.width = `${(clamped > 0 ? Math.max(2, clamped) : 0).toFixed(1)}%`;
      const tone = clamped >= 90 ? ' limit' : clamped >= 75 ? ' warn' : '';
      const flowing = clamped >= 8 ? ' flowing' : '';
      barEl.className = `flow-fill${baseClass ? ` ${baseClass}` : ''}${tone}${flowing}`;
    }
  }

  function renderLiveTelemetryBars() {
    const a = computePool.allocation;
    const busy = computePool.busyMetrics || { totalBusy: 0, trainBusy: 0, offloadBusy: 0 };
    const isAnimActive = Boolean(state.anim);
    const isBgTraining = Boolean(state.bgTrain && state.bgTrain.active && !state.bgTrain.done);
    const activeProj = getActiveProject();
    const totalCores = Math.max(1, a.totalCores || 4);
    const gpuSnap = GPUEngine ? GPUEngine.getSnapshot() : null;
    const lt = gpuSnap?.loadTest || { running: false, targets: {} };
    const gpuMetrics = gpuSnap?.metrics || {};
    const gpuConfig = gpuSnap?.config || { enabled: true, targetMode: 'all' };

    if (!isBgTraining && !isAnimActive && !lt.running && gpuMetrics.trainingGpuPct > 0 && GPUEngine?.clearTrainingKernelState) {
      GPUEngine.clearTrainingKernelState();
    }

    // 1. Graphic Core Usage % AND how many CPU cores / CPU % it consumes (slow ~32 FPS fixed-rate animator)
    const activeCap = state.computeLoadCapPct >= 95 ? 100 : 70;
    const gfxStress = lt.running && lt.targets?.gfx ? Math.max(activeCap >= 95 ? 92 : 66, Number(gpuMetrics.gfxStressPct) || activeCap) : 0;
    const animGfxBase = isAnimActive ? (isChatbotProject(activeProj) ? 24 : 28) : 0;
    const gfxPct = Math.min(
      100,
      Math.max(0, Math.round(Math.max(gfxStress, animGfxBase)))
    );
    const animCores = a.animationCores || 1;
    const gfxCpuSharePct = gfxPct > 0
      ? Math.max(1, Math.round((gfxPct / 100) * (animCores / totalCores) * 100))
      : 0;
    const gfxLabelText = `${gfxPct}% · ${animCores}/${totalCores} CPU (${gfxCpuSharePct}%)`;

    // 2. CPU Compute Cores Usage % (respects exact 70% Smooth cap vs 100% Max Push during training)
    const isTrainingActive = isBgTraining || (isAnimActive && (state.anim.type === 'train' || state.anim.type === 'chatbot_train' || state.anim.type === 'auto_adjust'));
    const workerTrainRatio = ((busy.trainBusy + (a.offloadEnabled ? busy.offloadBusy : 0)) / Math.max(1, totalCores - animCores)) * 100;
    const trainActiveBoost = isTrainingActive ? (activeCap >= 95 ? 100 : 70) : 0;
    const cpuLoadTestPct = lt.running && lt.targets?.cpu ? Math.max(activeCap >= 95 ? 100 : 70, Number(gpuMetrics.cpuStressPct) || activeCap) : 0;
    const rawCpuPct = Math.max(Number(a.cpuUsagePct) || 0, workerTrainRatio, trainActiveBoost, cpuLoadTestPct);
    const cpuTrainPct = Math.min(
      lt.running || isTrainingActive ? activeCap : 100,
      Math.round(rawCpuPct)
    );
    const spdTag = state.trainingSpeed === 'max' ? 'MAX' : `${state.trainingSpeed}x`;
    const cpuLabelText = `${cpuTrainPct}% · ${a.trainingCores}W/${totalCores}C (${activeCap}% Cap · ${spdTag})${lt.running && gpuMetrics.cpuOpsPerSec ? ` · ${(gpuMetrics.cpuOpsPerSec / 1e6).toFixed(1)}M ops` : ''}`;

    const gpuList = Array.isArray(a.gpus) ? a.gpus : [];
    const activeGpuCount = gpuConfig.enabled
      ? (gpuConfig.targetMode === 'all' ? gpuList.length : Math.min(1, gpuList.length))
      : 0;

    // Sync Modular Systems OS & Top CPU Cores Sheet (completely separated Background Trainer vs Skippable Animator)
    resourceSys.updateEnvironment(a);
    resourceSys.setLoadCap(activeCap);
    resourceSys.setHardwareMode(gpuConfig.hardwareMode || 'cpu-gpu-all', a.gpuCount || 0);
    graphicsSys.configure({
      dedicatedThread: animEngine.isDedicatedThread,
      isCloud: Boolean(a.isCloud),
      loadTestActive: Boolean(lt.running && lt.targets?.gfx),
      fps: Number(gpuMetrics.gfxFps) || 32,
      skippedCount: Number(state.anim?.skippedCount) || 0,
      liveStageTarget: isBgTraining
        ? `#${(state.bgTrain.liveIndex || 0) + 1}/${state.bgTrain.total || 1}`
        : state.anim?.type || 'Idle',
    });
    graphicsSys.setAnimationState(state.anim?.type || (lt.running ? 'load_test' : 'idle'));
    processSys.reportProcessState({
      activeProcess: lt.running
        ? 'gpu_loadtest'
        : isBgTraining
          ? state.bgTrain.stageLabel || `${state.bgTrain.mode}_bg_train`
          : state.anim?.type || 'idle',
      loadCapPct: activeCap,
      workerCount: computePool.activeWorkerCount,
      busyWorkers: busy.totalBusy,
      opsPerSec: Number(gpuMetrics.cpuOpsPerSec) || 0,
      trainingSpeed: state.trainingSpeed,
      batchSize: state.trainingBatchSize,
      stageLabel: state.bgTrain?.stageLabel || 'Idle',
      activeGpuCount,
    });
    renderCpuCoresSheet(cpuTrainPct, gfxPct);

    // 3. VRAM Usage %
    let estModelBytes = 0;
    if (activeProj) {
      if (isChatbotProject(activeProj) && activeProj.chatbotModel) {
        estModelBytes = estimateChatbotStorageStats(activeProj.chatbotModel, activeProj.chatbotSegments?.length || 0).estimatedBytes;
      } else if (activeProj.network) {
        estModelBytes = computeNetworkStorageStats(activeProj.network, activeProj.precisionBits, { trainedPairs: [] }).rawBytes;
      }
    }
    const vramTotalMB = Number(a.vramTotalMB) || 0;
    const vramUsedMB =
      Number(a.vramUsedMB) > 0
        ? Number(a.vramUsedMB)
        : vramTotalMB > 0
          ? Math.min(vramTotalMB, Math.round((estModelBytes / (1024 * 1024)) * 100) / 100 + (lt.running || isAnimActive ? 64 : 12))
          : 0;
    const vramPct = vramTotalMB > 0 ? Math.min(100, Math.round((vramUsedMB / vramTotalMB) * 1000) / 10) : 0;
    const vramText =
      vramTotalMB > 0
        ? `${vramUsedMB >= 1024 ? `${(vramUsedMB / 1024).toFixed(2)} GB` : `${vramUsedMB.toFixed(1)} MB`} / ${(vramTotalMB / 1024).toFixed(1)} GB (${vramPct}%)`
        : 'Shared GPU';

    // 4. System RAM Usage %
    const perfMem = typeof performance !== 'undefined' && performance.memory ? performance.memory : null;
    const ramTotalMB = Number(a.memoryTotalMB) || (perfMem ? Math.round(perfMem.jsHeapSizeLimit / (1024 * 1024)) : 0);
    const ramUsedMB =
      Number(a.memoryUsedMB) > 0
        ? Number(a.memoryUsedMB)
        : perfMem
          ? Math.round(perfMem.usedJSHeapSize / (1024 * 1024))
          : 0;
    const ramPct = ramTotalMB > 0 ? Math.min(100, Math.round((ramUsedMB / ramTotalMB) * 1000) / 10) : 0;
    const ramText =
      ramTotalMB > 0
        ? `${(ramUsedMB / 1024).toFixed(1)} / ${(ramTotalMB / 1024).toFixed(1)} GB (${ramPct}%)`
        : 'Browser Sandbox';

    // Update Offload Toggle Pills
    if (offloadModePill) {
      offloadModePill.textContent = a.offloadEnabled ? 'We are Offloading' : 'Not Offloading';
      offloadModePill.className = `compute-pill ${a.offloadEnabled ? 'ok' : ''}`;
    }
    if (offloadEnableBtn) {
      offloadEnableBtn.classList.toggle('active', a.offloadEnabled);
      offloadEnableBtn.setAttribute('aria-pressed', String(a.offloadEnabled));
    }
    if (offloadDisableBtn) {
      offloadDisableBtn.classList.toggle('active', !a.offloadEnabled);
      offloadDisableBtn.classList.toggle('off-mode', !a.offloadEnabled);
      offloadDisableBtn.setAttribute('aria-pressed', String(!a.offloadEnabled));
    }

    // Apply Slim Flow Meters (Zero Power Clutter)
    applyFlowBar(gfxUsageVal, gfxUsageBar, gfxPct, gfxLabelText, 'warn');
    applyFlowBar(cpuUsageVal, cpuUsageBar, cpuTrainPct, cpuLabelText, 'flow-fill-blue');
    applyFlowBar(memVramVal, memVramBar, vramPct, vramText, 'flow-fill-purple');
    applyFlowBar(memRamVal, memRamBar, ramPct, ramText, 'flow-fill-green');

    // Apply Per-GPU Flow Bars in-place without DOM teardown/rebuild thrashing
    if (perGpuBarsList) {
      const gpuList = Array.isArray(a.gpus) ? a.gpus : [];
      const gpuSig = `${gpuList.length}:${gpuList.map((g, idx) => `${g.index ?? idx}|${g.name || ''}`).join(';')}`;
      if (perGpuBarsList._gpuSig !== gpuSig) {
        perGpuBarsList._gpuSig = gpuSig;
        perGpuBarsList._gpuCards = [];
        perGpuBarsList.innerHTML = '';
        if (gpuList.length === 0) {
          const note = document.createElement('div');
          note.className = 'muted-note';
          note.textContent = 'No GPU adapter reported — enable WebGPU/WebGL2 below';
          perGpuBarsList.appendChild(note);
        } else {
          for (let i = 0; i < gpuList.length; i++) {
            const g = gpuList[i];
            const card = document.createElement('div');
            card.className = 'gpu-bar-card';

            const compRow = document.createElement('div');
            compRow.className = 'cap-label-line';
            const cLbl = document.createElement('span');
            cLbl.textContent = `GPU ${i + 1} (${g.name})`;
            cLbl.title = cLbl.textContent;
            const cVal = document.createElement('code');
            compRow.appendChild(cLbl);
            compRow.appendChild(cVal);

            const cTrack = document.createElement('div');
            cTrack.className = 'flow-track';
            const cFill = document.createElement('div');
            cTrack.appendChild(cFill);

            card.appendChild(compRow);
            card.appendChild(cTrack);
            perGpuBarsList.appendChild(card);
            perGpuBarsList._gpuCards.push({ cVal, cFill });
          }
        }
      }
      if (gpuList.length > 0 && Array.isArray(perGpuBarsList._gpuCards)) {
        for (let i = 0; i < gpuList.length; i++) {
          const g = gpuList[i];
          const refs = perGpuBarsList._gpuCards[i];
          if (!refs) continue;
          const gTotal = Number(g.vramTotalMB) || 0;
          const gUsed = Number(g.vramUsedMB) > 0 ? Number(g.vramUsedMB) : gTotal > 0 ? Math.min(gTotal, vramUsedMB) : 0;
          const enginePct = Array.isArray(gpuMetrics.perGpuLoadPct) ? Number(gpuMetrics.perGpuLoadPct[i]) || 0 : 0;
          const isSelected = GPUEngine ? GPUEngine.isGpuTargeted(i) : true;
          const trainFallback = isTrainingActive && gpuConfig.enabled && isSelected ? (activeCap >= 95 ? 100 : 70) : 0;
          const gCompPct = Math.min(100, Math.round(Math.max(Number(g.computePct) || 0, enginePct, trainFallback)));
          const vramPart = gTotal > 0 ? ` · ${gUsed}/${gTotal}MB` : '';
          const statePart = !gpuConfig.enabled ? ' · Disabled' : !isSelected ? ' · Standby' : isTrainingActive && isChatbotProject(activeProj) ? ' · Token GPU+CPU' : isTrainingActive ? ` · ${activeCap}% GPU` : '';
          applyFlowBar(refs.cVal, refs.cFill, gCompPct, `${gCompPct}%${vramPart}${statePart}`, 'flow-fill-blue');
        }
      }
    }
    if (topStatsSummaryPill) {
      const gpuCountTxt = a.gpuCount > 0 ? `${a.gpuCount} GPU` : 'CPU Only';
      topStatsSummaryPill.textContent = `${gpuCountTxt} · ${totalCores} Cores · Unlimited MB`;
    }
  }

  function setOffloadingMode(enabled) {
    state.offloadEnabled = Boolean(enabled);
    const baseEnv = state.lastRawEnv || computePool.allocation;
    computeAllocation = allocateComputeCores({
      ...baseEnv,
      offloadEnabled: state.offloadEnabled,
    });
    state.envScan = computeAllocation;
    computePool.resizeAllocation(computeAllocation);
    updateComputePanelUI();
  }

  function getPendingDriveUpdateCount() {
    return (
      state.driveDirtyProjects.size +
      state.driveDirtyFiles.size +
      state.driveDeletedProjects.size +
      state.driveDeletedFiles.size +
      (state.driveDirtyMeta ? 1 : 0)
    );
  }

  function renderDriveStorageDashboardUI() {
    const authed = Boolean(DB && DB.isAuthenticated());
    const quota = DB ? DB.getDriveQuota() : { limitBytes: 0, usageBytes: 0, freeBytes: 0 };
    const ping = DB && DB.getPingStatus ? DB.getPingStatus() : { responding: false, message: 'Not connected' };
    const pendingCount = getPendingDriveUpdateCount();

    storageSys.updateMetrics({
      authed,
      quota,
      pendingCount,
      savedFilesCount: state.savedFiles.length,
    });
    if (tabRightFilesBtn) {
      tabRightFilesBtn.textContent = `Drive Files (${state.savedFiles.length})`;
    }

    if (drivePendingVal) {
      drivePendingVal.textContent = `${pendingCount} queued`;
    }
    if (driveSyncPolicyLabel) {
      driveSyncPolicyLabel.textContent = authed
        ? 'Runs locally · Drive updates every 10:00'
        : 'Local mode · Connect Client ID to enable 10m Drive sync';
    }

    if (!authed) {
      if (drivePingBadge) {
        drivePingBadge.textContent = state.driveLocalMode ? 'Local Mode' : 'Disconnected';
        drivePingBadge.className = 'compute-pill';
      }
      if (envDriveQuotaVal) envDriveQuotaVal.textContent = 'Not connected';
      if (driveUsedTotalVal) driveUsedTotalVal.textContent = '-';
      if (topDriveFreePill) topDriveFreePill.hidden = true;
      if (driveQuotaBar) driveQuotaBar.style.width = '0%';
      if (drivePingDetail) {
        drivePingDetail.textContent = state.driveLocalMode
          ? 'Local mode · Click Ping to connect Google Drive'
          : 'Sign in with Google to view live Drive quota';
      }
      return;
    }

    if (drivePingBadge) {
      drivePingBadge.textContent = ping.responding
        ? `Responding (${ping.latencyMs || 1}ms)`
        : 'Connected';
      drivePingBadge.className = `compute-pill ${ping.responding ? 'ok' : ''}`;
    }
    const freeDisplay = quota.limitBytes > 0 ? `${formatByteSize(quota.freeBytes)} Free` : 'Unlimited';
    if (envDriveQuotaVal) {
      envDriveQuotaVal.textContent = freeDisplay;
    }
    if (topDriveFreePill) {
      topDriveFreePill.hidden = false;
      topDriveFreePill.textContent = quota.limitBytes > 0 ? `${formatByteSize(quota.freeBytes)} Free` : 'Drive OK';
    }
    if (driveUsedTotalVal) {
      const inDriveSuffix = quota.usageInDriveBytes > 0 ? ` (${formatByteSize(quota.usageInDriveBytes)} in Drive)` : '';
      driveUsedTotalVal.textContent =
        quota.limitBytes > 0
          ? `${formatByteSize(quota.usageBytes)} / ${formatByteSize(quota.limitBytes)}${inDriveSuffix}`
          : `${formatByteSize(quota.usageBytes)} used${inDriveSuffix}`;
    }
    if (driveQuotaBar) {
      const pct =
        quota.limitBytes > 0
          ? Math.min(100, Math.max(1, (quota.usageBytes / quota.limitBytes) * 100))
          : 4;
      driveQuotaBar.style.width = `${pct.toFixed(1)}%`;
    }
    if (drivePingDetail) {
      const user = DB.getCurrentUser();
      const timeStr = ping.testedAt
        ? new Date(ping.testedAt).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })
        : '';
      drivePingDetail.textContent = ping.responding
        ? `${user?.email || 'Drive Connected'} · Verified ${timeStr} (${ping.latencyMs}ms)`
        : `${user?.email || 'Drive Connected'} · ${ping.message || 'Quota synced'}`;
    }
  }

  function extractCleanGpuName(rawRenderer) {
    let txt = String(rawRenderer || '').trim();
    if (!txt) return 'Unknown GPU';
    const angleMatch = txt.match(/ANGLE\s*\([^,]+,\s*(.+)\)/i);
    if (angleMatch && angleMatch[1]) {
      txt = angleMatch[1].trim();
    }
    txt = txt.replace(/\s*\(0x[0-9a-f]+\).*/i, '').replace(/\s+Direct3D\d+.*$/i, '').trim();
    return txt.length > 52 ? `${txt.slice(0, 49)}...` : txt;
  }

  let cachedBrowserHwProbe = null;
  let envScanInFlight = false;

  /** Probes Python server /api/env (Kaggle/Colab/Local) + cached browser WebGL/WebGPU info. */
  async function scanCloudAndBrowserEnvironment(silentPoll = false) {
    if (envScanInFlight && silentPoll) return computeAllocation;
    envScanInFlight = true;
    try {
    let totalCores = typeof navigator !== 'undefined' && navigator.hardwareConcurrency ? navigator.hardwareConcurrency : 4;
    let envName = 'Browser Static Runtime';
    let isCloud = false;
    let cpuModel = 'Host CPU';
    let cpuUsagePct = 0;
    let perCorePct = [];
    let memoryTotalMB = typeof navigator !== 'undefined' && navigator.deviceMemory ? Math.round(navigator.deviceMemory * 1024) : 0;
    let memoryFreeMB = 0;
    let memoryUsedMB = 0;

    // Cache WebGL/WebGPU probe once per session so 3s polling never allocates GPU contexts
    if (!cachedBrowserHwProbe || !silentPoll) {
      let gpu = { available: false, count: 0, name: 'Checking WebGL...', vramTotalMB: 0, vramUsedMB: 0, vramFreeMB: 0, vramPct: 0, computePct: 0, gpuCores: 0, gpus: [] };
      let storage = { freeBytes: 0, totalBytes: 0 };

      try {
        const glCanvas = document.createElement('canvas');
        const gl = glCanvas.getContext('webgl') || glCanvas.getContext('experimental-webgl');
        if (gl) {
          const dbg = gl.getExtension('WEBGL_debug_renderer_info');
          if (dbg) {
            const renderer = gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL);
            if (renderer) {
              gpu.name = extractCleanGpuName(renderer);
              if (!/swiftshader|llvmpipe|software|checking/i.test(gpu.name)) {
                gpu.available = true;
                gpu.count = 1;
              }
            }
          }
        }
      } catch (_) {}

      try {
        if (typeof navigator !== 'undefined' && navigator.gpu?.requestAdapter) {
          const adapter = await navigator.gpu.requestAdapter();
          if (adapter) {
            gpu.available = true;
            gpu.count = 1;
            if (adapter.limits?.maxBufferSize) {
              gpu.vramTotalMB = Math.round(adapter.limits.maxBufferSize / (1024 * 1024));
            }
          }
        }
      } catch (_) {}

      try {
        if (typeof navigator !== 'undefined' && navigator.storage?.estimate) {
          const est = await navigator.storage.estimate();
          if (est?.quota) {
            storage.totalBytes = Number(est.quota) || 0;
            storage.freeBytes = Math.max(0, (Number(est.quota) || 0) - (Number(est.usage) || 0));
          }
        }
      } catch (_) {}

      cachedBrowserHwProbe = { gpu, storage };
    }

    let gpu = {
      ...cachedBrowserHwProbe.gpu,
      gpus: Array.isArray(cachedBrowserHwProbe.gpu.gpus) ? cachedBrowserHwProbe.gpu.gpus.map((g) => ({ ...g })) : [],
    };
    let storage = { ...cachedBrowserHwProbe.storage };

    // 4. Query Python server /api/env if launched on Kaggle/Cloud/Local server.py
    if (serverEnvReachable || !silentPoll) {
      try {
        const ctrl = typeof AbortController !== 'undefined' ? new AbortController() : null;
        const timer = ctrl ? setTimeout(() => ctrl.abort(), 3500) : null;
        const resp = await fetch('api/env', ctrl ? { signal: ctrl.signal } : undefined);
        if (timer) clearTimeout(timer);
        if (resp.ok) {
          serverEnvReachable = true;
          const srv = await resp.json();
          if (srv?.ok) {
            envName = srv.environment || envName;
            isCloud = Boolean(srv.isCloud);
            totalCores = Number(srv.cpu?.totalCores) || totalCores;
            if (srv.cpu?.model) cpuModel = srv.cpu.model;
            cpuUsagePct = Number(srv.cpu?.usagePct) || 0;
            if (Array.isArray(srv.cpu?.perCorePct)) perCorePct = srv.cpu.perCorePct;
            if (Number(srv.cpu?.memoryTotalMB) > 0) memoryTotalMB = Number(srv.cpu.memoryTotalMB);
            if (Number(srv.cpu?.memoryFreeMB) > 0) memoryFreeMB = Number(srv.cpu.memoryFreeMB);
            if (Number(srv.cpu?.memoryUsedMB) > 0) memoryUsedMB = Number(srv.cpu.memoryUsedMB);
            if (srv.gpu?.available) {
              const wgpuMb = Number(gpu.vramTotalMB) || 0;
              gpu = {
                ...srv.gpu,
                gpus: Array.isArray(srv.gpu.gpus) ? srv.gpu.gpus.map((g) => ({ ...g })) : [],
              };
              if (gpu.source === 'win32-wmi' && (Number(gpu.vramTotalMB) || 0) <= 512 && wgpuMb > gpu.vramTotalMB) {
                gpu.vramTotalMB = wgpuMb;
                gpu.vramFreeMB = Math.max(0, wgpuMb - (Number(gpu.vramUsedMB) || 0));
                if (gpu.gpus[0]) {
                  gpu.gpus[0].vramTotalMB = wgpuMb;
                  gpu.gpus[0].vramFreeMB = gpu.vramFreeMB;
                }
              }
            }
            if (srv.storage?.totalBytes > 0) {
              storage = srv.storage;
            }
          }
        } else if (resp.status === 404) {
          serverEnvReachable = false;
        }
      } catch (_) {
        serverEnvReachable = false;
      }
    }

    const rawEnvPayload = {
      totalCores,
      cpuModel,
      cpuUsagePct,
      perCorePct,
      memoryTotalMB,
      memoryFreeMB,
      memoryUsedMB,
      environment: envName,
      isCloud,
      gpu,
      storage,
      offloadEnabled: state.offloadEnabled,
    };
    const prevTrain = computePool.allocation?.trainingCores;
    const prevOffload = computePool.allocation?.offloadCores;
    state.lastRawEnv = rawEnvPayload;
    computeAllocation = allocateComputeCores(rawEnvPayload);
    state.envScan = computeAllocation;
    computePool.resizeAllocation(computeAllocation);
    animEngine.setMaxDpr(computeAllocation.isCloud ? 2 : 3);
    const isCudaSrv = gpu.source === 'nvidia-smi' || gpu.source === 'torch.cuda';
    if (GPUEngine?.configure) {
      const curCfg = GPUEngine.getConfig();
      if (curCfg.isCloud !== Boolean(computeAllocation.isCloud) || isCudaSrv) {
        GPUEngine.configure({
          isCloud: Boolean(computeAllocation.isCloud),
          serverCuda: isCudaSrv,
        });
      }
    }
    if (GPUEngine?.setDiscoveredGpus) {
      GPUEngine.setDiscoveredGpus(computeAllocation.gpus, gpu.source);
      renderGpuConfigAndLoadTestUI();
    }
    const topologyChanged =
      prevTrain !== computeAllocation.trainingCores || prevOffload !== computeAllocation.offloadCores;
    if (!silentPoll || topologyChanged) {
      updateComputePanelUI();
    } else {
      renderEnvironmentScannerUI();
    }
    return computeAllocation;
    } finally {
      envScanInFlight = false;
    }
  }

  // =========================================================================
  // Persistence & Google Drive Sync Helpers (10-Minute Logs + Cloud Recovery)
  // =========================================================================
  function isChatbotProject(proj) {
    return Boolean(proj && proj.projectType === 'chatbot');
  }

  function serializeProjectForDB(proj, statusOverride = null) {
    const status = statusOverride || proj.trainingStatus || 'idle';
    const isChatbot = isChatbotProject(proj);
    return {
      id: proj.id,
      name: proj.name,
      projectType: proj.projectType,
      inputCount: proj.inputCount,
      hiddenLayerCount: proj.hiddenLayerCount,
      hiddenCounts: proj.hiddenCounts.slice(),
      outputCount: proj.outputCount,
      precisionBits: proj.precisionBits,
      masterWeights: isChatbot || !proj.network ? null : proj.network.masterWeights,
      masterBiases: isChatbot || !proj.network ? null : proj.network.masterBiases,
      adamStep: isChatbot || !proj.network ? 0 : proj.network.adamStep || 0,
      chatbotState: isChatbot && proj.chatbotModel ? proj.chatbotModel.exportState() : null,
      chatbotSegments: isChatbot && Array.isArray(proj.chatbotSegments) ? proj.chatbotSegments : [],
      chatbotRawText: isChatbot ? String(proj.chatbotRawText || '') : '',
      chatbotSegmentMode: proj.chatbotSegmentMode || 'sentences',
      chatbotOrder: Number.isFinite(Number(proj.chatbotOrder)) && Number(proj.chatbotOrder) > 0 ? Number(proj.chatbotOrder) : 0,
      chatbotOrderMode: proj.chatbotOrderMode || 'unlimited',
      chatbotProgressive: proj.chatbotProgressive !== false,
      chatbotPenaltyRule: proj.chatbotPenaltyRule || 'standard',
      chatbotPasses: proj.chatbotPasses || 2,
      chatbotChatLog: isChatbot && Array.isArray(proj.chatbotChatLog) ? proj.chatbotChatLog.slice(-40) : [],
      chatbotLastStep: proj.chatbotLastStep || null,
      sessionPairs: proj.sessionPairs.slice(),
      learnedMemoryPairs: Array.isArray(proj.learnedMemoryPairs)
        ? proj.learnedMemoryPairs.slice(0, 240)
        : [],
      uploadedFileId: proj.uploadedFileId || null,
      uploadedFileName: proj.uploadedFileName || '',
      hasTrained: Boolean(proj.hasTrained),
      trainingStatus: status,
      trainingProgress: proj.trainingProgress ? { ...proj.trainingProgress } : null,
      validationSplit: proj.validationSplit,
      tolerance: proj.tolerance,
      autoTestAfterTraining: Boolean(proj.autoTestAfterTraining),
      validationReport: proj.validationReport
        ? {
            ...proj.validationReport,
            rows: proj.validationReport.rows.slice(0, VALIDATION_DISPLAY_LIMIT),
          }
        : null,
      inTestingArea: Boolean(proj.inTestingArea),
      inputValue: proj.inputValue || '',
      expectedOutputValue: proj.expectedOutputValue || '',
      lastResult: proj.lastResult || null,
      epochHistory: Array.isArray(proj.epochHistory) ? proj.epochHistory.slice(-60) : [],
      autoAdjustSummary: proj.autoAdjustSummary || null,
      orderTime: proj.orderTime || Date.now(),
      updatedAt: Date.now(),
    };
  }

  function persistProject(proj, _immediate = false) {
    if (!proj) return;
    // Everything executes cleanly in local memory; queue project for the 10-minute Google Drive batch update
    state.driveDeletedProjects.delete(proj.id);
    state.driveDirtyProjects.add(proj.id);
    renderDriveStorageDashboardUI();
  }

  function persistAppMeta() {
    state.driveDirtyMeta = true;
    renderDriveStorageDashboardUI();
  }

  function writeSyncCheckpointSnapshot(forcePaused = false, _useKeepalive = false) {
    const proj = getActiveProject();
    if (!proj) return;
    const nowMs = Date.now();
    if (!forcePaused && nowMs - state.lastSyncSaveTime < 1500) return;
    state.lastSyncSaveTime = nowMs;

    const isActivelyRunning = Boolean(
      state.anim && (state.anim.type === 'train' || state.anim.type === 'chatbot_train')
    );
    const status =
      forcePaused && isActivelyRunning
        ? 'paused'
        : isActivelyRunning
          ? 'paused'
          : proj.trainingStatus;

    let progress = proj.trainingProgress;
    if (state.anim && state.anim.type === 'train') {
      progress = {
        mode: state.anim.mode,
        qIdx: state.anim.qIdx,
        total: state.anim.queue.length,
        round: state.anim.workerRound || 0,
        totalRounds: state.anim.workerTotalRounds || 0,
        processedCount:
          state.anim.syncedCompleted !== undefined
            ? Math.min(state.anim.queue.length, state.anim.syncedCompleted)
            : state.anim.qIdx,
        mse: state.anim.latestMse ?? null,
      };
    } else if (state.anim && state.anim.type === 'chatbot_train') {
      progress = {
        mode: 'chatbot',
        passIdx: state.anim.passIdx || 0,
        totalPasses: state.anim.totalPasses || 1,
        segIdx: state.anim.unitIdx || 0,
        total: state.anim.units.length,
        processedCount: state.anim.syncedCompleted ?? state.anim.unitIdx ?? 0,
      };
    }

    const isChatbot = isChatbotProject(proj);
    state.localRecoverySnapshot = {
      projectId: proj.id,
      projectType: proj.projectType,
      trainingStatus: status,
      trainingProgress: progress,
      masterWeights: isChatbot || !proj.network ? null : proj.network.masterWeights,
      masterBiases: isChatbot || !proj.network ? null : proj.network.masterBiases,
      adamStep: isChatbot || !proj.network ? 0 : proj.network.adamStep || 0,
      chatbotState: isChatbot && proj.chatbotModel ? proj.chatbotModel.exportState() : null,
      hasTrained: proj.hasTrained,
      updatedAt: Date.now(),
    };
    state.driveDirtyProjects.add(proj.id);
    renderDriveStorageDashboardUI();
  }

  function getActiveProject() {
    return state.projects.find((p) => p.id === state.activeProjectId) || null;
  }

  function clampInt(val, min, max, fallback) {
    const parsed = parseInt(val, 10);
    if (Number.isNaN(parsed)) return fallback;
    return Math.min(max, Math.max(min, parsed));
  }

  function getLayerSizes(proj) {
    if (isChatbotProject(proj)) return [];
    return [
      proj.inputCount,
      ...proj.hiddenCounts.slice(0, proj.hiddenLayerCount),
      proj.outputCount,
    ];
  }

  function createProjectObject(name, options = {}) {
    const projectType = options.projectType || 'text';
    if (projectType === 'chatbot') {
      const orderMode = String(options.chatbotOrderMode ?? (options.chatbotOrder === 0 ? 'unlimited' : options.chatbotOrder) ?? 'unlimited');
      const plan = resolveNgramCyclePlan(
        orderMode,
        options.chatbotProgressive !== undefined ? options.chatbotProgressive : null
      );
      const chatbotOrder = plan.isUnlimited ? 0 : plan.maxOrder;
      const chatbotProgressive = plan.progressive;
      const chatbotPenaltyRule = options.chatbotPenaltyRule || 'standard';
      const chatbotModel =
        options.chatbotModel ||
        (options.chatbotState
          ? TokenChatbotModel.fromExport(options.chatbotState)
          : new TokenChatbotModel({
              orderMode: plan.modeKey,
              maxOrder: chatbotOrder,
              progressiveCycles: chatbotProgressive,
              penaltyRule: chatbotPenaltyRule,
            }));

      return {
        id: options.id || `proj-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
        name,
        projectType: 'chatbot',
        inputCount: 0,
        hiddenLayerCount: 0,
        hiddenCounts: [],
        outputCount: 0,
        network: null,
        chatbotModel,
        chatbotSegments: Array.isArray(options.chatbotSegments) ? options.chatbotSegments.slice() : [],
        chatbotRawText: options.chatbotRawText || '',
        chatbotSegmentMode: options.chatbotSegmentMode || 'sentences',
        chatbotOrder,
        chatbotOrderMode: plan.modeKey,
        chatbotProgressive,
        chatbotPenaltyRule,
        chatbotPasses: Number(options.chatbotPasses) || 2,
        chatbotChatLog: Array.isArray(options.chatbotChatLog) ? options.chatbotChatLog.slice() : [],
        chatbotLastStep: options.chatbotLastStep || null,
        uploadedSamples: [],
        encodedPairsCache: null,
        uploadedFileId: options.uploadedFileId || null,
        uploadedFileName: options.uploadedFileName || '',
        datasetStats: options.datasetStats || null,
        sessionPairs: [],
        hasTrained: Boolean(options.hasTrained),
        trainingStatus: options.trainingStatus || 'idle',
        trainingProgress: options.trainingProgress || null,
        precisionBits: 16,
        lastSizeDelta: null,
        validationSplit: 'all',
        tolerance: 'standard',
        autoTestAfterTraining: false,
        validationReport: null,
        inTestingArea: false,
        inputValue: options.inputValue || '',
        expectedOutputValue: options.expectedOutputValue || '',
        lastResult: options.lastResult || null,
        epochHistory: [],
        autoAdjustSummary: null,
        orderTime: options.orderTime || Date.now(),
      };
    }

    const spec = NETWORK_TYPE_SPECS[projectType] || NETWORK_TYPE_SPECS.text;

    const inputCount = options.inputCount ?? spec.inputCount;
    const hiddenLayerCount = options.hiddenLayerCount ?? spec.hiddenLayerCount;
    const hiddenCounts = Array.isArray(options.hiddenCounts)
      ? options.hiddenCounts.slice()
      : spec.hiddenCounts.slice();
    const outputCount = options.outputCount ?? spec.outputCount;

    const precisionBits = Number(options.precisionBits) || 16;
    const network =
      options.network ||
      new NeuralNetwork(
        [inputCount, ...hiddenCounts.slice(0, hiddenLayerCount), outputCount],
        precisionBits
      );
    if (options.network && typeof network.setPrecision === 'function') {
      network.setPrecision(precisionBits);
    }

    return {
      id: options.id || `proj-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
      name,
      projectType,
      inputCount,
      hiddenLayerCount,
      hiddenCounts,
      outputCount,
      network,
      uploadedSamples: options.uploadedSamples ? options.uploadedSamples.slice() : [],
      encodedPairsCache: null,
      uploadedFileId: options.uploadedFileId || null,
      uploadedFileName: options.uploadedFileName || '',
      datasetStats: options.datasetStats || null,
      sessionPairs: options.sessionPairs ? options.sessionPairs.map((p) => ({ ...p })) : [],
      learnedMemoryPairs: Array.isArray(options.learnedMemoryPairs)
        ? options.learnedMemoryPairs.map((p) => ({ ...p }))
        : [],
      hasTrained: Boolean(options.hasTrained),
      trainingStatus: options.trainingStatus || 'idle', // 'idle' | 'running' | 'paused' | 'completed'
      trainingProgress: options.trainingProgress || null,
      precisionBits,
      lastSizeDelta: null,
      validationSplit: options.validationSplit || 'all',
      tolerance: options.tolerance || 'standard',
      autoTestAfterTraining:
        options.autoTestAfterTraining !== undefined ? Boolean(options.autoTestAfterTraining) : true,
      validationReport: options.validationReport || null,
      inTestingArea: Boolean(options.inTestingArea),
      inputValue: options.inputValue || '',
      expectedOutputValue: options.expectedOutputValue || '',
      lastResult: options.lastResult || null,
      epochHistory: Array.isArray(options.epochHistory) ? options.epochHistory.slice() : [],
      autoAdjustSummary: options.autoAdjustSummary || null,
      orderTime: options.orderTime || Date.now(),
    };
  }

  function cloneNetwork(sourceNet) {
    const bits = sourceNet.precisionBits || 16;
    const cloned = new NeuralNetwork(sourceNet.layerSizes.slice(), bits);
    const srcMasterW = sourceNet.masterWeights || sourceNet.weights;
    const srcMasterB = sourceNet.masterBiases || sourceNet.biases;
    cloned.masterWeights = srcMasterW.map((mat) => mat.map((row) => row.slice()));
    cloned.masterBiases = srcMasterB.map((vec) => vec.slice());
    cloned.applyPrecision(bits);
    return cloned;
  }

  function applyWorkerNetworkState(proj, workerRes) {
    if (!proj || !proj.network || !workerRes) return;
    proj.network.masterWeights = workerRes.masterWeights;
    proj.network.masterBiases = workerRes.masterBiases;
    if (workerRes.adamState) {
      proj.network.importAdamState(workerRes.adamState);
    }
    proj.network.applyPrecision(proj.precisionBits);
    state.renderRevision += 1;
  }

  /** Selects up to maxRecent immediately preceding items plus maxStrided evenly spaced earlier items. */
  function selectBoundedReplay(queue, endIdx, maxRecent = 10, maxStrided = 10) {
    if (endIdx <= 0) return [];
    const recentStart = Math.max(0, endIdx - maxRecent);
    const replay = queue.slice(recentStart, endIdx);
    if (recentStart > 0 && maxStrided > 0) {
      const stride = Math.max(1, Math.floor(recentStart / maxStrided));
      for (let i = 0; i < recentStart && replay.length < maxRecent + maxStrided; i += stride) {
        replay.push(queue[i]);
      }
    }
    return replay;
  }

  /** Sums gradient tensors across worker compute_grad_shard results and returns total MSE + sample count. */
  function sumWorkerGradientShards(shardResults) {
    let sumW = null;
    let sumB = null;
    let totalMse = 0;
    let totalCount = 0;

    for (let s = 0; s < shardResults.length; s++) {
      const res = shardResults[s];
      if (!res || !res.count) continue;
      totalMse += res.totalMse || 0;
      totalCount += res.count;

      if (!sumW) {
        sumW = res.gradW.map((mat) => mat.map((row) => row.slice()));
        sumB = res.gradB.map((vec) => vec.slice());
      } else {
        for (let l = 0; l < sumW.length; l++) {
          for (let j = 0; j < sumW[l].length; j++) {
            sumB[l][j] += res.gradB[l][j];
            for (let i = 0; i < sumW[l][j].length; i++) {
              sumW[l][j][i] += res.gradW[l][j][i];
            }
          }
        }
      }
    }

    return { sumW, sumB, totalMse, totalCount };
  }

  function averageWorkerModels(shardResults) {
    const k = shardResults.length;
    if (k === 0) return null;
    if (k === 1) {
      return {
        masterWeights: shardResults[0].masterWeights,
        masterBiases: shardResults[0].masterBiases,
        avgMse: shardResults[0].avgMse || 0,
      };
    }

    const avgW = shardResults[0].masterWeights.map((mat) => mat.map((row) => row.slice()));
    const avgB = shardResults[0].masterBiases.map((vec) => vec.slice());
    let sumMse = shardResults[0].avgMse || 0;

    for (let s = 1; s < k; s++) {
      sumMse += shardResults[s].avgMse || 0;
      const wMats = shardResults[s].masterWeights;
      const bVecs = shardResults[s].masterBiases;
      for (let l = 0; l < avgW.length; l++) {
        for (let j = 0; j < avgW[l].length; j++) {
          avgB[l][j] += bVecs[l][j];
          for (let i = 0; i < avgW[l][j].length; i++) {
            avgW[l][j][i] += wMats[l][j][i];
          }
        }
      }
    }

    for (let l = 0; l < avgW.length; l++) {
      for (let j = 0; j < avgW[l].length; j++) {
        avgB[l][j] /= k;
        for (let i = 0; i < avgW[l][j].length; i++) {
          avgW[l][j][i] /= k;
        }
      }
    }

    return {
      masterWeights: avgW,
      masterBiases: avgB,
      avgMse: sumMse / k,
    };
  }

  // =========================================================================
  // Saved Uploaded JSON Files Library (Right Sidebar Top)
  // =========================================================================
  function renderSavedFilesLibrary() {
    const proj = getActiveProject();
    savedFilesCountEl.textContent = String(state.savedFiles.length);
    savedFilesListEl.innerHTML = '';

    if (state.savedFiles.length === 0) {
      const note = document.createElement('div');
      note.className = 'muted-note';
      note.textContent = 'No saved files yet — upload below to store';
      savedFilesListEl.appendChild(note);
      return;
    }

    for (const fileRec of state.savedFiles) {
      const row = document.createElement('div');
      const isAttached = Boolean(proj && proj.uploadedFileId === fileRec.id);
      row.className = `saved-file-row${isAttached ? ' active' : ''}`;

      const info = document.createElement('div');
      info.className = 'saved-file-info';

      const nameEl = document.createElement('div');
      nameEl.className = 'saved-file-name';
      nameEl.textContent = fileRec.name;
      nameEl.title = fileRec.name;

      const metaEl = document.createElement('div');
      metaEl.className = 'saved-file-meta';
      if (fileRec.kind === 'raw-text') {
        const segs = fileRec.segmentsMeta?.segmentCount ?? fileRec.segments?.length ?? 0;
        const wds = fileRec.segmentsMeta?.totalTokens ?? 0;
        metaEl.textContent = `${segs} segs · ${wds} tok · ${formatByteSize(fileRec.sizeBytes || 0)}`;
      } else {
        const qCount = fileRec.datasetStats?.totalQuestions ?? fileRec.samples?.length ?? 0;
        metaEl.textContent = `${qCount} Q · ${formatByteSize(fileRec.sizeBytes || 0)}`;
      }

      info.appendChild(nameEl);
      info.appendChild(metaEl);

      const actions = document.createElement('div');
      actions.className = 'saved-file-actions';

      const useBtn = document.createElement('button');
      useBtn.type = 'button';
      useBtn.className = 'use-file-btn';
      useBtn.textContent = isAttached ? 'Active' : 'Use';
      useBtn.disabled = Boolean(state.anim) || !proj;
      useBtn.addEventListener('click', () => {
        if (state.anim) return;
        attachSavedFileToActiveProject(fileRec);
      });

      const delBtn = document.createElement('button');
      delBtn.type = 'button';
      delBtn.className = 'project-delete-btn';
      delBtn.title = `Remove ${fileRec.name} from saved files`;
      delBtn.textContent = '×';
      delBtn.disabled = Boolean(state.anim);
      delBtn.addEventListener('click', () => {
        if (state.anim) return;
        state.driveDirtyFiles.delete(fileRec.id);
        state.driveDeletedFiles.add(fileRec.id);
        state.savedFiles = state.savedFiles.filter((f) => f.id !== fileRec.id);
        for (const p of state.projects) {
          if (p.uploadedFileId === fileRec.id) {
            p.uploadedFileId = null;
          }
        }
        renderSavedFilesLibrary();
        renderDriveStorageDashboardUI();
      });

      actions.appendChild(useBtn);
      actions.appendChild(delBtn);

      row.appendChild(info);
      row.appendChild(actions);
      savedFilesListEl.appendChild(row);
    }
  }

  async function attachSavedFileToActiveProject(fileRec) {
    const proj = getActiveProject();
    if (!proj || !fileRec) return;

    if (isChatbotProject(proj)) {
      let rawText = fileRec.rawContent || '';
      if (!rawText && Array.isArray(fileRec.samples) && fileRec.samples.length > 0) {
        rawText = fileRec.samples.map((s) => `${s.input} ${s.output}`).join('\n');
      }
      if (!rawText && Array.isArray(fileRec.segments)) {
        rawText = fileRec.segments.map((s) => s.text).join('\n');
      }
      if (!rawText.trim()) {
        if (cbFileStatusEl) cbFileStatusEl.textContent = 'File contains no readable text.';
        return;
      }
      const segRes = await computePool.runTask('chatbot_segment', {
        filename: fileRec.name,
        content: rawText,
        segmentMode: proj.chatbotSegmentMode || 'sentences',
      });
      proj.uploadedFileId = fileRec.id;
      proj.uploadedFileName = fileRec.name;
      proj.chatbotRawText = rawText;
      proj.chatbotSegments = segRes.segments;
      proj.trainingStatus = proj.hasTrained ? 'completed' : 'idle';
      proj.trainingProgress = null;
      syncUIFromProject(proj);
      persistProject(proj, true);
      return;
    }

    if (!fileRec.samples || fileRec.samples.length === 0) {
      if (fileRec.rawContent) {
        const parsed = await computePool.runTask('parse_file', {
          filename: fileRec.name,
          content: fileRec.rawContent,
        });
        if (parsed.samples && parsed.samples.length > 0) {
          fileRec.samples = parsed.samples;
          fileRec.datasetStats = parsed;
        }
      }
      if (!fileRec.samples || fileRec.samples.length === 0) {
        fileStatusEl.textContent = 'Raw text files belong to Token Chatbot projects.';
        return;
      }
    }

    sizeLimitAlert.hidden = true;
    proj.uploadedFileId = fileRec.id;
    proj.uploadedFileName = fileRec.name;
    proj.uploadedSamples = fileRec.samples.slice();
    proj.datasetStats = fileRec.datasetStats;
    proj.encodedPairsCache = null;
    proj.validationReport = null;
    proj.inTestingArea = false;
    proj.trainingStatus = proj.hasTrained ? 'completed' : 'idle';
    proj.trainingProgress = null;

    if (proj.uploadedSamples.length > 0) {
      proj.inputValue = proj.uploadedSamples[0].input;
      proj.expectedOutputValue = proj.uploadedSamples[0].output;
    }

    syncUIFromProject(proj);
    persistProject(proj, true);

    ensureEncodedPairsAsync(proj)
      .then(() => {
        if (getActiveProject()?.id === proj.id) {
          renderProjectSizePanel(proj);
        }
      })
      .catch((err) => {
        console.warn('Dataset pre-encoding warning:', err);
      });
    scrollSidebarDownToDataset();
  }

  function renderProjectsList() {
    projectsListEl.innerHTML = '';
    for (const proj of state.projects) {
      const row = document.createElement('div');
      row.className = `project-row${proj.id === state.activeProjectId ? ' active' : ''}`;

      const selectBtn = document.createElement('button');
      selectBtn.type = 'button';
      selectBtn.className = 'project-select-btn';

      const nameLine = document.createElement('div');
      nameLine.className = 'project-name-line';
      if (proj.trainingStatus === 'paused') {
        const dot = document.createElement('span');
        dot.className = 'paused-dot';
        dot.title = 'Paused — Ready to Resume';
        nameLine.appendChild(dot);
      } else if (proj.hasTrained) {
        const dot = document.createElement('span');
        dot.className = 'trained-dot';
        dot.title = 'Trained';
        nameLine.appendChild(dot);
      }
      const nameTxt = document.createElement('span');
      nameTxt.textContent = proj.name;
      nameLine.appendChild(nameTxt);

      const metaLine = document.createElement('div');
      metaLine.className = 'project-meta-line';
      if (isChatbotProject(proj)) {
        const segCount = proj.chatbotSegments?.length || 0;
        const statusSuffix = proj.trainingStatus === 'paused' ? ' · Paused' : '';
        metaLine.textContent = `Token Chatbot · ${proj.chatbotModel?.vocabCount || 0}w · ${segCount}s${statusSuffix}`;
      } else {
        const typeLabel = NETWORK_TYPE_SPECS[proj.projectType]?.label || 'Text / Q&A';
        const statusSuffix = proj.trainingStatus === 'paused' ? ' · Paused' : '';
        metaLine.textContent = `${typeLabel} · ${getLayerSizes(proj).join('-')}${statusSuffix}`;
      }

      selectBtn.appendChild(nameLine);
      selectBtn.appendChild(metaLine);
      selectBtn.addEventListener('click', () => {
        if (state.anim) return;
        switchProject(proj.id);
      });

      const delBtn = document.createElement('button');
      delBtn.type = 'button';
      delBtn.className = 'project-delete-btn';
      delBtn.title = `Delete ${proj.name}`;
      delBtn.setAttribute('aria-label', `Delete ${proj.name}`);
      delBtn.textContent = '×';
      delBtn.disabled = Boolean(state.anim);
      delBtn.addEventListener('click', (e) => {
        e.stopPropagation();
        if (state.anim) return;
        openDeleteConfirmModal(proj);
      });

      row.appendChild(selectBtn);
      row.appendChild(delBtn);
      projectsListEl.appendChild(row);
    }
  }

  let hiddenLayersDrawerOpen = false;

  function setHiddenLayersDrawerOpen(open) {
    hiddenLayersDrawerOpen = Boolean(open);
    if (hiddenLayersDrawer) {
      hiddenLayersDrawer.classList.toggle('is-open', hiddenLayersDrawerOpen);
      hiddenLayersDrawer.setAttribute('aria-hidden', String(!hiddenLayersDrawerOpen));
    }
    if (toggleHiddenLayersBtn) {
      toggleHiddenLayersBtn.setAttribute('aria-expanded', String(hiddenLayersDrawerOpen));
    }
    if (hiddenLayersChevron) {
      hiddenLayersChevron.textContent = hiddenLayersDrawerOpen ? '▴' : '▾';
    }
  }

  function updateHiddenLayersBadge(count) {
    const c = Math.max(0, Number(count) || 0);
    if (hiddenLayersBtnLabel) hiddenLayersBtnLabel.textContent = `Layers (${c})`;
    if (hiddenLayersDrawerCount) hiddenLayersDrawerCount.textContent = `${c} layer${c === 1 ? '' : 's'}`;
  }

  function renderHiddenLayerInputs(proj) {
    hiddenLayersInputsEl.innerHTML = '';
    if (!proj) {
      updateHiddenLayersBadge(0);
      setHiddenLayersDrawerOpen(false);
      return;
    }
    updateHiddenLayersBadge(proj.hiddenLayerCount);
    if (proj.hiddenLayerCount <= 0) {
      const emptyNote = document.createElement('span');
      emptyNote.className = 'muted-note';
      emptyNote.textContent = '0 hidden layers (Direct Input → Output). Click "+ Layer" to add one.';
      hiddenLayersInputsEl.appendChild(emptyNote);
      return;
    }
    for (let i = 0; i < proj.hiddenLayerCount; i++) {
      if (proj.hiddenCounts[i] === undefined) {
        proj.hiddenCounts[i] = 4;
      }
      const chip = document.createElement('label');
      chip.className = 'field-chip';

      const span = document.createElement('span');
      span.className = 'chip-label';
      const dot = document.createElement('span');
      dot.className = 'ring-dot ring-yellow';
      span.appendChild(dot);
      span.appendChild(document.createTextNode(`H${i + 1}`));

      const input = document.createElement('input');
      input.type = 'number';
      input.min = '1';
      input.max = '4096';
      input.value = String(proj.hiddenCounts[i]);
      input.setAttribute('aria-label', `Hidden layer ${i + 1} neurons`);

      input.addEventListener('input', () => {
        if (state.anim) return;
        const active = getActiveProject();
        if (!active) return;
        const prevVal = active.hiddenCounts[i];
        const nextVal = clampInt(input.value, 1, 4096, prevVal);
        active.hiddenCounts[i] = nextVal;
        rebuildActiveNetwork();
      });

      input.addEventListener('blur', () => {
        const active = getActiveProject();
        if (active) input.value = String(active.hiddenCounts[i]);
      });

      chip.appendChild(span);
      chip.appendChild(input);
      hiddenLayersInputsEl.appendChild(chip);
    }
  }

  function validateArchitectureWithinCap(proj, proposedSizes, proposedBits) {
    if (sizeLimitAlert) sizeLimitAlert.hidden = true;
    return true;
  }

  function applyRollingTrackOffset(localIdx) {
    if (localIdx <= 0) {
      datasetRollingTrackEl.style.transform = 'translateY(0px)';
      return;
    }
    const cards = datasetRollingTrackEl.children;
    if (localIdx < cards.length) {
      const targetTop = cards[localIdx].offsetTop;
      datasetRollingTrackEl.style.transform = `translateY(-${targetTop}px)`;
    }
  }

  function renderDatasetSummary(proj, options = {}) {
    const {
      activeTrainIdx = -1,
      pausedIdx = -1,
      doneTrainIndices = null,
      doneTrainBefore = -1,
      activeTestIdx = -1,
      doneTestIndices = null,
      doneTestBefore = -1,
      rolling = false,
      rollingFocusIdx = -1,
      forceRebuild = false,
    } = options;

    if (!proj || !proj.datasetStats || proj.uploadedSamples.length === 0) {
      datasetSummaryEl.hidden = true;
      validationOptionsPanel.hidden = true;
      datasetRollingTrackEl.innerHTML = '';
      datasetItemsListEl.classList.remove('is-rolling');
      datasetRollingTrackEl.style.transform = 'translateY(0px)';
      state.renderedWindow = null;
      return;
    }

    const total = proj.uploadedSamples.length;
    const stats = proj.datasetStats;
    datasetSummaryEl.hidden = false;
    validationOptionsPanel.hidden = false;
    countQuestionsEl.textContent = String(stats.totalQuestions);
    countInputsEl.textContent = String(stats.totalInputs);
    countOutputsEl.textContent = String(stats.totalOutputs);
    tokensTotalNoteEl.textContent = `Tokens separated: ${stats.totalInputTokens} input · ${stats.totalOutputTokens} output`;

    datasetItemsListEl.classList.toggle('is-rolling', rolling);

    const { trainPairs } = splitDatasetForValidation(
      proj.uploadedSamples,
      proj.validationSplit
    );
    const splitBoundary =
      proj.validationSplit === 'split-80-20' && total >= 2 ? trainPairs.length : total;

    const focusIdx = rollingFocusIdx >= 0 ? rollingFocusIdx : pausedIdx >= 0 ? pausedIdx : 0;
    const curWin = state.renderedWindow;
    const needNewWindow =
      forceRebuild ||
      !curWin ||
      curWin.projId !== proj.id ||
      curWin.splitMode !== proj.validationSplit ||
      curWin.total !== total ||
      focusIdx < curWin.winStart ||
      focusIdx >= curWin.winEnd - 3;

    let winStart;
    let winEnd;
    if (needNewWindow) {
      winStart = rolling || pausedIdx >= 0 ? Math.max(0, focusIdx - 1) : 0;
      winEnd = Math.min(total, winStart + DATASET_WINDOW_SIZE);
      state.renderedWindow = {
        projId: proj.id,
        splitMode: proj.validationSplit,
        total,
        winStart,
        winEnd,
      };
      datasetRollingTrackEl.innerHTML = '';

      for (let idx = winStart; idx < winEnd; idx++) {
        const item = proj.uploadedSamples[idx];
        const card = document.createElement('div');
        card.className = 'dataset-item';
        card.dataset.idx = String(idx);

        const head = document.createElement('div');
        head.className = 'dataset-item-head';
        const titleSpan = document.createElement('span');
        const isValSplitItem = proj.validationSplit === 'split-80-20' && idx >= splitBoundary;
        const roleTag = isValSplitItem
          ? ' [Val]'
          : proj.validationSplit === 'split-80-20'
            ? ' [Train]'
            : '';
        titleSpan.textContent = `Question #${idx + 1}${roleTag}`;

        const stateSpan = document.createElement('span');
        stateSpan.className = 'dataset-item-state';
        head.appendChild(titleSpan);
        head.appendChild(stateSpan);

        const inLine = document.createElement('div');
        inLine.className = 'dataset-item-line';
        const inTag = document.createElement('span');
        inTag.className = 'tag-in';
        inTag.textContent = 'In:';
        const inTxt = document.createElement('span');
        inTxt.textContent = item.input;
        inLine.appendChild(inTag);
        inLine.appendChild(inTxt);

        const inTok = document.createElement('div');
        inTok.className = 'dataset-tokens';
        inTok.textContent = `In tokens (${item.inputTokens.length}): [${item.inputTokens.join(', ')}]`;

        const outLine = document.createElement('div');
        outLine.className = 'dataset-item-line';
        const outTag = document.createElement('span');
        outTag.className = 'tag-out';
        outTag.textContent = 'Out:';
        const outTxt = document.createElement('span');
        outTxt.textContent = item.output;
        outLine.appendChild(outTag);
        outLine.appendChild(outTxt);

        const outTok = document.createElement('div');
        outTok.className = 'dataset-tokens';
        outTok.textContent = `Out tokens (${item.outputTokens.length}): [${item.outputTokens.join(', ')}]`;

        card.appendChild(head);
        card.appendChild(inLine);
        card.appendChild(inTok);
        card.appendChild(outLine);
        card.appendChild(outTok);
        datasetRollingTrackEl.appendChild(card);
      }
    } else {
      winStart = curWin.winStart;
      winEnd = curWin.winEnd;
    }

    const cards = datasetRollingTrackEl.children;
    for (let c = 0; c < cards.length; c++) {
      const card = cards[c];
      const idx = winStart + c;
      const isTested =
        (doneTestIndices && doneTestIndices.has(idx)) || (doneTestBefore >= 0 && idx < doneTestBefore);
      const isTrained =
        (doneTrainIndices && doneTrainIndices.has(idx)) ||
        (doneTrainBefore >= 0 && idx < doneTrainBefore);

      let cls = 'dataset-item';
      let label = 'Queued';
      if (activeTestIdx === idx) {
        cls += ' is-testing';
        label = 'Testing...';
      } else if (activeTrainIdx === idx) {
        cls += ' is-active';
        label = 'Training...';
      } else if (pausedIdx === idx) {
        cls += ' is-active';
        label = 'Paused Here';
      } else if (isTested) {
        cls += ' is-done';
        label = 'Tested';
      } else if (isTrained) {
        cls += ' is-done';
        label = 'Trained';
      }

      card.className = cls;
      const stateEl = card.querySelector('.dataset-item-state');
      if (stateEl && stateEl.textContent !== label) {
        stateEl.textContent = label;
      }
    }

    if (rolling && rollingFocusIdx >= 0) {
      const localIdx = Math.max(0, rollingFocusIdx - winStart);
      if (needNewWindow && localIdx > 0) {
        datasetRollingTrackEl.style.transition = 'none';
        applyRollingTrackOffset(localIdx - 1);
        void datasetRollingTrackEl.offsetHeight;
        datasetRollingTrackEl.style.transition = '';
      }
      requestAnimationFrame(() => applyRollingTrackOffset(localIdx));
    } else if (!rolling) {
      datasetRollingTrackEl.style.transform = 'translateY(0px)';
    }
  }

  function renderValidationReport(proj) {
    const report = proj?.validationReport;
    if (!report || !report.rows || report.rows.length === 0) {
      validationResultsBox.hidden = true;
      validationScoreBadge.hidden = true;
      validationResultsList.innerHTML = '';
      testingAreaEl.classList.toggle('is-highlighted', Boolean(proj?.inTestingArea));
      return;
    }

    testingAreaEl.classList.toggle('is-highlighted', Boolean(proj.inTestingArea));
    validationResultsBox.hidden = false;
    validationScoreBadge.hidden = false;

    const pct = Math.round((report.passed / report.total) * 100);
    const allGood = report.passed === report.total;
    validationScoreBadge.className = `status-badge ${allGood ? 'correct' : 'incorrect'}`;
    validationScoreBadge.textContent = `${report.passed} / ${report.total} (${pct}%)`;

    const shownNote =
      report.rows.length > VALIDATION_DISPLAY_LIMIT
        ? ` · Showing ${VALIDATION_DISPLAY_LIMIT} of ${report.rows.length}`
        : '';
    validationSummaryNote.textContent = `Mode: ${report.modeLabel} · Tolerance: ${report.tolerance} · Avg RMSE: ${report.avgRmse}${shownNote}`;

    const displayRows =
      report.rows.length <= VALIDATION_DISPLAY_LIMIT
        ? report.rows
        : [
            ...report.rows.filter((r) => !r.isCorrect).slice(0, 30),
            ...report.rows.filter((r) => r.isCorrect).slice(0, 30),
          ].slice(0, VALIDATION_DISPLAY_LIMIT);

    validationResultsList.innerHTML = '';
    for (const r of displayRows) {
      const row = document.createElement('div');
      row.className = 'val-result-row';

      const top = document.createElement('div');
      top.className = 'val-result-top';

      const inEl = document.createElement('span');
      inEl.className = 'val-result-in';
      inEl.textContent = r.inputRaw;

      const badge = document.createElement('span');
      badge.className = `status-badge ${r.isCorrect ? 'correct' : 'incorrect'}`;
      badge.textContent = r.isCorrect ? 'Correct' : 'Not Correct';

      top.appendChild(inEl);
      top.appendChild(badge);

      const detail = document.createElement('div');
      detail.className = 'val-result-detail';
      detail.textContent = `Pred: ${r.predictedLabel} | Exp: ${r.expectedRaw} | RMSE: ${r.rmse ?? '-'}`;

      row.style.cursor = 'pointer';
      row.title = 'Click to view model output in sidebar chart';
      row.addEventListener('click', () => {
        inputField.value = r.inputRaw;
        expectedOutputField.value = r.expectedRaw;
        updateNumbersPreview();
        state.chartTab = 'output';
        const expectedVec = roundVec(
          encodeTextToVector(r.expectedRaw, proj.outputCount, { isTarget: true }).vector,
          3
        );
        showPredictionResult({
          modeLabel: 'Sample Output',
          predictedLabel: r.predictedLabel,
          rawVector: r.rawVector,
          expectedVector: expectedVec,
          inputRaw: r.inputRaw,
          expectedRaw: r.expectedRaw,
          hasExpected: true,
          isCorrect: r.isCorrect,
          note: `Expected: "${r.expectedRaw}" · RMSE: ${r.rmse ?? '-'}`,
        });
      });

      row.appendChild(top);
      row.appendChild(detail);
      validationResultsList.appendChild(row);
    }
  }

  /** Appends an evaluated training snapshot (accuracy, MSE, |W|) to the project's chart history. */
  function recordEpochHistoryPoint(proj, evalPairs, vocab, epochOverride = null) {
    if (!proj || !proj.network || !Array.isArray(evalPairs) || evalPairs.length === 0) return null;
    const wm = computeWeightMetrics(proj.network);
    const ev = evaluateNetworkDataset(
      proj.network,
      evalPairs,
      vocab && vocab.length > 0 ? vocab : evalPairs,
      proj.outputCount,
      proj.tolerance
    );
    if (!Array.isArray(proj.epochHistory)) proj.epochHistory = [];
    const nextEp =
      epochOverride !== null
        ? epochOverride
        : proj.epochHistory.length > 0
          ? proj.epochHistory[proj.epochHistory.length - 1].epoch + 1
          : 1;
    const entry = {
      epoch: nextEp,
      accuracyPct: ev.accuracyPct,
      mse: ev.mse,
      avgWeightMag: wm.meanAbsWeight,
      archLabel: proj.network.layerSizes.join('-'),
    };
    proj.epochHistory.push(entry);
    if (proj.epochHistory.length > 60) {
      proj.epochHistory = proj.epochHistory.slice(-60);
    }
    return entry;
  }

  /** Updates the training-section persistence badge showing whether model weights are saved. */
  function updateWeightsPersistenceUI(proj) {
    if (nnWeightsStatusNote) {
      if (proj && !isChatbotProject(proj) && proj.hasTrained) {
        nnWeightsStatusNote.className = 'weights-status-note saved';
        const memLen = proj.learnedMemoryPairs?.length || 0;
        nnWeightsStatusNote.textContent =
          memLen > 0
            ? `Saved Weights (${memLen} learned) · New files train on same weights`
            : 'Saved Weights Active · Retrains keep these weights';
      } else {
        nnWeightsStatusNote.className = 'weights-status-note';
        nnWeightsStatusNote.textContent = 'Fresh weights · Not trained yet';
      }
    }

    if (cbWeightsStatusNote) {
      const m = proj && isChatbotProject(proj) ? proj.chatbotModel : null;
      const hasSaved = Boolean(
        m && (proj.hasTrained || m.totalChecks > 0 || m.getTransitionCount() > 0)
      );
      if (hasSaved) {
        cbWeightsStatusNote.className = 'weights-status-note saved';
        cbWeightsStatusNote.textContent = `Saved Token Weights (${m.vocabCount}w · ${m.getTransitionCount()} links) · Trains cumulatively`;
      } else {
        cbWeightsStatusNote.className = 'weights-status-note';
        cbWeightsStatusNote.textContent = 'Fresh token model · Untrained';
      }
    }
  }

  /** Stores up to 240 deduplicated representative Q&A pairs across prior trainings so new files preserve older memory. */
  function mergeLearnedMemoryPairs(proj, newlyTrainedPairs) {
    if (!proj || !Array.isArray(newlyTrainedPairs) || newlyTrainedPairs.length === 0) return;
    if (!Array.isArray(proj.learnedMemoryPairs)) proj.learnedMemoryPairs = [];
    const maxCap = 240;
    const sampleCap = 80;
    const stride =
      newlyTrainedPairs.length > sampleCap
        ? Math.max(1, Math.floor(newlyTrainedPairs.length / sampleCap))
        : 1;

    const byKey = new Map();
    for (const old of proj.learnedMemoryPairs) {
      if (old?.inputRaw && old?.outputRaw) {
        byKey.set(old.inputRaw.trim().toLowerCase(), {
          inputRaw: old.inputRaw.trim(),
          outputRaw: old.outputRaw.trim(),
        });
      }
    }
    for (let i = 0; i < newlyTrainedPairs.length; i += stride) {
      const p = newlyTrainedPairs[i];
      if (!p?.inputRaw || !p?.outputRaw) continue;
      byKey.set(p.inputRaw.trim().toLowerCase(), {
        inputRaw: p.inputRaw.trim(),
        outputRaw: p.outputRaw.trim(),
      });
    }
    const merged = Array.from(byKey.values());
    proj.learnedMemoryPairs =
      merged.length > maxCap ? merged.slice(merged.length - maxCap) : merged;
  }

  /** Encodes up to maxItems previously learned pairs for cross-file replay & decoding vocabulary. */
  function encodeLearnedMemoryPairs(proj, excludeKeys = null, maxItems = 40) {
    if (!proj || !Array.isArray(proj.learnedMemoryPairs) || proj.learnedMemoryPairs.length === 0) {
      return [];
    }
    const filtered = proj.learnedMemoryPairs.filter(
      (p) => !excludeKeys || !excludeKeys.has(`${p.inputRaw.toLowerCase()}==>${p.outputRaw.toLowerCase()}`)
    );
    if (filtered.length === 0) return [];
    const stride =
      filtered.length > maxItems ? Math.max(1, Math.floor(filtered.length / maxItems)) : 1;
    const encoded = [];
    for (let i = 0; i < filtered.length && encoded.length < maxItems; i += stride) {
      const p = filtered[i];
      encoded.push({
        origIdx: -1,
        inputRaw: p.inputRaw,
        outputRaw: p.outputRaw,
        inputVec: encodeTextToVector(p.inputRaw, proj.inputCount, { isTarget: false }).vector,
        targetVec: encodeTextToVector(p.outputRaw, proj.outputCount, { isTarget: true }).vector,
      });
    }
    return encoded;
  }

  /** Updates the left CPU/Segment Dashboard badge and telemetry note. */
  function updateSegmentDashboardUI(proj, liveInfo = null) {
    if (!autoAdjustSegmentBtn || !segmentHealthBadge || !segmentAdjustNote) return;

    if (!proj || !proj.network) {
      autoAdjustSegmentBtn.classList.remove('running');
      segmentHealthBadge.hidden = true;
      segmentAdjustNote.textContent = 'Create or select a project first';
      return;
    }

    if (liveInfo) {
      autoAdjustSegmentBtn.classList.add('running');
      segmentHealthBadge.hidden = false;
      segmentHealthBadge.className = `segment-badge ${liveInfo.accuracyPct >= 85 ? 'good' : ''}`;
      segmentHealthBadge.textContent = `${liveInfo.accuracyPct}% Acc`;
      segmentAdjustNote.textContent = `Epoch ${liveInfo.epoch}/${liveInfo.totalEpochs} · Seg [${liveInfo.archLabel}] · MSE ${liveInfo.mse.toFixed(4)} · |W| ${liveInfo.avgWeightMag.toFixed(2)}`;
      return;
    }

    autoAdjustSegmentBtn.classList.remove('running');
    const summary = proj.autoAdjustSummary;
    const wm = computeWeightMetrics(proj.network);
    const archLabel = proj.network.layerSizes.join('-');

    if (summary) {
      segmentHealthBadge.hidden = false;
      segmentHealthBadge.className = `segment-badge ${summary.accuracyPct >= 85 ? 'good' : ''}`;
      segmentHealthBadge.textContent = `${summary.accuracyPct}% · [${archLabel}]`;
      segmentAdjustNote.textContent = `${summary.reason} (|W| ${wm.meanAbsWeight.toFixed(2)}, ${summary.epochsRun} ep)`;
    } else if (proj.validationReport && proj.validationReport.total > 0) {
      const pct = Math.round((proj.validationReport.passed / proj.validationReport.total) * 100);
      segmentHealthBadge.hidden = false;
      segmentHealthBadge.className = `segment-badge ${pct >= 85 ? 'good' : ''}`;
      segmentHealthBadge.textContent = `${pct}% · [${archLabel}]`;
      segmentAdjustNote.textContent = `Avg |W|: ${wm.meanAbsWeight.toFixed(2)} · Click Auto-Adjust to tune segment`;
    } else {
      segmentHealthBadge.hidden = false;
      segmentHealthBadge.className = 'segment-badge';
      segmentHealthBadge.textContent = `[${archLabel}]`;
      segmentAdjustNote.textContent = `Avg |W|: ${wm.meanAbsWeight.toFixed(2)} · Ready to auto-adjust & train`;
    }
  }

  /** Safely populates the sidebar chart footer legend using DOM text nodes instead of HTML interpolation. */
  function setChartLegend(items) {
    chartFooterLegend.innerHTML = '';
    for (const item of items) {
      const span = document.createElement('span');
      const dot = document.createElement('span');
      dot.className = 'legend-dot';
      dot.style.background = item.color;
      span.appendChild(dot);
      span.appendChild(document.createTextNode(item.label));
      chartFooterLegend.appendChild(span);
    }
  }

  /** Renders the compact sidebar Output Bars or Per-Epoch Training chart canvas. */
  function renderSidebarOutputChart(proj) {
    if (!outputChartPanel || !sidebarOutputChart || !chartFooterLegend) return;

    const hasEpochs = Boolean(proj && proj.epochHistory && proj.epochHistory.length > 0);
    const isActiveTrainOrAdjust = Boolean(
      state.anim && (state.anim.type === 'auto_adjust' || state.anim.type === 'train')
    );
    const shouldShow = Boolean(
      proj &&
        proj.network &&
        (proj.hasTrained || proj.lastResult || hasEpochs || isActiveTrainOrAdjust)
    );

    if (!shouldShow) {
      outputChartPanel.hidden = true;
      return;
    }

    outputChartPanel.hidden = false;
    chartTabOutput.classList.toggle('active', state.chartTab === 'output');
    chartTabEpochs.classList.toggle('active', state.chartTab === 'epochs');
    chartTabOutput.setAttribute('aria-selected', state.chartTab === 'output' ? 'true' : 'false');
    chartTabEpochs.setAttribute('aria-selected', state.chartTab === 'epochs' ? 'true' : 'false');

    const dpr = computeEffectiveDpr(window.devicePixelRatio);
    const cssW = Math.max(220, Math.round(sidebarOutputChart.clientWidth || 262));
    const cssH = 148;
    if (
      sidebarOutputChart.width !== Math.round(cssW * dpr) ||
      sidebarOutputChart.height !== Math.round(cssH * dpr)
    ) {
      sidebarOutputChart.width = Math.round(cssW * dpr);
      sidebarOutputChart.height = Math.round(cssH * dpr);
    }

    const cctx = sidebarOutputChart.getContext('2d');
    cctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    cctx.clearRect(0, 0, cssW, cssH);
    cctx.fillStyle = '#060608';
    cctx.fillRect(0, 0, cssW, cssH);

    const padL = 28;
    const padR = 10;
    const padT = 16;
    const padB = 22;
    const plotW = Math.max(40, cssW - padL - padR);
    const plotH = Math.max(40, cssH - padT - padB);

    // Subtle horizontal guide lines
    cctx.strokeStyle = 'rgba(255, 255, 255, 0.08)';
    cctx.lineWidth = 1;
    cctx.font = '9px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace';
    cctx.fillStyle = 'rgba(255, 255, 255, 0.42)';
    cctx.textAlign = 'right';
    cctx.textBaseline = 'middle';

    if (state.chartTab === 'epochs') {
      const history = proj.epochHistory || [];
      for (const tick of [0, 0.5, 1]) {
        const gy = padT + plotH * (1 - tick);
        cctx.beginPath();
        cctx.moveTo(padL, gy);
        cctx.lineTo(padL + plotW, gy);
        cctx.stroke();
        cctx.fillText(`${Math.round(tick * 100)}%`, padL - 4, gy);
      }

      if (history.length === 0) {
        cctx.fillStyle = 'rgba(255, 255, 255, 0.55)';
        cctx.textAlign = 'center';
        cctx.fillText('Run Start or Auto-Adjust to trace epochs', padL + plotW / 2, padT + plotH / 2);
        chartMetaBadge.textContent = 'No Epochs';
        chartFooterLegend.textContent = 'Epoch accuracy, MSE & weight magnitude appear here';
        return;
      }

      const maxMse = Math.max(0.05, ...history.map((h) => h.mse || 0));
      const maxWeight = Math.max(1.5, ...history.map((h) => h.avgWeightMag || 0));
      const n = history.length;

      const xAt = (idx) => (n === 1 ? padL + plotW / 2 : padL + (plotW * idx) / (n - 1));
      const drawSeries = (getter, color, lineWidth = 1.8, fillArea = false) => {
        cctx.save();
        cctx.beginPath();
        for (let i = 0; i < n; i++) {
          const val = Math.max(0, Math.min(1, getter(history[i])));
          const px = xAt(i);
          const py = padT + plotH * (1 - val);
          if (i === 0) cctx.moveTo(px, py);
          else cctx.lineTo(px, py);
        }
        cctx.strokeStyle = color;
        cctx.lineWidth = lineWidth;
        cctx.stroke();

        if (fillArea && n > 1) {
          cctx.lineTo(xAt(n - 1), padT + plotH);
          cctx.lineTo(xAt(0), padT + plotH);
          cctx.closePath();
          cctx.fillStyle = 'rgba(48, 209, 88, 0.10)';
          cctx.fill();
        }
        const lastVal = Math.max(0, Math.min(1, getter(history[n - 1])));
        cctx.beginPath();
        cctx.arc(xAt(n - 1), padT + plotH * (1 - lastVal), 3, 0, Math.PI * 2);
        cctx.fillStyle = color;
        cctx.fill();
        cctx.restore();
      };

      drawSeries((h) => (h.mse || 0) / maxMse, '#0a84ff', 1.6, false);
      drawSeries((h) => (h.avgWeightMag || 0) / maxWeight, '#ffd60a', 1.5, false);
      drawSeries((h) => (h.accuracyPct || 0) / 100, '#30d158', 2.0, true);

      cctx.fillStyle = 'rgba(255, 255, 255, 0.5)';
      cctx.textAlign = 'left';
      cctx.textBaseline = 'top';
      cctx.fillText(`Ep ${history[0].epoch}`, padL, padT + plotH + 6);
      cctx.textAlign = 'right';
      const last = history[n - 1];
      cctx.fillText(`Ep ${last.epoch}`, padL + plotW, padT + plotH + 6);

      chartMetaBadge.textContent = `Ep ${last.epoch} · ${last.accuracyPct}%`;
      setChartLegend([
        { color: '#30d158', label: `Acc ${last.accuracyPct}%` },
        { color: '#0a84ff', label: `MSE ${(last.mse || 0).toFixed(4)}` },
        { color: '#ffd60a', label: `|W| ${(last.avgWeightMag || 0).toFixed(2)}` },
      ]);
      return;
    }

    // Model Output Tab (Active Model Neuron Output Bars vs Expected Target)
    for (const tick of [0, 0.5, 1]) {
      const gy = padT + plotH * (1 - tick);
      cctx.beginPath();
      cctx.moveTo(padL, gy);
      cctx.lineTo(padL + plotW, gy);
      cctx.stroke();
      cctx.fillText(tick.toFixed(1), padL - 4, gy);
    }

    let vec = proj.lastResult?.rawVector;
    if (!Array.isArray(vec) || vec.length !== proj.outputCount) {
      const curIn = inputField.value.trim();
      const iv = encodeTextToVector(curIn || 'hi', proj.inputCount, { isTarget: false }).vector;
      vec = roundVec(proj.network.forward(iv).output, 3);
    }

    let expectedVec = proj.lastResult?.expectedVector;
    if (!Array.isArray(expectedVec) || expectedVec.length !== proj.outputCount) {
      const expTxt = expectedOutputField.value.trim();
      if (expTxt) {
        expectedVec = roundVec(
          encodeTextToVector(expTxt, proj.outputCount, { isTarget: true }).vector,
          3
        );
      } else {
        expectedVec = null;
      }
    }

    const k = Math.max(1, vec.length);
    const slotW = plotW / k;
    const barW = Math.max(3, Math.min(34, slotW * 0.62));

    for (let i = 0; i < k; i++) {
      const val = Math.max(0, Math.min(1, Number(vec[i]) || 0));
      const barH = Math.max(2, val * plotH);
      const bx = padL + i * slotW + (slotW - barW) / 2;
      const by = padT + plotH - barH;

      const grad = cctx.createLinearGradient(0, by, 0, padT + plotH);
      grad.addColorStop(0, 'rgba(10, 132, 255, 0.92)');
      grad.addColorStop(1, 'rgba(10, 132, 255, 0.28)');
      cctx.fillStyle = grad;
      cctx.fillRect(bx, by, barW, barH);

      cctx.fillStyle = '#5ac8fa';
      cctx.fillRect(bx, by, barW, Math.min(2, barH));

      if (expectedVec) {
        const tv = Math.max(0, Math.min(1, Number(expectedVec[i]) || 0));
        const ty = padT + plotH * (1 - tv);
        cctx.strokeStyle = '#30d158';
        cctx.lineWidth = 2;
        cctx.beginPath();
        cctx.moveTo(bx - 2, ty);
        cctx.lineTo(bx + barW + 2, ty);
        cctx.stroke();
      }

      if (k <= 10) {
        cctx.fillStyle = 'rgba(255, 255, 255, 0.85)';
        cctx.textAlign = 'center';
        cctx.textBaseline = 'bottom';
        cctx.fillText(val.toFixed(2), bx + barW / 2, Math.max(padT + 9, by - 2));

        cctx.fillStyle = 'rgba(255, 255, 255, 0.55)';
        cctx.textBaseline = 'top';
        cctx.fillText(`O${i + 1}`, bx + barW / 2, padT + plotH + 5);
      }
    }

    if (k > 10) {
      cctx.fillStyle = 'rgba(255, 255, 255, 0.52)';
      cctx.textAlign = 'left';
      cctx.textBaseline = 'top';
      cctx.fillText('O1', padL, padT + plotH + 5);
      cctx.textAlign = 'right';
      cctx.fillText(`O${k}`, padL + plotW, padT + plotH + 5);
    }

    if (proj.validationReport && proj.validationReport.total > 0) {
      const vp = Math.round((proj.validationReport.passed / proj.validationReport.total) * 100);
      chartMetaBadge.textContent = `${vp}% Acc · ${k} Out`;
    } else {
      chartMetaBadge.textContent = `${k} Output${k > 1 ? 's' : ''}`;
    }

    const predLabel = proj.lastResult?.predictedLabel || 'Model Ready';
    const items = [{ color: '#0a84ff', label: `Model: ${predLabel}` }];
    if (expectedVec) {
      items.push({ color: '#30d158', label: 'Expected Target' });
    }
    setChartLegend(items);
  }

  function scrollSidebarDownToDataset() {
    requestAnimationFrame(() => {
      const targetTop = Math.max(0, datasetSummaryEl.offsetTop - 12);
      sidebarInnerEl.scrollTo({ top: targetTop, behavior: 'smooth' });
    });
  }

  function scrollToTestingArea() {
    setRightTab('results');
    requestAnimationFrame(() => {
      testingAreaEl.scrollIntoView({ behavior: 'smooth', block: 'start' });
    });
  }

  function getProjectExportMeta(proj) {
    let pairs = [];
    if (proj.encodedPairsCache && proj.encodedPairsCache.pairs) {
      pairs = proj.encodedPairsCache.pairs;
    } else if (proj.uploadedSamples.length > 0) {
      pairs = proj.uploadedSamples;
    } else {
      pairs = gatherManualAndSessionPairs(proj);
    }
    return {
      projectName: proj.name,
      projectType: proj.projectType,
      bits: proj.precisionBits || 16,
      trainedPairs: pairs,
    };
  }

  function renderProjectSizePanel(proj) {
    if (!proj || !proj.network || isChatbotProject(proj)) {
      projectSizePanel.hidden = true;
      if (proj && isChatbotProject(proj)) {
        updateDownloadButton(proj);
      }
      return;
    }

    projectSizePanel.hidden = false;
    const stats = computeNetworkStorageStats(
      proj.network,
      proj.precisionBits,
      getProjectExportMeta(proj)
    );
    const delta = proj.lastSizeDelta;

    const fmtSigned = (n) => (n > 0 ? `+${n}` : `${n}`);
    const fmtSignedBytes = (b) => {
      if (b === 0) return '0 B';
      return `${b > 0 ? '+' : '-'}${formatByteSize(Math.abs(b))}`;
    };

    sizeNeuronsVal.textContent =
      delta && delta.dNeurons ? `${stats.neurons} (${fmtSigned(delta.dNeurons)})` : String(stats.neurons);
    sizeBiasesVal.textContent =
      delta && delta.dBiases ? `${stats.biases} (${fmtSigned(delta.dBiases)})` : String(stats.biases);
    sizeWeightsVal.textContent =
      delta && delta.dWeights ? `${stats.weights} (${fmtSigned(delta.dWeights)})` : String(stats.weights);

    precisionBitsSelect.value = String(stats.bits);
    if (sizeTotalParamsVal) {
      sizeTotalParamsVal.textContent = `${stats.totalParams.toLocaleString()} params (${stats.bits}-bit)`;
    }
    sizeRawVal.textContent = `${formatMegabytes(stats.rawBytes)} (${formatByteSize(stats.rawBytes)})`;
    sizeDownloadVal.textContent = `${formatMegabytes(stats.downloadBytes)} (${formatByteSize(stats.downloadBytes)})`;

    const samplePairs = proj.uploadedSamples?.length || proj.sessionPairs?.length || 0;
    const tokenTotal = proj.datasetStats?.totalTokens ?? 0;
    const nnCtxText =
      proj.projectType === 'image-compress'
        ? `Bottleneck ${proj.network.layerSizes.join('-')} · ${samplePairs} img`
        : proj.projectType === 'image'
          ? `Grid ${proj.inputCount}→${proj.outputCount} · ${samplePairs} img`
          : `${proj.inputCount} In → ${proj.outputCount} Out · ${tokenTotal} tok`;
    if (nnContextWindowVal) nnContextWindowVal.textContent = nnCtxText;

    // Unlimited MB Progress Gauge (No 20 MB Cap)
    sizeCapText.textContent = `${formatMegabytes(stats.downloadBytes)} / Unlimited MB`;
    const pct = stats.downloadBytes > 0 ? Math.max(2, stats.usagePercent) : 0;
    sizeCapBar.style.width = `${pct.toFixed(2)}%`;
    sizeCapBar.className = 'progress-fill';

    if (delta && (delta.dRawBytes !== 0 || delta.dDownloadBytes !== 0 || delta.dNeurons !== 0)) {
      const byteChange = delta.dDownloadBytes !== 0 ? delta.dDownloadBytes : delta.dRawBytes;
      sizeCostBadge.hidden = false;
      sizeCostBadge.className = `cost-badge ${byteChange >= 0 ? 'cost-up' : 'cost-down'}`;
      sizeCostBadge.textContent = fmtSignedBytes(byteChange);
      sizeCostNote.classList.add('has-delta');

      if (delta.kind === 'precision') {
        sizeCostNote.textContent = `${stats.bits}-bit (${stats.decimals} dec): ${fmtSignedBytes(byteChange)} · ${formatMegabytes(stats.rawBytes)} params`;
      } else {
        sizeCostNote.textContent = `Cost: ${fmtSigned(delta.dNeurons)} neurons, ${fmtSigned(delta.dBiases)} biases, ${fmtSigned(delta.dWeights)} weights · ${formatMegabytes(stats.rawBytes)} params`;
      }
    } else {
      sizeCostBadge.hidden = true;
      sizeCostNote.classList.remove('has-delta');
      sizeCostNote.textContent = `${stats.totalParams.toLocaleString()} params (${formatMegabytes(stats.rawBytes)}) · Unlimited MB`;
    }

    precisionTiersList.innerHTML = '';
    for (const tier of stats.perTier) {
      const row = document.createElement('div');
      row.className = `tier-row${tier.bits === stats.bits ? ' active' : ''}`;
      const left = document.createElement('span');
      left.textContent = `${tier.bits}-bit (${tier.decimals}d)`;
      const right = document.createElement('span');
      right.textContent = `${formatMegabytes(tier.rawBytes)} · ${formatMegabytes(tier.downloadBytes)}`;
      row.appendChild(left);
      row.appendChild(right);
      precisionTiersList.appendChild(row);
    }

    renderTopAndContextModelStats(proj, stats, nnCtxText, samplePairs);
    updateDownloadButton(proj, stats.downloadBytes);
  }

  /** Syncs the Top-of-Stage Stats Strip & Right-Sidebar Context/Stats Card for any active model. */
  function renderTopAndContextModelStats(proj, nnStats = null, nnCtxOverride = '', nnSamplesOverride = null) {
    if (!proj) {
      if (stageStatParams) stageStatParams.textContent = '0 params (0.00 MB)';
      if (stageStatLimit) stageStatLimit.textContent = 'Unlimited MB';
      if (stageStatContext) stageStatContext.textContent = 'No model selected';
      if (stageStatStatus) stageStatStatus.textContent = 'Idle';
      if (rightModelLimitBadge) rightModelLimitBadge.textContent = 'Unlimited MB';
      if (rightStatContext) rightStatContext.textContent = '-';
      if (rightStatParams) rightStatParams.textContent = '0 params · 0.00 MB';
      if (rightStatTrained) rightStatTrained.textContent = '0 pairs · Untrained';
      return;
    }

    if (isChatbotProject(proj)) {
      const m = proj.chatbotModel || new TokenChatbotModel();
      const summary = m.getModelSummary(proj.chatbotSegments);
      const segs = proj.chatbotSegments?.length || 0;
      const stats = estimateChatbotStorageStats(m, segs);
      const paramEntries = stats.vocabCount + stats.transitions;
      const mbLabel = formatMegabytes(stats.estimatedBytes);
      const ctxLabel =
        summary.progressive && summary.contextWindow > 1
          ? `${summary.contextWindow} words (Cycles 1→${summary.contextWindow}) · ${summary.segmentTokenCount} tok`
          : `${summary.contextWindow} word(s) · ${summary.segmentTokenCount} tok`;
      const stateText =
        proj.trainingStatus === 'running'
          ? 'Training...'
          : proj.hasTrained
            ? `Trained · ${summary.accuracyPct}% Acc`
            : 'Ready';

      if (stageStatParams) stageStatParams.textContent = `${paramEntries.toLocaleString()} (${mbLabel})`;
      if (stageStatLimit) stageStatLimit.textContent = 'Unlimited MB';
      if (stageStatContext) stageStatContext.textContent = ctxLabel;
      if (stageStatStatus) stageStatStatus.textContent = segs > 0 && !proj.hasTrained ? `${segs} segs · Ready` : stateText;
      if (rightModelLimitBadge) rightModelLimitBadge.textContent = 'Unlimited MB';
      if (rightStatContext) rightStatContext.textContent = ctxLabel;
      if (rightStatParams) rightStatParams.textContent = `${paramEntries.toLocaleString()} · ${mbLabel}`;
      if (rightStatTrained) rightStatTrained.textContent = `${segs} segs · ${stateText}`;
      return;
    }

    const stats =
      nnStats || computeNetworkStorageStats(proj.network, proj.precisionBits, getProjectExportMeta(proj));
    const samplePairs =
      nnSamplesOverride !== null
        ? nnSamplesOverride
        : proj.uploadedSamples?.length || proj.sessionPairs?.length || 0;
    const tokenTotal = proj.datasetStats?.totalTokens ?? 0;
    const ctxText =
      nnCtxOverride ||
      (proj.projectType === 'image-compress'
        ? `Bottleneck ${proj.network.layerSizes.join('-')} · ${samplePairs} img`
        : proj.projectType === 'image'
          ? `Grid ${proj.inputCount}→${proj.outputCount} · ${samplePairs} img`
          : `${proj.inputCount} In → ${proj.outputCount} Out · ${tokenTotal} tok`);
    const paramMb = formatMegabytes(stats.rawBytes);
    const fileMb = formatMegabytes(stats.downloadBytes);
    const statusLabel =
      proj.trainingStatus === 'running'
        ? 'Training...'
        : proj.trainingStatus === 'paused'
          ? 'Paused'
          : proj.hasTrained
            ? `Trained ✓ (${samplePairs} pairs)`
            : `Ready · Untrained`;

    if (stageStatParams) stageStatParams.textContent = `${stats.totalParams.toLocaleString()} (${paramMb})`;
    if (stageStatLimit) stageStatLimit.textContent = `Unlimited MB (${fileMb})`;
    if (stageStatContext) stageStatContext.textContent = ctxText;
    if (stageStatStatus) stageStatStatus.textContent = statusLabel;
    if (rightModelLimitBadge) rightModelLimitBadge.textContent = 'Unlimited MB';
    if (rightStatContext) rightStatContext.textContent = ctxText;
    if (rightStatParams) rightStatParams.textContent = `${stats.totalParams.toLocaleString()} (${paramMb}) · File ${fileMb}`;
    if (rightStatTrained) rightStatTrained.textContent = statusLabel;
  }

  function updateDownloadButton(proj, downloadBytesOverride = null) {
    if (!proj || !proj.hasTrained) {
      downloadModelBtn.hidden = true;
      return;
    }
    downloadModelBtn.hidden = false;
    if (isChatbotProject(proj)) {
      const cbStats = estimateChatbotStorageStats(
        proj.chatbotModel,
        proj.chatbotSegments?.length || 0
      );
      downloadModelBtn.textContent = `Download Chatbot (${formatByteSize(cbStats.estimatedBytes)})`;
      return;
    }
    const bytes =
      downloadBytesOverride !== null
        ? downloadBytesOverride
        : computeNetworkStorageStats(proj.network, proj.precisionBits, getProjectExportMeta(proj))
            .downloadBytes;
    downloadModelBtn.textContent = `Download Model (${formatByteSize(bytes)})`;
  }

  function updateResumeButtonsUI(proj) {
    const bg = state.bgTrain;
    const isRunningNN = Boolean((bg && bg.active && bg.mode === 'neural') || (state.anim && state.anim.type === 'train'));
    const isRunningCB = Boolean((bg && bg.active && bg.mode === 'chatbot') || (state.anim && state.anim.type === 'chatbot_train'));
    const isRunningTrain = isRunningNN || isRunningCB;
    const isPaused = Boolean(proj && proj.trainingStatus === 'paused' && !isRunningTrain && !state.anim);
    const showBtn = isRunningTrain || isPaused;

    if (resumeBtn) resumeBtn.hidden = !showBtn || isChatbotProject(proj);
    if (cbResumeBtn) cbResumeBtn.hidden = !showBtn || !isChatbotProject(proj);
    topResumeBtn.hidden = !showBtn;

    if (isRunningTrain) {
      const done = bg
        ? bg.processedCount ?? 0
        : state.anim?.syncedCompleted ?? state.anim?.qIdx ?? 0;
      const tot = bg
        ? bg.total || 0
        : isRunningCB
          ? state.anim?.totalGlobalSteps || 0
          : state.anim?.queue?.length || 0;
      if (resumeBtn) {
        resumeBtn.disabled = false;
        resumeBtn.textContent = tot > 0 ? `Pause (${done}/${tot})` : 'Pause';
      }
      if (cbResumeBtn) {
        cbResumeBtn.disabled = false;
        cbResumeBtn.textContent = tot > 0 ? `Pause (${done}/${tot})` : 'Pause';
      }
      topResumeBtn.disabled = false;
      topResumeBtn.textContent = tot > 0 ? `Pause (${done}/${tot})` : 'Pause Training';
      return;
    }

    if (isPaused && proj.trainingProgress) {
      const done = proj.trainingProgress.processedCount ?? proj.trainingProgress.qIdx ?? 0;
      const tot = proj.trainingProgress.total || 0;
      const label = tot > 0 ? `Resume (${done}/${tot})` : 'Resume';
      if (resumeBtn) resumeBtn.textContent = label;
      if (cbResumeBtn) cbResumeBtn.textContent = label;
      topResumeBtn.textContent = tot > 0 ? `Resume (${done}/${tot})` : 'Resume Training';
      if (isChatbotProject(proj)) {
        updateChatbotProgressUI(done, tot);
      } else {
        updateSyncedCompletionUI(done, tot);
      }
    } else if (!state.anim) {
      if (proj && isChatbotProject(proj)) {
        const segLen = proj.chatbotSegments?.length || 0;
        updateChatbotProgressUI(proj.trainingStatus === 'completed' ? segLen : 0, segLen);
      } else if (proj && proj.trainingStatus === 'completed' && proj.uploadedSamples.length > 0) {
        updateSyncedCompletionUI(proj.uploadedSamples.length, proj.uploadedSamples.length);
      } else {
        updateSyncedCompletionUI(0, 0);
      }
    }
  }

  function updateNumbersPreview() {
    const proj = getActiveProject();
    if (!proj) return;
    proj.inputValue = inputField.value;
    proj.expectedOutputValue = expectedOutputField.value;

    const inInfo = encodeTextToVector(inputField.value, proj.inputCount, { isTarget: false });
    const outInfo = encodeTextToVector(expectedOutputField.value, proj.outputCount, { isTarget: true });

    const fmtNums = (arr) => `[${arr.map((v) => Number(v).toFixed(3)).join(', ')}]`;
    const fmtToks = (toks) => (toks.length ? `[${toks.map((t) => `"${t}"`).join(', ')}]` : '[]');

    inputTokensCode.textContent = fmtToks(inInfo.tokens);
    inputNumbersCode.textContent = fmtNums(inInfo.vector);
    outputTokensCode.textContent = fmtToks(outInfo.tokens);
    outputNumbersCode.textContent = fmtNums(outInfo.vector);
  }

  function syncUIFromProject(proj) {
    const hasProj = Boolean(proj);
    emptyProjectsOverlay.hidden = hasProj;

    inputNeuronsEl.disabled = !hasProj;
    hiddenLayersEl.disabled = !hasProj;
    outputNeuronsEl.disabled = !hasProj;
    newModelBtn.disabled = !hasProj;
    startBtn.disabled = !hasProj;
    testBtn.disabled = !hasProj;
    sizeLimitAlert.hidden = true;

    if (!proj) {
      syncActiveModelSystem(proj);
    document.body.classList.remove('mode-chatbot');
      if (savedFilesTitleEl) savedFilesTitleEl.textContent = 'Uploaded JSON Files';
      renderHiddenLayerInputs(null);
      activeProjectBadgeEl.textContent = 'No Project';
      imageInputSectionEl.hidden = true;
      datasetSummaryEl.hidden = true;
      validationOptionsPanel.hidden = true;
      validationResultsBox.hidden = true;
      validationScoreBadge.hidden = true;
      predictionPanel.hidden = true;
      if (outputChartPanel) outputChartPanel.hidden = true;
      updateSegmentDashboardUI(null);
      renderProjectSizePanel(null);
      updateDownloadButton(null);
      updateResumeButtonsUI(null);
      renderSavedFilesLibrary();
      renderProjectsList();
      updateWeightsPersistenceUI(null);
      renderTopAndContextModelStats(null);
      drawNetwork();
      return;
    }

    if (isChatbotProject(proj)) {
      syncActiveModelSystem(proj);
      setHiddenLayersDrawerOpen(false);
      document.body.classList.add('mode-chatbot');
      if (savedFilesTitleEl) savedFilesTitleEl.textContent = 'Saved Text & JSON Files';
      activeProjectBadgeEl.textContent = 'Token Chatbot';
      renderChatbotDashboardUI(proj);
      renderChatbotSidebarUI(proj);
      renderChatbotChatLog(proj);
      updateDownloadButton(proj);
      updateResumeButtonsUI(proj);
      renderSavedFilesLibrary();
      renderProjectsList();
      updateWeightsPersistenceUI(proj);
      resizeChatbotCanvas();
      drawChatbotCanvas(undefined, true);
      requestAnimationFrame(() => resizeCanvas());
      return;
    }

    syncActiveModelSystem(proj);
    document.body.classList.remove('mode-chatbot');
    if (savedFilesTitleEl) savedFilesTitleEl.textContent = 'Uploaded JSON Files';

    inputNeuronsEl.value = String(proj.inputCount);
    hiddenLayersEl.value = String(proj.hiddenLayerCount);
    outputNeuronsEl.value = String(proj.outputCount);
    renderHiddenLayerInputs(proj);

    const spec = NETWORK_TYPE_SPECS[proj.projectType] || NETWORK_TYPE_SPECS.text;
    activeProjectBadgeEl.textContent = spec.label;
    imageInputSectionEl.hidden = proj.projectType !== 'image' && proj.projectType !== 'image-compress';
    imagePreviewCanvas.hidden = true;
    if (imageReconstructedCanvas) imageReconstructedCanvas.hidden = true;
    imageStatusEl.textContent =
      proj.projectType === 'image-compress'
        ? 'Upload an image to encode, compress via bottleneck, and reconstruct'
        : 'Upload an image to convert pixels into input numbers';

    validationSplitSelect.value = proj.validationSplit || 'all';
    validationToleranceSelect.value = proj.tolerance || 'standard';
    autoTestCheckbox.checked = proj.autoTestAfterTraining !== false;

    inputField.value = proj.inputValue || '';
    expectedOutputField.value = proj.expectedOutputValue || '';

    if (proj.uploadedFileName && proj.uploadedSamples.length > 0) {
      fileStatusEl.textContent = `${proj.uploadedFileName} (${proj.uploadedSamples.length} questions, saved)`;
      clearFileBtn.hidden = false;
    } else if (proj.uploadedFileName) {
      fileStatusEl.textContent = proj.uploadedFileName;
      clearFileBtn.hidden = false;
    } else {
      fileStatusEl.textContent = 'No file loaded';
      clearFileBtn.hidden = true;
    }

    const pausedIdx =
      proj.trainingStatus === 'paused' && proj.trainingProgress
        ? proj.trainingProgress.qIdx ?? -1
        : -1;

    renderDatasetSummary(proj, {
      pausedIdx,
      doneTrainBefore: pausedIdx >= 0 ? pausedIdx : -1,
      forceRebuild: true,
    });
    renderValidationReport(proj);
    updateNumbersPreview();
    renderProjectSizePanel(proj);
    updateSegmentDashboardUI(proj);
    updateWeightsPersistenceUI(proj);
    updateResumeButtonsUI(proj);
    renderSavedFilesLibrary();
    renderProjectsList();

    if (proj.trainingStatus === 'paused' && proj.trainingProgress) {
      const p = proj.trainingProgress;
      const done = p.processedCount ?? p.qIdx ?? 0;
      showPredictionResult(
        {
          modeLabel: 'Training Paused',
          predictedLabel: `Stopped at Question #${done + 1} / ${p.total}`,
          rawVector: roundVec(new Array(proj.outputCount).fill(0), 3),
          hasExpected: false,
          isCorrect: null,
          note: 'Press yellow Resume to continue',
        },
        false
      );
    } else if (proj.lastResult) {
      showPredictionResult(proj.lastResult, false);
    } else {
      predictionPanel.hidden = true;
    }

    renderSidebarOutputChart(proj);
    computeLayout();
    drawNetwork(undefined, true);
    requestAnimationFrame(() => resizeCanvas());
  }

  /** Updates Chatbot progress bars cleanly in Left Dashboard. */
  function updateChatbotProgressUI(completed, total) {
    if (!cbSyncPct || !cbSyncBar) return;
    if (!total || total <= 0) {
      cbSyncPct.textContent = '0%';
      cbSyncBar.style.width = '0%';
      return;
    }
    const clamped = Math.min(total, Math.max(0, completed));
    const pct = Math.round((clamped / total) * 100);
    cbSyncPct.textContent = `${clamped} / ${total} (${pct}%)`;
    cbSyncBar.style.width = `${pct}%`;
  }

  function updateChatbotTopIoDisplay({
    question = '-',
    bigram = '-',
    trigram = '-',
    generated = '-',
    expected = '-',
    badgeText = 'Ready',
    badgeKind = '',
  } = {}) {
    if (cbDisplayQuestion) cbDisplayQuestion.textContent = question || '-';
    if (cbDisplayBigram) cbDisplayBigram.textContent = bigram || '-';
    if (cbDisplayTrigram) cbDisplayTrigram.textContent = trigram || '-';
    if (cbDisplayGenerated) cbDisplayGenerated.textContent = generated || '-';
    if (cbDisplayExpected) cbDisplayExpected.textContent = expected || '-';
    if (cbSentenceVerifyBadge) {
      cbSentenceVerifyBadge.textContent = badgeText || 'Ready';
      cbSentenceVerifyBadge.className = badgeKind ? `status-badge ${badgeKind}` : 'status-badge';
    }
  }

  /** Extracts & renders Context Window and Token counts in Dashboard & Post-Training Summary Box. */
  function renderChatbotContextAndTokensUI(proj) {
    if (!proj || !isChatbotProject(proj)) return null;
    const m = proj.chatbotModel || new TokenChatbotModel();
    const summary = m.getModelSummary(proj.chatbotSegments);
    const windowTag = summary.isUnlimitedGrams
      ? `Unlimited (1→${summary.contextWindow} Grams · Auto Exact)`
      : summary.progressive && summary.contextWindow > 1
        ? `${summary.contextWindow} words (Cycles 1→${summary.contextWindow})`
        : `${summary.contextWindow} ${summary.contextWindow === 1 ? 'word' : 'words'} fixed`;
    const corpusCount = summary.segmentTokenCount;

    if (cbContextWindowVal) cbContextWindowVal.textContent = windowTag;
    if (cbTotalTokensVal) {
      cbTotalTokensVal.textContent = `${summary.vocabTokens} vocab · ${corpusCount} corpus`;
    }

    if (cbTrainedSummaryBox) {
      const showBox = Boolean(proj.hasTrained || summary.totalChecks > 0 || summary.totalTransitions > 0);
      cbTrainedSummaryBox.hidden = !showBox;
      if (showBox) {
        if (cbSummaryWindowBadge) {
          cbSummaryWindowBadge.textContent = summary.isUnlimitedGrams
            ? `Unlimited (up to ${summary.contextWindow}W)`
            : summary.progressive && summary.contextWindow > 1
              ? `${summary.contextWindow}-Word Window (1→${summary.contextWindow})`
              : `${summary.contextWindow}-Word Window`;
        }
        if (cbTrainedSummaryMain) {
          cbTrainedSummaryMain.textContent =
            `Context: ${summary.isUnlimitedGrams ? `Unlimited (∞ / ${summary.contextWindow}W max)` : `${summary.contextWindow} prev words`} · ${corpusCount} total tokens (${summary.vocabTokens} vocab)`;
        }
        if (cbTrainedSummaryDetails) {
          const orderParts = [];
          const ordKeys = Object.keys(summary.perOrder).map(Number).sort((a, b) => a - b);
          for (const o of ordKeys) {
            const st = summary.perOrder[o];
            if (st && (st.transitions > 0 || st.checks > 0)) {
              orderParts.push(`${o}G: ${st.transitions} (${st.accuracyPct}%)`);
            }
          }
          cbTrainedSummaryDetails.textContent =
            `Output up to ${summary.maxReplyTokens}+ tokens/reply · Learned Links: ${summary.totalTransitions}` +
            (orderParts.length > 0 ? ` · ${orderParts.join(' | ')}` : '');
        }
      }
    }
    return summary;
  }

  /** Renders Left Dashboard metrics for active Token-Based Chatbot project. */
  function renderChatbotDashboardUI(proj, liveStatus = null) {
    if (!proj || !isChatbotProject(proj)) return;
    const m = proj.chatbotModel || new TokenChatbotModel();
    const segCount = proj.chatbotSegments?.length || 0;
    const stats = estimateChatbotStorageStats(m, segCount);
    const acc = m.getAccuracyPct();

    if (chatbotTopSummary) {
      const winDesc = m.isUnlimited || m.orderMode === 'unlimited' ? 'Unlimited ∞-Gram' : `${m.maxOrder}-Word Window`;
      chatbotTopSummary.textContent = `Token Chatbot · ${proj.name} · ${winDesc} · ${m.vocabCount} vocab tokens`;
    }
    renderChatbotContextAndTokensUI(proj);
    if (cbAccBadge) {
      cbAccBadge.textContent = `${acc}% Acc`;
      cbAccBadge.className = `segment-badge ${acc >= 75 ? 'good' : ''}`;
    }
    if (cbVocabVal) cbVocabVal.textContent = String(m.vocabCount);
    if (cbSegmentsVal) cbSegmentsVal.textContent = String(segCount);
    if (cbPenaltiesVal) cbPenaltiesVal.textContent = String(m.penaltyCount);
    if (cbTransitionsVal) cbTransitionsVal.textContent = String(stats.transitions);
    if (cbChecksVal) cbChecksVal.textContent = `${m.correctCount} / ${m.totalChecks}`;
    if (cbParamsMbVal) {
      cbParamsMbVal.textContent = `${formatMegabytes(stats.estimatedBytes)} (${(stats.vocabCount + stats.transitions).toLocaleString()} entries)`;
    }
    if (cbCapText) cbCapText.textContent = `${formatMegabytes(stats.estimatedBytes)} / Unlimited MB`;
    if (cbCapBar) {
      cbCapBar.style.width = `${(stats.estimatedBytes > 0 ? Math.max(2, stats.usagePercent) : 0).toFixed(2)}%`;
      cbCapBar.className = 'progress-fill';
    }
    renderTopAndContextModelStats(proj);
    if (cbLiveStatus) {
      const maxSegLen = segCount > 0 ? Math.max(...proj.chatbotSegments.map((s) => s.tokens?.length || 0)) : 8;
      const plan = resolveNgramCyclePlan(proj.chatbotOrderMode || proj.chatbotOrder || 'unlimited', proj.chatbotProgressive, maxSegLen);
      const cycleDesc = plan.isUnlimited
        ? `Unlimited ∞-Grams (1→${plan.finiteCeiling} · Auto Exact)`
        : plan.progressive && plan.finiteCeiling > 1
          ? `Cycles 1→${plan.finiteCeiling} Progressive`
          : `${plan.finiteCeiling}-Gram Fixed`;
      cbLiveStatus.textContent =
        liveStatus ||
        (m.totalChecks > 0
          ? `${cycleDesc} · ${m.penaltyCount} penalized & fixed`
          : `Ready (${cycleDesc}) · upload or paste raw text`);
    }
    updateDownloadButton(proj);
  }

  /** Renders windowed upward-rolling segment cards in the Chatbot sidebar. */
  function renderChatbotSegmentsWindow(proj, options = {}) {
    if (!cbSegmentsSummaryEl || !cbSegmentsTrackEl || !cbSegmentsListEl) return;
    const {
      activeSegIdx = -1,
      doneBefore = -1,
      rolling = false,
      rollingFocusIdx = -1,
      penalizedSet = null,
      forceRebuild = false,
    } = options;

    const segs = proj?.chatbotSegments || [];
    if (segs.length === 0) {
      cbSegmentsSummaryEl.hidden = true;
      cbSegmentsTrackEl.innerHTML = '';
      state.chatbotRenderedWindow = null;
      return;
    }

    cbSegmentsSummaryEl.hidden = false;
    const totalWords = segs.reduce((s, x) => s + (x.tokens?.length || 0), 0);
    if (cbCountSegmentsEl) cbCountSegmentsEl.textContent = String(segs.length);
    if (cbCountWordsEl) cbCountWordsEl.textContent = String(totalWords);
    if (cbCountAccEl) cbCountAccEl.textContent = `${proj.chatbotModel?.getAccuracyPct() ?? 0}%`;
    if (cbTokensNoteEl) {
      cbTokensNoteEl.textContent = `${segs.length} divided segments (${proj.chatbotSegmentMode || 'sentences'})`;
    }

    const focusIdx = rollingFocusIdx >= 0 ? rollingFocusIdx : activeSegIdx >= 0 ? activeSegIdx : 0;
    const half = Math.floor(DATASET_WINDOW_SIZE / 2);
    let winStart = Math.max(0, focusIdx - half);
    let winEnd = Math.min(segs.length, winStart + DATASET_WINDOW_SIZE);
    if (winEnd - winStart < DATASET_WINDOW_SIZE) {
      winStart = Math.max(0, winEnd - DATASET_WINDOW_SIZE);
    }

    const prevWin = state.chatbotRenderedWindow;
    const needRebuild =
      forceRebuild ||
      !prevWin ||
      prevWin.projId !== proj.id ||
      prevWin.winStart !== winStart ||
      prevWin.winEnd !== winEnd ||
      prevWin.totalLen !== segs.length;

    if (needRebuild) {
      cbSegmentsTrackEl.innerHTML = '';
      cbSegmentsTrackEl.style.transform = 'translateY(0px)';

      for (let i = winStart; i < winEnd; i++) {
        const seg = segs[i];
        const card = document.createElement('div');
        card.className = 'dataset-item-card';
        card.dataset.segIdx = String(i);

        const head = document.createElement('div');
        head.className = 'dataset-item-head';
        const num = document.createElement('span');
        num.textContent = `Segment #${i + 1}`;
        const st = document.createElement('span');
        st.className = 'seg-item-status';
        head.appendChild(num);
        head.appendChild(st);

        const body = document.createElement('div');
        body.className = 'dataset-item-line';
        body.textContent = seg.text;

        const tokLine = document.createElement('div');
        tokLine.className = 'dataset-tokens';
        tokLine.textContent = `${seg.tokens.length} words`;

        card.appendChild(head);
        card.appendChild(body);
        card.appendChild(tokLine);
        cbSegmentsTrackEl.appendChild(card);
      }

      state.chatbotRenderedWindow = { projId: proj.id, winStart, winEnd, totalLen: segs.length };
    }

    const cards = cbSegmentsTrackEl.children;
    for (let k = 0; k < cards.length; k++) {
      const idx = winStart + k;
      const card = cards[k];
      const stEl = card.querySelector('.seg-item-status');
      card.classList.remove('active-item', 'done-item', 'paused-item');
      stEl.classList.remove('hit', 'penalized');

      if (idx === activeSegIdx) {
        card.classList.add('active-item');
        stEl.textContent = 'Training...';
      } else if (doneBefore >= 0 && idx < doneBefore) {
        card.classList.add('done-item');
        if (penalizedSet && penalizedSet.has(idx)) {
          stEl.classList.add('penalized');
          stEl.textContent = 'Penalized & Fixed';
        } else {
          stEl.classList.add('hit');
          stEl.textContent = 'Trained ✓';
        }
      } else {
        stEl.textContent = 'Queued';
      }
    }

    if (rolling && rollingFocusIdx >= winStart && rollingFocusIdx < winEnd) {
      const localIdx = rollingFocusIdx - winStart;
      const targetCard = cbSegmentsTrackEl.children[localIdx];
      if (targetCard) {
        const listH = cbSegmentsListEl.clientHeight || 168;
        const maxShift = Math.max(0, cbSegmentsTrackEl.scrollHeight - listH);
        const offset = Math.min(maxShift, Math.max(0, targetCard.offsetTop - 8));
        cbSegmentsTrackEl.style.transform = `translateY(-${offset}px)`;
      }
    } else if (!rolling) {
      cbSegmentsTrackEl.style.transform = 'translateY(0px)';
    }
  }

  /** Renders the "Me & Background" word-prediction stream below the main Chatbot canvas. */
  function renderChatbotChatLog(proj) {
    if (!chatbotChatLogEl) return;
    chatbotChatLogEl.innerHTML = '';
    const logs = proj?.chatbotChatLog || [];
    if (logs.length === 0) {
      const note = document.createElement('div');
      note.className = 'muted-note';
      note.textContent =
        'Upload or paste raw text, train segments, then enter a sentence as "Me" to see live next-word prediction.';
      chatbotChatLogEl.appendChild(note);
      return;
    }

    for (const msg of logs.slice(-24)) {
      const row = document.createElement('div');
      row.className = `chat-msg-row ${msg.role}`;

      const pill = document.createElement('span');
      pill.className = `chat-role-pill ${msg.role}`;
      pill.textContent =
        msg.role === 'me' ? 'Me' : msg.role === 'penalty' ? 'Penalty' : 'Background';

      const body = document.createElement('div');
      body.className = 'chat-msg-body';
      body.textContent = msg.text;

      row.appendChild(pill);
      row.appendChild(body);
      chatbotChatLogEl.appendChild(row);
    }
    chatbotChatLogEl.scrollTop = chatbotChatLogEl.scrollHeight;
  }

  /** Syncs right Chatbot Sidebar fields & dropdowns to active Chatbot project. */
  function renderChatbotSidebarUI(proj) {
    if (!proj || !isChatbotProject(proj)) return;
    if (cbFileStatusEl) {
      const segs = proj.chatbotSegments?.length || 0;
      cbFileStatusEl.textContent = proj.uploadedFileName
        ? `${proj.uploadedFileName} (${segs} segments)`
        : segs > 0
          ? `Raw text (${segs} segments)`
          : 'No raw text loaded';
    }
    if (cbClearFileBtn) {
      cbClearFileBtn.hidden = !proj.uploadedFileName && !(proj.chatbotSegments?.length > 0);
    }
    if (cbRawTextInput && document.activeElement !== cbRawTextInput) {
      cbRawTextInput.value = (proj.chatbotRawText || '').slice(0, 12000);
    }
    if (cbSegmentModeSelect) cbSegmentModeSelect.value = proj.chatbotSegmentMode || 'sentences';
    if (cbContextOrderSelect) {
      cbContextOrderSelect.value = String(proj.chatbotOrderMode || (proj.chatbotOrder === 0 ? 'unlimited' : proj.chatbotOrder) || 'unlimited');
    }
    if (cbProgressiveCyclesCheckbox) {
      cbProgressiveCyclesCheckbox.checked = proj.chatbotProgressive !== false;
      cbProgressiveCyclesCheckbox.disabled =
        Boolean(state.anim) || proj.chatbotOrderMode === 'unlimited' || proj.chatbotOrderMode === 'all5' || Number(proj.chatbotOrder) === 1;
    }
    if (cbPenaltyRuleSelect) cbPenaltyRuleSelect.value = proj.chatbotPenaltyRule || 'standard';
    if (cbEpochsSelect) cbEpochsSelect.value = String(proj.chatbotPasses || 2);
    if (cbChatInput && document.activeElement !== cbChatInput) {
      cbChatInput.value = proj.inputValue || '';
    }

    renderChatbotSegmentsWindow(proj, { forceRebuild: true });
    renderChatbotContextAndTokensUI(proj);
    if (proj.chatbotSegments && proj.chatbotSegments.length > 0 && (!state.anim || state.anim.type !== 'chatbot_test')) {
      const firstSeg = proj.chatbotSegments[0];
      const qPreview = firstSeg.questionText || firstSeg.tokens?.[0] || '-';
      const expPreview = firstSeg.targetText || firstSeg.text || '-';
      const m = proj.chatbotModel;
      const ev = m && proj.hasTrained ? m.evaluatePromptWithGrams(qPreview, expPreview) : null;
      updateChatbotTopIoDisplay({
        question: qPreview,
        bigram: ev ? ev.bigramText : '(train to generate)',
        trigram: ev ? ev.trigramText : '(train to generate)',
        generated: ev ? ev.unlimitedText : '-',
        expected: expPreview,
        badgeText: ev?.exactMatch ? 'This is the sentence · Correct ✓' : proj.hasTrained ? 'Trained Ready' : 'Untrained',
        badgeKind: ev?.exactMatch ? 'correct' : '',
      });
    } else if (!state.anim) {
      updateChatbotTopIoDisplay();
    }

    if (proj.lastResult && cbPredBox) {
      cbPredBox.hidden = false;
      cbPredMode.textContent = proj.lastResult.modeLabel || 'Next Word';
      cbPredText.textContent = proj.lastResult.predictedLabel || '';
      cbPredCandidates.textContent = proj.lastResult.note || '';
      if (proj.lastResult.hasExpected && proj.lastResult.isCorrect !== null) {
        cbPredBadge.hidden = false;
        cbPredBadge.className = `status-badge ${proj.lastResult.isCorrect ? 'correct' : 'incorrect'}`;
        cbPredBadge.textContent = proj.lastResult.isCorrect ? 'Right Word' : 'Penalized';
      } else {
        cbPredBadge.hidden = true;
      }
    } else if (cbPredBox) {
      cbPredBox.hidden = true;
    }
  }

  function resizeChatbotCanvas() {
    if (!chatbotCanvas) return;
    const wrap = chatbotCanvas.parentElement;
    if (!wrap) return;
    const rect = wrap.getBoundingClientRect();
    const width = Math.max(1, Math.floor(rect.width));
    const height = Math.max(1, Math.floor(rect.height));
    if (rect.width <= 0 || rect.height <= 0) return;
    chatbotCanvas.style.width = `${width}px`;
    chatbotCanvas.style.height = `${height}px`;
    animEngine.resize('chatbot', width, height);
  }

  /** Renders or syncs Word Animation to the dedicated Animation CPU Core. */
  function drawChatbotCanvas(now, forceSync = false) {
    animEngine.syncChatbot(getActiveProject(), now, forceSync);
  }

  function switchProject(projectId) {
    const found = state.projects.find((p) => p.id === projectId);
    if (!found) return;
    state.activeProjectId = found.id;
    persistAppMeta();
    syncUIFromProject(found);
  }

  function rebuildActiveNetwork() {
    const proj = getActiveProject();
    if (!proj) return;
    const prevStats = computeNetworkStorageStats(
      proj.network,
      proj.precisionBits,
      getProjectExportMeta(proj)
    );
    const sizes = getLayerSizes(proj);
    proj.network = new NeuralNetwork(sizes, proj.precisionBits);
    proj.encodedPairsCache = null;
    proj.sessionPairs = [];
    proj.hasTrained = false;
    proj.trainingStatus = 'idle';
    proj.trainingProgress = null;
    proj.validationReport = null;
    proj.inTestingArea = false;
    proj.lastResult = null;
    proj.epochHistory = [];
    proj.autoAdjustSummary = null;
    proj.learnedMemoryPairs = [];
    if (GPUEngine?.stopTrainingGpuPump) GPUEngine.stopTrainingGpuPump();
    state.bgTrain = null;
    state.anim = null;
    state.renderRevision += 1;

    const nextStats = computeNetworkStorageStats(
      proj.network,
      proj.precisionBits,
      getProjectExportMeta(proj)
    );
    proj.lastSizeDelta = {
      kind: 'architecture',
      dNeurons: nextStats.neurons - prevStats.neurons,
      dBiases: nextStats.biases - prevStats.biases,
      dWeights: nextStats.weights - prevStats.weights,
      dRawBytes: nextStats.rawBytes - prevStats.rawBytes,
      dDownloadBytes: nextStats.downloadBytes - prevStats.downloadBytes,
    };

    setActionButtonsDisabled(false);
    predictionPanel.hidden = true;
    renderValidationReport(proj);
    renderProjectSizePanel(proj);
    updateSegmentDashboardUI(proj);
    renderSidebarOutputChart(proj);
    updateResumeButtonsUI(proj);
    renderProjectsList();
    updateNumbersPreview();
    computeLayout();
    drawNetwork();
    persistProject(proj, true);
  }

  function resizeCanvas() {
    const active = getActiveProject();
    if (isChatbotProject(active)) {
      resizeChatbotCanvas();
      drawChatbotCanvas(undefined, true);
      return;
    }
    const container = canvas.parentElement || stage;
    const rect = container.getBoundingClientRect();
    const width = Math.max(1, Math.floor(rect.width));
    const height = Math.max(1, Math.floor(rect.height));
    if (rect.width <= 0 || rect.height <= 0) return;
    canvas.style.width = `${width}px`;
    canvas.style.height = `${height}px`;

    animEngine.resize('nn', width, height);
    computeLayout(width, height);
    drawNetwork(undefined, true);
  }

  function computeLayout(widthOverride, heightOverride) {
    const proj = getActiveProject();
    if (!proj || !proj.network) return;
    const container = canvas.parentElement || stage;
    const rect = container.getBoundingClientRect();
    const width = widthOverride || Math.max(1, rect.width);
    const height = heightOverride || Math.max(1, rect.height);
    const sizes = proj.network.layerSizes;
    const numLayers = sizes.length;
    const MAX_DRAWN_PER_LAYER = 36;
    const visualCounts = sizes.map((c) => Math.min(MAX_DRAWN_PER_LAYER, c));
    const maxNeurons = Math.max(...visualCounts);

    const padX = Math.max(56, Math.min(130, width * 0.12));
    const padY = Math.max(46, Math.min(84, height * 0.11));
    const usableW = Math.max(120, width - padX * 2);
    const usableH = Math.max(120, height - padY * 2);

    const maxRadiusByHeight = usableH / Math.max(1, maxNeurons * 2.8);
    const maxRadiusByWidth = usableW / Math.max(1, (numLayers - 1) * 5.2);
    const radius = Math.max(3, Math.min(24, maxRadiusByHeight, maxRadiusByWidth));

    const nodes = [];
    for (let l = 0; l < numLayers; l++) {
      const totalCount = sizes[l];
      const drawnCount = visualCounts[l];
      const x = numLayers === 1 ? width / 2 : padX + (usableW * l) / (numLayers - 1);
      const layerNodes = [];
      const spanH =
        drawnCount === 1
          ? 0
          : Math.min(usableH, (drawnCount - 1) * Math.max(radius * 3.1, usableH / Math.max(1, drawnCount)));
      const startY = height / 2 - spanH / 2;

      for (let i = 0; i < drawnCount; i++) {
        const actualIdx =
          drawnCount >= totalCount
            ? i
            : Math.min(totalCount - 1, Math.round((i * (totalCount - 1)) / Math.max(1, drawnCount - 1)));
        const y = drawnCount === 1 ? height / 2 : startY + (spanH * i) / (drawnCount - 1);
        let color = COLORS.hidden;
        if (l === 0) color = COLORS.input;
        else if (l === numLayers - 1) color = COLORS.output;

        layerNodes.push({
          layer: l,
          index: i,
          actualIndex: actualIdx,
          layerTotalCount: totalCount,
          x,
          y,
          color,
        });
      }
      nodes.push(layerNodes);
    }

    const edges = [];
    if (numLayers >= 2) {
      let totalEdgesEst = 0;
      for (let l = 0; l < numLayers - 1; l++) {
        totalEdgesEst += nodes[l].length * nodes[l + 1].length;
      }
      // Keep rendering silky-smooth even on unlimited-MB models
      const maxEdgesToDraw = 1600;
      const skipStep = totalEdgesEst > maxEdgesToDraw ? Math.ceil(totalEdgesEst / maxEdgesToDraw) : 1;
      let counter = 0;
      for (let l = 0; l < numLayers - 1; l++) {
        const fromLayer = nodes[l];
        const toLayer = nodes[l + 1];
        for (let i = 0; i < fromLayer.length; i++) {
          for (let j = 0; j < toLayer.length; j++) {
            if (skipStep === 1 || counter % skipStep === 0) {
              const stagger = 0.25 + (((i * 5 + j * 3) % 7) / 6) * 0.5;
              edges.push({
                layer: l,
                fromIdx: fromLayer[i].actualIndex,
                toIdx: toLayer[j].actualIndex,
                from: fromLayer[i],
                to: toLayer[j],
                labelT: stagger,
              });
            }
            counter++;
          }
        }
      }
    }

    state.layout = { nodes, edges, radius, width, height };
  }

  function isEdgeHighlighted(edge) {
    if (!state.hoverNode) return false;
    const h = state.hoverNode;
    return (
      (edge.layer === h.layer && edge.fromIdx === h.index) ||
      (edge.layer + 1 === h.layer && edge.toIdx === h.index)
    );
  }

  // Dedicated Animation CPU Core Sync (HiDPI OffscreenCanvas Worker + Fallback)
  function drawNetwork(now, forceSync = false) {
    animEngine.syncNeural(getActiveProject(), now, forceSync);
  }

  function setActionButtonsDisabled(disabled) {
    startBtn.disabled = disabled;
    testBtn.disabled = disabled;
    const allowPauseClick = Boolean(
      (state.bgTrain && state.bgTrain.active) ||
      (state.anim && (state.anim.type === 'train' || state.anim.type === 'chatbot_train'))
    );
    if (resumeBtn) resumeBtn.disabled = disabled && !allowPauseClick;
    if (cbResumeBtn) cbResumeBtn.disabled = disabled && !allowPauseClick;
    topResumeBtn.disabled = disabled && !allowPauseClick;
    if (autoAdjustSegmentBtn) autoAdjustSegmentBtn.disabled = disabled;
    if (cbTrainBtn) cbTrainBtn.disabled = disabled;
    if (cbPredictBtn) cbPredictBtn.disabled = disabled;
    if (cbReplyBtn) cbReplyBtn.disabled = disabled;
    if (cbPenalizeBtn) cbPenalizeBtn.disabled = disabled;
    if (cbApplyTextBtn) cbApplyTextBtn.disabled = disabled;
    if (cbFileUploadInput) cbFileUploadInput.disabled = disabled;
    if (cbSegmentModeSelect) cbSegmentModeSelect.disabled = disabled;
    if (cbContextOrderSelect) cbContextOrderSelect.disabled = disabled;
    if (cbProgressiveCyclesCheckbox) {
      const activeProj = getActiveProject();
      cbProgressiveCyclesCheckbox.disabled =
        disabled ||
        (activeProj &&
          (activeProj.chatbotOrderMode === 'unlimited' ||
            activeProj.chatbotOrderMode === 'all5' ||
            Number(activeProj.chatbotOrder) === 1));
    }
    if (cbPenaltyRuleSelect) cbPenaltyRuleSelect.disabled = disabled;
    if (cbEpochsSelect) cbEpochsSelect.disabled = disabled;
    if (newChatbotBtn) newChatbotBtn.disabled = disabled;
    if (clearWeightsBtn) clearWeightsBtn.disabled = disabled;
    if (cbClearWeightsBtn) cbClearWeightsBtn.disabled = disabled;
    runValidationBtn.disabled = disabled;
    validationSplitSelect.disabled = disabled;
    validationToleranceSelect.disabled = disabled;
    autoTestCheckbox.disabled = disabled;
    precisionBitsSelect.disabled = disabled;
    inputNeuronsEl.disabled = disabled;
    hiddenLayersEl.disabled = disabled;
    outputNeuronsEl.disabled = disabled;
    newProjectBtn.disabled = disabled;
    newModelBtn.disabled = disabled;
    renderSavedFilesLibrary();
    renderProjectsList();
  }

  function gatherManualAndSessionPairs(proj) {
    const pairs = [];
    const seen = new Set();

    const addPair = (inRaw, outRaw) => {
      const iTrim = String(inRaw ?? '').trim();
      const oTrim = String(outRaw ?? '').trim();
      if (!iTrim || !oTrim) return;
      const key = `${iTrim.toLowerCase()}==>${oTrim.toLowerCase()}`;
      if (seen.has(key)) return;
      seen.add(key);
      pairs.push({
        origIdx: -1,
        inputRaw: iTrim,
        outputRaw: oTrim,
        inputVec: encodeTextToVector(iTrim, proj.inputCount, { isTarget: false }).vector,
        targetVec: encodeTextToVector(oTrim, proj.outputCount, { isTarget: true }).vector,
      });
    };

    for (const s of proj.sessionPairs) addPair(s.inputRaw, s.outputRaw);
    const manualIn = inputField.value.trim();
    const manualOut = expectedOutputField.value.trim();
    if (manualIn && manualOut) addPair(manualIn, manualOut);
    return pairs;
  }

  async function ensureEncodedPairsAsync(proj) {
    let basePairs = [];
    if (proj.uploadedSamples.length > 0) {
      const cache = proj.encodedPairsCache;
      if (
        cache &&
        cache.inputCount === proj.inputCount &&
        cache.outputCount === proj.outputCount &&
        cache.uploadedLen === proj.uploadedSamples.length
      ) {
        basePairs = cache.pairs;
      } else {
        const encodeKey = `${proj.inputCount}:${proj.outputCount}:${proj.uploadedSamples.length}`;
        if (!proj._encodingPromise || proj._encodingKey !== encodeKey) {
          proj._encodingKey = encodeKey;
          updateComputePanelUI(
            `Encoding ${proj.uploadedSamples.length} items on ${computePool.activeWorkerCount} CPU workers...`
          );
          proj._encodingPromise = computePool
            .runShards(
              'encode_shard',
              proj.uploadedSamples,
              (slice, startIdx) => ({
                items: slice.map((s) => ({ input: s.input, output: s.output })),
                startIdx,
                inputCount: proj.inputCount,
                outputCount: proj.outputCount,
              })
            )
            .then((shards) => {
              const merged = shards.flat();
              proj.encodedPairsCache = {
                inputCount: proj.inputCount,
                outputCount: proj.outputCount,
                uploadedLen: proj.uploadedSamples.length,
                pairs: merged,
              };
              updateComputePanelUI();
              return merged;
            })
            .finally(() => {
              if (proj._encodingKey === encodeKey) {
                proj._encodingPromise = null;
              }
            });
        }
        basePairs = await proj._encodingPromise;
      }
    }

    const extra = gatherManualAndSessionPairs(proj);
    if (extra.length === 0) return basePairs;
    if (basePairs.length === 0) return extra;

    const seen = new Set(
      basePairs.map((p) => `${p.inputRaw.toLowerCase()}==>${p.outputRaw.toLowerCase()}`)
    );
    const combined = basePairs.slice();
    for (const e of extra) {
      const k = `${e.inputRaw.toLowerCase()}==>${e.outputRaw.toLowerCase()}`;
      if (!seen.has(k)) {
        seen.add(k);
        combined.push(e);
      }
    }
    return combined;
  }

  function drawVectorOnCanvas(targetCanvas, vec, count) {
    if (!targetCanvas || !Array.isArray(vec) || vec.length === 0) return;
    const cols = Math.max(1, Math.ceil(Math.sqrt(count)));
    const rows = Math.max(1, Math.ceil(count / cols));
    targetCanvas.width = cols;
    targetCanvas.height = rows;
    const ctx = targetCanvas.getContext('2d');
    const imgData = ctx.createImageData(cols, rows);
    for (let i = 0; i < cols * rows; i++) {
      const val = i < vec.length ? Math.max(0, Math.min(1, Number(vec[i]) || 0)) : 0;
      const g = Math.round(val * 255);
      const off = i * 4;
      imgData.data[off] = g;
      imgData.data[off + 1] = g;
      imgData.data[off + 2] = g;
      imgData.data[off + 3] = 255;
    }
    ctx.putImageData(imgData, 0, 0);
    targetCanvas.hidden = false;
  }

  function showPredictionResult(result, persist = true) {
    const proj = getActiveProject();
    if (persist && proj) {
      proj.lastResult = result;
    }

    predictionPanel.hidden = false;
    predModeLabel.textContent = result.modeLabel;
    predOutputText.textContent = result.predictedLabel;
    predOutputVector.textContent = result.note
      ? `Output: [${result.rawVector.join(', ')}] · ${result.note}`
      : `Output: [${result.rawVector.join(', ')}]`;

    if (proj && proj.projectType === 'image-compress' && imageReconstructedCanvas && Array.isArray(result.rawVector)) {
      drawVectorOnCanvas(imageReconstructedCanvas, result.rawVector, proj.outputCount);
    }

    if (result.hasExpected && result.isCorrect !== null) {
      predStatusBadge.hidden = false;
      predStatusBadge.className = `status-badge ${result.isCorrect ? 'correct' : 'incorrect'}`;
      predStatusBadge.textContent = result.isCorrect ? 'Correct Output' : 'Not Correct';
    } else {
      predStatusBadge.hidden = true;
    }

    if (proj) {
      renderSidebarOutputChart(proj);
    }
    if (persist) {
      setRightTab('results');
      bridgeOS.emit('plugin<->model', 'neural-model', 'plugin', 'prediction_emitted', {
        modeLabel: result.modeLabel,
        predictedLabel: result.predictedLabel,
        summary: `${result.modeLabel}: ${result.predictedLabel}`,
      });
    }
  }

  function applyActiveQuestionToSidebar(proj, pair, qIdx, total, mode = 'train', extraNote = null) {
    if (!pair) return;
    inputField.value = pair.inputRaw;
    expectedOutputField.value = pair.outputRaw;
    updateNumbersPreview();

    if (proj.uploadedSamples.length > 0) {
      const sampleIdx = pair.origIdx >= 0 ? pair.origIdx : qIdx;
      if (mode === 'validate') {
        renderDatasetSummary(proj, {
          doneTrainBefore: proj.uploadedSamples.length,
          activeTestIdx: sampleIdx,
          doneTestBefore: sampleIdx,
          rolling: true,
          rollingFocusIdx: sampleIdx,
        });
      } else {
        renderDatasetSummary(proj, {
          activeTrainIdx: sampleIdx,
          doneTrainBefore: sampleIdx,
          rolling: true,
          rollingFocusIdx: sampleIdx,
        });
      }
    }

    const beforeRes = proj.network.forward(pair.inputVec);
    const rounded = roundVec(beforeRes.output, 3);

    showPredictionResult(
      {
        modeLabel:
          mode === 'validate'
            ? `Testing ${qIdx + 1} / ${total}`
            : `Training ${qIdx + 1} / ${total}`,
        predictedLabel: `"${pair.inputRaw}" → "${pair.outputRaw}"`,
        rawVector: rounded,
        hasExpected: false,
        isCorrect: null,
        note: extraNote || (mode === 'validate' ? 'Forward test pass' : 'Forward pass'),
      },
      false
    );
  }

  // Synced Multi-Core Parallel Worker Training (> 20 items, e.g., 10,000 items)
  // On each synced step, ALL CPU training workers process a batch in parallel,
  // update weights, advance the synced completion counter, checkpoint to DB,
  // and sync the rolling animation directly to what the workers completed!
  /** Executes sub-steps of true parallel mini-batch gradient accumulation across all training CPU workers. */
  async function runBatchWorkerSteps(proj, anim, pairs, batchEnd, subSteps = 4, learningRate = 0.055) {
    const total = anim.queue.length;
    try {
      if (GPUEngine?.getConfig().enabled) {
        GPUEngine.runTrainingKernel(1.4).catch(() => {});
      }
      for (let sub = 0; sub < subSteps; sub++) {
        if (!state.anim || state.anim !== anim) return;
        const shardResults = await computePool.runShards(
          'compute_grad_shard',
          pairs,
          (shardPairs) => ({
            layerSizes: proj.network.layerSizes.slice(),
            precisionBits: proj.precisionBits,
            masterWeights: proj.network.masterWeights,
            masterBiases: proj.network.masterBiases,
            shardPairs,
          })
        );
        if (!state.anim || state.anim !== anim) return;
        const { sumW, sumB, totalMse, totalCount } = sumWorkerGradientShards(shardResults);
        if (sumW && totalCount > 0) {
          proj.network.applyAccumulatedGradients(
            sumW,
            sumB,
            totalCount,
            learningRate,
            sub < subSteps - 1
          );
          if (sub === subSteps - 1) state.renderRevision += 1;
          anim.latestMse = totalMse / totalCount;
        }
      }

      if (state.anim === anim) {
        const nextQIdx = batchEnd < total ? batchEnd : total - 1;
        anim.syncedCompleted = batchEnd;
        anim.workerProgress = batchEnd / Math.max(1, total);
        proj.trainingProgress = {
          mode: 'batch',
          qIdx: nextQIdx,
          total,
          processedCount: batchEnd,
          mse: anim.latestMse,
        };
        updateSyncedCompletionUI(batchEnd, total);
        updateResumeButtonsUI(proj);
        if (!Array.isArray(proj.epochHistory)) proj.epochHistory = [];
        const stepSpan = Math.max(1, Math.floor(total / 8));
        if (batchEnd - (anim.lastChartSampledAt || 0) >= stepSpan || batchEnd >= total) {
          anim.lastChartSampledAt = batchEnd;
          recordEpochHistoryPoint(proj, anim.valQueue, anim.allVocab);
          renderSidebarOutputChart(proj);
        }
        persistProject(proj, false);
        writeSyncCheckpointSnapshot(false);
      }
    } catch (err) {
      if (state.anim === anim) {
        anim.workerError = err?.message || 'Batch worker training error';
      }
    } finally {
      if (state.anim === anim) {
        anim.workerPending = false;
      }
    }
  }

  /** Runs a balanced global consolidation pass using parallel gradient workers so all earlier examples stay accurate. */
  async function runMultiWorkerConsolidation(proj, queue, steps, learningRate, anim) {
    const total = queue.length;
    const sampleCap = Math.min(total, 240);
    const stride = Math.max(1, Math.floor(total / sampleCap));
    proj.network.resetAdamState();
    try {
      for (let st = 0; st < steps; st++) {
        if (!state.anim || state.anim !== anim) return;
        const offset = st % stride;
        const sample = [];
        for (let i = offset; i < total && sample.length < sampleCap; i += stride) {
          sample.push(queue[i]);
        }
        const shardResults = await computePool.runShards(
          'compute_grad_shard',
          sample,
          (shardPairs) => ({
            layerSizes: proj.network.layerSizes.slice(),
            precisionBits: proj.precisionBits,
            masterWeights: proj.network.masterWeights,
            masterBiases: proj.network.masterBiases,
            shardPairs,
          })
        );
        if (!state.anim || state.anim !== anim) return;
        const { sumW, sumB, totalMse, totalCount } = sumWorkerGradientShards(shardResults);
        if (sumW && totalCount > 0) {
          proj.network.applyAccumulatedGradients(
            sumW,
            sumB,
            totalCount,
            learningRate,
            st < steps - 1
          );
          if (st === steps - 1) state.renderRevision += 1;
          anim.latestMse = totalMse / totalCount;
          if ((st + 1) % 35 === 0 || st === steps - 1) {
            recordEpochHistoryPoint(proj, anim.valQueue, anim.allVocab);
          }
        }
      }
    } catch (err) {
      if (state.anim === anim) {
        anim.workerError = err?.message || 'Consolidation worker error';
      }
    } finally {
      if (state.anim === anim) {
        anim.workerPending = false;
      }
    }
  }

  async function runParallelWorkerValidation(proj, valQueue, allVocab, anim) {
    const workerCount = computePool.activeWorkerCount;
    updateComputePanelUI(`Validating ${valQueue.length} items on ${workerCount} CPU Workers · Synced 60fps`);

    try {
      const compactVocab = deduplicateVocab(allVocab);
      const shardResults = await computePool.runShards(
        'validate_shard',
        valQueue,
        (valShard) => ({
          layerSizes: proj.network.layerSizes.slice(),
          precisionBits: proj.precisionBits,
          masterWeights: proj.network.masterWeights,
          masterBiases: proj.network.masterBiases,
          valShard,
          vocab: compactVocab,
          outputCount: proj.outputCount,
          tolerance: proj.tolerance,
        })
      );

      if (!state.anim || state.anim !== anim) return;

      const mergedRows = [];
      let passed = 0;
      let sumRmse = 0;
      let rmseCount = 0;
      for (const s of shardResults) {
        mergedRows.push(...s.rows);
        passed += s.passed;
        sumRmse += s.sumRmse;
        rmseCount += s.rmseCount;
      }

      anim.workerResults = {
        rows: mergedRows,
        passed,
        avgRmse: rmseCount > 0 ? (sumRmse / rmseCount).toFixed(3) : '0.000',
      };
      anim.workerDone = true;
    } catch (err) {
      anim.workerError = err?.message || 'Validation failed';
      anim.workerDone = true;
    }
  }

  function startValidationSequence(proj, valPairs, allVocab) {
    const numWeightLayers = proj.network.layerSizes.length - 1;
    const isParallel = valPairs.length > 20;
    const forwardDur = isParallel
      ? Math.max(1400, numWeightLayers * 500)
      : valPairs.length > 1
        ? Math.max(1200, numWeightLayers * 420)
        : Math.max(1300, numWeightLayers * 450);

    const anim = {
      type: 'validate',
      mode: isParallel ? 'parallel' : 'interactive',
      phase: 'forward',
      startTime: performance.now(),
      queue: valPairs,
      vocab: deduplicateVocab(allVocab),
      qIdx: 0,
      forwardDur,
      results: [],
      workerDone: false,
      workerResults: null,
    };

    state.anim = anim;
    applyActiveQuestionToSidebar(
      proj,
      valPairs[0],
      0,
      valPairs.length,
      'validate',
      isParallel
        ? `Validating on ${computePool.activeWorkerCount} CPU workers`
        : 'Forward test pass'
    );

    if (isParallel) {
      runParallelWorkerValidation(proj, valPairs, allVocab, anim);
    } else {
      updateComputePanelUI(`Validating (${state.computeLoadCapPct}% Cap) · Fixed Slow Anim`);
    }
  }

  function finalizeValidationAndEnterTestingArea(proj, anim) {
    let rows;
    let passed;
    let avgRmse;

    if (anim.workerResults) {
      rows = anim.workerResults.rows;
      passed = anim.workerResults.passed;
      avgRmse = anim.workerResults.avgRmse;
    } else {
      rows = anim.results;
      passed = rows.filter((r) => r.isCorrect).length;
      const rmseVals = rows.map((r) => r.rmse).filter((v) => typeof v === 'number');
      avgRmse = rmseVals.length
        ? (rmseVals.reduce((a, b) => a + b, 0) / rmseVals.length).toFixed(3)
        : '0.000';
    }

    const modeLabels = {
      all: 'Train All & Validate All',
      'split-80-20': '80% Train / 20% Val',
      manual: 'Manual',
    };

    proj.validationReport = {
      total: rows.length,
      passed,
      avgRmse,
      tolerance: proj.tolerance,
      modeLabel: modeLabels[proj.validationSplit] || 'Validation',
      rows,
    };
    proj.inTestingArea = true;

    if (proj.uploadedSamples.length > 0) {
      const { trainPairs } = splitDatasetForValidation(proj.uploadedSamples, proj.validationSplit);
      const doneTrainBefore = trainPairs.length;
      const doneTestBefore = proj.uploadedSamples.length;
      renderDatasetSummary(proj, {
        doneTrainBefore,
        doneTestBefore,
        rolling: false,
        forceRebuild: true,
      });
    }

    const lastRow = rows.length > 0 ? rows[rows.length - 1] : null;
    const lastExpectedVec = lastRow?.expectedRaw
      ? roundVec(
          encodeTextToVector(lastRow.expectedRaw, proj.outputCount, { isTarget: true }).vector,
          3
        )
      : null;
    showPredictionResult({
      modeLabel: anim.workerError ? 'Testing Warning' : 'Testing Complete',
      predictedLabel: anim.workerError
        ? `Validation fallback error: ${anim.workerError}`
        : rows.length > 1
          ? `Validated ${passed} / ${rows.length} correct`
          : lastRow
            ? lastRow.predictedLabel
            : 'No validation samples available',
      rawVector: lastRow?.rawVector || roundVec(new Array(proj.outputCount).fill(0), 3),
      expectedVector: lastExpectedVec,
      inputRaw: lastRow?.inputRaw || '',
      expectedRaw: lastRow?.expectedRaw || '',
      hasExpected: Boolean(lastRow),
      isCorrect: rows.length > 1 ? passed === rows.length : lastRow ? lastRow.isCorrect : null,
      note: anim.workerError ? 'Returned cleanly to Testing Area' : 'Entered Testing Area',
    });

    renderValidationReport(proj);
    renderProjectSizePanel(proj);
    updateSegmentDashboardUI(proj);
    renderSidebarOutputChart(proj);
    state.anim = null;
    updateResumeButtonsUI(proj);
    setActionButtonsDisabled(false);
    updateComputePanelUI();
    persistProject(proj, true);
    drawNetwork();
    scrollToTestingArea();
  }

  function completeTrainingAndContinue(proj, bgOrAnim, now) {
    if (GPUEngine?.stopTrainingGpuPump) {
      GPUEngine.stopTrainingGpuPump();
    }
    const queue = bgOrAnim.queue || [];
    const valQueue = bgOrAnim.valQueue || [];
    const allVocab = bgOrAnim.allVocab || [];
    const autoTest = Boolean(proj.autoTestAfterTraining && proj.validationSplit !== 'manual' && valQueue.length > 0);

    proj.hasTrained = true;
    proj.trainingStatus = 'completed';
    mergeLearnedMemoryPairs(proj, queue);
    proj.trainingProgress = {
      mode: bgOrAnim.trainMode || bgOrAnim.mode,
      qIdx: Math.max(0, queue.length - 1),
      total: queue.length,
      processedCount: queue.length,
      mse: bgOrAnim.latestMse ?? null,
    };
    DB.clearSyncRecovery();
    if (bgOrAnim.type !== 'auto_adjust' && queue.length > 0) {
      recordEpochHistoryPoint(proj, valQueue, allVocab);
    }
    updateSyncedCompletionUI(queue.length, queue.length);
    renderProjectSizePanel(proj);
    renderProjectsList();
    updateSegmentDashboardUI(proj);
    updateWeightsPersistenceUI(proj);
    renderSidebarOutputChart(proj);
    persistProject(proj, true);

    if (state.bgTrain === bgOrAnim) {
      state.bgTrain = null;
    }

    if (autoTest) {
      startValidationSequence(proj, valQueue, allVocab);
      drawNetwork(now);
      scheduleAnimTick(state.anim);
      return;
    }

    if (proj.uploadedSamples.length > 0) {
      renderDatasetSummary(proj, {
        doneTrainBefore: queue.length,
        rolling: false,
        forceRebuild: true,
      });
    }

    const lastPair = queue[queue.length - 1];
    if (lastPair) {
      const afterRes = proj.network.forward(lastPair.inputVec);
      const decoded = decodeOutput(
        afterRes.output,
        deduplicateVocab(allVocab),
        lastPair.outputRaw,
        proj.outputCount,
        { tolerance: proj.tolerance }
      );

      proj.inTestingArea = true;
      renderValidationReport(proj);
      showPredictionResult({
        modeLabel: 'Training Complete',
        predictedLabel:
          queue.length > 1 ? `Trained ${queue.length} questions` : decoded.predictedLabel,
        rawVector: decoded.rawVector,
        expectedVector: roundVec(lastPair.targetVec, 3),
        inputRaw: lastPair.inputRaw,
        expectedRaw: lastPair.outputRaw,
        hasExpected: false,
        isCorrect: null,
        note: bgOrAnim.workerError ? `Note: ${bgOrAnim.workerError}` : 'Ready to Test & Download',
      });
    }

    state.bgTrain = null;
    state.anim = null;
    updateResumeButtonsUI(proj);
    setActionButtonsDisabled(false);
    updateSegmentDashboardUI(proj);
    renderSidebarOutputChart(proj);
    updateComputePanelUI();
    persistProject(proj, true);
    drawNetwork();
    scrollToTestingArea();
  }

  let pendingAnimTimerId = 0;
  let pendingAnimRafId = 0;

  function cancelScheduledAnimTick() {
    if (pendingAnimTimerId) {
      clearTimeout(pendingAnimTimerId);
      pendingAnimTimerId = 0;
    }
    if (pendingAnimRafId && typeof cancelAnimationFrame === 'function') {
      cancelAnimationFrame(pendingAnimRafId);
      pendingAnimRafId = 0;
    }
  }

  /**
   * Schedules the next phase check cleanly. When OffscreenCanvas runs on the dedicated
   * Animation CPU core, we avoid 60Hz main-thread RAF polling and only wake near phase
   * boundaries (~5-6 Hz) so Kaggle / host CPUs stay free for compute.
   */
  function scheduleAnimTick(anim) {
    cancelScheduledAnimTick();
    if (!anim) return;
    if (!animEngine.isDedicatedThread) {
      pendingAnimRafId = requestAnimationFrame(runAnimationLoop);
      return;
    }
    const nowMs = performance.now();
    let phaseDur = 1200;
    if (anim.type === 'chatbot_train' || anim.type === 'chatbot_test') {
      phaseDur =
        anim.phase === 'predict'
          ? anim.predictDur
          : anim.phase === 'penalize'
            ? anim.penalizeDur
            : anim.correctDur;
    } else {
      phaseDur = anim.phase === 'forward' ? anim.forwardDur : anim.backwardDur;
    }
    const remaining = Math.max(18, Math.ceil((phaseDur || 1200) - (nowMs - anim.startTime)) + 4);
    const waitMs = Math.min(anim.workerPending ? 90 : 180, remaining);
    pendingAnimTimerId = setTimeout(() => {
      pendingAnimTimerId = 0;
      runAnimationLoop(performance.now());
    }, waitMs);
  }

  // Dedicated Fixed Slow Animation Engine — decoupled from background compute speed
  function runAnimationLoop(now) {
    cancelScheduledAnimTick();
    const proj = getActiveProject();
    if (!state.anim || !proj) {
      if (isChatbotProject(proj)) {
        drawChatbotCanvas();
      } else {
        drawNetwork();
      }
      return;
    }

    const anim = state.anim;
    if (anim.type === 'chatbot_train') {
      runChatbotAnimTick(proj, anim, now);
      return;
    }
    if (anim.type === 'chatbot_test') {
      runChatbotTestTick(proj, anim, now);
      return;
    }
    const elapsed = now - anim.startTime;

    if (anim.phase === 'forward') {
      if (elapsed >= anim.forwardDur) {
        if (anim.type === 'test') {
          const outRes = proj.network.forward(anim.testInputVec);
          const decoded = decodeOutput(
            outRes.output,
            anim.vocab,
            anim.expectedRaw,
            proj.outputCount,
            { tolerance: proj.tolerance }
          );
          const expectedVec = anim.expectedRaw
            ? roundVec(
                encodeTextToVector(anim.expectedRaw, proj.outputCount, { isTarget: true }).vector,
                3
              )
            : null;
          let extraNote = '';
          let predDisplay = decoded.predictedLabel;
          if (proj.projectType === 'image-compress') {
            const cmp = computeCompressionMetrics(
              proj.network,
              anim.testInputVec,
              outRes.output,
              outRes.activations
            );
            predDisplay = `Compressed ${cmp.ratio}x (${cmp.savedPct}% saved) · PSNR ${cmp.psnr} dB`;
            extraNote = `Bottleneck [${cmp.latentCode.join(', ')}]`;
          }
          proj.inTestingArea = true;
          state.chartTab = 'output';
          renderValidationReport(proj);
          showPredictionResult({
            modeLabel: proj.projectType === 'image-compress' ? 'Compression Result' : 'Test Result',
            predictedLabel: predDisplay,
            rawVector: decoded.rawVector,
            expectedVector: expectedVec,
            inputRaw: inputField.value.trim(),
            expectedRaw: anim.expectedRaw,
            hasExpected: decoded.hasExpected,
            isCorrect: decoded.isCorrect,
            note: extraNote || undefined,
          });
          state.anim = null;
          setActionButtonsDisabled(false);
          updateComputePanelUI();
          persistProject(proj, true);
          drawNetwork();
          scrollToTestingArea();
          return;
        }

        if (anim.type === 'validate') {
          if (anim.mode === 'parallel') {
            if (anim.workerDone) {
              finalizeValidationAndEnterTestingArea(proj, anim);
              return;
            }
            anim.qIdx = Math.min(
              anim.queue.length - 1,
              anim.qIdx + Math.max(1, Math.floor(anim.queue.length / 18))
            );
            anim.startTime = now;
            applyActiveQuestionToSidebar(
              proj,
              anim.queue[anim.qIdx],
              anim.qIdx,
              anim.queue.length,
              'validate',
              `Validating on ${computePool.activeWorkerCount} CPU workers...`
            );
            drawNetwork(now);
            scheduleAnimTick(anim);
            return;
          }

          const curPair = anim.queue[anim.qIdx];
          const outRes = proj.network.forward(curPair.inputVec);
          const decoded = decodeOutput(
            outRes.output,
            anim.vocab,
            curPair.outputRaw,
            proj.outputCount,
            { tolerance: proj.tolerance }
          );
          anim.results.push({
            origIdx: curPair.origIdx,
            inputRaw: curPair.inputRaw,
            expectedRaw: curPair.outputRaw,
            predictedLabel: decoded.predictedLabel,
            rawVector: decoded.rawVector,
            rmse: decoded.rmse,
            isCorrect: Boolean(decoded.isCorrect),
          });

          if (anim.qIdx + 1 < anim.queue.length) {
            anim.qIdx += 1;
            anim.startTime = now;
            applyActiveQuestionToSidebar(
              proj,
              anim.queue[anim.qIdx],
              anim.qIdx,
              anim.queue.length,
              'validate'
            );
          } else {
            finalizeValidationAndEnterTestingArea(proj, anim);
            return;
          }
          drawNetwork(now);
          scheduleAnimTick(anim);
          return;
        }

        // Auto-Adjust Segment Epoch Forward -> Backward transition
        if (anim.type === 'auto_adjust') {
          anim.phase = 'backward';
          anim.startTime = now;
          anim.workerPending = true;
          dispatchAutoAdjustEpoch(proj, anim);
          drawNetwork(now);
          scheduleAnimTick(anim);
          return;
        }

        // Fixed calm skippable animation reads live state directly from independent Background Training System
        anim.phase = 'backward';
        anim.startTime = now;
        if (anim.type === 'train' && anim.decoupled) {
          const bg = state.bgTrain;
          if (!bg || bg.done || bg.id !== anim.bgId) {
            drawNetwork(now);
            return;
          }
          const curIdx = Math.min(Math.max(0, bg.queue.length - 1), Math.max(0, bg.liveIndex || 0));
          const curPair = bg.samplePair || bg.queue[curIdx];
          if (curPair) {
            const doneNow = bg.processedCount || 0;
            const tot = Math.max(1, bg.total || bg.queue.length);
            const pct = Math.round((doneNow / tot) * 100);
            const capLbl = state.computeLoadCapPct >= 95 ? '100% Push' : '70% Cap';
            const spdLbl = state.trainingSpeed === 'max' ? 'MAX' : `${state.trainingSpeed}x`;
            showPredictionResult(
              {
                modeLabel: `Live Anim #${curIdx + 1}/${tot} (${pct}%)`,
                predictedLabel: `"${curPair.inputRaw}" → "${curPair.outputRaw}"`,
                rawVector: roundVec(proj.network.forward(curPair.inputVec).output, 3),
                hasExpected: false,
                isCorrect: null,
                note: `${bg.stageLabel || 'Training'} (${capLbl} · ${spdLbl} · Skipped ${anim.skippedCount || 0})`,
              },
              false
            );
          }
          drawNetwork(now);
          scheduleAnimTick(anim);
          return;
        }

        if (anim.mode === 'interactive') {
          const curPair = anim.queue[anim.qIdx];
          let replayPairs = selectBoundedReplay(anim.queue, anim.qIdx, 10, 10);
          if (anim.priorReplay && anim.priorReplay.length > 0) {
            replayPairs = replayPairs.concat(anim.priorReplay.slice(0, 8));
          }
          anim.workerPending = true;
          if (GPUEngine?.getConfig().enabled) {
            GPUEngine.runTrainingKernel(1.1).catch(() => {});
          }

          computePool
            .runTask('train_question', {
              layerSizes: proj.network.layerSizes.slice(),
              precisionBits: proj.precisionBits,
              masterWeights: proj.network.masterWeights,
              masterBiases: proj.network.masterBiases,
              adamState: proj.network.exportAdamState(),
              curPair,
              replayPairs,
              epochs: anim.qIdx === 0 && anim.queue.length > 1 ? 2 : anim.epochsPerQuestion,
            })
            .then((res) => {
              if (state.anim === anim) {
                applyWorkerNetworkState(proj, res);
                anim.latestMse = res.mse;
                const doneCount = anim.qIdx + 1;
                anim.syncedCompleted = doneCount;
                const nextIdx = doneCount < anim.queue.length ? doneCount : anim.qIdx;
                proj.trainingProgress = {
                  mode: 'interactive',
                  qIdx: nextIdx,
                  total: anim.queue.length,
                  processedCount: doneCount,
                  mse: res.mse,
                };
                updateSyncedCompletionUI(doneCount, anim.queue.length);
                updateResumeButtonsUI(proj);
                const interactiveSpan = Math.max(1, Math.floor(anim.queue.length / 5));
                if (
                  doneCount - (anim.lastChartSampledAt || 0) >= interactiveSpan ||
                  doneCount >= anim.queue.length
                ) {
                  anim.lastChartSampledAt = doneCount;
                  recordEpochHistoryPoint(proj, anim.valQueue, anim.allVocab);
                  renderSidebarOutputChart(proj);
                }
                persistProject(proj, false);
                writeSyncCheckpointSnapshot(false);
              }
            })
            .catch((err) => {
              if (state.anim === anim) {
                anim.workerError = err?.message || 'Worker training error';
              }
            })
            .finally(() => {
              if (state.anim === anim) {
                anim.workerPending = false;
              }
            });

          showPredictionResult(
            {
              modeLabel: `Training ${anim.qIdx + 1} / ${anim.queue.length}`,
              predictedLabel: `"${curPair.inputRaw}" → "${curPair.outputRaw}"`,
              rawVector: roundVec(proj.network.forward(curPair.inputVec).output, 3),
              hasExpected: false,
              isCorrect: null,
              note: `CPU worker training · Anim 60fps`,
            },
            false
          );
        } else {
          // Parallel lockstep micro-batch mode (> 100 items): workers & animation stay synced on every batch
          const batchEnd = Math.min(anim.queue.length, anim.qIdx + anim.batchSize);
          const curBatch = anim.queue.slice(anim.qIdx, batchEnd);
          let replayPairs = selectBoundedReplay(anim.queue, anim.qIdx, 8, 12);
          if (anim.priorReplay && anim.priorReplay.length > 0) {
            replayPairs = replayPairs.concat(anim.priorReplay.slice(0, 8));
          }
          const curPair = anim.queue[anim.qIdx];
          anim.batchEnd = batchEnd;
          anim.workerPending = true;

          runBatchWorkerSteps(proj, anim, curBatch.concat(replayPairs), batchEnd, 4, 0.055);

          const pct = Math.round((anim.qIdx / Math.max(1, anim.queue.length)) * 100);
          showPredictionResult(
            {
              modeLabel: `Training ${anim.qIdx + 1}–${batchEnd} / ${anim.queue.length}`,
              predictedLabel: `"${curPair.inputRaw}" → "${curPair.outputRaw}"`,
              rawVector: roundVec(proj.network.forward(curPair.inputVec).output, 3),
              hasExpected: false,
              isCorrect: null,
              note: `${computePool.activeWorkerCount} CPU Workers · Synced ${pct}%`,
            },
            false
          );
        }
      }
    } else if (anim.phase === 'backward') {
      if (elapsed >= anim.backwardDur) {
        if (anim.type === 'auto_adjust') {
          if (anim.workerPending) {
            drawNetwork(now);
            scheduleAnimTick(anim);
            return;
          }
          if (anim.epoch < anim.totalEpochs) {
            anim.epoch += 1;
            anim.phase = 'forward';
            anim.startTime = now;
            showPredictionResult(
              {
                modeLabel: `Auto-Adjust Epoch ${anim.epoch} / ${anim.totalEpochs}`,
                predictedLabel: `Segment [${proj.network.layerSizes.join('-')}]`,
                rawVector: roundVec(
                  proj.network.forward(anim.queue[anim.epoch % anim.queue.length].inputVec).output,
                  3
                ),
                hasExpected: false,
                isCorrect: null,
                note: anim.latestEval
                  ? `Acc ${anim.latestEval.accuracyPct}% · MSE ${anim.latestEval.mse.toFixed(4)}`
                  : 'Training adjusted segment...',
              },
              false
            );
          } else {
            finalizeAutoAdjustTraining(proj, anim, now);
            return;
          }
          drawNetwork(now);
          scheduleAnimTick(anim);
          return;
        }

        if (anim.type === 'train' && anim.decoupled) {
          const bg = state.bgTrain;
          if (!bg || bg.done || bg.id !== anim.bgId) {
            drawNetwork(now);
            return;
          }
          anim.visualCycle = (anim.visualCycle || 0) + 1;
          const prevIdx = anim.lastVisualIdx ?? anim.qIdx ?? 0;
          const liveIdx = Math.min(Math.max(0, bg.queue.length - 1), Math.max(0, bg.liveIndex || 0));
          // Animation skips already-completed items to jump directly onto what is executing RIGHT NOW
          if (liveIdx > prevIdx + 1) {
            anim.skippedCount = (anim.skippedCount || 0) + (liveIdx - prevIdx - 1);
          }
          anim.lastVisualIdx = liveIdx;
          anim.qIdx = liveIdx;
          anim.phase = 'forward';
          anim.startTime = now;
          const displayPair = bg.samplePair || bg.queue[liveIdx];
          const tot = Math.max(1, bg.total || bg.queue.length);
          const pct = Math.round(((bg.processedCount || 0) / tot) * 100);
          const capLbl = state.computeLoadCapPct >= 95 ? '100% Push' : '70% Cap';
          if (displayPair) {
            applyActiveQuestionToSidebar(
              proj,
              displayPair,
              liveIdx,
              tot,
              'train',
              `${bg.stageLabel || 'Live'} (${capLbl} · ${pct}%) · Calm Skippable Anim (${anim.skippedCount || 0} skipped)`
            );
          }
          drawNetwork(now);
          scheduleAnimTick(anim);
          return;
        }

        if (anim.workerPending) {
          drawNetwork(now);
          scheduleAnimTick(anim);
          return;
        }

        const nextIdx =
          anim.mode === 'batch' ? (anim.batchEnd ?? anim.qIdx + anim.batchSize) : anim.qIdx + 1;

        if (nextIdx < anim.queue.length) {
          anim.qIdx = nextIdx;
          anim.phase = 'forward';
          anim.startTime = now;
          const pct = Math.round((anim.qIdx / Math.max(1, anim.queue.length)) * 100);
          applyActiveQuestionToSidebar(
            proj,
            anim.queue[anim.qIdx],
            anim.qIdx,
            anim.queue.length,
            'train',
            anim.mode === 'batch'
              ? `${computePool.activeWorkerCount} CPU Workers · Synced ${pct}%`
              : 'Forward pass'
          );
        } else {
          if (anim.queue.length > 1 && !anim.consolidated) {
            anim.consolidated = true;
            anim.workerPending = true;
            const consolidationSet =
              anim.consolidationExtra && anim.consolidationExtra.length > 0
                ? anim.queue.concat(anim.consolidationExtra)
                : anim.queue;
            if (consolidationSet.length <= 35) {
              computePool
                .runTask('train_shard', {
                  layerSizes: proj.network.layerSizes.slice(),
                  precisionBits: proj.precisionBits,
                  masterWeights: proj.network.masterWeights,
                  masterBiases: proj.network.masterBiases,
                  adamState: proj.network.exportAdamState(),
                  resetAdam: !anim.keepExistingWeights,
                  shardPairs: consolidationSet,
                  epochs: 360,
                  learningRate: anim.keepExistingWeights ? 0.05 : 0.068,
                })
                .then((res) => {
                  if (state.anim === anim) {
                    applyWorkerNetworkState(proj, res);
                  }
                })
                .catch((err) => {
                  if (state.anim === anim) {
                    anim.workerError = err?.message || 'Consolidation error';
                  }
                })
                .finally(() => {
                  if (state.anim === anim) {
                    anim.workerPending = false;
                  }
                });
            } else {
              runMultiWorkerConsolidation(
                proj,
                consolidationSet,
                140,
                anim.keepExistingWeights ? 0.05 : 0.065,
                anim
              );
            }
            drawNetwork(now);
            scheduleAnimTick(anim);
            return;
          }

          completeTrainingAndContinue(proj, anim, now);
          return;
        }
      }
    }

    drawNetwork(now);
    scheduleAnimTick(anim);
  }

  /**
   * Builds progressive multi-cycle N-gram training units (Cycles 1->2->3->...->Full Sentence / Unlimited).
   * Cycle 1 trains 1-word predictions; Cycle 2 uses 2 words (Bigram); ... Cycle K uses K prev words up to full context.
   */
  function buildChatbotTrainingUnits(segments, orderPlan) {
    const total = segments.length;
    if (total === 0) return { mode: 'word_step', units: [], plan: orderPlan };

    let maxSegLen = 5;
    for (let i = 0; i < total; i++) {
      const len = segments[i]?.tokens?.length || 0;
      if (len > maxSegLen) maxSegLen = len;
    }

    const plan =
      orderPlan && Array.isArray(orderPlan.cycles)
        ? orderPlan
        : resolveNgramCyclePlan(orderPlan || 'unlimited', true, maxSegLen);
    const cycles = plan.cycles;
    const cascadeBelow = plan.progressive;
    const isUnlimited = Boolean(plan.isUnlimited);

    if (total <= 8) {
      const units = [];
      for (let c = 0; c < cycles.length; c++) {
        const cycleOrder = cycles[c];
        for (let s = 0; s < total; s++) {
          const seg = segments[s];
          const toks = seg.tokens || [];
          const effOrder = Number.isFinite(cycleOrder) ? cycleOrder : toks.length;
          for (let t = 1; t < toks.length; t++) {
            const start = Math.max(0, t - effOrder);
            units.push({
              segIdx: s,
              segObj: seg,
              targetOrder: cycleOrder,
              isUnlimited,
              cascadeBelow,
              cycleIdx: c,
              totalCycles: cycles.length,
              prefixTokens: toks.slice(start, t),
              targetToken: toks[t],
            });
          }
        }
      }
      return { mode: 'word_step', units, plan };
    }

    if (total <= 60) {
      const units = [];
      for (let c = 0; c < cycles.length; c++) {
        const cycleOrder = cycles[c];
        for (let s = 0; s < total; s++) {
          units.push({
            segIdx: s,
            segObj: segments[s],
            targetOrder: cycleOrder,
            isUnlimited,
            cascadeBelow,
            cycleIdx: c,
            totalCycles: cycles.length,
            tokens: segments[s].tokens,
          });
        }
      }
      return { mode: 'segment_step', units, plan };
    }

    const batchesPerCycle = Math.max(4, Math.floor(84 / Math.max(1, cycles.length)));
    const batchSize = Math.min(80, Math.max(6, Math.ceil(total / batchesPerCycle)));
    const units = [];
    for (let c = 0; c < cycles.length; c++) {
      const cycleOrder = cycles[c];
      for (let start = 0; start < total; start += batchSize) {
        const end = Math.min(total, start + batchSize);
        units.push({
          startIdx: start,
          endIdx: end,
          segIdx: end - 1,
          targetOrder: cycleOrder,
          isUnlimited,
          cascadeBelow,
          cycleIdx: c,
          totalCycles: cycles.length,
          segments: segments.slice(start, end),
        });
      }
    }
    return { mode: 'batch_step', units, plan };
  }

  /** Shows single chatbot prediction step inside sidebar result box & main screen stage. */
  function showChatbotPredictionBox(proj, info) {
    proj.lastResult = info;
    if (cbPredBox) {
      cbPredBox.hidden = false;
      cbPredMode.textContent = info.modeLabel || 'Next Word';
      cbPredText.textContent = info.predictedLabel || '';
      cbPredCandidates.textContent = info.note || '';
      if (info.hasExpected && info.isCorrect !== null) {
        cbPredBadge.hidden = false;
        cbPredBadge.className = `status-badge ${info.isCorrect ? 'correct' : 'incorrect'}`;
        cbPredBadge.textContent = info.isCorrect ? 'Right Word' : 'Penalized & Fixed';
      } else {
        cbPredBadge.hidden = true;
      }
    }
  }

  /** Completes a Chatbot multi-pass training session immediately once independent background finishes. */
  function finalizeChatbotTraining(proj, bgOrAnim) {
    if (GPUEngine?.stopTrainingGpuPump) {
      GPUEngine.stopTrainingGpuPump();
    }
    const model = proj.chatbotModel;
    proj.hasTrained = true;
    proj.trainingStatus = 'completed';
    proj.trainingProgress = {
      mode: 'chatbot',
      passIdx: (bgOrAnim.totalPasses || 1) - 1,
      totalPasses: bgOrAnim.totalPasses || 1,
      segIdx: Math.max(0, proj.chatbotSegments.length - 1),
      total: bgOrAnim.totalGlobalSteps || 0,
      processedCount: bgOrAnim.totalGlobalSteps || 0,
    };
    DB.clearSyncRecovery();

    const segLen = proj.chatbotSegments.length;
    renderChatbotSegmentsWindow(proj, {
      doneBefore: segLen,
      penalizedSet: bgOrAnim.penalizedSegs || new Set(),
      rolling: false,
      forceRebuild: true,
    });
    updateChatbotProgressUI(bgOrAnim.totalGlobalSteps || 0, bgOrAnim.totalGlobalSteps || 0);

    const acc = model.getAccuracyPct();
    const summary = model.getModelSummary(proj.chatbotSegments);
    const learnedMax = Math.max(summary.activeLearnedOrder || 0, summary.contextWindow || 0, 1);
    const maxWinLabel = summary.isUnlimitedGrams
      ? `∞ Unlimited (trained up to ${learnedMax}-G)`
      : `${summary.contextWindow} prev words`;
    const windowStr =
      summary.progressive && (summary.isUnlimitedGrams || summary.contextWindow > 1)
        ? `${maxWinLabel} (Progressive 1→Full)`
        : maxWinLabel;
    proj.chatbotChatLog.push({
      role: 'bot',
      text: `Training finished (${segLen} segments, ${bgOrAnim.totalPasses || 1} passes) · Context: ${windowStr} · Tokens: ${summary.segmentTokenCount} total (${summary.vocabTokens} vocab, ${summary.totalTransitions} links) · Accuracy: ${acc}%.`,
    });
    renderChatbotChatLog(proj);

    // Update top I/O display with final verified Unlimited vs Bigram vs Trigram sentence match
    const lastSegIdx = bgOrAnim.liveIndex ?? bgOrAnim.bgSegIdx ?? 0;
    const refSeg = proj.chatbotSegments[Math.min(segLen - 1, Math.max(0, lastSegIdx))] || proj.chatbotSegments[0];
    if (refSeg) {
      const qStr = refSeg.questionText || refSeg.tokens?.[0] || '-';
      const expStr = refSeg.targetText || refSeg.text || '-';
      const ev = model.evaluatePromptWithGrams(qStr, expStr);
      updateChatbotTopIoDisplay({
        question: ev.questionText || qStr,
        bigram: ev.bigramText,
        trigram: ev.trigramText,
        generated: ev.unlimitedText,
        expected: ev.expectedText || expStr,
        exactMatch: ev.exactMatch,
        badgeText: ev.exactMatch ? 'This is the sentence · Correct ✓' : 'Trained · Click Generate Reply to inspect',
      });
    }

    showChatbotPredictionBox(proj, {
      modeLabel: 'Training Complete',
      predictedLabel: `Context: ${maxWinLabel} · Tokens: ${summary.segmentTokenCount} (${summary.vocabTokens} vocab)`,
      rawVector: [],
      hasExpected: true,
      isCorrect: true,
      note: `Accuracy ${acc}% · Reply up to ${summary.maxReplyTokens} tokens · ${model.penaltyCount} penalties fixed`,
    });

    state.bgTrain = null;
    state.anim = null;
    setActionButtonsDisabled(false);
    updateResumeButtonsUI(proj);
    updateWeightsPersistenceUI(proj);
    renderChatbotDashboardUI(proj, 'Training complete · Token weights saved cumulatively');
    renderProjectsList();
    persistProject(proj, true);
    drawChatbotCanvas();
  }

  /** Averages trained shard parameters (FedAvg) returned by parallel worker pool cleanly without 6 round-trips. */
  function mergeWorkerTrainedShards(proj, shardResults, bg) {
    let totW = 0;
    for (let i = 0; i < shardResults.length; i++) {
      if (shardResults[i] && shardResults[i].processed > 0) totW += shardResults[i].processed;
    }
    if (totW <= 0) return;
    const first = shardResults.find((s) => s && s.processed > 0 && Array.isArray(s.masterWeights));
    if (!first) return;
    const avgW = first.masterWeights.map((m) => m.map((r) => new Array(r.length).fill(0)));
    const avgB = first.masterBiases.map((v) => new Array(v.length).fill(0));
    let wMse = 0;
    for (let sIdx = 0; sIdx < shardResults.length; sIdx++) {
      const sr = shardResults[sIdx];
      if (!sr || sr.processed <= 0 || !sr.masterWeights) continue;
      const frac = sr.processed / totW;
      wMse += (sr.avgMse || 0) * frac;
      for (let l = 0; l < avgW.length; l++) {
        for (let j = 0; j < avgW[l].length; j++) {
          avgB[l][j] += sr.masterBiases[l][j] * frac;
          for (let i = 0; i < avgW[l][j].length; i++) {
            avgW[l][j][i] += sr.masterWeights[l][j][i] * frac;
          }
        }
      }
    }
    proj.network.masterWeights = avgW;
    proj.network.masterBiases = avgB;
    if (first.adamState) proj.network.importAdamState(first.adamState);
    proj.network.applyPrecision(proj.precisionBits);
    bg.latestMse = wMse;
    state.renderRevision += 1;
  }

  /** Runs independent Neural Network background training at selected Speed + Batch Size across both GPUs + CPU workers. */
  async function runMaxSpeedNnBackgroundLoop(proj, bg) {
    const queue = bg.queue || [];
    const total = queue.length;
    if (total === 0) {
      bg.done = true;
      bg.active = false;
      completeTrainingAndContinue(proj, bg, performance.now());
      return;
    }

    let finishedCleanly = false;
    try {
      GPUEngine?.startTrainingGpuPump?.({ loadCapPct: state.computeLoadCapPct });

      if (total === 1) {
        const curPair = queue[0];
        bg.samplePair = curPair;
        bg.stageLabel = 'Single-Item Deep Fit';
        const cfg = resolveSpeedAndBatch(1);
        const epochs = cfg.speedKey === '1' ? 60 : 90;
        const cudaRes = await GPUEngine?.trainNnBatchOnServerGpus?.({
          layerSizes: proj.network.layerSizes.slice(),
          precisionBits: proj.precisionBits,
          masterWeights: proj.network.masterWeights,
          masterBiases: proj.network.masterBiases,
          adamState: proj.network.exportAdamState(),
          pairs: [curPair].concat(bg.priorReplay || []),
          learningRate: 0.06,
          steps: Math.min(12, Math.max(4, Math.round(epochs / 8))),
        });
        if (!state.bgTrain || state.bgTrain !== bg) return;
        if (cudaRes?.available) {
          applyWorkerNetworkState(proj, cudaRes);
          bg.latestMse = cudaRes.mse;
        } else {
          const res = await computePool.runTask('train_question', {
            layerSizes: proj.network.layerSizes.slice(),
            precisionBits: proj.precisionBits,
            masterWeights: proj.network.masterWeights,
            masterBiases: proj.network.masterBiases,
            adamState: proj.network.exportAdamState(),
            curPair,
            replayPairs: bg.priorReplay || [],
            epochs,
          });
          if (!state.bgTrain || state.bgTrain !== bg) return;
          applyWorkerNetworkState(proj, res);
          bg.latestMse = res.mse;
        }
        bg.processedCount = 1;
        bg.liveIndex = 0;
        bg.cyclesDone = 1;
        proj.trainingProgress = { mode: bg.mode, qIdx: 0, total: 1, processedCount: 1, mse: bg.latestMse };
        updateSyncedCompletionUI(1, 1);
        recordEpochHistoryPoint(proj, bg.valQueue, bg.allVocab);
        renderSidebarOutputChart(proj);
        finishedCleanly = true;
        return;
      }

      let cursor = Math.max(0, bg.processedCount || 0);
      if (cursor >= total) cursor = 0;
      let lastUiFlushAt = 0;
      let lastTurnYieldAt = performance.now();

      while (cursor < total) {
        if (!state.bgTrain || state.bgTrain !== bg) return;
        const cfg = resolveSpeedAndBatch(total);
        const batchEnd = Math.min(total, cursor + cfg.nnBatchSize);
        const curBatch = queue.slice(cursor, batchEnd);
        let replayPairs = selectBoundedReplay(queue, cursor, 8, 12);
        if (bg.priorReplay && bg.priorReplay.length > 0) {
          replayPairs = replayPairs.concat(bg.priorReplay.slice(0, 8));
        }
        const combinedBatch = curBatch.concat(replayPairs);
        bg.stageLabel = `Stage 1/2 · Batch ${cursor + 1}-${batchEnd}/${total} (${cfg.speedKey === 'max' ? 'MAX' : `${cfg.speedMult}x`})`;

        // Try direct Dual-GPU PyTorch CUDA training simultaneously across selected GPUs first
        const cudaRes = await GPUEngine?.trainNnBatchOnServerGpus?.({
          layerSizes: proj.network.layerSizes.slice(),
          precisionBits: proj.precisionBits,
          masterWeights: proj.network.masterWeights,
          masterBiases: proj.network.masterBiases,
          adamState: proj.network.exportAdamState(),
          pairs: combinedBatch,
          learningRate: 0.055,
          steps: cfg.innerSteps,
        });
        if (!state.bgTrain || state.bgTrain !== bg) return;

        if (cudaRes?.available) {
          applyWorkerNetworkState(proj, cudaRes);
          bg.latestMse = cudaRes.mse;
          bg.cyclesDone = (bg.cyclesDone || 0) + cfg.innerSteps;
        } else {
          // Single parallel FedAvg worker shard call per batch (avoids 6x serialized round-trips)
          const shardResults = await computePool.runShards(
            'train_shard',
            combinedBatch,
            (shardPairs, _start, wIdx) => ({
              workerId: wIdx,
              layerSizes: proj.network.layerSizes.slice(),
              precisionBits: proj.precisionBits,
              masterWeights: proj.network.masterWeights,
              masterBiases: proj.network.masterBiases,
              adamState: proj.network.exportAdamState(),
              resetAdam: false,
              shardPairs,
              epochs: cfg.innerSteps,
              learningRate: 0.058,
            })
          );
          if (!state.bgTrain || state.bgTrain !== bg) return;
          mergeWorkerTrainedShards(proj, shardResults, bg);
          bg.cyclesDone = (bg.cyclesDone || 0) + cfg.innerSteps;
        }

        cursor = batchEnd;
        bg.processedCount = batchEnd;
        bg.liveIndex = batchEnd - 1;
        bg.samplePair = curBatch[curBatch.length - 1] || queue[bg.liveIndex];
        proj.trainingProgress = {
          mode: bg.mode,
          qIdx: bg.liveIndex,
          total,
          processedCount: batchEnd,
          mse: bg.latestMse,
        };

        const nowMs = performance.now();
        if (nowMs - lastUiFlushAt >= 200 || batchEnd >= total) {
          lastUiFlushAt = nowMs;
          updateSyncedCompletionUI(batchEnd, total);
          updateResumeButtonsUI(proj);
          if (!Array.isArray(proj.epochHistory)) proj.epochHistory = [];
          const stepSpan = Math.max(1, Math.floor(total / 8));
          if (batchEnd - (bg.lastChartSampledAt || 0) >= stepSpan || batchEnd >= total) {
            bg.lastChartSampledAt = batchEnd;
            recordEpochHistoryPoint(proj, bg.valQueue, bg.allVocab);
            renderSidebarOutputChart(proj);
          }
          persistProject(proj, false);
          writeSyncCheckpointSnapshot(false);
        }

        if (cfg.yieldMs > 0) {
          await new Promise((r) => setTimeout(r, cfg.yieldMs));
          lastTurnYieldAt = performance.now();
        } else if (nowMs - lastTurnYieldAt >= 22) {
          await new Promise((r) => setTimeout(r, 0));
          lastTurnYieldAt = performance.now();
        }
      }

      if (total > 1 && !bg.consolidated && state.bgTrain === bg) {
        bg.consolidated = true;
        bg.stageLabel = 'Stage 2/2 · Global Consolidation';
        const cfg = resolveSpeedAndBatch(total);
        const consolidationSet =
          bg.consolidationExtra && bg.consolidationExtra.length > 0
            ? queue.concat(bg.consolidationExtra)
            : queue;
        const consolSteps = cfg.speedKey === 'max' ? 10 : cfg.speedKey === '4' ? 8 : 5;
        const cudaConsol = await GPUEngine?.trainNnBatchOnServerGpus?.({
          layerSizes: proj.network.layerSizes.slice(),
          precisionBits: proj.precisionBits,
          masterWeights: proj.network.masterWeights,
          masterBiases: proj.network.masterBiases,
          adamState: proj.network.exportAdamState(),
          pairs: consolidationSet.slice(0, 512),
          learningRate: bg.keepExistingWeights ? 0.05 : 0.065,
          steps: consolSteps,
        });
        if (!state.bgTrain || state.bgTrain !== bg) return;
        if (cudaConsol?.available) {
          applyWorkerNetworkState(proj, cudaConsol);
          bg.latestMse = cudaConsol.mse;
        } else if (consolidationSet.length <= 35) {
          const res = await computePool.runTask('train_shard', {
            layerSizes: proj.network.layerSizes.slice(),
            precisionBits: proj.precisionBits,
            masterWeights: proj.network.masterWeights,
            masterBiases: proj.network.masterBiases,
            adamState: proj.network.exportAdamState(),
            resetAdam: !bg.keepExistingWeights,
            shardPairs: consolidationSet,
            epochs: cfg.speedKey === '1' ? 120 : 220,
            learningRate: bg.keepExistingWeights ? 0.05 : 0.068,
          });
          if (!state.bgTrain || state.bgTrain !== bg) return;
          applyWorkerNetworkState(proj, res);
          bg.latestMse = res.avgMse;
        } else {
          const shardResults = await computePool.runShards(
            'train_shard',
            consolidationSet.slice(0, Math.min(consolidationSet.length, 480)),
            (shardPairs, _start, wIdx) => ({
              workerId: wIdx,
              layerSizes: proj.network.layerSizes.slice(),
              precisionBits: proj.precisionBits,
              masterWeights: proj.network.masterWeights,
              masterBiases: proj.network.masterBiases,
              adamState: proj.network.exportAdamState(),
              resetAdam: false,
              shardPairs,
              epochs: consolSteps * 4,
              learningRate: bg.keepExistingWeights ? 0.05 : 0.062,
            })
          );
          if (!state.bgTrain || state.bgTrain !== bg) return;
          mergeWorkerTrainedShards(proj, shardResults, bg);
        }
        bg.cyclesDone = (bg.cyclesDone || 0) + 1;
      }

      if (state.bgTrain === bg) {
        finishedCleanly = true;
      }
    } catch (err) {
      if (state.bgTrain === bg) {
        bg.workerError = err?.message || 'Background training error';
        finishedCleanly = true;
      }
    } finally {
      if (GPUEngine?.stopTrainingGpuPump) {
        GPUEngine.stopTrainingGpuPump();
      }
      if (finishedCleanly && state.bgTrain === bg) {
        bg.done = true;
        bg.active = false;
        completeTrainingAndContinue(proj, bg, performance.now());
      }
    }
  }

  /** Runs independent Token Chatbot background training across GPU+CPU workers at user-chosen Speed + Batch Size. */
  async function runMaxSpeedChatbotBackgroundLoop(proj, bg) {
    const units = bg.units || [];
    const totalPasses = Math.max(1, bg.totalPasses || 1);
    let finishedCleanly = false;

    try {
      GPUEngine?.startTrainingGpuPump?.({ loadCapPct: state.computeLoadCapPct });
      let lastDashTime = 0;
      let lastTurnYieldAt = performance.now();

      for (let p = bg.passIdx || 0; p < totalPasses; p++) {
        const startU = p === (bg.passIdx || 0) ? (bg.unitIdx || 0) : 0;
        let u = startU;
        while (u < units.length) {
          if (!state.bgTrain || state.bgTrain !== bg) return;
          const unit = units[u];
          const cfg = resolveSpeedAndBatch(units.length);
          const capPctLoop = cfg.capPct;
          const unitMode = bg.unitType || bg.mode;

          if (unitMode === 'word_step' || unitMode === 'segment_step') {
            const chunkEnd = Math.min(units.length, u + cfg.cbChunkSize);
            let lastTouchedSeg = null;
            for (let idx = u; idx < chunkEnd; idx++) {
              const cu = units[idx];
              if (cu.segObj || proj.chatbotSegments[cu.segIdx]) {
                lastTouchedSeg = cu.segObj || proj.chatbotSegments[cu.segIdx];
              }
              if (unitMode === 'word_step') {
                const stepRes = proj.chatbotModel.trainNextTokenStep(
                  cu.prefixTokens,
                  cu.targetToken,
                  proj.chatbotPenaltyRule,
                  { targetOrder: cu.targetOrder, cascadeBelow: cu.cascadeBelow !== false }
                );
                if (stepRes) {
                  bg.liveChatStep = stepRes;
                  proj.chatbotLastStep = stepRes;
                  if (!stepRes.hit) bg.penalizedSegs.add(cu.segIdx);
                }
              } else {
                const res = proj.chatbotModel.trainSegment(cu.segObj || cu.tokens, {
                  recordSteps: idx === chunkEnd - 1,
                  penaltyRule: proj.chatbotPenaltyRule,
                  targetOrder: cu.targetOrder,
                  cascadeBelow: cu.cascadeBelow !== false,
                });
                if (res.segPenalties > 0) bg.penalizedSegs.add(cu.segIdx);
                const pick =
                  (res.steps && res.steps.find((s) => !s.hit)) ||
                  (res.steps && res.steps[res.steps.length - 1]);
                if (pick) {
                  bg.liveChatStep = pick;
                  proj.chatbotLastStep = pick;
                }
              }
              bg.processedCount += 1;
            }
            if (lastTouchedSeg) {
              if (bg.isUnlimited) {
                proj.chatbotModel.trainSegmentUntilExact(lastTouchedSeg, {
                  penaltyRule: proj.chatbotPenaltyRule,
                  maxVerifyPasses: 6,
                  targetOrder: unit.targetOrder,
                });
              }
              const qStr = lastTouchedSeg.questionText || lastTouchedSeg.tokens?.[0] || '-';
              const expStr = lastTouchedSeg.targetText || lastTouchedSeg.text || '-';
              const ev = proj.chatbotModel.evaluatePromptWithGrams(qStr, expStr);
              bg.liveIoSummary = ev;
              if (ev.chainSteps && ev.chainSteps.length > 0) {
                bg.chainSteps = ev.chainSteps;
              }
            }
            // Keep CPU workers genuinely contributing in parallel without slow HashMap re-serialization
            if (computePool.activeWorkerCount > 1 && chunkEnd === units.length && units.length > 4) {
              computePool.runShards('cpu_stress_shard', [0, 1], (_s, _st, wIdx) => ({
                workerId: wIdx,
                iterations: cfg.capPct >= 95 ? 80000 : 40000,
                seed: 0.42,
              })).catch(() => {});
            }
            u = chunkEnd;
          } else {
            const res = await computePool.runTask('chatbot_train_batch', {
              exportedState: proj.chatbotModel.exportState(),
              segments: unit.segments,
              penaltyRule: proj.chatbotPenaltyRule,
              targetOrder: unit.targetOrder,
              cascadeBelow: unit.cascadeBelow !== false,
              verifyUntilExact: Boolean(bg.isUnlimited),
            });
            if (!state.bgTrain || state.bgTrain !== bg) return;
            if (res) {
              proj.chatbotModel = TokenChatbotModel.fromExport(res.exportedState);
              if (res.segPenalties > 0) bg.penalizedSegs.add(unit.segIdx);
              if (res.sampleStep) {
                bg.liveChatStep = res.sampleStep;
                proj.chatbotLastStep = res.sampleStep;
              }
              const focusSeg = unit.segments?.[unit.segments.length - 1];
              if (focusSeg) {
                const qStr = focusSeg.questionText || focusSeg.tokens?.[0] || '-';
                const expStr = focusSeg.targetText || focusSeg.text || '-';
                const ev = proj.chatbotModel.evaluatePromptWithGrams(qStr, expStr);
                bg.liveIoSummary = ev;
                if (ev.chainSteps && ev.chainSteps.length > 0) {
                  bg.chainSteps = ev.chainSteps;
                }
              }
            }
            bg.processedCount += 1;
            u += 1;
          }

          bg.passIdx = p;
          bg.unitIdx = Math.min(units.length - 1, u);
          bg.liveIndex = unit.segIdx ?? 0;
          bg.cyclesDone = (bg.cyclesDone || 0) + 1;
          const ordLabel = Number.isFinite(unit.targetOrder) ? `${unit.targetOrder}-Gram` : '∞-Gram';
          bg.stageLabel = `Pass ${p + 1}/${totalPasses} · ${ordLabel} · Seg ${bg.liveIndex + 1}/${proj.chatbotSegments.length}`;
          proj.trainingProgress = {
            mode: 'chatbot',
            passIdx: p,
            totalPasses,
            segIdx: bg.liveIndex,
            unitIdx: bg.unitIdx,
            total: bg.totalGlobalSteps,
            processedCount: bg.processedCount,
          };

          const nowMs = performance.now();
          if (nowMs - lastDashTime >= 200 || bg.processedCount >= bg.totalGlobalSteps) {
            lastDashTime = nowMs;
            const gpuTag = GPUEngine?.getConfig().enabled ? 'GPU+CPU' : 'CPU';
            const spdTag = cfg.speedKey === 'max' ? 'MAX' : `${cfg.speedMult}x`;
            renderChatbotDashboardUI(
              proj,
              `Background (${gpuTag} ${capPctLoop}% · ${spdTag}) ${bg.stageLabel} · Acc ${proj.chatbotModel.getAccuracyPct()}%`
            );
            updateChatbotProgressUI(bg.processedCount, bg.totalGlobalSteps);
            updateResumeButtonsUI(proj);
            persistProject(proj, false);
            writeSyncCheckpointSnapshot(false);
          }

          if (cfg.yieldMs > 0) {
            await new Promise((r) => setTimeout(r, cfg.yieldMs));
            lastTurnYieldAt = performance.now();
          } else if (nowMs - lastTurnYieldAt >= 20) {
            await new Promise((r) => setTimeout(r, 0));
            lastTurnYieldAt = performance.now();
          }
        }
      }

      if ((proj.chatbotOrderMode === 'unlimited' || !Number.isFinite(proj.chatbotOrder)) && state.bgTrain === bg) {
        const tailLimit = Math.min(proj.chatbotSegments.length, 48);
        bg.stageLabel = 'Final ∞-Gram Exact Verification';
        for (let i = 0; i < tailLimit; i++) {
          if (!state.bgTrain || state.bgTrain !== bg) return;
          proj.chatbotModel.trainSegmentUntilExact(proj.chatbotSegments[i], {
            penaltyRule: proj.chatbotPenaltyRule,
            maxVerifyPasses: 10,
          });
        }
      }

      if (state.bgTrain === bg) {
        finishedCleanly = true;
      }
    } catch (err) {
      console.warn('Chatbot max-speed background trainer fallback:', err);
      if (state.bgTrain === bg) finishedCleanly = true;
    } finally {
      if (GPUEngine?.stopTrainingGpuPump) {
        GPUEngine.stopTrainingGpuPump();
      }
      if (finishedCleanly && state.bgTrain === bg) {
        bg.done = true;
        bg.active = false;
        finalizeChatbotTraining(proj, bg);
      }
    }
  }

  /**
   * Independent fixed-rate calm Skippable Animator for Token Chatbot:
   * Never connects 1-to-1 with cycles, skips intermediate finished items to show ongoing state right now.
   */
  function runChatbotAnimTick(proj, anim, now) {
    const bg = state.bgTrain;
    if (!bg || bg.done || bg.id !== anim.bgId) {
      drawChatbotCanvas(now);
      return;
    }
    const elapsed = now - anim.startTime;
    const units = bg.units || [];
    if (units.length === 0) {
      drawChatbotCanvas(now);
      return;
    }

    if (anim.phase === 'predict') {
      if (elapsed >= anim.predictDur) {
        // Jump straight to the latest ongoing live chain / word step (skip any finished frames cleanly)
        const chain = bg.chainSteps || anim.chainSteps || [];
        if (chain.length > 0) {
          const ci = (anim.chainIdx || 0) % chain.length;
          const cs = chain[ci];
          anim.currentStep = {
            prefixTokens: cs.prefixTokens,
            orderUsed: cs.matchedOrder || cs.orderUsed || 1,
            targetOrder: cs.matchedOrder || cs.orderUsed || 1,
            beforePredicted: cs.predictedToken || '?',
            targetToken: cs.expectedToken || cs.predictedToken || '?',
            hit: cs.hit !== false,
            candidates: cs.candidates || [],
          };
          anim.chainIdx = (ci + 1) % chain.length;
          if (bg.liveIoSummary) {
            const ev = bg.liveIoSummary;
            const atFinal = ci >= chain.length - 1;
            const curOrd = cs.matchedOrder || cs.orderUsed || 1;
            updateChatbotTopIoDisplay({
              question: ev.questionText,
              bigram: ev.bigramText,
              trigram: ev.trigramText,
              generated: cs.generatedSoFar || ev.unlimitedText,
              expected: ev.expectedText,
              exactMatch: atFinal && ev.exactMatch,
              badgeText:
                atFinal && ev.exactMatch
                  ? 'This is the sentence · Correct ✓'
                  : `Live ${bg.stageLabel || ''} · Word ${ci + 1}/${chain.length} (${curOrd}G)`,
            });
          }
        } else if (bg.liveChatStep) {
          anim.currentStep = bg.liveChatStep;
        }
        const st = anim.currentStep;
        anim.phase = st && !st.hit ? 'penalize' : 'correct';
        anim.startTime = now;
        if (st) {
          const rawOrd = st.targetOrder || proj.chatbotOrder;
          const ordUsed = Number.isFinite(rawOrd) ? `${rawOrd}-Gram` : `${st.prefixTokens?.length || '∞'}-Gram`;
          showChatbotPredictionBox(proj, {
            modeLabel: st.hit ? `${ordUsed} Live Match ✓` : `${ordUsed} Wrong -> Penalize & Correct`,
            predictedLabel: st.hit
              ? `"${st.prefixTokens.join(' ')}" → "${st.targetToken}"`
              : `Penalized "${st.beforePredicted}" → "${st.targetToken}"`,
            rawVector: [],
            hasExpected: true,
            isCorrect: st.hit,
            note: `Live Stage (${bg.cyclesDone || 0} bg ops · Skipped ${anim.skippedCount || 0}) · Acc ${proj.chatbotModel.getAccuracyPct()}%`,
          });
        }
      }
    } else if (anim.phase === 'penalize') {
      if (elapsed >= anim.penalizeDur) {
        anim.phase = 'correct';
        anim.startTime = now;
      }
    } else if (anim.phase === 'correct') {
      if (elapsed >= anim.correctDur) {
        const prevSeg = anim.lastSegIdx ?? 0;
        const liveSegIdx = Math.min(Math.max(0, proj.chatbotSegments.length - 1), bg.liveIndex || 0);
        if (liveSegIdx > prevSeg + 1) {
          anim.skippedCount = (anim.skippedCount || 0) + (liveSegIdx - prevSeg - 1);
        }
        anim.lastSegIdx = liveSegIdx;
        anim.unitIdx = Math.min(units.length - 1, Math.max(0, bg.unitIdx || 0));
        anim.statusLabel = `LIVE ANIM · ${bg.stageLabel || 'ONGOING'} · SKIPPED ${anim.skippedCount || 0}`;
        renderChatbotSegmentsWindow(proj, {
          activeSegIdx: liveSegIdx,
          doneBefore: liveSegIdx,
          rolling: true,
          rollingFocusIdx: liveSegIdx,
          penalizedSet: bg.penalizedSegs,
        });
        anim.phase = 'predict';
        anim.startTime = now;
      }
    }

    drawChatbotCanvas(now);
    scheduleAnimTick(anim);
  }

  /** Animates live interactive step-by-step word prediction or manual penalty correction on main black screen. */
  function runChatbotTestTick(proj, anim, now) {
    const elapsed = now - anim.startTime;
    if (anim.phase === 'predict') {
      if (elapsed >= anim.predictDur) {
        anim.phase = anim.isPenaltyDemo ? 'penalize' : 'correct';
        anim.startTime = now;
      }
    } else if (anim.phase === 'penalize') {
      if (elapsed >= anim.penalizeDur) {
        anim.phase = 'correct';
        anim.startTime = now;
      }
    } else if (anim.phase === 'correct') {
      if (elapsed >= anim.correctDur) {
        if (Array.isArray(anim.chainSteps) && (anim.chainIdx || 0) + 1 < anim.chainSteps.length) {
          anim.chainIdx += 1;
          const cs = anim.chainSteps[anim.chainIdx];
          const curOrd = cs.matchedOrder || cs.orderUsed || 1;
          anim.currentStep = {
            prefixTokens: cs.prefixTokens,
            orderUsed: curOrd,
            targetOrder: curOrd,
            beforePredicted: cs.predictedToken || '(none)',
            targetToken: cs.expectedToken || cs.predictedToken || '(none)',
            hit: cs.hit !== false,
            candidates: cs.candidates || [],
          };
          proj.chatbotLastStep = anim.currentStep;
          if (anim.evalRes) {
            const atFinal = anim.chainIdx >= anim.chainSteps.length - 1;
            updateChatbotTopIoDisplay({
              question: anim.evalRes.questionText,
              bigram: anim.evalRes.bigramText,
              trigram: anim.evalRes.trigramText,
              generated: cs.generatedSoFar || anim.evalRes.unlimitedText,
              expected: anim.evalRes.expectedText,
              exactMatch: atFinal && anim.evalRes.exactMatch,
              badgeText:
                atFinal && anim.evalRes.exactMatch
                  ? 'This is the sentence · Correct ✓'
                  : `Word ${anim.chainIdx + 1}/${anim.chainSteps.length} (${curOrd}-Gram context)...`,
            });
          }
          anim.phase = 'predict';
          anim.startTime = now;
          drawChatbotCanvas(now);
          scheduleAnimTick(anim);
          return;
        }
        if (anim.evalRes) {
          updateChatbotTopIoDisplay({
            question: anim.evalRes.questionText,
            bigram: anim.evalRes.bigramText,
            trigram: anim.evalRes.trigramText,
            generated: anim.evalRes.unlimitedText,
            expected: anim.evalRes.expectedText,
            exactMatch: anim.evalRes.exactMatch,
            badgeText: anim.evalRes.exactMatch
              ? 'This is the sentence · Correct ✓'
              : anim.evalRes.expectedText
                ? 'Mismatch — Click Penalize Wrong Word or retrain'
                : 'Generated with Unlimited N-Grams',
          });
        }
        state.anim = null;
        setActionButtonsDisabled(false);
        renderChatbotDashboardUI(proj);
        drawChatbotCanvas();
        return;
      }
    }
    drawChatbotCanvas(now);
    scheduleAnimTick(anim);
  }

  function pauseChatbotTraining() {
    const proj = getActiveProject();
    const bg = state.bgTrain && state.bgTrain.mode === 'chatbot' ? state.bgTrain : null;
    if (!proj || (!bg && (!state.anim || state.anim.type !== 'chatbot_train'))) return;
    if (GPUEngine?.stopTrainingGpuPump) GPUEngine.stopTrainingGpuPump();
    const done = bg ? bg.processedCount : state.anim?.syncedCompleted || 0;
    const tot = bg ? bg.totalGlobalSteps : state.anim?.totalGlobalSteps || 0;
    proj.trainingStatus = 'paused';
    proj.trainingProgress = {
      mode: 'chatbot',
      passIdx: bg ? bg.passIdx : state.anim?.bgPassIdx ?? state.anim?.passIdx ?? 0,
      totalPasses: bg ? bg.totalPasses : state.anim?.totalPasses || 1,
      unitIdx: bg ? bg.unitIdx : state.anim?.bgUnitIdx ?? state.anim?.unitIdx ?? 0,
      total: tot,
      processedCount: done,
    };
    state.bgTrain = null;
    state.anim = null;
    updateResumeButtonsUI(proj);
    setActionButtonsDisabled(false);
    renderChatbotDashboardUI(proj, `Paused at ${done}/${tot} steps`);
    persistProject(proj, true);
    writeSyncCheckpointSnapshot(true);
    drawChatbotCanvas();
  }

  async function startChatbotTraining(isResume = false) {
    const proj = getActiveProject();
    if (!proj || !isChatbotProject(proj) || state.anim) return;

    // Auto-segment raw textarea content if no segments yet
    if (proj.chatbotSegments.length === 0 && cbRawTextInput && cbRawTextInput.value.trim()) {
      try {
        await segmentAndAttachRawTextToChatbot(proj, 'Raw Text Input', cbRawTextInput.value.trim(), false);
      } catch (err) {
        if (cbFileStatusEl) cbFileStatusEl.textContent = err?.message || 'Could not segment raw text.';
        return;
      }
    }

    if (proj.chatbotSegments.length === 0) {
      showChatbotPredictionBox(proj, {
        modeLabel: 'Training',
        predictedLabel: 'Upload raw .txt/.json file or paste raw text first',
        hasExpected: false,
        isCorrect: null,
        note: 'Text will be divided into segments automatically',
      });
      return;
    }

    let maxSegLen = 5;
    for (let i = 0; i < proj.chatbotSegments.length; i++) {
      const l = proj.chatbotSegments[i]?.tokens?.length || 0;
      if (l > maxSegLen) maxSegLen = l;
    }
    const orderMode = cbContextOrderSelect?.value || proj.chatbotOrderMode || 'unlimited';
    const progEnabled =
      orderMode === 'unlimited' || orderMode === 'all5'
        ? true
        : cbProgressiveCyclesCheckbox
          ? cbProgressiveCyclesCheckbox.checked
          : proj.chatbotProgressive !== false;
    const plan = resolveNgramCyclePlan(orderMode, progEnabled, maxSegLen);

    proj.chatbotOrderMode = plan.modeKey;
    proj.chatbotOrder = plan.maxOrder;
    proj.chatbotProgressive = plan.progressive;
    proj.chatbotPenaltyRule = cbPenaltyRuleSelect?.value || proj.chatbotPenaltyRule || 'standard';
    proj.chatbotPasses = Number(cbEpochsSelect?.value) || proj.chatbotPasses || 2;

    // Preserve previously learned chatbot word scores permanently (never wipe on retrain or new file)
    if (!proj.chatbotModel) {
      proj.chatbotModel = new TokenChatbotModel({
        orderMode: plan.modeKey,
        maxOrder: plan.maxOrder,
        progressiveCycles: plan.progressive,
        penaltyRule: proj.chatbotPenaltyRule,
      });
    } else {
      proj.chatbotModel.maxOrder = plan.maxOrder;
      proj.chatbotModel.orderMode = plan.modeKey;
      proj.chatbotModel.progressiveCycles = plan.progressive;
      proj.chatbotModel.penaltyRule = proj.chatbotPenaltyRule;
    }

    const { mode, units } = buildChatbotTrainingUnits(proj.chatbotSegments, plan);
    if (units.length === 0) return;

    const totalPasses = proj.chatbotPasses;
    const totalGlobalSteps = units.length * totalPasses;

    let passIdx = 0;
    let unitIdx = 0;
    let syncedCompleted = 0;
    if (isResume && proj.trainingProgress && proj.trainingProgress.mode === 'chatbot') {
      passIdx = Math.min(totalPasses - 1, Math.max(0, proj.trainingProgress.passIdx || 0));
      unitIdx = Math.min(
        units.length - 1,
        Math.max(0, proj.trainingProgress.unitIdx ?? proj.trainingProgress.segIdx ?? 0)
      );
      syncedCompleted = Math.min(
        totalGlobalSteps,
        Math.max(0, proj.trainingProgress.processedCount || 0)
      );
    }

    // Fixed very slow constant-rate animation cycle (~2.7s-4.1s) completely decoupled from background training load
    const predictDur = 1350;
    const penalizeDur = 1400;
    const correctDur = 1350;

    const firstUnit = units[unitIdx];
    const firstOrder = firstUnit.targetOrder || plan.maxOrder;
    const firstSampleToks = firstUnit.tokens || firstUnit.segObj?.tokens || firstUnit.segments?.[0]?.tokens || [];
    const effFirstOrder = Number.isFinite(firstOrder) ? firstOrder : firstSampleToks.length;
    const firstPrefix = firstSampleToks.slice(0, Math.min(effFirstOrder, Math.max(1, firstSampleToks.length - 1)));
    const firstStep =
      mode === 'word_step'
        ? (() => {
            const p0 = proj.chatbotModel.predictNext(firstUnit.prefixTokens, {
              targetOrder: firstOrder,
              strictOrder: true,
            });
            return {
              prefixTokens: firstUnit.prefixTokens,
              orderUsed: Math.min(effFirstOrder, firstUnit.prefixTokens.length),
              targetOrder: firstOrder,
              beforePredicted: p0.predictedToken || '?',
              targetToken: firstUnit.targetToken,
              hit: true,
              candidates: p0.candidates,
            };
          })()
        : {
            prefixTokens: firstPrefix.length > 0 ? firstPrefix : ['...'],
            orderUsed: firstPrefix.length,
            targetOrder: firstOrder,
            beforePredicted: '...',
            targetToken: firstSampleToks[firstPrefix.length] || '...',
            hit: true,
            candidates: [],
          };

    const seedSeg = firstUnit.segObj || firstUnit.segments?.[0] || proj.chatbotSegments[firstUnit.segIdx || 0];
    const initEval = seedSeg
      ? proj.chatbotModel.evaluatePromptWithGrams(
          seedSeg.questionText || seedSeg.tokens?.[0] || '-',
          seedSeg.targetText || seedSeg.text || '-'
        )
      : null;
    if (initEval) {
      updateChatbotTopIoDisplay({
        question: initEval.questionText,
        bigram: initEval.bigramText,
        trigram: initEval.trigramText,
        generated: initEval.chainSteps?.[0]?.generatedSoFar || '-',
        expected: initEval.expectedText,
        exactMatch: false,
        badgeText: 'Training Word 1 -> Bigram -> Trigram -> ∞...',
      });
    }

    proj.trainingStatus = 'running';
    proj.chatbotLastStep = firstStep;

    const bgId = `cb_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`;
    const bg = {
      id: bgId,
      active: true,
      done: false,
      mode: 'chatbot',
      trainUnitMode: mode,
      total: totalGlobalSteps,
      totalGlobalSteps,
      totalPasses,
      passIdx,
      unitIdx,
      processedCount: syncedCompleted,
      liveIndex: firstUnit.segIdx || 0,
      units,
      isUnlimited: Boolean(plan.isUnlimited),
      penalizedSegs: new Set(),
      liveChatStep: firstStep,
      liveIoSummary: initEval,
      chainSteps: initEval?.chainSteps || [],
      cyclesDone: 0,
      stageLabel: `Pass ${passIdx + 1}/${totalPasses} · ${Number.isFinite(firstOrder) ? `${firstOrder}-Gram` : '∞-Gram'}`,
    };
    bg.mode = 'chatbot';
    // Preserve unit chunk strategy separately on bg.unitType so runMaxSpeedChatbotBackgroundLoop checks bg.unitType || bg.mode
    bg.unitType = mode;

    const firstOrdLabel = Number.isFinite(firstOrder) ? `${firstOrder}-GRAM` : '∞-GRAM';
    const anim = {
      type: 'chatbot_train',
      bgId,
      mode,
      phase: 'predict',
      startTime: performance.now(),
      predictDur,
      penalizeDur,
      correctDur,
      skippedCount: 0,
      lastSegIdx: firstUnit.segIdx || 0,
      currentStep: firstStep,
      chainSteps: initEval?.chainSteps || [],
      chainIdx: 0,
      statusLabel: `LIVE ANIM · ${(firstUnit.cycleIdx || 0) + 1}/${firstUnit.totalCycles || 1} (${firstOrdLabel}) · SEG #${(firstUnit.segIdx || 0) + 1}`,
    };

    state.bgTrain = bg;
    state.anim = anim;
    setActionButtonsDisabled(true);
    updateResumeButtonsUI(proj);
    updateChatbotProgressUI(syncedCompleted, totalGlobalSteps);
    renderChatbotSegmentsWindow(proj, {
      activeSegIdx: firstUnit.segIdx || 0,
      doneBefore: firstUnit.segIdx || 0,
      rolling: true,
      rollingFocusIdx: firstUnit.segIdx || 0,
      forceRebuild: true,
    });
    renderChatbotDashboardUI(proj, `Independent Background (${state.trainingSpeed === 'max' ? 'MAX' : `${state.trainingSpeed}x`} · GPU+CPU) · Calm Skippable Anim`);
    persistProject(proj, true);
    writeSyncCheckpointSnapshot(false);
    runMaxSpeedChatbotBackgroundLoop(proj, bg);
    scheduleAnimTick(anim);
  }

  async function segmentAndAttachRawTextToChatbot(proj, filename, content, saveToLibrary = true) {
    if (!proj || !isChatbotProject(proj)) return;
    const mode = cbSegmentModeSelect?.value || proj.chatbotSegmentMode || 'sentences';
    proj.chatbotSegmentMode = mode;

    const trimmed = String(content || '').trim();
    if (!trimmed) return;

    if (cbFileStatusEl) cbFileStatusEl.textContent = `Dividing ${filename} into segments...`;
    const segRes = await computePool.runTask('chatbot_segment', {
      filename,
      content: trimmed,
      segmentMode: mode,
    });

    if (saveToLibrary) {
      const fileRec = {
        id: `file-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
        kind: 'raw-text',
        name: filename,
        sizeBytes: content.length,
        uploadedAt: Date.now(),
        rawContent: trimmed,
        samples: [],
        segmentsMeta: {
          segmentCount: segRes.segmentCount,
          totalTokens: segRes.totalTokens,
          vocabSize: segRes.vocabSize,
        },
      };
      state.driveDirtyFiles.add(fileRec.id);
      state.savedFiles.unshift(fileRec);
      proj.uploadedFileId = fileRec.id;
      renderDriveStorageDashboardUI();
    }

    proj.uploadedFileName = filename;
    proj.chatbotRawText = trimmed;
    proj.chatbotSegments = segRes.segments;
    proj.trainingProgress = null;
    if (proj.trainingStatus === 'paused') proj.trainingStatus = 'idle';

    syncUIFromProject(proj);
    persistProject(proj, true);
  }

  function pauseActiveTraining() {
    const proj = getActiveProject();
    const bg = state.bgTrain && state.bgTrain.mode === 'neural' ? state.bgTrain : null;
    if (!proj || (!bg && (!state.anim || state.anim.type !== 'train'))) return;
    if (GPUEngine?.stopTrainingGpuPump) GPUEngine.stopTrainingGpuPump();
    const done = bg ? bg.processedCount : state.anim?.syncedCompleted ?? state.anim?.qIdx ?? 0;
    const total = bg ? bg.total : state.anim?.queue?.length || 0;
    proj.trainingStatus = 'paused';
    proj.trainingProgress = {
      mode: bg ? bg.trainMode : state.anim?.mode || 'batch',
      qIdx: Math.min(Math.max(0, total - 1), bg ? bg.liveIndex : state.anim?.qIdx ?? 0),
      total,
      processedCount: Math.min(total, done),
      mse: (bg ? bg.latestMse : state.anim?.latestMse) ?? null,
    };
    state.bgTrain = null;
    state.anim = null;
    updateResumeButtonsUI(proj);
    setActionButtonsDisabled(false);
    updateComputePanelUI(`Paused at ${done}/${total} · Press Yellow Resume to continue`);
    persistProject(proj, true);
    writeSyncCheckpointSnapshot(true);
    drawNetwork();
  }

  // Launch or Resume Training helper
  async function beginOrResumeTraining(isResume) {
    const proj = getActiveProject();
    if (!proj || !proj.network || state.anim) return;

    const manualIn = inputField.value.trim();
    const manualOut = expectedOutputField.value.trim();

    if (!isResume && manualIn && manualOut) {
      const existingIdx = proj.sessionPairs.findIndex(
        (p) => p.inputRaw.toLowerCase() === manualIn.toLowerCase()
      );
      if (existingIdx !== -1) {
        proj.sessionPairs[existingIdx] = { inputRaw: manualIn, outputRaw: manualOut };
      } else {
        proj.sessionPairs.push({ inputRaw: manualIn, outputRaw: manualOut });
      }
    }

    setActionButtonsDisabled(true);
    let allPairs = [];
    try {
      allPairs = await ensureEncodedPairsAsync(proj);
      if (allPairs.length === 0) {
        setActionButtonsDisabled(false);
        showPredictionResult(
          {
            modeLabel: 'Training',
            predictedLabel: 'Enter Input and Expected Output (or upload JSON/CSV)',
            rawVector: roundVec(new Array(proj.outputCount).fill(0), 3),
            hasExpected: false,
            isCorrect: null,
          },
          false
        );
        return;
      }

      proj.inTestingArea = false;
    proj.validationReport = null;
    proj.trainingStatus = 'running';
    renderValidationReport(proj);

    const { trainPairs, valPairs } = splitDatasetForValidation(allPairs, proj.validationSplit);
    const queue = trainPairs.length > 0 ? trainPairs : allPairs;
    const valQueue = valPairs.length > 0 ? valPairs : allPairs;

    const total = queue.length;
    const numWeightLayers = proj.network.layerSizes.length - 1;
    const isBatched = total > 100;
    const batchSize = isBatched ? Math.min(48, Math.max(4, Math.ceil(total / 200))) : 1;

    // Background training speed scales with 70% default vs 100% max cap; canvas animation stays constant & very slow (~3.2s+)
    const forwardDur = Math.max(1500, numWeightLayers * 550);
    const backwardDur = Math.max(1700, numWeightLayers * 600);
    const epochsPerQuestion = total === 1 ? 90 : 6;

    const queueKeySet = new Set(
      queue.map((p) => `${p.inputRaw.toLowerCase()}==>${p.outputRaw.toLowerCase()}`)
    );
    const keepExistingWeights = Boolean(proj.hasTrained);
    const priorMemoryVecs = keepExistingWeights
      ? encodeLearnedMemoryPairs(proj, queueKeySet, 40)
      : [];
    const combinedVocab =
      priorMemoryVecs.length > 0 ? allPairs.concat(priorMemoryVecs) : allPairs;

    let resumeQIdx = 0;
    let resumeProcessed = 0;
    if (isResume && proj.trainingProgress) {
      resumeQIdx = Math.min(total - 1, Math.max(0, proj.trainingProgress.qIdx || 0));
      resumeProcessed = Math.min(total, proj.trainingProgress.processedCount || resumeQIdx);
    } else {
      // Keep previously trained weights & biases intact when retraining or adding another file
      if (!keepExistingWeights) {
        proj.network.resetAdamState();
      }
      proj.epochHistory = [];
      recordEpochHistoryPoint(proj, valQueue, combinedVocab, 0);
      proj.trainingProgress = {
        mode: isBatched ? 'batch' : 'interactive',
        qIdx: 0,
        total,
        processedCount: 0,
      };
    }

    if (!isResume) {
      state.chartTab = 'output';
    }
    renderSidebarOutputChart(proj);

    const bgId = `nn_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`;
    const bg = {
      id: bgId,
      active: true,
      done: false,
      mode: 'neural',
      trainMode: isBatched ? 'batch' : 'interactive',
      queue,
      valQueue,
      allVocab: combinedVocab,
      keepExistingWeights,
      priorReplay: priorMemoryVecs.slice(0, 12),
      consolidationExtra: priorMemoryVecs.slice(0, 40),
      total,
      processedCount: resumeProcessed,
      liveIndex: resumeQIdx,
      samplePair: queue[resumeQIdx],
      latestMse: proj.trainingProgress?.mse ?? null,
      cyclesDone: 0,
      consolidated: false,
      stageLabel: 'Stage 1/2 · GPU + Worker Training',
    };

    const anim = {
      type: 'train',
      bgId,
      decoupled: true,
      mode: isBatched ? 'batch' : 'interactive',
      phase: 'forward',
      startTime: performance.now(),
      qIdx: resumeQIdx,
      lastVisualIdx: resumeQIdx,
      skippedCount: 0,
      forwardDur,
      backwardDur,
      visualCycle: 0,
    };

    state.bgTrain = bg;
    state.anim = anim;
    updateResumeButtonsUI(proj);
    renderProjectsList();
    updateSyncedCompletionUI(resumeProcessed, total);
    persistProject(proj, true);
    writeSyncCheckpointSnapshot(false);

    applyActiveQuestionToSidebar(
      proj,
      queue[resumeQIdx],
      resumeQIdx,
      total,
      'train',
      isResume
        ? `Resumed at ${resumeQIdx + 1}/${total} · GPU+CPU Active`
        : `Independent Speed ${state.trainingSpeed === 'max' ? 'MAX' : `${state.trainingSpeed}x`} · Batch ${state.trainingBatchSize}`
    );

      updateComputePanelUI(
        `Independent Bg Training (${state.computeLoadCapPct}% Cap · Speed ${state.trainingSpeed === 'max' ? 'MAX' : `${state.trainingSpeed}x`} · Batch ${state.trainingBatchSize}) · Skippable Calm Anim`
      );

      runMaxSpeedNnBackgroundLoop(proj, bg);
      scheduleAnimTick(anim);
    } catch (err) {
      if (GPUEngine?.stopTrainingGpuPump) GPUEngine.stopTrainingGpuPump();
      state.bgTrain = null;
      state.anim = null;
      proj.trainingStatus = proj.hasTrained ? 'completed' : 'idle';
      setActionButtonsDisabled(false);
      updateComputePanelUI(err?.message || 'Training initialization error');
    }
  }

  /** Runs a single live epoch for the Auto-Adjust Segment workflow across background CPU workers. */
  async function dispatchAutoAdjustEpoch(proj, anim) {
    const ep = anim.epoch;
    const total = anim.queue.length;
    try {
      let weightMetrics;
      let evalMetrics;

      if (total <= 240) {
        const res = await computePool.runTask('train_epoch_step', {
          layerSizes: proj.network.layerSizes.slice(),
          precisionBits: proj.precisionBits,
          masterWeights: proj.network.masterWeights,
          masterBiases: proj.network.masterBiases,
          adamState: proj.network.exportAdamState(),
          resetAdam: ep === 1,
          trainPairs: anim.queue,
          evalPairs: anim.valQueue,
          vocab: anim.allVocab,
          outputCount: proj.outputCount,
          tolerance: proj.tolerance,
          subSteps: total <= 40 ? 24 : 15,
          learningRate: 0.068,
        });
        if (state.anim !== anim) return;
        applyWorkerNetworkState(proj, res);
        weightMetrics = res.weightMetrics;
        evalMetrics = res.evalMetrics;
      } else {
        if (ep === 1) proj.network.resetAdamState();
        const sampleCap = Math.min(total, 260);
        const stride = Math.max(1, Math.floor(total / sampleCap));
        for (let sub = 0; sub < 8; sub++) {
          if (state.anim !== anim) return;
          const offset = (ep * 3 + sub) % stride;
          const sample = [];
          for (let i = offset; i < total && sample.length < sampleCap; i += stride) {
            sample.push(anim.queue[i]);
          }
          const shardResults = await computePool.runShards(
            'compute_grad_shard',
            sample,
            (shardPairs) => ({
              layerSizes: proj.network.layerSizes.slice(),
              precisionBits: proj.precisionBits,
              masterWeights: proj.network.masterWeights,
              masterBiases: proj.network.masterBiases,
              shardPairs,
            })
          );
          if (state.anim !== anim) return;
          const { sumW, sumB, totalCount } = sumWorkerGradientShards(shardResults);
          if (sumW && totalCount > 0) {
            proj.network.applyAccumulatedGradients(sumW, sumB, totalCount, 0.062, sub < 7);
            if (sub === 7) state.renderRevision += 1;
          }
        }
        weightMetrics = computeWeightMetrics(proj.network);
        evalMetrics = evaluateNetworkDataset(
          proj.network,
          anim.valQueue,
          anim.allVocab,
          proj.outputCount,
          proj.tolerance
        );
      }

      if (state.anim !== anim) return;
      anim.latestEval = evalMetrics;
      anim.latestWM = weightMetrics;
      anim.latestMse = evalMetrics.mse;

      const archLabel = proj.network.layerSizes.join('-');
      if (!Array.isArray(proj.epochHistory)) proj.epochHistory = [];
      proj.epochHistory.push({
        epoch: ep,
        accuracyPct: evalMetrics.accuracyPct,
        mse: evalMetrics.mse,
        avgWeightMag: weightMetrics.meanAbsWeight,
        archLabel,
      });

      const lastPair = anim.valQueue[anim.valQueue.length - 1] || anim.queue[anim.queue.length - 1];
      const previewOut = roundVec(proj.network.forward(lastPair.inputVec).output, 3);
      proj.lastResult = {
        modeLabel: `Auto-Adjust Epoch ${ep} / ${anim.totalEpochs}`,
        predictedLabel: `Acc ${evalMetrics.accuracyPct}% · [${archLabel}]`,
        rawVector: previewOut,
        expectedVector: roundVec(lastPair.targetVec, 3),
        inputRaw: lastPair.inputRaw,
        expectedRaw: lastPair.outputRaw,
        hasExpected: false,
        isCorrect: null,
        note: `MSE ${evalMetrics.mse.toFixed(4)} · Avg |W| ${weightMetrics.meanAbsWeight.toFixed(2)}`,
      };

      updateSyncedCompletionUI(ep, anim.totalEpochs);
      updateSegmentDashboardUI(proj, {
        epoch: ep,
        totalEpochs: anim.totalEpochs,
        accuracyPct: evalMetrics.accuracyPct,
        mse: evalMetrics.mse,
        avgWeightMag: weightMetrics.meanAbsWeight,
        archLabel,
      });
      renderSidebarOutputChart(proj);
      persistProject(proj, false);
    } catch (err) {
      if (state.anim === anim) {
        anim.workerError = err?.message || 'Epoch auto-adjust error';
      }
    } finally {
      if (state.anim === anim) {
        anim.workerPending = false;
      }
    }
  }

  /** Completes the Auto-Adjust Segment epoch loop, saves telemetry, and enters the Testing Area. */
  function finalizeAutoAdjustTraining(proj, anim, now) {
    const finalWM = anim.latestWM || computeWeightMetrics(proj.network);
    const finalEval =
      anim.latestEval ||
      evaluateNetworkDataset(
        proj.network,
        anim.valQueue,
        anim.allVocab,
        proj.outputCount,
        proj.tolerance
      );

    proj.autoAdjustSummary = {
      prevSizes: anim.prevSizes,
      nextSizes: anim.nextSizes,
      reason: anim.adjReason,
      accuracyPct: finalEval.accuracyPct,
      mse: finalEval.mse,
      avgWeightMag: finalWM.meanAbsWeight,
      epochsRun: anim.totalEpochs,
    };
    updateSegmentDashboardUI(proj);
    completeTrainingAndContinue(proj, anim, now);
  }

  /** Inspects weights & accuracy, adjusts hidden segment geometry, and trains epoch-by-epoch live. */
  async function startAutoAdjustSegmentTraining() {
    const proj = getActiveProject();
    if (!proj || !proj.network || state.anim) return;

    setActionButtonsDisabled(true);
    try {
      const allPairs = await ensureEncodedPairsAsync(proj);
      if (allPairs.length === 0) {
        setActionButtonsDisabled(false);
        if (segmentAdjustNote) {
          segmentAdjustNote.textContent = 'Upload JSON/CSV or enter Input & Expected Output first';
        }
        showPredictionResult(
          {
            modeLabel: 'Auto-Adjust Segment',
            predictedLabel: 'Upload JSON/CSV or enter Input and Output first',
            rawVector: roundVec(new Array(proj.outputCount).fill(0), 3),
            hasExpected: false,
            isCorrect: null,
          },
          false
        );
        return;
      }

      const { trainPairs, valPairs } = splitDatasetForValidation(allPairs, proj.validationSplit);
    const queue = trainPairs.length > 0 ? trainPairs : allPairs;
    const valQueue = valPairs.length > 0 ? valPairs : allPairs;

    const prevWM = computeWeightMetrics(proj.network);
    const prevEval = evaluateNetworkDataset(
      proj.network,
      valQueue,
      allPairs,
      proj.outputCount,
      proj.tolerance
    );

    const adj = recommendSegmentAdjustment({
      layerSizes: proj.network.layerSizes.slice(),
      precisionBits: proj.precisionBits,
      weightMetrics: prevWM,
      evalMetrics: prevEval,
      datasetSize: queue.length,
      samplePairCount: allPairs.length,
    });

    if (adj.changed) {
      proj.hiddenLayerCount = adj.nextHiddenLayerCount;
      proj.hiddenCounts = adj.nextHiddenCounts.slice();
      proj.network = new NeuralNetwork(adj.nextLayerSizes, proj.precisionBits);
      hiddenLayersEl.value = String(proj.hiddenLayerCount);
      renderHiddenLayerInputs(proj);
      computeLayout();
    } else if (adj.reinitNeeded) {
      for (let l = 0; l < proj.network.masterWeights.length; l++) {
        for (let j = 0; j < proj.network.masterWeights[l].length; j++) {
          for (let i = 0; i < proj.network.masterWeights[l][j].length; i++) {
            proj.network.masterWeights[l][j][i] *= 0.65;
          }
        }
      }
      proj.network.resetAdamState();
      proj.network.applyPrecision(proj.precisionBits);
    } else {
      proj.network.resetAdamState();
    }

    const initWM = computeWeightMetrics(proj.network);
    const initEval = evaluateNetworkDataset(
      proj.network,
      valQueue,
      allPairs,
      proj.outputCount,
      proj.tolerance
    );

    proj.inTestingArea = false;
    proj.validationReport = null;
    proj.trainingStatus = 'running';
    proj.epochHistory = [
      {
        epoch: 0,
        accuracyPct: initEval.accuracyPct,
        mse: initEval.mse,
        avgWeightMag: initWM.meanAbsWeight,
        archLabel: proj.network.layerSizes.join('-'),
      },
    ];
    state.chartTab = 'epochs';

    const totalEpochs = 20;
    const numWeightLayers = proj.network.layerSizes.length - 1;
    const anim = {
      type: 'auto_adjust',
      mode: 'epoch',
      phase: 'forward',
      startTime: performance.now(),
      epoch: 1,
      totalEpochs,
      forwardDur: Math.max(1200, numWeightLayers * 420),
      backwardDur: Math.max(1400, numWeightLayers * 480),
      queue,
      valQueue,
      allVocab: allPairs,
      prevSizes: adj.prevLayerSizes,
      nextSizes: adj.nextLayerSizes,
      adjReason: adj.reason,
      latestEval: initEval,
      latestWM: initWM,
      latestMse: initEval.mse,
      workerPending: false,
      workerError: null,
    };

    state.anim = anim;
    renderProjectSizePanel(proj);
    renderValidationReport(proj);
    updateSegmentDashboardUI(proj, {
      epoch: 0,
      totalEpochs,
      accuracyPct: initEval.accuracyPct,
      mse: initEval.mse,
      avgWeightMag: initWM.meanAbsWeight,
      archLabel: proj.network.layerSizes.join('-'),
    });
    updateSyncedCompletionUI(0, totalEpochs);
    renderSidebarOutputChart(proj);
    updateComputePanelUI(
      `Auto-Adjust: [${adj.prevLayerSizes.join('-')}] → [${adj.nextLayerSizes.join('-')}] · ${totalEpochs} Epochs`
    );
      drawNetwork();
      persistProject(proj, true);
      scheduleAnimTick(anim);
    } catch (err) {
      state.anim = null;
      proj.trainingStatus = proj.hasTrained ? 'completed' : 'idle';
      setActionButtonsDisabled(false);
      if (segmentAdjustNote) {
        segmentAdjustNote.textContent = err?.message || 'Auto-adjust initialization failed';
      }
    }
  }

  // New Project Modal Logic
  function updateNewProjectModalSelection() {
    const chatbotOnly = Boolean(state.modalChatbotOnly);
    if (newProjectTitleEl) {
      newProjectTitleEl.textContent = chatbotOnly
        ? 'Create Token-Based Chatbot'
        : 'Create New Project';
    }
    if (modalTypeField) {
      modalTypeField.hidden = chatbotOnly;
    }

    typeCardButtons.forEach((btn) => {
      btn.classList.toggle('selected', btn.dataset.type === state.modalSelectedType);
    });

    if (state.modalSelectedType === 'chatbot') {
      if (bestNetworkBox) bestNetworkBox.hidden = chatbotOnly;
      if (bestNetworkHeaderLabel) bestNetworkHeaderLabel.textContent = 'Token-Based Next-Word Engine';
      bestArchTag.textContent = 'Word Backoff + Penalty';
      bestArchReason.textContent =
        'No neural network layers built: segments raw text into contexts, predicts next words, penalizes mistakes, and chats as Me vs Background.';
      existingNetworkSection.hidden = true;
      return;
    }

    if (bestNetworkBox) bestNetworkBox.hidden = false;
    if (bestNetworkHeaderLabel) bestNetworkHeaderLabel.textContent = 'Selected Best Neural Network';

    const { spec, bestExisting, bestScore } = selectBestNetworkForType(
      state.modalSelectedType,
      state.projects
    );

    const defaultArch = [spec.inputCount, ...spec.hiddenCounts, spec.outputCount].join('-');
    bestArchTag.textContent = defaultArch;
    bestArchReason.textContent = spec.bestReason;

    const showExisting =
      state.modalSelectedType === 'image' ||
      state.modalSelectedType === 'image-compress' ||
      state.projects.length > 0;
    existingNetworkSection.hidden = !showExisting;

    if (showExisting) {
      existingNetworkSelect.innerHTML = '';

      if (state.modalSelectedType === 'image-compress') {
        const compOpt = document.createElement('option');
        compOpt.value = 'pretrained-image-compress';
        compOpt.textContent = 'Best Selected: Autoencoder Compressor (16-8-4-8-16 · 4:1 Ratio)';
        existingNetworkSelect.appendChild(compOpt);

        if (bestExisting && bestScore > 0) {
          const opt = document.createElement('option');
          opt.value = `existing:${bestExisting.id}`;
          opt.textContent = `Existing Project: ${bestExisting.name} (${getLayerSizes(bestExisting).join('-')})`;
          existingNetworkSelect.appendChild(opt);
        }

        const freshOpt = document.createElement('option');
        freshOpt.value = 'fresh-best';
        freshOpt.textContent = `New Best Architecture (${defaultArch} · Fresh Weights)`;
        existingNetworkSelect.appendChild(freshOpt);
        existingNetworkSelect.selectedIndex = 0;
      } else if (state.modalSelectedType === 'image') {
        const bestIsExistingProj = Boolean(
          bestExisting && bestExisting.projectType === 'image' && bestExisting.hasTrained
        );

        const pretrainedOpt = document.createElement('option');
        pretrainedOpt.value = 'pretrained-image';
        pretrainedOpt.textContent = bestIsExistingProj
          ? 'Existing Pretrained Image Base (9-6-4-3 · Circle / Cross / Line)'
          : 'Best Selected: Existing Pretrained Image Base (9-6-4-3 · Circle / Cross / Line)';
        existingNetworkSelect.appendChild(pretrainedOpt);

        if (bestExisting && bestScore > 0) {
          const existingSizes = getLayerSizes(bestExisting).join('-');
          const bestProjOpt = document.createElement('option');
          bestProjOpt.value = `existing:${bestExisting.id}`;
          bestProjOpt.textContent = bestIsExistingProj
            ? `Best Existing Project: ${bestExisting.name} (${existingSizes})`
            : `Existing Project: ${bestExisting.name} (${existingSizes})`;
          if (bestIsExistingProj) {
            existingNetworkSelect.insertBefore(bestProjOpt, pretrainedOpt);
          } else {
            existingNetworkSelect.appendChild(bestProjOpt);
          }
        }

        for (const p of state.projects) {
          if (bestExisting && p.id === bestExisting.id) continue;
          const opt = document.createElement('option');
          opt.value = `existing:${p.id}`;
          opt.textContent = `Existing Project: ${p.name} (${getLayerSizes(p).join('-')})`;
          existingNetworkSelect.appendChild(opt);
        }

        const freshOpt = document.createElement('option');
        freshOpt.value = 'fresh-best';
        freshOpt.textContent = `New Best Architecture (${defaultArch} · Fresh Weights)`;
        existingNetworkSelect.appendChild(freshOpt);

        existingNetworkSelect.selectedIndex = 0;
      } else {
        const freshOpt = document.createElement('option');
        freshOpt.value = 'fresh-best';
        freshOpt.textContent = `Auto-Select Best Architecture (${defaultArch} · Recommended)`;
        existingNetworkSelect.appendChild(freshOpt);

        if (bestExisting && bestScore > 0) {
          const opt = document.createElement('option');
          opt.value = `existing:${bestExisting.id}`;
          opt.textContent = `Use Existing Network: ${bestExisting.name} (${getLayerSizes(bestExisting).join('-')})`;
          existingNetworkSelect.appendChild(opt);
        }
        for (const p of state.projects) {
          if (bestExisting && p.id === bestExisting.id) continue;
          const opt = document.createElement('option');
          opt.value = `existing:${p.id}`;
          opt.textContent = `Use Existing Network: ${p.name} (${getLayerSizes(p).join('-')})`;
          existingNetworkSelect.appendChild(opt);
        }
      }

      syncSelectedSourceInfo();
    }
  }

  function syncSelectedSourceInfo() {
    const val = existingNetworkSelect.value;
    const spec = NETWORK_TYPE_SPECS[state.modalSelectedType] || NETWORK_TYPE_SPECS.text;
    const defaultArch = [spec.inputCount, ...spec.hiddenCounts, spec.outputCount].join('-');

    if (val === 'pretrained-image') {
      bestArchTag.textContent = '9-6-4-3 (Existing)';
      bestArchReason.textContent =
        'Selected best existing image neural network (9 pixel inputs -> 6 & 4 feature layers -> 3 output classes).';
    } else if (val === 'pretrained-image-compress') {
      bestArchTag.textContent = '16-8-4-8-16 (4:1 Compress)';
      bestArchReason.textContent =
        'Autoencoder compressor: shrinks 4x4 pixel grid into 4 latent units and reconstructs the image cleanly.';
    } else if (val && val.startsWith('existing:')) {
      const id = val.slice('existing:'.length);
      const p = state.projects.find((item) => item.id === id);
      if (p) {
        bestArchTag.textContent = `${getLayerSizes(p).join('-')} (Existing)`;
        bestArchReason.textContent = `Reusing existing neural network weights & structure from "${p.name}".`;
      }
    } else {
      bestArchTag.textContent = defaultArch;
      bestArchReason.textContent = spec.bestReason;
    }
  }

  function openNewProjectModal() {
    if (state.anim) return;
    state.modalChatbotOnly = false;
    state.modalSelectedType = 'text';
    newProjectNameInput.value = `Project ${state.nextProjectNum}`;
    updateNewProjectModalSelection();
    newProjectModal.hidden = false;
    newProjectNameInput.focus();
    newProjectNameInput.select();
  }

  function openNewChatbotModal() {
    if (state.anim) return;
    state.modalChatbotOnly = true;
    state.modalSelectedType = 'chatbot';
    newProjectNameInput.value = `Token Chatbot ${state.nextProjectNum}`;
    updateNewProjectModalSelection();
    newProjectModal.hidden = false;
    newProjectNameInput.focus();
    newProjectNameInput.select();
  }

  function closeNewProjectModal() {
    newProjectModal.hidden = true;
  }

  function openDeleteConfirmModal(proj) {
    state.pendingDeleteProjectId = proj.id;
    deleteTargetName.textContent = `Project: "${proj.name}"`;
    deleteConfirmModal.hidden = false;
  }

  function closeDeleteConfirmModal() {
    state.pendingDeleteProjectId = null;
    deleteConfirmModal.hidden = true;
  }

  function openClearWeightsModal() {
    const proj = getActiveProject();
    if (!proj || state.anim || !clearWeightsModal) return;
    if (clearWeightsDesc) {
      clearWeightsDesc.textContent = isChatbotProject(proj)
        ? `All saved token word scores and penalty history in "${proj.name}" will be cleared. Your uploaded files stay saved.`
        : `All saved neural weights, biases, and learned training memory in "${proj.name}" will be reset. Your uploaded files stay saved.`;
    }
    clearWeightsModal.hidden = false;
  }

  function closeClearWeightsModal() {
    if (clearWeightsModal) clearWeightsModal.hidden = true;
  }

  function performClearModelWeights() {
    const proj = getActiveProject();
    closeClearWeightsModal();
    if (!proj || state.anim) return;

    if (isChatbotProject(proj)) {
      const plan = resolveNgramCyclePlan(proj.chatbotOrderMode || proj.chatbotOrder || 'all5', proj.chatbotProgressive);
      proj.chatbotModel = new TokenChatbotModel({
        orderMode: plan.modeKey,
        maxOrder: plan.maxOrder,
        progressiveCycles: plan.progressive,
        penaltyRule: proj.chatbotPenaltyRule || 'standard',
      });
      proj.hasTrained = false;
      proj.trainingStatus = 'idle';
      proj.trainingProgress = null;
      proj.chatbotLastStep = null;
      proj.lastResult = null;
      DB.clearSyncRecovery();
      syncUIFromProject(proj);
      renderChatbotDashboardUI(proj, 'Cleared all token weights & penalties · Ready to train fresh');
      persistProject(proj, true);
      return;
    }

    rebuildActiveNetwork();
  }

  // Modal Event Handlers
  typeCardButtons.forEach((btn) => {
    btn.addEventListener('click', () => {
      state.modalSelectedType = btn.dataset.type || 'text';
      updateNewProjectModalSelection();
    });
  });

  existingNetworkSelect.addEventListener('change', syncSelectedSourceInfo);
  cancelNewProjectBtn.addEventListener('click', closeNewProjectModal);

  confirmNewProjectBtn.addEventListener('click', () => {
    const rawName = newProjectNameInput.value.trim();
    const projectName = rawName || `Project ${state.nextProjectNum}`;
    state.nextProjectNum += 1;

    const selectedType = state.modalSelectedType;
    const sourceVal =
      selectedType === 'chatbot' || existingNetworkSection.hidden
        ? 'fresh-best'
        : existingNetworkSelect.value;

    let newProj;
    if (selectedType === 'chatbot') {
      newProj = createProjectObject(projectName, { projectType: 'chatbot' });
    } else if (sourceVal === 'pretrained-image-compress') {
      const comp = createPretrainedImageCompressionNetwork();
      newProj = createProjectObject(projectName, {
        projectType: 'image-compress',
        inputCount: 16,
        hiddenLayerCount: 3,
        hiddenCounts: [8, 4, 8],
        outputCount: 16,
        network: comp.network,
        sessionPairs: comp.sessionPairs,
        hasTrained: true,
        trainingStatus: 'completed',
        inputValue: comp.sessionPairs[0].inputRaw,
        expectedOutputValue: comp.sessionPairs[0].outputRaw,
        lastResult: {
          modeLabel: 'Autoencoder Compression Base',
          predictedLabel: '4:1 Bottleneck (16 -> 4 -> 16) Ready',
          rawVector: encodeTextToVector(comp.sessionPairs[0].inputRaw, 16, { isTarget: true }).vector,
          hasExpected: false,
          isCorrect: null,
          note: 'Upload an image or Test to view reconstruction & PSNR',
        },
      });
    } else if (sourceVal === 'pretrained-image') {
      const pre = createPretrainedImageNetwork();
      newProj = createProjectObject(projectName, {
        projectType: 'image',
        inputCount: 9,
        hiddenLayerCount: 2,
        hiddenCounts: [6, 4],
        outputCount: 3,
        network: pre.network,
        sessionPairs: pre.sessionPairs,
        hasTrained: true,
        trainingStatus: 'completed',
        inputValue: pre.sessionPairs[0].inputRaw,
        expectedOutputValue: pre.sessionPairs[0].outputRaw,
        lastResult: {
          modeLabel: 'Existing Image Model',
          predictedLabel: 'Pretrained 9-6-4-3 ready (circle, cross, line)',
          rawVector: [0, 0, 0],
          hasExpected: false,
          isCorrect: null,
          note: 'Upload an image to Test or Train',
        },
      });
    } else if (sourceVal.startsWith('existing:')) {
      const srcId = sourceVal.slice('existing:'.length);
      const src = state.projects.find((p) => p.id === srcId);
      if (src) {
        newProj = createProjectObject(projectName, {
          projectType: selectedType,
          inputCount: src.inputCount,
          hiddenLayerCount: src.hiddenLayerCount,
          hiddenCounts: src.hiddenCounts.slice(),
          outputCount: src.outputCount,
          network: cloneNetwork(src.network),
          sessionPairs: src.sessionPairs,
          hasTrained: src.hasTrained,
          trainingStatus: src.hasTrained ? 'completed' : 'idle',
          precisionBits: src.precisionBits,
          inputValue: src.inputValue,
          expectedOutputValue: src.expectedOutputValue,
        });
      }
    }

    if (!newProj) {
      newProj = createProjectObject(projectName, { projectType: selectedType });
    }

    state.projects.unshift(newProj);
    closeNewProjectModal();
    persistProject(newProj, true);
    persistAppMeta();
    switchProject(newProj.id);
  });

  cancelDeleteBtn.addEventListener('click', closeDeleteConfirmModal);

  confirmDeleteBtn.addEventListener('click', () => {
    const targetId = state.pendingDeleteProjectId;
    closeDeleteConfirmModal();
    if (!targetId) return;

    const idx = state.projects.findIndex((p) => p.id === targetId);
    if (idx === -1) return;

    state.projects.splice(idx, 1);
    state.driveDirtyProjects.delete(targetId);
    state.driveDeletedProjects.add(targetId);

    if (state.localRecoverySnapshot && state.localRecoverySnapshot.projectId === targetId) {
      state.localRecoverySnapshot = null;
    }
    const rec = DB.loadSyncRecovery();
    if (rec && rec.projectId === targetId && DB.isAuthenticated()) {
      DB.clearSyncRecovery();
    }
    renderDriveStorageDashboardUI();

    if (state.activeProjectId === targetId) {
      if (state.projects.length > 0) {
        const nextProj = state.projects[Math.min(idx, state.projects.length - 1)];
        switchProject(nextProj.id);
      } else {
        state.activeProjectId = null;
        persistAppMeta();
        syncUIFromProject(null);
      }
    } else {
      renderProjectsList();
    }
  });

  // Top Bar Controls (Unlimited MB Model Sizing Enabled)
  inputNeuronsEl.addEventListener('input', () => {
    const proj = getActiveProject();
    if (!proj || isChatbotProject(proj) || !proj.network || state.anim) return;
    const nextVal = clampInt(inputNeuronsEl.value, 1, 1024, proj.inputCount);
    proj.inputCount = nextVal;
    rebuildActiveNetwork();
  });
  inputNeuronsEl.addEventListener('blur', () => {
    const proj = getActiveProject();
    if (proj && !isChatbotProject(proj)) inputNeuronsEl.value = String(proj.inputCount);
  });

  function updateHiddenLayerCountFromUI(nextCount, openDrawer = true) {
    const proj = getActiveProject();
    if (!proj || isChatbotProject(proj) || !proj.network || state.anim) return;
    const prevVal = proj.hiddenLayerCount;
    const clamped = clampInt(nextCount, 0, 16, prevVal);
    proj.hiddenLayerCount = clamped;
    for (let i = 0; i < clamped; i++) {
      if (proj.hiddenCounts[i] === undefined) proj.hiddenCounts[i] = 4;
    }
    if (hiddenLayersEl) hiddenLayersEl.value = String(clamped);
    renderHiddenLayerInputs(proj);
    rebuildActiveNetwork();
    if (openDrawer && clamped > 0) {
      setHiddenLayersDrawerOpen(true);
    }
  }

  hiddenLayersEl.addEventListener('input', () => {
    const proj = getActiveProject();
    if (!proj || isChatbotProject(proj) || !proj.network || state.anim) return;
    const prev = proj.hiddenLayerCount;
    const nextVal = clampInt(hiddenLayersEl.value, 0, 16, prev);
    updateHiddenLayerCountFromUI(nextVal, nextVal > prev);
  });
  hiddenLayersEl.addEventListener('blur', () => {
    const proj = getActiveProject();
    if (proj && !isChatbotProject(proj)) hiddenLayersEl.value = String(proj.hiddenLayerCount);
  });

  if (toggleHiddenLayersBtn) {
    toggleHiddenLayersBtn.addEventListener('click', () => {
      setHiddenLayersDrawerOpen(!hiddenLayersDrawerOpen);
    });
  }
  if (closeHiddenLayersDrawerBtn) {
    closeHiddenLayersDrawerBtn.addEventListener('click', () => {
      setHiddenLayersDrawerOpen(false);
    });
  }
  if (addHiddenLayerBtn) {
    addHiddenLayerBtn.addEventListener('click', () => {
      const proj = getActiveProject();
      if (!proj || isChatbotProject(proj)) return;
      updateHiddenLayerCountFromUI((proj.hiddenLayerCount || 0) + 1, true);
    });
  }
  if (removeHiddenLayerBtn) {
    removeHiddenLayerBtn.addEventListener('click', () => {
      const proj = getActiveProject();
      if (!proj || isChatbotProject(proj)) return;
      updateHiddenLayerCountFromUI(Math.max(0, (proj.hiddenLayerCount || 0) - 1), hiddenLayersDrawerOpen);
    });
  }

  outputNeuronsEl.addEventListener('input', () => {
    const proj = getActiveProject();
    if (!proj || isChatbotProject(proj) || !proj.network || state.anim) return;
    const nextVal = clampInt(outputNeuronsEl.value, 1, 1024, proj.outputCount);
    proj.outputCount = nextVal;
    rebuildActiveNetwork();
  });
  outputNeuronsEl.addEventListener('blur', () => {
    const proj = getActiveProject();
    if (proj && !isChatbotProject(proj)) outputNeuronsEl.value = String(proj.outputCount);
  });

  toggleWeightsBtn.addEventListener('click', () => {
    state.showWeightsBias = !state.showWeightsBias;
    toggleWeightsBtn.setAttribute('aria-pressed', String(state.showWeightsBias));
    const strong = toggleWeightsBtn.querySelector('strong');
    if (strong) {
      strong.textContent = state.showWeightsBias ? 'Shown' : 'Hidden';
    }
    drawNetwork();
  });

  downloadModelBtn.addEventListener('click', async () => {
    const proj = getActiveProject();
    if (!proj || !proj.hasTrained) return;

    if (isChatbotProject(proj)) {
      const payload = {
        kind: 'chatbot-model',
        projectType: 'chatbot',
        projectName: proj.name,
        exportedAt: new Date().toISOString(),
        chatbotState: proj.chatbotModel.exportState(),
        segmentCount: proj.chatbotSegments?.length || 0,
      };
      const jsonStr = JSON.stringify(payload);
      const blob = new Blob([jsonStr], { type: 'application/json' });
      const url = URL.createObjectURL(blob);
      const link = document.createElement('a');
      const slug = proj.name.toLowerCase().replace(/[^a-z0-9]+/g, '-');
      link.href = url;
      link.download = `${slug}-token-chatbot.json`;
      document.body.appendChild(link);
      link.click();
      link.remove();
      URL.revokeObjectURL(url);
      return;
    }

    const allPairs = await ensureEncodedPairsAsync(proj);
    const priorMem = encodeLearnedMemoryPairs(proj, null, 240);
    const payload = exportNetworkModel(proj.network, {
      projectName: proj.name,
      projectType: proj.projectType,
      bits: proj.precisionBits || 16,
      trainedPairs: priorMem.length > 0 ? allPairs.concat(priorMem) : allPairs,
    });
    const paramStats = computeNetworkStorageStats(proj.network, proj.precisionBits || 16, {
      trainedPairs: [],
    });
    const jsonStr = paramStats.totalParams > 100000 ? JSON.stringify(payload) : JSON.stringify(payload, null, 2);
    const blob = new Blob([jsonStr], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    const slug = proj.name.toLowerCase().replace(/[^a-z0-9]+/g, '-');
    link.href = url;
    link.download = `${slug}-neural-network.json`;
    document.body.appendChild(link);
    link.click();
    link.remove();
    URL.revokeObjectURL(url);
  });

  precisionBitsSelect.addEventListener('change', () => {
    const proj = getActiveProject();
    if (!proj || !proj.network || state.anim) return;
    const nextBits = Number(precisionBitsSelect.value) || 16;
    const prevStats = computeNetworkStorageStats(
      proj.network,
      proj.precisionBits,
      getProjectExportMeta(proj)
    );
    proj.precisionBits = nextBits;
    proj.network.setPrecision(proj.precisionBits);
    const nextStats = computeNetworkStorageStats(
      proj.network,
      proj.precisionBits,
      getProjectExportMeta(proj)
    );
    proj.lastSizeDelta = {
      kind: 'precision',
      dNeurons: 0,
      dBiases: 0,
      dWeights: 0,
      dRawBytes: nextStats.rawBytes - prevStats.rawBytes,
      dDownloadBytes: nextStats.downloadBytes - prevStats.downloadBytes,
      bits: proj.precisionBits,
    };
    renderProjectSizePanel(proj);
    persistProject(proj, true);
    drawNetwork();
  });

  toggleLeftSidebarBtn.addEventListener('click', () => {
    state.leftSidebarOpen = !state.leftSidebarOpen;
    body.classList.toggle('left-sidebar-open', state.leftSidebarOpen);
    toggleLeftSidebarBtn.setAttribute('aria-expanded', String(state.leftSidebarOpen));
    leftSidebar.setAttribute('aria-hidden', String(!state.leftSidebarOpen));
  });

  toggleSidebarBtn.addEventListener('click', () => {
    state.sidebarOpen = !state.sidebarOpen;
    body.classList.toggle('sidebar-open', state.sidebarOpen);
    toggleSidebarBtn.setAttribute('aria-expanded', String(state.sidebarOpen));
    sidebar.setAttribute('aria-hidden', String(!state.sidebarOpen));
  });

  newProjectBtn.addEventListener('click', openNewProjectModal);
  if (newChatbotBtn) newChatbotBtn.addEventListener('click', openNewChatbotModal);
  emptyCreateBtn.addEventListener('click', openNewProjectModal);

  newModelBtn.addEventListener('click', () => {
    const proj = getActiveProject();
    if (!proj || state.anim) return;
    if (proj.hasTrained) {
      openClearWeightsModal();
    } else {
      rebuildActiveNetwork();
    }
  });

  if (clearWeightsBtn) clearWeightsBtn.addEventListener('click', openClearWeightsModal);
  if (cbClearWeightsBtn) cbClearWeightsBtn.addEventListener('click', openClearWeightsModal);
  if (cancelClearWeightsBtn) cancelClearWeightsBtn.addEventListener('click', closeClearWeightsModal);
  if (confirmClearWeightsBtn) confirmClearWeightsBtn.addEventListener('click', performClearModelWeights);

  validationSplitSelect.addEventListener('change', () => {
    const proj = getActiveProject();
    if (!proj || state.anim) return;
    proj.validationSplit = validationSplitSelect.value;
    renderDatasetSummary(proj, { forceRebuild: true });
    persistProject(proj, true);
  });

  validationToleranceSelect.addEventListener('change', async () => {
    const proj = getActiveProject();
    if (!proj || !proj.network || state.anim) return;
    proj.tolerance = validationToleranceSelect.value;
    if (proj.validationReport && proj.hasTrained) {
      const allPairs = await ensureEncodedPairsAsync(proj);
      const { valPairs } = splitDatasetForValidation(allPairs, proj.validationSplit);
      const targetPairs = valPairs.length > 0 ? valPairs : allPairs;
      const compactVocab = deduplicateVocab(allPairs);
      const shardResults = await computePool.runShards(
        'validate_shard',
        targetPairs,
        (valShard) => ({
          layerSizes: proj.network.layerSizes.slice(),
          precisionBits: proj.precisionBits,
          masterWeights: proj.network.masterWeights,
          masterBiases: proj.network.masterBiases,
          valShard,
          vocab: compactVocab,
          outputCount: proj.outputCount,
          tolerance: proj.tolerance,
        })
      );
      const rows = [];
      let passed = 0;
      let sumRmse = 0;
      let rmseCount = 0;
      for (const s of shardResults) {
        rows.push(...s.rows);
        passed += s.passed;
        sumRmse += s.sumRmse;
        rmseCount += s.rmseCount;
      }
      proj.validationReport = {
        ...proj.validationReport,
        total: rows.length,
        passed,
        avgRmse: rmseCount > 0 ? (sumRmse / rmseCount).toFixed(3) : '0.000',
        tolerance: proj.tolerance,
        rows,
      };
      renderValidationReport(proj);
    }
    persistProject(proj, true);
  });

  autoTestCheckbox.addEventListener('change', () => {
    const proj = getActiveProject();
    if (!proj || state.anim) return;
    proj.autoTestAfterTraining = autoTestCheckbox.checked;
    persistProject(proj, true);
  });

  runValidationBtn.addEventListener('click', async () => {
    const proj = getActiveProject();
    if (!proj || !proj.network || state.anim) return;
    setActionButtonsDisabled(true);
    try {
      const allPairs = await ensureEncodedPairsAsync(proj);
      if (allPairs.length === 0) {
        setActionButtonsDisabled(false);
        return;
      }

      const { valPairs } = splitDatasetForValidation(allPairs, proj.validationSplit);
      const targetPairs = valPairs.length > 0 ? valPairs : allPairs;
      const priorMem = encodeLearnedMemoryPairs(proj, null, 120);
      const fullVocab = priorMem.length > 0 ? allPairs.concat(priorMem) : allPairs;

      startValidationSequence(proj, targetPairs, fullVocab);
      scheduleAnimTick(state.anim);
    } catch (err) {
      state.anim = null;
      setActionButtonsDisabled(false);
      updateComputePanelUI(err?.message || 'Validation failed to start');
    }
  });

  imageUploadInput.addEventListener('change', (e) => {
    const proj = getActiveProject();
    const file = e.target.files && e.target.files[0];
    if (!file || !proj) return;

    const reader = new FileReader();
    reader.onerror = () => {
      if (imageStatusEl) imageStatusEl.textContent = 'Could not read selected image file.';
      imageUploadInput.value = '';
    };
    reader.onload = () => {
      const img = new Image();
      img.onerror = () => {
        if (imageStatusEl) imageStatusEl.textContent = 'Unsupported or corrupt image file.';
        imageUploadInput.value = '';
      };
      img.onload = () => {
        const count = proj.inputCount;
        const cols = Math.max(1, Math.ceil(Math.sqrt(count)));
        const rows = Math.max(1, Math.ceil(count / cols));

        const off = document.createElement('canvas');
        off.width = cols;
        off.height = rows;
        const offCtx = off.getContext('2d');
        offCtx.drawImage(img, 0, 0, cols, rows);

        const data = offCtx.getImageData(0, 0, cols, rows).data;
        const pixelNums = [];
        for (let i = 0; i < count; i++) {
          const offset = i * 4;
          const r = data[offset] || 0;
          const g = data[offset + 1] || 0;
          const b = data[offset + 2] || 0;
          const lum = (0.299 * r + 0.587 * g + 0.114 * b) / 255;
          pixelNums.push((Math.round(lum * 1000) / 1000).toFixed(3));
        }

        imagePreviewCanvas.width = cols;
        imagePreviewCanvas.height = rows;
        const prevCtx = imagePreviewCanvas.getContext('2d');
        prevCtx.drawImage(off, 0, 0);
        imagePreviewCanvas.hidden = false;

        const vecStr = pixelNums.join(', ');
        inputField.value = vecStr;
        if (proj.projectType === 'image-compress') {
          expectedOutputField.value = vecStr;
          proj.expectedOutputValue = vecStr;
          const outRes = proj.network.forward(pixelNums.map(Number));
          if (imageReconstructedCanvas) {
            drawVectorOnCanvas(imageReconstructedCanvas, outRes.output, proj.outputCount);
          }
          const cmp = computeCompressionMetrics(
            proj.network,
            pixelNums.map(Number),
            outRes.output,
            outRes.activations
          );
          imageStatusEl.textContent = `${file.name} -> ${count}px · ${cmp.ratio}x compress · PSNR ${cmp.psnr} dB`;
        } else {
          imageStatusEl.textContent = `${file.name} -> ${count} pixel numbers`;
        }
        updateNumbersPreview();
        persistProject(proj, true);
        imageUploadInput.value = '';
      };
      img.src = String(reader.result || '');
    };
    reader.readAsDataURL(file);
  });

  inputField.addEventListener('input', () => {
    updateNumbersPreview();
    const proj = getActiveProject();
    if (proj) persistProject(proj, false);
  });
  expectedOutputField.addEventListener('input', () => {
    updateNumbersPreview();
    const proj = getActiveProject();
    if (proj) persistProject(proj, false);
  });

  fileUploadInput.addEventListener('change', (e) => {
    const proj = getActiveProject();
    const file = e.target.files && e.target.files[0];
    if (!file || !proj) return;

    fileStatusEl.textContent = `Processing ${file.name} in background worker...`;
    const reader = new FileReader();
    reader.onerror = () => {
      fileStatusEl.textContent = 'Could not read uploaded dataset file.';
      fileUploadInput.value = '';
    };
    reader.onload = async () => {
      try {
        const content = String(reader.result || '');
        const parsed = await computePool.runTask('parse_file', {
          filename: file.name,
          content,
        });

        if (parsed.kind === 'model') {
          const model = parsed.model;
          const nn = NeuralNetwork.fromExport(model);
          const sizes = nn.layerSizes;

          proj.projectType = model.projectType || proj.projectType;
          proj.inputCount = sizes[0];
          proj.hiddenLayerCount = Math.max(0, sizes.length - 2);
          proj.hiddenCounts = sizes.slice(1, -1);
          proj.outputCount = sizes[sizes.length - 1];
          proj.network = nn;
          proj.uploadedFileId = null;
          proj.uploadedSamples = [];
          proj.encodedPairsCache = null;
          proj.datasetStats = null;
          proj.uploadedFileName = `${file.name} (Trained Model)`;
          proj.sessionPairs = (model.trainedPairs || []).map((p) => ({
            inputRaw: String(p.input ?? ''),
            outputRaw: String(p.output ?? ''),
          }));
          proj.hasTrained = true;
          proj.trainingStatus = 'completed';
          proj.trainingProgress = null;
          proj.precisionBits = Number(model.precision?.bits) || proj.precisionBits;
          proj.lastSizeDelta = null;
          proj.inTestingArea = true;
          proj.validationReport = null;
          if (proj.sessionPairs.length > 0) {
            proj.inputValue = proj.sessionPairs[0].inputRaw;
            proj.expectedOutputValue = proj.sessionPairs[0].outputRaw;
          }
          proj.lastResult = {
            modeLabel: 'Model Loaded',
            predictedLabel: `Restored ${sizes.join('-')} (${proj.sessionPairs.length} pairs)`,
            rawVector: roundVec(new Array(proj.outputCount).fill(0), 3),
            hasExpected: false,
            isCorrect: null,
            note: 'Ready to Test',
          };
          syncUIFromProject(proj);
          persistProject(proj, true);
          scrollToTestingArea();
          return;
        }

        if (parsed.samples.length === 0) {
          fileStatusEl.textContent = 'File contained no valid input/output pairs.';
          return;
        }

        const fileRecord = {
          id: `file-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
          name: file.name,
          sizeBytes: file.size || content.length,
          uploadedAt: Date.now(),
          samples: parsed.samples,
          datasetStats: parsed,
        };

        state.driveDirtyFiles.add(fileRecord.id);
        state.savedFiles.unshift(fileRecord);
        await attachSavedFileToActiveProject(fileRecord);
        renderDriveStorageDashboardUI();
      } catch (err) {
        fileStatusEl.textContent = err.message || 'Could not parse file.';
      } finally {
        fileUploadInput.value = '';
      }
    };
    reader.readAsText(file);
  });

  clearFileBtn.addEventListener('click', () => {
    const proj = getActiveProject();
    if (!proj || state.anim) return;
    proj.uploadedFileId = null;
    proj.uploadedSamples = [];
    proj.encodedPairsCache = null;
    proj.datasetStats = null;
    proj.uploadedFileName = '';
    proj.validationReport = null;
    proj.inTestingArea = false;
    proj.trainingProgress = null;
    if (proj.trainingStatus === 'paused') proj.trainingStatus = 'idle';
    fileUploadInput.value = '';
    syncUIFromProject(proj);
    persistProject(proj, true);
  });

  const handleResumeOrPauseClick = () => {
    const active = getActiveProject();
    if (isChatbotProject(active)) {
      if ((state.bgTrain && state.bgTrain.mode === 'chatbot') || (state.anim && state.anim.type === 'chatbot_train')) {
        pauseChatbotTraining();
      } else {
        startChatbotTraining(true);
      }
      return;
    }
    if ((state.bgTrain && state.bgTrain.mode === 'neural') || (state.anim && state.anim.type === 'train')) {
      pauseActiveTraining();
    } else {
      beginOrResumeTraining(true);
    }
  };
  startBtn.addEventListener('click', () => beginOrResumeTraining(false));
  resumeBtn.addEventListener('click', handleResumeOrPauseClick);
  if (cbResumeBtn) cbResumeBtn.addEventListener('click', handleResumeOrPauseClick);
  topResumeBtn.addEventListener('click', handleResumeOrPauseClick);

  // Token-Based Chatbot Event Listeners
  if (cbFileUploadInput) {
    cbFileUploadInput.addEventListener('change', (e) => {
      const proj = getActiveProject();
      const file = e.target.files && e.target.files[0];
      if (!file || !proj || !isChatbotProject(proj)) return;
      const reader = new FileReader();
      reader.onerror = () => {
        if (cbFileStatusEl) cbFileStatusEl.textContent = 'Could not read text file.';
        cbFileUploadInput.value = '';
      };
      reader.onload = async () => {
        try {
          const content = String(reader.result || '');
          if (file.name.toLowerCase().endsWith('.json')) {
            try {
              const maybeModel = JSON.parse(content);
              if (maybeModel && maybeModel.kind === 'chatbot-model' && maybeModel.chatbotState) {
                proj.chatbotModel = TokenChatbotModel.fromExport(maybeModel.chatbotState);
                proj.chatbotOrder = proj.chatbotModel.maxOrder;
                proj.chatbotPenaltyRule = proj.chatbotModel.penaltyRule;
                proj.uploadedFileName = `${file.name} (Loaded Chatbot)`;
                proj.hasTrained = true;
                proj.trainingStatus = 'completed';
                syncUIFromProject(proj);
                persistProject(proj, true);
                cbFileUploadInput.value = '';
                return;
              }
            } catch (_) {
              // Segment as raw JSON/text below
            }
          }
          await segmentAndAttachRawTextToChatbot(proj, file.name, content, true);
        } catch (err) {
          if (cbFileStatusEl) cbFileStatusEl.textContent = err?.message || 'Could not process text file.';
        } finally {
          cbFileUploadInput.value = '';
        }
      };
      reader.readAsText(file);
    });
  }

  if (cbClearFileBtn) {
    cbClearFileBtn.addEventListener('click', () => {
      const proj = getActiveProject();
      if (!proj || !isChatbotProject(proj) || state.anim) return;
      proj.uploadedFileId = null;
      proj.uploadedFileName = '';
      proj.chatbotRawText = '';
      proj.chatbotSegments = [];
      proj.trainingProgress = null;
      if (proj.trainingStatus === 'paused') proj.trainingStatus = 'idle';
      if (cbRawTextInput) cbRawTextInput.value = '';
      syncUIFromProject(proj);
      persistProject(proj, true);
    });
  }

  if (cbApplyTextBtn) {
    cbApplyTextBtn.addEventListener('click', async () => {
      const proj = getActiveProject();
      if (!proj || !isChatbotProject(proj) || state.anim) return;
      const raw = cbRawTextInput ? cbRawTextInput.value.trim() : '';
      if (!raw) {
        if (cbFileStatusEl) cbFileStatusEl.textContent = 'Paste some text first.';
        return;
      }
      try {
        await segmentAndAttachRawTextToChatbot(proj, 'Pasted Raw Text', raw, false);
      } catch (err) {
        if (cbFileStatusEl) cbFileStatusEl.textContent = err?.message || 'Could not segment raw text.';
      }
    });
  }

  if (cbSegmentModeSelect) {
    cbSegmentModeSelect.addEventListener('change', async () => {
      const proj = getActiveProject();
      if (!proj || !isChatbotProject(proj) || state.anim) return;
      proj.chatbotSegmentMode = cbSegmentModeSelect.value || 'sentences';
      if (proj.chatbotRawText && proj.chatbotRawText.trim()) {
        try {
          await segmentAndAttachRawTextToChatbot(
            proj,
            proj.uploadedFileName || 'Raw Text',
            proj.chatbotRawText,
            false
          );
        } catch (err) {
          if (cbFileStatusEl) cbFileStatusEl.textContent = err?.message || 'Could not re-segment text.';
        }
      } else {
        persistProject(proj, true);
      }
    });
  }

  if (cbContextOrderSelect) {
    cbContextOrderSelect.addEventListener('change', () => {
      const proj = getActiveProject();
      if (!proj || !isChatbotProject(proj) || state.anim) return;
      const val = cbContextOrderSelect.value || 'unlimited';
      const defaultProg = val === 'unlimited' || val === 'all5' || Number(val) >= 2;
      let maxSegLen = 5;
      for (let i = 0; i < (proj.chatbotSegments?.length || 0); i++) {
        const l = proj.chatbotSegments[i]?.tokens?.length || 0;
        if (l > maxSegLen) maxSegLen = l;
      }
      const plan = resolveNgramCyclePlan(
        val,
        val === 'unlimited' || val === 'all5' ? true : Number(val) === 5 ? true : defaultProg,
        maxSegLen
      );
      proj.chatbotOrderMode = plan.modeKey;
      proj.chatbotOrder = plan.maxOrder;
      proj.chatbotProgressive = plan.progressive;
      if (proj.chatbotModel) {
        proj.chatbotModel.maxOrder = plan.maxOrder;
        proj.chatbotModel.orderMode = plan.modeKey;
        proj.chatbotModel.progressiveCycles = plan.progressive;
      }
      renderChatbotSidebarUI(proj);
      renderChatbotDashboardUI(proj);
      persistProject(proj, true);
    });
  }

  if (cbProgressiveCyclesCheckbox) {
    cbProgressiveCyclesCheckbox.addEventListener('change', () => {
      const proj = getActiveProject();
      if (!proj || !isChatbotProject(proj) || state.anim) return;
      let maxSegLen = 5;
      for (let i = 0; i < (proj.chatbotSegments?.length || 0); i++) {
        const l = proj.chatbotSegments[i]?.tokens?.length || 0;
        if (l > maxSegLen) maxSegLen = l;
      }
      const plan = resolveNgramCyclePlan(
        proj.chatbotOrderMode || proj.chatbotOrder || 'unlimited',
        cbProgressiveCyclesCheckbox.checked,
        maxSegLen
      );
      proj.chatbotOrder = plan.maxOrder;
      proj.chatbotProgressive = plan.progressive;
      if (proj.chatbotModel) {
        proj.chatbotModel.maxOrder = plan.maxOrder;
        proj.chatbotModel.progressiveCycles = plan.progressive;
      }
      renderChatbotDashboardUI(proj);
      persistProject(proj, true);
    });
  }

  if (cbPenaltyRuleSelect) {
    cbPenaltyRuleSelect.addEventListener('change', () => {
      const proj = getActiveProject();
      if (!proj || !isChatbotProject(proj) || state.anim) return;
      proj.chatbotPenaltyRule = cbPenaltyRuleSelect.value || 'standard';
      if (proj.chatbotModel) proj.chatbotModel.penaltyRule = proj.chatbotPenaltyRule;
      persistProject(proj, true);
    });
  }

  if (cbEpochsSelect) {
    cbEpochsSelect.addEventListener('change', () => {
      const proj = getActiveProject();
      if (!proj || !isChatbotProject(proj) || state.anim) return;
      proj.chatbotPasses = Number(cbEpochsSelect.value) || 2;
      persistProject(proj, true);
    });
  }

  if (cbTrainBtn) {
    cbTrainBtn.addEventListener('click', () => startChatbotTraining(false));
  }

  function handleChatbotPredictOrReply(fullReply) {
    const proj = getActiveProject();
    if (!proj || !isChatbotProject(proj) || !proj.chatbotModel || state.anim) return;
    const promptText = cbChatInput ? cbChatInput.value.trim() : '';
    if (!promptText) return;
    proj.inputValue = promptText;

    // Auto-resolve expected full output sentence from Expected field or matching trained segment
    let expectedText = cbExpectedInput ? cbExpectedInput.value.trim() : '';
    const promptTokens = tokenizeWords(promptText);
    if (!expectedText && Array.isArray(proj.chatbotSegments) && proj.chatbotSegments.length > 0) {
      const promptNorm = promptTokens.join(' ');
      const matchedSeg = proj.chatbotSegments.find((seg) => {
        const qNorm = tokenizeWords(seg.questionText || '').join(' ');
        if (qNorm && qNorm === promptNorm) return true;
        const fullNorm = tokenizeWords(seg.text || '').join(' ');
        return fullNorm && promptNorm && fullNorm.startsWith(promptNorm);
      });
      if (matchedSeg) {
        if (matchedSeg.hasExplicitQA && matchedSeg.targetText) {
          expectedText = matchedSeg.targetText;
        } else if (Array.isArray(matchedSeg.tokens) && matchedSeg.tokens.length > promptTokens.length) {
          expectedText = formatTokensToText(matchedSeg.tokens.slice(promptTokens.length));
        } else {
          expectedText = matchedSeg.targetText || matchedSeg.text || '';
        }
      }
    }

    const evalRes = proj.chatbotModel.evaluatePromptWithGrams(promptText, expectedText);
    const maxCtx = Number.isFinite(proj.chatbotModel.maxOrder) ? proj.chatbotModel.maxOrder : Math.max(8, promptTokens.length);
    const pred = proj.chatbotModel.predictNext(promptTokens);
    const displayText = fullReply
      ? evalRes.unlimitedText || '(no trained continuation yet)'
      : pred.predictedToken || '(unknown)';

    proj.chatbotLastWrongWord = pred.predictedToken || '';
    const firstChain = fullReply && evalRes.chainSteps?.length > 0 ? evalRes.chainSteps[0] : null;
    const firstChainOrd = firstChain ? firstChain.matchedOrder || firstChain.orderUsed || 1 : 1;
    proj.chatbotLastStep = firstChain
      ? {
          prefixTokens: firstChain.prefixTokens,
          orderUsed: firstChainOrd,
          targetOrder: firstChainOrd,
          beforePredicted: firstChain.predictedToken || '(none)',
          targetToken: firstChain.expectedToken || firstChain.predictedToken || '(none)',
          hit: firstChain.hit !== false,
          candidates: firstChain.candidates || [],
        }
      : {
          prefixTokens: promptTokens.length > 0 ? promptTokens : ['...'],
          orderUsed: pred.matchedOrder || promptTokens.length,
          targetOrder: maxCtx,
          beforePredicted: pred.predictedToken || '(none)',
          targetToken: pred.predictedToken || '(none)',
          hit: true,
          candidates: pred.candidates || [],
        };

    // Update top Input / Bigram / Trigram / Unlimited Full Sentence display cleanly
    updateChatbotTopIoDisplay({
      question: evalRes.questionText || promptText,
      bigram: evalRes.bigramText,
      trigram: evalRes.trigramText,
      generated: fullReply
        ? firstChain?.generatedSoFar || evalRes.unlimitedText
        : pred.predictedToken || '(unknown)',
      expected: evalRes.expectedText || expectedText || '-',
      exactMatch: fullReply ? !firstChain && evalRes.exactMatch : false,
      badgeText: fullReply && evalRes.chainSteps?.length > 1
        ? `Predicting Word 1/${evalRes.chainSteps.length} (${firstChainOrd}-Gram)...`
        : evalRes.exactMatch
          ? 'This is the sentence · Correct ✓'
          : expectedText
            ? 'Comparing sentence...'
            : 'Predicted with Unlimited N-Grams',
    });

    proj.chatbotChatLog.push({ role: 'me', text: promptText });
    proj.chatbotChatLog.push({
      role: 'bot',
      text: fullReply
        ? `${displayText}${evalRes.exactMatch ? '  ✓ Correct Sentence' : ''}`
        : displayText,
    });
    renderChatbotChatLog(proj);

    const candSummary = (pred.candidates || [])
      .map((c) => `${c.token} (${c.pct}%)`)
      .join(' · ');

    showChatbotPredictionBox(proj, {
      modeLabel: fullReply
        ? `Unlimited ∞G Reply (2G/3G/${evalRes.highestOrder}G)`
        : `Predicted Next Word (${pred.matchedOrder || maxCtx}-Gram)`,
      predictedLabel: displayText,
      rawVector: [],
      hasExpected: Boolean(expectedText && fullReply),
      isCorrect: expectedText && fullReply ? evalRes.exactMatch : null,
      note: candSummary || 'Train more raw text to expand vocabulary',
    });

    setActionButtonsDisabled(true);
    state.anim = {
      type: 'chatbot_test',
      phase: 'predict',
      startTime: performance.now(),
      predictDur: fullReply && evalRes.chainSteps?.length > 1 ? 650 : 900,
      penalizeDur: 0,
      correctDur: fullReply && evalRes.chainSteps?.length > 1 ? 550 : 900,
      isPenaltyDemo: false,
      currentStep: proj.chatbotLastStep,
      chainSteps: fullReply ? evalRes.chainSteps || [] : [],
      chainIdx: 0,
      evalRes: fullReply ? evalRes : null,
    };
    persistProject(proj, true);
    scheduleAnimTick(state.anim);
  }

  if (cbPredictBtn) cbPredictBtn.addEventListener('click', () => handleChatbotPredictOrReply(false));
  if (cbReplyBtn) cbReplyBtn.addEventListener('click', () => handleChatbotPredictOrReply(true));
  if (cbChatInput) {
    cbChatInput.addEventListener('keydown', (e) => {
      if (e.key === 'Enter') {
        e.preventDefault();
        handleChatbotPredictOrReply(true);
      }
    });
  }

  if (cbPenalizeBtn) {
    cbPenalizeBtn.addEventListener('click', () => {
      const proj = getActiveProject();
      if (!proj || !isChatbotProject(proj) || !proj.chatbotModel || state.anim) return;
      const promptText = cbChatInput ? cbChatInput.value.trim() : '';
      const rightWord = cbCorrectInput ? cbCorrectInput.value.trim() : '';
      if (!promptText || !rightWord) return;

      const wrongTok =
        proj.chatbotLastWrongWord ||
        proj.chatbotModel.predictNext(tokenizeWords(promptText)).predictedToken ||
        '';

      const fixRes = proj.chatbotModel.applyManualPenaltyAndCorrection(
        promptText,
        wrongTok,
        rightWord
      );
      if (!fixRes) return;

      proj.chatbotLastStep = {
        prefixTokens: fixRes.promptTokens,
        orderUsed: fixRes.promptTokens.length,
        targetOrder: Number.isFinite(proj.chatbotModel.maxOrder)
          ? proj.chatbotModel.maxOrder
          : Math.max(fixRes.promptTokens.length, 5),
        beforePredicted: fixRes.penalizedToken,
        targetToken: fixRes.correctedTo,
        hit: false,
        candidates: fixRes.candidates,
      };
      proj.chatbotLastWrongWord = fixRes.correctedTo;

      proj.chatbotChatLog.push({
        role: 'penalty',
        text: `Penalized "${fixRes.penalizedToken}" → Taught Right Word "${rightWord}" after "${promptText}"`,
      });
      renderChatbotChatLog(proj);

      const candSummary = (fixRes.candidates || [])
        .map((c) => `${c.token} (${c.pct}%)`)
        .join(' · ');

      showChatbotPredictionBox(proj, {
        modeLabel: 'Penalized & Corrected',
        predictedLabel: `"${fixRes.penalizedToken}" penalized → "${fixRes.correctedTo}"`,
        rawVector: [],
        hasExpected: true,
        isCorrect: false,
        note: candSummary,
      });

      setActionButtonsDisabled(true);
      state.anim = {
        type: 'chatbot_test',
        phase: 'predict',
        startTime: performance.now(),
        predictDur: 900,
        penalizeDur: 1100,
        correctDur: 900,
        isPenaltyDemo: true,
        currentStep: proj.chatbotLastStep,
      };
      renderChatbotDashboardUI(proj);
      persistProject(proj, true);
      scheduleAnimTick(state.anim);
    });
  }

  if (autoAdjustSegmentBtn) {
    autoAdjustSegmentBtn.addEventListener('click', () => startAutoAdjustSegmentTraining());
  }

  if (chartTabOutput && chartTabEpochs) {
    chartTabOutput.addEventListener('click', () => {
      state.chartTab = 'output';
      renderSidebarOutputChart(getActiveProject());
    });
    chartTabEpochs.addEventListener('click', () => {
      state.chartTab = 'epochs';
      renderSidebarOutputChart(getActiveProject());
    });
  }

  testBtn.addEventListener('click', async () => {
    const proj = getActiveProject();
    if (!proj || !proj.network || state.anim) return;

    const manualIn = inputField.value.trim();
    const expectedRaw = expectedOutputField.value.trim();

    if (!manualIn) {
      showPredictionResult(
        {
          modeLabel: 'Test',
          predictedLabel: 'Enter an Input to test',
          rawVector: roundVec(new Array(proj.outputCount).fill(0), 3),
          hasExpected: false,
          isCorrect: null,
        },
        false
      );
      return;
    }

    setActionButtonsDisabled(true);
    try {
      const testInputVec = encodeTextToVector(manualIn, proj.inputCount, { isTarget: false }).vector;
      const allPairs = await ensureEncodedPairsAsync(proj);
      const priorMem = encodeLearnedMemoryPairs(proj, null, 80);
      const vocab = deduplicateVocab(priorMem.length > 0 ? allPairs.concat(priorMem) : allPairs);
      const numWeightLayers = proj.network.layerSizes.length - 1;

      state.anim = {
        type: 'test',
        mode: 'interactive',
        phase: 'forward',
        startTime: performance.now(),
        forwardDur: Math.max(1300, numWeightLayers * 450),
        testInputVec,
        expectedRaw,
        vocab,
      };
      scheduleAnimTick(state.anim);
    } catch (err) {
      state.anim = null;
      setActionButtonsDisabled(false);
      showPredictionResult(
        {
          modeLabel: 'Test Error',
          predictedLabel: err?.message || 'Could not evaluate test input',
          rawVector: roundVec(new Array(proj.outputCount).fill(0), 3),
          hasExpected: false,
          isCorrect: null,
        },
        false
      );
    }
  });

  canvas.addEventListener('mousemove', (e) => {
    if (!state.layout.nodes.length || !getActiveProject()) return;
    const rect = canvas.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;
    const hitR = state.layout.radius + 5;

    let found = null;
    for (let l = 0; l < state.layout.nodes.length; l++) {
      for (let i = 0; i < state.layout.nodes[l].length; i++) {
        const node = state.layout.nodes[l][i];
        const dx = mx - node.x;
        const dy = my - node.y;
        if (dx * dx + dy * dy <= hitR * hitR) {
          found = { layer: l, index: node.actualIndex !== undefined ? node.actualIndex : i };
          break;
        }
      }
      if (found) break;
    }

    const changed =
      (found === null && state.hoverNode !== null) ||
      (found !== null &&
        (!state.hoverNode ||
          state.hoverNode.layer !== found.layer ||
          state.hoverNode.index !== found.index));

    if (changed) {
      state.hoverNode = found;
      canvas.style.cursor = found ? 'pointer' : 'default';
      if (!state.anim) drawNetwork();
    }
  });

  canvas.addEventListener('mouseleave', () => {
    if (state.hoverNode) {
      state.hoverNode = null;
      canvas.style.cursor = 'default';
      if (!state.anim) drawNetwork();
    }
  });

  newProjectModal.addEventListener('click', (e) => {
    if (e.target === newProjectModal) closeNewProjectModal();
  });

  deleteConfirmModal.addEventListener('click', (e) => {
    if (e.target === deleteConfirmModal) closeDeleteConfirmModal();
  });

  if (clearWeightsModal) {
    clearWeightsModal.addEventListener('click', (e) => {
      if (e.target === clearWeightsModal) closeClearWeightsModal();
    });
  }

  newProjectNameInput.addEventListener('keydown', (e) => {
    if (e.key === 'Enter') {
      e.preventDefault();
      confirmNewProjectBtn.click();
    }
  });

  window.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') {
      if (!newProjectModal.hidden) closeNewProjectModal();
      if (!deleteConfirmModal.hidden) closeDeleteConfirmModal();
      if (clearWeightsModal && !clearWeightsModal.hidden) closeClearWeightsModal();
    }
  });

  // Save lightweight paused checkpoint on tab close ONLY when Drive is authenticated
  function flushEmergencyCheckpointToDrive() {
    if (!DB || !DB.isAuthenticated()) return;
    const proj = getActiveProject();
    if (!proj) return;
    writeSyncCheckpointSnapshot(true, true);
    if (state.localRecoverySnapshot) {
      DB.saveSyncRecovery(state.localRecoverySnapshot, { keepalive: true });
    }
  }

  window.addEventListener('beforeunload', flushEmergencyCheckpointToDrive);
  window.addEventListener('pagehide', flushEmergencyCheckpointToDrive);

  document.addEventListener('visibilitychange', () => {
    if (document.visibilityState === 'hidden' && DB.isAuthenticated()) {
      writeSyncCheckpointSnapshot(false, true);
    }
  });

  const resizeObserver = new ResizeObserver(() => resizeCanvas());
  resizeObserver.observe(stage);
  window.addEventListener('resize', resizeCanvas);

  // =========================================================================
  // 10-Minute Personal Google Drive Log Scheduler & Workspace Restoration
  // =========================================================================
  function updateSyncCountdownBadge() {
    if (!driveSyncTimerEl || !DB.isAuthenticated() || !state.driveSyncNextAt) return;
    const remSec = Math.max(0, Math.ceil((state.driveSyncNextAt - Date.now()) / 1000));
    const mm = String(Math.floor(remSec / 60)).padStart(2, '0');
    const ss = String(remSec % 60).padStart(2, '0');
    driveSyncTimerEl.textContent = state.driveSyncBusy ? 'Syncing...' : `Drive ${mm}:${ss}`;
  }

  function stopDriveAutoSync() {
    if (state.driveSyncTimerId) {
      clearInterval(state.driveSyncTimerId);
      state.driveSyncTimerId = null;
    }
    if (state.driveCountdownTimerId) {
      clearInterval(state.driveCountdownTimerId);
      state.driveCountdownTimerId = null;
    }
    state.driveSyncNextAt = 0;
  }

  /**
   * Flushes locally queued changes + status log to Google Drive ONLY on the 10-minute timer
   * or explicit user Sync/Sign-out actions, keeping all intermediate work fast & local.
   */
  async function syncPlatformToDriveNow(reason = '10-min-auto-log') {
    if (!DB || !DB.isAuthenticated() || state.driveSyncBusy) return;
    state.driveSyncBusy = true;
    updateSyncCountdownBadge();
    try {
      const dirtyProjIds = Array.from(state.driveDirtyProjects);
      for (const pid of dirtyProjIds) {
        const proj = state.projects.find((p) => p.id === pid);
        if (proj) {
          await DB.saveProjectRecord(serializeProjectForDB(proj));
        }
        state.driveDirtyProjects.delete(pid);
      }

      const deletedProjIds = Array.from(state.driveDeletedProjects);
      for (const pid of deletedProjIds) {
        await DB.deleteProjectRecord(pid);
        state.driveDeletedProjects.delete(pid);
      }

      const dirtyFileIds = Array.from(state.driveDirtyFiles);
      for (const fid of dirtyFileIds) {
        const fRec = state.savedFiles.find((f) => f.id === fid);
        if (fRec) {
          await DB.saveUploadedFileRecord(fRec);
        }
        state.driveDirtyFiles.delete(fid);
      }

      const deletedFileIds = Array.from(state.driveDeletedFiles);
      for (const fid of deletedFileIds) {
        await DB.deleteUploadedFileRecord(fid);
        state.driveDeletedFiles.delete(fid);
      }

      if (state.driveDirtyMeta) {
        await DB.setMeta('activeProjectId', state.activeProjectId);
        await DB.setMeta('nextProjectNum', state.nextProjectNum);
        state.driveDirtyMeta = false;
      }

      if (state.localRecoverySnapshot) {
        DB.saveSyncRecovery(state.localRecoverySnapshot);
      }

      const pingRes = await DB.pingDriveConnection(`10MIN_SYNC:${reason}`);
      const proj = getActiveProject();
      const logEntry = await DB.appendStatusLog({
        reason,
        pingResponding: Boolean(pingRes?.responding),
        pingLatencyMs: pingRes?.latencyMs || 0,
        activeProjectId: proj?.id || null,
        activeProjectName: proj?.name || null,
        projectType: proj?.projectType || null,
        trainingStatus: proj?.trainingStatus || 'idle',
        hasTrained: Boolean(proj?.hasTrained),
        totalProjects: state.projects.length,
        totalDatasets: state.savedFiles.length,
        chatbotAccuracy: isChatbotProject(proj) ? proj.chatbotModel?.getAccuracyPct?.() ?? 0 : null,
        chatbotWindow: isChatbotProject(proj) ? proj.chatbotModel?.maxOrder ?? 5 : null,
        hardware: {
          environment: computePool.allocation.environment,
          totalCores: computePool.allocation.totalCores,
          animationCores: computePool.allocation.animationCores,
          offloadCores: computePool.allocation.offloadCores,
          trainingCores: computePool.allocation.trainingCores,
          gpuCount: computePool.allocation.gpuCount || 0,
          gpuName: computePool.allocation.gpuName,
          gpus: computePool.allocation.gpus || [],
          gpuConfig: GPUEngine?.getConfig?.() || null,
          vramTotalMB: computePool.allocation.vramTotalMB,
          storageFreeBytes: computePool.allocation.storageFreeBytes,
        },
        driveQuota: DB.getDriveQuota(),
      });
      if (drivePingDetail && logEntry?.timestamp) {
        const logCount = DB.getLogStatus?.().count || DB.getRecentLogs?.().length || 1;
        drivePingDetail.textContent = `Logged #${logCount} (${reason}) · Free: ${DB.getDriveQuota().limitBytes > 0 ? formatByteSize(DB.getDriveQuota().freeBytes) : 'Unlimited'}`;
      }
      renderEnvironmentScannerUI();
    } catch (err) {
      console.warn('Google Drive status log sync warning:', err);
      if (drivePingDetail) {
        drivePingDetail.textContent = `Drive sync log warning: ${err?.message || 'Check connection'}`;
      }
    } finally {
      state.driveSyncBusy = false;
      state.driveSyncNextAt = Date.now() + state.driveSyncIntervalMs;
      updateSyncCountdownBadge();
      renderDriveStorageDashboardUI();
    }
  }

  function startDriveAutoSync() {
    stopDriveAutoSync();
    if (!DB.isAuthenticated()) return;
    state.driveSyncNextAt = Date.now() + state.driveSyncIntervalMs;
    updateSyncCountdownBadge();

    state.driveSyncTimerId = setInterval(() => {
      syncPlatformToDriveNow('10-min-auto-log');
    }, state.driveSyncIntervalMs);

    state.driveCountdownTimerId = setInterval(updateSyncCountdownBadge, 1000);
  }

  async function hydrateWorkspaceFromDrive() {
    const [savedFiles, savedProjectRows, savedActiveId, savedNextNum] = await Promise.all([
      DB.getAllUploadedFiles(),
      DB.getAllProjects(),
      DB.getMeta('activeProjectId'),
      DB.getMeta('nextProjectNum'),
    ]);

    state.savedFiles = savedFiles || [];
    state.nextProjectNum = typeof savedNextNum === 'number' && savedNextNum > 1 ? savedNextNum : 1;
    const syncRecovery = DB.loadSyncRecovery();

    if (savedProjectRows && savedProjectRows.length > 0) {
      const filesById = new Map(state.savedFiles.map((f) => [f.id, f]));

      state.projects = savedProjectRows
        .map((rec) => {
          try {
            const linkedFile = rec.uploadedFileId ? filesById.get(rec.uploadedFileId) : null;
            let trainingStatus = rec.trainingStatus || (rec.hasTrained ? 'completed' : 'idle');
            let trainingProgress = rec.trainingProgress || null;
            let hasTrained = Boolean(rec.hasTrained);

            if (rec.projectType === 'chatbot') {
              let cbState = rec.chatbotState || null;
              if (syncRecovery && syncRecovery.projectId === rec.id) {
                if (!rec.updatedAt || (syncRecovery.updatedAt || 0) >= rec.updatedAt - 1500) {
                  if (syncRecovery.chatbotState) cbState = syncRecovery.chatbotState;
                  if (
                    syncRecovery.trainingStatus === 'paused' ||
                    syncRecovery.trainingStatus === 'running'
                  ) {
                    trainingStatus = 'paused';
                  }
                  if (syncRecovery.trainingProgress) trainingProgress = syncRecovery.trainingProgress;
                  hasTrained = Boolean(syncRecovery.hasTrained || hasTrained);
                }
              }
              if (trainingStatus === 'running') trainingStatus = 'paused';

              const restoredOrderMode =
                rec.chatbotOrderMode ||
                (rec.chatbotOrder === 0 || rec.chatbotOrder === null ? 'unlimited' : String(rec.chatbotOrder || 'unlimited'));
              const restoredOrder =
                restoredOrderMode === 'unlimited'
                  ? Infinity
                  : clampNgramOrder(rec.chatbotOrder || restoredOrderMode);
              const cbProj = createProjectObject(rec.name || 'Token Chatbot', {
                id: rec.id,
                projectType: 'chatbot',
                chatbotState: cbState,
                chatbotSegments: rec.chatbotSegments || [],
                chatbotRawText: rec.chatbotRawText || linkedFile?.rawContent || '',
                chatbotSegmentMode: rec.chatbotSegmentMode || 'sentences',
                chatbotOrder: restoredOrder,
                chatbotOrderMode: restoredOrderMode,
                chatbotProgressive: rec.chatbotProgressive !== undefined ? Boolean(rec.chatbotProgressive) : true,
                chatbotPenaltyRule: rec.chatbotPenaltyRule || 'standard',
                chatbotPasses: rec.chatbotPasses || 2,
                chatbotChatLog: rec.chatbotChatLog || [],
                chatbotLastStep: rec.chatbotLastStep || null,
                uploadedFileId: linkedFile ? linkedFile.id : null,
                uploadedFileName: linkedFile ? linkedFile.name : rec.uploadedFileName || '',
                hasTrained,
                trainingStatus,
                trainingProgress,
                inputValue: rec.inputValue || '',
                lastResult: rec.lastResult || null,
                orderTime: rec.orderTime || Date.now(),
              });
              if (trainingStatus === 'paused') {
                DB.saveProjectRecord(serializeProjectForDB(cbProj, 'paused')).catch(() => {});
              }
              return cbProj;
            }

            const rawHidden = Array.isArray(rec.hiddenCounts) ? rec.hiddenCounts : [];
            const hiddenLayerCnt = Math.max(0, Number(rec.hiddenLayerCount) || rawHidden.length);
            const inCnt = Math.max(1, Number(rec.inputCount) || 3);
            const outCnt = Math.max(1, Number(rec.outputCount) || 2);
            const sizes = [inCnt, ...rawHidden.slice(0, hiddenLayerCnt).map((n) => Math.max(1, Number(n) || 4)), outCnt];
            const bits = Number(rec.precisionBits) || 16;
            const nn = new NeuralNetwork(sizes, bits);
            if (Array.isArray(rec.masterWeights) && Array.isArray(rec.masterBiases)) {
              nn.masterWeights = rec.masterWeights;
              nn.masterBiases = rec.masterBiases;
              nn.adamStep = rec.adamStep || 0;
              nn.applyPrecision(bits);
            }

            if (syncRecovery && syncRecovery.projectId === rec.id) {
              if (!rec.updatedAt || (syncRecovery.updatedAt || 0) >= rec.updatedAt - 1500) {
                if (Array.isArray(syncRecovery.masterWeights)) {
                  nn.masterWeights = syncRecovery.masterWeights;
                  nn.masterBiases = syncRecovery.masterBiases;
                  nn.adamStep = syncRecovery.adamStep || 0;
                  nn.applyPrecision(bits);
                }
                if (
                  syncRecovery.trainingStatus === 'paused' ||
                  syncRecovery.trainingStatus === 'running'
                ) {
                  trainingStatus = 'paused';
                }
                if (syncRecovery.trainingProgress) {
                  trainingProgress = syncRecovery.trainingProgress;
                }
                hasTrained = Boolean(syncRecovery.hasTrained || hasTrained);
              }
            }

            if (trainingStatus === 'running') {
              trainingStatus = 'paused';
            }

            const projObj = createProjectObject(rec.name || 'Project', {
              id: rec.id,
              projectType: rec.projectType || 'text',
              inputCount: inCnt,
              hiddenLayerCount: hiddenLayerCnt,
              hiddenCounts: rawHidden,
              outputCount: outCnt,
              network: nn,
              uploadedFileId: linkedFile ? linkedFile.id : null,
              uploadedFileName: linkedFile ? linkedFile.name : rec.uploadedFileName || '',
              uploadedSamples: linkedFile ? linkedFile.samples : [],
              datasetStats: linkedFile ? linkedFile.datasetStats : null,
              sessionPairs: rec.sessionPairs || [],
              learnedMemoryPairs: rec.learnedMemoryPairs || [],
              hasTrained,
              trainingStatus,
              trainingProgress,
              precisionBits: bits,
              validationSplit: rec.validationSplit || 'all',
              tolerance: rec.tolerance || 'standard',
              autoTestAfterTraining: rec.autoTestAfterTraining,
              validationReport: rec.validationReport || null,
              inTestingArea: Boolean(rec.inTestingArea),
              inputValue: rec.inputValue || '',
              expectedOutputValue: rec.expectedOutputValue || '',
              lastResult: rec.lastResult || null,
              epochHistory: rec.epochHistory || [],
              autoAdjustSummary: rec.autoAdjustSummary || null,
              orderTime: rec.orderTime || Date.now(),
            });

            if (trainingStatus === 'paused') {
              DB.saveProjectRecord(serializeProjectForDB(projObj, 'paused')).catch(() => {});
            }
            return projObj;
          } catch (rowErr) {
            console.warn('Skipped invalid Drive project record:', rec?.id, rowErr);
            return null;
          }
        })
        .filter(Boolean);

      if (state.projects.length === 0) {
        const fallbackProj = createProjectObject('Project 1', { projectType: 'text' });
        state.projects = [fallbackProj];
        state.activeProjectId = fallbackProj.id;
      } else {
        const foundActive = state.projects.find((p) => p.id === savedActiveId);
        state.activeProjectId = foundActive ? foundActive.id : state.projects[0].id;
      }
    } else {
      const initialProject = createProjectObject('Project 1', { projectType: 'text' });
      state.projects = [initialProject];
      state.activeProjectId = initialProject.id;
      persistProject(initialProject, true);
      persistAppMeta();
    }

    const active = getActiveProject();
    syncUIFromProject(active);
    resizeCanvas();

    if (active && active.uploadedSamples.length > 0) {
      ensureEncodedPairsAsync(active).then(() => {
        if (getActiveProject()?.id === active.id) {
          renderProjectSizePanel(active);
        }
      });
    }
  }

  function extractProjectNumberFromClientId(clientId) {
    const m = String(clientId || '').trim().match(/^(\d+)-/);
    return m ? m[1] : '';
  }

  function validateOAuthCredentials(clientId) {
    const idVal = String(clientId || '').trim();
    if (!idVal) {
      return { valid: false, message: 'Enter your Google OAuth Client ID first.' };
    }
    if (!/^[0-9a-zA-Z._-]+\.apps\.googleusercontent\.com$/.test(idVal)) {
      return {
        valid: false,
        message: 'Client ID must end in .apps.googleusercontent.com (from Google Cloud Credentials).',
      };
    }
    const projNum = extractProjectNumberFromClientId(idVal);
    return {
      valid: true,
      projectNumber: projNum,
      message: `Client ID Verified ✓${projNum ? ` (GCP Project #${projNum})` : ''} · Click Connect with Google below.`,
    };
  }

  function updateAuthSdkBadge(sdkSnap = null) {
    if (!DB || DB.isAuthenticated()) return;
    const sdk = sdkSnap || (typeof DB.getSdkStatus === 'function' ? DB.getSdkStatus() : null);
    if (!sdk || !authClientCheckBadge) return;
    if (sdk.gapiInitError || sdk.gisLoadFailed) {
      authClientCheckBadge.textContent = sdk.gisLoadFailed ? 'GIS Blocked' : 'API Key / Init Error';
      authClientCheckBadge.className = 'compute-pill err';
      if (googleAuthError && sdk.gapiInitError) {
        googleAuthError.hidden = false;
        googleAuthError.textContent = sdk.gapiInitError;
      }
      return;
    }
    const idVal = googleClientIdInput ? googleClientIdInput.value.trim() : DB.getConfiguredClientId();
    const check = idVal ? validateOAuthCredentials(idVal) : null;
    if (sdk.gisInited && sdk.gapiInited) {
      authClientCheckBadge.textContent = check?.valid ? 'SDKs & Client ID Ready ✓' : 'Google SDKs Ready';
      authClientCheckBadge.className = `compute-pill ${check?.valid ? 'ok' : ''}`.trim();
    } else if (sdk.gisInited) {
      authClientCheckBadge.textContent = 'GIS Ready (Loading GAPI...)';
      authClientCheckBadge.className = 'compute-pill';
    } else {
      authClientCheckBadge.textContent = 'Loading Google SDKs...';
      authClientCheckBadge.className = 'compute-pill';
    }
  }

  function showGoogleAuthGate(msg = '', errMsg = '') {
    if (authOriginCode) authOriginCode.textContent = DB.getOriginUrl();
    if (googleAuthOverlay) googleAuthOverlay.hidden = false;
    if (driveAccountBar) driveAccountBar.hidden = true;
    const sdk = typeof DB.getSdkStatus === 'function' ? DB.getSdkStatus() : null;
    if (googleAuthStatus) {
      googleAuthStatus.textContent =
        msg ||
        (sdk?.ready
          ? 'Google SDKs Ready · Enter your Client ID above and click Connect with Google'
          : 'Loading Google Identity Services & Drive API client...');
    }
    if (googleAuthError) {
      const displayErr = errMsg || sdk?.gapiInitError || '';
      if (displayErr) {
        googleAuthError.hidden = false;
        googleAuthError.textContent = displayErr;
      } else {
        googleAuthError.hidden = true;
      }
    }
    if (errMsg && authClientCheckBadge) {
      authClientCheckBadge.textContent = 'Auth Error';
      authClientCheckBadge.className = 'compute-pill err';
    } else {
      updateAuthSdkBadge(sdk);
    }
    renderEnvironmentScannerUI();
  }

  function enterLocalWorkspaceOnly() {
    state.driveLocalMode = true;
    if (googleAuthOverlay) googleAuthOverlay.hidden = true;
    if (driveAccountBar) driveAccountBar.hidden = false;
    if (driveUserEmailEl) driveUserEmailEl.textContent = 'Local Mode';
    if (driveSyncTimerEl) driveSyncTimerEl.hidden = true;
    if (driveSyncNowBtn) driveSyncNowBtn.hidden = true;
    if (driveSignoutBtn) driveSignoutBtn.textContent = 'Connect Google';
    if (state.projects.length === 0) {
      const initialProject = createProjectObject('Project 1', { projectType: 'text' });
      state.projects = [initialProject];
      state.activeProjectId = initialProject.id;
      persistProject(initialProject, false);
      persistAppMeta();
    }
    syncUIFromProject(getActiveProject());
    resizeCanvas();
    renderDriveStorageDashboardUI();
  }

  async function applyConnectedDriveSession(conn) {
    if (!conn || !conn.ping?.responding) {
      throw new Error(`Google Drive did not respond to ping: ${conn?.ping?.message || 'No response'}`);
    }
    state.driveLocalMode = false;
    const preLocalProjects = state.projects.slice();
    const preLocalFiles = state.savedFiles.slice();
    await hydrateWorkspaceFromDrive();

    if (preLocalProjects.length > 0 && state.projects.length <= 1 && !state.projects[0]?.hasTrained) {
      for (const lp of preLocalProjects) {
        if (!state.projects.some((p) => p.id === lp.id)) {
          state.projects.push(lp);
          state.driveDirtyProjects.add(lp.id);
        }
      }
      for (const lf of preLocalFiles) {
        if (!state.savedFiles.some((f) => f.id === lf.id)) {
          state.savedFiles.push(lf);
          state.driveDirtyFiles.add(lf.id);
        }
      }
    }

    if (googleAuthError) googleAuthError.hidden = true;
    if (authClientCheckBadge) {
      authClientCheckBadge.textContent = `Connected (${conn.ping.latencyMs}ms)`;
      authClientCheckBadge.className = 'compute-pill ok';
    }
    if (googleAuthStatus) {
      const freeStr = conn.quota?.limitBytes > 0 ? formatByteSize(conn.quota.freeBytes) : 'Connected';
      googleAuthStatus.textContent = `Ping OK (${conn.ping.latencyMs} ms) · Available Storage: ${freeStr}`;
    }
    if (driveUserEmailEl) driveUserEmailEl.textContent = conn.user?.email || 'Drive Connected';
    if (driveSyncTimerEl) {
      driveSyncTimerEl.hidden = false;
      driveSyncTimerEl.textContent = 'Drive 10:00';
    }
    if (driveSyncNowBtn) driveSyncNowBtn.hidden = false;
    if (driveSignoutBtn) driveSignoutBtn.textContent = 'Sign Out';
    if (driveAccountBar) driveAccountBar.hidden = false;
    if (googleAuthOverlay) googleAuthOverlay.hidden = true;

    syncUIFromProject(getActiveProject());
    startDriveAutoSync();
    renderDriveStorageDashboardUI();
    requestAnimationFrame(() => resizeCanvas());
  }

  function validateInputsAndStoreKeys() {
    const enteredId = googleClientIdInput ? googleClientIdInput.value.trim() : DB.getConfiguredClientId();
    const enteredApiKey = googleApiKeyInput ? googleApiKeyInput.value.trim() : DB.getConfiguredApiKey();
    const check = validateOAuthCredentials(enteredId);
    if (authClientCheckBadge) {
      authClientCheckBadge.textContent = check.valid ? 'Client ID Verified ✓' : 'Check Client ID';
      authClientCheckBadge.className = `compute-pill ${check.valid ? 'ok' : 'err'}`;
    }
    if (!check.valid) {
      if (googleAuthError) {
        googleAuthError.hidden = false;
        googleAuthError.textContent = check.message;
      }
      return null;
    }

    DB.setConfiguredClientId(enteredId);
    if (googleApiKeyInput) {
      DB.setConfiguredApiKey(enteredApiKey);
    }
    if (googleAuthError) googleAuthError.hidden = true;
    return { clientId: enteredId, apiKey: enteredApiKey };
  }

  function setAuthButtonsBusy(busy) {
    if (googleConnectBtn) googleConnectBtn.disabled = busy;
  }

  function handleGoogleConnectClick() {
    const creds = validateInputsAndStoreKeys();
    if (!creds) return;

    setAuthButtonsBusy(true);
    if (googleAuthError) googleAuthError.hidden = true;
    if (googleAuthStatus) {
      googleAuthStatus.textContent = 'Opening Google authorization popup... Select your Google account & approve Drive access.';
    }

    // Call synchronously inside click handler so browser never blocks Google's popup
    DB.connectWithGoogle({
      clientId: creds.clientId,
      apiKey: creds.apiKey,
    })
      .then((conn) => applyConnectedDriveSession(conn))
      .catch((err) => {
        if (authClientCheckBadge) {
          authClientCheckBadge.textContent = 'Auth Error';
          authClientCheckBadge.className = 'compute-pill err';
        }
        if (googleAuthStatus) googleAuthStatus.textContent = 'Google Drive connection failed.';
        if (googleAuthError) {
          googleAuthError.hidden = false;
          googleAuthError.textContent = err?.message || String(err);
        }
        renderDriveStorageDashboardUI();
      })
      .finally(() => {
        setAuthButtonsBusy(false);
      });
  }

  async function handleGoogleSignOutClick() {
    if (!DB.isAuthenticated() && state.driveLocalMode) {
      showGoogleAuthGate('Enter your Client ID to connect Google Drive');
      return;
    }
    if (state.anim) {
      state.anim = null;
      setActionButtonsDisabled(false);
    }
    if (DB.isAuthenticated()) {
      try {
        await syncPlatformToDriveNow('session-signout');
      } catch (_) {}
    }
    stopDriveAutoSync();
    await DB.signOut();
    state.projects = [];
    state.savedFiles = [];
    state.activeProjectId = null;
    state.nextProjectNum = 1;
    state.driveDirtyProjects.clear();
    state.driveDirtyFiles.clear();
    state.driveDeletedProjects.clear();
    state.driveDeletedFiles.clear();
    state.driveDirtyMeta = false;
    state.driveLocalMode = false;
    renderProjectsList();
    renderSavedFilesLibrary();
    showGoogleAuthGate('Signed out cleanly. Click Connect with Google to reconnect.');
  }

  function wireCollapsibleSection(toggleBtn, bodyEl, chevronEl, options = {}) {
    if (!toggleBtn || !bodyEl) return;
    let isOpen = options.defaultOpen !== false;
    const apply = () => {
      bodyEl.hidden = !isOpen;
      toggleBtn.setAttribute('aria-expanded', String(isOpen));
      if (chevronEl) chevronEl.textContent = isOpen ? '▾' : '▸';
      if (options.resizeStageOnToggle && typeof requestAnimationFrame === 'function') {
        requestAnimationFrame(() => resizeCanvas());
      }
    };
    toggleBtn.addEventListener('click', () => {
      isOpen = !isOpen;
      if (options.stateKey) state[options.stateKey] = isOpen;
      apply();
    });
  }

  wireCollapsibleSection(toggleSpecsBtn, specsDashboardBody, specsToggleChevron, { stateKey: 'specsPanelOpen' });
  wireCollapsibleSection(toggleDriveDashBtn, driveDashBody, driveDashChevron);
  wireCollapsibleSection(toggleGpuLoadtestBtn, gpuLoadtestBody, gpuLoadtestChevron);
  wireCollapsibleSection(toggleModelSizeBtn, modelSizeBody, modelSizeChevron, { defaultOpen: false });
  wireCollapsibleSection(toggleCbDashBtn, cbDashBody, cbDashChevron);
  wireCollapsibleSection(toggleRightStatsBtn, rightStatsBody, rightStatsChevron);
  wireCollapsibleSection(toggleSavedFilesBtn, savedFilesBody, savedFilesChevron);
  wireCollapsibleSection(toggleNnDatasetBtn, nnDatasetBody, nnDatasetChevron);
  wireCollapsibleSection(toggleNnTrainBtn, nnTrainBody, nnTrainChevron);
  wireCollapsibleSection(toggleTestingAreaBtn, testingAreaBody, testingAreaChevron);
  wireCollapsibleSection(toggleTopStatsBtn, topStatsBody, topStatsChevron, { resizeStageOnToggle: true, defaultOpen: false });

  if (GPUEngine?.subscribe) {
    GPUEngine.subscribe((snap) => {
      renderGpuConfigAndLoadTestUI(snap);
      scheduleTelemetryRefresh();
    });
  }
  if (loadCap70Btn) {
    loadCap70Btn.addEventListener('click', () => applyLoadCapMode(70));
  }
  if (loadCap100Btn) {
    loadCap100Btn.addEventListener('click', () => applyLoadCapMode(100));
  }
  syncSpeedAndBatchSelects();
  if (typeof document !== 'undefined') {
    document.querySelectorAll('[data-speed-sync]').forEach((el) => {
      el.addEventListener('change', () => setTrainingSpeedAndBatch(el.value, undefined));
    });
    document.querySelectorAll('[data-batch-sync]').forEach((el) => {
      el.addEventListener('change', () => setTrainingSpeedAndBatch(undefined, el.value));
    });
  }
  if (computeHardwareSelect) {
    computeHardwareSelect.addEventListener('change', () => {
      if (!GPUEngine) return;
      const hwMode = computeHardwareSelect.value;
      if (hwMode === 'cpu-only' && GPUEngine.getSnapshot().loadTest?.running) {
        GPUEngine.stopLoadTest();
      }
      GPUEngine.configure({ hardwareMode: hwMode });
    });
  }
  if (gpuEnableBtn) {
    gpuEnableBtn.addEventListener('click', () => {
      if (GPUEngine) GPUEngine.configure({ enabled: true });
    });
  }
  if (gpuDisableBtn) {
    gpuDisableBtn.addEventListener('click', () => {
      if (GPUEngine) {
        if (GPUEngine.getSnapshot().loadTest?.running) GPUEngine.stopLoadTest();
        GPUEngine.configure({ enabled: false });
      }
    });
  }
  if (gpuTargetSelect) {
    gpuTargetSelect.addEventListener('change', () => {
      if (GPUEngine) GPUEngine.configure({ targetMode: gpuTargetSelect.value });
    });
  }
  if (loadtestStartBtn) {
    loadtestStartBtn.addEventListener('click', async () => {
      if (!GPUEngine) return;
      const snap = GPUEngine.getSnapshot();
      if (snap.loadTest?.running) {
        GPUEngine.stopLoadTest();
        return;
      }
      const gpuChecked = loadtestGpuChk ? loadtestGpuChk.checked : true;
      const gfxChecked = loadtestGfxChk ? loadtestGfxChk.checked : true;
      const cpuChecked = loadtestCpuChk ? loadtestCpuChk.checked : true;
      const durMs = loadtestDurationSelect ? Number(loadtestDurationSelect.value) || 0 : 0;
      if (gpuChecked && !snap.config?.enabled) {
        GPUEngine.configure({ enabled: true });
      }
      await GPUEngine.startLoadTest({
        gpu: gpuChecked,
        gfx: gfxChecked,
        cpu: cpuChecked,
        durationMs: durMs,
        loadCapPct: state.computeLoadCapPct,
        computePool,
        onPulseAnimation: () => drawNetwork(),
      });
    });
  }

  if (offloadEnableBtn) {
    offloadEnableBtn.addEventListener('click', () => setOffloadingMode(true));
  }
  if (offloadDisableBtn) {
    offloadDisableBtn.addEventListener('click', () => setOffloadingMode(false));
  }
  if (rescanEnvBtn) {
    rescanEnvBtn.addEventListener('click', () => {
      scanCloudAndBrowserEnvironment();
    });
  }
  async function copyTextReliable(textVal, btnEl, defaultLabel) {
    let copied = false;
    try {
      if (navigator.clipboard && typeof navigator.clipboard.writeText === 'function') {
        await navigator.clipboard.writeText(textVal);
        copied = true;
      }
    } catch (_) {}
    if (!copied && typeof document !== 'undefined') {
      try {
        const ta = document.createElement('textarea');
        ta.value = textVal;
        ta.style.position = 'fixed';
        ta.style.opacity = '0';
        document.body.appendChild(ta);
        ta.select();
        copied = document.execCommand('copy');
        document.body.removeChild(ta);
      } catch (_) {}
    }
    if (copied && btnEl) {
      btnEl.textContent = 'Copied!';
      setTimeout(() => {
        btnEl.textContent = defaultLabel;
      }, 1600);
    }
  }

  if (copyRedirectUriBtn) {
    copyRedirectUriBtn.addEventListener('click', () => {
      copyTextReliable(DB.getOriginUrl(), copyRedirectUriBtn, 'Copy Origin');
    });
  }
  if (authOriginCode) {
    authOriginCode.addEventListener('click', () => {
      copyTextReliable(DB.getOriginUrl(), copyRedirectUriBtn, 'Copy Origin');
    });
  }
  if (googleClientIdInput) {
    googleClientIdInput.addEventListener('input', () => {
      const idVal = googleClientIdInput.value.trim();
      const check = validateOAuthCredentials(idVal);
      if (check.valid) {
        DB.setConfiguredClientId(idVal);
      }
      updateAuthSdkBadge();
    });
  }
  if (googleApiKeyInput) {
    googleApiKeyInput.addEventListener('change', () => {
      DB.setConfiguredApiKey(googleApiKeyInput.value.trim());
    });
  }
  if (googleClearApiKeyBtn) {
    googleClearApiKeyBtn.addEventListener('click', () => {
      if (googleApiKeyInput) googleApiKeyInput.value = '';
      DB.setConfiguredApiKey('');
      if (googleAuthError) googleAuthError.hidden = true;
      updateAuthSdkBadge();
    });
  }
  if (googleSaveClientIdBtn) {
    googleSaveClientIdBtn.addEventListener('click', () => {
      const idVal = googleClientIdInput ? googleClientIdInput.value.trim() : '';
      const check = validateOAuthCredentials(idVal);
      DB.setConfiguredClientId(idVal);
      if (authClientCheckBadge) {
        authClientCheckBadge.textContent = check.valid ? 'Client ID Verified ✓' : 'Check Client ID';
        authClientCheckBadge.className = `compute-pill ${check.valid ? 'ok' : 'err'}`;
      }
      if (googleAuthError) googleAuthError.hidden = true;
      if (googleAuthStatus) {
        googleAuthStatus.textContent = check.message;
      }
    });
  }
  if (googleClearIdBtn) {
    googleClearIdBtn.addEventListener('click', async () => {
      setAuthButtonsBusy(false);
      if (googleClientIdInput) googleClientIdInput.value = '';
      if (googleApiKeyInput) googleApiKeyInput.value = '';
      DB.setConfiguredClientId('');
      DB.setConfiguredApiKey('');
      await DB.signOut().catch(() => {});
      if (googleAuthError) googleAuthError.hidden = true;
      updateAuthSdkBadge();
      if (googleAuthStatus) {
        googleAuthStatus.textContent = 'Cleared saved Client ID and session. Paste your active Client ID above.';
      }
    });
  }
  if (googleConnectBtn) {
    googleConnectBtn.addEventListener('click', handleGoogleConnectClick);
  }
  if (enterLocalModeBtn) {
    enterLocalModeBtn.addEventListener('click', () => {
      setAuthButtonsBusy(false);
      enterLocalWorkspaceOnly();
    });
  }
  if (driveSyncNowBtn) {
    driveSyncNowBtn.addEventListener('click', () => {
      if (!DB.isAuthenticated()) {
        showGoogleAuthGate('Enter your Client ID to connect Google Drive');
        return;
      }
      syncPlatformToDriveNow('manual-sync');
    });
  }
  if (driveDashboardSyncBtn) {
    driveDashboardSyncBtn.addEventListener('click', () => {
      if (!DB.isAuthenticated()) {
        showGoogleAuthGate('Enter your Client ID to connect Google Drive');
        return;
      }
      syncPlatformToDriveNow('manual-dashboard-sync');
    });
  }
  if (drivePingBtn) {
    drivePingBtn.addEventListener('click', async () => {
      if (!DB.isAuthenticated()) {
        showGoogleAuthGate('Enter your Client ID to connect and ping Drive');
        return;
      }
      if (drivePingDetail) drivePingDetail.textContent = 'Sending daily ping check...';
      await DB.pingDriveConnection('DAILY_PING_CHECK');
      renderDriveStorageDashboardUI();
    });
  }
  if (driveSignoutBtn) {
    driveSignoutBtn.addEventListener('click', handleGoogleSignOutClick);
  }

  for (const btn of leftDeckTabBtns) {
    btn.addEventListener('click', () => setLeftTab(btn.dataset.leftTab));
  }
  for (const btn of rightDeckTabBtns) {
    btn.addEventListener('click', () => setRightTab(btn.dataset.rightTab));
  }

  if (pluginOutsideFileInput) {
    pluginOutsideFileInput.addEventListener('change', (e) => {
      const proj = getActiveProject();
      const file = e.target.files && e.target.files[0];
      if (!file || !proj) return;
      const reader = new FileReader();
      reader.onload = async () => {
        try {
          const content = String(reader.result || '');
          const isToken = isChatbotProject(proj);
          const out = pluginSys.processOutsideFile(file.name, content, isToken ? 'chatbot' : 'neural');
          if (isToken) {
            await segmentAndAttachRawTextToChatbot(proj, file.name, out.rawText || content, true);
            if (pluginOutsideStatusEl) {
              pluginOutsideStatusEl.textContent = `Plugin routed "${file.name}" to Token System.`;
            }
          } else if (out.pairs.length > 0) {
            const parsed = await computePool.runTask('parse_file', {
              filename: `${file.name.replace(/\.[^.]+$/, '') || 'external'}.json`,
              content: JSON.stringify(out.pairs),
            });
            const validSamples = parsed && Array.isArray(parsed.samples) ? parsed.samples : [];
            if (validSamples.length === 0) {
              if (pluginOutsideStatusEl) {
                pluginOutsideStatusEl.textContent = `Parsed 0 trainable pairs from "${file.name}".`;
              }
              return;
            }
            const fileRecord = {
              id: `file-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
              name: file.name,
              sizeBytes: file.size || content.length,
              uploadedAt: Date.now(),
              samples: validSamples,
              datasetStats: parsed,
            };
            state.driveDirtyFiles.add(fileRecord.id);
            state.savedFiles.unshift(fileRecord);
            await attachSavedFileToActiveProject(fileRecord);
            renderDriveStorageDashboardUI();
            if (pluginOutsideStatusEl) {
              pluginOutsideStatusEl.textContent = `Plugin imported ${validSamples.length} pairs from "${file.name}" into Neural Model.`;
            }
          } else {
            if (pluginOutsideStatusEl) {
              pluginOutsideStatusEl.textContent = `Read "${file.name}" (${content.length} chars) — add "input -> output" lines or switch to Token Chatbot.`;
            }
          }
          renderPluginsPanelUI();
          scheduleSystemsPanelRefresh();
        } catch (err) {
          if (pluginOutsideStatusEl) pluginOutsideStatusEl.textContent = err?.message || 'Outside file import error';
        } finally {
          pluginOutsideFileInput.value = '';
        }
      };
      reader.readAsText(file);
    });
  }

  if (installCustomPluginBtn) {
    installCustomPluginBtn.addEventListener('click', () => {
      const raw = pluginManifestInput ? pluginManifestInput.value.trim() : '';
      let manifest = null;
      if (!raw) {
        if (pluginInstallStatusEl) pluginInstallStatusEl.textContent = 'Paste a plugin JSON manifest or name first.';
        return;
      }
      try {
        manifest = raw.startsWith('{') ? JSON.parse(raw) : { name: raw, version: '1.0.0', category: 'custom-adapter' };
      } catch (err) {
        if (pluginInstallStatusEl) pluginInstallStatusEl.textContent = `Invalid JSON manifest: ${err.message}`;
        return;
      }
      const res = pluginSys.installPlugin(manifest);
      if (res.ok) {
        if (pluginManifestInput) pluginManifestInput.value = '';
        if (pluginInstallStatusEl) pluginInstallStatusEl.textContent = `Installed plugin "${res.plugin.name}" (v${res.plugin.version}).`;
        renderPluginsPanelUI();
        scheduleSystemsPanelRefresh();
      } else if (pluginInstallStatusEl) {
        pluginInstallStatusEl.textContent = res.error || 'Plugin install failed';
      }
    });
  }

  if (pluginExportPacketBtn) {
    pluginExportPacketBtn.addEventListener('click', () => {
      const proj = getActiveProject();
      const packet = {
        exportedAt: new Date().toISOString(),
        platformKernel: kernelOS.getSnapshot(),
        project: proj ? { id: proj.id, name: proj.name, projectType: proj.projectType, lastResult: proj.lastResult || null } : null,
        plugins: pluginSys.listPlugins(),
      };
      bridgeOS.emit('plugin<->storage', 'plugin', 'storage', 'external_packet_exported', {
        summary: `Exported external JSON packet for ${proj?.name || 'platform'}`,
      });
      if (typeof Blob !== 'undefined' && typeof URL !== 'undefined') {
        const blob = new Blob([JSON.stringify(packet, null, 2)], { type: 'application/json' });
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = `platform-bridge-${proj?.id || 'export'}.json`;
        document.body.appendChild(a);
        a.click();
        a.remove();
        setTimeout(() => URL.revokeObjectURL(url), 1000);
      }
      if (pluginInstallStatusEl) {
        pluginInstallStatusEl.textContent = 'Exported external system & prediction JSON packet via Plugin Bridge.';
      }
      scheduleSystemsPanelRefresh();
    });
  }

  // =========================================================================
  // Application Boot (Official Google Drive Quickstart GAPI/GIS Gate)
  // =========================================================================
  async function initApp() {
    await DB.purgeLegacyLocalStorage();
    if (authOriginCode) {
      authOriginCode.textContent = DB.getOriginUrl();
    }
    if (googleClientIdInput) {
      googleClientIdInput.value = DB.getConfiguredClientId();
    }
    if (googleApiKeyInput) {
      googleApiKeyInput.value = DB.getConfiguredApiKey();
    }
    if (typeof DB.onSdkStatusChange === 'function') {
      DB.onSdkStatusChange((sdk) => updateAuthSdkBadge(sdk));
    }
    if (GPUEngine?.init) {
      await GPUEngine.init().catch(() => {});
    }
    kernelOS.subscribe(() => scheduleSystemsPanelRefresh());
    renderPluginsPanelUI();
    renderSystemsAndBridgesUI();
    syncActiveModelSystem(getActiveProject());
    await scanCloudAndBrowserEnvironment();
    renderGpuConfigAndLoadTestUI();
    setInterval(() => {
      if (typeof document !== 'undefined' && document.visibilityState === 'hidden') return;
      renderLiveTelemetryBars();
      scheduleSystemsPanelRefresh();
    }, 500);
    setInterval(() => {
      if (typeof document !== 'undefined' && document.visibilityState === 'hidden') return;
      if (serverEnvReachable) {
        scanCloudAndBrowserEnvironment(true);
      }
    }, 3000);

    showGoogleAuthGate();
    resizeCanvas();
  }

  initApp();
})();
