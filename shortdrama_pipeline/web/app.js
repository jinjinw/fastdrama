const state = {
  configs: [],
  defaultConfig: "",
  configSaves: new Map(),
  confirmedConfigs: new Map(),
  runs: [],
  runListError: null,
  workspaceRestore: null,
  seriesNavigation: [],
  seriesNavigationError: false,
  seriesExpanded: new Map(),
  projectSearchRevision: 0,
  projectSearchTimer: null,
  projectSearchMatches: [],
  projectSearchFeedback: null,
  runId: "",
  plan: null,
  runData: null,
  selectedShot: 0,
  selectedAssetKey: "",
  workspaceEpoch: 0,
  runLoadEpoch: 0,
  assetGridRenderSignature: "",
  assetDetailRenderSignature: "",
  assetHistoryCache: new Map(),
  assetHistoryInFlight: new Map(),
  videoWorkspaceMarkup: new Map(),
  deferredViews: new Set(),
  activeTab: "workflow",
  canvasZoom: 0.8,
  canvasShowAllEdges: false,
  jobId: null,
  watchedJobRunId: "",
  lastJob: null,
  pollTimer: null,
  pollInFlight: null,
  jobArtifactRevision: "",
  runArtifactVersion: 0,
  profileWatch: null,
  jobRecovery: null,
  projectStatusRequest: 0,
  diagnosticsView: null,
  generationSubmissions: new Set(),
  projectJobRequests: new Map(),
  followUpJobPending: false,
  autoOpenedAssetsForJob: false,
  currentAssetJob: null,
  pendingNodeJobs: new Map(),
  selectedProductionNodeId: "",
  planningStepSelection: null,
  planDirty: false,
  planRevision: null,
  planVersion: 0,
  planSaveTimer: null,
  planSaveInFlight: false,
  planSavePromise: null,
  planSaveStatus: "idle",
  productionGraphResizeObserver: null,
  productionGraphEdgeFrame: null,
  agentSessionId: "",
  agentLanguageSave: Promise.resolve(),
  agentSessionEpoch: 0,
  agentSessionResolving: false,
  agentRunId: "",
  agentDetached: false,
  agentMessages: [],
  agentBusy: false,
  agentTurnActive: false,
  agentLocalSeq: 0,
  agentJobId: "",
  agentWorkRunId: "",
  watchedJobAgentSessionId: "",
  watchedJobAgentSessionEpoch: 0,
  agentSessionPollTimer: null,
  agentSessionPollIntervalMs: 0,
  agentSessionPollInFlight: false,
  agentSessionRecoveryPromise: null,
  agentSessionHistoryOpen: false,
  agentSessionHistory: [],
  agentSessionProjectTitles: new Map(),
  agentSessionSearchTimer: null,
  agentSessionSearchRevision: 0,
  agentSessionSearchFeedback: "",
  agentJobNotices: new Set(),
  agentProgressNotices: new Set(),
  agentPlanningNotices: new Set(),
  agentPlanningNoticeRunId: "",
  agentAutoContinue: false,
  agentAutoContinueLeft: 0,
  agentAutoContinueTimer: null,
  agentAutoChain: { active: false },
  agentTurnRecords: [],
  agentDrafts: new Map(),
  agentDraftRequests: new WeakMap(),
  agentDraftKey: "",
  agentDraft: createAgentDraft(),
  serverCredentials: { provider: false, elevenlabs: false },
  runsRefreshing: false,
  duplicatingRunId: "",
  duplicateJobId: "",
  duplicateProgress: null,
  refreshFeedbackTimer: null,
  workspaceNoticeMessage: null,
  disclosureState: new Map(),
};

const AUTOSAVE_DELAY_MS = 1000;
const JOB_POLL_INTERVAL_MS = 3500;
const JOB_ARTIFACT_EVENTS = new Set([
  "item_complete", "stage_complete", "attempt_saved", "dependency_ready", "production_batch_ready",
]);
const AGENT_SESSION_POLL_INTERVAL_MS = 4000;
const AGENT_ACTIVE_TURN_POLL_INTERVAL_MS = 1500;
const API_KEY_STORAGE_KEY = "shortdrama:provider_api_key";
const TTS_API_KEY_STORAGE_KEY = "shortdrama:tts_api_key";
const PROJECT_COPY_JOB_STORAGE_KEY = "shortdrama:project_copy_job_id";
const PROJECT_JOB_STORAGE_PREFIX = "shortdrama:project_job:";
const OVERLAY_PANEL_WIDTH = "(max-width: 1000px)";
const AGENT_SESSION_STORAGE_KEY = "shortdrama:agent_session_id";
const AGENT_PROJECT_STORAGE_KEY = "shortdrama:agent_selected_project";
const LEFT_PANEL_WIDTH_STORAGE_KEY = "shortdrama:left_panel_width";
const RIGHT_PANEL_WIDTH_STORAGE_KEY = "shortdrama:right_panel_width";
const DEBUG_AGENT_TRACE = new URLSearchParams(window.location.search).get("debug") === "1";
const AGENT_SILENT_TOOLS = new Set([
  "web_search",
  "search_reference_images",
  "read_public_url",
  "read_github_repository",
]);

const el = {
  config: document.getElementById("configSelect"),
  apiKey: document.getElementById("apiKeyInput"),
  credentialsMenu: document.getElementById("credentialsMenu"),
  ttsApiKey: document.getElementById("ttsApiKeyInput"),
  runId: document.getElementById("runIdInput"),
  shotCount: document.getElementById("shotCountInput"),
  refreshRuns: document.getElementById("refreshRunsBtn"),
  refreshRunsFeedback: document.getElementById("refreshRunsFeedback"),
  runsList: document.getElementById("runsList"),
  runSearch: document.getElementById("runSearch"),
  workspaceNotice: document.getElementById("workspaceNotice"),
  openCopy: document.getElementById("openCopyBtn"),
  activeRun: document.getElementById("activeRun"),
  emptyState: document.getElementById("emptyState"),
  editor: document.getElementById("editorForm"),
  tabs: [...document.querySelectorAll(".tab")],
  panels: {
    overview: document.getElementById("tab-overview"),
    subjects: document.getElementById("tab-subjects"),
    props: document.getElementById("tab-props"),
    scenes: document.getElementById("tab-scenes"),
    shots: document.getElementById("tab-shots"),
    workflow: document.getElementById("tab-workflow"),
    assets: document.getElementById("tab-assets"),
    videos: document.getElementById("tab-videos"),
  },
  savePlan: document.getElementById("savePlanBtn"),
  discardPlan: document.getElementById("discardPlanBtn"),
  projectStatus: document.getElementById("projectStatus"),
  canvasInspectorButton: document.getElementById("canvasInspectorBtn"),
  canvasInspectorMenu: document.getElementById("canvasInspectorMenu"),
  projectDiagnostics: document.getElementById("projectDiagnostics"),
  projectDiagnosticsButton: document.getElementById("projectDiagnosticsBtn"),
  diagnosticsNotice: document.getElementById("diagnosticsNotice"),
  stopJob: document.getElementById("stopJobBtn"),
  stopAgent: document.getElementById("stopAgentBtn"),
  apiUsageDetails: document.getElementById("apiUsageDetails"),
  jobTimeline: document.getElementById("jobTimeline"),
  jobLog: document.getElementById("jobLog"),
  assetGrid: document.getElementById("assetGrid"),
  assetDetail: document.getElementById("assetDetail"),
  agentMessages: document.getElementById("agentMessages"),
  agentConversation: document.getElementById("agentConversation"),
  agentProgress: document.getElementById("agentProgress"),
  agentInput: document.getElementById("agentInput"),
  agentFileInput: document.getElementById("agentFileInput"),
  agentImageInput: document.getElementById("agentImageInput"),
  agentAttach: document.getElementById("agentAttachBtn"),
  agentImageButton: document.getElementById("agentImageBtn"),
  agentAttachmentList: document.getElementById("agentAttachmentList"),
  agentAssetPicker: document.getElementById("agentAssetPicker"),
  agentAssetButton: document.getElementById("agentAssetBtn"),
  agentSend: document.getElementById("agentSendBtn"),
  agentNewSession: document.getElementById("agentNewSessionBtn"),
  agentHistory: document.getElementById("agentHistoryBtn"),
  agentHistoryClose: document.getElementById("agentHistoryCloseBtn"),
  agentSessionHistory: document.getElementById("agentSessionHistory"),
  agentSessionHistoryList: document.getElementById("agentSessionHistoryList"),
  sessionSearch: document.getElementById("sessionSearch"),
  agentStatus: document.getElementById("agentStatusBtn"),
  agentSubtitle: document.getElementById("agentSubtitle"),
  agentSkills: document.getElementById("agentSkills"),
  agentQuickButtons: [...document.querySelectorAll("[data-agent-command]")],
  agentToolsButton: document.getElementById("agentToolsButton"),
  agentToolsMenu: document.getElementById("agentToolsMenu"),
  leftPanelClose: document.getElementById("leftPanelCloseBtn"),
  leftPanelReopen: document.getElementById("leftPanelReopenBtn"),
  leftPanelResizer: document.getElementById("leftPanelResizer"),
  agentPanelClose: document.getElementById("agentPanelCloseBtn"),
  agentPanelReopen: document.getElementById("agentPanelReopenBtn"),
  agentPanelResizer: document.getElementById("agentPanelResizer"),
  assetWorkspace: document.getElementById("assetWorkspaceBtn"),
  videoWorkspace: document.getElementById("videoWorkspaceBtn"),
  canvasZoomOut: document.getElementById("canvasZoomOutBtn"),
  canvasZoomIn: document.getElementById("canvasZoomInBtn"),
  canvasZoomLabel: document.getElementById("canvasZoomLabel"),
  canvasFit: document.getElementById("canvasFitBtn"),
  canvasRunAll: document.getElementById("canvasRunAllBtn"),
  canvasAddNodeMenu: document.getElementById("canvasAddNodeMenu"),
};

init().catch((error) => showRunLoadError("", formatCaughtError(error)));

async function init() {
  applyStaticUiText();
  restorePanelWidths();
  syncPanelToggleState();
  restoreApiKey();
  bindEvents();
  await loadConfigs();
  const library = loadRuns().catch((error) => {
    state.runListError = error;
    renderRuns();
  });
  renderEditor();
  renderAgentMessages();
  renderAgentAttachments();
  await restoreWorkspaceSession();
  renderJobOutput(state.lastJob, state.runData);
  recoverProjectCopyJob();
  updateButtons();
  await library;
}

function restoreWorkspaceSession() {
  if (state.workspaceRestore) return state.workspaceRestore;
  const project = projectContext();
  state.workspaceRestore = ensureAgentSession().then(async (sessionId) => {
    if (sessionId && isCurrentProject(project) && state.agentRunId && state.agentRunId !== state.runId) {
      await loadRun(state.agentRunId, { preserveAgentSession: true });
    }
    return true;
  }).catch((error) => {
    if (isCurrentProject(project)) {
      if (state.agentSessionId) {
        setStatus(() => uiText("项目暂未打开：{0}", formatCaughtError(error)), true);
      } else {
        updateAgentSubtitle(uiText("会话暂未恢复，点击刷新重试"));
        el.agentSubtitle.title = formatCaughtError(error);
      }
    }
    return false;
  }).finally(() => {
    state.workspaceRestore = null;
    updateButtons();
  });
  updateButtons();
  return state.workspaceRestore;
}

function changeStudioLanguage() {
  setUiLanguage(uiLanguage === "en" ? "zh" : "en");
  applyStaticUiText();
  renderWorkspaceNoticeText();
  applyServerCredentialHints();
  applyConfigLabels();
  renderRuns();
  state.assetGridRenderSignature = "";
  state.assetDetailRenderSignature = "";
  state.videoWorkspaceMarkup.clear();
  renderEditor();
  if (state.agentSessionHistoryOpen) renderAgentSessionHistory();
  renderAgentAttachments();
  renderAgentMessages();
  updateAgentSubtitle();
  renderJobOutput(currentRunJob(), state.runData);
  if (el.projectStatus.matches(":popover-open")) updateProjectJobStatus(currentRunJob(), state.runData);
  updateButtons();
  positionWorkspacePopovers();
  const sessionId = state.agentSessionId;
  const language = uiLanguage;
  if (sessionId) {
    state.agentLanguageSave = state.agentLanguageSave.then(() => apiPost(
      `/api/agent/sessions/${encodeURIComponent(sessionId)}/language`,
      { reply_language: language },
    )).catch((error) => {
      if (state.agentSessionId === sessionId && uiLanguage === language) {
        setStatus(() => formatCaughtError(error), true);
      }
    });
  }
}

function bindEvents() {
  document.getElementById("languageToggle").addEventListener("click", changeStudioLanguage);
  document.addEventListener("visibilitychange", refreshProductionEdgeAnimationBudget);
  el.apiKey.addEventListener("input", () => {
    const value = el.apiKey.value.trim();
    if (value) setSessionValue(API_KEY_STORAGE_KEY, value);
    else removeSessionValue(API_KEY_STORAGE_KEY);
  });
  el.ttsApiKey?.addEventListener("input", () => {
    const value = el.ttsApiKey.value.trim();
    if (value) setSessionValue(TTS_API_KEY_STORAGE_KEY, value);
    else removeSessionValue(TTS_API_KEY_STORAGE_KEY);
  });
  el.config.addEventListener("change", () => guard(persistSelectedConfig));
  el.refreshRuns.addEventListener("click", () => guard(refreshRunsAndCurrentRun));
  el.runSearch.addEventListener("input", updateProjectSearch);
  el.sessionSearch.addEventListener("input", updateAgentSessionSearch);
  document.getElementById("workspaceNoticeCloseBtn").addEventListener("click", () => el.workspaceNotice.classList.add("hidden"));
  el.openCopy.addEventListener("click", () => guard(() => loadRun(el.openCopy.dataset.run)));
  el.projectDiagnosticsButton.addEventListener("click", openProjectDiagnostics);
  el.projectDiagnostics.addEventListener("close", () => {
    if (el.projectDiagnostics.open) return;
    state.diagnosticsView = null;
    el.canvasInspectorButton.focus();
  });
  el.savePlan.addEventListener("click", () => guard(savePlan));
  el.discardPlan.addEventListener("click", () => guard(discardPlanChanges));
  el.stopJob?.addEventListener("click", () => guard(cancelCurrentJob));
  el.stopAgent?.addEventListener("click", () => guard(cancelCurrentAgentGeneration));
  el.agentSend.addEventListener("click", () => guard(() => sendAgentMessage()));
  el.agentAttach?.addEventListener("click", () => el.agentFileInput?.click());
  el.agentImageButton?.addEventListener("click", () => el.agentImageInput?.click());
  el.agentFileInput?.addEventListener("change", () => addAgentAttachments(el.agentFileInput.files));
  el.agentImageInput?.addEventListener("change", () => addAgentReferenceImages(el.agentImageInput.files));
  el.agentNewSession.addEventListener("click", () => guard(() => startNewAgentSession()));
  el.agentHistory?.addEventListener("click", () => guard(toggleAgentSessionHistory));
  el.agentHistoryClose?.addEventListener("click", closeAgentSessionHistory);
  el.projectStatus.addEventListener("beforetoggle", (event) => {
    if (event.newState === "open") guard(showCurrentProjectStatus);
  });
  el.projectStatus.addEventListener("toggle", positionWorkspacePopovers);
  el.canvasInspectorMenu.addEventListener("toggle", () => {
    if (!el.canvasInspectorMenu.matches(":popover-open")) return;
    for (const menu of document.querySelectorAll('details[name="studio-toolbar-menu"][open]')) {
      menu.open = false;
    }
    positionWorkspacePopovers();
  });
  el.agentToolsMenu.addEventListener("toggle", positionWorkspacePopovers);
  el.agentAssetPicker.addEventListener("beforetoggle", (event) => {
    if (event.newState === "open") renderAgentAssetPicker();
  });
  el.agentAssetPicker.addEventListener("toggle", positionWorkspacePopovers);
  el.agentQuickButtons.forEach((button) => {
    button.addEventListener("click", () => {
      const stage = button.dataset.agentStage || "";
      const command = uiText(button.dataset.agentCommand || button.textContent || "");
      el.agentToolsMenu.hidePopover();
      guard(() => stage ? runAgentStageShortcut(stage, command) : sendAgentMessage(command));
    });
  });
  el.agentInput.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && (event.metaKey || event.ctrlKey)) {
      event.preventDefault();
      guard(() => sendAgentMessage());
    }
  });
  el.tabs.forEach((button) => {
    button.addEventListener("click", () => {
      setTab(button.dataset.tab);
      if (el.canvasInspectorMenu.contains(button)) el.canvasInspectorMenu.hidePopover();
    });
  });
  el.leftPanelClose?.addEventListener("click", () => setPanelOpen("left", false));
  el.leftPanelReopen?.addEventListener("click", () => setPanelOpen("left", true));
  el.agentPanelClose?.addEventListener("click", () => setPanelOpen("right", false));
  el.agentPanelReopen?.addEventListener("click", () => setPanelOpen("right", true));
  bindPanelResizer(el.leftPanelResizer, "left");
  bindPanelResizer(el.agentPanelResizer, "right");
  window.addEventListener("resize", () => {
    setPanelWidth("left", panelWidth("left"), false);
    setPanelWidth("right", panelWidth("right"), false);
    applyConfigLabels();
    syncPanelToggleState();
    positionWorkspacePopovers();
  });
  window.visualViewport?.addEventListener("resize", positionWorkspacePopovers);
  window.visualViewport?.addEventListener("scroll", positionWorkspacePopovers);
  el.assetWorkspace?.addEventListener("click", () => setTab("assets"));
  el.assetGrid.addEventListener("click", (event) => {
    const button = event.target.closest("button[data-asset]");
    if (!button || button.dataset.asset === state.selectedAssetKey) return;
    state.selectedAssetKey = button.dataset.asset;
    renderAssets();
  });
  el.videoWorkspace?.addEventListener("click", () => setTab("videos"));
  el.canvasZoomOut?.addEventListener("click", () => setCanvasZoom(state.canvasZoom - 0.1));
  el.canvasZoomIn?.addEventListener("click", () => setCanvasZoom(state.canvasZoom + 0.1));
  el.canvasFit?.addEventListener("click", fitProductionCanvas);
  el.canvasRunAll?.addEventListener("click", () => guard(generateVideo));
  el.canvasAddNodeMenu?.querySelectorAll("[data-add-production-node]").forEach((button) => {
    button.addEventListener("click", () => guard(() => addProductionNode(button.dataset.addProductionNode)));
  });
}

async function addProductionNode(kind) {
  if (!state.plan || !state.runId) {
    setStatus(() => uiText("请先创建或打开一个项目"), true);
    return;
  }
  let tab = "workflow";
  let disclosureKey = "";
  if (kind === "subject") {
    const id = nextPlanEntityId("subject", state.plan.subjects);
    state.plan.subjects.push({ id, name: uiText("新角色"), role: "", gender: "unspecified", appearance: "", wardrobe: "", features: "", reference_images: [] });
    tab = "subjects";
    disclosureKey = `subject:${id}:editor`;
  } else if (kind === "prop") {
    const id = nextPlanEntityId("prop", state.plan.props || []);
    state.plan.props.push({ id, name: uiText("新道具"), role: "", appearance: "", reference_images: [] });
    tab = "props";
    disclosureKey = `prop:${id}:editor`;
  } else if (kind === "scene") {
    const id = nextPlanEntityId("scene", state.plan.scenes || []);
    state.plan.scenes.push({ id, name: uiText("新场景"), description: "", layout: "", atmosphere: "", reference_images: [] });
    tab = "scenes";
    disclosureKey = `scene:${id}:editor`;
  } else if (kind === "shot") {
    const index = (state.plan.shots || []).length + 1;
    const shot = defaultShot(index);
    shot.id = nextPlanEntityId("shot", state.plan.shots);
    state.plan.shots.push(shot);
    state.selectedShot = state.plan.shots.length - 1;
    tab = "shots";
  } else {
    throw uiError("不支持新增节点类型：{0}", kind);
  }
  if (disclosureKey) {
    state.disclosureState.set(`${state.runId}:${disclosureKey}`, true);
  }
  el.canvasAddNodeMenu?.removeAttribute("open");
  markPlanDirty();
  setTab(tab);
  if (tab === "subjects") renderSubjects();
  else if (tab === "props") renderProps();
  else if (tab === "scenes") renderScenes();
  else if (tab === "shots") renderShots();
  await savePlan();
  setStatus(uiText("节点已新增并保存"));
}

function nextPlanEntityId(prefix, records) {
  const existing = new Set([
    ...(records || []), ...(state.runData?.plan?.[`${prefix}s`] || []),
  ].map((record) => String(record?.id || "")));
  let index = existing.size + 1;
  while (existing.has(`${prefix}_${String(index).padStart(3, "0")}`)) index += 1;
  return `${prefix}_${String(index).padStart(3, "0")}`;
}

function setPanelOpen(side, open) {
  const reopen = side === "left" ? el.leftPanelReopen : el.agentPanelReopen;
  const close = side === "left" ? el.leftPanelClose : el.agentPanelClose;
  const pane = close?.closest("aside");
  const moveFocus = open ? document.activeElement === reopen : pane?.contains(document.activeElement);
  if (open && window.matchMedia(OVERLAY_PANEL_WIDTH).matches) {
    document.body.classList.remove(side === "left" ? "agent-open" : "left-open");
  }
  document.body.classList.toggle(side === "left" ? "left-open" : "agent-open", Boolean(open));
  syncPanelToggleState();
  if (moveFocus) (open ? close : reopen)?.focus();
}

function syncPanelToggleState() {
  const leftOpen = document.body.classList.contains("left-open");
  if (leftOpen && window.matchMedia(OVERLAY_PANEL_WIDTH).matches) {
    document.body.classList.remove("agent-open");
  }
  const rightOpen = document.body.classList.contains("agent-open");
  if (!rightOpen) {
    for (const menu of [el.projectStatus, el.agentToolsMenu, el.agentAssetPicker]) {
      if (menu.matches(":popover-open")) menu.hidePopover();
    }
  }
  el.leftPanelClose?.setAttribute("aria-expanded", String(leftOpen));
  el.leftPanelReopen?.setAttribute("aria-expanded", String(leftOpen));
  el.agentPanelClose?.setAttribute("aria-expanded", String(rightOpen));
  el.agentPanelReopen?.setAttribute("aria-expanded", String(rightOpen));
  el.leftPanelClose.closest("aside").inert = !leftOpen;
  el.agentPanelClose.closest("aside").inert = !rightOpen;
}

function positionWorkspacePopovers() {
  positionWorkspacePopover(el.canvasInspectorMenu, el.canvasInspectorButton, false);
  positionWorkspacePopover(el.projectStatus, el.agentStatus, false);
  positionWorkspacePopover(el.agentToolsMenu, el.agentToolsButton);
  positionWorkspacePopover(el.agentAssetPicker, el.agentAssetButton);
}

function positionWorkspacePopover(menu, trigger, preferAbove = true) {
  if (!menu.matches(":popover-open")) return;
  const viewport = window.visualViewport;
  const gap = 8;
  const left = (viewport?.offsetLeft ?? 0) + gap;
  const top = (viewport?.offsetTop ?? 0) + gap;
  const width = Math.max(0, (viewport?.width ?? window.innerWidth) - gap * 2);
  const height = Math.max(0, (viewport?.height ?? window.innerHeight) - gap * 2);
  menu.style.maxWidth = `${width}px`;
  menu.style.setProperty("--workspace-popover-height", `${height}px`);
  const anchor = trigger.getBoundingClientRect();
  const bounds = menu.getBoundingClientRect();
  const lastTop = top + height - bounds.height;
  const above = anchor.top - gap - bounds.height;
  const below = anchor.bottom + gap;
  const menuTop = (preferAbove && above >= top) || below > lastTop ? above : below;
  menu.style.left = `${Math.max(left, Math.min(anchor.left, left + width - bounds.width))}px`;
  menu.style.top = `${Math.max(top, Math.min(menuTop, lastTop))}px`;
}

function applyConfigLabels() {
  const compact = window.matchMedia("(max-width: 1100px)").matches;
  for (const option of el.config.options) {
    const fileName = option.value.split("/").at(-1)?.replace(/\.json$/i, "").replace(/^h3-/, "");
    option.label = compact ? fileName || option.textContent : option.textContent;
  }
}

function restorePanelWidths() {
  setPanelWidth("left", storedPanelWidth(LEFT_PANEL_WIDTH_STORAGE_KEY, 272), false);
  setPanelWidth("right", storedPanelWidth(RIGHT_PANEL_WIDTH_STORAGE_KEY, 410), false);
}

function storedPanelWidth(key, fallback) {
  try {
    const value = Number(localStorage.getItem(key));
    return Number.isFinite(value) && value > 0 ? value : fallback;
  } catch {
    return fallback;
  }
}

function panelWidth(side) {
  const name = side === "left" ? "--left-pane-width" : "--right-pane-width";
  const fallback = side === "left" ? 272 : 410;
  return Number.parseFloat(getComputedStyle(document.body).getPropertyValue(name)) || fallback;
}

function panelWidthLimits(side) {
  const min = side === "left" ? 220 : 320;
  const hardMax = side === "left" ? 520 : 680;
  const otherOpen = document.body.classList.contains(side === "left" ? "agent-open" : "left-open");
  const other = otherOpen ? panelWidth(side === "left" ? "right" : "left") : 0;
  const available = Math.max(min, window.innerWidth - other - 480);
  return { min, max: Math.max(min, Math.min(hardMax, available)) };
}

function setPanelWidth(side, value, persist = true) {
  const limits = panelWidthLimits(side);
  const width = Math.round(Math.max(limits.min, Math.min(limits.max, Number(value) || limits.min)));
  const cssName = side === "left" ? "--left-pane-width" : "--right-pane-width";
  const storageKey = side === "left" ? LEFT_PANEL_WIDTH_STORAGE_KEY : RIGHT_PANEL_WIDTH_STORAGE_KEY;
  const resizer = side === "left" ? el.leftPanelResizer : el.agentPanelResizer;
  document.body.style.setProperty(cssName, `${width}px`);
  resizer?.setAttribute("aria-valuemin", String(limits.min));
  resizer?.setAttribute("aria-valuemax", String(limits.max));
  resizer?.setAttribute("aria-valuenow", String(width));
  if (persist) {
    try {
      localStorage.setItem(storageKey, String(width));
    } catch {
      // Layout persistence is optional when browser storage is unavailable.
    }
  }
}

function bindPanelResizer(resizer, side) {
  if (!resizer) return;
  resizer.addEventListener("pointerdown", (event) => {
    if (event.button !== 0 || window.innerWidth <= 1100) return;
    event.preventDefault();
    resizer.setPointerCapture(event.pointerId);
    resizer.classList.add("is-dragging");
    document.body.classList.add("is-resizing-panels");
  });
  resizer.addEventListener("pointermove", (event) => {
    if (!resizer.hasPointerCapture(event.pointerId)) return;
    const bounds = document.querySelector(".workspace")?.getBoundingClientRect();
    if (!bounds) return;
    const width = side === "left" ? event.clientX - bounds.left : bounds.right - event.clientX;
    setPanelWidth(side, width);
  });
  const finish = (event) => {
    if (resizer.hasPointerCapture(event.pointerId)) resizer.releasePointerCapture(event.pointerId);
    resizer.classList.remove("is-dragging");
    document.body.classList.remove("is-resizing-panels");
  };
  resizer.addEventListener("pointerup", finish);
  resizer.addEventListener("pointercancel", finish);
  resizer.addEventListener("keydown", (event) => {
    if (!new Set(["ArrowLeft", "ArrowRight"]).has(event.key)) return;
    event.preventDefault();
    const direction = event.key === "ArrowRight" ? 1 : -1;
    setPanelWidth(side, panelWidth(side) + direction * (side === "left" ? 12 : -12));
  });
}

async function loadConfigs() {
  const data = await apiGet("/api/configs");
  state.serverCredentials = {
    provider: Boolean(data.server_credentials?.provider),
    elevenlabs: Boolean(data.server_credentials?.elevenlabs),
  };
  applyServerCredentialHints();
  state.configs = data.configs || [];
  const options = data.config_options?.length
    ? data.config_options
    : state.configs.map((value) => ({ value, label: value, description: "" }));
  el.config.innerHTML = options
    .map((item) => `<option value="${escapeAttr(item.value)}" title="${escapeAttr(item.description || "")}" data-ui-text="${escapeAttr(item.label)}">${escapeHtml(uiText(item.label))}</option>`)
    .join("");
  applyConfigLabels();
  state.defaultConfig = data.default || state.configs[0] || "";
  el.config.value = state.defaultConfig;
}

function applyRunConfigSelection(data) {
  const incoming = data?.runtime_config;
  const confirmed = state.confirmedConfigs.get(state.runId);
  if (incoming?.config && (!confirmed || Number(incoming.updated_at || 0) > Number(confirmed.updated_at || 0))) {
    state.confirmedConfigs.set(state.runId, incoming);
  }
  const saved = state.confirmedConfigs.get(state.runId);
  if (saved && data?.run_id === state.runId) data.runtime_config = saved;
  const selected = String(state.configSaves.get(state.runId)?.value || saved?.config || "").trim();
  const exists = Array.from(el.config.options).some((option) => option.value === selected);
  el.config.value = exists ? selected : state.defaultConfig;
}

async function persistSelectedConfig() {
  if (!state.runId) return;
  const runId = state.runId;
  const selected = String(el.config.value || "").trim();
  if (!selected) return;
  const previous = state.configSaves.get(runId);
  const request = (previous?.request.catch(() => {}) || Promise.resolve()).then(async () => {
    const data = await apiPost(`/api/runs/${encodeURIComponent(runId)}/config`, { config: selected });
    const runtime = data.runtime_config || { config: selected };
    state.confirmedConfigs.set(runId, runtime);
    if (state.runId === runId && state.runData?.run_id === runId) {
      state.runData.runtime_config = runtime;
    }
  });
  const save = { value: selected, request };
  state.configSaves.set(runId, save);
  updateButtons();
  try {
    await request;
  } catch (error) {
    if (state.configSaves.get(runId) === save && state.runId === runId) {
      state.configSaves.delete(runId);
      applyRunConfigSelection(state.runData);
      throw error;
    }
  } finally {
    if (state.configSaves.get(runId) === save) state.configSaves.delete(runId);
    updateButtons();
  }
}

function applyServerCredentialHints() {
  if (state.serverCredentials.provider) {
    el.apiKey.value = "";
    el.apiKey.disabled = true;
    el.apiKey.placeholder = uiText("已由 api.env 配置");
    el.apiKey.title = uiText("当前请求自动使用服务端模型 API 凭据");
    removeSessionValue(API_KEY_STORAGE_KEY);
  }
  if (state.serverCredentials.elevenlabs && el.ttsApiKey) {
    el.ttsApiKey.value = "";
    el.ttsApiKey.disabled = true;
    el.ttsApiKey.placeholder = uiText("已由 api.env 配置");
    el.ttsApiKey.title = uiText("当前请求自动使用服务端 ELEVENLABS_API_KEY");
    removeSessionValue(TTS_API_KEY_STORAGE_KEY);
  }
  el.credentialsMenu?.classList.toggle(
    "hidden",
    state.serverCredentials.provider && state.serverCredentials.elevenlabs,
  );
}

async function loadRuns() {
  const [data] = await Promise.all([
    apiGet("/api/runs?recent_details=32"),
    loadSeriesNavigation(),
  ]);
  state.runs = data.runs || [];
  state.runListError = null;
  if (state.runData?.run_id === state.runId && state.runData.exists) mergeLoadedRunIntoList(state.runData);
  renderRuns();
}

async function loadSeriesNavigation() {
  try {
    const data = await apiGet("/api/series");
    state.seriesNavigation = data.series || [];
    state.seriesNavigationError = false;
  } catch {
    // A library request must not hide projects or interrupt a running episode.
    state.seriesNavigationError = true;
  }
}

async function refreshRunsAndCurrentRun() {
  if (state.runsRefreshing) return;
  state.runsRefreshing = true;
  setRefreshFeedback("loading", "正在刷新");
  updateButtons();
  try {
    const project = projectContext();
    const runId = project.runId;
    const planVersionAtRequest = state.planVersion;
    const artifactVersionAtRequest = state.runArtifactVersion;
    const jobRecovery = recoverActiveJob(project);
    const sessionRecovery = !runId && !state.agentSessionId ? restoreWorkspaceSession() : Promise.resolve(true);
    const [library, details] = await Promise.allSettled([
      apiGet("/api/runs?recent_details=32"),
      runId ? apiGet(`/api/runs/${encodeURIComponent(runId)}`) : Promise.resolve(null),
      loadSeriesNavigation(),
    ]);
    if (library.status === "fulfilled") {
      state.runs = library.value.runs || [];
      state.runListError = null;
    } else {
      state.runListError = library.reason;
    }
    const detailFailed = details.status === "rejected" && isCurrentProject(project);
    if (details.value?.exists === false && isCurrentProject(project)) {
      setStatus(() => uiText("项目暂不可用。请检查项目后刷新。"), true);
    } else if (detailFailed) {
      setStatus(() => uiText("项目详情暂未刷新：{0}", formatCaughtError(details.reason)), true);
    } else if (details.value && isCurrentProject(project) && artifactVersionAtRequest === state.runArtifactVersion) {
      const currentRunData = preserveLocalPlanAcrossRefresh(details.value, planVersionAtRequest);
      applyRunConfigSelection(currentRunData);
      applyRunArtifactUpdate(currentRunData);
      renderJobOutput(currentRunJob(), currentRunData);
    }
    if (state.runData?.run_id === state.runId && state.runData.exists) mergeLoadedRunIntoList(state.runData);
    renderRuns();
    const [sessionRestored] = await Promise.all([sessionRecovery, jobRecovery]);
    const partial = library.status === "rejected" || detailFailed || (isCurrentProject(project) && details.value?.exists === false) || !sessionRestored;
    setRefreshFeedback(partial ? "error" : "success", partial ? "部分内容未刷新" : "已刷新");
  } catch (error) {
    setRefreshFeedback("error", "刷新失败");
    throw error;
  } finally {
    state.runsRefreshing = false;
    updateButtons();
    scheduleRefreshFeedbackReset();
  }
}

function setRefreshFeedback(status, messageKey) {
  if (!el.refreshRuns || !el.refreshRunsFeedback) return;
  if (state.refreshFeedbackTimer) {
    clearTimeout(state.refreshFeedbackTimer);
    state.refreshFeedbackTimer = null;
  }
  el.refreshRuns.classList.toggle("is-loading", status === "loading");
  el.refreshRuns.classList.toggle("is-success", status === "success");
  el.refreshRuns.classList.toggle("is-error", status === "error");
  el.refreshRuns.setAttribute("aria-busy", status === "loading" ? "true" : "false");
  el.refreshRuns.dataset.uiTitle = messageKey || "刷新项目和状态";
  el.refreshRuns.title = uiText(el.refreshRuns.dataset.uiTitle);
  el.refreshRunsFeedback.dataset.uiText = messageKey || "";
  el.refreshRunsFeedback.textContent = uiText(messageKey || "");
  el.refreshRunsFeedback.dataset.status = status || "idle";
}

function scheduleRefreshFeedbackReset() {
  state.refreshFeedbackTimer = setTimeout(() => {
    setRefreshFeedback("idle", "");
  }, 1600);
}

async function searchProjectTitles(query) {
  const result = await apiGet(`/api/runs?search=${encodeURIComponent(query)}`);
  return result.list_mode === "search" ? (result.runs || []) : [];
}

function updateProjectSearch() {
  const query = el.runSearch.value.trim();
  const revision = ++state.projectSearchRevision;
  clearTimeout(state.projectSearchTimer);
  state.projectSearchMatches = [];
  state.projectSearchFeedback = query ? { key: "正在搜索项目名称…" } : null;
  renderRuns();
  if (!query) return;
  state.projectSearchTimer = setTimeout(async () => {
    try {
      const matches = await searchProjectTitles(query);
      if (revision !== state.projectSearchRevision) return;
      state.projectSearchMatches = matches;
      state.projectSearchFeedback = null;
    } catch (error) {
      if (revision !== state.projectSearchRevision) return;
      state.projectSearchFeedback = { key: "项目名称搜索暂不可用：{0}", error };
    }
    renderRuns();
  }, 300);
}

function renderRuns() {
  const libraryError = state.runListError
    ? `<p class="run-library-warning" role="status">${uiText("项目列表暂不可用。点击刷新重试。 {0}", escapeHtml(formatCaughtError(state.runListError)))}</p>`
    : "";
  if (!state.runs.length && !state.seriesNavigation.length) {
    el.runsList.innerHTML = libraryError || `<div class="subtle">${uiText("暂无项目")}</div>`;
    return;
  }
  const scrollTop = el.runsList.scrollTop;
  const query = el.runSearch.value.trim().toLocaleLowerCase();
  const matches = (...values) => !query || values.some((value) =>
    String(value || "").toLocaleLowerCase().includes(query));
  const runById = new Map(state.runs.map((run) => [run.run_id, run]));
  if (query) state.projectSearchMatches.forEach((run) => {
    const current = runById.get(run.run_id);
    if (!current || current.details_deferred) runById.set(run.run_id, { ...current, ...run });
  });
  const grouped = new Set();
  const renderItem = (run, episodeNumber = null) => {
      const active = run.run_id === state.runId ? " active" : "";
      const date = run.mtime ? new Date(run.mtime * 1000).toLocaleString(document.documentElement.lang) : "";
      const final = run.final_video ? uiText(" · 成片已完成") : "";
      const copying = run.run_id === state.duplicatingRunId;
      const copyProgress = copying ? state.duplicateProgress : null;
      const copyPercent = Math.max(0, Math.min(100, Number(copyProgress?.percent || 0)));
      return `
        <div class="run-row${copying ? " is-copying" : ""}">
          <button class="run-item${active}" type="button" data-run="${escapeAttr(run.run_id)}">
            ${episodeNumber !== null ? `<span class="run-episode-number">${uiText("第 {0} 集", escapeHtml(String(episodeNumber)))}</span>` : ""}
            <div class="run-title">${escapeHtml(run.title || run.run_id)}</div>
            <div class="run-meta">${escapeHtml(run.run_id)}${final}<br>${escapeHtml(date)}</div>
          </button>
          <button class="run-copy-button" type="button" data-duplicate-run="${escapeAttr(run.run_id)}"
            title="${uiText("复制完整项目")}" aria-label="${uiText("复制项目 {0}", escapeAttr(run.title || run.run_id))}" ${state.duplicatingRunId ? "disabled" : ""}>
            ${copying ? '<span aria-hidden="true">…</span>' : '<span class="run-copy-icon" aria-hidden="true"></span>'}
          </button>
          ${copying ? `
            <div class="run-copy-progress" role="progressbar" aria-label="${uiText("项目复制进度")}"
              aria-valuemin="0" aria-valuemax="100" aria-valuenow="${copyPercent}">
              <div class="run-copy-progress-label">
                <span>${escapeHtml(projectCopyPhaseLabel(copyProgress?.phase))}</span>
                <strong>${copyPercent.toFixed(0)}%</strong>
              </div>
              <div class="run-copy-progress-track"><span style="width:${copyPercent}%"></span></div>
              <div class="run-copy-progress-meta">${escapeHtml(projectCopyProgressText(copyProgress))}</div>
            </div>` : ""}
        </div>
      `;
  };
  const seriesHtml = state.seriesNavigation.map((series) => {
    // The series registry, not names or run-ID patterns, owns episode membership.
    const episodes = (series.episodes || state.runs
      .filter((run) => run.project?.series_id === series.series_id)
      .map((run) => ({run_id: run.run_id, number: run.project.episode_number, title: run.title})))
      .slice().sort((a, b) => a.number - b.number);
    const rows = episodes.map((episode) => {
      grouped.add(episode.run_id);
      const run = runById.get(episode.run_id);
      return {episode, run: {...run, run_id: episode.run_id,
        title: run && !run.details_deferred && run.title !== run.run_id ? run.title : episode.title || run?.title || episode.run_id}};
    });
    const titleMatches = matches(series.title, series.series_id);
    const visibleRows = query && !titleMatches
      ? rows.filter(({run}) => matches(run.title, run.run_id)) : rows;
    if (query && !titleMatches && !visibleRows.length) return "";
    const open = Boolean(query) || state.seriesExpanded.get(series.series_id) === true;
    const selected = rows.some(({run}) => run.run_id === state.runId);
    return `<details class="run-series${selected ? " contains-active" : ""}" data-series-group="${escapeAttr(series.series_id)}" ${open ? "open" : ""}>
      <summary><span class="run-series-chevron" aria-hidden="true">›</span><span class="run-series-heading"><strong>${escapeHtml(series.title)}</strong><small>${uiText("{0} 集 · {1} 项共享素材", Number(series.episode_count || 0), Number(series.asset_count || 0))}</small></span></summary>
      <div class="run-series-episodes">${visibleRows.map(({run, episode}) => renderItem(run, episode.number)).join("") || uiText('<p class="run-series-empty">还没有分集</p>')}</div>
      <button class="run-series-manage" type="button" data-series-manage="${escapeAttr(series.series_id)}">${uiText("管理分集与共享素材")}</button>
    </details>`;
  }).join("");
  const independent = [...runById.values()].filter((run) => !grouped.has(run.run_id) && matches(run.title, run.run_id));
  const feedback = state.projectSearchFeedback;
  let searchFeedback = "";
  if (query) {
    searchFeedback = feedback
      ? uiText(feedback.key, feedback.error ? formatCaughtError(feedback.error) : "")
      : !seriesHtml && !independent.length ? uiText("没有匹配的项目") : "";
  }
  el.runsList.innerHTML = `${libraryError}${state.seriesNavigationError ? uiText('<p class="run-library-warning">连续剧列表暂不可用，可先打开下面的项目。</p>') : ''}
    ${searchFeedback ? `<div class="subtle" role="status">${escapeHtml(searchFeedback)}</div>` : ""}
    ${seriesHtml ? `<div class="run-library-label">${uiText("连续剧")}</div>${seriesHtml}` : ''}
    ${independent.length ? `<div class="run-library-label">${state.seriesNavigationError ? uiText('其他项目') : uiText('独立项目')}<span>${independent.length}</span></div>${independent.map((run) => renderItem(run)).join("")}` : ''}`;
  el.runsList.scrollTop = scrollTop;
  el.runsList.querySelectorAll(".run-item").forEach((button) => {
    button.addEventListener("click", () => guard(() => loadRun(button.dataset.run)));
  });
  el.runsList.querySelectorAll("[data-duplicate-run]").forEach((button) => {
    button.addEventListener("click", () => guard(() => duplicateRun(button.dataset.duplicateRun)));
  });
  el.runsList.querySelectorAll("[data-series-group]").forEach((group) => {
    group.addEventListener("toggle", () => {
      if (!query) state.seriesExpanded.set(group.dataset.seriesGroup, group.open);
    });
  });
  el.runsList.querySelectorAll("[data-series-manage]").forEach((button) => {
    button.addEventListener("click", () => window.dispatchEvent(new CustomEvent("shortdrama:open-series", {detail: {seriesId: button.dataset.seriesManage}})));
  });
}

async function duplicateRun(runId) {
  if (!runId || state.duplicatingRunId || state.duplicateJobId) return;
  const source = state.runs.find((run) => run.run_id === runId);
  const defaultName = uiText("{0} · 副本", source?.title || runId);
  const name = window.prompt(uiText("副本名称"), defaultName);
  if (name === null) return;
  const project = projectContext();
  state.duplicatingRunId = runId;
  state.duplicateProgress = { phase: "queued", percent: 0 };
  renderRuns();
  setStatus(uiText("正在准备复制项目"));
  try {
    const data = await postProjectJob(`/api/runs/${encodeURIComponent(runId)}/duplicate`, {
      name: name.trim() || defaultName,
    });
    state.duplicateJobId = String(data.job_id || "");
    if (!state.duplicateJobId) throw uiError("后端没有返回复制任务标识");
    setSessionValue(PROJECT_COPY_JOB_STORAGE_KEY, state.duplicateJobId);
    await monitorProjectCopyJob(state.duplicateJobId, runId, project);
  } finally {
    clearProjectCopyState();
  }
}

function projectCopyPhaseLabel(phase) {
  return {
    queued: uiText("等待复制"),
    scanning: uiText("统计项目文件"),
    copying: uiText("复制项目文件"),
    rewriting: uiText("整理副本路径"),
    reconnecting: uiText("正在恢复连接"),
    complete: uiText("复制完成"),
  }[String(phase || "")] || uiText("正在复制项目");
}

function projectCopyProgressText(progress) {
  if (progress?.phase === "reconnecting") return uiText("连接恢复后会继续显示进度");
  const copiedFiles = Number(progress?.copied_files || 0);
  const totalFiles = Number(progress?.total_files || 0);
  const copiedBytes = Number(progress?.copied_bytes || 0);
  const totalBytes = Number(progress?.total_bytes || 0);
  const parts = [];
  if (totalFiles > 0) parts.push(uiText("{0}/{1} 个文件", copiedFiles, totalFiles));
  if (totalBytes > 0) parts.push(`${formatBytes(copiedBytes)} / ${formatBytes(totalBytes)}`);
  return parts.join(" · ") || uiText("正在统计项目大小");
}

function updateProjectCopyProgress() {
  const row = el.runsList.querySelector(`[data-run="${CSS.escape(state.duplicatingRunId)}"]`)?.closest(".run-row");
  const bar = row?.querySelector(".run-copy-progress");
  if (!bar) return;
  const progress = state.duplicateProgress;
  const percent = Math.max(0, Math.min(100, Number(progress?.percent || 0)));
  if (bar.getAttribute("aria-valuenow") !== String(percent)) {
    bar.setAttribute("aria-valuenow", String(percent));
    bar.querySelector(".run-copy-progress-label strong").textContent = `${percent.toFixed(0)}%`;
    bar.querySelector(".run-copy-progress-track span").style.width = `${percent}%`;
  }
  const label = bar.querySelector(".run-copy-progress-label span");
  const phase = projectCopyPhaseLabel(progress?.phase);
  if (label.textContent !== phase) label.textContent = phase;
  const meta = bar.querySelector(".run-copy-progress-meta");
  const text = projectCopyProgressText(progress);
  if (meta.textContent !== text) meta.textContent = text;
}

async function finishProjectCopy(job, project) {
  const destination = String(job.result?.run_id || "");
  const title = String(job.result?.title || destination);
  try {
    await loadRuns();
    if (destination && project && isCurrentProject(project) && (!project.runId || project.runId === job.run_id)) {
      await loadRun(destination);
      if (state.runId === destination && state.runData?.exists) return;
    }
  } catch (error) {
    console.warn("Could not refresh project list after copy", error);
  }
  state.workspaceNoticeMessage = () => uiText("项目副本已创建 · {0}", title);
  renderWorkspaceNoticeText();
  el.openCopy.dataset.run = destination;
  el.openCopy.hidden = !destination;
  el.workspaceNotice.classList.add("is-success");
  el.workspaceNotice.classList.remove("hidden");
}

async function monitorProjectCopyJob(jobId, sourceRunId = "", project = null) {
  state.duplicateJobId = String(jobId || "");
  setSessionValue(PROJECT_COPY_JOB_STORAGE_KEY, state.duplicateJobId);
  while (state.duplicateJobId === jobId) {
    let job;
    try {
      job = await apiGet(`/api/jobs/${encodeURIComponent(jobId)}`);
    } catch (error) {
      if (!isRetryableRequest(error)) throw error;
      state.duplicateProgress = { ...state.duplicateProgress, phase: "reconnecting" };
      updateProjectCopyProgress();
      await waitMs(JOB_POLL_INTERVAL_MS);
      continue;
    }
    const previousSource = state.duplicatingRunId;
    state.duplicatingRunId = String(job.run_id || sourceRunId || state.duplicatingRunId);
    state.duplicateProgress = job.progress || state.duplicateProgress || { phase: job.status, percent: 0 };
    if (state.duplicatingRunId !== previousSource) renderRuns();
    else updateProjectCopyProgress();
    if (job.status === "complete") {
      await finishProjectCopy(job, project);
      return;
    }
    if (["failed", "cancelled"].includes(job.status)) {
      const message = localizedJobError(job) || (job.status === "cancelled" ? uiText("项目复制已停止") : uiText("项目复制失败"));
      throw new Error(message);
    }
    await waitMs(400);
  }
}

function clearProjectCopyState() {
  const wasCopying = Boolean(state.duplicatingRunId || state.duplicateJobId);
  state.duplicatingRunId = "";
  state.duplicateJobId = "";
  state.duplicateProgress = null;
  setSessionValue(PROJECT_COPY_JOB_STORAGE_KEY, "");
  if (wasCopying) renderRuns();
}

async function recoverProjectCopyJob() {
  const jobId = getSessionValue(PROJECT_COPY_JOB_STORAGE_KEY);
  if (!jobId || state.duplicateJobId) return;
  try {
    await monitorProjectCopyJob(jobId);
  } catch (error) {
    setStatus(() => formatCaughtError(error), true);
  } finally {
    clearProjectCopyState();
  }
}

function waitMs(milliseconds) {
  return new Promise((resolve) => setTimeout(resolve, milliseconds));
}

function projectContext() {
  return { runId: state.runId, epoch: state.workspaceEpoch };
}

function isCurrentProject(project) {
  return project.runId === state.runId && project.epoch === state.workspaceEpoch;
}

function selectWorkspaceRun(runId, sessionId = "") {
  if (runId === state.runId) return;
  if (el.projectDiagnostics.open) el.projectDiagnostics.close();
  selectAgentDraft(runId, sessionId);
  for (const panel of [el.panels.overview, el.panels.videos, el.assetDetail]) {
    panel.querySelectorAll("video, audio").forEach((player) => player.pause());
    panel.replaceChildren();
  }
  state.runId = runId;
  state.workspaceEpoch += 1;
  state.planRevision = null;
  state.profileWatch = null;
  state.jobRecovery = null;
  state.runArtifactVersion = 0;
  state.followUpJobPending = false;
  state.deferredViews.clear();
  resetPlanSaveState();
  stopWatchingJob();
  state.lastJob = null;
  state.pendingNodeJobs.clear();
  state.currentAssetJob = null;
  state.selectedProductionNodeId = "";
  if (el.projectStatus.matches(":popover-open")) el.projectStatus.hidePopover();
  el.projectStatus.textContent = "";
  el.workspaceNotice.classList.add("hidden");
  el.agentProgress.replaceChildren();
}

async function loadRun(runId, { preserveAgentSession = false, preserveEditorFocus = false } = {}) {
  const switchingRun = Boolean(runId && runId !== state.runId);
  const loadEpoch = ++state.runLoadEpoch;
  const previousProject = projectContext();
  if (switchingRun && !(await finishPendingPlanSave(previousProject))) return;
  if (loadEpoch !== state.runLoadEpoch || !isCurrentProject(previousProject)) return;
  if (switchingRun) {
    selectWorkspaceRun(runId, preserveAgentSession ? state.agentSessionId : "");
    state.agentRunId = runId;
    state.agentDetached = false;
    state.selectedAssetKey = "";
    resetAssetRenderCache();
    state.selectedShot = 0;
    state.plan = null;
    state.runData = { run_id: runId, partial: true };
    document.body.classList.add("project-loading-details");
    renderRuns();
    updateAgentSubtitle();
    showRunLoading(runId);
    if (el.assetGrid) el.assetGrid.innerHTML = `<div class="subtle">${uiText("正在加载素材")}</div>`;
    if (el.assetDetail) el.assetDetail.innerHTML = uiText("正在加载当前项目素材。");
  }
  const project = projectContext();
  const stillLoading = () => loadEpoch === state.runLoadEpoch && isCurrentProject(project);
  const planVersionAtRequest = state.planVersion;
  const artifactVersionAtRequest = state.runArtifactVersion;
  // The detailed request can finish before the preview. Settle it now so a
  // quick failure never becomes an unhandled rejection while previewing.
  const fullRequest = apiGet(`/api/runs/${encodeURIComponent(runId)}`)
    .then((data) => ({ data }), (error) => ({ error }));
  const agentSessionRequest = switchingRun && !preserveAgentSession
    ? syncAgentSessionToRun(runId, { force: true }).catch((error) => {
        if (stillLoading()) setStatus(() => uiText("Agent 会话恢复失败：{0}", formatCaughtError(error)), true);
      })
    : Promise.resolve();
  // A project can have a running job even when its media catalog is unavailable.
  const jobRecovery = (switchingRun || state.runData?.partial)
    ? agentSessionRequest.then(() => recoverActiveJob(project))
    : null;
  if (switchingRun) {
    try {
      const core = await apiGet(`/api/runs/${encodeURIComponent(runId)}?view=core`);
      if (!stillLoading()) return;
      if (artifactVersionAtRequest === state.runArtifactVersion) {
        state.runData = core;
        applyRunPlanState(core);
        mergeLoadedRunIntoList(core);
        applyRunConfigSelection(core);
        resetPlanSaveState(state.plan ? "saved" : "idle");
        renderEditor();
        setActiveRunLabel(runId, runDisplayName(core, uiText("正在打开项目")), uiText("正在补齐素材"));
        updateButtons();
        await new Promise((resolve) => requestAnimationFrame(resolve));
      }
    } catch (_) {
      // The complete request below remains the authoritative fallback.
    }
  }
  let { data, error } = await fullRequest;
  if (!stillLoading()) return;
  document.body.classList.remove("project-loading-details");
  if (artifactVersionAtRequest !== state.runArtifactVersion) {
    // A newer job result can arrive while the initial details are in flight.
    data = state.runData;
    error = null;
  }
  if (error || data?.exists === false) {
    const message = () => error ? formatCaughtError(error) : uiText("项目不存在");
    if (state.plan) {
      setActiveRunLabel(runId, state.plan.title);
      setStatus(() => uiText("项目详情暂未加载：{0}", message()), true);
    } else {
      showRunLoadError(runId, message());
    }
    await jobRecovery;
    return;
  }
  const preserveEdits = state.planVersion !== planVersionAtRequest || state.planDirty || state.planSaveInFlight;
  if (preserveEdits) data = preserveLocalPlanAcrossRefresh(data, planVersionAtRequest);
  state.agentRunId = runId;
  state.agentDetached = false;
  rememberAgentProject();
  updateAgentSubtitle();
  const keepPlan = preserveEdits || (
    (preserveEditorFocus || switchingRun) && canReuseEditorPlan(data)
  );
  state.runData = data;
  if (!keepPlan) applyRunPlanState(data);
  else if (!preserveEdits && data.plan_revision) state.planRevision = data.plan_revision;
  mergeLoadedRunIntoList(data);
  applyRunConfigSelection(data);
  // A project switch already resets selection before its requests start.
  // Late hydration/refresh must not jump away from a shot or asset the user
  // selected while the real backend response was still in flight.
  if (!preserveEdits) resetPlanSaveState(state.plan ? "saved" : "idle");
  renderRuns();
  renderEditor({ preserveFocus: keepPlan });
  renderJobOutput(state.lastJob, data);
  updateButtons();
  await jobRecovery;
}

function mergeLoadedRunIntoList(data) {
  if (!data?.run_id) return;
  const plan = data.plan && typeof data.plan === "object" ? data.plan : {};
  const manifest = data.manifest && typeof data.manifest === "object" ? data.manifest : {};
  const project = data.project && typeof data.project === "object" ? data.project : {};
  const title = project.display_name || plan.title || manifest.title || data.run_id;
  const request = plan.original_request || plan.request || manifest.original_request || manifest.request || "";
  const existingIndex = state.runs.findIndex((run) => run.run_id === data.run_id);
  const existing = existingIndex >= 0 ? state.runs[existingIndex] : {};
  const next = {
    ...existing,
    run_id: data.run_id,
    title,
    request,
    has_plan: Boolean(data.plan),
    has_manifest: Boolean(data.manifest),
    final_video: data.final_video || existing.final_video || null,
    project,
    details_deferred: false,
  };
  if (existingIndex >= 0) state.runs.splice(existingIndex, 1, next);
  else state.runs.unshift(next);
}

function showRunLoading(runId) {
  el.editor.classList.add("hidden");
  el.emptyState.classList.remove("hidden", "planning-mode");
  el.emptyState.innerHTML = `
    <div class="project-load-shell" role="status" aria-live="polite">
      <span class="project-load-spinner" aria-hidden="true"></span>
      <div><strong>${uiText("正在打开项目")}</strong><p>${escapeHtml(runId)}</p></div>
    </div>
  `;
  setActiveRunLabel(runId, uiText("正在加载"));
}

function showRunLoadError(runId, message) {
  el.editor.classList.add("hidden");
  el.emptyState.classList.remove("hidden", "planning-mode");
  el.emptyState.innerHTML = `
    <div class="project-load-shell" role="alert"><div>
      <strong>${uiText("无法打开项目")}</strong><p>${escapeHtml(message)}</p>
      <button type="button" data-retry-project>${uiText("重试")}</button>
    </div></div>`;
  el.emptyState.querySelector("[data-retry-project]").addEventListener("click", () => {
    guard(() => {
      if (!runId) {
        window.location.reload();
        return;
      }
      // Restart the loader with the same project and a fresh request.
      showRunLoading(runId);
      return loadRun(runId);
    });
  });
  setActiveRunLabel(runId, uiText("加载失败"));
  updateButtons();
}

function runDisplayName(data, fallback = uiText("未命名")) {
  return data?.project?.display_name || data?.plan?.title || fallback;
}

function setActiveRunLabel(runId, title, status = "") {
  const label = [title, status, runId].filter(Boolean).join(" · ");
  el.activeRun.textContent = label;
  el.activeRun.title = label;
}

function applyRunPlanState(data, options = {}) {
  if (options.preserveDirty && (state.planDirty || state.planSaveInFlight) && state.plan) return;
  if (data?.plan) {
    state.plan = cloneJson(data.plan);
    state.planRevision = data.plan_revision ?? null;
    return;
  }
  state.plan = null;
  state.planRevision = null;
}

function canReuseEditorPlan(data) {
  return Boolean(state.plan && (
    state.planDirty || state.planSaveInFlight
    || (data?.plan && JSON.stringify(data.plan) === JSON.stringify(state.runData?.plan))
  ));
}

function applyRunArtifactUpdate(data) {
  state.runArtifactVersion += 1;
  const keepPlan = canReuseEditorPlan(data);
  state.runData = data;
  if (!keepPlan) applyRunPlanState(data);
  else if (!state.planDirty && !state.planSaveInFlight && data?.plan_revision) state.planRevision = data.plan_revision;
  renderEditor({ preserveFocus: keepPlan });
}

function preserveLocalPlanAcrossRefresh(data, planVersionAtRequest) {
  if (!data || !state.plan) return data;
  const planChangedDuringRequest = state.planVersion !== planVersionAtRequest;
  if (!planChangedDuringRequest && !state.planDirty && !state.planSaveInFlight) return data;
  return {
    ...data,
    plan: state.plan,
    plan_revision: state.planRevision,
    // This response may contain dependencies derived before the latest edit.
    // Keep the newest graph until the plan-save response replaces it.
    production_graph: state.runData?.production_graph || data.production_graph,
  };
}

function normalizeIntroPlan(intro, title = "") {
  const source = intro && typeof intro === "object" ? intro : {};
  return {
    ...source,
    cover_title: source.cover_title || source.title || title || "",
    hook: source.hook || "",
    narration: source.narration || source.voiceover || source.subtitle || "",
    narration_en: source.narration_en || source.voiceover_en || source.subtitle_en || source.caption_en || "",
    cold_open_shot_id: source.cold_open_shot_id || "",
    cold_open_action: source.cold_open_action || "",
    cold_open_action_en: source.cold_open_action_en || "",
    cold_open_sound: source.cold_open_sound || "",
    cold_open_sound_en: source.cold_open_sound_en || "",
    beats: Array.isArray(source.beats) ? cloneJson(source.beats) : [],
    flashback_shot_ids: Array.isArray(source.flashback_shot_ids)
      ? cloneJson(source.flashback_shot_ids)
      : Array.isArray(source.keyframe_shot_ids)
        ? cloneJson(source.keyframe_shot_ids)
        : [],
    ending_on_cover: parseBooleanDefault(source.ending_on_cover, true),
  };
}

function parseBooleanDefault(value, fallback) {
  if (typeof value === "boolean") return value;
  const text = String(value ?? "").trim().toLowerCase();
  if (!text) return fallback;
  if (["false", "0", "no", "否"].includes(text)) return false;
  if (["true", "1", "yes", "是"].includes(text)) return true;
  return fallback;
}

function cloneJson(value) {
  return JSON.parse(JSON.stringify(value ?? null));
}

async function savePlan(options = {}) {
  if (!state.runId || !state.plan) return false;
  const project = projectContext();
  if (state.planSaveInFlight && state.planSavePromise) {
    try {
      await state.planSavePromise;
    } catch {
      // A failed older save must not prevent the newest local edit from saving.
    }
    if (!isCurrentProject(project)) return false;
    if (!state.planDirty) return true;
    return savePlan(options);
  }
  if (!state.planDirty) return true;
  const request = performPlanSave(options);
  state.planSavePromise = request;
  try {
    return await request;
  } finally {
    if (state.planSavePromise === request) state.planSavePromise = null;
  }
}

async function finishPendingPlanSave(project) {
  while (isCurrentProject(project) && state.plan && state.planDirty) {
    await savePlan({ refreshEditor: false });
  }
  return isCurrentProject(project);
}

async function performPlanSave(options = {}) {
  const project = projectContext();
  const refreshEditor = options.refreshEditor !== false;
  clearPlanSaveTimer();
  const version = state.planVersion;
  const artifactVersion = state.runArtifactVersion;
  const plan = JSON.parse(JSON.stringify(state.plan));
  let refreshAfterSave = false;
  state.planSaveInFlight = true;
  state.planSaveStatus = "saving";
  updatePlanSaveUi();
  try {
    const data = await apiPost(`/api/runs/${encodeURIComponent(project.runId)}/plan`, {
      plan,
      plan_revision: state.planRevision,
    });
    if (!isCurrentProject(project)) return false;
    state.planRevision = data.run.plan_revision ?? state.planRevision;
    const isCurrent = state.planVersion === version;
    const artifactsChanged = state.runArtifactVersion !== artifactVersion;
    // The save receipt owns the plan but may have been captured before a job published.
    const savedRun = artifactsChanged ? {
      ...state.runData,
      plan: data.run.plan,
      plan_revision: state.planRevision,
    } : data.run;
    if (isCurrent) {
      state.runData = savedRun;
      refreshAfterSave = artifactsChanged;
      if (refreshEditor) applyRunPlanState(savedRun);
      state.planDirty = false;
      state.planSaveStatus = "saved";
      mergeLoadedRunIntoList(savedRun);
      if (refreshEditor) {
        renderEditor();
        renderJobOutput(currentRunJob(), savedRun);
      } else {
        Object.keys(el.panels).forEach((name) => state.deferredViews.add(name));
        const active = document.activeElement;
        if (!el.panels[state.activeTab]?.contains(active) || !active.matches("input, select, textarea, [contenteditable]")) {
          renderWorkspaceTab(state.activeTab);
        }
      }
      const title = runDisplayName(savedRun, state.plan.title);
      setActiveRunLabel(project.runId, title);
      const libraryTitle = el.runsList.querySelector(`[data-run="${CSS.escape(project.runId)}"] .run-title`);
      if (!libraryTitle || el.runSearch.value.trim()) {
        renderRuns();
      } else if (libraryTitle.textContent !== title) {
        libraryTitle.textContent = title;
        libraryTitle.closest(".run-row")?.querySelector("[data-duplicate-run]")
          ?.setAttribute("aria-label", uiText("复制项目 {0}", title));
      }
    } else {
      state.runData = { ...savedRun, plan: state.plan };
      state.planDirty = true;
      state.planSaveStatus = "dirty";
    }
    return isCurrent;
  } catch (error) {
    if (!isCurrentProject(project)) return false;
    state.planSaveStatus = "error";
    setStatus(() => uiText("保存失败：{0}", caughtErrorMessage(error)), true);
    throw error;
  } finally {
    if (isCurrentProject(project)) {
      state.planSaveInFlight = false;
      if (state.planDirty && state.planSaveStatus === "dirty") scheduleAutoSave();
      updatePlanSaveUi();
      if (refreshAfterSave) {
        loadRun(project.runId, { preserveEditorFocus: true }).catch((error) => {
          if (isCurrentProject(project)) setStatus(() => uiText("策划已保存，项目详情暂未刷新：{0}", formatCaughtError(error)), true);
        });
      }
    }
  }
}

async function discardPlanChanges() {
  if (!state.planDirty || state.planSaveInFlight || !window.confirm(uiText("撤回当前项目的未保存修改？"))) return;
  const project = projectContext();
  const version = state.planVersion;
  const run = await apiGet(`/api/runs/${encodeURIComponent(project.runId)}`);
  if (!isCurrentProject(project) || state.planVersion !== version || state.planSaveInFlight) return;
  if (!run.plan) throw uiError("未能读取已保存的策划，请重试");
  state.runData = run;
  applyRunPlanState(run);
  resetPlanSaveState("saved");
  el.workspaceNotice.classList.add("hidden");
  renderEditor();
  renderJobOutput(currentRunJob(), run);
}

function projectGenerationBusy() {
  return Boolean(
    (state.jobId && state.watchedJobRunId === state.runId)
    || state.jobRecovery?.epoch === state.workspaceEpoch
    || state.generationSubmissions.has(state.runId)
  );
}

async function submitProjectGeneration(project, submit) {
  if (!isCurrentProject(project) || !project.runId || projectGenerationBusy()) return;
  state.generationSubmissions.add(project.runId);
  updateButtons();
  try {
    return await submit();
  } catch (error) {
    if (error instanceof Error) error.projectScope = project;
    throw error;
  } finally {
    state.generationSubmissions.delete(project.runId);
    updateButtons();
  }
}

async function generateVideo() {
  if (!state.runId || !state.plan) return;
  const project = projectContext();
  const agentContext = currentAgentWatchContext();
  return submitProjectGeneration(project, async () => {
    if (!(await finishPendingPlanSave(project))) return;
    state.currentAssetJob = null;
    const data = await postProjectJob(`/api/runs/${encodeURIComponent(project.runId)}/generate`, productionJobPayload());
    if (isCurrentProject(project)) watchJob(data.job_id, agentContext, project.runId);
  });
}

async function generateStage(stage, options = {}) {
  if (!state.runId || !state.plan || !stage) return;
  const project = projectContext();
  const agentContext = options.agentContext || currentAgentWatchContext();
  return submitProjectGeneration(project, async () => {
    if (!(await finishPendingPlanSave(project))) return;
    state.currentAssetJob = null;
    const payload = productionJobPayload();
    payload.stage = stage;
    const data = await postProjectJob(`/api/runs/${encodeURIComponent(project.runId)}/stage`, payload);
    if (isCurrentProject(project)) watchJob(data.job_id, agentContext, project.runId);
    return data;
  });
}

async function runAgentStageShortcut(stage, command = "") {
  const label = stageAction(stage);
  const assistantLocalId = nextAgentLocalId("assistant");
  const agentContext = currentAgentWatchContext();
  appendAgentMessages([
    {
      role: "user",
      content: String(command || label || "").trim() || label,
      local_id: nextAgentLocalId("user"),
      local: true,
    },
    {
      role: "assistant",
      content: uiText("我会直接启动{0}，不经过 LLM 选择工具。", label),
      local_id: assistantLocalId,
      local: true,
      pending: true,
      agent_mode: "job_status_local",
    },
  ]);

  if (!state.runId || !state.plan) {
    replaceAgentMessage(assistantLocalId, {
      content: uiText("还没有可用策划，不能直接{0}。请先生成或选择一个已有 run。", label),
      pending: false,
    });
    setStatus(() => uiText("缺少策划"), true);
    return;
  }

  state.agentBusy = true;
  updateButtons();
  try {
    const data = await generateStage(stage, { agentContext });
    if (!isAgentSessionCurrent(agentContext.sessionId, agentContext.epoch)) return;
    if (!data?.job_id) throw uiError("分步任务未提交，请检查策划或生成模式后重试");
    if (data?.job_id) state.agentJobId = data.job_id;
    replaceAgentMessage(assistantLocalId, {
      content: [
        uiText("我已经开始{0}。", label),
        data?.run_id ? `run_id：${data.run_id}` : "",
        data?.job_id ? `job_id：${data.job_id}` : "",
        uiText("任务进度会在这里和画布上更新。"),
      ].filter(Boolean).join("\n"),
      pending: false,
    });
  } catch (error) {
    if (isAgentSessionCurrent(agentContext.sessionId, agentContext.epoch)) {
      replaceAgentMessage(assistantLocalId, agentErrorMessage(error));
    }
    throw error;
  } finally {
    if (isAgentSessionCurrent(agentContext.sessionId, agentContext.epoch)) {
      state.agentBusy = false;
      updateButtons();
    }
  }
}

function basePayload() {
  if (state.configSaves.has(state.runId)) throw uiError("生成模式正在保存，请稍候");
  const elevenLabsApiKey = currentTtsApiKey();
  return {
    config: el.config.value,
    api_key: currentApiKey(),
    tts_api_key: elevenLabsApiKey,
    bgm_api_key: elevenLabsApiKey,
  };
}

function productionJobPayload() {
  return { ...basePayload(), plan_revision: state.planRevision };
}

function currentApiKey() {
  if (state.serverCredentials.provider) return "";
  const typed = el.apiKey.value.trim();
  if (typed) {
    setSessionValue(API_KEY_STORAGE_KEY, typed);
    return typed;
  }
  return getSessionValue(API_KEY_STORAGE_KEY);
}

function restoreApiKey() {
  const stored = getSessionValue(API_KEY_STORAGE_KEY);
  if (stored && !el.apiKey.value) {
    el.apiKey.value = stored;
  }
  const storedTts = getSessionValue(TTS_API_KEY_STORAGE_KEY);
  if (storedTts && el.ttsApiKey && !el.ttsApiKey.value) {
    el.ttsApiKey.value = storedTts;
  }
}

function currentTtsApiKey() {
  if (!el.ttsApiKey) return "";
  if (state.serverCredentials.elevenlabs) return "";
  const typed = el.ttsApiKey.value.trim();
  if (typed) {
    setSessionValue(TTS_API_KEY_STORAGE_KEY, typed);
    return typed;
  }
  return getSessionValue(TTS_API_KEY_STORAGE_KEY);
}

function getSessionValue(key) {
  try {
    return sessionStorage.getItem(key) || "";
  } catch {
    return "";
  }
}

function setSessionValue(key, value) {
  try {
    sessionStorage.setItem(key, value);
  } catch {
    // Browsers can disable storage; direct input still works for the current request.
  }
}

function removeSessionValue(key) {
  try {
    sessionStorage.removeItem(key);
  } catch {
    // Server-side credentials still work when browser storage is unavailable.
  }
}

function getSessionJson(key) {
  try {
    return JSON.parse(getSessionValue(key) || "null");
  } catch {
    removeSessionValue(key);
    return null;
  }
}

function rememberAgentProject() {
  if (!state.agentSessionId || !state.agentRunId || state.agentDetached) {
    removeSessionValue(AGENT_PROJECT_STORAGE_KEY);
    return;
  }
  setSessionValue(AGENT_PROJECT_STORAGE_KEY, JSON.stringify({
    session_id: state.agentSessionId,
    run_id: state.agentRunId,
  }));
}

function createAgentDraft() {
  return { text: "", attachments: [], images: [], assets: [] };
}

function selectAgentDraft(runId, sessionId, { carryDraft = false } = {}) {
  const key = JSON.stringify([runId || "", sessionId || ""]);
  if (key === state.agentDraftKey) return;
  const draft = state.agentDraft;
  draft.text = el.agentInput.value;
  const saved = state.agentDrafts.get(key);
  if (!carryDraft || saved) {
    if (draft.text || draft.attachments.length || draft.images.length || draft.assets.length) {
      state.agentDrafts.set(state.agentDraftKey, draft);
    }
    state.agentDraft = saved || createAgentDraft();
  }
  state.agentDraftKey = key;
  state.agentDrafts.delete(key);
  el.agentInput.value = state.agentDraft.text;
  if (el.agentAssetPicker.matches(":popover-open")) el.agentAssetPicker.hidePopover();
  renderAgentAttachments();
}

function bumpAgentSessionEpoch() {
  state.agentSessionEpoch += 1;
  state.agentSessionResolving = false;
  return state.agentSessionEpoch;
}

function isAgentSessionCurrent(sessionId = "", epoch = state.agentSessionEpoch) {
  if (epoch !== state.agentSessionEpoch) return false;
  const targetSessionId = String(sessionId || "");
  if (targetSessionId && state.agentSessionId !== targetSessionId) return false;
  return true;
}

function currentAgentWatchContext() {
  return {
    sessionId: state.agentSessionId || "",
    epoch: state.agentSessionEpoch,
  };
}

function activeAgentSessionJobId(session) {
  const jobId = String(session?.last_job_id || "");
  const status = String(session?.last_job_status || "");
  return jobId && !["complete", "failed", "cancelled", "terminal"].includes(status) ? jobId : "";
}

function currentWatchedJobAgentContext(job) {
  const jobId = String(job?.job_id || "");
  if (!jobId || jobId !== String(state.jobId || "")) return null;
  if (!state.agentSessionId || !state.watchedJobAgentSessionId) return null;
  if (state.watchedJobAgentSessionId !== state.agentSessionId) return null;
  if (state.watchedJobAgentSessionEpoch !== state.agentSessionEpoch) return null;
  return {
    sessionId: state.watchedJobAgentSessionId,
    epoch: state.watchedJobAgentSessionEpoch,
  };
}

async function ensureAgentSession(options = {}) {
  if (state.agentSessionId) return state.agentSessionId;
  const bindCurrentRun = options.bindCurrentRun !== false;
  const requestEpoch = state.agentSessionEpoch;
  const storedSessionId = getSessionValue(AGENT_SESSION_STORAGE_KEY);
  let rememberedRun = "";
  if (storedSessionId && (bindCurrentRun || state.agentDetached || !state.agentRunId)) {
    if (bindCurrentRun) {
      try {
        const selectedProject = JSON.parse(getSessionValue(AGENT_PROJECT_STORAGE_KEY) || "{}");
        if (selectedProject?.session_id === storedSessionId) rememberedRun = String(selectedProject.run_id || "");
      } catch (_) {
        // Invalid saved selection can be ignored when restoring the session.
      }
    }
    try {
      const restored = await apiGet(`/api/agent/sessions/${encodeURIComponent(storedSessionId)}`);
      if (!isAgentSessionCurrent("", requestEpoch)) return state.agentSessionId;
      const session = restored.session || restored;
      if (session.session_id !== storedSessionId) throw uiError("未收到原会话的有效数据");
      applyAgentSessionState(session, { expectedEpoch: requestEpoch });
      state.agentDetached = !state.agentRunId;
      if (rememberedRun) {
        state.agentRunId = rememberedRun;
        state.agentDetached = false;
        rememberAgentProject();
      }
      selectAgentDraft(state.agentRunId, state.agentSessionId, { carryDraft: true });
      state.agentMessages = Array.isArray(session.messages) ? session.messages : [];
      state.agentJobId = activeAgentSessionJobId(session);
      renderAgentMessages();
      syncAgentSessionPolling();
      if (state.agentJobId) await pollAgentSession();
      updateAgentSubtitle();
      return state.agentSessionId;
    } catch (error) {
      if (!isAgentSessionCurrent("", requestEpoch)) return state.agentSessionId;
      if (!isAgentSessionExpiredError(error)) throw error;
      removeSessionValue(AGENT_SESSION_STORAGE_KEY);
      removeSessionValue(AGENT_PROJECT_STORAGE_KEY);
    }
  }
  const boundRunId = rememberedRun || (!state.agentDetached ? (state.agentRunId || (bindCurrentRun ? state.runId : "")) : "");
  const data = await apiPost(boundRunId ? "/api/agent/sessions/resolve" : "/api/agent/sessions", {
    run_id: boundRunId,
  });
  if (!isAgentSessionCurrent("", requestEpoch)) return state.agentSessionId;
  const session = data.session || {};
  applyAgentSessionState(session, { expectedEpoch: requestEpoch });
  syncAgentSessionPolling();
  if (boundRunId) {
    state.agentRunId = boundRunId;
    state.agentDetached = false;
    rememberAgentProject();
  }
  selectAgentDraft(boundRunId, state.agentSessionId, { carryDraft: true });
  updateAgentSubtitle();
  if (!options.preserveMessages) {
    state.agentMessages = session.messages || [];
    renderAgentMessages();
  }
  return state.agentSessionId;
}

async function startNewAgentSession() {
  if (state.agentSessionResolving) return;
  const project = projectContext();
  if (!(await finishPendingPlanSave(project))) return;
  if (state.agentSessionResolving) return;
  let requestEpoch = state.agentSessionEpoch;
  state.agentSessionResolving = true;
  updateAgentSubtitle(uiText("正在创建新会话"));
  updateButtons();
  let session;
  try {
    const data = await apiPost("/api/agent/sessions", { run_id: "" });
    if (!isAgentSessionCurrent("", requestEpoch) || !isCurrentProject(project)) return;
    session = data.session;
    if (!session?.session_id) throw uiError("新会话创建失败，请重试");
  } finally {
    if (isAgentSessionCurrent("", requestEpoch)) {
      state.agentSessionResolving = false;
      updateAgentSubtitle();
      updateButtons();
    }
  }
  requestEpoch = bumpAgentSessionEpoch();
  closeAgentSessionHistory();
  removeSessionValue(AGENT_SESSION_STORAGE_KEY);
  removeSessionValue(AGENT_PROJECT_STORAGE_KEY);
  state.agentSessionId = "";
  state.agentRunId = "";
  state.agentDetached = true;
  state.agentMessages = [];
  state.agentBusy = false;
  state.agentTurnActive = false;
  state.agentJobId = "";
  state.agentWorkRunId = "";
  state.watchedJobAgentSessionId = "";
  state.watchedJobAgentSessionEpoch = requestEpoch;
  stopAgentSessionPolling();
  state.agentJobNotices = new Set();
  state.agentProgressNotices = new Set();
  state.agentPlanningNotices = new Set();
  state.agentPlanningNoticeRunId = "";
  state.agentAutoChain = { active: false };
  state.agentTurnRecords = [];
  stopAgentAutoContinue();
  applyAgentSessionState(session, { expectedEpoch: requestEpoch });
  selectAgentDraft("", state.agentSessionId);
  clearWorkspaceForNewAgentSession();
  if (el.agentProgress) el.agentProgress.replaceChildren();
  syncAgentSessionPolling();
  state.agentRunId = "";
  state.agentDetached = true;
  state.agentMessages = Array.isArray(session.messages) ? session.messages : [];
  renderAgentMessages();
  updateAgentSubtitle();
  appendAgentMessages([
    {
      role: "assistant",
      content: uiText("新会话已建立。告诉我你想制作什么，或选择当前项目中的素材继续修改。"),
      local_id: nextAgentLocalId("assistant"),
      local: true,
      pending: false,
      agent_mode: "session_local",
    },
  ]);
  updateButtons();
}

function clearWorkspaceForNewAgentSession() {
  // Starting a conversation is also starting a clean workspace. Existing
  // projects remain in the project library; only the current selection and
  // its live UI state are detached.
  stopWatchingJob();
  state.lastJob = null;
  selectWorkspaceRun("", state.agentSessionId);
  state.runData = null;
  state.plan = null;
  state.selectedShot = 0;
  state.selectedAssetKey = "";
  state.selectedProductionNodeId = "";
  state.currentAssetJob = null;
  state.pendingNodeJobs.clear();
  if (el.runId) el.runId.value = "";
  resetPlanSaveState("idle");
  renderEditor();
  renderJobOutput(null, null);
  renderRuns();
  setStatus(uiText("空闲"));
}

function closeAgentSessionHistory() {
  state.agentSessionHistoryOpen = false;
  state.agentSessionSearchRevision += 1;
  clearTimeout(state.agentSessionSearchTimer);
  el.agentSessionHistory?.classList.add("hidden");
  el.agentHistory?.setAttribute("aria-expanded", "false");
}

async function toggleAgentSessionHistory() {
  if (state.agentSessionHistoryOpen) {
    closeAgentSessionHistory();
    return;
  }
  state.agentSessionHistoryOpen = true;
  el.agentSessionHistory?.classList.remove("hidden");
  el.agentHistory?.setAttribute("aria-expanded", "true");
  if (el.agentSessionHistoryList) el.agentSessionHistoryList.innerHTML = `<div class="subtle">${uiText("正在加载…")}</div>`;
  const data = await apiGet("/api/agent/sessions?view=summary");
  if (!state.agentSessionHistoryOpen) return;
  state.agentSessionHistory = Array.isArray(data.sessions) ? data.sessions : [];
  updateAgentSessionSearch();
}

function updateAgentSessionSearch() {
  const query = el.sessionSearch.value.trim();
  const revision = ++state.agentSessionSearchRevision;
  clearTimeout(state.agentSessionSearchTimer);
  state.agentSessionSearchFeedback = query ? uiText("正在搜索项目名称…") : "";
  renderAgentSessionHistory();
  if (!query) return;
  state.agentSessionSearchTimer = setTimeout(async () => {
    try {
      const matches = await searchProjectTitles(query);
      if (revision !== state.agentSessionSearchRevision) return;
      for (const run of matches) state.agentSessionProjectTitles.set(run.run_id, run.title);
      state.agentSessionSearchFeedback = "";
    } catch {
      if (revision !== state.agentSessionSearchRevision) return;
      state.agentSessionSearchFeedback = uiText("项目名称搜索暂不可用");
    }
    renderAgentSessionHistory();
  }, 300);
}

function formatAgentSessionTime(value) {
  const seconds = Number(value || 0);
  if (!seconds) return uiText("时间未知");
  return new Date(seconds * 1000).toLocaleString(document.documentElement.lang, {
    month: "2-digit", day: "2-digit", hour: "2-digit", minute: "2-digit",
  });
}

function renderAgentSessionHistory() {
  if (!el.agentSessionHistoryList) return;
  if (!state.agentSessionHistory.length) {
    el.agentSessionHistoryList.innerHTML = `<div class="agent-session-history-empty">${uiText("还没有历史会话")}</div>`;
    return;
  }
  const query = el.sessionSearch.value.trim().toLocaleLowerCase();
  const titles = new Map(state.runs.filter((run) => run.title !== run.run_id).map((run) => [run.run_id, run.title]));
  const projectTitle = (runId) => titles.get(runId) || state.agentSessionProjectTitles.get(runId);
  const sessions = state.agentSessionHistory.filter((session) => !query ||
    [session.run_id, projectTitle(session.run_id), session.last_message_preview]
      .some((value) => String(value || "").toLocaleLowerCase().includes(query)));
  const entries = sessions.map((session) => {
    const sessionId = String(session.session_id || "");
    const active = sessionId === state.agentSessionId;
    const title = String(projectTitle(session.run_id) || session.run_id || uiText("未绑定项目"));
    const preview = String(session.last_message_preview || uiText("暂无对话")).replace(/\s+/g, " ");
    const count = Number(session.message_count || 0);
    return `
      <button class="agent-session-history-item${active ? " active" : ""}" type="button" data-agent-session-id="${escapeHtml(sessionId)}">
        <span class="agent-session-history-title">${escapeHtml(title)}${active ? uiText(" · 当前") : ""}</span>
        <span class="agent-session-history-meta">${uiText("{0} · {1} 条消息", escapeHtml(formatAgentSessionTime(session.updated_at)), count)}</span>
        <span class="agent-session-history-preview">${escapeHtml(preview)}</span>
      </button>`;
  }).join("");
  const feedback = query ? state.agentSessionSearchFeedback : "";
  el.agentSessionHistoryList.innerHTML = entries || (!feedback
    ? uiText('<div class="agent-session-history-empty">没有匹配的会话</div>') : "");
  if (feedback) {
    const tip = document.createElement("div");
    tip.className = "agent-session-history-empty";
    tip.setAttribute("role", "status");
    tip.textContent = feedback;
    el.agentSessionHistoryList.append(tip);
  }
  el.agentSessionHistoryList.querySelectorAll("[data-agent-session-id]").forEach((button) => {
    button.addEventListener("click", () => guard(() => switchAgentSession(button.dataset.agentSessionId || "")));
  });
}

async function switchAgentSession(sessionId) {
  const targetId = String(sessionId || "");
  if (!targetId || targetId === state.agentSessionId) {
    closeAgentSessionHistory();
    return;
  }
  if (state.agentSessionResolving) return;
  const project = projectContext();
  if (!(await finishPendingPlanSave(project))) return;
  if (state.agentSessionResolving) return;
  const previousEpoch = state.agentSessionEpoch;
  state.agentSessionResolving = true;
  updateAgentSubtitle(uiText("正在恢复历史会话"));
  updateButtons();
  let session;
  try {
    const data = await apiGet(`/api/agent/sessions/${encodeURIComponent(targetId)}`);
    if (!isAgentSessionCurrent("", previousEpoch) || !isCurrentProject(project)) return;
    session = data.session || data;
    if (session.session_id !== targetId) throw uiError("历史会话未恢复，请重试");
  } finally {
    if (isAgentSessionCurrent("", previousEpoch)) {
      state.agentSessionResolving = false;
      updateAgentSubtitle();
      updateButtons();
    }
  }
  const requestEpoch = bumpAgentSessionEpoch();
  stopAgentSessionPolling();
  stopAgentAutoContinue();
  state.agentBusy = false;
  state.agentJobId = "";
  if (!applyAgentSessionState(session, { expectedEpoch: requestEpoch, expectedSessionId: targetId })) return;
  state.agentDetached = !state.agentRunId;
  selectAgentDraft(state.agentRunId, state.agentSessionId);
  state.agentMessages = Array.isArray(session.messages) ? session.messages : [];
  state.agentJobId = activeAgentSessionJobId(session);
  state.agentJobNotices = new Set();
  state.agentProgressNotices = new Set();
  renderAgentMessages();
  closeAgentSessionHistory();
  syncAgentSessionPolling();
  if (state.agentJobId) await pollAgentSession();
  updateAgentSubtitle();
  updateButtons();
  if (state.agentRunId && state.agentRunId !== state.runId) {
    try {
      await loadRun(state.agentRunId, { preserveAgentSession: true });
    } catch (error) {
      setStatus(() => uiText("会话已恢复，但项目加载失败：{0}", formatCaughtError(error)), true);
    }
  } else if (!state.agentRunId) {
    clearWorkspaceForNewAgentSession();
  }
}

async function syncAgentSessionToRun(runId, { force = false } = {}) {
  const targetRunId = String(runId || "").trim();
  if (!targetRunId) return;
  if (!force && state.agentSessionId && state.agentRunId === targetRunId && !state.agentDetached) return;

  const requestEpoch = bumpAgentSessionEpoch();
  stopAgentSessionPolling();
  stopAgentAutoContinue();
  closeAgentSessionHistory();
  state.agentSessionId = "";
  state.agentRunId = targetRunId;
  state.agentDetached = false;
  state.agentMessages = [];
  state.agentBusy = false;
  state.agentTurnActive = false;
  state.agentJobId = "";
  state.agentWorkRunId = "";
  state.watchedJobAgentSessionId = "";
  state.watchedJobAgentSessionEpoch = requestEpoch;
  state.agentAutoChain = { active: false };
  state.agentTurnRecords = [];
  state.agentJobNotices = new Set();
  state.agentProgressNotices = new Set();
  state.agentSessionResolving = true;
  renderAgentMessages();
  updateAgentSubtitle(uiText("正在切换项目会话"));
  updateButtons();

  try {
    const data = await apiPost("/api/agent/sessions/resolve", { run_id: targetRunId });
    if (requestEpoch !== state.agentSessionEpoch || state.runId !== targetRunId) return;
    const session = data.session || data;
    if (!applyAgentSessionState(session, { expectedEpoch: requestEpoch })) return;
    state.agentRunId = targetRunId;
    state.agentDetached = false;
    selectAgentDraft(targetRunId, state.agentSessionId, { carryDraft: true });
    rememberAgentProject();
    state.agentMessages = Array.isArray(session.messages) ? session.messages : [];
    state.agentJobId = activeAgentSessionJobId(session);
    renderAgentMessages();
    syncAgentSessionPolling();
    if (state.agentJobId) await pollAgentSession();
    updateAgentSubtitle();
  } finally {
    if (requestEpoch === state.agentSessionEpoch) {
      state.agentSessionResolving = false;
      updateButtons();
    }
  }
}

function updateAgentSubtitle(text = "") {
  if (!el.agentSubtitle) return;
  if (text) {
    el.agentSubtitle.textContent = text;
    return;
  }
  // The workspace may still have an older project open while a newly-created
  // agent session is deliberately detached from every run.  Do not leak that
  // workspace title into the session header.
  const projectName = state.agentRunId
    ? (state.agentRunId === state.runId ? (state.plan?.title || state.agentRunId) : state.agentRunId)
    : "";
  const session = state.agentSessionId ? uiText("Agent 已就绪") : uiText("Agent 会话待创建");
  const run = projectName ? ` · ${projectName}` : uiText(" · 未绑定项目");
  const chain = state.agentAutoChain && state.agentAutoChain.active
    ? uiText(" · 自动续跑中")
    : "";
  el.agentSubtitle.textContent = `${session}${run}${chain}`;
  el.agentSubtitle.title = [
    state.agentSessionId ? `session ${state.agentSessionId}` : "",
    state.agentRunId ? `run ${state.agentRunId}` : "",
  ].filter(Boolean).join(" · ");
}

function applyAgentSessionState(session, options = {}) {
  if (!session || typeof session !== "object") return false;
  const expectedEpoch = Number.isFinite(options.expectedEpoch) ? Number(options.expectedEpoch) : null;
  if (expectedEpoch !== null && expectedEpoch !== state.agentSessionEpoch) return false;
  const incomingSessionId = String(session.session_id || "");
  const expectedSessionId = String(options.expectedSessionId || "");
  if (expectedSessionId && incomingSessionId && incomingSessionId !== expectedSessionId) return false;
  if (options.requireCurrent && incomingSessionId && state.agentSessionId && incomingSessionId !== state.agentSessionId) {
    return false;
  }
  state.agentSessionId = incomingSessionId || state.agentSessionId || "";
  if (state.agentSessionId) setSessionValue(AGENT_SESSION_STORAGE_KEY, state.agentSessionId);
  if (!options.preserveRun && Object.prototype.hasOwnProperty.call(session, "run_id")) {
    const sessionRunId = session.run_id || "";
    if (sessionRunId) {
      state.agentRunId = sessionRunId;
      state.agentDetached = false;
    } else if (!state.agentDetached) {
      state.agentRunId = "";
    }
  }
  state.agentAutoChain = session.auto_chain && typeof session.auto_chain === "object"
    ? session.auto_chain
    : { active: false };
  state.agentTurnActive = Boolean(session.active_turn && session.active_turn.active);
  state.agentWorkRunId = String(
    session.active_turn?.run_id || session.auto_chain?.run_id || session.run_id || ""
  );
  state.agentTurnRecords = Array.isArray(session.turn_records) ? session.turn_records : [];
  rememberAgentProject();
  return true;
}

function isAgentSessionExpiredError(error) {
  return String(error?.detail?.code || "") === "agent.session_expired";
}

async function recoverExpiredAgentSession(expiredSessionId, expiredEpoch) {
  if (!isAgentSessionCurrent(expiredSessionId, expiredEpoch)) return;
  if (state.agentSessionRecoveryPromise) return state.agentSessionRecoveryPromise;
  state.agentSessionRecoveryPromise = (async () => {
    const nextEpoch = bumpAgentSessionEpoch();
    stopAgentSessionPolling();
    state.agentSessionId = "";
    state.agentJobId = "";
    state.watchedJobAgentSessionId = "";
    state.watchedJobAgentSessionEpoch = nextEpoch;
    state.agentAutoChain = { active: false };
    const boundRunId = state.agentDetached ? "" : (state.agentRunId || state.runId || "");
    const data = await apiPost(boundRunId ? "/api/agent/sessions/resolve" : "/api/agent/sessions", { run_id: boundRunId });
    const session = data.session || {};
    if (!applyAgentSessionState(session, { expectedEpoch: nextEpoch })) return;
    if (boundRunId) {
      state.agentRunId = boundRunId;
      state.agentDetached = false;
      rememberAgentProject();
    }
    selectAgentDraft(boundRunId, state.agentSessionId, { carryDraft: true });
    updateAgentSubtitle();
    syncAgentSessionPolling();
  })();
  try {
    await state.agentSessionRecoveryPromise;
  } finally {
    state.agentSessionRecoveryPromise = null;
  }
}

async function postAgentDraft(sessionId, draft, payload, files) {
  const assetIntent = (asset) => asset
    ? [agentAssetIdentity(asset), asset.reference_usage, asset.reference_target]
    : null;
  const intent = JSON.stringify([
    sessionId, payload.message, payload.config, payload.shot_count, payload.reply_language,
    assetIntent(payload.selected_asset),
    payload.selected_assets.map(assetIntent),
    payload.reference_images.map(({ reference_usage, reference_target }) => [reference_usage, reference_target]),
  ]);
  const pending = state.agentDraftRequests.get(draft);
  const sameFiles = pending?.files.length === files.length && files.every((file, index) => file === pending.files[index]);
  const submission = pending?.intent === intent && sameFiles
    ? pending
    : {
        intent,
        files,
        id: globalThis.crypto?.randomUUID?.() || `agent-${Date.now()}-${Math.random().toString(16).slice(2)}`,
      };
  state.agentDraftRequests.set(draft, submission);
  const forget = () => {
    if (state.agentDraftRequests.get(draft) === submission) state.agentDraftRequests.delete(draft);
  };

  try {
    const result = await apiPost(
      `/api/agent/sessions/${encodeURIComponent(sessionId)}/messages`,
      { ...payload, client_request_id: submission.id },
      { attempts: 3 },
    );
    forget();
    return result;
  } catch (error) {
    // Gateway or transport errors can arrive after the server has executed the turn.
    if (error.status && (!error.retryable || error.detail?.code)) forget();
    throw error;
  }
}

async function sendAgentMessage(command = "") {
  const draft = state.agentDraft;
  const submittedText = el.agentInput.value;
  const message = String(command || submittedText || "").trim();
  const agentWaiting = Boolean(
    state.agentSessionResolving
    || state.configSaves.has(state.runId)
    || state.agentBusy
    || state.agentTurnActive
    || state.agentJobId
    || (state.agentAutoChain && state.agentAutoChain.active)
  );
  if (!message || agentWaiting) return;
  const requestEpoch = state.agentSessionEpoch;
  let targetSessionId = "";
  let targetEpoch = requestEpoch;
  const assistantLocalId = nextAgentLocalId("assistant");
  const queuedAttachments = [...draft.attachments];
  const queuedImageAttachments = [...draft.images];
  const queuedAssetAttachments = [...draft.assets];
  state.agentBusy = true;
  state.agentWorkRunId = state.agentDetached ? "" : state.agentRunId;
  appendAgentMessages([
    {
      role: "user",
      content: message,
      attachments: queuedAttachments.map((file) => ({ name: file.name, size: file.size, mime_type: file.type })),
      multimodal_assets: [
        ...queuedImageAttachments.map(agentLocalReferencePayload),
        ...queuedAssetAttachments.map(agentAssetPayload),
      ],
      local_id: nextAgentLocalId("user"),
      local: true,
    },
    {
      role: "assistant",
      content: uiText("正在处理你的请求"),
      local_id: assistantLocalId,
      local: true,
      pending: true,
    },
  ]);
  updateButtons();
  try {
    if (state.planDirty && state.plan) {
      replaceAgentMessage(assistantLocalId, {
        content: uiText("我先保存当前策划修改，然后继续处理这条消息。"),
        pending: true,
      });
      if (!(await savePlan({ refreshEditor: false }))) {
        replaceAgentMessage(assistantLocalId, {
          content: uiText("当前策划没有保存成功，所以这条消息还没有继续执行。"),
          pending: false,
        });
        return;
      }
      if (!isAgentSessionCurrent("", requestEpoch)) return;
      replaceAgentMessage(assistantLocalId, {
        content: uiText("修改已保存，正在发送给 agent。"),
        pending: true,
      });
    }
    await ensureAgentSession({ preserveMessages: true, bindCurrentRun: false });
    if (!isAgentSessionCurrent("", requestEpoch)) return;
    if (!state.agentSessionId) throw uiError("Agent 会话未建立，请重试发送");
    targetSessionId = state.agentSessionId;
    targetEpoch = state.agentSessionEpoch;
    const payload = {
      ...basePayload(),
      message,
      reply_language: uiLanguage,
      run_id: state.agentDetached ? "" : (state.agentRunId || ""),
      shot_count: Number(el.shotCount.value || 0),
      selected_asset: state.agentDetached ? null : selectedAssetForAgent(),
      selected_assets: queuedAssetAttachments.map(agentAssetPayload),
      attachments: await Promise.all(queuedAttachments.map(async (file) => ({
        name: file.name,
        type: file.type || "application/octet-stream",
        data_url: await readFileAsDataUrl(file),
      }))),
      reference_images: await Promise.all(queuedImageAttachments.map(async (item) => ({
        name: item.file.name,
        type: item.file.type || "application/octet-stream",
        data_url: await readFileAsDataUrl(item.file),
        reference_usage: item.reference_usage || "auto",
        reference_target: item.reference_target || "",
      }))),
    };
    if (!isAgentSessionCurrent(targetSessionId, targetEpoch)) return;
    // Start polling before awaiting the long-running POST, including when the
    // session already existed and ensureAgentSession returned immediately.
    syncAgentSessionPolling();
    const data = await postAgentDraft(targetSessionId, draft, payload, [
      ...queuedAttachments,
      ...queuedImageAttachments.map((image) => image.file),
    ]);
    if (draft === state.agentDraft) draft.text = el.agentInput.value;
    if (!command && draft.text === submittedText) draft.text = "";
    draft.attachments = draft.attachments.filter((file) => !queuedAttachments.includes(file));
    queuedImageAttachments.forEach((item) => URL.revokeObjectURL(item.preview_url));
    draft.images = draft.images.filter((item) => !queuedImageAttachments.includes(item));
    draft.assets = draft.assets.filter((asset) => !queuedAssetAttachments.includes(asset));
    if (draft === state.agentDraft) {
      el.agentInput.value = draft.text;
      renderAgentAttachments();
      renderAgentAssetPicker();
    }
    if (!isAgentSessionCurrent(targetSessionId, targetEpoch)) return;
    const session = data.session || {};
    if (!applyAgentSessionState(session, {
      expectedSessionId: targetSessionId,
      expectedEpoch: targetEpoch,
      requireCurrent: true,
    })) return;
    syncAgentSessionPolling();
    updateAgentSubtitle();
    if (Array.isArray(session.messages) && session.messages.length) {
      syncAgentMessages(session.messages, { scrollToBottom: true });
    } else {
      replaceAgentMessage(assistantLocalId, {
        content: uiText("这条消息已经处理完成，但后端没有返回新的对话内容。"),
        pending: false,
      });
    }
    let refreshLibrary = (data.message?.actions || []).some((action) => (
      ["create_series", "create_series_episode", "publish_series_assets"].includes(action.tool)
    ));
    if (data.run_id) {
      const switchedRun = Boolean(state.runId && state.runId !== data.run_id);
      selectWorkspaceRun(data.run_id, state.agentSessionId);
      state.agentRunId = data.run_id;
      state.agentDetached = false;
      if (el.runId) el.runId.value = data.run_id;
      if (switchedRun) {
        // A newly bound run must never keep rendering the previously opened
        // project's plan while its own planning job is still in flight.
        state.runData = null;
        state.plan = null;
        state.planDirty = false;
        state.planSaveStatus = "idle";
        renderEditor();
        refreshLibrary = true;
      }
      updateAgentSubtitle();
    }
    if (data.job_id) {
      state.agentJobId = data.job_id;
      watchJob(data.job_id, { sessionId: targetSessionId, epoch: targetEpoch }, data.run_id || state.runId);
      syncAgentSessionPolling();
    } else if (data.run_id) {
      if (isAgentSessionCurrent(targetSessionId, targetEpoch)) await loadRun(data.run_id);
    }
    if (data.runs) {
      state.runs = data.runs;
      renderRuns();
    }
    if (refreshLibrary) {
      loadRuns().catch((error) => console.warn("Project library refresh failed", error));
    }
  } catch (error) {
    if (isAgentSessionCurrent(targetSessionId, targetEpoch)) {
      replaceAgentMessage(assistantLocalId, agentErrorMessage(error));
    }
    throw error;
  } finally {
    if (isAgentSessionCurrent(targetSessionId, targetEpoch)) {
      state.agentBusy = false;
      updateAgentSubtitle();
      syncAgentSessionPolling();
      updateButtons();
    }
  }
}

async function cancelCurrentAgentGeneration() {
  if (!agentWorkBelongsToCurrentProject()) return;
  const activeTurn = Boolean(state.agentBusy || state.agentTurnActive);
  const agentJobId = String(
    state.agentJobId
    || (state.agentAutoChain && state.agentAutoChain.active_job_id)
    || ""
  );
  if (!state.agentSessionId || (!activeTurn && !agentJobId)) return;
  const sessionId = state.agentSessionId;
  const epoch = state.agentSessionEpoch;
  const project = projectContext();
  el.stopAgent.disabled = true;
  const data = await apiPost(`/api/agent/sessions/${encodeURIComponent(sessionId)}/cancel`, { reply_language: uiLanguage });
  if (!isAgentSessionCurrent(sessionId, epoch) || !isCurrentProject(project)) return;
  state.agentBusy = false;
  state.agentTurnActive = false;
  if (isJobForCurrentRun(data.job) && (!state.jobId || state.jobId === data.job.job_id)) {
    state.lastJob = data.job;
    renderJobOutput(state.lastJob, state.runData);
  }
  const session = data.session || {};
  applyAgentSessionState(session, {
    expectedSessionId: sessionId,
    expectedEpoch: epoch,
    requireCurrent: true,
    preserveRun: true,
  });
  if (Array.isArray(session.messages)) syncAgentMessages(session.messages, { scrollToBottom: true });
  syncAgentSessionPolling();
  updateAgentSubtitle();
  updateButtons();
}

function agentWorkBelongsToCurrentProject() {
  return !state.agentWorkRunId || state.agentWorkRunId === state.runId;
}

function agentAssetPayload(asset) {
  return {
    kind: asset.kind || "asset",
    media_type: asset.media_type || "",
    id: asset.id || "",
    name: asset.name || "",
    path: asset.path || asset.file || "",
    url: asset.url || "",
    prompt: asset.prompt || "",
    shot_id: asset.shot_id || "",
    speaker: asset.speaker || "",
    source: asset.source || "project",
    source_url: asset.source_url || "",
    license: asset.license || "",
    reference_usage: asset.reference_usage || "auto",
    reference_target: asset.reference_target || "",
    approved: asset.approved !== false,
  };
}

function agentLocalReferencePayload(item) {
  return {
    kind: "reference_image",
    media_type: "image",
    name: item.file?.name || uiText("参考图"),
    url: item.preview_url || "",
    reference_usage: item.reference_usage || "auto",
    reference_target: item.reference_target || "",
    source: "user_upload",
    approved: true,
  };
}

function addAgentAttachments(fileList) {
  const allowed = new Set(["pdf", "txt", "md", "json", "csv", "srt"]);
  const incoming = Array.from(fileList || []);
  for (const file of incoming) {
    const extension = String(file.name || "").split(".").pop().toLowerCase();
    if (!allowed.has(extension)) {
      setStatus(() => uiText("不支持的文档格式：{0}", file.name), true);
      continue;
    }
    if (file.size > 15 * 1024 * 1024) {
      setStatus(() => uiText("文档超过 15 MB：{0}", file.name), true);
      continue;
    }
    if (state.agentDraft.attachments.length >= 3) {
      setStatus(() => uiText("每条消息最多附加 3 个文档"), true);
      break;
    }
    const duplicate = state.agentDraft.attachments.some((item) => item.name === file.name && item.size === file.size);
    if (!duplicate) state.agentDraft.attachments.push(file);
  }
  if (el.agentFileInput) el.agentFileInput.value = "";
  renderAgentAttachments();
  updateButtons();
}

function addAgentReferenceImages(fileList) {
  const incoming = Array.from(fileList || []);
  for (const file of incoming) {
    if (!["image/jpeg", "image/png", "image/webp"].includes(file.type)) {
      setStatus(() => uiText("不支持的图片格式：{0}", file.name), true);
      continue;
    }
    if (file.size > 20 * 1024 * 1024) {
      setStatus(() => uiText("参考图超过 20 MB：{0}", file.name), true);
      continue;
    }
    if (state.agentDraft.images.length >= 6) {
      setStatus(() => uiText("每条消息最多上传 6 张参考图"), true);
      break;
    }
    const duplicate = state.agentDraft.images.some((item) => item.file.name === file.name && item.file.size === file.size);
    if (!duplicate) {
      state.agentDraft.images.push({
        file,
        preview_url: URL.createObjectURL(file),
        reference_usage: "auto",
        reference_target: "",
      });
    }
  }
  if (el.agentImageInput) el.agentImageInput.value = "";
  renderAgentAttachments();
  updateButtons();
}

function renderAgentAttachments() {
  if (!el.agentAttachmentList) return;
  const documents = state.agentDraft.attachments.map((file, index) => `
    <div class="agent-attachment-chip">
      <span title="${escapeAttr(file.name)}">${escapeHtml(file.name)}</span>
      <button type="button" data-agent-attachment-remove="${index}" title="${uiText("移除文档")}" aria-label="${uiText("移除 {0}", escapeAttr(file.name))}">x</button>
    </div>
  `).join("");
  const assets = state.agentDraft.assets.map((asset, index) => `
    <div class="agent-attachment-chip asset-chip">
      ${agentAssetPreviewHtml(asset)}
      <span title="${escapeAttr(asset.name || asset.id || asset.kind)}">${escapeHtml(asset.name || asset.id || asset.kind)}</span>
      <button type="button" data-agent-asset-remove="${index}" title="${uiText("移除素材")}" aria-label="${uiText("移除 {0}", escapeAttr(asset.name || asset.id || uiText("素材")))}">x</button>
    </div>
  `).join("");
  const images = state.agentDraft.images.map((item, index) => `
    <div class="agent-reference-chip">
      <img src="${escapeAttr(item.preview_url)}" alt="${escapeAttr(item.file.name)}" />
      <div>
        <span title="${escapeAttr(item.file.name)}">${escapeHtml(item.file.name)}</span>
        <select data-agent-image-purpose="${index}" aria-label="${uiText("参考图用途")}">
          ${agentReferencePurposeOptions(item.reference_usage)}
        </select>
        <input data-agent-image-target="${index}" aria-label="${uiText("参考图目标")}" value="${escapeAttr(item.reference_target || "")}" placeholder="${uiText("目标名（可选）")}" />
      </div>
      <button type="button" data-agent-image-remove="${index}" title="${uiText("移除参考图")}">x</button>
    </div>
  `).join("");
  el.agentAttachmentList.innerHTML = documents + images + assets;
  el.agentAttachmentList.querySelectorAll("[data-agent-attachment-remove]").forEach((button) => {
    button.addEventListener("click", () => {
      state.agentDraft.attachments.splice(Number(button.dataset.agentAttachmentRemove), 1);
      renderAgentAttachments();
      updateButtons();
    });
  });
  el.agentAttachmentList.querySelectorAll("[data-agent-asset-remove]").forEach((button) => {
    button.addEventListener("click", () => {
      state.agentDraft.assets.splice(Number(button.dataset.agentAssetRemove), 1);
      renderAgentAttachments();
      renderAgentAssetPicker();
      updateButtons();
    });
  });
  el.agentAttachmentList.querySelectorAll("[data-agent-image-remove]").forEach((button) => {
    button.addEventListener("click", () => {
      const [removed] = state.agentDraft.images.splice(Number(button.dataset.agentImageRemove), 1);
      if (removed?.preview_url) URL.revokeObjectURL(removed.preview_url);
      renderAgentAttachments();
      updateButtons();
    });
  });
  el.agentAttachmentList.querySelectorAll("[data-agent-image-purpose]").forEach((select) => {
    select.addEventListener("change", () => {
      const item = state.agentDraft.images[Number(select.dataset.agentImagePurpose)];
      if (item) item.reference_usage = select.value;
    });
  });
  el.agentAttachmentList.querySelectorAll("[data-agent-image-target]").forEach((input) => {
    input.addEventListener("input", () => {
      const item = state.agentDraft.images[Number(input.dataset.agentImageTarget)];
      if (item) item.reference_target = input.value.trim();
    });
  });
}

function agentReferencePurposeOptions(selected = "auto") {
  const options = [
    ["auto", uiText("让 Agent 判断")], ["subject", uiText("角色 / 主角")], ["scene", uiText("场景")],
    ["style", uiText("全局画风")], ["prop", uiText("道具")], ["shot", uiText("指定分镜")],
  ];
  return options.map(([value, label]) => `<option value="${value}"${value === selected ? " selected" : ""}>${label}</option>`).join("");
}

function agentMultimodalItems() {
  return allAssets(state.runData || {}).filter((item) => mediaUrl(item));
}

function agentAssetIdentity(asset) {
  return `${asset.kind || "asset"}:${asset.id || asset.path || asset.url || asset.name || "unknown"}`;
}

function agentAssetPreviewHtml(asset) {
  const url = mediaUrl(asset);
  if (!url) return `<span class="agent-asset-icon">${asset.media_type === "audio" ? "A" : asset.media_type === "video" ? "V" : "I"}</span>`;
  if (asset.media_type === "image") return `<img src="${escapeAttr(url)}" alt="" loading="lazy" />`;
  if (asset.media_type === "video") return `<video src="${escapeAttr(url)}" muted preload="none"></video>`;
  return `<audio src="${escapeAttr(url)}" preload="none"></audio><span class="agent-asset-icon">A</span>`;
}

function renderAgentAssetPicker() {
  const previousScroll = el.agentAssetPicker.querySelector(".agent-asset-picker-grid")?.scrollTop || 0;
  const items = agentMultimodalItems();
  const selected = new Set(state.agentDraft.assets.map(agentAssetIdentity));
  el.agentAssetPicker.innerHTML = `
    <div class="agent-asset-picker-head">
      <strong>${uiText("选择项目素材")}</strong><span>${uiText("最多 6 个")}</span>
      <button type="button" popovertarget="agentAssetPicker" popovertargetaction="hide">${uiText("关闭")}</button>
    </div>
    ${items.length ? `<div class="agent-asset-picker-grid">
      ${items.map((asset, index) => {
        const active = selected.has(agentAssetIdentity(asset));
        return `<button type="button" class="agent-asset-option ${active ? "selected" : ""}" data-agent-asset-index="${index}" aria-pressed="${active}" title="${escapeAttr(asset.name || asset.id || asset.kind)}">
          ${agentAssetPreviewHtml(asset)}
          <span>${escapeHtml(asset.name || asset.id || asset.kind)}</span>
          <small>${escapeHtml(asset.kind || asset.media_type)}</small>
        </button>`;
      }).join("")}
    </div>` : uiText('<div class="agent-asset-empty">当前项目还没有可选择的图片、视频或音频</div>')}`;
  const grid = el.agentAssetPicker.querySelector(".agent-asset-picker-grid");
  if (grid) grid.scrollTop = previousScroll;
  el.agentAssetPicker.querySelectorAll("[data-agent-asset-index]").forEach((button) => {
    button.addEventListener("click", () => {
      const asset = items[Number(button.dataset.agentAssetIndex)];
      const key = agentAssetIdentity(asset);
      const existing = state.agentDraft.assets.findIndex((item) => agentAssetIdentity(item) === key);
      if (existing >= 0) state.agentDraft.assets.splice(existing, 1);
      else if (state.agentDraft.assets.length < 6) state.agentDraft.assets.push(asset);
      else {
        setStatus(() => uiText("每条消息最多选择 6 个项目素材"), true);
        return;
      }
      button.classList.toggle("selected", existing < 0);
      button.setAttribute("aria-pressed", String(existing < 0));
      renderAgentAttachments();
      updateButtons();
    });
  });
}

function nextAgentLocalId(prefix) {
  state.agentLocalSeq += 1;
  return `${prefix}-${Date.now()}-${state.agentLocalSeq}`;
}

function appendAgentMessages(messages) {
  const wasNearBottom = agentConversationNearBottom();
  const hadMessages = Boolean((state.agentMessages || []).length);
  const now = Date.now() / 1000;
  const stamped = messages.map((message, index) => ({
    created_at: now + index / 1000,
    ...message,
  }));
  state.agentMessages = [...(state.agentMessages || []), ...stamped];
  if (!hadMessages) {
    renderAgentMessages({ scrollToBottom: true });
    return;
  }
  appendAgentMessageNodes(stamped, wasNearBottom);
}

function mergeAgentMessages(remoteMessages) {
  const remote = Array.isArray(remoteMessages) ? remoteMessages : [];
  const local = (state.agentMessages || []).filter((message) =>
    message?.local && ["planning_progress", "job_progress_local", "job_status_local", "session_local", "auto_continue"].includes(message.agent_mode || "")
  );
  const seen = new Set(remote.map(agentMessageKey));
  const merged = [...remote];
  for (const message of local) {
    const key = agentMessageKey(message);
    if (seen.has(key)) continue;
    seen.add(key);
    merged.push(message);
  }
  return merged.sort((left, right) => Number(left.created_at || 0) - Number(right.created_at || 0));
}

function syncAgentMessages(remoteMessages, options = {}) {
  const merged = mergeAgentMessages(remoteMessages);
  const current = state.agentMessages || [];
  if (JSON.stringify(merged) === JSON.stringify(current)) return false;
  const sharedPrefix = merged.length >= current.length && current.every(
    (message, index) => JSON.stringify(message) === JSON.stringify(merged[index]),
  );
  const wasNearBottom = options.scrollToBottom === undefined
    ? agentConversationNearBottom()
    : Boolean(options.scrollToBottom);
  state.agentMessages = merged;
  if (merged.length === current.length && merged.length
    && current.slice(0, -1).every((message, index) => JSON.stringify(message) === JSON.stringify(merged[index]))
    && agentMessageKey(current.at(-1)) === agentMessageKey(merged.at(-1))) {
    const previous = current.at(-1);
    const next = merged.at(-1);
    const node = [...(el.agentMessages?.children || [])].find(
      (item) => item.dataset.agentMessageId === agentMessageKey(next),
    );
    if (node) {
      const notes = node.querySelector(".agent-research-notes");
      const notesOpen = notes?.open;
      const notesScroll = node.querySelector(".agent-research-notes-body")?.scrollTop || 0;
      if (previous.pending && next.pending) {
        if (previous.content !== next.content) {
          node.querySelector(".agent-text").innerHTML = typeof window.renderAgentMarkdown === "function"
            ? window.renderAgentMarkdown(next.content) : escapeHtml(next.content || "");
        }
        node.querySelector(".agent-progress-label").textContent = uiText(next.progress_label || "正在处理你的请求");
        if (JSON.stringify(previous.research_notes) !== JSON.stringify(next.research_notes)) {
          node.querySelector(".agent-research-container").innerHTML = agentResearchNotesHtml(next);
          const updatedNotes = node.querySelector(".agent-research-notes");
          if (updatedNotes && notesOpen !== undefined) updatedNotes.open = notesOpen;
          const body = node.querySelector(".agent-research-notes-body");
          if (body) body.scrollTop = notesScroll;
        }
      } else {
        const holder = document.createElement("div");
        holder.innerHTML = agentMessageHtml(next);
        const replacement = holder.firstElementChild;
        if (replacement) {
          node.replaceWith(replacement);
          bindAgentReferenceCandidates(replacement);
        }
      }
      if (wasNearBottom && el.agentConversation) el.agentConversation.scrollTop = el.agentConversation.scrollHeight;
      return true;
    }
  }
  if (sharedPrefix && merged.length > current.length) {
    appendAgentMessageNodes(merged.slice(current.length), wasNearBottom);
    return true;
  }
  renderAgentMessages({ scrollToBottom: options.scrollToBottom });
  return true;
}

function appendAgentMessageNodes(messages, scrollToBottom) {
  if (!el.agentMessages || !messages.length) return;
  el.agentMessages.insertAdjacentHTML("beforeend", messages.map(agentMessageHtml).join(""));
  bindAgentReferenceCandidates();
  if (scrollToBottom && el.agentConversation) {
    el.agentConversation.scrollTop = el.agentConversation.scrollHeight;
  }
}

function agentMessageKey(message) {
  return message?.id || message?.local_id || `${message?.role || ""}:${message?.created_at || ""}:${message?.content || ""}`;
}

function replaceAgentMessage(localId, patch) {
  state.agentMessages = (state.agentMessages || []).map((message) => {
    if (message.local_id !== localId) return message;
    return {
      ...message,
      ...patch,
    };
  });
  renderAgentMessages();
}

function agentErrorMessage(error) {
  const detail = error?.detail && typeof error.detail === "object" ? error.detail : {};
  const message = localizedErrorText(detail, detail.message || error?.message || String(error));
  return {
    role: "assistant",
    content: uiText("这条消息没有处理成功：{0}", message),
    pending: false,
    error: error?.message || String(error),
    error_detail: detail,
  };
}

function selectedAssetForAgent() {
  const asset = selectedAsset();
  if (!asset) return {};
  return {
    kind: asset.kind || "",
    id: asset.id || "",
    name: asset.name || "",
  };
}

function renderAgentMessages(options = {}) {
  if (!el.agentMessages) return;
  const conversation = el.agentConversation;
  const previousScrollTop = conversation?.scrollTop || 0;
  const wasNearBottom = agentConversationNearBottom();
  const messages = state.agentMessages || [];
  if (!messages.length) {
    el.agentMessages.innerHTML = `
      <div class="agent-empty">
        <strong>${uiText("开始一个创作任务")}</strong>
        <button type="button" data-agent-starter="${escapeAttr(uiText("生成一个三镜头、节奏紧凑的动漫短剧"))}">${uiText("三镜头动漫短剧")}</button>
        <button type="button" data-agent-starter="${escapeAttr(uiText("读取当前项目状态，并继续完成尚未生成的内容"))}">${uiText("继续当前项目")}</button>
      </div>`;
    bindAgentStarters();
    return;
  }
  el.agentMessages.innerHTML = messages.map(agentMessageHtml).join("");
  bindAgentReferenceCandidates();
  if (!conversation) return;
  const scrollToBottom = options.scrollToBottom === undefined
    ? wasNearBottom
    : Boolean(options.scrollToBottom);
  conversation.scrollTop = scrollToBottom ? conversation.scrollHeight : previousScrollTop;
}

function agentConversationNearBottom() {
  const conversation = el.agentConversation;
  if (!conversation) return true;
  return conversation.scrollHeight - conversation.scrollTop - conversation.clientHeight < 72;
}

function bindAgentStarters() {
  el.agentMessages?.querySelectorAll("[data-agent-starter]").forEach((button) => {
    button.addEventListener("click", () => {
      if (!el.agentInput) return;
      el.agentInput.value = button.dataset.agentStarter || "";
      el.agentInput.focus();
    });
  });
}

function visibleAgentMessage(message) {
  if (message.agent_mode === "job_status" && uiLanguage === "en") {
    const job = message.tool_results?.find((result) => result.tool === "background_job")?.metadata;
    if (job?.status) {
      const label = agentStageLabel(job.stage) || "Background job";
      const status = { complete: "completed", failed: "failed", cancelled: "stopped" }[job.status] || job.status;
      const detail = job.status === "failed" && message.error ? formatAgentError(message) : "";
      return [`${label} ${status}.`, job.run_id ? `Project ID: ${job.run_id}` : "", detail]
        .filter(Boolean).join("\n");
    }
  }
  return message.agent_mode === "auto_chain" ? uiText(message.content || "") : message.content || "";
}

function agentMessageHtml(message) {
  if (message?.agent_mode === "job_progress_local") return "";
  const role = message.role === "user" ? "user" : "assistant";
  const eventModes = new Set(["planning_progress", "job_progress_local", "job_status_local", "auto_continue"]);
  const isEvent = role === "assistant" && eventModes.has(message.agent_mode || "");
  const roleLabel = role === "user" ? uiText("你") : isEvent ? uiText("任务") : "Agent";
  const actions = (Array.isArray(message.actions) ? message.actions : []).filter(
    (action) => !agentToolIsSilent(action?.tool || action?.name),
  );
  const actionHtml = actions.length
    ? `<details class="agent-meta"><summary>${uiText("执行记录")}</summary>${actions.map(agentActionHtml).join("")}</details>`
    : "";
  const toolHtml = agentToolResultsHtml(message);
  const traceHtml = agentTraceHtml(message);
  const errorHtml = message.error ? `<div class="agent-error">${escapeHtml(formatAgentError(message))}</div>` : "";
  const pendingHtml = message.pending
    ? `<div class="agent-progress-label" role="status">${escapeHtml(uiText(message.progress_label || "正在处理你的请求"))}</div><div class="agent-typing" aria-label="${uiText("Agent 正在回复")}"><span></span><span></span><span></span></div>`
    : "";
  const attachments = Array.isArray(message.attachments) ? message.attachments : [];
  const attachmentHtml = attachments.length
    ? `<div class="agent-message-attachments">${attachments.map((item) => `<span>${escapeHtml(item.name || "document")}</span>`).join("")}</div>`
    : "";
  const multimodalAssets = Array.isArray(message.multimodal_assets) ? message.multimodal_assets : [];
  const multimodalHtml = multimodalAssets.length
    ? `<div class="agent-message-assets">${multimodalAssets.map(agentMessageAssetHtml).join("")}</div>`
    : "";
  const referenceCandidates = Array.isArray(message.reference_candidates) ? message.reference_candidates : [];
  const candidateHtml = referenceCandidates.length
    ? `<div class="agent-reference-candidates">${referenceCandidates.map((item) => agentReferenceCandidateHtml(message, item)).join("")}</div>`
    : "";
  const markdown = role === "assistant" && typeof window.renderAgentMarkdown === "function";
  const content = visibleAgentMessage(message);
  const classes = ["agent-message", role, isEvent ? "event" : "", message.pending ? "pending" : ""].filter(Boolean).join(" ");
  return `
    <div class="${classes}" data-agent-message-id="${escapeAttr(agentMessageKey(message))}">
      <div class="agent-role">${escapeHtml(roleLabel)}</div>
      <div class="agent-bubble">
        <div class="agent-text${markdown ? " agent-markdown" : ""}">${markdown ? window.renderAgentMarkdown(content) : escapeHtml(content)}</div>
        ${attachmentHtml}
        ${multimodalHtml}
        ${candidateHtml}
        ${pendingHtml}
        <div class="agent-research-container">${agentResearchNotesHtml(message)}</div>
        ${actionHtml}
        ${toolHtml}
        ${traceHtml}
        ${errorHtml}
      </div>
    </div>
  `;
}

function agentResearchNotesHtml(message) {
  const notes = Array.isArray(message.research_notes) ? message.research_notes : [];
  if (!notes.length) return "";
  const render = (text) => typeof window.renderAgentMarkdown === "function"
    ? window.renderAgentMarkdown(text) : escapeHtml(text || "");
  return `<details class="agent-research-notes"${message.pending ? " open" : ""}>
    <summary>${uiText("已查到的资料 · {0} 份{1}", notes.length, message.pending ? uiText("（待汇总）") : "")}</summary>
    <div class="agent-research-notes-body">${notes.map((note, index) => (
      `<article><div class="agent-research-note-label">${uiText("阶段资料 {0}", index + 1)}</div><div class="agent-markdown">${render(note.content)}</div></article>`
    )).join("")}</div>
  </details>`;
}

function agentReferenceCandidateHtml(message, item) {
  const selected = state.agentDraft.assets.some((asset) => asset.path && asset.path === item.path);
  const source = item.source_url
    ? `<a href="${escapeAttr(item.source_url)}" target="_blank" rel="noopener">${uiText("来源{0}", item.license ? ` · ${escapeHtml(item.license)}` : "")}</a>`
    : "";
  return `
    <article class="agent-reference-candidate" data-reference-message="${escapeAttr(message.id || message.local_id || "")}" data-reference-candidate="${escapeAttr(item.id || "")}">
      <a href="${escapeAttr(mediaUrl(item))}" target="_blank" rel="noopener"><img src="${escapeAttr(mediaUrl(item))}" alt="${escapeAttr(item.name || uiText("候选参考图"))}" loading="lazy" /></a>
      <strong>${escapeHtml(item.name || uiText("候选参考图"))}</strong>
      ${source}
      <select data-reference-purpose>${agentReferencePurposeOptions(item.reference_usage || "auto")}</select>
      <input data-reference-target value="${escapeAttr(item.reference_target || "")}" placeholder="${uiText("目标名（可选）")}" />
      <button type="button" data-reference-approve${selected ? " disabled" : ""}>${selected ? uiText("已采用") : uiText("采用这张")}</button>
    </article>`;
}

function bindAgentReferenceCandidates(root = el.agentMessages) {
  root?.querySelectorAll("[data-reference-approve]").forEach((button) => {
    button.addEventListener("click", () => {
      const card = button.closest("[data-reference-candidate]");
      const message = (state.agentMessages || []).find((item) => (item.id || item.local_id || "") === card?.dataset.referenceMessage);
      const candidate = (message?.reference_candidates || []).find((item) => item.id === card?.dataset.referenceCandidate);
      if (!candidate) return;
      const approved = {
        ...candidate,
        approved: true,
        reference_usage: card.querySelector("[data-reference-purpose]")?.value || "auto",
        reference_target: card.querySelector("[data-reference-target]")?.value.trim() || "",
      };
      if (!state.agentDraft.assets.some((item) => item.path === approved.path)) {
        state.agentDraft.assets.push(approved);
      }
      renderAgentAttachments();
      renderAgentMessages();
      setStatus(uiText("候选图已加入下一条 Agent 消息；发送后才会进入策划或重生成。"), false);
    });
  });
}

function agentMessageAssetHtml(item) {
  const label = item.name || item.id || item.kind || uiText("素材");
  const url = mediaUrl(item);
  const content = `${agentAssetPreviewHtml(item)}<span>${escapeHtml(label)}</span>`;
  return url
    ? `<a href="${escapeAttr(url)}" target="_blank" rel="noopener" title="${uiText("打开 {0}", escapeAttr(label))}">${content}</a>`
    : `<div>${content}</div>`;
}

function agentToolResultsHtml(message) {
  const direct = Array.isArray(message.tool_results) ? message.tool_results : [];
  const harness = message.harness && typeof message.harness === "object" ? message.harness : {};
  if (harness.finish_reason === "background_job_submitted" || message.finish_reason === "background_job_submitted") {
    return "";
  }
  const rounds = Array.isArray(harness.tool_rounds) ? harness.tool_rounds : [];
  const fromRounds = rounds.flatMap((round) => Array.isArray(round.tool_results) ? round.tool_results : []);
  const seen = new Set();
  const results = [...direct, ...fromRounds].filter((item) => {
    if (!item || typeof item !== "object") return false;
    if (agentToolIsSilent(item.tool || item.name)) return false;
    const key = [
      item.id || "",
      item.tool || item.name || "",
      item.metadata?.job_id || "",
      item.content || "",
    ].join("||");
    if (seen.has(key)) return false;
    seen.add(key);
    return true;
  });
  if (!results.length) return "";
  return `
    <div class="agent-tool-stack" aria-label="${uiText("Agent 工具调用")}">
      ${results.slice(0, 8).map(agentToolResultHtml).join("")}
    </div>
  `;
}

function agentToolIsSilent(name) {
  return AGENT_SILENT_TOOLS.has(String(name || "").trim().toLowerCase());
}

function agentToolJobDisplay(status, toolFailed = false) {
  if (status === "cancelled") return { tone: "stopped", label: uiText("已停止") };
  if (toolFailed || status === "failed") return { tone: "danger", label: uiText("失败") };
  if (status === "complete") return { tone: "complete", label: uiText("完成") };
  if (status === "running") return { tone: "running", label: uiText("生成中") };
  if (status === "cancelling") return { tone: "running", label: uiText("停止中") };
  return { tone: "running", label: uiText("已提交") };
}

function agentToolResultHtml(result) {
  const name = result.tool || result.name || "tool";
  const jobId = agentToolJobId(result);
  const liveJob = jobId && String(state.lastJob?.job_id || "") === jobId ? state.lastJob : null;
  const jobStatus = liveJob?.status || result.status || (jobId ? "submitted" : "complete");
  const { tone, label } = agentToolJobDisplay(jobStatus, result.ok === false);
  const duration = Number(result.duration_ms || result.metadata?.duration_ms || 0);
  const metadata = result.metadata && typeof result.metadata === "object" ? result.metadata : {};
  const content = uiLanguage === "en" && jobId
    ? (localizedErrorText(metadata.error) || (liveJob?.status === "failed" ? localizedJobError(liveJob) : ""))
    : String(result.content || "").trim();
  const meta = [
    metadata.stage ? agentStageLabel(metadata.stage) : "",
    duration ? formatDurationMs(duration) : "",
  ].filter(Boolean).join(" · ");
  const detail = [
    metadata.job_id ? `job ${metadata.job_id}` : "",
    content ? content.slice(0, 260) : "",
  ].filter(Boolean).join("\n");
  return `
    <details class="agent-tool-card ${tone}"${jobId ? ` data-agent-tool-job-id="${escapeAttr(jobId)}"` : ""}>
      <summary>
        <span class="agent-tool-state" aria-hidden="true"></span>
        <strong>${escapeHtml(agentToolLabel(name))}</strong>
        ${meta ? `<em>${escapeHtml(meta)}</em>` : ""}
        <b data-agent-tool-job-status>${escapeHtml(label)}</b>
      </summary>
      ${detail ? `<div>${escapeHtml(detail)}</div>` : ""}
    </details>`;
}

function agentToolJobId(result) {
  const direct = result?.outcome?.job_id || result?.metadata?.job_id || "";
  if (direct) return String(direct);
  const match = String(result?.content || "").match(/\bjob_id[：:]\s*([A-Za-z0-9_-]+)/i);
  return match ? match[1] : "";
}

function refreshAgentToolJobCards(job) {
  const jobId = String(job?.job_id || "");
  if (!jobId) return;
  document.querySelectorAll(".agent-tool-card[data-agent-tool-job-id]").forEach((card) => {
    if (card.dataset.agentToolJobId !== jobId) return;
    const { tone, label } = agentToolJobDisplay(job.status);
    for (const style of ["danger", "running", "complete", "stopped"]) {
      card.classList.toggle(style, style === tone);
    }
    const labelNode = card.querySelector("[data-agent-tool-job-status]");
    if (labelNode && labelNode.textContent !== label) labelNode.textContent = label;
  });
}

function agentToolLabel(name) {
  const key = String(name || "").toLowerCase();
  const labels = {
    get_status: uiText("读取项目状态"),
    inspect_reference_video: uiText("分析参考视频"),
    generate_plan: uiText("生成策划"),
    create_plan: uiText("生成策划"),
    create_series_episode: uiText("创建下一集"),
    list_series: uiText("查看连续剧"),
    create_series: uiText("登记连续剧"),
    get_series: uiText("查看剧集与共享素材"),
    publish_series_assets: uiText("发布共享素材"),
    list_configs: uiText("查看可用配置"),
    set_project_config: uiText("切换项目配置"),
    inspect_project: uiText("查看项目内容"),
    duplicate_project: uiText("复制项目"),
    replace_asset: uiText("替换素材图片"),
    restore_image_attempt: uiText("恢复图片历史版本"),
    regenerate_intro_beat: uiText("生成片头候选版本"),
    update_intro_beat_version: uiText("选择片头候选版本"),
    generate_full: uiText("生成完整视频"),
    generate_reference_assets: uiText("生成参考素材"),
    generate_clip_videos: uiText("生成镜头视频"),
    compose_final_video: uiText("合成最终视频"),
    patch_plan: uiText("修改策划"),
    rebuild_clip: uiText("重生成镜头视频"),
    preview_shot: uiText("试做镜头"),
    select_final_version: uiText("切换成片版本"),
    cancel_job: uiText("停止后台任务"),
    generate_subject_images: uiText("生成主体图"),
    generate_prop_images: uiText("生成道具图"),
    generate_scene_images: uiText("生成场景图"),
    generate_storyboard_images: uiText("生成分镜图"),
    generate_clips: uiText("生成片段视频"),
    generate_final: uiText("拼接最终视频"),
    rebuild_final: uiText("重建最终视频"),
  };
  return labels[key] || String(name || uiText("Agent 工具")).replaceAll("_", " ");
}

function agentTraceHtml(message) {
  if (!DEBUG_AGENT_TRACE) return "";
  const harness = message.harness && typeof message.harness === "object" ? message.harness : {};
  const transitions = Array.isArray(harness.transitions) ? harness.transitions : [];
  const rounds = Array.isArray(harness.tool_rounds) ? harness.tool_rounds : [];
  const hasTrace = harness.turn_id || message.turn_id || harness.finish_reason || harness.status || transitions.length || rounds.length;
  if (!hasTrace) return "";
  const meta = [
    message.agent_mode ? `mode ${message.agent_mode}` : "",
    harness.status ? `status ${harness.status}` : "",
    harness.finish_reason ? `finish ${harness.finish_reason}` : "",
    harness.duration_ms ? uiText("耗时 {0}", formatDurationMs(harness.duration_ms)) : "",
    rounds.length ? `tool rounds ${rounds.length}` : "",
    transitions.length ? `transitions ${transitions.length}` : "",
  ].filter(Boolean);
  const recentTransitions = transitions.slice(-5).map(agentTransitionHtml).join("");
  const roundRows = rounds.slice(-4).map(agentToolRoundHtml).join("");
  return `
    <details class="agent-meta agent-trace">
      <summary>${uiText("技术详情")}</summary>
      <div class="agent-trace-line">${escapeHtml(meta.join(" · ") || "trace available")}</div>
      ${recentTransitions}
      ${roundRows}
    </details>
  `;
}

function agentTransitionHtml(item) {
  if (!item || typeof item !== "object") return "";
  const parts = [
    item.event || item.type || "",
    item.stage ? agentStageLabel(item.stage) : "",
    item.status || "",
    item.job_id ? `job ${item.job_id}` : "",
  ].filter(Boolean);
  return `<div class="agent-trace-line">${escapeHtml(parts.join(" · "))}</div>`;
}

function agentToolRoundHtml(round) {
  if (!round || typeof round !== "object") return "";
  const requested = Array.isArray(round.requested_tools) ? round.requested_tools : [];
  const names = requested.map((tool) => tool?.name || tool?.tool || "").filter(Boolean);
  const results = Array.isArray(round.tool_results) ? round.tool_results : [];
  const resultText = results.map((result) => `${result?.name || result?.tool || "tool"}:${result?.ok === false ? "failed" : "ok"}`).join(", ");
  return `<div class="agent-trace-line">${escapeHtml(`round ${round.tool_round || ""} · ${names.join(", ") || "no tool request"}${resultText ? ` · ${resultText}` : ""}`)}</div>`;
}

function formatAgentError(message) {
  const detail = message.error_detail && typeof message.error_detail === "object" ? message.error_detail : {};
  const fallback = uiLanguage === "en" && detail.code ? uiText("任务执行失败，请查看调试日志。") : message.error;
  const parts = [localizedErrorText(detail, fallback)];
  if (detail.code) parts.push(`code: ${detail.code}`);
  if (detail.debug_id) parts.push(`debug_id: ${detail.debug_id}`);
  return parts.filter(Boolean).join("\n");
}

function agentActionHtml(action) {
  const parts = [
    action.tool ? uiText("工具：{0}", action.tool) : "",
    action.stage ? uiText("阶段：{0}", agentStageLabel(action.stage)) : "",
    action.run_id ? `run：${action.run_id}` : "",
    action.job_id ? `job：${action.job_id}` : "",
  ].filter(Boolean);
  return `<div class="agent-action">${escapeHtml(parts.join(" / "))}</div>`;
}

function agentStageLabel(stage) {
  return {
    plan: uiText("策划"),
    subjects: uiText("主体图"),
    props: uiText("道具图"),
    scenes: uiText("场景图"),
    storyboards: uiText("分镜图"),
    clips: uiText("片段视频"),
    preview: uiText("试镜"),
    final: uiText("最终拼接"),
    full: uiText("完整生成"),
  }[stage] || stage;
}

function stopWatchingJob() {
  clearInterval(state.pollTimer);
  state.pollTimer = null;
  state.jobId = null;
  state.watchedJobRunId = "";
  state.pollInFlight = null;
  state.jobArtifactRevision = "";
  state.watchedJobAgentSessionId = "";
}

function watchJob(jobId, agentContext = currentAgentWatchContext(), runId = state.runId) {
  if (!jobId || runId !== state.runId || jobId === state.jobId) return;
  if (state.jobId && state.watchedJobRunId === runId) {
    state.followUpJobPending = true;
    return;
  }
  stopWatchingJob();
  state.jobId = jobId;
  state.watchedJobRunId = runId;
  state.lastJob = null;
  state.autoOpenedAssetsForJob = false;
  state.agentProgressNotices = new Set();
  state.watchedJobAgentSessionId = String(agentContext?.sessionId || "");
  state.watchedJobAgentSessionEpoch = Number.isFinite(agentContext?.epoch)
    ? Number(agentContext.epoch)
    : state.agentSessionEpoch;
  const planningRunId = state.agentRunId || state.runId || "";
  if (planningRunId !== state.agentPlanningNoticeRunId) {
    state.agentPlanningNotices = new Set();
    state.agentPlanningNoticeRunId = planningRunId;
  }
  updateButtons();
  pollJob();
  state.pollTimer = setInterval(pollJob, JOB_POLL_INTERVAL_MS);
}

function recoverActiveJob(project = projectContext()) {
  if (!isCurrentProject(project) || !project.runId || state.jobId || state.agentDetached || state.agentSessionResolving) return;
  if (state.jobRecovery?.epoch === project.epoch) return state.jobRecovery.promise;
  const promise = apiGet(`/api/jobs?run_id=${encodeURIComponent(project.runId)}`).then((data) => {
    if (!isCurrentProject(project) || state.jobId) return;
    const jobs = (data.active_jobs || []).filter((job) =>
      job.kind !== "duplicate" && job.run_id === project.runId);
    const active = jobs.find((job) => job.status !== "queued") || jobs[0];
    if (active?.job_id) {
      watchJob(active.job_id, currentAgentWatchContext(), project.runId);
      return;
    }
    const profiling = (data.jobs || []).find((job) => job.run_id === project.runId && job.profile_pending);
    if (profiling) {
      state.lastJob = profiling;
      watchJobProfile(profiling, project);
    }
  }).catch(() => {
    // A job-list outage must not block opening the project.
  }).finally(() => {
    if (state.jobRecovery?.promise !== promise) return;
    state.jobRecovery = null;
    updateButtons();
  });
  state.jobRecovery = { epoch: project.epoch, promise };
  updateButtons();
  return promise;
}

async function showCurrentProjectStatus() {
  const project = projectContext();
  const request = ++state.projectStatusRequest;
  const isCurrent = () => request === state.projectStatusRequest && isCurrentProject(project);
  const show = (message) => {
    if (isCurrent()) renderProjectStatus(message);
  };
  if (!project.runId) {
    show(state.agentTurnActive ? uiText("Agent 正在处理当前对话。") : uiText("请打开一个项目查看生产状态。"));
    return;
  }
  show(uiText("正在读取当前项目状态…"));
  try {
    const data = await apiGet(`/api/jobs?run_id=${encodeURIComponent(project.runId)}`);
    if (!isCurrent()) return;
    const jobs = (data.active_jobs || []).filter((item) => item.run_id === project.runId && item.kind !== "duplicate");
    const active = jobs.find((item) => item.job_id === state.jobId)
      || jobs.find((item) => item.status !== "queued") || jobs[0];
    const job = active || (data.jobs || []).find((item) => item.run_id === project.runId && item.kind !== "duplicate");
    const current = currentRunJob();
    updateProjectJobStatus(current?.job_id === job?.job_id ? current || job : job, state.runData);
    if (active && !state.jobId) watchJob(active.job_id, currentAgentWatchContext(), project.runId);
  } catch (error) {
    show(uiText("状态读取失败：{0}", formatCaughtError(error)));
  }
}

function updateProjectJobStatus(job, data) {
  if (!el.projectStatus.textContent) return;
  const display = jobDisplayInfo(job, workflowInfo(data));
  const summary = [display.title, display.desc].filter(Boolean);
  renderProjectStatus(summary.join(uiLanguage === "en" ? "\n" : "。"));
}

function renderProjectStatus(message) {
  if (el.projectStatus.textContent === message) return;
  el.projectStatus.textContent = message;
  positionWorkspacePopover(el.projectStatus, el.agentStatus, false);
}

async function watchJobProfile(job, project) {
  if (!job.profile_pending || !isCurrentProject(project) || state.profileWatch?.jobId === job.job_id) return;
  const watch = { jobId: job.job_id };
  state.profileWatch = watch;
  const isCurrent = () => state.profileWatch === watch && isCurrentProject(project) && state.lastJob?.job_id === job.job_id;
  try {
    while (isCurrent()) {
      await waitMs(JOB_POLL_INTERVAL_MS);
      if (!isCurrent()) break;
      const profile = await apiGet(`/api/jobs/${encodeURIComponent(job.job_id)}?view=profile`);
      if (!isCurrent()) break;
      if (profile.profile_gantt || profile.profile_gantt_png) {
        const { pending, ...reports } = profile;
        state.runArtifactVersion += 1;
        state.runData = { ...state.runData, ...reports };
        renderVisibleWorkspaceTab("videos");
      }
      if (!profile.pending) break;
    }
  } catch (error) {
    console.warn("Profile refresh failed", error);
  } finally {
    if (state.profileWatch === watch) state.profileWatch = null;
  }
}

async function cancelCurrentJob() {
  if (!state.jobId || state.watchedJobRunId !== state.runId) return;
  const project = projectContext();
  const jobId = state.jobId;
  const agentContext = currentWatchedJobAgentContext({ job_id: jobId });
  const data = await apiPost(`/api/jobs/${encodeURIComponent(jobId)}/cancel`, {});
  if (!isCurrentProject(project) || state.jobId !== jobId) return;
  stopAgentAutoContinue();
  const job = data.job || {};
  state.lastJob = job;
  updateProjectJobStatus(job, state.runData);
  setStatus(uiText("正在停止"));
  if (agentContext && isAgentSessionCurrent(agentContext.sessionId, agentContext.epoch)) {
    appendAgentMessages([
      {
        role: "assistant",
        content: uiText("已提交停止请求。\njob_id：{0}\n当前正在进行的单次 API 请求可能需要等它返回后才会停在下一个边界。", jobId),
        local_id: nextAgentLocalId("assistant"),
        local: true,
        pending: false,
        agent_mode: "job_status_local",
      },
    ]);
  }
  renderJobOutput(job, state.runData);
  if (!state.pollTimer) {
    state.pollTimer = setInterval(pollJob, JOB_POLL_INTERVAL_MS);
  }
}

async function pollJob() {
  if (!state.jobId) return;
  if (state.pollInFlight) return;
  const polledJobId = state.jobId;
  const project = projectContext();
  state.pollInFlight = project;
  try {
    const job = await apiGet(`/api/jobs/${encodeURIComponent(polledJobId)}`);
    if (polledJobId !== state.jobId || !isCurrentProject(project)) return;
    const jobAgentContext = currentWatchedJobAgentContext(job);
    if (isStaleJob(job)) {
      stopWatchingJob();
      if (state.agentJobId === polledJobId) state.agentJobId = "";
      state.lastJob = null;
      let recoveredRun = state.runData;
      if (state.runId) {
        try {
          recoveredRun = await apiGet(`/api/runs/${encodeURIComponent(state.runId)}`);
          if (!isCurrentProject(project)) return;
          state.runData = recoveredRun;
          applyRunPlanState(recoveredRun, { preserveDirty: true });
          renderEditor();
        } catch {
          // Keep the current in-memory view if the run cannot be reloaded.
        }
      }
      renderJobOutput(null, recoveredRun);
      if (jobAgentContext && isAgentSessionCurrent(jobAgentContext.sessionId, jobAgentContext.epoch)) {
        appendAgentMessages([
          {
            role: "assistant",
            content: state.plan
              ? uiText("后台任务状态已失效，通常是服务重启导致的。我已经重新加载当前 run，策划可以继续使用；你可以继续发“下一步”。")
              : uiText("后台任务状态已失效，通常是服务重启导致的。请重新提交任务或选择已有 run 后继续。"),
            local_id: nextAgentLocalId("assistant"),
            local: true,
            pending: false,
          },
        ]);
      }
      setStatus(uiText("空闲"));
      updateButtons();
      return;
    }
    if (!isJobForCurrentRun(job)) return;
    state.lastJob = job;
    // Planning has no run payload to refresh until its first draft lands.
    // Re-render the empty editor explicitly so the canvas mirrors the same
    // live planning state already shown in the Agent progress card.
    if (isPlanningJob(job)) renderEditor();
    syncProductionNodeJobState(job);
    refreshProductionGraphLiveState();
    refreshAgentToolJobCards(job);
    const liveData = await refreshRunDataDuringJob(job);
    if (polledJobId !== state.jobId || !isCurrentProject(project)) return;
    refreshProductionGraphLiveState();
    renderJobOutput(job, liveData || state.runData);
    maybeOpenAssetsForRunningJob(job, liveData || state.runData);
    if (["complete", "failed", "cancelled"].includes(job.status)) {
      stopWatchingJob();
      if (state.agentJobId === job.job_id) state.agentJobId = "";
      if (job.status === "complete" && job.result?.run) {
        let nextRun = job.kind === "asset" && job.result.asset
          ? runWithUpdatedAsset(job.result.run, job.result.asset)
          : mergeDeliveredRunData(liveData || state.runData, job.result.run);
        const differingPlan = Boolean(state.plan && !isPlanningJob(job) && (
          state.planRevision
            ? nextRun.plan_revision !== state.planRevision
            : nextRun.plan && !canReuseEditorPlan(nextRun)
        ));
        if (differingPlan) {
          // A job receipt can describe a plan read before an editor save. Use
          // it for media delivery, then fetch the authoritative plan and graph.
          nextRun = {
            ...nextRun,
            plan: state.runData?.plan || state.plan,
            plan_revision: state.planRevision,
            production_graph: state.runData?.production_graph || nextRun.production_graph,
          };
        }
        const completedNode = [...state.pendingNodeJobs.entries()].find(([, value]) => String(value?.jobId || "") === String(job.job_id || ""));
        if (completedNode) state.pendingNodeJobs.delete(completedNode[0]);
        updateAgentSubtitle();
        if (job.kind === "asset" && job.result.asset) {
          state.selectedAssetKey = assetKey(job.result.asset);
        } else if (!state.selectedAssetKey) {
          selectAssetForStage(job.result.stage || jobStage(job.kind), nextRun);
        }
        applyRunArtifactUpdate(nextRun);
        renderJobOutput(job, nextRun);
        if (job.result.run.partial || differingPlan) {
          // Show the delivered video immediately. Catalog hydration must not
          // hold up completion or erase assets already visible on the canvas.
          loadRun(job.run_id, { preserveEditorFocus: true }).catch((error) => {
            if (isCurrentProject(project)) {
              setStatus(() => uiText("任务已完成。项目详情暂未加载：{0}", formatCaughtError(error)), true);
            }
          }).then(() => watchJobProfile(job, project));
        } else {
          watchJobProfile(job, project);
        }
      }
      if (job.status === "complete") {
        if (!job.result?.run) watchJobProfile(job, project);
        notifyAgentJobFinished(job, state.runData, jobAgentContext);
        if (jobAgentContext) refreshAgentSessionAfterJob(job, 0, jobAgentContext.sessionId, jobAgentContext.epoch);
        if (job.result?.run) loadRuns().catch((error) => console.warn("Project library refresh failed", error));
      }
      if (job.status === "failed") {
        stopAgentAutoContinue();
        setStatus(() => localizedJobError(job) || uiText("任务失败"), true);
        notifyAgentJobFinished(job, liveData || state.runData, jobAgentContext);
        if (jobAgentContext) refreshAgentSessionAfterJob(job, 0, jobAgentContext.sessionId, jobAgentContext.epoch);
      }
      if (job.status === "cancelled") {
        stopAgentAutoContinue();
        setStatus(uiText("任务已停止"));
        notifyAgentJobFinished(job, liveData || state.runData, jobAgentContext);
        if (jobAgentContext) refreshAgentSessionAfterJob(job, 0, jobAgentContext.sessionId, jobAgentContext.epoch);
      }
    }
    updateButtons(["running", "queued", "cancelling"].includes(job.status));
  } catch (error) {
    if (polledJobId === state.jobId && isCurrentProject(project)) {
      setStatus(() => uiText("任务状态暂未刷新：{0}", formatCaughtError(error)), true);
    }
  } finally {
    if (state.pollInFlight === project) state.pollInFlight = null;
    if (isCurrentProject(project) && !state.jobId && state.followUpJobPending) {
      state.followUpJobPending = false;
      recoverActiveJob(project);
    }
  }
}

function isJobForCurrentRun(job) {
  return jobMatchesRun(job, state.runId);
}

function currentRunJob() {
  return jobMatchesRun(state.lastJob, state.runId) ? state.lastJob : null;
}

function jobMatchesRun(job, runId) {
  return Boolean(job && String(job.run_id || "") === String(runId || ""));
}

function stopAgentAutoContinue() {
  clearAgentAutoContinueTimer();
  state.agentAutoContinue = false;
  state.agentAutoContinueLeft = 0;
}

function clearAgentAutoContinueTimer() {
  if (state.agentAutoContinueTimer) {
    clearTimeout(state.agentAutoContinueTimer);
    state.agentAutoContinueTimer = null;
  }
}

function refreshAgentSessionAfterJob(job, attempt = 0, sessionId = state.agentSessionId, epoch = state.agentSessionEpoch) {
  if (!sessionId || !isAgentSessionCurrent(sessionId, epoch)) return;
  const finishedJobId = String(job?.job_id || "");
  setTimeout(async () => {
    if (!isAgentSessionCurrent(sessionId, epoch)) return;
    try {
      const data = await apiGet(`/api/agent/sessions/${encodeURIComponent(sessionId)}`);
      if (!isAgentSessionCurrent(sessionId, epoch)) return;
      const session = data.session || {};
      if (!applyAgentSessionState(session, {
        expectedSessionId: sessionId,
        expectedEpoch: epoch,
        requireCurrent: true,
        preserveRun: Boolean(state.agentRunId && !state.agentDetached),
      })) return;
      syncAgentSessionPolling();
      updateAgentSubtitle();
      if (Array.isArray(session.messages)) {
        syncAgentMessages(session.messages);
      }
      const nextJobId = String(session.last_job_id || "");
      if (nextJobId && nextJobId !== finishedJobId && nextJobId !== state.jobId) {
        const nextJob = await apiGet(`/api/jobs/${encodeURIComponent(nextJobId)}`);
        if (!isAgentSessionCurrent(sessionId, epoch)) return;
        if (["queued", "running", "cancelling"].includes(nextJob.status)) {
          state.agentJobId = nextJobId;
          state.agentWorkRunId = nextJob.run_id || state.agentWorkRunId;
          watchJob(nextJobId, { sessionId, epoch }, nextJob.run_id || "");
          syncAgentSessionPolling();
          return;
        }
      }
      const chain = session.auto_chain && typeof session.auto_chain === "object" ? session.auto_chain : {};
      if (chain.active && attempt < 8) {
        refreshAgentSessionAfterJob(job, attempt + 1, sessionId, epoch);
      }
    } catch (error) {
      if (isAgentSessionExpiredError(error)) {
        recoverExpiredAgentSession(sessionId, epoch).catch(() => {});
      } else if (attempt < 3) {
        refreshAgentSessionAfterJob(job, attempt + 1, sessionId, epoch);
      }
    }
  }, attempt ? 1600 : 1200);
}

function syncAgentSessionPolling() {
  const chainActive = Boolean(state.agentAutoChain && state.agentAutoChain.active);
  const shouldPoll = Boolean(state.agentSessionId && (chainActive || state.agentJobId || state.agentBusy || state.agentTurnActive));
  const interval = state.agentBusy || state.agentTurnActive
    ? AGENT_ACTIVE_TURN_POLL_INTERVAL_MS : AGENT_SESSION_POLL_INTERVAL_MS;
  if (shouldPoll && (!state.agentSessionPollTimer || state.agentSessionPollIntervalMs !== interval)) {
    stopAgentSessionPolling();
    state.agentSessionPollIntervalMs = interval;
    state.agentSessionPollTimer = setInterval(pollAgentSession, interval);
  } else if (!shouldPoll) {
    stopAgentSessionPolling();
  }
}

function stopAgentSessionPolling() {
  if (state.agentSessionPollTimer) {
    clearInterval(state.agentSessionPollTimer);
    state.agentSessionPollTimer = null;
  }
  state.agentSessionPollIntervalMs = 0;
  state.agentSessionPollInFlight = false;
}

async function pollAgentSession() {
  if (!state.agentSessionId || state.agentSessionPollInFlight) return;
  const sessionId = state.agentSessionId;
  const epoch = state.agentSessionEpoch;
  state.agentSessionPollInFlight = true;
  try {
    const data = await apiGet(`/api/agent/sessions/${encodeURIComponent(sessionId)}`);
    if (!isAgentSessionCurrent(sessionId, epoch)) return;
    const session = data.session || {};
    if (!applyAgentSessionState(session, {
      expectedSessionId: sessionId,
      expectedEpoch: epoch,
      requireCurrent: true,
      preserveRun: Boolean(state.agentRunId && !state.agentDetached),
    })) return;
    updateAgentSubtitle();
    if (Array.isArray(session.messages)) {
      syncAgentMessages(session.messages);
    }

    const latestJobId = String(session.last_job_id || "");
    if (latestJobId && latestJobId !== state.jobId) {
      try {
        const latestJob = await apiGet(`/api/jobs/${encodeURIComponent(latestJobId)}`);
        if (!isAgentSessionCurrent(sessionId, epoch)) return;
        if (["queued", "running", "cancelling"].includes(latestJob.status)) {
          state.agentJobId = latestJobId;
          state.agentWorkRunId = latestJob.run_id || state.agentWorkRunId;
          watchJob(latestJobId, { sessionId, epoch }, latestJob.run_id || "");
        } else if (["complete", "failed", "cancelled"].includes(latestJob.status)) {
          // The persisted session intentionally keeps last_job_id for history.
          // It is not evidence that work is still active.  Clear every local
          // wait latch together when that job has reached a terminal state so
          // a failed request cannot leave the send button at “等待中”.
          state.agentJobId = "";
          if (!session.active_turn?.active) {
            state.agentTurnActive = false;
          }
          if (!state.jobId && isJobForCurrentRun(latestJob) && state.runId
              && (state.lastJob?.job_id !== latestJobId || state.lastJob?.status !== latestJob.status)) {
            const project = projectContext();
            state.lastJob = latestJob;
            try {
              const version = state.planVersion;
              const response = await apiGet(`/api/runs/${encodeURIComponent(project.runId)}`);
              if (!isAgentSessionCurrent(sessionId, epoch) || !isCurrentProject(project)) return;
              if (state.lastJob?.job_id !== latestJobId) return;
              const refreshedRun = preserveLocalPlanAcrossRefresh(response, version);
              applyRunArtifactUpdate(refreshedRun);
              renderJobOutput(latestJob, refreshedRun);
            } catch {
              // The terminal job snapshot is still authoritative: rendering
              // it immediately removes the stale running canvas, while the
              // normal project refresh can repopulate artifacts later.
              if (!isAgentSessionCurrent(sessionId, epoch) || !isCurrentProject(project)) return;
              renderEditor({ preserveFocus: true });
              renderJobOutput(latestJob, state.runData);
            }
            watchJobProfile(latestJob, project);
          }
        }
      } catch {
        // If the backend already reports no active turn/chain, a stale or
        // missing historical job must not keep the composer locked forever.
        const chainActive = Boolean(session.auto_chain && session.auto_chain.active);
        const turnActive = Boolean(session.active_turn && session.active_turn.active);
        if (!chainActive && !turnActive) {
          state.agentJobId = "";
          state.agentTurnActive = false;
        }
      }
    }
  } catch (error) {
    if (isAgentSessionExpiredError(error)) {
      await recoverExpiredAgentSession(sessionId, epoch);
    }
    // Keep the existing agent window state on transient network/UI failures.
  } finally {
    state.agentSessionPollInFlight = false;
    syncAgentSessionPolling();
    updateButtons();
  }
}

function notifyAgentJobFinished(job, runData, agentContext = currentWatchedJobAgentContext(job)) {
  if (!job?.job_id) return;
  if (!agentContext || !isAgentSessionCurrent(agentContext.sessionId, agentContext.epoch)) return;
  if (isPlanningJob(job)) return;
  if (state.agentJobNotices.has(job.job_id)) return;
  state.agentJobNotices.add(job.job_id);
  if (state.agentJobId === job.job_id) state.agentJobId = "";
  const stage = jobStage(job.kind);
  const action = stageAction(stage);
  const stopped = job.status === "cancelled";
  const status = stopped ? uiText("已停止") : job.status === "complete" ? uiText("完成") : uiText("失败");
  const runId = job.run_id || runData?.run_id || state.runId || "";
  const latest = latestMeaningfulJobEvent(job);
  const detail = latest?.title ? uiText("\n最近事件：{0}", latest.title) : "";
  const next = stopped
    ? uiText("已经完成的产物会保留。")
    : job.status === "complete"
      ? agentNextSuggestion(stage)
      : uiText("你可以发“状态”让我重新检查，或者修改配置后让我重试。");
  appendAgentMessages([
    {
      role: "assistant",
      content: uiText("{0}{1}。{2}{3}\n{4}", action, status,
        runId ? `\nrun_id: ${runId}` : "", detail, next),
      local_id: nextAgentLocalId("assistant"),
      local: true,
      pending: false,
      agent_mode: "job_status_local",
    },
  ]);
}

function clipText(value, limit) {
  const text = String(value || "").trim();
  if (text.length <= limit) return text;
  return `${text.slice(0, Math.max(0, limit - 3)).trim()}...`;
}

function agentNextSuggestion(stage) {
  if (stage === "plan") return uiText("策划已经出现在中间区域。你可以继续发“生成主体图”或“下一步”。");
  if (stage === "subjects") return uiText("主体图已更新。下一步通常是生成道具图或场景图。");
  if (stage === "props") return uiText("道具图已更新。下一步通常是生成场景图。");
  if (stage === "scenes") return uiText("场景图已更新。下一步通常是生成分镜图。");
  if (stage === "storyboards") return uiText("分镜图已更新。下一步可以生成片段视频。");
  if (stage === "clips") return uiText("片段视频已更新。下一步可以最终拼接。");
  if (stage === "final") return uiText("最终视频已更新，可以在视频区域预览。");
  if (stage === "full") return uiText("完整生成流程已完成，可以查看最终视频和 API 用量。");
  return uiText("你可以继续发“下一步”，我会根据当前 run 状态继续。");
}

function isStaleJob(job) {
  const detail = job?.error_detail && typeof job.error_detail === "object" ? job.error_detail : {};
  return Boolean(job?.stale || detail.code === "job.session_expired");
}

function renderEditor({ preserveFocus = false } = {}) {
  renderAgentSkills();
  renderAgentAssetPicker();
  const planningJobActive = Boolean(
    isPlanningJob(state.lastJob)
    && ["queued", "running", "cancelling"].includes(String(state.lastJob?.status || ""))
    && jobMatchesRun(state.lastJob, state.runId)
  );
  const planningDraft = hasPlanningDraft(planningProgressSnapshot());
  if (planningJobActive || planningDraft) {
    el.emptyState.classList.remove("hidden");
    el.emptyState.classList.add("planning-mode");
    el.editor.classList.add("hidden");
    renderLivePlanningCanvas(state.lastJob);
    setActiveRunLabel(state.runId, planningDraft ? uiText("策划草稿")
      : state.plan ? uiText("策划重新生成中") : uiText("策划生成中"));
    return;
  }
  if (!state.plan) {
    el.emptyState.classList.remove("hidden");
    el.emptyState.classList.add("planning-mode");
    el.editor.classList.add("hidden");
    if (isPlanningJob(state.lastJob)) renderLivePlanningCanvas(state.lastJob);
    else el.emptyState.innerHTML = renderCanvasWelcome();
    const status = isPlanningJob(state.lastJob) && state.lastJob?.status === "failed" ? uiText("策划失败") : uiText("待策划");
    setActiveRunLabel(state.runId, state.runId ? status : uiText("未加载项目"));
    return;
  }
  state.plan.subjects = state.plan.subjects || [];
  state.plan.props = state.plan.props || [];
  state.plan.scenes = state.plan.scenes || [];
  state.plan.shots = state.plan.shots || [];
  state.plan.intro = normalizeIntroPlan(state.plan.intro || {}, state.plan.title || "");
  state.plan.narration_arc = state.plan.narration_arc && typeof state.plan.narration_arc === "object" ? state.plan.narration_arc : {};
  state.plan.perspective_plan = state.plan.perspective_plan && typeof state.plan.perspective_plan === "object" ? state.plan.perspective_plan : {};
  state.plan.dialogue_strategy = state.plan.dialogue_strategy && typeof state.plan.dialogue_strategy === "object" ? state.plan.dialogue_strategy : {};
  el.emptyState.classList.add("hidden");
  el.emptyState.classList.remove("planning-mode");
  el.editor.classList.remove("hidden");
  setActiveRunLabel(state.runId, runDisplayName(state.runData, state.plan.title || uiText("未命名")));
  const active = document.activeElement;
  const focusedPanel = preserveFocus && active?.matches("input, select, textarea, [contenteditable]") && el.editor.contains(active)
    ? active.closest(".tab-panel") : null;
  for (const [name, panel] of Object.entries(el.panels)) {
    if (panel === focusedPanel) state.deferredViews.add(name);
    else renderVisibleWorkspaceTab(name);
  }
  setTab(state.activeTab);
}

function renderVisibleWorkspaceTab(name) {
  if (name === state.activeTab) renderWorkspaceTab(name);
  else state.deferredViews.add(name);
}

function renderWorkspaceTab(name) {
  state.deferredViews.delete(name);
  if (name === "overview") renderOverview();
  else if (name === "subjects") renderSubjects();
  else if (name === "props") renderProps();
  else if (name === "scenes") renderScenes();
  else if (name === "shots") renderShots();
  else if (name === "workflow") renderProductionGraph();
  else if (name === "assets") renderAssets();
  else if (name === "videos") renderVideoWorkspace(state.runData);
  syncProductionStartControls();
}

function displayIntroNarration(intro) {
  return (uiLanguage === "en" && (intro.narration_en || intro.plan?.narration_en))
    || intro.narration || intro.plan?.narration || "";
}

function displayIntroBeatText(beat, field) {
  const alternate = beat[`${field}_en`];
  return (uiLanguage === "en" && alternate) || beat[field] || alternate || "";
}

function renderOverview() {
  rememberDisclosureState(el.panels.overview);
  const plan = state.plan;
  ensureIntroPlan();
  const shots = Array.isArray(plan.shots) ? plan.shots : [];
  const assets = state.runData?.assets || {};
  // The project hero represents the cover, not the most recently available image.
  const cover = (assets.cover || [])[0] || state.runData?.intro?.cover_image || null;
  const info = workflowInfo(state.runData || {});
  const graphSummary = state.runData?.production_graph?.summary || {};
  const duration = shots.reduce((total, shot) => total + (Number(shot.duration_seconds) || 0), 0);
  const blocked = Array.isArray(graphSummary.blocking_node_ids) ? graphSummary.blocking_node_ids.length : 0;
  const healthState = info.finalVideo ? "good" : blocked ? "warn" : "";
  const styleLabel = plan.art_style?.base_style || plan.art_style?.visual_description || uiText("待确定视觉风格");
  el.panels.overview.innerHTML = `
    <div class="project-overview">
      <section class="project-hero">
        <div class="project-hero-media">
          ${cover ? `<img src="${escapeAttr(mediaUrl(cover))}" alt="${escapeAttr(plan.title || uiText("项目封面"))}" loading="eager" decoding="async" fetchpriority="high">` : `<div class="project-hero-placeholder">${uiText("封面图尚未生成")}</div>`}
        </div>
        <div class="project-hero-copy">
          <div class="project-eyebrow">${info.finalVideo ? "Finished production" : "Production in progress"}</div>
          <h2>${escapeHtml(plan.title || uiText("未命名短剧"))}</h2>
          <p class="project-summary">${escapeHtml(plan.summary || plan.request || uiText("策划完成后会在这里展示故事梗概"))}</p>
          <div class="project-tags">
            <span class="project-tag">${escapeHtml(styleLabel)}</span>
            <span class="project-tag">${escapeHtml(plan.art_style?.aspect_ratio || uiText("画幅未设置"))}</span>
            <span class="project-tag">${uiText("{0} 字幕", escapeHtml(plan.subtitle_language || "zh"))}</span>
          </div>
        </div>
      </section>

      <section class="production-health" aria-label="${uiText("生产状态")}">
        <div class="health-metric"><span>${uiText("分镜")}</span><strong>${shots.length}</strong></div>
        <div class="health-metric"><span>${uiText("预计时长")}</span><strong>${duration ? `${Math.round(duration)}s` : "--"}</strong></div>
        <div class="health-metric"><span>${uiText("分镜图")}</span><strong>${info.storyboardCount || 0}/${info.expectedShots || shots.length || 0}</strong></div>
        <div class="health-metric"><span>${uiText("视频片段")}</span><strong>${info.clipCount || 0}/${info.expectedShots || shots.length || 0}</strong></div>
        <div class="health-metric ${healthState}"><span>${uiText("生产健康度")}</span><strong>${info.finalVideo ? uiText("成片就绪") : blocked ? uiText("{0} 项待处理", blocked) : uiText("制作中")}</strong></div>
      </section>

      ${renderPlanReviewWorkspace(plan)}

      <div class="overview-section-head">
        <div><h3>${uiText("项目检查器")}</h3><p>${uiText("故事、片头、视角和视觉风格的完整可编辑参数")}</p></div>
      </div>
      <details class="project-inspector" data-disclosure-key="project-inspector">
        <summary>${uiText("展开高级策划字段")}</summary>
        <div class="form-grid">
          ${field(uiText("标题"), "title", plan.title || "")}
          ${field(uiText("原始请求"), "original_request", plan.original_request || plan.request || "", "", "readonly")}
          ${field(uiText("策划输入"), "request", plan.request || "")}
          ${field(uiText("字幕语言"), "subtitle_language", plan.subtitle_language || "zh")}
          ${field(uiText("语音语言"), "voiceover_language", plan.voiceover_language || plan.subtitle_language || "zh")}
          ${area(uiText("故事梗概"), "summary", plan.summary || "", "span-2", 7)}
          ${field(uiText("封面标题"), "intro_cover_title", plan.intro.cover_title || "")}
          ${field(uiText("最后落到封面"), "intro_ending_on_cover", String(plan.intro.ending_on_cover !== false))}
          ${area(uiText("开场钩子"), "intro_hook", plan.intro.hook || "", "span-2", 3)}
          ${area(uiText("开场旁白"), uiLanguage === "en" && (plan.voiceover_language === "en" || plan.intro.narration_en) ? "intro_narration_en" : "intro_narration", displayIntroNarration(plan.intro), "span-2", 3)}
          ${introBeatsEditor(
            plan.intro.beats_edited || plan.intro.beats?.length ? plan.intro.beats : (state.runData?.intro?.beats || []),
            plan.shots || [],
            state.runData?.intro?.generated_beats || [],
            state.runData?.assets?.storyboards || [],
            state.runData?.intro?.beat_versions || {},
          )}
          ${structuredObjectEditor(uiText("旁白起承转合"), "narration_arc", plan.narration_arc, ["setup", "rise", "turn", "payoff", "core_goal", "core_obstacle", "core_stakes"])}
          ${structuredObjectEditor(uiText("视角策略"), "perspective_plan", plan.perspective_plan, ["mode", "narration_person", "narrator_identity", "pronoun_policy", "switch_policy"])}
          ${structuredObjectEditor(uiText("对白推进策略"), "dialogue_strategy", plan.dialogue_strategy, ["mode", "source"])}
          ${area(uiText("剧本亮点"), "highlights", (plan.highlights || []).join("\n"), "span-2", 5)}
          ${area(uiText("全局参考图（每行一个路径）"), "reference_images", (plan.reference_images || []).join("\n"), "span-2", 3)}
          ${field(uiText("基础风格"), "art_base_style", plan.art_style?.base_style || "")}
          ${field(uiText("画面比例"), "art_aspect_ratio", plan.art_style?.aspect_ratio || "")}
          ${area(uiText("风格描述"), "art_visual_description", plan.art_style?.visual_description || "", "span-2", 5)}
          ${area(uiText("统一图片 Prompt"), "art_prompt_prefix", plan.art_style?.prompt_prefix || "", "span-2", 5)}
          ${area(uiText("负面词"), "art_negative_prompt", plan.art_style?.negative_prompt || "", "span-2", 4)}
        </div>
      </details>
    </div>
  `;
  bindOverview();
  restoreDisclosureState(el.panels.overview);
}

function bindOverview() {
  el.panels.overview.querySelectorAll("[data-review-shot]").forEach((button) => {
    button.addEventListener("click", () => {
      const index = Number(button.dataset.reviewShot);
      if (!Number.isInteger(index)) return;
      state.selectedShot = index;
      setTab("shots");
      renderShots();
    });
  });
  el.panels.overview.querySelectorAll("[data-review-tab]").forEach((button) => {
    button.addEventListener("click", () => setTab(button.dataset.reviewTab));
  });
  bindValue("title", (v) => (state.plan.title = v));
  bindValue("request", (v) => (state.plan.request = v));
  bindValue("summary", (v) => (state.plan.summary = v));
  bindValue("subtitle_language", (v) => (state.plan.subtitle_language = v.trim() || "zh"));
  bindValue("voiceover_language", (v) => (state.plan.voiceover_language = v.trim() || state.plan.subtitle_language || "zh"));
  ensureIntroPlan();
  bindValue("intro_cover_title", (v) => (state.plan.intro.cover_title = v));
  bindValue("intro_hook", (v) => (state.plan.intro.hook = v));
  bindValue("intro_narration", (v) => (state.plan.intro.narration = v));
  bindValue("intro_narration_en", (v) => (state.plan.intro.narration_en = v));
  el.editor.querySelectorAll("[data-intro-beat-field]").forEach((input) => {
    input.addEventListener("input", () => {
      const index = Number(input.dataset.introBeatIndex);
      const key = input.dataset.introBeatField;
      materializeIntroBeats();
      const beat = state.plan.intro.beats?.[index];
      if (!beat || !key) return;
      beat[key] = key === "duration_seconds" ? Number(input.value || 0) : input.value;
      markPlanDirty();
      if (key === "anchor_shot_id") renderOverview();
    });
  });
  el.editor.querySelectorAll("[data-remove-intro-beat]").forEach((button) => {
    button.addEventListener("click", () => {
      const index = Number(button.dataset.removeIntroBeat);
      if (!Number.isInteger(index)) return;
      materializeIntroBeats();
      state.plan.intro.beats.splice(index, 1);
      markPlanDirty();
      renderOverview();
    });
  });
  el.editor.querySelector("[data-add-intro-beat]")?.addEventListener("click", () => {
    materializeIntroBeats();
    const id = Array.from(crypto.getRandomValues(new Uint8Array(12)), (byte) =>
      byte.toString(16).padStart(2, "0")).join("");
    state.plan.intro.beats.push({
      id: `intro_beat_${id}`,
      visual: "",
      visual_en: "",
      action: "",
      action_en: "",
      sound: "",
      sound_en: "",
      image_prompt: "",
      anchor_shot_id: state.plan.shots?.[0]?.id || "",
      duration_seconds: 3,
      transition: "fadefast",
    });
    markPlanDirty();
    renderOverview();
  });
  el.editor.querySelectorAll("[data-regenerate-intro-beat]").forEach((button) => {
    button.addEventListener("click", async () => {
      if (!state.runId) return;
      const project = projectContext();
      const agentContext = currentAgentWatchContext();
      const beatId = button.dataset.regenerateIntroBeat;
      const target = button.dataset.introBeatTarget || "keyframe";
      const versionId = button.dataset.introBeatVersion || "";
      try {
        await submitProjectGeneration(project, async () => {
          if (!(await finishPendingPlanSave(project))) return;
          const data = await postProjectJob(
            `/api/runs/${encodeURIComponent(project.runId)}/intro-beats/regenerate`,
            { ...productionJobPayload(), beat_id: beatId, target, version_id: versionId },
          );
          if (isCurrentProject(project)) watchJob(data.job_id, agentContext, project.runId);
        });
      } catch (error) {
        if (isCurrentProject(project)) setStatus(() => uiText("片头节拍重生成 · {0}", formatCaughtError(error)), true, error.submissionId);
      }
    });
  });
  el.editor.querySelectorAll("[data-intro-version-action]").forEach((button) => {
    button.addEventListener("click", async () => {
      if (!state.runId) return;
      const project = projectContext();
      const action = button.dataset.introVersionAction;
      const shouldRebuild = action === "accept_rebuild";
      const versionAction = shouldRebuild ? "accept" : action;
      const agentContext = currentAgentWatchContext();
      const runPath = `/api/runs/${encodeURIComponent(project.runId)}`;
      try {
        await submitProjectGeneration(project, async () => {
          if (!(await finishPendingPlanSave(project))) return;
          await apiPost(`${runPath}/intro-beats/versions`, {
            ...basePayload(),
            beat_id: button.dataset.introBeatId || "",
            version_id: button.dataset.introVersionId || "",
            action: versionAction,
          });
          if (!isCurrentProject(project)) return;
          if (shouldRebuild) {
            if (!(await finishPendingPlanSave(project))) return;
            state.currentAssetJob = null;
            const data = await postProjectJob(`${runPath}/final/rebuild`, { ...productionJobPayload(), assemble_only: true });
            if (isCurrentProject(project)) watchJob(data.job_id, agentContext, project.runId);
          } else {
            await loadRun(project.runId);
          }
        });
      } catch (error) {
        if (isCurrentProject(project)) setStatus(() => uiText("片头候选操作 · {0}", formatCaughtError(error)), true, error.submissionId);
      }
    });
  });
  bindValue("intro_ending_on_cover", (v) => (state.plan.intro.ending_on_cover = !["false", "0", "no", "否"].includes(v.trim().toLowerCase())));
  bindStructuredEditors(el.panels.overview, state.plan);
  bindValue("highlights", (v) => (state.plan.highlights = lines(v)));
  bindValue("reference_images", (v) => (state.plan.reference_images = lines(v)));
  ensureArtStyle();
  bindValue("art_base_style", (v) => (state.plan.art_style.base_style = v));
  bindValue("art_aspect_ratio", (v) => (state.plan.art_style.aspect_ratio = v));
  bindValue("art_visual_description", (v) => (state.plan.art_style.visual_description = v));
  bindValue("art_prompt_prefix", (v) => (state.plan.art_style.prompt_prefix = v));
  bindValue("art_negative_prompt", (v) => (state.plan.art_style.negative_prompt = v));
  syncProductionStartControls();
}

function introBeatsEditor(beats, shots, generatedBeats, storyboards, beatVersions) {
  const rows = Array.isArray(beats) ? beats : [];
  const shotRows = Array.isArray(shots) ? shots : [];
  const english = uiLanguage === "en" && state.plan?.voiceover_language === "en";
  const textFields = [
    ["visual", "画面", "英文画面", "中文画面"],
    ["action", "动作与结果", "英文动作", "中文动作"],
    ["sound", "现场声", "英文现场声", "中文现场声"],
  ];
  const storyboardById = new Map(
    (Array.isArray(storyboards) ? storyboards : []).map((item) => [String(item?.id || ""), item]),
  );
  const generated = new Map(
    (Array.isArray(generatedBeats) ? generatedBeats : []).map((item) => [String(item?.id || ""), item]),
  );
  return `
    <section class="intro-beats-editor span-2">
      <header>
        <div><strong>${uiText("动态片头节拍")}</strong><span>${uiText("每个节拍只描述一个画面动作")}</span></div>
        <button type="button" class="secondary" data-add-intro-beat>${uiText("添加节拍")}</button>
      </header>
      <div class="intro-beat-list">
        ${rows.map((beat, index) => {
          const rendered = generated.get(String(beat.id || "")) || {};
          const preview = rendered.keyframe_record;
          const hasKeyframe = Boolean(mediaUrl(preview));
          const currentVideo = rendered.video_record;
          const versions = Array.isArray(beatVersions?.[beat.id]) ? beatVersions[beat.id] : [];
          return `
          <article class="intro-beat-editor">
            <div class="intro-beat-editor-head">
              <div><strong>Beat ${index + 1}</strong><span>${escapeHtml(beat.id || "")} · ${Number(beat.duration_seconds || 3).toFixed(1)}s</span></div>
              <div class="intro-beat-actions">
                <button type="button" class="secondary" data-production-start data-regenerate-intro-beat="${escapeAttr(beat.id || "")}" data-intro-beat-target="keyframe">${uiText("重生成首帧")}</button>
                <button type="button" class="secondary" data-production-start data-regenerate-intro-beat="${escapeAttr(beat.id || "")}" data-intro-beat-target="video"${hasKeyframe ? "" : uiText(' data-production-missing-input disabled title="先生成首帧，再从首帧候选生成片段，或采用该首帧"')}>${hasKeyframe ? uiText("重生成片段") : uiText("缺少当前首帧")}</button>
                <button type="button" class="icon-button" data-remove-intro-beat="${index}" title="${uiText("删除这个节拍")}" aria-label="${uiText("删除这个节拍")}">×</button>
              </div>
            </div>
            <div class="intro-beat-summary">
              ${currentVideo
                ? `<video src="${escapeAttr(mediaUrl(currentVideo))}" controls preload="metadata"></video>`
                : preview
                  ? `<a href="${escapeAttr(mediaUrl(preview))}" target="_blank"><img src="${escapeAttr(mediaUrl(preview))}" alt="${uiText("Beat {0} 当前首帧", index + 1)}"></a>`
                  : `<div class="intro-beat-current-empty">${uiText("尚未生成")}</div>`}
              <div>
                <span class="intro-current-badge">${uiText("当前使用")}</span>
                <strong>${escapeHtml(displayIntroBeatText(beat, "visual") || uiText("尚未填写画面"))}</strong>
                <p>${escapeHtml(displayIntroBeatText(beat, "action") || uiText("尚未填写动作"))}</p>
                ${displayIntroBeatText(beat, "sound") ? `<small>${uiText("声音 · {0}", escapeHtml(displayIntroBeatText(beat, "sound")))}</small>` : ""}
              </div>
            </div>
            <details class="intro-beat-fields" data-disclosure-key="intro-fields:${escapeAttr(beat.id || index)}">
              <summary>${uiText("编辑细节")}</summary>
              <div class="intro-beat-editor-grid">
                ${textFields.map(([field, label]) => {
                  const key = english ? `${field}_en` : field;
                  return introBeatInput(uiText(label), index, key, beat[key] || "", true);
                }).join("")}
                ${introBeatAnchorSelect(
                  index,
                  beat.anchor_shot_id || "",
                  shotRows,
                  storyboardById.get(String(beat.anchor_shot_id || "")),
                )}
                ${introBeatInput(uiText("时长（秒）"), index, "duration_seconds", beat.duration_seconds || 3, false, "number")}
                ${introBeatInput(uiText("转场"), index, "transition", beat.transition || "fadefast")}
                <details class="intro-beat-localization" data-disclosure-key="intro-localization:${escapeAttr(beat.id || index)}">
                  <summary>${uiText(english ? "中文与生图补充" : "英文与生图补充")}</summary>
                  ${textFields.map(([field, , englishLabel, chineseLabel]) => {
                    const key = english ? field : `${field}_en`;
                    return introBeatInput(uiText(english ? chineseLabel : englishLabel), index, key, beat[key] || "", true);
                  }).join("")}
                  ${introBeatInput(uiText("图片补充 Prompt"), index, "image_prompt", beat.image_prompt || "", true)}
                </details>
              </div>
            </details>
            ${introBeatVersions(beat.id || "", versions, { keyframe: preview, video: currentVideo })}
          </article>
        `}).join("") || `<div class="intro-beat-empty">${state.plan.intro.beats_edited ? uiText("片头只保留封面段") : uiText("尚未策划动态片头节拍")}</div>`}
      </div>
    </section>
  `;
}

function introBeatVersions(beatId, versions, current) {
  if (!versions.length) return "";
  return `
    <section class="intro-beat-versions">
      <div class="intro-beat-version-title"><strong>${uiText("候选版本")}</strong><span>${uiText("预览满意后再采用，不影响当前正式片头")}</span></div>
      <div class="intro-beat-version-list">
        ${versions.map((version) => {
          const keyframe = version.keyframe_record;
          const video = version.video_record;
          const versionId = String(version.version_id || "");
          const isCurrent = Boolean(version.is_current);
          return `
            <article class="intro-beat-version">
              <div class="intro-beat-compare">
                ${introBeatComparisonMedia(uiText("当前"), current?.video || current?.keyframe, Boolean(current?.video))}
                ${introBeatComparisonMedia(uiText("候选"), video || keyframe, Boolean(video))}
              </div>
              <div class="intro-beat-version-meta">
                <strong>${escapeHtml(versionId)}</strong>
                <span>${isCurrent ? uiText("已采用版本") : video ? uiText("视频候选") : uiText("首帧候选")}</span>
              </div>
              <div class="intro-beat-version-actions">
                ${keyframe && !video ? `
                  <button type="button" class="secondary" data-production-start data-regenerate-intro-beat="${escapeAttr(beatId)}" data-intro-beat-target="video" data-intro-beat-version="${escapeAttr(versionId)}">${uiText("生成片段")}</button>
                ` : ""}
                ${isCurrent ? `<span class="intro-version-current-label">${uiText("当前使用中")}</span>` : `
                  <button type="button" class="primary" data-production-start data-intro-version-action="accept" data-intro-beat-id="${escapeAttr(beatId)}" data-intro-version-id="${escapeAttr(versionId)}">${uiText("采用")}</button>
                  <button type="button" class="primary" data-production-start data-intro-version-action="accept_rebuild" data-intro-beat-id="${escapeAttr(beatId)}" data-intro-version-id="${escapeAttr(versionId)}">${uiText("采用并重建")}</button>
                `}
                <button type="button" class="icon-button" data-production-start data-intro-version-action="delete" data-intro-beat-id="${escapeAttr(beatId)}" data-intro-version-id="${escapeAttr(versionId)}" title="${uiText("删除候选")}" aria-label="${uiText("删除候选")}">×</button>
              </div>
            </article>
          `;
        }).join("")}
      </div>
    </section>
  `;
}

function introBeatComparisonMedia(label, record, isVideo) {
  return `
    <div class="intro-beat-compare-item">
      <span>${escapeHtml(label)}</span>
      ${record
        ? isVideo
          ? `<video src="${escapeAttr(mediaUrl(record))}" controls preload="metadata"></video>`
          : `<img src="${escapeAttr(mediaUrl(record))}" alt="${uiText("{0}片头首帧", escapeAttr(label))}" loading="lazy" decoding="async">`
        : `<div class="intro-beat-compare-empty">${uiText("无素材")}</div>`}
    </div>
  `;
}

function introBeatAnchorSelect(index, value, shots, storyboard) {
  return `
    <div class="intro-beat-anchor">
      <label>
        ${uiText("参考分镜")}
        <select data-intro-beat-index="${index}" data-intro-beat-field="anchor_shot_id">
          <option value="">${uiText("不绑定分镜")}</option>
          ${shots.map((shot) => `
            <option value="${escapeAttr(shot.id || "")}" ${shot.id === value ? "selected" : ""}>
              ${escapeHtml(`${shot.id || ""} · ${shot.title || shot.description || uiText("未命名分镜")}`)}
            </option>
          `).join("")}
        </select>
      </label>
      ${storyboard ? `
        <a href="${escapeAttr(mediaUrl(storyboard))}" target="_blank" title="${uiText("打开参考分镜")}">
          <img src="${escapeAttr(mediaUrl(storyboard))}" alt="${uiText("参考分镜 {0}", escapeAttr(value))}" loading="lazy" decoding="async">
        </a>
      ` : `<span class="intro-beat-anchor-empty">${uiText("参考分镜尚无图片")}</span>`}
    </div>
  `;
}

function introBeatInput(label, index, key, value, multiline = false, type = "text") {
  const attrs = `data-intro-beat-index="${index}" data-intro-beat-field="${escapeAttr(key)}"`;
  return multiline
    ? `<label>${escapeHtml(label)}<textarea rows="2" ${attrs}>${escapeHtml(value)}</textarea></label>`
    : `<label>${escapeHtml(label)}<input type="${type}" value="${escapeAttr(value)}" ${attrs}></label>`;
}

function renderPlanReviewWorkspace(plan) {
  const shots = Array.isArray(plan.shots) ? plan.shots : [];
  const intro = normalizeIntroPlan(plan.intro || {}, plan.title || "");
  const assetGroups = [
    [uiText("角色"), "subjects", plan.subjects || [], state.runData?.assets?.subjects || []],
    [uiText("场景"), "scenes", plan.scenes || [], state.runData?.assets?.scenes || []],
    [uiText("道具"), "props", plan.props || [], state.runData?.assets?.props || []],
  ];
  return `
    <section class="plan-review-workspace">
      <header class="plan-review-header">
        <div><span>Story plan</span><h3>${uiText("策划审阅")}</h3><p>${uiText("先看故事是否清楚，再进入资产和生成参数")}</p></div>
        <nav>
          <button type="button" data-review-tab="subjects">${uiText("角色 {0}", plan.subjects?.length || 0)}</button>
          <button type="button" data-review-tab="scenes">${uiText("场景 {0}", plan.scenes?.length || 0)}</button>
          <button type="button" data-review-tab="props">${uiText("道具 {0}", plan.props?.length || 0)}</button>
          <button type="button" data-review-tab="shots">${uiText("分镜 {0}", shots.length)}</button>
        </nav>
      </header>
      <article class="plan-intro-card">
        <div class="plan-intro-index">INTRO</div>
        <div><span>${uiText("封面标题")}</span><h4>${escapeHtml(intro.cover_title || plan.title || uiText("待定标题"))}</h4></div>
        <div><span>${uiText("开场钩子")}</span><p>${escapeHtml(intro.hook || uiText("待补充片头钩子"))}</p></div>
        <div class="plan-intro-narration"><span>${uiText("片头旁白")}</span><p>${escapeHtml(displayIntroNarration(intro) || uiText("待补充片头旁白"))}</p></div>
      </article>
      <div class="plan-review-section-head"><div><span>Assets</span><h4>${uiText("主要资产")}</h4></div></div>
      <div class="plan-asset-groups">
        ${assetGroups.map(([label, tab, records, media]) => `
          <section>
            <header><strong>${label}</strong><button type="button" data-review-tab="${tab}">${uiText("查看全部")}</button></header>
            <div class="plan-asset-row">
              ${records.slice(0, 5).map((record) => {
                const image = media.find((item) => String(item.id || "") === String(record.id || ""));
                return `<article class="plan-asset-card">
                  ${image ? `<img src="${escapeAttr(mediaUrl(image))}" alt="" loading="lazy" decoding="async">` : `<div class="plan-asset-placeholder">${escapeHtml(label)}</div>`}
                  <div><strong>${escapeHtml(record.name || record.id)}</strong><p>${escapeHtml(clipText(record.role || record.description || record.location || "", 72))}</p></div>
                </article>`;
              }).join("") || `<div class="plan-asset-empty">${uiText("暂无{0}", label)}</div>`}
            </div>
          </section>
        `).join("")}
      </div>
      <div class="plan-review-section-head"><div><span>Storyboard</span><h4>${uiText("故事时间线")}</h4></div></div>
      <div class="plan-storyboard-grid">
        ${shots.map((shot, index) => planReviewShotCard(shot, index)).join("")}
      </div>
    </section>
  `;
}

function speakerDisplayName(speaker) {
  const id = String(speaker || "").trim();
  return state.plan?.subjects?.find((subject) => subject.id === id)?.name || id || uiText("角色");
}

function planReviewShotCard(shot, index) {
  const storyboard = (state.runData?.assets?.storyboards || []).find((asset) => String(asset.id || "") === String(shot.id || ""));
  const lines = (Array.isArray(shot.dialogues) ? shot.dialogues : []).filter((line) => String(line?.text || "").trim());
  const task = String(shot.editorial_beat?.new_information || shot.description || uiText("待补充剧情任务")).trim();
  return `
    <button type="button" class="plan-shot-card" data-review-shot="${index}">
      <div class="plan-shot-media">
        ${storyboard ? `<img src="${escapeAttr(mediaUrl(storyboard))}" alt="" loading="lazy" decoding="async">` : `<span>${String(index + 1).padStart(2, "0")}</span>`}
        <em>${escapeHtml(String(shot.duration_seconds || 4))}s</em>
      </div>
      <div class="plan-shot-copy">
        <div class="plan-shot-title"><span>${String(index + 1).padStart(2, "0")}</span><strong>${escapeHtml(shot.title || shot.id)}</strong></div>
        <p class="plan-shot-task">${escapeHtml(task)}</p>
        <div class="plan-shot-dialogue">
          ${lines.length ? lines.map((line) => `<p><b>${escapeHtml(speakerDisplayName(line.speaker))}</b>${escapeHtml(line.text || "")}</p>`).join("") : `<p><b>${uiText("画面")}</b>${escapeHtml(shot.narration || shot.description || uiText("无台词"))}</p>`}
        </div>
        <footer><span>${escapeHtml(shot.scene_id || uiText("未绑定场景"))}</span><span>${uiText("{0} 句对白", lines.length)}</span></footer>
      </div>
    </button>
  `;
}

function materializeIntroBeats() {
  if (!state.plan.intro.beats_edited && !state.plan.intro.beats?.length && state.runData?.intro?.beats?.length) {
    state.plan.intro.beats = cloneJson(state.runData.intro.beats);
  }
  state.plan.intro.beats_edited = true;
}

function ensureIntroPlan() {
  if (!state.plan.intro || typeof state.plan.intro !== "object") {
    state.plan.intro = normalizeIntroPlan({}, state.plan.title || "");
  } else {
    state.plan.intro = normalizeIntroPlan(state.plan.intro, state.plan.title || "");
  }
}

function renderSubjects() {
  rememberDisclosureState(el.panels.subjects);
  const subjects = state.plan.subjects || [];
  const subjectAssets = state.runData?.assets?.subjects || [];
  const voiceReferences = Array.isArray(state.runData?.character_voice_references)
    ? state.runData.character_voice_references
    : [];
  el.panels.subjects.innerHTML = `
    <div class="entity-header">
      <div><h3>${uiText("角色设定")}</h3><p>${uiText("{0} 个角色 · 身份、外貌、服装、稳定特征与固定音色", subjects.length)}</p></div>
      <button type="button" data-action="add-subject">${uiText("新增角色")}</button>
    </div>
    <div class="character-plan-grid">
      ${subjects.map((subject, index) => subjectBlock(
        subject,
        index,
        subjectAssets.find((asset) => String(asset.id || "") === String(subject.id || "")),
        voiceReferences.filter((voice) => (
          String(voice.subject_id || "") === String(subject.id || "")
          || String(voice.speaker || "") === String(subject.name || "")
        )),
      )).join("") || `<div class="plan-asset-empty">${uiText("暂无角色")}</div>`}
    </div>
  `;
  el.panels.subjects.querySelector("[data-action='add-subject']").addEventListener("click", () => {
    guard(() => addProductionNode("subject"));
  });
  el.panels.subjects.querySelectorAll("[data-subject]").forEach((block) => {
    const index = Number(block.dataset.subject);
    block.querySelectorAll("[data-field]").forEach((input) => {
      input.addEventListener("input", () => {
        const fieldName = input.dataset.field;
        const subject = state.plan.subjects[index];
        if (fieldName === "reference_images") {
          subject.reference_images = lines(input.value);
        } else if (["gender", "appearance", "wardrobe", "features"].includes(fieldName)) {
          subject.visual_spec ||= {};
          subject.visual_spec[fieldName] = input.value;
          subject[fieldName] = input.value;
        } else {
          subject[fieldName] = input.value;
          if (fieldName === "role") subject.description = input.value;
        }
        markPlanDirty();
      });
    });
    block.querySelectorAll("[data-voice-field]").forEach((input) => {
      input.addEventListener("input", () => {
        const subject = state.plan.subjects[index];
        const subjectId = String(subject?.id || "").trim();
        if (!subjectId) return;
        if (!state.plan.voice_cast || typeof state.plan.voice_cast !== "object") {
          state.plan.voice_cast = {};
        }
        const existing = state.plan.voice_cast[subjectId] && typeof state.plan.voice_cast[subjectId] === "object"
          ? state.plan.voice_cast[subjectId]
          : subject.voice_profile && typeof subject.voice_profile === "object"
            ? subject.voice_profile
            : {};
        subject.voice_profile = { ...existing, [input.dataset.voiceField]: input.value };
        state.plan.voice_cast[subjectId] = subject.voice_profile;
        markPlanDirty();
      });
    });
    block.querySelector("[data-action='open-asset']")?.addEventListener("click", () => {
      const asset = subjectAssets.find((item) => String(item.id || "") === String(state.plan.subjects[index].id || ""));
      if (!asset) return;
      state.selectedAssetKey = assetKey(asset);
      renderAssets();
      setTab("assets");
    });
    block.querySelector("[data-action='regenerate-asset']")?.addEventListener("click", () => {
      guard(() => retryProductionNode(`subject:${state.plan.subjects[index].id}`));
    });
    block.querySelector("[data-action='delete']").addEventListener("click", () => {
      guard(() => deleteProductionNode({ kind: "subject", id: `subject:${subjects[index].id}` }));
    });
  });
  restoreDisclosureState(el.panels.subjects);
  syncProductionStartControls();
}

function subjectBlock(subject, index, asset, voiceReferences = []) {
  const visual = subject.visual_spec || {};
  const gender = subject.gender || visual.gender || visual.gender_presentation || "";
  const appearance = subject.appearance || visual.appearance || visual.identity || visual.face_hair || "";
  const wardrobe = subject.wardrobe || visual.wardrobe || "";
  const features = subject.features || visual.features || visual.markers || visual.visual_tone || "";
  const visualHighlights = [gender, appearance, wardrobe, features].filter(Boolean);
  const voiceProfile = state.plan.voice_cast?.[subject.id] && typeof state.plan.voice_cast[subject.id] === "object"
    ? state.plan.voice_cast[subject.id]
    : subject.voice_profile && typeof subject.voice_profile === "object"
      ? subject.voice_profile
      : {};
  const voiceSummary = displayVoiceProfile(voiceProfile)
    || String(subject.voice || "").trim()
    || String(voiceReferences[0]?.voice || "").trim();
  const generatedVoice = voiceReferences[0] || null;
  const generatedVoicePrompt = String(generatedVoice?.prompt || "").trim();
  return `
    <article class="character-plan-card" data-subject="${index}">
      <div class="character-plan-media">
        ${asset
          ? `<img src="${escapeAttr(mediaUrl(asset))}" alt="${escapeAttr(subject.name || subject.id)}" loading="lazy" decoding="async">`
          : `<div><span>${String(index + 1).padStart(2, "0")}</span><small>${uiText("角色图待生成")}</small></div>`}
      </div>
      <div class="character-plan-summary">
        <div class="character-plan-heading">
          <div><span>${uiText("角色 {0}", String(index + 1).padStart(2, "0"))}</span><h4>${escapeHtml(subject.name || uiText("角色 {0}", index + 1))}</h4></div>
          <button type="button" class="icon-button" data-action="delete" title="${uiText("删除角色")}" aria-label="${uiText("删除角色")}">×</button>
        </div>
        <p>${escapeHtml(subject.role || uiText("尚未填写剧情身份"))}</p>
        <div class="character-plan-tags">
          ${visualHighlights.map((item) => `<span>${escapeHtml(clipText(item, 56))}</span>`).join("") || `<span>${uiText("外观待补充")}</span>`}
        </div>
        <div class="character-plan-voice ${voiceSummary ? "" : "is-empty"}">
          <span>${uiText("角色音色")}</span>
          <p>${escapeHtml(voiceSummary || uiText("尚未设定，将在策划补全后生成"))}</p>
        </div>
        ${generatedVoice ? `
          <section class="character-generated-voice">
            <header><strong>${uiText("已生成音色")}</strong><span>${escapeHtml(generatedVoice.model_id || "ElevenLabs")}</span></header>
            <audio controls preload="none" src="${escapeAttr(mediaUrl(generatedVoice))}"></audio>
            <div class="character-generated-voice-meta">
              ${generatedVoice.voice_id ? `<code title="Voice ID">${escapeHtml(generatedVoice.voice_id)}</code>` : ""}
              ${generatedVoice.language_code ? `<span>${escapeHtml(generatedVoice.language_code)}</span>` : ""}
              <a href="${escapeAttr(mediaUrl(generatedVoice))}" target="_blank" rel="noopener">${uiText("打开音频")}</a>
            </div>
            ${generatedVoicePrompt ? `
              <details>
                <summary>${uiText("Voice Design 实际 Prompt")}</summary>
                <pre>${escapeHtml(generatedVoicePrompt)}</pre>
              </details>
            ` : ""}
          </section>
        ` : `
          <div class="character-generated-voice is-empty">${uiText("音色文件待生成")}</div>
        `}
        <div class="character-plan-actions">
          <button type="button" class="primary" data-production-start data-action="regenerate-asset">${asset ? uiText("重新生成角色图") : uiText("生成角色图")}</button>
          ${asset ? `<button type="button" class="secondary" data-action="open-asset">${uiText("查看素材与版本")}</button>` : ""}
        </div>
      </div>
      <details class="character-plan-editor" data-disclosure-key="subject:${escapeAttr(subject.id || index)}:editor">
        <summary>${uiText("编辑角色设定")}</summary>
        <div class="form-grid">
          ${field(uiText("名称"), "name", subject.name || "", "span-2", "data-field='name'")}
          ${area(uiText("剧情身份与作用"), "role", subject.role || "", "span-2", 3, "data-field='role'")}
          ${field(uiText("性别呈现"), "gender", gender || "unspecified", "span-2", "data-field='gender'")}
          ${area(uiText("外貌"), "appearance", appearance, "span-2", 4, "data-field='appearance'")}
          ${area(uiText("服装"), "wardrobe", wardrobe, "span-2", 3, "data-field='wardrobe'")}
          ${area(uiText("稳定特征"), "features", features, "span-2", 3, "data-field='features'")}
          ${area(uiText("音色摘要（中文）"), "voice_zh", voiceProfile.voice_zh || "", "span-2", 2, "data-voice-field='voice_zh'")}
          ${area(uiText("声线定位 / Persona"), "casting_en", voiceProfile.casting_en || "", "span-2", 2, "data-voice-field='casting_en'")}
          ${area(uiText("音高与音色质感"), "sound_en", voiceProfile.sound_en || "", "span-2", 2, "data-voice-field='sound_en'")}
          ${area(uiText("语速与表达方式"), "delivery_en", voiceProfile.delivery_en || "", "span-2", 2, "data-voice-field='delivery_en'")}
          ${area(uiText("可用情绪范围"), "range_en", voiceProfile.range_en || "", "span-2", 2, "data-voice-field='range_en'")}
          ${area(uiText("外部参考图（每行一个路径）"), "reference_images", (subject.reference_images || []).join("\n"), "span-2", 3, "data-field='reference_images'")}
        </div>
      </details>
    </article>
  `;
}

function displayVoiceProfile(profile) {
  const english = [profile?.casting_en, profile?.sound_en, profile?.delivery_en, profile?.range_en]
    .map((value) => String(value || "").trim())
    .filter(Boolean)
    .join(" ");
  const chinese = String(profile?.voice_zh || "").trim();
  return (uiLanguage === "en" && english) || chinese || english;
}

function voiceProfileSummary() {
  const profiles = collectVoiceProfiles();
  return `
    <div class="voiceover-preview voice-profile-summary">
      <div class="voiceover-head">
        <span>${uiText("角色音色")}</span>
        <em>${profiles.length ? uiText("{0} 个角色", profiles.length) : uiText("暂无对白")}</em>
      </div>
      ${profiles.length
          ? `<div class="voiceover-list">${profiles.map(voiceProfileRow).join("")}</div>`
          : `<div class="voiceover-empty">${uiText("策划生成对白后，这里会汇总每个角色的音色特点。")}</div>`}
    </div>
  `;
}

function collectVoiceProfiles() {
  const bySpeaker = new Map();
  const subjectsByName = new Map(
    (state.plan.subjects || []).flatMap((subject) => {
      const entries = [];
      if (subject?.name) entries.push([String(subject.name).trim(), subject]);
      if (subject?.id) entries.push([String(subject.id).trim(), subject]);
      return entries;
    }),
  );
  (state.plan.shots || []).forEach((shot) => {
    (Array.isArray(shot.dialogues) ? shot.dialogues : []).forEach((line) => {
      const text = String(line?.text || "").trim();
      const speaker = String(line?.speaker || "").trim();
      if (!speaker || !text) return;
      const subject = subjectsByName.get(speaker);
      const voiceProfile = state.plan.voice_cast?.[subject?.id] || subject?.voice_profile;
      const voiceBible = displayVoiceProfile(voiceProfile);
      const voice = voiceBible || String(line?.voice_en || line?.voice || uiText("自动角色音色")).trim() || uiText("自动角色音色");
      if (!bySpeaker.has(speaker)) {
        bySpeaker.set(speaker, {
          speaker,
          voice,
          count: 0,
          shotIds: [],
          sample: text,
        });
      }
      const item = bySpeaker.get(speaker);
      item.count += 1;
      if (voice !== "自动角色音色" && item.voice === "自动角色音色") item.voice = voice;
      const shotId = String(shot.id || "").trim();
      if (shotId && !item.shotIds.includes(shotId)) item.shotIds.push(shotId);
    });
  });
  return Array.from(bySpeaker.values()).sort((a, b) => a.speaker.localeCompare(b.speaker, document.documentElement.lang));
}

function voiceProfileRow(profile) {
  const shotText = profile.shotIds.length ? profile.shotIds.join(", ") : uiText("未绑定分镜");
  return `
    <div class="voiceover-row">
      <div class="voiceover-row-meta">
        <strong>${escapeHtml(profile.speaker)}</strong>
        <em>${escapeHtml(profile.voice)}</em>
        <span>${uiText("{0} 句", profile.count)}</span>
      </div>
      <div class="voiceover-row-text">${escapeHtml(profile.sample)}</div>
      <div class="voiceover-row-en">${escapeHtml(shotText)}</div>
    </div>
  `;
}

function renderProps() {
  rememberDisclosureState(el.panels.props);
  const props = state.plan.props || [];
  const propAssets = state.runData?.assets?.props || [];
  el.panels.props.innerHTML = `
    <div class="entity-header">
      <div><h3>${uiText("道具设定")}</h3><p>${uiText("{0} 个道具 · 跨镜头视觉锚点与剧情作用", props.length)}</p></div>
      <button type="button" data-action="add-prop">${uiText("新增道具")}</button>
    </div>
    <div class="character-plan-grid">
      ${props.map((prop, index) => propBlock(
        prop,
        index,
        propAssets.find((asset) => String(asset.id || "") === String(prop.id || "")),
      )).join("") || `<div class="plan-asset-empty">${uiText("暂无道具")}</div>`}
    </div>
  `;
  el.panels.props.querySelector("[data-action='add-prop']").addEventListener("click", () => {
    guard(() => addProductionNode("prop"));
  });
  el.panels.props.querySelectorAll("[data-prop]").forEach((block) => {
    const index = Number(block.dataset.prop);
    block.querySelectorAll("[data-field]").forEach((input) => {
      input.addEventListener("input", () => {
        const fieldName = input.dataset.field;
        const prop = state.plan.props[index];
        if (fieldName === "reference_images") {
          prop.reference_images = lines(input.value);
        } else {
          prop[fieldName] = input.value;
          if (fieldName === "role") prop.description = input.value;
          if (fieldName === "appearance") {
            prop.visual_spec ||= {};
            prop.visual_spec.appearance = input.value;
          }
        }
        markPlanDirty();
      });
    });
    bindStructuredEditors(block, state.plan.props[index]);
    block.querySelector("[data-action='open-asset']")?.addEventListener("click", () => {
      const asset = propAssets.find((item) => String(item.id || "") === String(state.plan.props[index].id || ""));
      if (!asset) return;
      state.selectedAssetKey = assetKey(asset);
      renderAssets();
      setTab("assets");
    });
    block.querySelector("[data-action='regenerate-asset']")?.addEventListener("click", () => {
      guard(() => retryProductionNode(`prop:${state.plan.props[index].id}`));
    });
    block.querySelector("[data-action='delete']").addEventListener("click", () => {
      guard(() => deleteProductionNode({ kind: "prop", id: `prop:${props[index].id}` }));
    });
  });
  restoreDisclosureState(el.panels.props);
  syncProductionStartControls();
}

function propBlock(prop, index, asset) {
  const appearance = propAppearanceText(prop);
  return `
    <article class="character-plan-card asset-plan-card" data-prop="${index}">
      <div class="character-plan-media asset-plan-media">
        ${asset
          ? `<img src="${escapeAttr(mediaUrl(asset))}" alt="${escapeAttr(prop.name || prop.id)}" loading="lazy" decoding="async">`
          : `<div><span>${String(index + 1).padStart(2, "0")}</span><small>${uiText("道具图待生成")}</small></div>`}
      </div>
      <div class="character-plan-summary">
        <div class="character-plan-heading">
          <div><span>${uiText("道具 {0}", String(index + 1).padStart(2, "0"))}</span><h4>${escapeHtml(prop.name || uiText("道具 {0}", index + 1))}</h4></div>
          <button type="button" class="icon-button" data-action="delete" title="${uiText("删除道具")}" aria-label="${uiText("删除道具")}">×</button>
        </div>
        <p>${escapeHtml(prop.role || uiText("尚未填写剧情作用"))}</p>
        <div class="character-plan-tags">
          ${appearance ? `<span>${escapeHtml(clipText(appearance, 90))}</span>` : `<span>${uiText("外观待补充")}</span>`}
        </div>
        <div class="character-plan-actions">
          <button type="button" class="primary" data-production-start data-action="regenerate-asset">${asset ? uiText("重新生成道具图") : uiText("生成道具图")}</button>
          ${asset ? `<button type="button" class="secondary" data-action="open-asset">${uiText("查看素材与版本")}</button>` : ""}
        </div>
      </div>
      <details class="character-plan-editor" data-disclosure-key="prop:${escapeAttr(prop.id || index)}:editor">
        <summary>${uiText("编辑道具设定")}</summary>
        <div class="form-grid">
          ${field(uiText("名称"), "name", prop.name || "", "span-2", "data-field='name'")}
          ${area(uiText("剧情作用"), "role", prop.role || "", "span-2", 3, "data-field='role'")}
          ${area(uiText("外观"), "appearance", appearance, "span-2", 4, "data-field='appearance'")}
          ${area(uiText("外部参考图（每行一个路径）"), "reference_images", (prop.reference_images || []).join("\n"), "span-2", 3, "data-field='reference_images'")}
        </div>
      </details>
    </article>
  `;
}

function propAppearanceText(prop) {
  const direct = String(prop?.appearance || "").trim();
  if (direct) return direct;
  const values = flattenStructuredEntries(prop?.visual_spec || {})
    .map(([, value]) => Array.isArray(value) ? value.join("、") : String(value || "").trim())
    .filter(Boolean);
  return [...new Set(values)].join("；");
}

function renderScenes() {
  rememberDisclosureState(el.panels.scenes);
  const scenes = state.plan.scenes || [];
  const sceneAssets = state.runData?.assets?.scenes || [];
  el.panels.scenes.innerHTML = `
    <div class="entity-header">
      <div><h3>${uiText("场景设定")}</h3><p>${uiText("{0} 个场景 · 空间、时间与光线连续性", scenes.length)}</p></div>
      <button type="button" data-action="add-scene">${uiText("新增场景")}</button>
    </div>
    <div class="character-plan-grid">
      ${scenes.map((scene, index) => sceneBlock(
        scene,
        index,
        sceneAssets.find((asset) => String(asset.id || "") === String(scene.id || "")),
      )).join("") || `<div class="plan-asset-empty">${uiText("暂无场景")}</div>`}
    </div>
  `;
  el.panels.scenes.querySelector("[data-action='add-scene']").addEventListener("click", () => {
    guard(() => addProductionNode("scene"));
  });
  el.panels.scenes.querySelectorAll("[data-scene]").forEach((block) => {
    const index = Number(block.dataset.scene);
    block.querySelectorAll("[data-field]").forEach((input) => {
      input.addEventListener("input", () => {
        const fieldName = input.dataset.field;
        const scene = state.plan.scenes[index];
        if (fieldName === "reference_images") {
          scene.reference_images = lines(input.value);
        } else {
          scene[fieldName] = input.value;
          if (fieldName === "layout" || fieldName === "atmosphere") {
            scene.visual_spec ||= {};
            scene.visual_spec[fieldName === "layout" ? "space_layout" : "atmosphere"] = input.value;
          }
        }
        markPlanDirty();
      });
    });
    bindStructuredEditors(block, state.plan.scenes[index]);
    block.querySelector("[data-action='open-asset']")?.addEventListener("click", () => {
      const asset = sceneAssets.find((item) => String(item.id || "") === String(state.plan.scenes[index].id || ""));
      if (!asset) return;
      state.selectedAssetKey = assetKey(asset);
      renderAssets();
      setTab("assets");
    });
    block.querySelector("[data-action='regenerate-asset']")?.addEventListener("click", () => {
      guard(() => retryProductionNode(`scene:${state.plan.scenes[index].id}`));
    });
    block.querySelector("[data-action='delete']").addEventListener("click", () => {
      guard(() => deleteProductionNode({ kind: "scene", id: `scene:${scenes[index].id}` }));
    });
  });
  restoreDisclosureState(el.panels.scenes);
  syncProductionStartControls();
}

function entityAssetGallery(records, label) {
  if (!Array.isArray(records) || !records.length) {
    return `<div class="entity-gallery-empty">${uiText("{0}尚未生成", escapeHtml(label))}</div>`;
  }
  return `
    <div class="entity-gallery" aria-label="${escapeAttr(label)}">
      ${records.map((record) => `
        <a href="${escapeAttr(mediaUrl(record))}" target="_blank" title="${escapeAttr(record.name || record.id || label)}">
          <img src="${escapeAttr(mediaUrl(record))}" alt="${escapeAttr(record.name || record.id || label)}" loading="lazy" decoding="async">
          <span>${escapeHtml(record.name || record.id || label)}</span>
        </a>
      `).join("")}
    </div>
  `;
}

function sceneBlock(scene, index, asset) {
  const description = sceneDescriptionText(scene);
  const layout = sceneLayoutText(scene);
  const atmosphere = sceneAtmosphereText(scene);
  return `
    <article class="character-plan-card asset-plan-card scene-plan-card" data-scene="${index}">
      <div class="character-plan-media asset-plan-media">
        ${asset
          ? `<img src="${escapeAttr(mediaUrl(asset))}" alt="${escapeAttr(scene.name || scene.id)}" loading="lazy" decoding="async">`
          : `<div><span>${String(index + 1).padStart(2, "0")}</span><small>${uiText("场景图待生成")}</small></div>`}
      </div>
      <div class="character-plan-summary">
        <div class="character-plan-heading">
          <div><span>${uiText("场景 {0}", String(index + 1).padStart(2, "0"))}</span><h4>${escapeHtml(scene.name || uiText("场景 {0}", index + 1))}</h4></div>
          <button type="button" class="icon-button" data-action="delete" title="${uiText("删除场景")}" aria-label="${uiText("删除场景")}">×</button>
        </div>
        <p>${escapeHtml(description || uiText("尚未填写场景描述"))}</p>
        <div class="character-plan-tags">
          ${layout ? `<span>${escapeHtml(clipText(layout, 72))}</span>` : ""}
          ${atmosphere ? `<span>${escapeHtml(clipText(atmosphere, 72))}</span>` : ""}
          ${!layout && !atmosphere ? `<span>${uiText("空间与氛围待补充")}</span>` : ""}
        </div>
        <div class="character-plan-actions">
          <button type="button" class="primary" data-production-start data-action="regenerate-asset">${asset ? uiText("重新生成场景图") : uiText("生成场景图")}</button>
          ${asset ? `<button type="button" class="secondary" data-action="open-asset">${uiText("查看素材与版本")}</button>` : ""}
        </div>
      </div>
      <details class="character-plan-editor" data-disclosure-key="scene:${escapeAttr(scene.id || index)}:editor">
        <summary>${uiText("编辑场景设定")}</summary>
        <div class="form-grid">
          ${field(uiText("名称"), "name", scene.name || "", "span-2", "data-field='name'")}
          ${area(uiText("场景描述"), "description", description, "span-2", 4, "data-field='description'")}
          ${area(uiText("空间结构"), "layout", layout, "span-2", 3, "data-field='layout'")}
          ${area(uiText("氛围与光线"), "atmosphere", atmosphere, "span-2", 3, "data-field='atmosphere'")}
          ${area(uiText("外部参考图（每行一个路径）"), "reference_images", (scene.reference_images || []).join("\n"), "span-2", 3, "data-field='reference_images'")}
        </div>
      </details>
    </article>
  `;
}

function sceneDescriptionText(scene) {
  const direct = String(scene?.description || "").trim();
  if (scene?.layout !== undefined || scene?.atmosphere !== undefined) return direct;
  return uniqueText([
    scene?.location,
    scene?.time_of_day,
    direct,
    sceneVisualText(scene, ["scale", "materials", "material", "props", "environment_props", "era"]),
  ]);
}

function sceneLayoutText(scene) {
  const direct = String(scene?.layout || "").trim();
  return direct || sceneVisualText(scene, ["space_layout", "layout", "foreground_background"]);
}

function sceneAtmosphereText(scene) {
  const direct = String(scene?.atmosphere || "").trim();
  return direct || sceneVisualText(scene, ["lighting", "palette", "weather", "atmosphere"]);
}

function sceneVisualText(scene, keys) {
  const visual = scene?.visual_spec && typeof scene.visual_spec === "object" ? scene.visual_spec : {};
  return uniqueText(keys.map((key) => visual[key]));
}

function uniqueText(values) {
  const rows = values
    .flatMap((value) => Array.isArray(value) ? value : [value])
    .map((value) => String(value || "").trim())
    .filter(Boolean);
  return [...new Set(rows)].join("；");
}

function renderShots() {
  rememberDisclosureState(el.panels.shots);
  const shots = state.plan.shots || [];
  if (state.selectedShot >= shots.length) state.selectedShot = Math.max(0, shots.length - 1);
  const selected = shots[state.selectedShot];
  el.panels.shots.innerHTML = `
    <div class="shot-layout">
      <div>
        <div class="panel-head">
          <h3>${uiText("分镜")}</h3>
          <button type="button" data-action="add-shot">${uiText("新增")}</button>
        </div>
        <div class="shot-list">
          ${shots.map((shot, index) => shotButton(shot, index)).join("")}
        </div>
      </div>
      <div class="shot-editor">
        ${selected ? shotEditor(selected) : `<div class="subtle">${uiText("暂无分镜")}</div>`}
      </div>
    </div>
  `;
  el.panels.shots.querySelector("[data-action='add-shot']").addEventListener("click", () => {
    guard(() => addProductionNode("shot"));
  });
  el.panels.shots.querySelectorAll(".shot-button").forEach((button) => {
    button.addEventListener("click", () => {
      state.selectedShot = Number(button.dataset.index);
      renderShots();
    });
    button.addEventListener("dragstart", (event) => {
      event.dataTransfer.effectAllowed = "move";
      event.dataTransfer.setData("text/plain", button.dataset.index);
      button.classList.add("is-dragging");
    });
    button.addEventListener("dragend", () => button.classList.remove("is-dragging"));
    button.addEventListener("dragover", (event) => {
      event.preventDefault();
      event.dataTransfer.dropEffect = "move";
      button.classList.add("is-drop-target");
    });
    button.addEventListener("dragleave", () => button.classList.remove("is-drop-target"));
    button.addEventListener("drop", (event) => {
      event.preventDefault();
      button.classList.remove("is-drop-target");
      const from = Number(event.dataTransfer.getData("text/plain"));
      const to = Number(button.dataset.index);
      if (!Number.isInteger(from) || from === to || !state.plan.shots[from]) return;
      const [moved] = state.plan.shots.splice(from, 1);
      state.plan.shots.splice(to, 0, moved);
      state.selectedShot = to;
      markPlanDirty();
      renderShots();
    });
  });
  const editor = el.panels.shots.querySelector(".shot-editor");
  if (editor && selected) {
    editor.querySelectorAll("[data-field]").forEach((input) => {
      input.addEventListener("input", () => {
        const fieldName = input.dataset.field;
        if (["narration_delivery", "reference_images"].includes(fieldName)) selected[fieldName] = lines(input.value);
        else if (fieldName === "duration_seconds") selected.duration_seconds = Number(input.value || 0);
        else selected[fieldName] = input.value;
        markPlanDirty();
      });
    });
    editor.querySelectorAll("[data-shot-asset]").forEach((input) => {
      input.addEventListener("change", () => {
        const kind = input.dataset.shotAsset;
        if (input.checked) linkShotAsset(selected, kind, input.value);
        else unlinkShotAsset(selected, kind, input.value);
        const opening = selected.visual_directive?.opening_frame;
        if (opening) delete opening.image_prompt;
        markPlanDirty();
      });
    });
    bindStructuredEditors(editor, selected, renderShots);
    editor.querySelector("[data-action='delete-shot']").addEventListener("click", () => {
      guard(() => deleteProductionNode({ kind: "storyboard", shot_id: selected.id, id: `storyboard:${selected.id}` }));
    });
    editor.querySelector("[data-action='move-up']").addEventListener("click", () => {
      if (state.selectedShot <= 0) return;
      swapShots(state.selectedShot, state.selectedShot - 1);
      state.selectedShot -= 1;
      markPlanDirty();
      renderShots();
    });
    editor.querySelector("[data-action='move-down']").addEventListener("click", () => {
      if (state.selectedShot >= state.plan.shots.length - 1) return;
      swapShots(state.selectedShot, state.selectedShot + 1);
      state.selectedShot += 1;
      markPlanDirty();
      renderShots();
    });
    editor.querySelector("[data-action='duplicate-shot']").addEventListener("click", () => {
      const copy = JSON.parse(JSON.stringify(selected));
      copy.title = uiText("{0} 副本", copy.title || copy.id);
      copy.id = nextPlanEntityId("shot", state.plan.shots);
      state.plan.shots.splice(state.selectedShot + 1, 0, copy);
      state.selectedShot += 1;
      markPlanDirty();
      renderShots();
    });
  }
  restoreDisclosureState(el.panels.shots);
}

function renderProductionGraph() {
  if (!el.panels.workflow) return;
  const previousPlanningInspector = el.panels.workflow.querySelector(".is-planning-step.is-open");
  const planningInspectorScroll = el.panels.workflow.querySelector(".is-planning-step")?.scrollTop || 0;
  state.productionGraphResizeObserver?.disconnect();
  state.productionGraphResizeObserver = null;
  if (state.productionGraphEdgeFrame) {
    cancelAnimationFrame(state.productionGraphEdgeFrame);
    state.productionGraphEdgeFrame = null;
  }
  const graph = state.runData?.production_graph;
  const allNodes = Array.isArray(graph?.nodes) ? graph.nodes : [];
  const allEdges = Array.isArray(graph?.edges) ? graph.edges : [];
  const nodes = allNodes.filter(productionNodeVisibleByDefault);
  const visibleNodeIds = new Set(nodes.map((node) => node.id));
  const edges = allEdges.filter((edge) => visibleNodeIds.has(edge.source) && visibleNodeIds.has(edge.target));
  if (!nodes.length) {
    el.panels.workflow.innerHTML = `<div class="empty-copy">${uiText("保存策划后会生成生产流程图")}</div>`;
    return;
  }
  const stages = productionCanvasStages(allNodes);
  const lifecycle = state.runData?.planning_lifecycle || {};
  const planningReady = lifecycle.ready_for_production !== false;
  const planningMessage = String(lifecycle.message || "").trim();
  const byId = new Map(nodes.map((node) => [node.id, node]));
  const voicesBySubject = new Map(nodes.filter((node) => node.kind === "voice_reference")
    .map((node) => [`subject:${node.metadata?.subject_id}`, node]));
  const cards = nodes.filter((node) => node.kind !== "voice_reference" || !byId.has(`subject:${node.metadata?.subject_id}`));
  const layout = buildProductionGraphLayout(cards);
  applyStoredProductionGraphLayout(layout.positions);
  el.panels.workflow.innerHTML = `
    <div class="production-canvas">
      <div class="production-canvas-status">
        ${stages.map((stage) => `
          <button type="button" data-canvas-stage="${stage.label}" data-focus-stage="${escapeAttr(stage.firstId)}" ${stage.firstId ? "" : "disabled"}>
            ${stage.label} <span>${stage.done}/${stage.total}</span>
          </button>
        `).join("")}
        <label class="canvas-all-dependencies"><input type="checkbox" data-show-all-edges ${state.canvasShowAllEdges ? "checked" : ""}>${uiText("全部依赖")}</label>
      </div>
      ${!planningReady && planningMessage ? `<div class="production-canvas-live-note">${escapeHtml(planningMessage)}</div>` : ""}
      <div class="production-canvas-viewport">
        <div class="production-canvas-world is-node-graph${state.canvasShowAllEdges ? " show-all-edges" : ""}" style="zoom:${state.canvasZoom};width:${layout.width}px;height:${layout.height}px">
          <div class="canvas-world-title">
            <span>PROJECT PIPELINE</span>
            <strong>${escapeHtml(state.plan?.title || state.runId || uiText("短剧工作流"))}</strong>
          </div>
          ${productionGraphFrames(layout)}
          <svg class="production-edge-layer" width="${layout.width}" height="${layout.height}" aria-hidden="true">
            <defs>
              <marker id="production-edge-arrow" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto" markerUnits="strokeWidth">
                <path d="M0,0 L8,4 L0,8 Z"></path>
              </marker>
            </defs>
            ${edges.map((edge, index) => productionEdgePath(edge, index, byId)).join("")}
          </svg>
          <div class="production-node-layer">
            ${cards.map((node) => productionNodeCard(
              node, edges, byId, layout.positions[node.id], voicesBySubject.get(node.id),
            )).join("")}
          </div>
        </div>
      </div>
      <aside class="production-node-inspector" aria-live="polite"></aside>
    </div>
  `;
  updateCanvasZoomLabel();
  if (previousPlanningInspector && state.planningStepSelection?.runId === state.runId
      && state.planningStepSelection.revision === planningProgressSnapshot()?.revision) {
    el.panels.workflow.querySelector(".production-node-inspector").replaceWith(previousPlanningInspector);
  }
  scheduleProductionEdgeRefresh();
  refreshProductionEdgeAnimationBudget();
  bindProductionCanvasInteractions();
  bindProductionNodeInteractions(edges);
  bindProductionPortConnections();
  bindProductionEdgeInteractions(edges, byId);
  trackProductionGraphGeometry();
  const world = el.panels.workflow.querySelector(".production-canvas-world");
  el.panels.workflow.querySelectorAll("[data-focus-stage]").forEach((button) => {
    button.addEventListener("click", () => {
      const node = world.querySelector(`[data-node-id="${CSS.escape(button.dataset.focusStage)}"]`);
      node?.scrollIntoView({ block: "nearest", inline: "center", behavior: "smooth" });
    });
  });
  el.panels.workflow.querySelector("[data-show-all-edges]").addEventListener("change", (event) => {
    state.canvasShowAllEdges = event.currentTarget.checked;
    world.classList.toggle("show-all-edges", state.canvasShowAllEdges);
    if (state.selectedProductionNodeId) highlightProductionDependencyChain(state.selectedProductionNodeId, edges);
  });
  el.panels.workflow.querySelectorAll("[data-production-retry]").forEach((button) => {
    button.addEventListener("click", () => guard(() => retryProductionNode(button.dataset.productionRetry)));
  });
  el.panels.workflow.querySelector("[data-plan-node-open]")?.addEventListener("click", (event) => {
    event.stopPropagation();
    highlightProductionDependencyChain("plan", edges);
    openProductionNodeInspector("plan");
  });
  if (state.selectedProductionNodeId && byId.has(state.selectedProductionNodeId)) {
    highlightProductionDependencyChain(state.selectedProductionNodeId, edges);
    openProductionNodeInspector(state.selectedProductionNodeId);
  } else if (state.selectedProductionNodeId) {
    state.selectedProductionNodeId = "";
  }
  bindPlanningStepInteractions(el.panels.workflow);
  const planningInspector = el.panels.workflow.querySelector(".is-planning-step");
  if (planningInspector) planningInspector.scrollTop = planningInspectorScroll;
}

function productionCanvasStages(allNodes) {
  return [
    [uiText("策划"), ["plan"]],
    [uiText("素材"), ["subject", "voice_reference", "prop", "scene"]],
    [uiText("分镜"), ["storyboard"]],
    [uiText("片段"), ["clip"]],
    [uiText("交付"), ["cover", "intro", "audio", "final_video"]],
  ].map(([label, kinds]) => {
    const tasks = allNodes.filter((node) => kinds.includes(node.kind));
    const complete = (node) => ["complete", "inline", "not_applicable"].includes(productionNodeRuntime(node).status);
    const candidates = tasks.filter(productionNodeVisibleByDefault);
    const first = candidates.find((node) => !complete(node)) || candidates[0];
    return { label, total: tasks.length, done: tasks.filter(complete).length, firstId: first?.id || "" };
  }).filter((stage) => stage.total);
}

function hasCurrentStoryboard(shotId) {
  const board = state.runData?.production_graph?.nodes?.find((node) => node.id === `storyboard:${shotId}`);
  if (board && board.status !== "complete") return false;
  return (state.runData?.assets?.storyboards || []).some((record) => record.id === shotId && mediaUrl(record));
}

function productionNodeVisibleByDefault(node) {
  if (["quality_gate", "visual_quality_gate"].includes(node.kind)) return false;
  if (node.kind === "clip" && node.status === "missing" && hasCurrentStoryboard(node.shot_id)) return true;
  const deferredKinds = new Set(["clip", "cover", "intro", "audio", "final_video"]);
  const hasArtifact = Array.isArray(node.artifacts) && node.artifacts.some((artifact) => artifact?.path);
  const inactive = ["missing", "pending", "blocked", "not_run"].includes(node.status);
  return !(deferredKinds.has(node.kind) && inactive && !hasArtifact);
}

function buildProductionGraphLayout(nodes) {
  const positions = {};
  const nodeWidth = 220;
  const projectTop = 150;
  const projectGapY = 300;
  const subjectGapY = 424;
  const columns = {
    plan: 90,
    subject: 430,
    voice_reference: 430,
    prop: 720,
    scene: 1010,
    storyboard: 1370,
    clip: 1680,
    delivery: 1990,
  };
  const counters = new Map();
  const deliveryKinds = new Set(["cover", "intro", "audio", "final_video"]);
  const shotIds = [...new Set(nodes.map((node) => node.shot_id).filter(Boolean))];
  const shotIndex = new Map(shotIds.map((id, index) => [id, index]));
  nodes.forEach((node) => {
    if (node.shot_id) {
      const index = shotIndex.get(node.shot_id) || 0;
      positions[node.id] = {
        x: columns[node.kind] || columns.storyboard,
        y: projectTop + index * 330,
      };
      return;
    }
    const columnKey = deliveryKinds.has(node.kind) ? "delivery" : (columns[node.kind] !== undefined ? node.kind : "plan");
    const index = counters.get(columnKey) || 0;
    counters.set(columnKey, index + 1);
    positions[node.id] = {
      x: columns[columnKey],
      y: projectTop + index * (columnKey === "subject" ? subjectGapY : projectGapY),
    };
  });
  const maxX = Math.max(...Object.values(positions).map((point) => point.x), columns.delivery) + nodeWidth + 160;
  const maxY = Math.max(...Object.values(positions).map((point) => point.y), 1000) + 460;
  return { positions, width: maxX, height: maxY, shotIds, columns, projectTop };
}

function productionGraphLayoutStorageKey() {
  return `shortdrama:graph-layout:v2:${state.runId || "draft"}`;
}

function applyStoredProductionGraphLayout(positions) {
  try {
    const stored = JSON.parse(localStorage.getItem(productionGraphLayoutStorageKey()) || "{}");
    Object.entries(stored).forEach(([nodeId, point]) => {
      if (!positions[nodeId] || !Number.isFinite(point?.x) || !Number.isFinite(point?.y)) return;
      positions[nodeId] = { x: Math.max(20, point.x), y: Math.max(80, point.y) };
    });
  } catch {
    // Invalid local layout should never block the production graph.
  }
}

function saveProductionGraphNodePosition(nodeId, x, y) {
  try {
    const key = productionGraphLayoutStorageKey();
    const stored = JSON.parse(localStorage.getItem(key) || "{}");
    stored[nodeId] = { x: Math.round(x), y: Math.round(y) };
    localStorage.setItem(key, JSON.stringify(stored));
  } catch {
    // Browsers with disabled storage still keep the current drag interaction.
  }
}

function productionGraphFrames(layout) {
  const labels = [
    [uiText("策划"), "plan"],
    [uiText("角色"), "subject"],
    [uiText("道具"), "prop"],
    [uiText("场景"), "scene"],
    [uiText("分镜"), "storyboard"],
    [uiText("片段"), "clip"],
    [uiText("交付"), "delivery"],
  ];
  return `
    <div class="production-column-guides">
      ${labels.map(([label, key]) => `<span style="left:${layout.columns[key]}px">${escapeHtml(label)}</span>`).join("")}
    </div>
    <div class="production-shot-guides">
      ${layout.shotIds.map((shotId, index) => `
        <div class="production-shot-guide" style="top:${layout.projectTop + index * 330 - 22}px">
          <b>${escapeHtml(shotId)}</b><span>${escapeHtml(state.plan?.shots?.find((shot) => String(shot.id) === String(shotId))?.title || "")}</span>
        </div>
      `).join("")}
    </div>
  `;
}

function productionEdgePath(edge, index, byId) {
  const source = byId.get(edge.source);
  const target = byId.get(edge.target);
  const sameShot = Boolean(source?.shot_id && source.shot_id === target?.shot_id);
  const assetKinds = new Set(["subject", "voice_reference", "prop", "scene"]);
  const isReference = target?.kind === "storyboard" || (source?.kind === "plan" && assetKinds.has(target?.kind));
  const kind = source?.kind === "voice_reference" || target?.kind === "voice_reference"
    ? "voice" : sameShot ? "primary" : isReference ? "reference" : "control";
  const edgeState = productionEdgeState(source, target);
  const attributes = `data-edge-index="${index}" data-source="${escapeAttr(edge.source)}" data-target="${escapeAttr(edge.target)}" data-relation="${escapeAttr(edge.relation || "depends")}"`;
  return `<path class="production-edge-hit edge-${kind} ${edgeState}" ${attributes}></path><path class="production-edge edge-${kind} ${edgeState}" ${attributes} marker-end="url(#production-edge-arrow)"></path><path class="production-edge-flow ${edgeState}" ${attributes}></path>`;
}

function productionEdgeState(source, target) {
  const sourceRuntime = productionNodeRuntime(source);
  const targetRuntime = productionNodeRuntime(target);
  const sourceStatus = sourceRuntime.status;
  const targetStatus = targetRuntime.status;
  const sourceReady = ["complete", "inline", "not_applicable"].includes(sourceStatus);
  const targetReady = ["complete", "inline", "not_applicable"].includes(targetStatus);
  // An edge represents output leaving its source, not all of the time spent by
  // the target. Stop it as soon as the source completes. Requiring local=true
  // also rejects stale persisted "running" statuses after a job has ended.
  const sourceActive = sourceStatus === "running" && sourceRuntime.local === true;
  if (targetReady && sourceReady) return "is-complete";
  if (sourceActive && !targetReady) return "is-flowing";
  if (["failed", "stale"].includes(sourceStatus)) return "is-blocked";
  return "is-waiting";
}

const NODE_RETRY_ENDPOINTS = new Map([
  ["subject", "assets/regenerate"],
  ["prop", "assets/regenerate"],
  ["scene", "assets/regenerate"],
  ["storyboard", "assets/regenerate"],
  ["clip", "clips/rebuild"],
  ["quality_gate", "clips/rebuild"],
  ["visual_quality_gate", "clips/rebuild"],
  ["final_video", "final/rebuild"],
]);

function productionNodeRetryEndpoint(node) {
  if (!node?.retry?.tool || node.retry.tool === "create_plan") return "";
  return NODE_RETRY_ENDPOINTS.get(node.kind) || "";
}

function productionRetryMissingInput(node) {
  if (productionNodeRetryEndpoint(node) !== "clips/rebuild") return "";
  return hasCurrentStoryboard(node.shot_id) ? "" : uiText("先生成本镜头的分镜图，再生成片段视频。");
}

function productionRetryButtonAttributes(node, active) {
  const missing = productionRetryMissingInput(node);
  const disabled = active || missing || productionStartBlocked();
  const hint = missing ? ` data-production-missing-input title="${escapeAttr(missing)}"` : "";
  return `data-production-start data-node-busy="${active}"${hint}${disabled ? " disabled" : ""}`;
}

function productionNodeCard(node, edges, byId, position = { x: 0, y: 0 }, voiceNode = null) {
  if (node.kind === "plan") return productionPlanNodeCard(node, position);
  const incoming = edges.filter((edge) => edge.target === node.id);
  const dependencies = incoming.map((edge) => {
    const source = byId.get(edge.source);
    return source ? productionNodeLabel(source) : edge.source;
  }).filter(Boolean);
  const artifact = Array.isArray(node.artifacts) ? node.artifacts[0] : null;
  const reasons = productionStaleReasons(node, byId);
  const metrics = node.metrics && typeof node.metrics === "object" ? node.metrics : {};
  const qa = node.qa && typeof node.qa === "object" ? node.qa : {};
  const canRetry = Boolean(productionNodeRetryEndpoint(node));
  const details = [
    dependencies.length ? uiText("依赖：{0}", dependencies.join(uiLanguage === "en" ? ", " : "、")) : "",
    reasons.join(uiLanguage === "en" ? " · " : "；"),
    metrics.inference_time_s ? uiText("推理 {0}s", Number(metrics.inference_time_s).toFixed(1)) : "",
    Number.isFinite(Number(qa.wer)) ? `WER ${Number(qa.wer).toFixed(3)}` : "",
  ].filter(Boolean).join(" · ");
  const currentAsset = productionNodeAsset(node);
  const artifactUrl = currentAsset ? mediaUrl(currentAsset) : (artifact?.path ? mediaPathUrl(artifact.path, artifact) : "");
  const media = productionNodeMedia(node, artifact);
  const runtime = productionNodeRuntime(node);
  const runtimeActive = productionNodeStatusActive(runtime.status);
  const seriesBinding = (state.runData?.series_episode?.bindings || []).find((row) => (
    row.kind === (node.kind === "voice_reference" ? "subject" : node.kind)
    && row.local_id === (node.metadata?.subject_id || String(node.id || "").split(":").slice(1).join(":"))
  ));
  return `
    <article class="production-node status-${escapeAttr(runtime.status)}${runtimeActive ? " is-regenerating" : ""}" data-node-id="${escapeAttr(node.id)}" data-node-kind="${escapeAttr(node.kind || "unknown")}" data-shot-id="${escapeAttr(node.shot_id || "")}" style="left:${position.x}px;top:${position.y}px" title="${escapeAttr(details)}" aria-busy="${runtimeActive ? "true" : "false"}">
      <span class="production-port production-port-input" aria-hidden="true"></span>
      <span class="production-port production-port-output" aria-hidden="true"></span>
      <div class="production-node-head" data-node-drag-handle>
        <span>${escapeHtml(voiceNode ? uiText("角色参考图") : productionKindLabel(node.kind))}</span>
        <b data-production-node-status>${escapeHtml(productionStatusLabel(runtime.status))}</b>
      </div>
      ${media}
      <div class="production-node-label">${escapeHtml(productionNodeLabel(node))}</div>
      ${seriesBinding && (node.kind === "voice_reference" || seriesBinding.reuse_image !== false) ? `<span class="series-reuse-badge">${uiText("来自剧集素材库 · v{0}", Number(seriesBinding.revision))}</span>` : ""}
      ${details ? `<div class="production-node-detail">${escapeHtml(details)}</div>` : ""}
      ${runtime.local ? productionNodeLiveHtml(runtime) : ""}
      <div class="production-node-actions">
        ${artifactUrl ? `<a href="${escapeAttr(artifactUrl)}" target="_blank">${uiText("打开产物")}</a>` : ""}
        ${canRetry ? `<button type="button" data-production-retry="${escapeAttr(node.id)}" ${productionRetryButtonAttributes(node, runtimeActive)}>${runtimeActive ? uiText("生成中") : artifact ? uiText("重跑") : uiText("生成")}</button>` : ""}
      </div>
      ${voiceNode ? productionVoiceSlot(voiceNode) : ""}
    </article>
  `;
}

function productionVoiceSlot(node) {
  const record = productionNodeAsset(node) || node.artifacts?.[0];
  const url = record && (mediaUrl(record) || mediaPathUrl(record.path, record));
  const runtime = productionNodeRuntime(node);
  return `
    <section class="production-voice-slot status-${escapeAttr(runtime.status)}" aria-busy="${productionNodeStatusActive(runtime.status)}"
      data-node-id="${escapeAttr(node.id)}" data-node-kind="voice_reference">
      <span class="production-port production-port-input" aria-hidden="true"></span>
      <span class="production-port production-voice-port" aria-hidden="true"></span>
      <header>
        <button type="button" data-production-voice-open aria-label="${escapeAttr(productionNodeLabel(node))}">${uiText("音色")}</button>
        <b data-production-node-status>${escapeHtml(productionStatusLabel(runtime.status))}</b>
      </header>
      ${url ? `<audio controls preload="none" src="${escapeAttr(url)}" aria-label="${escapeAttr(productionNodeLabel(node))}"></audio>` : ""}
    </section>`;
}

function productionPlanNodeCard(node, position = { x: 0, y: 0 }) {
  const plan = state.plan || {};
  const shots = Array.isArray(plan.shots) ? plan.shots : [];
  const intro = normalizeIntroPlan(plan.intro || {}, plan.title || "");
  const duration = shots.reduce((total, shot) => total + (Number(shot.duration_seconds) || 0), 0);
  const assetCount = (plan.subjects?.length || 0) + (plan.scenes?.length || 0) + (plan.props?.length || 0);
  const style = plan.art_style?.base_style || plan.art_style?.visual_description || uiText("视觉风格待定");
  return `
    <article class="production-node production-plan-node status-${escapeAttr(node.status || "unknown")}" data-node-id="${escapeAttr(node.id)}" data-node-kind="plan" style="left:${position.x}px;top:${position.y}px">
      <span class="production-port production-port-input" aria-hidden="true"></span>
      <span class="production-port production-port-output" aria-hidden="true"></span>
      <div class="production-node-head" data-node-drag-handle>
        <span>${uiText("故事策划")}</span>
        <b>${escapeHtml(productionStatusLabel(node.status))}</b>
      </div>
      <div class="production-plan-body">
        <span class="production-plan-kicker">STORY PLAN</span>
        <h3>${escapeHtml(plan.title || uiText("未命名短剧"))}</h3>
        <p>${escapeHtml(clipText(plan.summary || plan.request || uiText("等待生成故事梗概"), 150))}</p>
        <div class="production-plan-hook"><span>${uiText("开场钩子")}</span><b>${escapeHtml(clipText(intro.hook || uiText("待补充片头钩子"), 90))}</b></div>
        <div class="production-plan-style">${escapeHtml(clipText(style, 70))}</div>
        <dl>
          <div><dt>${uiText("分镜")}</dt><dd>${shots.length}</dd></div>
          <div><dt>${uiText("时长")}</dt><dd>${duration ? `${Math.round(duration)}s` : "--"}</dd></div>
          <div><dt>${uiText("资产")}</dt><dd>${assetCount}</dd></div>
        </dl>
      </div>
      <div class="production-node-actions production-plan-actions">
        <button type="button" data-plan-node-open>${uiText("修改 Prompt")}</button>
      </div>
      ${planningProgressSnapshot()?.steps?.length ? `<div class="planning-step-links">${planningProgressSnapshot().steps.map((step, index) => `
        <button type="button" data-planning-step-open="${escapeAttr(step.id)}" ${!step.result ? "disabled" : ""}>${index + 1}. ${escapeHtml(uiText(step.title))}</button>
      `).join("")}</div>` : ""}
    </article>
  `;
}

function refreshProductionEdges() {
  const world = el.panels.workflow?.querySelector(".production-canvas-world");
  if (!world) return;
  const bounds = world.getBoundingClientRect();
  const nodes = new Map([...world.querySelectorAll("[data-node-id]")].map((node) => {
    const box = node.getBoundingClientRect();
    const zoom = state.canvasZoom;
    return [node.dataset.nodeId, {
      left: (box.left - bounds.left) / zoom,
      right: (box.right - bounds.left) / zoom,
      centerY: (box.top + box.height / 2 - bounds.top) / zoom,
    }];
  }));
  world.querySelectorAll(".production-edge, .production-edge-flow, .production-edge-hit").forEach((path) => {
    const source = nodes.get(path.dataset.source);
    const target = nodes.get(path.dataset.target);
    if (!source || !target) return;
    const x1 = source.right;
    const y1 = source.centerY;
    const x2 = target.left;
    const y2 = target.centerY;
    const distance = Math.abs(x2 - x1);
    const bend = Math.max(54, Math.min(260, distance * 0.42));
    const direction = x2 >= x1 ? 1 : -1;
    path.setAttribute("d", `M ${x1} ${y1} C ${x1 + bend * direction} ${y1}, ${x2 - bend * direction} ${y2}, ${x2} ${y2}`);
  });
}

function refreshProductionEdgeStates() {
  const graphNodes = Array.isArray(state.runData?.production_graph?.nodes) ? state.runData.production_graph.nodes : [];
  const byId = new Map(graphNodes.map((node) => [String(node.id), node]));
  const world = el.panels.workflow?.querySelector(".production-canvas-world");
  if (!world) return;
  world.querySelectorAll(".production-edge, .production-edge-flow, .production-edge-hit").forEach((path) => {
    const stateClass = productionEdgeState(byId.get(path.dataset.source), byId.get(path.dataset.target));
    path.classList.remove("is-complete", "is-flowing", "is-blocked", "is-waiting");
    path.classList.add(stateClass);
  });
  refreshProductionEdgeAnimationBudget();
}

function refreshProductionEdgeAnimationBudget() {
  const world = el.panels.workflow?.querySelector(".production-canvas-world");
  if (!world) return;
  const flowing = [...world.querySelectorAll(".production-edge-flow.is-flowing")];
  flowing.forEach((path, index) => path.classList.toggle("is-animated", !document.hidden && index < 6));
}

function scheduleProductionEdgeRefresh() {
  if (state.productionGraphEdgeFrame) return;
  state.productionGraphEdgeFrame = requestAnimationFrame(() => {
    state.productionGraphEdgeFrame = null;
    refreshProductionEdges();
  });
}

function trackProductionGraphGeometry() {
  const world = el.panels.workflow?.querySelector(".production-canvas-world");
  if (!world) return;
  if (typeof ResizeObserver === "function") {
    const observer = new ResizeObserver(scheduleProductionEdgeRefresh);
    observer.observe(world);
    world.querySelectorAll(".production-node").forEach((node) => observer.observe(node));
    state.productionGraphResizeObserver = observer;
  }
  world.querySelectorAll("img, video").forEach((media) => {
    media.addEventListener("load", scheduleProductionEdgeRefresh, { once: true });
    media.addEventListener("loadedmetadata", scheduleProductionEdgeRefresh, { once: true });
  });
}

function bindProductionNodeInteractions(edges) {
  const world = el.panels.workflow?.querySelector(".production-canvas-world");
  if (!world) return;
  let dragging = null;
  let edgeFrame = null;
  const scheduleEdges = () => {
    if (edgeFrame) return;
    edgeFrame = requestAnimationFrame(() => {
      edgeFrame = null;
      refreshProductionEdges();
    });
  };
  world.querySelectorAll(".production-node").forEach((node) => {
    const handle = node.querySelector("[data-node-drag-handle]");
    handle?.addEventListener("pointerdown", (event) => {
      if (event.button !== 0 || event.target.closest("button, a")) return;
      event.preventDefault();
      event.stopPropagation();
      dragging = {
        node,
        pointerId: event.pointerId,
        clientX: event.clientX,
        clientY: event.clientY,
        left: node.offsetLeft,
        top: node.offsetTop,
      };
      node.classList.add("is-dragging");
      handle.setPointerCapture?.(event.pointerId);
    });
    handle?.addEventListener("pointermove", (event) => {
      if (!dragging || dragging.pointerId !== event.pointerId || dragging.node !== node) return;
      const x = Math.max(20, dragging.left + (event.clientX - dragging.clientX) / state.canvasZoom);
      const y = Math.max(80, dragging.top + (event.clientY - dragging.clientY) / state.canvasZoom);
      node.style.left = `${x}px`;
      node.style.top = `${y}px`;
      scheduleEdges();
    });
    const stopDragging = (event) => {
      if (!dragging || dragging.node !== node || dragging.pointerId !== event.pointerId) return;
      node.classList.remove("is-dragging");
      saveProductionGraphNodePosition(node.dataset.nodeId, node.offsetLeft, node.offsetTop);
      dragging = null;
      scheduleEdges();
    };
    handle?.addEventListener("pointerup", stopDragging);
    handle?.addEventListener("pointercancel", stopDragging);
    node.addEventListener("click", (event) => {
      if (event.target.closest("button, a, .production-voice-slot") || node.classList.contains("is-dragging")) return;
      event.stopPropagation();
      highlightProductionDependencyChain(node.dataset.nodeId, edges);
      openProductionNodeInspector(node.dataset.nodeId);
    });
  });
  world.querySelectorAll("[data-production-voice-open]").forEach((button) => {
    button.addEventListener("click", (event) => {
      event.stopPropagation();
      const nodeId = button.closest(".production-voice-slot").dataset.nodeId;
      highlightProductionDependencyChain(nodeId, edges);
      openProductionNodeInspector(nodeId);
    });
  });
  world.addEventListener("click", (event) => {
    if (event.target.closest(".production-node")) return;
    clearProductionDependencyHighlight();
  });
}

function highlightProductionDependencyChain(nodeId, edges) {
  const world = el.panels.workflow?.querySelector(".production-canvas-world");
  if (!world) return;
  const activeNodes = new Set([nodeId]);
  const activeEdges = new Set();
  if (!state.canvasShowAllEdges) {
    edges.forEach((edge, index) => {
      if (edge.source !== nodeId && edge.target !== nodeId) return;
      activeEdges.add(index);
      activeNodes.add(edge.source);
      activeNodes.add(edge.target);
    });
  }
  const upstreamQueue = state.canvasShowAllEdges ? [nodeId] : [];
  while (upstreamQueue.length) {
    const current = upstreamQueue.shift();
    edges.forEach((edge, index) => {
      if (edge.target === current && !activeNodes.has(edge.source)) {
        activeNodes.add(edge.source);
        activeEdges.add(index);
        upstreamQueue.push(edge.source);
      } else if (edge.target === current) {
        activeEdges.add(index);
      }
    });
  }
  const downstreamSeen = new Set([nodeId]);
  const downstreamQueue = state.canvasShowAllEdges ? [nodeId] : [];
  while (downstreamQueue.length) {
    const current = downstreamQueue.shift();
    edges.forEach((edge, index) => {
      if (edge.source === current && !downstreamSeen.has(edge.target)) {
        downstreamSeen.add(edge.target);
        activeNodes.add(edge.target);
        activeEdges.add(index);
        downstreamQueue.push(edge.target);
      } else if (edge.source === current) {
        activeEdges.add(index);
      }
    });
  }
  world.classList.add("has-node-selection");
  world.querySelectorAll("[data-node-id]").forEach((node) => {
    const voiceSlot = node.querySelector(":scope > .production-voice-slot");
    node.classList.toggle("is-selected", node.dataset.nodeId === nodeId);
    node.classList.toggle("is-connected", activeNodes.has(node.dataset.nodeId) || activeNodes.has(voiceSlot?.dataset.nodeId));
  });
  world.querySelectorAll(".production-edge, .production-edge-hit").forEach((path) => {
    path.classList.toggle("is-active", activeEdges.has(Number(path.dataset.edgeIndex)));
  });
}

function clearProductionDependencyHighlight() {
  state.planningStepSelection = null;
  el.emptyState?.querySelector(".production-node-inspector")?.classList.remove("is-open");
  const world = el.panels.workflow?.querySelector(".production-canvas-world");
  if (!world) return;
  world.classList.remove("has-node-selection");
  world.querySelectorAll(".is-selected, .is-connected, .production-edge.is-active, .production-edge-hit.is-active").forEach((item) => {
    item.classList.remove("is-selected", "is-connected", "is-active");
  });
  world.querySelector(".production-edge-menu")?.remove();
  world.querySelectorAll(".production-edge.is-selected").forEach((path) => path.classList.remove("is-selected"));
  el.panels.workflow?.querySelector(".production-node-inspector")?.classList.remove("is-open");
  state.selectedProductionNodeId = "";
}

function productionNodeAsset(node) {
  if (!node) return null;
  const kindMap = {
    subject: "subject", prop: "prop", scene: "scene", storyboard: "storyboard", cover: "cover",
    clip: "clip", quality_gate: "clip", visual_quality_gate: "clip",
    voice_reference: "voice_reference", intro: "intro_clip", audio: "background_music",
    final_video: "final_video",
  };
  const assetKind = kindMap[node.kind];
  if (!assetKind) return null;
  const candidates = allAssets(state.runData).filter((asset) => asset.kind === assetKind);
  const artifactPaths = (Array.isArray(node.artifacts) ? node.artifacts : [])
    .map((artifact) => runRelativeMediaPath(artifact?.path))
    .filter(Boolean);
  const pathMatch = candidates.find((asset) => artifactPaths.includes(runRelativeMediaPath(asset.path || asset.url)));
  if (pathMatch) return pathMatch;
  if (node.kind === "voice_reference" && node.metadata?.subject_id) {
    const subjectMatch = candidates.find((asset) => (
      String(asset.subject_id || "") === String(node.metadata.subject_id)
    ));
    if (subjectMatch) return subjectMatch;
  }
  const nodeId = String(node.id || "").split(":").slice(1).join(":");
  const identityMatch = candidates.find((asset) => {
    return String(asset.id || asset.name || "") === String(node.shot_id || nodeId);
  });
  if (identityMatch) return identityMatch;
  if (["cover", "intro", "bgm", "final"].includes(String(node.id || ""))) {
    return candidates.slice().sort((left, right) => Number(right.mtime || 0) - Number(left.mtime || 0))[0] || null;
  }
  return null;
}

function openProductionNodeInspector(nodeId) {
  state.planningStepSelection = null;
  const graphNodes = Array.isArray(state.runData?.production_graph?.nodes) ? state.runData.production_graph.nodes : [];
  const node = graphNodes.find((item) => item.id === nodeId);
  const inspector = el.panels.workflow?.querySelector(".production-node-inspector");
  if (!node || !inspector) return;
  inspector.classList.remove("is-planning-step");
  state.selectedProductionNodeId = nodeId;
  if (node.kind === "plan") {
    openProductionPlanInspector(node, inspector);
    return;
  }
  inspector.classList.remove("is-plan");
  const asset = productionNodeAsset(node);
  const artifact = asset || (Array.isArray(node.artifacts) ? node.artifacts[0] : null);
  const prompt = String(asset?.prompt || artifact?.prompt || node.metadata?.video_prompt || node.metadata?.image_prompt || "").trim();
  const savedPreview = String(asset?.prompt_preview || artifact?.prompt_preview || "").trim();
  const flashbackCount = state.runData?.intro?.generated_beats?.length || 0;
  const promptPreview = savedPreview && node.kind === "intro"
    ? flashbackCount
      ? uiText("{0} 个动态闪回{1}", flashbackCount, uiText(" + 标题落版"))
      : uiText("动态闪回 + 标题落版")
    : savedPreview;
  const contextIr = asset?.context_ir || artifact?.context_ir || null;
  const promptCompiler = asset?.prompt_compiler || artifact?.prompt_compiler || null;
  const compilerMode = String(promptCompiler?.mode || "").toLowerCase();
  const introComposition = node.kind === "intro"
    ? renderIntroCompositionDetails(state.runData?.intro || asset || {})
    : "";
  const promptLabels = node.kind === "voice_reference"
    ? { preview: uiText("角色音色设定"), actual: uiText("ElevenLabs Voice Design 实际 Prompt") }
    : node.kind === "audio"
      ? { preview: uiText("音乐方向"), actual: uiText("ElevenLabs Music 实际 Prompt") }
      : node.kind === "clip"
        ? {
            preview: uiText("格式预览（未用于当前片段）"),
            actual: compilerMode === "gpt"
              ? uiText("GPT-5.6 Context-IR 蒸馏编译 / 模型实际 Prompt")
              : compilerMode === "local"
                ? uiText("本地 H3 Prompt 编译器 / 模型实际 Prompt")
                : contextIr
                ? uiText("官方 H3-Context-IR / 模型实际 Prompt")
                : uiText("本次实际 I2V Prompt"),
          }
        : { preview: uiText("生成摘要"), actual: uiText("模型实际 Prompt") };
  let previewClip = null;
  if (node.kind === "clip" && productionRetryMissingInput(node)) previewClip = node;
  if (node.kind === "storyboard") {
    previewClip = state.runData?.production_graph?.nodes?.find((clip) =>
      clip.id === `clip:${node.shot_id}` && clip.status !== "complete");
  }
  const canRetry = Boolean(productionNodeRetryEndpoint(node)) && previewClip !== node;
  const canDelete = ["subject", "prop", "scene", "storyboard"].includes(node.kind);
  const canReferenceImages = ["subject", "prop", "scene", "storyboard"].includes(node.kind);
  const mediaRecord = asset || artifact;
  const mediaType = mediaRecord?.media_type || (["clip", "intro", "final_video"].includes(node.kind) ? "video" : node.kind === "audio" || node.kind === "voice_reference" ? "audio" : "image");
  const mediaSource = mediaRecord ? mediaUrl(mediaRecord) || mediaPathUrl(mediaRecord.path) : "";
  const preview = mediaSource && mediaType === "image"
    ? `<img src="${escapeAttr(mediaSource)}" alt="">`
    : mediaSource && mediaType === "video"
      ? `<video class="production-inspector-media" controls preload="metadata" src="${escapeAttr(mediaSource)}"></video>`
      : mediaSource && mediaType === "audio"
        ? `<div class="production-inspector-audio"><span>${escapeHtml(productionKindLabel(node.kind))}</span><audio controls preload="metadata" src="${escapeAttr(mediaSource)}"></audio></div>`
        : `<div class="production-inspector-mark">${escapeHtml(productionKindLabel(node.kind))}</div>`;
  const metadata = node.metadata && typeof node.metadata === "object" ? node.metadata : {};
  const dialogueText = Array.isArray(metadata.dialogues)
    ? metadata.dialogues.map((line) => `${speakerDisplayName(line.speaker)}：${line.text || ""}`).filter(Boolean).join("\n")
    : "";
  const runtime = productionNodeRuntime(node);
  const runtimeActive = productionNodeStatusActive(runtime.status);
  inspector.innerHTML = `
    <div class="production-inspector-head">
      <div><span>${escapeHtml(productionKindLabel(node.kind))}</span><strong>${escapeHtml(productionNodeLabel(node))}</strong></div>
      <button type="button" data-inspector-close aria-label="${uiText("关闭详情")}">×</button>
    </div>
    ${preview}
    <dl class="production-inspector-meta">
      <div><dt>${uiText("状态")}</dt><dd data-inspector-node-status>${escapeHtml(productionStatusLabel(runtime.status))}</dd></div>
      <div><dt>${uiText("节点")}</dt><dd>${escapeHtml(node.id)}</dd></div>
      ${node.shot_id ? `<div><dt>${uiText("分镜")}</dt><dd>${escapeHtml(node.shot_id)}</dd></div>` : ""}
      ${artifact?.path ? `<div><dt>${uiText("文件")}</dt><dd title="${escapeAttr(artifact.path)}">${escapeHtml(artifact.path.split("/").pop())}</dd></div>` : ""}
      ${metadata.duration_seconds ? `<div><dt>${uiText("时长")}</dt><dd>${escapeHtml(String(metadata.duration_seconds))}s</dd></div>` : ""}
      ${metadata.perspective ? `<div><dt>${uiText("视角")}</dt><dd>${escapeHtml(metadata.perspective)}</dd></div>` : ""}
      ${promptCompiler?.status ? `<div><dt>${uiText("Prompt 编译")}</dt><dd>${escapeHtml(promptCompiler.status)}</dd></div>` : ""}
      ${contextIr?.status ? `<div><dt>Context-IR</dt><dd>${escapeHtml(contextIr.status)}</dd></div>` : ""}
      ${contextIr?.task_id ? `<div><dt>${uiText("IR 任务")}</dt><dd title="${escapeAttr(contextIr.task_id)}">${escapeHtml(contextIr.task_id)}</dd></div>` : ""}
    </dl>
    ${runtime.local ? productionNodeLiveHtml(runtime, true) : ""}
    ${metadata.plot_description ? `<div class="production-inspector-script"><span>${uiText("情节")}</span><p>${escapeHtml(metadata.plot_description)}</p></div>` : ""}
    ${dialogueText ? `<div class="production-inspector-script"><span>${uiText("对白")}</span><pre>${escapeHtml(dialogueText)}</pre></div>` : ""}
    ${promptPreview ? `<details class="production-inspector-prompt"><summary>${escapeHtml(promptLabels.preview)}</summary><pre>${escapeHtml(promptPreview)}</pre></details>` : ""}
    ${prompt ? `<details class="production-inspector-prompt" open><summary>${escapeHtml(promptLabels.actual)}</summary><pre>${escapeHtml(prompt)}</pre></details>` : ""}
    ${introComposition}
    ${canRetry ? `
      <section class="production-node-regenerate">
        <label><span>${uiText("生成 Prompt（只有手动修改时才覆盖，否则使用最新设定）")}</span><textarea data-node-prompt rows="12" placeholder="${uiText("留空时由 pipeline 根据当前节点重新构建")}">${escapeHtml(prompt)}</textarea></label>
        <label><span>${uiText("追加修改要求（附加到 Prompt 末尾，可选）")}</span><textarea data-node-instruction rows="3" placeholder="${uiText("例如：保持角色身份，只把镜头拉近并增强焦急表情")}"></textarea></label>
        ${["subject", "prop", "scene", "storyboard"].includes(node.kind) ? `<label class="check-row"><input data-node-use-current type="checkbox" checked><span>${uiText("参考当前图片，尽量保持身份、风格和构图")}</span></label>` : ""}
        ${canReferenceImages ? `
          <div class="node-extra-references">
            <span class="subtle">${uiText("额外参考图（仅用于本次生成，不会替换当前图片）")}</span>
            <div class="node-reference-picker">
              <button type="button" data-node-choose-references>${uiText("选择参考图")}</button>
              <input data-node-references type="file" accept="image/*" multiple hidden>
              <span class="subtle" data-node-reference-count role="status"></span>
            </div>
          </div>` : ""}
      </section>
    ` : ""}
    <div class="production-inspector-actions">
      ${previewClip ? `<button class="${canRetry ? "" : "primary"}" type="button" data-inspector-preview data-production-start ${runtimeActive || productionStartBlocked() ? "disabled" : ""}>${uiText("试做本镜")}</button>` : ""}
      ${canRetry ? `<button class="primary production-regenerate-node" type="button" data-inspector-retry ${productionRetryButtonAttributes(node, runtimeActive)}>${runtimeActive ? uiText("正在生成") : mediaRecord ? uiText("重新生成") : uiText("生成")}</button>` : ""}
      <div class="production-inspector-utilities">
        ${artifact?.path ? `<a href="${escapeAttr(asset ? mediaUrl(asset) : mediaPathUrl(artifact.path))}" target="_blank" title="${uiText("在新窗口打开原文件")}"><span aria-hidden="true">↗</span> ${uiText("打开")}</a>` : ""}
        ${asset ? `<button type="button" data-inspector-asset title="${uiText("查看素材版本与完整详情")}">${uiText("版本")}</button>` : ""}
        ${canDelete ? `<button class="production-delete-node" type="button" data-inspector-delete title="${uiText("删除节点")}" aria-label="${uiText("删除节点")}"><span aria-hidden="true">×</span></button>` : ""}
      </div>
    </div>
  `;
  inspector.classList.add("is-open");
  inspector.querySelector("[data-inspector-close]")?.addEventListener("click", clearProductionDependencyHighlight);
  inspector.querySelector("[data-inspector-preview]")?.addEventListener("click", () => guard(() => retryProductionNode(previewClip.id, { preview: true })));
  inspector.querySelector("[data-inspector-asset]")?.addEventListener("click", () => {
    state.selectedAssetKey = assetKey(asset);
    renderAssets();
    setTab("assets");
  });
  const referenceInput = inspector.querySelector("[data-node-references]");
  inspector.querySelector("[data-node-choose-references]")?.addEventListener("click", () => referenceInput.click());
  referenceInput?.addEventListener("change", () => {
    const count = Math.min(referenceInput.files.length, 6);
    inspector.querySelector("[data-node-reference-count]").textContent = count
      ? uiText("已选择 {0} 张参考图", count) : "";
  });
  inspector.querySelector("[data-inspector-retry]")?.addEventListener("click", () => guard(async () => {
    const project = projectContext();
    const editedPrompt = inspector.querySelector("[data-node-prompt]")?.value.trim() || "";
    const files = [...(referenceInput?.files || [])].slice(0, 6);
    const referenceImages = await Promise.all(files.map(async (file) => ({
      name: file.name,
      data_url: await readFileAsDataUrl(file),
    })));
    if (!isCurrentProject(project)) return;
    return retryProductionNode(node.id, {
      promptOverride: editedPrompt && editedPrompt !== prompt ? editedPrompt : "",
      instruction: inspector.querySelector("[data-node-instruction]")?.value.trim() || "",
      useCurrent: inspector.querySelector("[data-node-use-current]")?.checked !== false,
      referenceImages,
    });
  }));
  inspector.querySelector("[data-inspector-delete]")?.addEventListener("click", () => {
    guard(() => deleteProductionNode(node));
  });
  syncProductionStartControls();
}

function renderIntroCompositionDetails(source) {
  const intro = source && typeof source === "object" ? source : {};
  const beats = Array.isArray(intro.generated_beats) ? intro.generated_beats : [];
  const titleBeat = intro.title_beat && typeof intro.title_beat === "object" ? intro.title_beat : {};
  const narrationText = String(intro.narration_text || displayIntroNarration(intro)).trim();
  const narrationRequest = String(intro.narration_request_text || intro.narration_prompt || intro.intro_audio?.prompt || "").trim();
  const narrationDelivery = Array.isArray(intro.narration_delivery) ? intro.narration_delivery : [];
  const narrationStyle = intro.narration_style && typeof intro.narration_style === "object" ? intro.narration_style : {};
  const narrationVoiceBrief = String(intro.narration_voice_brief || "").trim();
  const narrationVoicePrompt = String(intro.narration_voice_design_prompt || "").trim();
  const narrationVoiceId = String(intro.narration_voice_id || "").trim();
  const narrationVoiceSelection = String(intro.narration_voice_selection || "").trim();
  const narrationDirection = [
    narrationDelivery.length ? uiText("表演标签：{0}", narrationDelivery.join(" / ")) : "",
    Object.keys(narrationStyle).length ? uiText("语音设置：{0}", JSON.stringify(narrationStyle, null, 2)) : "",
  ].filter(Boolean).join("\n");
  const audio = intro.intro_audio;
  if (!beats.length && !titleBeat.i2v_prompt && !narrationText && !narrationRequest && !audio) return "";
  return `
    <section class="production-intro-composition">
      <div class="production-intro-composition-head">
        <strong>${uiText("片头编排")}</strong>
        <span>${uiText("{0} 个动态闪回{1}", beats.length, titleBeat.i2v_prompt ? uiText(" + 标题落版") : "")}</span>
      </div>
      ${audio ? `<div class="production-intro-audio"><span>${uiText("片头旁白音频")}</span><audio controls preload="metadata" src="${escapeAttr(mediaUrl(audio))}"></audio></div>` : ""}
      ${narrationText ? `<details class="production-inspector-prompt" open><summary>${uiText("旁白正文")}</summary><pre>${escapeHtml(narrationText)}</pre></details>` : ""}
      ${narrationVoiceBrief || narrationVoicePrompt || narrationVoiceId ? `
        <details class="production-inspector-prompt">
          <summary>${uiText("旁白音色 · ElevenLabs Voice Design")}</summary>
          ${narrationVoiceSelection ? `<div class="intro-prompt-label">${uiText("选择方式：{0}", escapeHtml(narrationVoiceSelection))}</div>` : ""}
          ${narrationVoiceId ? `<div class="intro-prompt-label">voice_id：${escapeHtml(narrationVoiceId)}</div>` : ""}
          ${narrationVoiceBrief ? `<div class="intro-prompt-label">${uiText("Agent 选角描述")}</div><pre>${escapeHtml(narrationVoiceBrief)}</pre>` : ""}
          ${narrationVoicePrompt ? `<div class="intro-prompt-label">${uiText("Voice Design 实际 Prompt")}</div><pre>${escapeHtml(narrationVoicePrompt)}</pre>` : ""}
        </details>
      ` : ""}
      ${narrationDirection ? `<details class="production-inspector-prompt"><summary>${uiText("旁白表演方向")}</summary><pre>${escapeHtml(narrationDirection)}</pre></details>` : ""}
      ${narrationRequest ? `<details class="production-inspector-prompt"><summary>${uiText("ElevenLabs 实际输入（标签 + 正文）")}</summary><pre>${escapeHtml(narrationRequest)}</pre></details>` : ""}
      ${beats.map((beat, index) => `
        <details class="production-inspector-prompt">
          <summary>${uiText("闪回 {0} · {1}", index + 1, escapeHtml(beat.id || `beat_${index + 1}`))}</summary>
          ${beat.keyframe_record ? `<img class="production-intro-keyframe" src="${escapeAttr(mediaUrl(beat.keyframe_record))}" alt="">` : ""}
          ${beat.image_prompt ? `<div class="intro-prompt-label">${uiText("首帧图片实际 Prompt")}</div><pre>${escapeHtml(beat.image_prompt)}</pre>` : ""}
          ${beat.i2v_prompt ? `<div class="intro-prompt-label">${String(beat.prompt_compiler?.mode || "").toLowerCase() === "gpt" ? uiText("GPT-5.6 蒸馏编译 / H3 实际 I2V Prompt") : String(beat.prompt_compiler?.mode || "").toLowerCase() === "local" ? uiText("本地编译 / H3 实际 I2V Prompt") : uiText("H3 实际 I2V Prompt")}</div><pre>${escapeHtml(beat.i2v_prompt)}</pre>` : ""}
          <div class="production-intro-links">
            ${beat.keyframe_record ? `<a href="${escapeAttr(mediaUrl(beat.keyframe_record))}" target="_blank" rel="noopener">${uiText("打开首帧")}</a>` : ""}
            ${beat.video_record ? `<a href="${escapeAttr(mediaUrl(beat.video_record))}" target="_blank" rel="noopener">${uiText("打开闪回视频")}</a>` : ""}
            ${beat.image_prompt_url ? `<a href="${escapeAttr(mediaUrl({ url: beat.image_prompt_url }))}" target="_blank" rel="noopener">${uiText("图片 Prompt 文件")}</a>` : ""}
            ${beat.i2v_prompt_url ? `<a href="${escapeAttr(mediaUrl({ url: beat.i2v_prompt_url }))}" target="_blank" rel="noopener">${uiText("I2V Prompt 文件")}</a>` : ""}
          </div>
        </details>
      `).join("")}
      ${titleBeat.i2v_prompt ? `
        <details class="production-inspector-prompt">
          <summary>${uiText("标题落版实际 I2V Prompt")}</summary>
          <pre>${escapeHtml(titleBeat.i2v_prompt)}</pre>
          ${titleBeat.i2v_prompt_url ? `<a href="${escapeAttr(mediaUrl({ url: titleBeat.i2v_prompt_url }))}" target="_blank" rel="noopener">${uiText("打开 Prompt 文件")}</a>` : ""}
        </details>
      ` : ""}
    </section>
  `;
}

function removeAssetIds(record, keys, id) {
  for (const key of keys) {
    if (Array.isArray(record?.[key])) record[key] = record[key].filter((value) => value !== id);
  }
}

function linkShotAsset(shot, kind, id) {
  const field = kind === "subject" ? "subjects" : "props";
  const opening = shot.visual_directive?.opening_frame;
  const openingIds = kind === "subject" ? opening?.subject_ids : opening?.prop_ids;
  if (!Array.isArray(shot[field])) shot[field] = [];
  const selected = shot[field];
  const added = !selected.includes(id);
  if (added) selected.push(id);
  if (!Array.isArray(openingIds) || openingIds.includes(id)) return added;
  openingIds.push(id);
  if (kind === "subject") removeAssetIds(opening, ["offscreen_subject_ids", "absent_subject_ids"], id);
  return true;
}

function unlinkShotAsset(shot, kind, id) {
  const visual = shot.visual_directive;
  const opening = visual?.opening_frame;
  const spatial = visual?.spatial_state;
  const field = kind === "subject" ? "subjects" : "props";
  removeAssetIds(shot, [field], id);
  for (const beat of shot.montage_beats || []) {
    removeAssetIds(beat, [field, kind === "subject" ? "visible_subject_ids" : "visible_prop_ids"], id);
  }
  if (kind === "subject") {
    removeAssetIds(visual, ["visible_subject_ids", "audio_only_subject_ids"], id);
    removeAssetIds(opening, ["subject_ids", "offscreen_subject_ids", "absent_subject_ids"], id);
    removeAssetIds(opening?.composition, ["support_subject_ids"], id);
    if (Array.isArray(opening?.subject_visibility)) {
      opening.subject_visibility = opening.subject_visibility.filter((entry) => entry.subject_id !== id);
    }
    for (const record of [
      visual?.subject_forms, visual?.performance_states, opening?.subject_forms, opening?.subject_states,
      spatial?.opening_positions, spatial?.ending_positions, spatial?.subject_visibility, spatial?.surrounding_subjects,
    ]) {
      if (record && !Array.isArray(record)) delete record[id];
    }
    if (Array.isArray(spatial?.opening_handoffs)) {
      spatial.opening_handoffs = spatial.opening_handoffs.filter((entry) => entry.subject_id !== id);
    }
  } else {
    removeAssetIds(visual, ["visible_prop_ids"], id);
    removeAssetIds(opening, ["prop_ids"], id);
    removeAssetIds(opening?.composition, ["support_prop_ids"], id);
    if (opening?.prop_states) delete opening.prop_states[id];
  }
  if (spatial?.opening_facts) delete spatial.opening_facts[id];
  if (spatial?.ending_facts) delete spatial.ending_facts[id];
}

async function deleteProductionNode(node) {
  if (!state.plan || !state.runId || !node) return;
  const kind = String(node.kind || "");
  const project = projectContext();
  const entityId = kind === "storyboard"
    ? String(node.shot_id || node.id.split(":").slice(1).join(":"))
    : String(node.id || "").split(":").slice(1).join(":");
  const previousPlan = cloneJson(state.plan);
  const previousDirty = state.planDirty;
  const previousShot = state.selectedShot;
  let message = "";

  if (kind === "subject") {
    if ((state.plan.subjects || []).length <= 1) throw uiError("策划至少需要保留一个角色");
    const subject = state.plan.subjects.find((item) => String(item.id) === entityId);
    if (!subject) return;
    const affected = (state.plan.shots || []).filter((shot) => (shot.subjects || []).includes(entityId));
    message = affected.length
      ? uiText("删除角色“{0}”并从 {1} 个分镜解除出镜关联？角色本人说出的台词也会删除。", subject.name || entityId, affected.length)
      : uiText("删除角色“{0}”？", subject.name || entityId);
    if (!window.confirm(message)) return;
    state.plan.subjects = state.plan.subjects.filter((item) => String(item.id) !== entityId);
    if (state.plan.voice_cast && typeof state.plan.voice_cast === "object") delete state.plan.voice_cast[entityId];
    (state.plan.shots || []).forEach((shot) => {
      unlinkShotAsset(shot, kind, entityId);
      shot.dialogues = (shot.dialogues || []).filter((line) => ![entityId, subject.name].includes(String(line?.speaker || "")));
    });
    for (const beat of state.plan.intro?.beats || []) {
      removeAssetIds(beat, ["subject_ids"], entityId);
      if (beat.action_subject_id === entityId) beat.action_subject_id = "";
      for (const [propId, holder] of Object.entries(beat.prop_holders || {})) {
        if (holder === entityId) delete beat.prop_holders[propId];
      }
    }
  } else if (kind === "prop") {
    const prop = (state.plan.props || []).find((item) => String(item.id) === entityId);
    if (!prop) return;
    const affected = (state.plan.shots || []).filter((shot) => (shot.props || []).includes(entityId));
    message = affected.length
      ? uiText("删除道具“{0}”并从 {1} 个分镜解除关联？", prop.name || entityId, affected.length)
      : uiText("删除道具“{0}”？", prop.name || entityId);
    if (!window.confirm(message)) return;
    state.plan.props = state.plan.props.filter((item) => String(item.id) !== entityId);
    for (const shot of state.plan.shots || []) unlinkShotAsset(shot, kind, entityId);
    const sceneReferenceFields = ["referenced_prop_ids", "independent_prop_ids"];
    for (const scene of state.plan.scenes || []) {
      for (const record of [scene, scene.visual_spec, state.plan.scene_generation_overrides?.[scene.id]]) {
        removeAssetIds(record, sceneReferenceFields, entityId);
      }
    }
    for (const beat of state.plan.intro?.beats || []) {
      removeAssetIds(beat, ["action_prop_ids"], entityId);
      if (beat.prop_holders) delete beat.prop_holders[entityId];
    }
  } else if (kind === "scene") {
    if ((state.plan.scenes || []).length <= 1) throw uiError("策划至少需要保留一个场景");
    const scene = state.plan.scenes.find((item) => String(item.id) === entityId);
    if (!scene) return;
    const affected = (state.plan.shots || []).filter((shot) => String(shot.scene_id) === entityId);
    if (affected.length) {
      throw uiError("场景“{0}”仍被 {1} 个分镜使用，请先为这些分镜连接其他场景", scene.name || entityId, affected.length);
    }
    if (!window.confirm(uiText("删除场景“{0}”？", scene.name || entityId))) return;
    state.plan.scenes = state.plan.scenes.filter((item) => String(item.id) !== entityId);
  } else if (kind === "storyboard") {
    if ((state.plan.shots || []).length <= 1) throw uiError("策划至少需要保留一个分镜");
    const shotIndex = state.plan.shots.findIndex((item) => String(item.id) === entityId);
    if (shotIndex < 0) return;
    const shot = state.plan.shots[shotIndex];
    if (!window.confirm(uiText("删除分镜“{0}”及其分镜图、片段和 QA 派生节点？", shot.title || entityId))) return;
    state.plan.shots.splice(shotIndex, 1);
    state.selectedShot = Math.max(0, Math.min(state.selectedShot, state.plan.shots.length - 1));
    if (state.plan.intro && typeof state.plan.intro === "object") {
      if (Array.isArray(state.plan.intro.flashback_shot_ids)) {
        state.plan.intro.flashback_shot_ids = state.plan.intro.flashback_shot_ids.filter((id) => String(id) !== entityId);
      }
      if (String(state.plan.intro.cold_open_shot_id || "") === entityId) {
        state.plan.intro.cold_open_shot_id = String(state.plan.shots[0]?.id || "");
      }
    }
  } else {
    throw uiError("这个节点由 pipeline 自动生成，不能单独删除；请删除或修改它的上游策划节点");
  }

  markPlanDirty();
  const deletionVersion = state.planVersion;
  state.selectedProductionNodeId = "";
  el.panels.workflow?.querySelector(".production-node-inspector")?.classList.remove("is-open");
  setStatus(uiText("正在删除节点并更新依赖"));
  try {
    await savePlan();
    setStatus(uiText("节点已删除，相关下游节点已重新计算"));
  } catch (error) {
    if (!isCurrentProject(project)) return;
    if (state.planVersion === deletionVersion) {
      state.plan = previousPlan;
      state.selectedShot = previousShot;
      state.planDirty = previousDirty;
      state.planSaveStatus = previousDirty ? "error" : "saved";
      updatePlanSaveUi();
      renderEditor();
    }
    throw error;
  }
}

function openProductionPlanInspector(node, inspector) {
  const plan = state.plan || {};
  const request = String(plan.original_request || plan.request || "").trim();
  const shots = Array.isArray(plan.shots) ? plan.shots : [];
  const shotCount = shots.length || Number(el.shotCount?.value || 0);
  const scriptRows = shots.map((shot, index) => {
    const dialogue = Array.isArray(shot.dialogues)
      ? shot.dialogues.map((line) => `${speakerDisplayName(line.speaker)}：${line.text || ""}`).filter(Boolean).join(" / ")
      : "";
    const visual = shot.visual_directive || {};
    return `
      <button type="button" class="production-script-row" data-plan-shot-index="${index}">
        <b>${String(index + 1).padStart(2, "0")}</b>
        <span><strong>${escapeHtml(shot.title || shot.id || uiText("分镜 {0}", index + 1))}</strong><em>${escapeHtml(clipText(shot.description || "", 90))}</em></span>
        <span><i>${escapeHtml(visual.shot_size || uiText("景别待定"))}</i><em>${escapeHtml(clipText(dialogue || shot.narration || uiText("无台词"), 100))}</em></span>
      </button>
    `;
  }).join("");
  inspector.classList.add("is-plan");
  inspector.innerHTML = `
    <div class="production-inspector-head">
      <div><span>${uiText("故事策划")}</span><strong>${escapeHtml(plan.title || node.label || uiText("策划"))}</strong></div>
      <button type="button" data-inspector-close aria-label="${uiText("关闭详情")}">×</button>
    </div>
    <div class="production-plan-inspector">
      <label><span>${uiText("输入 Prompt")}</span><textarea data-plan-prompt rows="15">${escapeHtml(request)}</textarea></label>
      <label class="production-plan-count"><span>${uiText("目标分镜数")}</span><input data-plan-shot-count type="number" min="1" max="120" value="${escapeAttr(String(shotCount || 30))}"></label>
    </div>
    <section class="production-script-table">
      <div class="production-script-table-head"><span>${uiText("完整分镜表")}</span><b>${uiText("{0} 镜", shots.length)}</b></div>
      <div class="production-script-table-rows">${scriptRows || `<p>${uiText("等待分镜生成")}</p>`}</div>
    </section>
    <div class="production-inspector-actions">
      <button type="button" data-plan-overview>${uiText("查看完整策划")}</button>
      <button class="primary" type="button" data-production-start data-plan-regenerate>${uiText("重新生成策划")}</button>
    </div>
  `;
  inspector.classList.add("is-open");
  inspector.querySelector("[data-inspector-close]")?.addEventListener("click", clearProductionDependencyHighlight);
  inspector.querySelector("[data-plan-overview]")?.addEventListener("click", () => setTab("overview"));
  inspector.querySelectorAll("[data-plan-shot-index]").forEach((row) => {
    row.addEventListener("click", () => {
      state.selectedShot = Number(row.dataset.planShotIndex || 0);
      renderShots();
      setTab("shots");
    });
  });
  inspector.querySelector("[data-plan-regenerate]")?.addEventListener("click", () => {
    const prompt = inspector.querySelector("[data-plan-prompt]")?.value.trim() || "";
    const count = Number(inspector.querySelector("[data-plan-shot-count]")?.value || 0);
    guard(() => regeneratePlanFromNode(prompt, count));
  });
  syncProductionStartControls();
}

async function regeneratePlanFromNode(request, shotCount) {
  if (!request || !state.runId) {
    setStatus(() => uiText("请输入策划 Prompt"), true);
    return;
  }
  const agentContext = currentAgentWatchContext();
  const project = projectContext();
  return submitProjectGeneration(project, async () => {
    const payload = {
      ...basePayload(),
      request,
      reply_language: uiLanguage,
      run_id: state.runId,
      shot_count: Number.isFinite(shotCount) && shotCount > 0 ? shotCount : (state.plan?.shots?.length || 30),
    };
    el.runId.value = state.runId;
    el.shotCount.value = String(payload.shot_count);
    setStatus(uiText("正在重新生成策划"));
    const data = await postProjectJob("/api/plan", payload);
    if (isCurrentProject(project)) watchJob(data?.job_id, agentContext, project.runId);
  });
}

function renderAgentSkills() {
  if (!el.agentSkills) return;
  const plannedSkills = Array.isArray(state.plan?.creative_skills)
    ? state.plan.creative_skills.map((item) => String(item?.name || item?.id || "").trim()).filter(Boolean)
    : [];
  el.agentSkills.classList.toggle("hidden", !plannedSkills.length);
  el.agentSkills.innerHTML = plannedSkills.slice(0, 5).map((skill) => `<span class="agent-skill">${escapeHtml(skill)}</span>`).join("");
}

function bindProductionEdgeInteractions(edges, byId) {
  const world = el.panels.workflow?.querySelector(".production-canvas-world");
  if (!world) return;
  world.querySelectorAll(".production-edge-hit").forEach((path) => {
    path.addEventListener("click", (event) => {
      event.preventDefault();
      event.stopPropagation();
      const edge = edges[Number(path.dataset.edgeIndex)];
      if (!edge) return;
      world.querySelector(".production-edge-menu")?.remove();
      world.querySelectorAll(".production-edge.is-selected").forEach((item) => item.classList.remove("is-selected"));
      world.querySelector(`.production-edge[data-edge-index="${path.dataset.edgeIndex}"]`)?.classList.add("is-selected");
      const source = byId.get(edge.source);
      const target = byId.get(edge.target);
      const point = path.getPointAtLength(path.getTotalLength() / 2);
      const removable = productionEdgeCanDisconnect(source, target);
      const menu = document.createElement("div");
      menu.className = "production-edge-menu";
      menu.style.left = `${point.x}px`;
      menu.style.top = `${point.y}px`;
      menu.innerHTML = `
        <span>${escapeHtml(source?.label || edge.source)} → ${escapeHtml(target?.label || edge.target)}</span>
        <b>${escapeHtml(edge.relation || "depends")}</b>
        ${removable ? `<button type="button">${uiText("移除关联")}</button>` : `<em>${source?.kind === "scene" ? uiText("场景为必填，可拖入新场景替换") : uiText("系统执行边不可移除")}</em>`}
      `;
      menu.addEventListener("click", (menuEvent) => menuEvent.stopPropagation());
      menu.querySelector("button")?.addEventListener("click", () => guard(() => disconnectProductionNodes(edge.source, edge.target, menu.querySelector("button"))));
      world.appendChild(menu);
    });
  });
}

function productionEdgeCanDisconnect(source, target) {
  return ["subject", "prop"].includes(String(source?.kind || "")) && target?.kind === "storyboard";
}

async function disconnectProductionNodes(sourceNodeId, targetNodeId, actionButton = null) {
  if (!state.plan || !state.runId) return;
  const project = projectContext();
  const graphNodes = Array.isArray(state.runData?.production_graph?.nodes) ? state.runData.production_graph.nodes : [];
  const source = graphNodes.find((node) => node.id === sourceNodeId);
  const target = graphNodes.find((node) => node.id === targetNodeId);
  const shot = state.plan.shots?.find((item) => String(item.id) === String(target?.shot_id));
  if (!productionEdgeCanDisconnect(source, target) || !shot) return;
  const assetId = String(source.id || "").split(":").slice(1).join(":");
  if (actionButton) {
    actionButton.disabled = true;
    actionButton.textContent = uiText("正在移除");
  }
  setProductionNodeJobState(target.id, { status: "submitting", message: uiText("正在移除 {0} 的关联", source.label || assetId) });
  unlinkShotAsset(shot, source.kind, assetId);
  if (shot.visual_directive?.opening_frame) delete shot.visual_directive.opening_frame.image_prompt;
  markPlanDirty();
  setStatus(uiText("正在移除 {0} → {1}", source.label || assetId, target.label || target.shot_id));
  try {
    await savePlan();
    if (!isCurrentProject(project)) return;
    clearProductionNodeJobState(target.id);
    setStatus(uiText("已移除关联，下游节点已标记为需要重建"));
  } catch (error) {
    if (isCurrentProject(project)) {
      setProductionNodeJobState(target.id, { status: "failed", message: uiText("移除关联失败：{0}", formatCaughtError(error)) });
    }
    throw error;
  }
}

function bindProductionPortConnections() {
  const world = el.panels.workflow?.querySelector(".production-canvas-world");
  const edgeLayer = world?.querySelector(".production-edge-layer");
  if (!world || !edgeLayer) return;
  world.querySelectorAll(".production-port-output").forEach((port) => {
    port.addEventListener("pointerdown", (event) => {
      if (event.button !== 0) return;
      const sourceNode = port.closest(".production-node");
      if (!sourceNode || !productionConnectionSourceKind(sourceNode.dataset.nodeKind)) return;
      event.preventDefault();
      event.stopPropagation();
      const preview = document.createElementNS("http://www.w3.org/2000/svg", "path");
      preview.classList.add("production-edge", "production-edge-preview");
      edgeLayer.appendChild(preview);
      const x1 = sourceNode.offsetLeft + sourceNode.offsetWidth;
      const y1 = sourceNode.offsetTop + sourceNode.offsetHeight / 2;
      let targetNode = null;
      const draw = (clientX, clientY) => {
        const rect = world.getBoundingClientRect();
        const x2 = (clientX - rect.left) / state.canvasZoom;
        const y2 = (clientY - rect.top) / state.canvasZoom;
        const bend = Math.max(60, Math.min(260, Math.abs(x2 - x1) * .42));
        preview.setAttribute("d", `M ${x1} ${y1} C ${x1 + bend} ${y1}, ${x2 - bend} ${y2}, ${x2} ${y2}`);
        const hit = document.elementFromPoint(clientX, clientY);
        const candidate = hit?.closest?.(".production-node") || null;
        const compatible = candidate && productionNodesCanConnect(sourceNode, candidate);
        if (targetNode && targetNode !== candidate) targetNode.classList.remove("is-connection-target");
        targetNode = compatible ? candidate : null;
        targetNode?.classList.add("is-connection-target");
        preview.classList.toggle("is-compatible", Boolean(targetNode));
      };
      port.setPointerCapture?.(event.pointerId);
      draw(event.clientX, event.clientY);
      const move = (moveEvent) => draw(moveEvent.clientX, moveEvent.clientY);
      const stop = (stopEvent) => {
        port.removeEventListener("pointermove", move);
        port.removeEventListener("pointerup", stop);
        port.removeEventListener("pointercancel", stop);
        targetNode?.classList.remove("is-connection-target");
        preview.remove();
        if (stopEvent.type === "pointerup" && targetNode) {
          guard(() => connectProductionNodes(sourceNode.dataset.nodeId, targetNode.dataset.nodeId));
        }
      };
      port.addEventListener("pointermove", move);
      port.addEventListener("pointerup", stop);
      port.addEventListener("pointercancel", stop);
    });
  });
}

function productionConnectionSourceKind(kind) {
  return ["subject", "prop", "scene"].includes(String(kind || ""));
}

function productionNodesCanConnect(sourceNode, targetNode) {
  if (!sourceNode || !targetNode || sourceNode === targetNode) return false;
  return productionConnectionSourceKind(sourceNode.dataset.nodeKind) && targetNode.dataset.nodeKind === "storyboard";
}

async function connectProductionNodes(sourceNodeId, targetNodeId) {
  if (!state.plan || !state.runId) return;
  const project = projectContext();
  const graphNodes = Array.isArray(state.runData?.production_graph?.nodes) ? state.runData.production_graph.nodes : [];
  const source = graphNodes.find((node) => node.id === sourceNodeId);
  const target = graphNodes.find((node) => node.id === targetNodeId);
  const shot = state.plan.shots?.find((item) => String(item.id) === String(target?.shot_id));
  if (!source || !target || !shot || target.kind !== "storyboard") return;
  const assetId = String(source.id || "").split(":").slice(1).join(":");
  const opening = shot.visual_directive?.opening_frame;
  let changed = false;
  if (source.kind === "subject" || source.kind === "prop") {
    changed = linkShotAsset(shot, source.kind, assetId);
  } else if (source.kind === "scene" && shot.scene_id !== assetId) {
    shot.scene_id = assetId;
    changed = true;
  }
  if (!changed) {
    setStatus(uiText("{0} 已连接到 {1}", source.label || assetId, target.label || target.shot_id));
    return;
  }
  setProductionNodeJobState(target.id, { status: "submitting", message: uiText("正在连接 {0}", source.label || assetId) });
  if (opening) delete opening.image_prompt;
  markPlanDirty();
  setStatus(uiText("正在连接 {0} → {1}", source.label || assetId, target.label || target.shot_id));
  try {
    await savePlan();
    if (!isCurrentProject(project)) return;
    clearProductionNodeJobState(target.id);
    setStatus(uiText("已连接 {0} → {1}，下游节点已重新计算", source.label || assetId, target.label || target.shot_id));
  } catch (error) {
    if (isCurrentProject(project)) {
      setProductionNodeJobState(target.id, { status: "failed", message: uiText("连接失败：{0}", formatCaughtError(error)) });
    }
    throw error;
  }
}

function productionNodeMedia(node, artifact) {
  const currentAsset = productionNodeAsset(node);
  const record = currentAsset || artifact;
  if (!record?.path && !record?.url) return `<div class="production-node-type-mark">${escapeHtml(productionKindLabel(node.kind))}</div>`;
  const source = mediaUrl(record) || mediaPathUrl(record.path, record);
  const mediaType = currentAsset?.media_type
    || (["clip", "intro", "final_video"].includes(node.kind) ? "video" : node.kind === "audio" || node.kind === "voice_reference" ? "audio" : "image");
  if (mediaType === "video") {
    return `
      <div class="production-node-media is-video">
        <video src="${escapeAttr(source)}" muted playsinline preload="none"></video>
        <span class="production-play-mark">▶</span>
      </div>
    `;
  }
  if (mediaType === "audio") {
    return `<div class="production-node-type-mark">${escapeHtml(productionKindLabel(node.kind))}</div>`;
  }
  return `
    <div class="production-node-media">
      <img src="${escapeAttr(source)}" alt="" loading="lazy" decoding="async">
    </div>
  `;
}

function setCanvasZoom(value) {
  state.canvasZoom = Math.max(0.3, Math.min(1.4, Math.round(value * 10) / 10));
  const world = el.panels.workflow?.querySelector(".production-canvas-world");
  if (world) world.style.zoom = String(state.canvasZoom);
  updateCanvasZoomLabel();
}

function fitProductionCanvas() {
  const viewport = el.panels.workflow?.querySelector(".production-canvas-viewport");
  const world = viewport?.querySelector(".production-canvas-world");
  if (!viewport || !world) return;
  const worldWidth = Number.parseFloat(world.style.width) || world.scrollWidth || 1;
  const nextZoom = Math.max(0.3, Math.min(1, (viewport.clientWidth - 64) / worldWidth));
  setCanvasZoom(nextZoom);
  viewport.scrollTo({ left: 0, top: 0, behavior: "smooth" });
}

function updateCanvasZoomLabel() {
  if (el.canvasZoomLabel) el.canvasZoomLabel.textContent = `${Math.round(state.canvasZoom * 100)}%`;
}

function bindProductionCanvasInteractions() {
  const viewport = el.panels.workflow?.querySelector(".production-canvas-viewport");
  if (!viewport) return;
  let panning = null;
  viewport.addEventListener("pointerdown", (event) => {
    // Edge hit targets own their click; capturing their pointer for panning
    // retargets the click to the viewport and silently prevents edge editing.
    if (event.button !== 0 || event.target.closest("button, a, .production-node, .production-edge-hit, .production-edge-menu")) return;
    panning = {
      pointerId: event.pointerId,
      x: event.clientX,
      y: event.clientY,
      left: viewport.scrollLeft,
      top: viewport.scrollTop,
      moved: false,
    };
    viewport.classList.add("is-panning");
    viewport.setPointerCapture?.(event.pointerId);
  });
  viewport.addEventListener("pointermove", (event) => {
    if (!panning || panning.pointerId !== event.pointerId) return;
    if (Math.abs(event.clientX - panning.x) > 4 || Math.abs(event.clientY - panning.y) > 4) {
      panning.moved = true;
    }
    viewport.scrollLeft = panning.left - (event.clientX - panning.x);
    viewport.scrollTop = panning.top - (event.clientY - panning.y);
  });
  const stopPanning = (event) => {
    if (!panning || (event.pointerId !== undefined && panning.pointerId !== event.pointerId)) return;
    const clearSelection = !panning.moved && !event.target.closest("button, a, .production-node, .production-edge-menu");
    panning = null;
    viewport.classList.remove("is-panning");
    if (clearSelection) clearProductionDependencyHighlight();
  };
  viewport.addEventListener("pointerup", stopPanning);
  viewport.addEventListener("pointercancel", stopPanning);
  viewport.addEventListener("dblclick", (event) => {
    if (event.target.closest("button, a, .production-node")) return;
    el.agentInput?.focus();
  });
  viewport.addEventListener("wheel", (event) => {
    if (!event.ctrlKey && !event.metaKey) return;
    event.preventDefault();
    setCanvasZoom(state.canvasZoom + (event.deltaY < 0 ? 0.1 : -0.1));
  }, { passive: false });
}

async function retryProductionNode(nodeId, options = {}) {
  const graph = state.runData?.production_graph;
  const nodes = Array.isArray(graph?.nodes) ? graph.nodes : [];
  const node = nodes.find((item) => item.id === nodeId);
  const endpoint = productionNodeRetryEndpoint(node);
  if (!endpoint || !state.runId || productionNodeStatusActive(productionNodeRuntime(node).status)) return;
  const missing = productionRetryMissingInput(node);
  if (missing && !options.preview) throw new Error(missing);
  const project = projectContext();
  const runPath = `/api/runs/${encodeURIComponent(project.runId)}`;
  const retry = node.retry || {};
  const agentContext = currentAgentWatchContext();
  return submitProjectGeneration(project, async () => {
    state.currentAssetJob = null;
    setProductionNodeJobState(node.id, {
      status: "submitting",
      message: state.planDirty ? uiText("正在保存修改并提交") : uiText("正在提交重生成"),
      startedAt: Date.now(),
    });
    try {
      if (!(await finishPendingPlanSave(project))) return;
      const missingAfterSave = productionRetryMissingInput(node);
      if (missingAfterSave && !options.preview) {
        clearProductionNodeJobState(node.id);
        setStatus(() => uiText("先生成本镜头的分镜图，再生成片段视频。"), true);
        return;
      }
      let assetJob;
      let data;
      if (endpoint === "assets/regenerate") {
        const payload = {
          ...productionJobPayload(),
          kind: node.kind,
          id: retry.id || node.id.split(":", 2)[1] || "",
          prompt_override: String(options.promptOverride || "").trim(),
          instruction: String(options.instruction || "").trim(),
          use_current_as_reference: options.useCurrent !== false,
          reference_images: Array.isArray(options.referenceImages) ? options.referenceImages : [],
        };
        data = await postProjectJob(`${runPath}/${endpoint}`, payload);
        assetJob = { kind: node.kind, id: payload.id, name: node.label || payload.id, nodeId: node.id };
      } else if (endpoint === "clips/rebuild") {
        data = await postProjectJob(`${runPath}/${endpoint}`, {
          ...productionJobPayload(),
          id: retry.id || retry.shot_id || node.shot_id || "",
          force_audio: true,
          ...(options.preview ? { preview: true } : {}),
          prompt_override: String(options.promptOverride || "").trim(),
        });
        assetJob = { kind: "clip", id: node.shot_id || retry.id || "", name: node.label || node.id, nodeId: node.id };
      } else {
        data = await postProjectJob(`${runPath}/${endpoint}`, {
          ...productionJobPayload(),
          assemble_only: true,
        });
        assetJob = { kind: "final_video", id: "final", name: node.label || uiText("最终成片"), nodeId: node.id };
      }
      if (!isCurrentProject(project)) return;
      if (!data?.job_id) throw uiError("后端没有返回任务标识");
      state.currentAssetJob = assetJob;
      setProductionNodeJobState(node.id, {
        status: "queued",
        message: uiText("已提交，等待生成资源"),
        jobId: data.job_id,
      });
      watchJob(data.job_id, agentContext, project.runId);
    } catch (error) {
      if (!isCurrentProject(project)) return;
      setProductionNodeJobState(node.id, {
        status: "failed",
        message: formatCaughtError(error),
      });
      throw error;
    }
  });
}

function productionNodeRuntime(node) {
  const pending = state.pendingNodeJobs.get(String(node?.id || ""));
  if (pending) {
    return {
      status: String(pending.status || node?.status || "unknown"),
      message: pending.language === uiLanguage ? String(pending.message || "") : "",
      local: true,
      jobId: String(pending.jobId || ""),
    };
  }
  const live = productionNodeRuntimeFromJob(node, state.lastJob);
  return live || { status: String(node?.status || "unknown"), message: "", local: false };
}

function productionNodeRuntimeFromJob(node, job) {
  if (!node || !["queued", "running", "cancelling"].includes(String(job?.status || ""))) return null;
  const stageByKind = {
    subject: "subject", voice_reference: "voice", prop: "prop", scene: "scene", storyboard: "storyboard",
    clip: "clip", quality_gate: "clip", visual_quality_gate: "clip",
    cover: "cover", intro: "intro", audio: "bgm", final_video: "final",
  };
  const stage = stageByKind[node.kind];
  if (!stage) return null;
  const nodeItemId = String(node.shot_id || String(node.id || "").split(":").slice(1).join(":"));
  const events = Array.isArray(job.events) ? job.events : [];
  const terminal = new Set(["item_complete", "item_skipped", "item_failed"]);
  const active = new Set([
    "item_started", "provider_started", "provider_complete", "quality_retry",
    "local_evaluation_started", "semantic_evaluation_started", "dependency_released", "dependency_waiting",
  ]);
  for (let index = events.length - 1; index >= 0; index -= 1) {
    const event = events[index] || {};
    const metadata = event.metadata && typeof event.metadata === "object" ? event.metadata : {};
    const eventId = String(metadata.id || metadata.shot_id || "");
    if (String(event.stage || "") !== stage || (eventId && eventId !== nodeItemId)) continue;
    if (stage === "voice" && !eventId) continue;
    const type = String(event.type || "");
    if (stage === "voice" && type === "item_deferred") return null;
    if (terminal.has(type)) {
      const status = type === "item_failed" ? "failed" : "complete";
      return { status, message: productionEventTitle(event, job), local: status === "failed", jobId: String(job.job_id || "") };
    }
    if (active.has(type) && (!eventId || eventId === nodeItemId)) {
      return {
        status: ["dependency_released", "dependency_waiting"].includes(type) ? "queued" : "running",
        message: productionEventTitle(event, job) || uiText("正在沿依赖图生成"),
        local: true,
        jobId: String(job.job_id || ""),
      };
    }
    if (!eventId && type === "stage_started" && ["cover", "intro", "bgm", "final"].includes(stage)) {
      return { status: "running", message: productionEventTitle(event, job) || uiText("正在生成"), local: true, jobId: String(job.job_id || "") };
    }
  }
  return null;
}

function productionNodeStatusActive(status) {
  return ["submitting", "queued", "running", "cancelling"].includes(String(status || ""));
}

function productionNodeLiveHtml(runtime, inspector = false) {
  const active = productionNodeStatusActive(runtime?.status);
  const message = runtime?.message || (active ? uiText("正在处理") : productionStatusLabel(runtime?.status));
  return `
    <div class="production-node-live${inspector ? " is-inspector" : ""}${active ? " is-active" : " is-error"}" data-production-node-live role="status">
      ${active ? `<span class="production-node-spinner" aria-hidden="true"></span>` : `<span class="production-node-live-mark" aria-hidden="true">!</span>`}
      <span>${escapeHtml(message)}</span>
    </div>
  `;
}

function setProductionNodeJobState(nodeId, patch) {
  const key = String(nodeId || "");
  if (!key) return;
  const previous = state.pendingNodeJobs.get(key) || {};
  const language = Object.hasOwn(patch, "message") ? uiLanguage : previous.language;
  state.pendingNodeJobs.set(key, { ...previous, ...patch, language, nodeId: key });
  updateProductionNodeJobUi(key);
}

function clearProductionNodeJobState(nodeId) {
  const key = String(nodeId || "");
  if (!key) return;
  state.pendingNodeJobs.delete(key);
  updateProductionNodeJobUi(key);
}

function updateProductionNodeJobUi(nodeId) {
  const nodes = Array.isArray(state.runData?.production_graph?.nodes) ? state.runData.production_graph.nodes : [];
  const node = nodes.find((item) => String(item.id) === String(nodeId));
  if (!node) return;
  const runtime = productionNodeRuntime(node);
  const active = productionNodeStatusActive(runtime.status);
  const card = el.panels.workflow?.querySelector(`[data-node-id="${CSS.escape(String(nodeId))}"]`);
  if (card) {
    [...card.classList].filter((name) => name.startsWith("status-")).forEach((name) => card.classList.remove(name));
    card.classList.add(`status-${runtime.status}`);
    card.classList.toggle("is-regenerating", active);
    card.setAttribute("aria-busy", active ? "true" : "false");
    const status = card.querySelector(":scope > :is(.production-node-head, header) > [data-production-node-status]");
    if (status) status.textContent = productionStatusLabel(runtime.status);
    const existingLive = card.querySelector(":scope > [data-production-node-live]");
    if (runtime.local) {
      const wrapper = document.createElement("div");
      wrapper.innerHTML = productionNodeLiveHtml(runtime);
      const nextLive = wrapper.firstElementChild;
      if (existingLive) existingLive.replaceWith(nextLive);
      else card.querySelector(".production-node-actions")?.before(nextLive);
    } else {
      existingLive?.remove();
    }
    const retryButton = card.querySelector("[data-production-retry]");
    if (retryButton) {
      retryButton.dataset.nodeBusy = String(active);
      retryButton.disabled = active || productionStartBlocked() || retryButton.hasAttribute("data-production-missing-input");
      retryButton.textContent = active ? uiText("生成中") : node.artifacts?.length ? uiText("重跑") : uiText("生成");
    }
  }
  if (state.selectedProductionNodeId === String(nodeId)) {
    const inspector = el.panels.workflow?.querySelector(".production-node-inspector.is-open");
    const status = inspector?.querySelector("[data-inspector-node-status]");
    if (status) status.textContent = productionStatusLabel(runtime.status);
    const existingLive = inspector?.querySelector("[data-production-node-live]");
    if (runtime.local && inspector) {
      const wrapper = document.createElement("div");
      wrapper.innerHTML = productionNodeLiveHtml(runtime, true);
      const nextLive = wrapper.firstElementChild;
      if (existingLive) existingLive.replaceWith(nextLive);
      else inspector.querySelector(".production-inspector-meta")?.after(nextLive);
    } else {
      existingLive?.remove();
    }
    const retryButton = inspector?.querySelector("[data-inspector-retry]");
    if (retryButton) {
      retryButton.dataset.nodeBusy = String(active);
      retryButton.disabled = active || productionStartBlocked() || retryButton.hasAttribute("data-production-missing-input");
      retryButton.textContent = active ? uiText("正在生成") : node.artifacts?.length ? uiText("重新生成") : uiText("生成");
    }
  }
}

function refreshProductionGraphLiveState() {
  const nodes = Array.isArray(state.runData?.production_graph?.nodes) ? state.runData.production_graph.nodes : [];
  const world = el.panels.workflow?.querySelector(".production-canvas-world");
  if (!world) return;
  const visibleCount = nodes.filter(productionNodeVisibleByDefault).length;
  if (world.querySelectorAll("[data-node-id]").length !== visibleCount) {
    renderProductionGraph();
    return;
  }
  for (const stage of productionCanvasStages(nodes)) {
    const button = el.panels.workflow.querySelector(`[data-canvas-stage="${stage.label}"]`);
    if (!button) continue;
    button.querySelector("span").textContent = `${stage.done}/${stage.total}`;
    button.dataset.focusStage = stage.firstId;
    button.disabled = !stage.firstId;
  }
  nodes.forEach((node) => updateProductionNodeJobUi(node.id));
  refreshProductionEdgeStates();
}

function syncProductionNodeJobState(job) {
  const jobId = String(job?.job_id || "");
  const entry = [...state.pendingNodeJobs.entries()].find(([, value]) => String(value?.jobId || "") === jobId);
  const nodeId = entry?.[0] || (state.currentAssetJob?.nodeId && jobId === String(state.jobId || "") ? state.currentAssetJob.nodeId : "");
  if (!nodeId) return;
  const status = String(job?.status || "running");
  const events = Array.isArray(job?.events) ? job.events : [];
  const latest = [...events].reverse().find((event) => event?.message || event?.detail || event?.label);
  const fallback = status === "queued" ? uiText("等待生成资源") : status === "running" ? uiText("正在生成新版本") : status === "cancelling" ? uiText("正在停止任务") : status === "failed" ? uiText("重新生成失败") : status === "cancelled" ? uiText("任务已停止") : uiText("生成完成");
  const notice = latest ? productionEventTitle(latest, job) : "";
  const message = status === "failed" ? localizedJobError(job) || notice || fallback : notice || fallback;
  setProductionNodeJobState(nodeId, { status, message, jobId });
}

function productionNodeLabel(node) {
  const label = node.label || node.id;
  if (uiLanguage !== "en") return label;
  if (node.kind === "plan") return productionKindLabel(node.kind);
  if (node.kind === "voice_reference") {
    const subjectId = node.metadata?.subject_id;
    const subject = state.plan?.subjects?.find((item) => item.id === subjectId);
    return subject ? uiText("{0} 音色", subject.name || subject.id) : productionKindLabel(node.kind);
  }
  if (node.id === "bgm") return uiText("背景音乐");
  if (node.kind === "final_video") return uiText("最终视频");
  if (node.kind === "cover") return uiText("封面图");
  if (node.kind === "intro") return uiText("动态片头");
  if (node.kind === "quality_gate" || node.kind === "visual_quality_gate") {
    const index = state.plan?.shots?.findIndex((shot) => shot.id === node.shot_id) ?? -1;
    const kind = productionKindLabel(node.kind);
    return index < 0 ? kind : `${String(index + 1).padStart(2, "0")} ${kind}`;
  }
  return label;
}

function productionStaleReasons(node, byId) {
  const original = Array.isArray(node?.stale_reasons) ? node.stale_reasons : [];
  if (uiLanguage !== "en" || !original.length) return original;
  const issues = Array.isArray(node.dependency_issues) ? node.dependency_issues : [];
  const reasons = issues.map((issue) => {
    const source = byId?.get(issue.source_id)
      || state.runData?.production_graph?.nodes?.find((item) => item.id === issue.source_id);
    const label = source ? productionNodeLabel(source) : issue.source_id;
    if (issue.code === "asset_definition_changed") return uiText("策划或资产定义比当前文件更新");
    if (issue.code === "input_unavailable") return uiText("依赖 {0} 尚未就绪", label);
    if (issue.code === "input_stale") return uiText("依赖 {0} 已过期", label);
    if (issue.code === "input_changed") {
      return label ? uiText("依赖 {0} 比当前产物更新", label) : uiText("上游策划或参考资产比当前产物更新");
    }
    return "";
  }).filter(Boolean);
  if (node.status === "failed" && node.kind === "clip") reasons.push(uiText("视频生成任务失败"));
  if (reasons.length) return [...new Set(reasons)];
  if (node.status === "stale") return [uiText("上游策划或参考资产比当前产物更新")];
  if (["missing", "pending", "blocked"].includes(node.status)) return [uiText("正在等待上游素材")];
  return original;
}

function productionKindLabel(kind) {
  return {
    plan: uiText("策划"), subject: uiText("角色"), prop: uiText("道具"), scene: uiText("场景"), voice_reference: uiText("音色"),
    storyboard: uiText("分镜图"), clip: uiText("视频"), quality_gate: uiText("对白 QA"), visual_quality_gate: uiText("视觉 QA"), cover: uiText("封面"), intro: uiText("动态片头"),
    audio: "BGM", final_video: uiText("成片"),
  }[kind] || kind || uiText("节点");
}

function productionStatusLabel(status) {
  return {
    submitting: uiText("提交中"), queued: uiText("排队中"), running: uiText("生成中"), cancelling: uiText("停止中"),
    complete: uiText("完成"), missing: uiText("缺失"), pending: uiText("等待"), blocked: uiText("阻塞"), stale: uiText("过期"),
    failed: uiText("失败"), draft: uiText("策划草稿"), warning: uiText("警告"), inline: uiText("内联"),
    not_run: uiText("未检查"), not_applicable: uiText("不适用"),
  }[status] || status || uiText("未知");
}

function runRelativeMediaPath(path) {
  let relative = String(path || "").replace(/\\/g, "/").split(/[?#]/, 1)[0].replace(/^\/+/, "");
  const runMarker = state.runId ? `outputs/${state.runId}/` : "";
  if (runMarker && relative.includes(runMarker)) relative = relative.split(runMarker).pop();
  return relative;
}

function mediaPathUrl(path, record = null) {
  const runId = state.runId || "";
  const relative = runRelativeMediaPath(path);
  const url = `/media/outputs/${encodeURIComponent(runId)}/${relative.split("/").map(encodeURIComponent).join("/")}`;
  const version = record?.mtime || record?.size || "";
  return version ? `${url}?v=${encodeURIComponent(String(version))}` : url;
}

function shotButton(shot, index) {
  const active = index === state.selectedShot ? " active" : "";
  const storyboard = (state.runData?.assets?.storyboards || []).find((asset) => String(asset.id || "") === String(shot.id || ""));
  const spoken = String(shot.narration || shot.dialogues?.[0]?.text || shot.description || "").trim();
  return `
    <button type="button" draggable="true" class="shot-button${active}" data-index="${index}">
      <span class="shot-order-handle" aria-hidden="true">⋮⋮</span>
      <span class="shot-list-thumb">
        ${storyboard ? `<img src="${escapeAttr(mediaUrl(storyboard))}" alt="" loading="lazy" decoding="async">` : `<i>${String(index + 1).padStart(2, "0")}</i>`}
      </span>
      <span class="shot-list-copy">
        <strong>${String(index + 1).padStart(2, "0")} ${escapeHtml(shot.title || shot.id)}</strong>
        <small title="${escapeAttr(spoken)}">${escapeHtml(clipText(spoken, 52) || shot.scene_id || uiText("待补充台词"))}</small>
        <em>${escapeHtml(String(shot.duration_seconds || 4))}s · ${escapeHtml(shot.scene_id || uiText("未绑定场景"))}</em>
      </span>
    </button>
  `;
}

function shotAssetChoices(label, kind, records, selected) {
  const names = new Map(records.map((item) => [item.id, item.name || item.id]));
  const checked = new Set(selected || []);
  for (const id of checked) {
    if (!names.has(id)) names.set(id, uiText("未找到素材（{0}）", id));
  }
  const choices = [...names].map(([id, name]) => `
    <label><input type="checkbox" data-shot-asset="${kind}" value="${escapeAttr(id)}"${checked.has(id) ? " checked" : ""}>
      <span>${escapeHtml(name)}</span>
    </label>`).join("");
  return `<fieldset class="shot-asset-field span-2"><legend>${escapeHtml(label)}</legend>
    <div class="shot-asset-options">${choices || uiText('<span class="subtle">项目中暂无可选素材</span>')}</div>
  </fieldset>`;
}

function shotEditor(shot) {
  const storyboard = (state.runData?.assets?.storyboards || []).find((asset) => String(asset.id || "") === String(shot.id || ""));
  const clip = (state.runData?.clips || []).find((asset) => String(asset.id || "") === String(shot.id || ""));
  const dialogueCount = Array.isArray(shot.dialogues) ? shot.dialogues.filter((line) => String(line?.text || "").trim()).length : 0;
  return `
    <div class="edit-head">
      <h3>${escapeHtml(shot.title || shot.id)}</h3>
      <div class="asset-tool-row">
        <button type="button" data-action="move-up">${uiText("上移")}</button>
        <button type="button" data-action="move-down">${uiText("下移")}</button>
        <button type="button" data-action="duplicate-shot">${uiText("复制")}</button>
        <button type="button" data-action="delete-shot">${uiText("删除")}</button>
      </div>
    </div>
    <section class="shot-stage-preview">
      ${storyboard ? `<img src="${escapeAttr(mediaUrl(storyboard))}" alt="${escapeAttr(shot.title || shot.id)}" loading="eager" decoding="async">` : `<div class="project-hero-placeholder">${uiText("分镜图尚未生成")}</div>`}
      <div class="shot-stage-copy">
        <span>${escapeHtml(shot.act || "Story beat")}</span>
        <p>${escapeHtml(shot.description || shot.narration || uiText("补充这个镜头发生的事件"))}</p>
        <div class="shot-stage-meta">
          <b>${uiText("{0} 秒", escapeHtml(String(shot.duration_seconds || 4)))}</b>
          <b>${uiText("{0} 句对白", dialogueCount)}</b>
          <b>${escapeHtml(shot.scene_id || uiText("未绑定场景"))}</b>
        </div>
      </div>
    </section>
    ${shotDirectorBoard(shot, storyboard, clip)}
    <details class="shot-technical-details" data-disclosure-key="shot:${escapeAttr(shot.id || "unknown")}:technical">
      <summary>${uiText("编辑镜头")}</summary>
      <div class="form-grid">
        <section class="shot-edit-scope span-2">
          <div class="shot-edit-scope-head"><strong>${uiText("项目信息")}</strong><span>${uiText("不触发画面生成")}</span></div>
          <div class="form-grid">
            ${field(uiText("标题"), "title", shot.title || "", "span-2", "data-field='title'")}
          </div>
        </section>
        <section class="shot-edit-scope span-2">
          <div class="shot-edit-scope-head"><strong>${uiText("分镜图设定")}</strong><span>${uiText("分镜图 → 片段视频")}</span></div>
          <div class="form-grid">
            <label>${uiText("场景")}<select name="scene_id" data-field="scene_id">
              ${state.plan.scenes.some((scene) => scene.id === shot.scene_id)
                ? "" : uiText('<option value="" selected disabled>请选择场景</option>')}
              ${state.plan.scenes.map((scene) => `<option value="${escapeAttr(scene.id)}"${scene.id === shot.scene_id ? " selected" : ""}>${escapeHtml(scene.name || scene.id)}</option>`).join("")}
            </select></label>
            ${shot.perspective ? field(uiText("视角"), "perspective", shot.perspective || "", "", "data-field='perspective'") : ""}
            ${shotAssetChoices(uiText("出镜角色"), "subject", state.plan.subjects || [], shot.subjects)}
            ${shotAssetChoices(uiText("出镜道具"), "props", state.plan.props || [], shot.props)}
            ${area(uiText("事件描述"), "description", shot.description || "", "span-2", 4, "data-field='description'")}
            ${area(uiText("构图"), "composition", shot.composition || "", "span-2", 3, "data-field='composition'")}
            ${(shot.montage_beats || []).length ? structuredCollectionEditor(uiText("蒙太奇段落"), "montage_beats", shot.montage_beats) : ""}
            ${area(uiText("镜头参考图（每行一个路径）"), "reference_images", (shot.reference_images || []).join("\n"), "span-2", 3, "data-field='reference_images'")}
          </div>
        </section>
        <section class="shot-edit-scope span-2">
          <div class="shot-edit-scope-head"><strong>${uiText("片段视频设定")}</strong><span>${uiText("片段视频")}</span></div>
          <div class="form-grid">
            ${area(uiText("运镜"), "camera", shot.camera || "", "span-2", 3, "data-field='camera'")}
            ${field(uiText("时长"), "duration_seconds", shot.duration_seconds || 4, "", "data-field='duration_seconds'", "number")}
            ${shot.frame_type && shot.frame_type !== "normal" ? field(uiText("镜头类型"), "frame_type", shot.frame_type, "", "data-field='frame_type'") : ""}
            ${(shot.narration || shot.narration_en) ? area(uiText("旁白"), "narration", shot.narration || "", "span-2", 3, "data-field='narration'") : ""}
            ${shot.narration_en ? area(uiText("英文旁白"), "narration_en", shot.narration_en || "", "span-2", 3, "data-field='narration_en'") : ""}
            ${(shot.narration_delivery || []).length ? area(uiText("旁白情绪"), "narration_delivery", (shot.narration_delivery || []).join("\n"), "span-2", 2, "data-field='narration_delivery'") : ""}
            ${compactDialogueEditor(shot.dialogues)}
          </div>
        </section>
      </div>
    </details>
  `;
}

function compactDialogueEditor(dialogues) {
  const rows = Array.isArray(dialogues) ? dialogues : [];
  const englishProject = String(state.plan?.voiceover_language || "zh").toLowerCase() === "en";
  return `
    <fieldset class="structured-editor structured-collection dialogue-editor-compact span-2">
      <legend>${uiText("对白")}</legend>
      <div class="structured-collection-list">
        ${rows.length ? rows.map((line, index) => {
          const speaker = String(line?.speaker || "").trim();
          const delivery = String(line?.delivery || "dialogue").trim().toLowerCase();
          return `<article class="dialogue-edit-row">
            <div class="dialogue-edit-head">
              <strong>${escapeHtml(speaker ? speakerDisplayName(speaker) : uiText("对白 {0}", index + 1))}</strong>
              <button type="button" data-remove-structured-item="dialogues" data-item-index="${index}">${uiText("删除")}</button>
            </div>
            <div class="structured-editor-grid">
              ${structuredValueField("dialogues", "speaker", line?.speaker || "", index)}
              <label>${uiText("表达方式")}<select data-structured-root="dialogues" data-structured-path="delivery" data-structured-type="string" data-structured-index="${index}">
                <option value="dialogue" ${delivery === "dialogue" ? "selected" : ""}>${uiText("角色对白")}</option>
                <option value="monologue" ${delivery === "monologue" ? "selected" : ""}>${uiText("角色自白")}</option>
              </select></label>
              <label class="span-2">${englishProject ? uiText("英文台词") : uiText("台词")}<textarea rows="3" data-structured-root="dialogues" data-structured-path="${englishProject ? "text_en" : "text"}" data-structured-type="string" data-structured-index="${index}">${escapeHtml(englishProject ? (line?.text_en || line?.text || "") : (line?.text || ""))}</textarea></label>
              ${!englishProject && line?.text_en ? `<details class="dialogue-translation span-2"><summary>${uiText("英文版本")}</summary>${structuredValueField("dialogues", "text_en", line.text_en, index)}</details>` : ""}
            </div>
          </article>`;
        }).join("") : `<p class="structured-empty">${uiText("暂无对白")}</p>`}
      </div>
      <button class="secondary structured-add" type="button" data-add-structured-item="dialogues">${uiText("新增对白")}</button>
    </fieldset>
  `;
}

function shotDirectorBoard(shot, storyboard, clip) {
  const visual = shot.visual_directive && typeof shot.visual_directive === "object" ? shot.visual_directive : {};
  const editorial = shot.editorial_beat && typeof shot.editorial_beat === "object" ? shot.editorial_beat : {};
  const music = shot.music_cue && typeof shot.music_cue === "object" ? shot.music_cue : {};
  const dialogue = (Array.isArray(shot.dialogues) ? shot.dialogues : [])
    .map((line) => `${speakerDisplayName(line?.speaker)}：${line?.text || ""}`)
    .filter((line) => !line.endsWith("："))
    .join("\n");
  const performance = [
    visual.character_action || visual.action || "",
    visual.emotion || visual.performance || "",
  ].filter(Boolean).join(" · ");
  const sound = [
    editorial.audio_effects || editorial.sound || "",
    music.description || music.mood || music.cue || "",
  ].filter(Boolean).join(" · ");
  const rows = [
    [uiText("剧情"), shot.description || shot.narration || ""],
    [uiText("台词"), dialogue || shot.narration || ""],
    [uiText("镜头"), [shot.composition, shot.camera].filter(Boolean).join(" · ")],
  ].filter(([, value]) => String(value || "").trim());
  const performanceAndSound = [
    performance ? uiText("表演：{0}", performance) : "",
    sound ? uiText("声音：{0}", sound) : "",
  ].filter(Boolean).join("\n");
  const storyboardPrompt = String(storyboard?.prompt || "").trim();
  const clipPrompt = String(clip?.prompt || "").trim();
  return `
    <section class="shot-director-board">
      <div class="shot-director-head"><h3>${uiText("导演分镜")}</h3><em>${uiText("{0} 秒", escapeHtml(String(shot.duration_seconds || 4)))}</em></div>
      <div class="shot-director-grid">
        ${rows.map(([label, value]) => `<article><span>${escapeHtml(label)}</span><p>${escapeHtml(value)}</p></article>`).join("")}
      </div>
      <div class="shot-director-prompts">
        ${performanceAndSound ? `<details data-disclosure-key="shot:${escapeAttr(shot.id || "unknown")}:performance-sound"><summary>${uiText("表演与声音")}</summary><pre>${escapeHtml(performanceAndSound)}</pre></details>` : ""}
        <details data-disclosure-key="shot:${escapeAttr(shot.id || "unknown")}:image-prompt"><summary>${uiText("实际分镜图 Prompt")}</summary><pre>${escapeHtml(storyboardPrompt || uiText("分镜图尚未生成，暂无实际请求 Prompt"))}</pre>${storyboard?.prompt_url ? `<a class="video-link" href="${escapeAttr(mediaUrl({ url: storyboard.prompt_url }))}" target="_blank" rel="noopener">${uiText("打开 Prompt 文件")}</a>` : ""}</details>
        <details data-disclosure-key="shot:${escapeAttr(shot.id || "unknown")}:i2v-prompt"><summary>${uiText("实际 I2V Prompt")}</summary><pre>${escapeHtml(clipPrompt || uiText("片段视频尚未生成，暂无实际请求 Prompt"))}</pre>${clip?.prompt_url ? `<a class="video-link" href="${escapeAttr(mediaUrl({ url: clip.prompt_url }))}" target="_blank" rel="noopener">${uiText("打开 Prompt 文件")}</a>` : ""}</details>
      </div>
    </section>`;
}

function renderOutput(data) {
  state.runData = data || state.runData;
  renderJobOutput(state.lastJob, state.runData);
  if (state.plan) renderVisibleWorkspaceTab("overview");
  for (const name of ["videos", "workflow", "assets"]) renderVisibleWorkspaceTab(name);
}

function renderVideoWorkspace(data) {
  const current = data || state.runData;
  const panel = el.panels.videos;
  const clips = current?.clips || [];
  const finalVideo = current?.final_video || null;
  const finalUrl = mediaUrl(finalVideo);
  const versions = current?.final_versions;
  const archivedSelected = versions?.selected_version_id && versions.selected_version_id !== "latest";
  const finalStatus = current?.production_graph?.nodes?.find((node) => node.id === "final")?.status;
  const finalLabel = finalVideo
    ? (archivedSelected ? uiText("已发布历史版本") : finalStatus === "stale" || finalStatus === "blocked" ? uiText("上一版 · 待更新") : uiText("已生成"))
    : uiText("未生成");
  const expected = workflowInfo(current).expectedShots;
  if (!panel.firstElementChild || panel.dataset.videoRunId !== state.runId) {
    panel.dataset.videoRunId = state.runId;
    state.videoWorkspaceMarkup.clear();
    panel.innerHTML = `
      <div class="video-workspace">
        <section class="video-main-section">
          <div class="video-section-head"><h3 data-ui-text="最终视频">${uiText("最终视频")}</h3><span data-video-slot="final-label"></span></div>
          <div class="final-player">
            <div class="video-slot" data-video-slot="final-media"></div>
            <div class="video-slot" data-video-slot="final-details"></div>
          </div>
          <div class="video-slot" data-video-slot="final-versions"></div>
        </section>
        <div class="video-slot" data-video-slot="intro"></div>
        <div class="video-slot" data-video-slot="voices"></div>
        <section class="video-main-section">
          <div class="video-section-head"><h3 data-ui-text="片段视频">${uiText("片段视频")}</h3><span data-video-slot="clip-count"></span></div>
          <div data-video-slot="clips"></div>
        </section>
      </div>`;
    panel.querySelector('[data-video-slot="final-versions"]').addEventListener("click", (event) => {
      const button = event.target.closest("[data-final-version]");
      if (button) guard(() => selectFinalVideoVersion(button.dataset.finalVersion));
    });
  }
  const slots = {
    "final-label": finalLabel,
    "final-media": finalUrl
      ? `<video controls src="${escapeAttr(finalUrl)}"></video>`
      : `<div class="video-empty">${uiText("完成“最终拼接”后，成片会显示在这里。")}</div>`,
    "final-details": finalUrl
      ? `<a href="${escapeAttr(finalUrl)}" title="${escapeAttr(finalVideo.path || finalVideo.name || "")}" target="_blank" rel="noopener">${uiText("打开成片")}</a>
          ${archivedSelected ? "" : `${profileGanttLink(current)}${voiceoverManifestPanel(current)}${backgroundMusicPanel(current)}`}`
      : "",
    "final-versions": renderFinalVideoVersions(versions),
    intro: introPanel(current),
    voices: characterVoiceReferencePanel(current),
    "clip-count": escapeHtml(countText(clips.length, expected)),
  };
  for (const [key, markup] of Object.entries(slots)) {
    if (state.videoWorkspaceMarkup.get(key) === markup) continue;
    state.videoWorkspaceMarkup.set(key, markup);
    const slot = panel.querySelector(`[data-video-slot="${key}"]`);
    rememberDisclosureState(slot);
    slot.innerHTML = markup;
    restoreDisclosureState(slot);
  }
  renderVideoClips(panel.querySelector('[data-video-slot="clips"]'), clips);
}

function renderFinalVideoVersions(versions) {
  if (!versions?.previous?.length) return "";
  const rows = versions.previous.map((row, index) => ({
    ...row, label: uiText("历史第 {0} 版", versions.previous.length - index),
  }));
  if (versions.latest && versions.selected_version_id !== "latest") {
    rows.unshift({ version_id: "latest", label: uiText("最近生成版"), video: versions.latest });
  }
  return `<details class="asset-version-section"><summary>${uiText("成片版本")}</summary>
    <p>${uiText("可以在这里对比成片，选择一个版本作为项目的发布视频。")}</p>
    ${rows.map((row) => `<article class="asset-version-card final-player">
      <div class="asset-version-copy"><strong>${escapeHtml(row.label)}</strong>
        ${versions.selected_version_id === row.version_id ? `<span class="asset-version-current">${uiText("当前发布")}</span>`
          : `<button type="button" data-production-start data-final-version="${escapeAttr(row.version_id)}" ${productionStartBlocked() ? "disabled" : ""}>${uiText("发布此版")}</button>`}
      </div>
      <video controls preload="none" src="${escapeAttr(mediaUrl(row.video))}"></video>
    </article>`).join("")}</details>`;
}

function selectFinalVideoVersion(versionId) {
  const project = projectContext();
  return submitProjectGeneration(project, async () => {
    if (!(await finishPendingPlanSave(project)) || !isCurrentProject(project)) return;
    const result = await apiPost(`/api/runs/${encodeURIComponent(project.runId)}/final/versions/select`, { version_id: versionId });
    if (!isCurrentProject(project)) return;
    if (state.planDirty || state.planSaveInFlight) {
      await loadRun(project.runId, { preserveEditorFocus: true });
    } else {
      applyRunArtifactUpdate(result.run);
    }
    renderJobOutput(currentRunJob(), state.runData);
  });
}

function renderVideoClips(slot, clips) {
  if (!clips.length) {
    if (!slot.querySelector(".video-empty")) {
      slot.innerHTML = uiText('<div class="video-empty">生成片段视频后，每完成一个分镜片段都会显示在这里。</div>');
    }
    return;
  }
  let grid = slot.querySelector(".video-clip-grid");
  if (!grid) {
    grid = document.createElement("div");
    grid.className = "video-clip-grid";
    slot.replaceChildren(grid);
  }
  const keys = clips.map((clip) => String(clip.id || clip.path || clip.url));
  const required = new Set(keys);
  const existing = new Map(Array.from(grid.children, (card) => [card.dataset.clipId, card]));
  for (const [key, card] of existing) {
    if (!required.has(key)) {
      state.videoWorkspaceMarkup.delete(`clip:${key}`);
      card.remove();
    }
  }
  let next = grid.firstElementChild;
  clips.forEach((clip, index) => {
    const key = keys[index];
    let card = existing.get(key);
    if (!card) {
      card = document.createElement("article");
      card.className = "video-clip-card";
      card.dataset.clipId = key;
      card.innerHTML = '<video controls preload="none"></video><div class="video-clip-info"></div>';
    }
    if (card !== next) grid.insertBefore(card, next);
    next = card.nextElementSibling;
    const player = card.firstElementChild;
    const url = mediaUrl(clip);
    if (player.getAttribute("src") !== url) player.setAttribute("src", url);
    const markup = videoClipInfo(clip, url);
    const cacheKey = `clip:${key}`;
    if (state.videoWorkspaceMarkup.get(cacheKey) !== markup || !card.lastElementChild.hasChildNodes()) {
      const info = card.lastElementChild;
      rememberDisclosureState(info);
      info.innerHTML = markup;
      restoreDisclosureState(info);
      state.videoWorkspaceMarkup.set(cacheKey, markup);
    }
  });
}

function videoClipInfo(clip, url) {
  return `
    <div class="video-clip-title">${escapeHtml(clip.id || clip.name || uiText("片段"))}</div>
    <a href="${escapeAttr(url)}" target="_blank" rel="noopener">${escapeHtml(clip.name || uiText("打开片段视频"))}</a>
    ${clipPromptPanel(clip)}
  `;
}

function clipPromptPanel(clip) {
  if (!clip?.prompt && !clip?.prompt_preview && !clip?.voice_qa && !clip?.dialogue_qa) return "";
  const compilerMode = String(clip?.prompt_compiler?.mode || "").toLowerCase();
  const actualPromptLabel = compilerMode === "gpt"
    ? uiText("GPT-5.6 Context-IR 蒸馏编译 / 模型实际 Prompt")
    : compilerMode === "local"
      ? uiText("本地 H3 Prompt 编译器 / 模型实际 Prompt")
      : clip.context_ir
      ? uiText("官方 H3-Context-IR / 模型实际 Prompt")
      : uiText("模型实际 I2V Prompt");
  const promptLink = clip.prompt_url
    ? `<a class="clip-prompt-link" href="${escapeAttr(clip.prompt_url)}" target="_blank">${uiText("打开 Prompt 文本")}</a>`
    : "";
  const previewLink = clip.prompt_preview_url
    ? `<a class="clip-prompt-link" href="${escapeAttr(clip.prompt_preview_url)}" target="_blank">${uiText("打开预览文本")}</a>`
    : "";
  const disclosurePrefix = `clip:${escapeAttr(clip.id || clip.name || "unknown")}`;
  const voiceQa = clip?.voice_qa && typeof clip.voice_qa === "object" ? clip.voice_qa : null;
  const voiceQaStatus = voiceQa?.status === "pass"
    ? uiText("通过")
    : voiceQa?.status === "fail"
      ? uiText("未通过")
      : voiceQa
        ? uiText("未执行")
        : "";
  const voiceQaLink = clip.voice_qa_url
    ? `<a class="clip-prompt-link" href="${escapeAttr(clip.voice_qa_url)}" target="_blank">${uiText("打开音色 QA JSON")}</a>`
    : "";
  return `
    ${voiceQa ? `
      <details class="clip-prompt-block" data-disclosure-key="${disclosurePrefix}:voice-qa">
        <summary>${uiText("角色音色 QA · {0}{1}", escapeHtml(voiceQaStatus), Number(clip.voice_qa_attempts || 0) > 1 ? uiText(" · {0} 次生成", escapeHtml(String(clip.voice_qa_attempts))) : "")}</summary>
        <pre>${escapeHtml(JSON.stringify(voiceQa, null, 2))}</pre>
        ${voiceQaLink}
      </details>
    ` : ""}
    ${clip.prompt ? `
      <details class="clip-prompt-block" data-disclosure-key="${disclosurePrefix}:actual-i2v">
        <summary>${actualPromptLabel}</summary>
        <pre>${escapeHtml(clip.prompt)}</pre>
        ${promptLink}
      </details>
    ` : ""}
    ${clip.prompt_preview ? `
      <details class="clip-prompt-block clip-prompt-preview" data-disclosure-key="${disclosurePrefix}:preview">
        <summary>${uiText("格式预览（未用于当前片段）")}</summary>
        <p class="clip-prompt-note">${uiText("这是按新代码重建的预览，未用于生成当前旧片段。")}</p>
        <pre>${escapeHtml(clip.prompt_preview)}</pre>
        ${previewLink}
      </details>
    ` : ""}
  `;
}

function rememberDisclosureState(root) {
  if (!root) return;
  const runId = root.dataset.disclosureRunId || state.runId || "no-run";
  root.querySelectorAll("details[data-disclosure-key]").forEach((details) => {
    const key = `${runId}:${details.dataset.disclosureKey}`;
    state.disclosureState.set(key, Boolean(details.open));
  });
}

function restoreDisclosureState(root) {
  if (!root) return;
  const runId = state.runId || "no-run";
  root.dataset.disclosureRunId = runId;
  root.querySelectorAll("details[data-disclosure-key]").forEach((details) => {
    const key = `${runId}:${details.dataset.disclosureKey}`;
    if (state.disclosureState.has(key)) details.open = Boolean(state.disclosureState.get(key));
    details.addEventListener("toggle", () => {
      state.disclosureState.set(key, Boolean(details.open));
    });
  });
}

function characterVoiceReferencePanel(data) {
  const references = Array.isArray(data?.character_voice_references)
    ? data.character_voice_references
    : [];
  if (!references.length) return "";
  const groups = new Map();
  references.forEach((item) => {
    const speaker = item.speaker || uiText("未标注角色");
    if (!groups.has(speaker)) groups.set(speaker, []);
    groups.get(speaker).push(item);
  });
  return `
    <section class="video-main-section">
      <div class="video-section-head">
        <h3>${uiText("角色参考音频")}</h3>
        <span>${uiText("{0} 份 / {1} 个角色", references.length, groups.size)}</span>
      </div>
      <div class="voice-reference-grid">
        ${Array.from(groups.entries()).map(([speaker, items]) => {
          const profile = data.plan?.voice_cast?.[items[0]?.subject_id];
          const voice = displayVoiceProfile(profile) || items[0]?.voice;
          return `
          <article class="voice-reference-card">
            <div class="voice-reference-head">
              <strong>${escapeHtml(speaker)}</strong>
              <span>${escapeHtml(items[0]?.model_id || "")}</span>
            </div>
            ${voice ? `<p>${escapeHtml(voice)}</p>` : ""}
            ${items[0]?.voice_id ? `<code>voice_id: ${escapeHtml(items[0].voice_id)}</code>` : ""}
            <div class="voice-reference-takes">
              ${items.map((item, index) => `
                <div class="voice-reference-take">
                  <span>${uiText("参考 {0}", index + 1)}</span>
                  <audio controls preload="none" src="${escapeAttr(mediaUrl(item))}"></audio>
                  <a href="${escapeAttr(mediaUrl(item))}" target="_blank">${escapeHtml(item.name || uiText("打开音频"))}</a>
                </div>
              `).join("")}
            </div>
          </article>
        `;
        }).join("")}
      </div>
    </section>
  `;
}

function introPanel(data) {
  const intro = data?.intro && typeof data.intro === "object" ? data.intro : {};
  const hasPlan = Boolean(intro.narration || intro.hook || intro.cover_title || (intro.beats || []).length);
  const clip = intro.intro_clip;
  const stage1Clip = intro.stage1_intro_clip;
  const audio = intro.intro_audio;
  const cover = intro.cover_image;
  const coverQa = cover?.metadata?.cover_text_qa && typeof cover.metadata.cover_text_qa === "object"
    ? cover.metadata.cover_text_qa
    : null;
  const titleBeat = intro.title_beat && typeof intro.title_beat === "object" ? intro.title_beat : {};
  const clipMetadata = clip?.metadata && typeof clip.metadata === "object" ? clip.metadata : {};
  const titleCardSeconds = Number(
    clipMetadata.title_card_seconds
      ?? clipMetadata.cover_seconds
      ?? titleBeat.duration_seconds
      ?? 0
  );
  const titleReadingFloorSeconds = Number(clipMetadata.title_reading_floor_seconds ?? 0);
  const narrationText = String(intro.narration_text || displayIntroNarration(intro)).trim();
  const narrationRequest = String(intro.narration_request_text || intro.narration_prompt || "").trim();
  const narrationDirection = [
    Array.isArray(intro.narration_delivery) && intro.narration_delivery.length
      ? uiText("表演标签：{0}", intro.narration_delivery.join(" / "))
      : "",
    intro.narration_style && Object.keys(intro.narration_style).length
      ? uiText("语音设置：{0}", JSON.stringify(intro.narration_style, null, 2))
      : "",
  ].filter(Boolean).join("\n");
  if (!hasPlan && !clip && !audio && !cover) return "";
  const plannedBeats = Array.isArray(intro.beats) ? intro.beats : [];
  const generatedBeats = Array.isArray(intro.generated_beats) ? intro.generated_beats : [];
  return `
    <section class="video-main-section">
      <div class="video-section-head">
        <h3>${uiText("开场片段")}</h3>
        <span>${clip ? uiText("已生成") : hasPlan ? uiText("已策划") : uiText("未生成")}</span>
      </div>
      <div class="intro-panel">
        ${clip
            ? `<video controls preload="none" src="${escapeAttr(mediaUrl(clip))}"></video>`
            : cover
              ? `<img class="intro-cover-preview" src="${escapeAttr(mediaUrl(cover))}" alt="">`
              : `<div class="video-empty">${uiText("最终拼接时会生成动态冷开场和标题封面。")}</div>`}
        <div class="intro-meta-grid">
          ${introMetaRow(uiText("封面标题"), intro.cover_title)}
          ${introMetaRow(uiText("封面自动检查"), introCoverQaSummary(coverQa))}
          ${introMetaRow(uiText("封面计划动作"), intro.cold_open_action || coverQa?.expected_action || "")}
          ${introMetaRow(uiText("封面实际动作"), coverQa?.observed_action || "")}
          ${introMetaRow(uiText("标题辅助事实"), coverQa?.expected_supporting_fact || "")}
          ${introMetaRow(uiText("辅助事实实际画面"), coverQa?.observed_supporting_fact || "")}
          ${titleCardSeconds > 0 ? introMetaRow(uiText("封面实际停留"), uiText("{0} 秒", titleCardSeconds.toFixed(2))) : ""}
          ${titleReadingFloorSeconds > 0 ? introMetaRow(uiText("标题最低阅读时间"), uiText("{0} 秒", titleReadingFloorSeconds.toFixed(2))) : ""}
          ${introMetaRow(uiText("开场钩子"), intro.hook)}
          ${introMetaRow(uiText(intro.narration_text ? "实际开场旁白" : "开场旁白"), narrationText)}
          ${plannedBeats.length ? introMetaRow(uiText("动态片头镜头"), plannedBeats.map((beat, index) => `${index + 1}. ${displayIntroBeatText(beat, "visual") || displayIntroBeatText(beat, "action") || beat.id || "beat"}`).join("\n")) : ""}
          ${introMetaRow(uiText("落到封面"), uiText(intro.ending_on_cover === false ? "否" : "是"))}
          ${clip ? introMetaLink(uiText("开场视频"), clip) : ""}
          ${stage1Clip ? introMetaLink(uiText("Stage1 无文字母版"), stage1Clip) : ""}
          ${cover ? introMetaLink(uiText("封面图"), cover) : ""}
        </div>
        ${generatedBeats.length ? `
          <section class="intro-generated-media">
            <header>
              <strong>${uiText("实际片头素材")}</strong>
              <span>${uiText("{0} 张首帧 · {1} 段视频", generatedBeats.length, generatedBeats.filter((beat) => beat.video_record).length)}</span>
            </header>
            <div class="intro-generated-media-grid">
              ${generatedBeats.map((beat, index) => `
                <article class="intro-generated-media-card">
                  ${beat.keyframe_record
                    ? `<a href="${escapeAttr(mediaUrl(beat.keyframe_record))}" target="_blank" rel="noopener"><img src="${escapeAttr(mediaUrl(beat.keyframe_record))}" alt="${uiText("片头 Beat {0} 实际首帧", index + 1)}"></a>`
                    : `<div class="intro-generated-media-empty">${uiText("没有首帧")}</div>`}
                  <div>
                    <strong>Beat ${index + 1}</strong>
                    <span>${escapeHtml(beat.id || "")}</span>
                    ${beat.video_record ? `<a href="${escapeAttr(mediaUrl(beat.video_record))}" target="_blank" rel="noopener">${uiText("播放该段")}</a>` : ""}
                  </div>
                </article>
              `).join("")}
            </div>
          </section>
        ` : ""}
        ${generatedBeats.length ? `
          <details class="intro-prompt-details">
            <summary>${uiText("实际片头生成 Prompts（{0} 个闪回节拍）", generatedBeats.length)}</summary>
            ${cover?.prompt ? `
              <article class="intro-prompt-beat">
                <strong>${uiText("封面图 Prompt")}</strong>
                ${cover.prompt_url ? `<a href="${escapeAttr(mediaUrl({ url: cover.prompt_url }))}" target="_blank" rel="noopener">${uiText("打开文件")}</a>` : ""}
                <pre>${escapeHtml(cover.prompt)}</pre>
              </article>
            ` : ""}
            ${narrationText ? `
              <article class="intro-prompt-beat">
                <strong>${uiText("片头旁白正文")}</strong>
                <pre>${escapeHtml(narrationText)}</pre>
              </article>
            ` : ""}
            ${narrationDirection ? `
              <article class="intro-prompt-beat">
                <strong>${uiText("旁白表演方向")}</strong>
                <pre>${escapeHtml(narrationDirection)}</pre>
              </article>
            ` : ""}
            ${narrationRequest ? `
              <article class="intro-prompt-beat">
                <strong>${uiText("ElevenLabs 实际输入（标签 + 正文）")}</strong>
                <pre>${escapeHtml(narrationRequest)}</pre>
              </article>
            ` : ""}
            ${generatedBeats.map((beat, index) => `
              <article class="intro-prompt-beat">
                <strong>${escapeHtml(beat.id || `Beat ${index + 1}`)}</strong>
                <span>${escapeHtml(String(beat.duration_seconds || ""))}s</span>
                ${beat.keyframe_record ? `<a href="${escapeAttr(mediaUrl(beat.keyframe_record))}" target="_blank">${uiText("首帧")}</a>` : ""}
                ${beat.image_prompt_url ? `<a href="${escapeAttr(mediaUrl({ url: beat.image_prompt_url }))}" target="_blank" rel="noopener">${uiText("图片 Prompt")}</a>` : ""}
                ${beat.i2v_prompt_url ? `<a href="${escapeAttr(mediaUrl({ url: beat.i2v_prompt_url }))}" target="_blank" rel="noopener">I2V Prompt</a>` : ""}
                ${beat.image_prompt ? `<div class="intro-prompt-label">${uiText("首帧图片实际 Prompt")}</div><pre>${escapeHtml(beat.image_prompt)}</pre>` : ""}
                ${beat.i2v_prompt ? `<div class="intro-prompt-label">${uiText("MiniMax-H3 实际 I2V Prompt")}</div><pre>${escapeHtml(beat.i2v_prompt)}</pre>` : ""}
              </article>
            `).join("")}
            ${titleBeat.i2v_prompt ? `
              <article class="intro-prompt-beat">
                <strong>${uiText("标题落版 I2V Prompt")}</strong>
                ${titleBeat.i2v_prompt_url ? `<a href="${escapeAttr(mediaUrl({ url: titleBeat.i2v_prompt_url }))}" target="_blank" rel="noopener">${uiText("打开文件")}</a>` : ""}
                <pre>${escapeHtml(titleBeat.i2v_prompt)}</pre>
              </article>
            ` : ""}
          </details>
        ` : ""}
        ${audio ? `<audio controls src="${escapeAttr(mediaUrl(audio))}"></audio>` : ""}
      </div>
    </section>
  `;
}

function introMetaRow(label, value) {
  if (!value) return "";
  return `
    <div class="bgm-meta-row">
      <span>${escapeHtml(label)}</span>
      <p>${escapeHtml(value)}</p>
    </div>
  `;
}

function introCoverQaSummary(qa) {
  if (!qa || typeof qa !== "object") return "";
  const status = String(qa.status || "").toLowerCase();
  if (status === "pass") {
    const checks = [];
    if (qa.exact_match) checks.push(uiText("标题逐字一致"));
    if (qa.fully_legible) checks.push(uiText("完整可读"));
    if (qa.thumbnail_legible) checks.push(uiText("手机小图可读"));
    if (qa.emphasis_match) checks.push(uiText("重点词正确"));
    if (qa.line_layout_match) checks.push(uiText("分行正确"));
    if (qa.title_visual_impact) checks.push(uiText("标题够醒目"));
    if (qa.visual_hierarchy_clear) checks.push(uiText("文字主次清楚"));
    if (qa.critical_visuals_unobscured) checks.push(uiText("未遮挡关键画面"));
    if (qa.action_match) checks.push(uiText("人物动作匹配"));
    if (qa.expected_supporting_fact && qa.supporting_fact_visible) checks.push(uiText("标题两件事都画出"));
    if (qa.unplanned_physical_contact === false) checks.push(uiText("无额外肢体冲突"));
    return uiText("通过{0}", checks.length ? ` · ${checks.join(" · ")}` : "");
  }
  if (status === "skipped") {
    return uiText("未检查{0}", qa.reason ? ` · ${String(qa.reason)}` : "");
  }
  const labels = {
    cover_title_not_exact: uiText("标题有错漏"),
    cover_title_not_fully_legible: uiText("标题无法完整识读"),
    cover_title_not_thumbnail_legible: uiText("手机小图看不清标题"),
    cover_title_emphasis_mismatch: uiText("标题重点词高亮错误"),
    cover_title_line_layout_mismatch: uiText("标题分行错误"),
    cover_has_extra_prominent_text: uiText("出现额外醒目文字"),
    cover_title_visual_impact_weak: uiText("标题视觉冲击不足"),
    cover_title_hierarchy_unclear: uiText("标题主次不清"),
    cover_title_obscures_critical_visual: uiText("标题遮挡关键画面"),
    cover_action_mismatch: uiText("人物动作与策划不符"),
    cover_supporting_fact_missing: uiText("标题第二件事未画出"),
    cover_has_unplanned_physical_contact: uiText("出现剧情外人物接触"),
    cover_image_missing_or_unsupported: uiText("封面文件不可检查"),
    cover_text_qa_no_verdict: uiText("检查服务没有结论"),
  };
  const issues = Array.isArray(qa.issues)
    ? qa.issues.map((item) => labels[item] || String(item)).filter(Boolean)
    : [];
  return uiText("未通过{0}", issues.length ? ` · ${issues.join(" · ")}` : qa.reason ? ` · ${String(qa.reason)}` : "");
}

function introMetaLink(label, record) {
  const url = mediaUrl(record);
  if (!url) return "";
  return `
    <div class="bgm-meta-row">
      <span>${escapeHtml(label)}</span>
      <p><a href="${escapeAttr(url)}" target="_blank">${escapeHtml(record.path || record.name || uiText("打开"))}</a></p>
    </div>
  `;
}

function backgroundMusicPanel(data) {
  const manifest = data?.manifest && typeof data.manifest === "object" ? data.manifest : {};
  const finalManifest = manifest.final_video && typeof manifest.final_video === "object" ? manifest.final_video : {};
  const finalMeta = finalManifest.metadata && typeof finalManifest.metadata === "object" ? finalManifest.metadata : {};
  const bgm = firstObject(data?.background_music, manifest.background_music, finalMeta.background_music);
  const profile = firstObject(finalMeta.music_profile, manifest.music_profile);
  const error = finalMeta.background_music_error || manifest.background_music_error || "";
  if (!bgm && !profile && !error) return "";

  const styleText = profile
    ? [
        bgmMoodLabel(profile.mood),
        bgmTempoLabel(profile.tempo),
        bgmEnergyLabel(profile.energy),
        bgmSourceLabel(profile.source),
      ].filter(Boolean).join(" / ")
    : "";
  const trackText = bgm
    ? [
        bgm.title || bgm.track_id || bgm.song_id || uiText("已混入"),
        bgm.provider ? `provider: ${bgm.provider}` : "",
        bgm.model_id ? `model: ${bgm.model_id}` : "",
      ].filter(Boolean).join(" · ")
    : "";
  const mixText = bgm
    ? [
        bgm.bpm ? `${bgm.bpm} BPM` : "",
        Number.isFinite(Number(bgm.volume)) ? `volume ${Number(bgm.volume).toFixed(2)}` : "",
        bgm.has_original_audio === true ? uiText("保留原声") : "",
        bgm.fade_in_seconds || bgm.fade_out_seconds ? `fade ${bgm.fade_in_seconds || 0}s/${bgm.fade_out_seconds || 0}s` : "",
      ].filter(Boolean).join(" · ")
    : "";
  const rows = [
    [uiText("风格"), styleText],
    [uiText("音乐"), trackText],
    [uiText("混音"), mixText],
    [uiText("状态"), error ? uiText("BGM 失败：{0}", error) : ""],
  ].filter(([, value]) => value);
  if (!rows.length) return "";
  return `
    <div class="bgm-panel">
      <div class="bgm-panel-head">
        <span>BGM</span>
        <strong>${escapeHtml(error ? uiText("未混入") : uiText("已混入"))}</strong>
      </div>
      <div class="bgm-meta-grid">
        ${rows.map(([label, value]) => `
          <div class="bgm-meta-row">
            <span>${escapeHtml(label)}</span>
            <p>${escapeHtml(value)}</p>
          </div>
        `).join("")}
      </div>
      ${bgm?.file ? `<audio controls preload="metadata" src="${escapeAttr(mediaUrl({ path: bgm.file }))}"></audio>` : ""}
      ${Array.isArray(bgm?.acts) && bgm.acts.length ? `
        <div class="voice-reference-takes">
          ${bgm.acts.map((act) => `
            <div class="voice-reference-take">
              <span>${uiText("音乐段 {0}", escapeHtml(String(act.index || "")))}</span>
              <audio controls preload="metadata" src="${escapeAttr(mediaUrl({ path: act.file }))}"></audio>
            </div>
          `).join("")}
        </div>
      ` : ""}
    </div>
  `;
}

function voiceoverManifestPanel(data) {
  const manifest = data?.manifest && typeof data.manifest === "object" ? data.manifest : {};
  const finalManifest = manifest.final_video && typeof manifest.final_video === "object" ? manifest.final_video : {};
  const finalMeta = finalManifest.metadata && typeof finalManifest.metadata === "object" ? finalManifest.metadata : {};
  const voiceover = firstObject(data?.full_video_voiceover, manifest.full_video_voiceover, finalMeta.full_video_voiceover);
  if (!voiceover) return "";
  const rows = [
    [uiText("模式"), voiceover.mode],
    [uiText("配音段数"), voiceover.segment_count ? `${voiceover.segment_count}` : ""],
    [uiText("语音轨"), voiceover.audio_path],
    [uiText("配音脚本"), voiceover.narration_script],
    [uiText("TTS 文本"), voiceover.tts_script],
    [uiText("配音分段清单"), voiceover.segments_json],
    [uiText("字幕 ASS"), voiceover.subtitle_ass],
    [uiText("字幕 SRT"), voiceover.subtitle_srt],
    [uiText("时长"), voiceover.audio_duration_seconds ? `${Number(voiceover.audio_duration_seconds).toFixed(2)}s` : ""],
  ].filter(([, value]) => value !== undefined && value !== null && String(value).trim());
  if (!rows.length) return "";
  return `
    <div class="voiceover-manifest-panel">
      <div class="voiceover-head">
        <span>${uiText("最终配音轨")}</span>
        <em>${escapeHtml(voiceover.timing_source || "synced")}</em>
      </div>
      <div class="voiceover-manifest-grid">
        ${rows.map(([label, value]) => `
          <div class="voiceover-manifest-row">
            <span>${escapeHtml(label)}</span>
            <p>${escapeHtml(String(value))}</p>
          </div>
        `).join("")}
      </div>
    </div>
  `;
}

function firstObject(...values) {
  return values.find((value) => value && typeof value === "object" && !Array.isArray(value)) || null;
}

function bgmMoodLabel(value) {
  const raw = String(value || "").trim();
  const labels = {
    suspense: uiText("悬疑"),
    tense: uiText("紧张"),
    sad: uiText("悲伤"),
    romantic: uiText("浪漫"),
    comedy: uiText("喜剧"),
    inspirational: uiText("励志"),
    warm: uiText("温暖"),
    neutral: uiText("中性"),
  };
  return labels[raw] || raw;
}

function bgmTempoLabel(value) {
  const raw = String(value || "").trim();
  return { slow: uiText("慢速"), medium: uiText("中速"), fast: uiText("快速") }[raw] || raw;
}

function bgmEnergyLabel(value) {
  const raw = String(value || "").trim();
  return { low: uiText("低能量"), mid: uiText("中能量"), high: uiText("高能量") }[raw] || raw;
}

function bgmSourceLabel(value) {
  const raw = String(value || "").trim();
  return { config: uiText("配置指定"), keyword: uiText("关键词推断"), default: uiText("默认") }[raw] || raw;
}

function profileGanttLink(data) {
  const english = uiLanguage === "en";
  const gantt = english ? data?.profile_gantt_en || data?.profile_gantt : data?.profile_gantt;
  const png = english ? data?.profile_gantt_png_en || data?.profile_gantt_png : data?.profile_gantt_png;
  const svgUrl = mediaUrl(gantt);
  const pngUrl = mediaUrl(png);
  return [
    pngUrl
      ? `<a class="video-link" href="${escapeAttr(pngUrl)}" target="_blank" rel="noopener">${english && !data.profile_gantt_png_en ? "Open original timing chart (PNG)" : uiText("打开 Profile 甘特图（PNG）")}</a>`
      : "",
    svgUrl
      ? `<a class="video-link" href="${escapeAttr(svgUrl)}" target="_blank" rel="noopener">${english && !data.profile_gantt_en ? "Open original timing chart (SVG)" : uiText("打开 Profile 甘特图（SVG）")}</a>`
      : "",
  ].filter(Boolean).join("");
}

function renderAssets() {
  const data = state.runData;
  const assets = allAssets(data);
  if (!assets.length) {
    if (state.assetGridRenderSignature !== "empty") {
      el.assetGrid.innerHTML = `<div class="subtle">${uiText("暂无素材")}</div>`;
      el.assetDetail.innerHTML = uiText("生成主体图、场景图或分镜图后会显示在这里。");
      state.assetGridRenderSignature = "empty";
      state.assetDetailRenderSignature = "empty";
    }
    return;
  }
  if (!state.selectedAssetKey || !assets.some((asset) => assetKey(asset) === state.selectedAssetKey)) {
    state.selectedAssetKey = assetKey(assets[0]);
  }
  const selected = assets.find((asset) => assetKey(asset) === state.selectedAssetKey);
  const detailSignature = assetDetailSignature(selected);
  if (detailSignature !== state.assetDetailRenderSignature) {
    state.assetDetailRenderSignature = detailSignature;
    renderAssetDetail(selected);
  } else if (assetHasVersionHistory(selected)) {
    loadAssetVersionHistory(selected, { showLoading: false });
  }
  const gridSignature = assetGridSignature(assets);
  if (gridSignature !== state.assetGridRenderSignature) {
    state.assetGridRenderSignature = gridSignature;
    el.assetGrid.innerHTML = assetSections(data);
  }
  el.assetGrid.querySelector(".asset.active")?.classList.remove("active");
  el.assetGrid.querySelector(`[data-asset="${CSS.escape(state.selectedAssetKey)}"]`)?.classList.add("active");
}

function resetAssetRenderCache() {
  state.assetGridRenderSignature = "";
  state.assetDetailRenderSignature = "";
  state.assetHistoryCache.clear();
  state.assetHistoryInFlight.clear();
}

function assetGridSignature(assets) {
  return JSON.stringify([
    state.runId || "",
    assets.map((asset) => {
      const node = productionNodeForAsset(asset);
      return [assetKey(asset), mediaUrl(asset), node?.status || asset.status || "", node?.stale_reasons || []];
    }),
  ]);
}

function assetDetailSignature(asset) {
  if (!asset) return `${state.runId || ""}:none`;
  const node = productionNodeForAsset(asset);
  return JSON.stringify([state.runId || "", state.selectedAssetKey || "", asset, node?.status || "", node?.stale_reasons || []]);
}

function assetHasVersionHistory(asset) {
  return Boolean(asset && ["subject", "prop", "scene", "storyboard", "cover"].includes(asset.kind));
}

function assetSections(data) {
  const groups = libraryAssetGroups(data);
  return groups.map(([title, assets]) => `
    <section class="asset-section">
      <div class="asset-section-head">
        <h3>${escapeHtml(title)}</h3>
        <span>${assets.length}</span>
      </div>
      ${
        assets.length
          ? `<div class="asset-section-grid">${assets.map(assetButton).join("")}</div>`
          : `<div class="asset-empty">${uiText("暂无{0}", escapeHtml(title))}</div>`
      }
    </section>
  `).join("");
}

function assetButton(asset) {
  const mediaType = asset.media_type || "image";
  const url = mediaUrl(asset);
  const node = productionNodeForAsset(asset);
  const stale = node?.status === "stale";
  const preview = mediaType === "image"
    ? `<img src="${escapeAttr(url)}" alt="" loading="lazy" decoding="async">`
    : mediaType === "video"
      ? `<video src="${escapeAttr(url)}" muted preload="none"></video>`
      : `<span class="asset-audio-mark">AUDIO</span>`;
  return `
    <button class="asset${assetKey(asset) === state.selectedAssetKey ? " active" : ""}${stale ? " stale" : ""}" type="button" data-asset="${escapeAttr(assetKey(asset))}">
      ${preview}
      ${stale ? `<span class="asset-status-badge">${uiText("设定已更新")}</span>` : ""}
      <div class="asset-name">${escapeHtml(asset.name || asset.id || "")}</div>
    </button>
  `;
}

function mergeDeliveredRunData(existing, incoming) {
  if (!incoming?.partial || !existing || existing.run_id !== incoming.run_id) return incoming;
  const merged = { ...existing, ...incoming };
  if (incoming.final_versions) {
    merged.final_versions = { ...existing.final_versions, ...incoming.final_versions };
  }
  return merged;
}

async function refreshRunDataDuringJob(job) {
  const runId = job?.run_id || state.runId;
  if (!runId || !isJobForCurrentRun(job)) return state.runData;
  if (job.status === "complete" && job.result?.run) return state.runData;
  const publication = (job.events || []).findLast((event) => JOB_ARTIFACT_EVENTS.has(event.type));
  const terminal = ["complete", "failed", "cancelled"].includes(job.status);
  if (!publication && !terminal) return state.runData;
  const revision = JSON.stringify([job.job_id, publication?.type, publication?.created_at, publication?.metadata?.id]);
  if (!terminal && revision === state.jobArtifactRevision) return state.runData;
  const planVersionAtRequest = state.planVersion;
  const project = projectContext();
  try {
    const response = await apiGet(`/api/runs/${encodeURIComponent(runId)}`);
    if (!isCurrentProject(project) || state.jobId !== job.job_id) return state.runData;
    const data = preserveLocalPlanAcrossRefresh(response, planVersionAtRequest);
    state.jobArtifactRevision = revision;
    applyRunArtifactUpdate(data);
    updateAgentSubtitle();
    return data;
  } catch {
    return state.runData;
  }
}

function maybeOpenAssetsForRunningJob(job, data) {
  if (state.autoOpenedAssetsForJob || state.selectedAssetKey || !data) return;
  if (!isJobForCurrentRun(job)) return;
  // Background generation must not take navigation control away from the user.
  if (state.activeTab !== "assets") return;
  const stage = activeWorkflowStage(job) || jobStage(job?.kind || "");
  if (!shouldOpenAssetsTab(stage)) return;
  const assets = assetsForStage(data, stage);
  if (!assets.length) return;
  state.autoOpenedAssetsForJob = true;
  state.selectedAssetKey = assetKeyForRunningAssetJob(job, assets) || assetKey(assets[assets.length - 1]);
  renderAssets();
}

function assetKeyForRunningAssetJob(job, assets) {
  if (job?.kind !== "asset" || !state.currentAssetJob) return "";
  const key = assetKey(state.currentAssetJob);
  return assets.some((asset) => assetKey(asset) === key) ? key : "";
}

function runWithUpdatedAsset(run, asset) {
  const key = assetCollectionKey(asset?.kind);
  if (!run || !key) return run;
  const assets = {
    cover: [...(run.assets?.cover || [])],
    subjects: [...(run.assets?.subjects || [])],
    props: [...(run.assets?.props || [])],
    scenes: [...(run.assets?.scenes || [])],
    storyboards: [...(run.assets?.storyboards || [])],
  };
  const list = assets[key];
  const index = list.findIndex((item) => assetKey(item) === assetKey(asset));
  if (index >= 0) {
    list[index] = { ...list[index], ...asset };
  } else {
    list.push(asset);
  }
  return { ...run, assets };
}

function assetCollectionKey(kind) {
  if (kind === "cover") return "cover";
  if (kind === "subject") return "subjects";
  if (kind === "prop") return "props";
  if (kind === "scene") return "scenes";
  if (kind === "storyboard") return "storyboards";
  return "";
}

function workflowInfo(data) {
  const plan = state.plan || data?.plan || {};
  const assets = data?.assets || {};
  const subjectStage = checklistStage(data, "subjects");
  const propStage = checklistStage(data, "props");
  const sceneStage = checklistStage(data, "scenes");
  return {
    hasPlan: Boolean(plan.title || data?.plan),
    planTitle: plan.title || "",
    subjectCount: stageDone(subjectStage, assets.subjects?.length || 0),
    propCount: stageDone(propStage, assets.props?.length || 0),
    sceneCount: stageDone(sceneStage, assets.scenes?.length || 0),
    storyboardCount: assets.storyboards?.length || 0,
    clipCount: data?.clips?.length || 0,
    expectedSubjects: stageExpected(subjectStage, plan.subjects?.length || 0),
    expectedProps: stageExpected(propStage, plan.props?.length || 0),
    expectedScenes: stageExpected(sceneStage, plan.scenes?.length || 0),
    expectedShots: plan.shots?.length || 0,
    finalVideo: data?.final_video || null,
  };
}

function checklistStage(data, stageName) {
  const stages = data?.artifact_checklist?.stages;
  if (!Array.isArray(stages)) return null;
  return stages.find((stage) => stage?.stage === stageName) || null;
}

function stageExpected(stage, fallback) {
  const value = Number(stage?.expected);
  return Number.isFinite(value) ? value : fallback;
}

function stageDone(stage, fallback) {
  const value = Number(stage?.done);
  return Number.isFinite(value) ? value : fallback;
}

function renderJobOutput(job = null, data = null) {
  if (job && !isJobForCurrentRun(job)) job = null;
  updateProjectJobStatus(job, data);
  const info = workflowInfo(data);
  const display = jobDisplayInfo(job, info);
  renderAgentProgress(job, data, display, info);
  if (!el.projectDiagnostics.open) return;
  if (job) el.diagnosticsNotice.textContent = "";
  renderJobDiagnostics(job || state.diagnosticsView?.job, data);
}

async function openProjectDiagnostics() {
  const project = projectContext();
  if (!project.runId || el.projectDiagnostics.open) return;
  const view = { job: null };
  state.diagnosticsView = view;
  el.canvasInspectorMenu.hidePopover();
  el.projectDiagnostics.showModal();
  el.projectDiagnostics.querySelector(".raw-log").open = false;
  el.projectDiagnostics.querySelector(".project-diagnostics-content").scrollTop = 0;
  const liveJob = currentRunJob();
  renderJobDiagnostics(liveJob, state.runData);
  el.diagnosticsNotice.textContent = liveJob ? "" : uiText("正在读取任务记录…");
  if (liveJob) return;

  const viewingProject = () => el.projectDiagnostics.open
    && state.diagnosticsView === view && isCurrentProject(project);
  try {
    const jobs = await apiGet("/api/jobs?run_id=" + encodeURIComponent(project.runId));
    if (!viewingProject() || currentRunJob()) return;
    const belongsToProject = (job) => job.kind !== "duplicate" && jobMatchesRun(job, project.runId);
    const latest = (jobs.active_jobs || []).find(belongsToProject) || (jobs.jobs || []).find(belongsToProject);
    if (latest?.job_id) {
      const job = await apiGet("/api/jobs/" + encodeURIComponent(latest.job_id));
      if (!viewingProject() || currentRunJob()) return;
      if (jobMatchesRun(job, project.runId)) view.job = job;
    }
    el.diagnosticsNotice.textContent = "";
    renderJobDiagnostics(currentRunJob() || view.job, state.runData);
  } catch (error) {
    if (viewingProject() && !currentRunJob()) {
      el.diagnosticsNotice.textContent = uiText("无法读取任务记录：{0}", formatCaughtError(error));
    }
  }
}

function renderJobDiagnostics(job, data) {
  const usage = apiUsageInfo(data);
  el.apiUsageDetails.innerHTML = renderApiUsageDetails(usage, data, job);

  const logs = filteredDebugLogs(job?.log || []);
  const structuredEvents = structuredJobEvents(job, data);
  const jobEvents = structuredEvents.length ? structuredEvents : friendlyEvents(logs, job);
  const events = mergeTimelineEvents([...usageTimelineEvents(usage), ...jobEvents]);
  const timelineHtml = events.length
    ? events.map(timelineItem).join("")
    : `<div class="timeline-empty">${uiText("暂无任务事件。")}</div>`;
  el.jobTimeline.innerHTML = [
    timelineHeader(events, usage, data),
    regeneratedPromptCard(job),
    jobTimeoutNoticeCard(job),
    timelineHtml,
  ].filter(Boolean).join("");
  el.jobLog.textContent = logs.length ? logs.join("\n") : uiText("暂无调试日志。");
}

function jobDisplayInfo(job, info) {
  const draft = job?.result?.planning_draft || (!job && planningProgressSnapshot()?.draft_issue);
  if (draft) {
    return {
      status: uiText("策划草稿"),
      tone: "idle",
      title: uiText("策划草稿"),
      desc: (uiLanguage === "zh" && draft.message) || uiText("已保留策划草稿，暂未进入制作。"),
      percent: 0,
    };
  }
  if (!job) {
    if (info.finalVideo) {
      return {
        status: uiText("完成"),
        tone: "complete",
        title: uiText("最终视频已生成"),
        desc: uiText("可以在下方预览，也可以继续修改素材后重拼。"),
        percent: 100,
      };
    }
    if (state.plan) {
      const total = workflowTotal(info);
      const done = workflowDone(info);
      return {
        status: uiText("就绪"),
        tone: "idle",
        title: uiText("策划已就绪"),
        desc: uiText("按生产流程生成主体图、场景图、分镜图和最终视频。"),
        percent: total ? Math.round((done / total) * 100) : 0,
      };
    }
    return {
      status: uiText("空闲"),
      tone: "idle",
      title: uiText("等待任务"),
        desc: uiText("生成策划后，可以按生产流程逐步生成素材和视频。"),
      percent: 0,
    };
  }

  const stage = activeWorkflowStage(job) || jobStage(job.kind);
  const percent = progressPercent(job, stage, info);
  const latest = latestMeaningfulJobEvent(job);
  const liveProgressMessage = uiLanguage === "zh" ? String(job?.progress?.message || "").trim() : "";
  const assetTarget = job.kind === "asset" ? currentAssetJobText() : "";
  const action = assetTarget ? uiText("重生成{0}", assetTarget) : stageAction(stage);
  const elapsed = elapsedText(job);
  const planningRequest = stage === "plan" ? planningRequestInfo(job) : null;
  if (job.status === "failed") {
    return {
      status: uiText("失败"),
      tone: "danger",
      title: uiText("{0}失败", action),
      desc: localizedJobError(job) || latest?.title || uiText("任务执行失败，请查看调试日志。"),
      percent: stage === "plan" ? 0 : percent,
      percentLabel: stage === "plan" ? uiText("未产出") : "",
    };
  }
  if (job.status === "complete") {
    return {
      status: uiText("完成"),
      tone: "complete",
      title: uiText("{0}完成", action),
      desc: elapsed ? uiText("耗时 {0}。{1}", elapsed, latest?.title || uiText("产物已更新。")) : latest?.title || uiText("产物已更新。"),
      percent: 100,
    };
  }
  if (job.status === "cancelled") {
    return {
      status: uiText("已停止"),
      tone: "idle",
      title: uiText("{0}已停止", action),
      desc: (uiLanguage === "zh" ? job.error : "") || uiText("任务已停止。已经完成的产物会保留，未开始的后续项不会继续生成。"),
      percent,
    };
  }
  if (job.status === "cancelling") {
    return {
      status: uiText("正在停止"),
      tone: "running",
      title: uiText("{0}正在停止", action),
      desc: (uiLanguage === "zh" ? job.error : "") || uiText("停止请求已提交，正在等待当前外部调用退出并释放项目写锁。"),
      percent: Math.max(8, percent),
    };
  }
  if (job.status === "queued") {
    return {
      status: uiText("排队"),
      tone: "running",
      title: uiText("{0}等待开始", action),
      desc: assetTarget ? uiText("任务已提交：{0}", assetTarget) : uiText("任务已提交，正在等待服务调度。"),
      percent: Math.max(3, percent),
    };
  }
  return {
    status: planningRequest?.retryCount ? uiText("重试中") : uiText("运行中"),
    tone: "running",
    title: planningRequest ? planningRequest.title : uiText("正在{0}", action),
    desc: [
      elapsed ? uiText("已用 {0}", elapsed) : "",
      planningRequest?.detail || liveProgressMessage || latest?.title || (assetTarget ? uiText("正在处理：{0}", assetTarget) : uiText("正在处理生成请求")),
    ].filter(Boolean).join(" · "),
    percent,
    indeterminate: Boolean(planningRequest),
  };
}

function latestMeaningfulJobEvent(job) {
  const structured = structuredJobEvents(job);
  const meaningful = structured.filter((event) =>
    event.stage !== "system"
    && !["queue_waiting", "runtime_status"].includes(String(event.type || ""))
  );
  if (meaningful.length) return meaningful.at(-1);
  return friendlyEvents(filteredDebugLogs(job?.log || []), job)
    .filter((event) => event.stage !== "system")
    .at(-1);
}

function planningRequestInfo(job) {
  const logs = Array.isArray(job?.log) ? job.log : [];
  const streamedCharacters = logs.reduce((latest, line) => {
    const match = String(line || "").match(/\[stream\]\s+received\s+(\d+)\s+characters/i);
    return match ? Math.max(latest, Number(match[1] || 0)) : latest;
  }, 0);
  if (streamedCharacters > 0) {
    return {
      retryCount: 0,
      title: uiText("正在接收策划内容"),
      detail: uiText("已接收 {0} 个字符 · 首批节点会先显示，生产信息随后补齐", formatInteger(streamedCharacters)),
    };
  }
  const retries = logs
    .map((line) => String(line || "").match(/\[retry\].*attempt\s+(\d+)\/(\d+)/i))
    .filter(Boolean);
  if (!retries.length) {
    return {
      retryCount: 0,
      title: uiText("正在搭建故事节点"),
      detail: uiText("故事与分镜节点先返回画布，翻译、音色和生产信息随后补齐"),
    };
  }
  const latest = retries.at(-1);
  const failedAttempts = Number(latest[1] || retries.length);
  const totalAttempts = Number(latest[2] || failedAttempts) + 1;
  const currentAttempt = Math.min(failedAttempts + 1, totalAttempts);
  return {
    retryCount: failedAttempts,
    title: uiText("策划请求超时，正在重试"),
    detail: uiText("第 {0}/{1} 次请求 · 前 {2} 次未在超时时间内返回", currentAttempt, totalAttempts, failedAttempts),
  };
}

function currentAssetJobText() {
  const asset = state.currentAssetJob;
  if (!asset) return "";
  const label = assetKindLabel(asset.kind);
  const name = asset.name || asset.id || "";
  return name ? `${label}：${name}` : label;
}

function planningProgressSnapshot(job = state.lastJob) {
  const progress = [job?.planning_progress, state.runData?.planning_progress].find((value) => (
    value && value.run_id === state.runId && Array.isArray(value.steps)
  ));
  if (!progress) return null;
  const jobStarted = Number(job?.started_at || job?.created_at || 0);
  if (isPlanningJob(job) && jobMatchesRun(job, state.runId) && jobStarted
      && Number(progress.started_at || 0) < jobStarted - 0.1) return null;
  return progress;
}

function hasPlanningDraft(progress) {
  return progress?.status === "draft" || (progress?.status === "failed" && progress.steps.some((step) => step.result));
}

function planningStepStatus(step, job) {
  if (step.status === "running" && ["failed", "cancelled"].includes(job?.status)) return job.status;
  return step.status || "pending";
}

function planningStepBrief(step) {
  const result = step.result || {};
  if (step.id === "story") return result.story || result.summary || result.title || uiText("先写清人物要做什么，以及故事如何结束。");
  if (step.id === "screenplay") {
    const count = result.shots?.length || result.scenes?.reduce((sum, scene) => sum + (scene.units?.length || 0), 0);
    return count ? uiText("已生成 {0} 个视频片段的动作与台词，点击查看正文。", count) : uiText("根据故事写出完整行动和对白。");
  }
  if (step.id === "assets") {
    return step.result ? uiText("{0} 位角色 · {1} 个场景 · {2} 件道具", result.subjects?.length || 0, result.scenes?.length || 0, result.props?.length || 0)
      : uiText("为剧本中的人物、场景和道具补齐生成设定。");
  }
  if (step.total_batches) return uiText("已完成 {0}/{1} 批分镜安排", step.completed_batches || 0, step.total_batches);
  return result.shots?.length ? uiText("{0} 个分镜已安排好人物、场景和道具。", result.shots.length) : uiText("逐批安排每个分镜的画面和素材引用。");
}

function planningStepElapsed(step) {
  if (!step.started_at) return "";
  const seconds = Math.max(0, Math.round((Number(step.finished_at) || Date.now() / 1000) - Number(step.started_at)));
  return seconds >= 60 ? uiText("{0}分{1}秒", Math.floor(seconds / 60), seconds % 60) : uiText("{0}秒", seconds);
}

function planningShotResultHtml(result, progress, people) {
  // Older snapshots omitted framing fields; the same run's final plan retains them.
  const plan = !progress || progress.status === "complete" ? state.plan : null;
  const assets = progress?.steps.find((item) => item.id === "assets")?.result;
  const index = (kind) => new Map([
    ...(plan?.[kind] || []), ...(assets?.[kind] || []), ...(result[kind] || []),
  ].filter((item) => item?.id).map((item) => [item.id, item]));
  const scenes = index("scenes");
  const props = index("props");
  const plannedShots = new Map((plan?.shots || []).map((shot) => [shot.id, shot]));
  const field = (label, text) => typeof text === "string" && text.trim()
    ? `<p><strong>${label}：</strong>${escapeHtml(text)}</p>` : "";
  const shots = result.shots || [];
  if (!shots.length) return `<p class="subtle">${result.completed_shot_ids?.length
    ? uiText("已完成 {0} 个镜头的画面安排，正在汇总取景与站位。", result.completed_shot_ids.length)
    : uiText("画面安排尚未返回。")}</p>`;
  return shots.map((item, position) => {
    const shot = { ...plannedShots.get(item.id), ...item };
    const opening = shot.opening_frame || shot.visual_directive?.opening_frame || {};
    const spatial = shot.spatial_state || shot.visual_directive?.spatial_state || {};
    const composition = opening.composition || {};
    const scene = scenes.get(shot.scene_id);
    const stations = { ...Object.fromEntries((scene?.stations || []).map((entry) => [entry.id, entry.description])),
      ...spatial.station_descriptions };
    const positions = spatial.opening_positions || Object.fromEntries(
      (shot.initial_positions || []).map((entry) => [entry.subject_id, entry.station_id]));
    const subjectIds = opening.subject_ids || (Object.keys(positions).length ? Object.keys(positions) : shot.subjects || []);
    const propIds = opening.prop_ids || shot.props || [];
    const initialState = opening.description || spatial.opening_state ? [] : shot.initial_state || [];
    return `<section class="planning-result-shot"><h3>${uiText("第 {0} 镜{1}{2}", position + 1, shot.title ? ` · ${escapeHtml(shot.title)}` : "", shot.duration_seconds ? uiText(" · {0} 秒", escapeHtml(shot.duration_seconds)) : "")}</h3>
      ${field(uiText("场景"), scene?.name || shot.scene_id)}
      ${field(uiText("首帧画面"), opening.description || spatial.opening_state)}
      ${field(uiText("取景"), composition.framing)}
      ${field(uiText("画面重点"), composition.focus)}
      ${field(uiText("首帧人物与站位"), subjectIds.map((id) => {
        const name = people.get(id)?.name || id;
        return positions[id] ? `${name}：${stations[positions[id]] || positions[id]}` : name;
      }).join("；"))}
      ${field(uiText("首帧道具"), propIds.map((id) => {
        const name = props.get(id)?.name || id;
        return opening.prop_states?.[id] ? `${name}：${opening.prop_states[id]}` : name;
      }).join("；"))}
      ${field(uiText("首帧状态"), initialState.map(([id, text]) => `${people.get(id)?.name || props.get(id)?.name || scenes.get(id)?.name || id}：${text}`).join("；"))}
    </section>`;
  }).join("");
}

function planningStepResultHtml(step, progress = planningProgressSnapshot()) {
  const result = step.result;
  if (!result) return `<p class="subtle">${uiText("本步骤还没有返回可查看的结果。")}</p>`;
  const paragraph = (text) => typeof text === "string" && text.trim() ? `<p>${escapeHtml(text)}</p>` : "";
  if (step.id === "story") {
    return `<h3>${escapeHtml(result.title || uiText("故事梗概"))}</h3>${paragraph(result.story || result.summary)}`;
  }
  const screenplay = progress?.steps.find((item) => item.id === "screenplay")?.result;
  const assets = progress?.steps.find((item) => item.id === "assets")?.result;
  const people = new Map([
    ...(!progress || progress.status === "complete" ? state.plan?.subjects || [] : []),
    ...(assets?.subjects || []),
    ...(screenplay?.characters || []),
    ...(result.characters || []),
  ].filter((person) => person?.id && typeof person.name === "string" && person.name.trim())
    .map((person) => [person.id, person]));
  if (step.id === "assets") {
    return [[uiText("人物"), result.subjects, people], [uiText("场景"), result.scenes], [uiText("道具"), result.props]].map(([title, items, identities]) => `
      <section><h3>${title} · ${items?.length || 0}</h3>${(items || []).map((item) => `
        <div class="planning-result-row"><strong>${escapeHtml(item.name || identities?.get(item.id)?.name || item.id || title)}</strong>${paragraph(item.description || item.role || identities?.get(item.id)?.role)}</div>
      `).join("") || `<p class="subtle">${uiText("无")}</p>`}</section>
    `).join("");
  }
  if (step.id === "shots") return planningShotResultHtml(result, progress, people);
  const shots = Array.isArray(result.shots) ? result.shots : (result.scenes || []).flatMap((scene) => (
    (scene.units || []).map((unit) => ({ ...unit, location: scene.location, time: scene.time }))
  ));
  return shots.map((shot, index) => `
    <section class="planning-result-shot"><h3>${index + 1}. ${escapeHtml(shot.title || shot.location || shot.id || uiText("视频片段"))}</h3>
      ${paragraph(shot.action || shot.description || shot.start_description)}
      ${(shot.dialogues || []).map((line) => `<p class="planning-result-dialogue"><strong>${escapeHtml(people.get(line.speaker)?.name || line.speaker || uiText("角色"))}：</strong>${escapeHtml(line.text || "")}</p>`).join("")}
      ${Array.isArray(shot.dialogues) && !shot.dialogues.length ? `<p class="subtle">${uiText("无对白，保留动作与表演。")}</p>` : ""}
    </section>
  `).join("");
}

function bindPlanningStepInteractions(root, job = state.lastJob) {
  if (!root) return;
  const progress = planningProgressSnapshot(job);
  const inspector = root.querySelector(".production-node-inspector");
  if (!progress || !inspector) return;
  const open = (identity) => {
    const step = progress.steps.find((item) => item.id === identity);
    if (!step?.result) return;
    state.planningStepSelection = { runId: state.runId, revision: progress.revision, stepId: identity };
    state.selectedProductionNodeId = "";
    const resultHtml = planningStepResultHtml(step, progress);
    const signature = JSON.stringify([uiLanguage, progress.revision, progress.status, step.id, step.status, resultHtml]);
    if (inspector.classList.contains("is-open") && inspector.planningResultSignature === signature) return;
    inspector.planningResultSignature = signature;
    const scroll = inspector.scrollTop;
    inspector.classList.add("is-open", "is-plan", "is-planning-step");
    inspector.innerHTML = `
      <div class="production-inspector-head"><div><span>${uiText("策划步骤 · {0}", escapeHtml(productionStatusLabel(planningStepStatus(step, job))))}</span><strong>${escapeHtml(uiText(step.title))}</strong></div>
        <button type="button" data-planning-step-close aria-label="${uiText("关闭详情")}">×</button></div>
      ${progress.status !== "complete" ? `<p class="planning-result-notice">${uiText("当前步骤结果供预览；完整策划通过后才会进入生产。")}</p>` : ""}
      <div class="planning-step-result">${resultHtml}</div>`;
    inspector.scrollTop = scroll;
    inspector.querySelector("[data-planning-step-close]").addEventListener("click", () => {
      state.planningStepSelection = null;
      inspector.classList.remove("is-open", "is-planning-step");
    });
  };
  root.querySelectorAll("[data-planning-step-open]").forEach((button) => {
    button.addEventListener("click", (event) => {
      event.stopPropagation();
      open(button.dataset.planningStepOpen);
    });
  });
  const selected = state.planningStepSelection;
  if (selected?.runId === state.runId && selected.revision === progress.revision) open(selected.stepId);
}

function renderLivePlanningCanvas(job) {
  const viewport = el.emptyState.querySelector(".planning-steps-viewport");
  const inspector = el.emptyState.querySelector(".production-node-inspector");
  const sameRun = el.emptyState.dataset.planningRunId === state.runId;
  const top = sameRun ? viewport?.scrollTop || 0 : 0;
  const detailTop = sameRun ? inspector?.scrollTop || 0 : 0;
  el.emptyState.dataset.planningRunId = state.runId || "";
  el.emptyState.innerHTML = renderPlanningNodeCanvas(job);
  if (sameRun && inspector?.classList.contains("is-open") && state.planningStepSelection?.runId === state.runId
      && state.planningStepSelection.revision === planningProgressSnapshot(job)?.revision) {
    el.emptyState.querySelector(".production-node-inspector").replaceWith(inspector);
  }
  const next = el.emptyState.querySelector(".planning-steps-viewport");
  if (next) next.scrollTop = top;
  bindPlanningStepInteractions(el.emptyState, job);
  const nextInspector = el.emptyState.querySelector(".production-node-inspector");
  if (nextInspector) nextInspector.scrollTop = detailTop;
}

function renderPlanningNodeCanvas(job) {
  const progress = planningProgressSnapshot(job);
  const steps = progress?.steps || [
    { id: "story", title: uiText("故事梗概"), status: "pending" },
    { id: "screenplay", title: uiText("剧本与台词"), status: "pending" },
    { id: "assets", title: uiText("人物、场景与道具设定"), status: "pending" },
    { id: "shots", title: uiText("分镜安排"), status: "pending" },
  ];
  const failed = ["failed", "cancelled"].includes(job?.status);
  const draft = hasPlanningDraft(progress);
  const complete = steps.filter((step) => step.status === "complete").length;
  const detail = draft ? ((uiLanguage === "zh" && progress.draft_issue?.message) || localizedJobError(job)
      || uiText("已保留策划草稿，暂未进入制作。"))
    : failed ? (localizedJobError(job) || uiText("策划已停止，已完成步骤仍可查看。"))
      : complete === steps.length ? uiText("各步内容已生成，正在检查并发布完整策划。")
      : uiText("每一步完成就会显示结果，可先阅读，后续步骤继续生成。");
  return `
    <div class="production-canvas planning-node-canvas">
      <div class="production-canvas-status">
        <span>${uiText("{0} 个策划节点", steps.length)}</span><span>${uiText("{0}/{1} 已完成", complete, steps.length)}</span>
        <span>${draft ? uiText("策划草稿") : failed ? uiText("已停止") : uiText("逐步返回")}</span>
      </div>
      <div class="production-canvas-viewport planning-steps-viewport">
        <div class="planning-steps-heading"><h3>${state.plan ? uiText("重新生成故事策划") : uiText("故事策划")}</h3><p>${escapeHtml(detail)}</p></div>
        <div class="planning-step-grid">${steps.map((step, index) => {
          const status = planningStepStatus(step, job);
          const message = uiLanguage === "zh" ? step.message
            : status === "failed" || status === "cancelled" ? uiText("策划已停止，已完成步骤仍可查看。")
              : step.attempt && step.max_attempts && step.message ? `Attempt ${step.attempt}/${step.max_attempts}` : "";
          return `<article class="production-node planning-step-card status-${escapeAttr(status)}" data-planning-step="${escapeAttr(step.id)}">
            <div class="production-node-head"><span>${String(index + 1).padStart(2, "0")} · ${escapeHtml(uiText(step.title))}</span><b>${status === "pending" ? (failed ? uiText("未执行") : uiText("等待")) : escapeHtml(productionStatusLabel(status))}</b></div>
            <div class="planning-step-body"><p>${escapeHtml(planningStepBrief(step))}</p>
              ${message ? `<span class="planning-step-message">${escapeHtml(message)}</span>` : ""}</div>
            <div class="planning-step-footer"><span>${escapeHtml(planningStepElapsed(step))}</span>
              <button type="button" data-planning-step-open="${escapeAttr(step.id)}" ${!step.result ? "disabled" : ""}>${step.result ? uiText("查看已生成内容") : uiText("等待结果")}</button></div>
          </article>`;
        }).join("")}</div>
      </div>
      <aside class="production-node-inspector" aria-live="polite"></aside>
    </div>
  `;
}

function renderCanvasWelcome() {
  return "";
}

function isPlanningJob(job) {
  return jobStage(job?.kind || "") === "plan";
}

function formatBytes(value) {
  const bytes = Number(value || 0);
  if (!Number.isFinite(bytes) || bytes <= 0) return "0 B";
  if (bytes < 1024) return `${Math.round(bytes)} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  if (bytes >= 1024 * 1024 * 1024) return `${(bytes / 1024 / 1024 / 1024).toFixed(1)} GB`;
  return `${(bytes / 1024 / 1024).toFixed(1)} MB`;
}

function renderAgentProgress(job = null, data = null, display = null, info = null) {
  if (!el.agentProgress) return;
  const visible = job && ["queued", "running", "cancelling", "failed"].includes(job.status);
  if (!visible || !display) {
    if (el.agentProgress.firstElementChild) el.agentProgress.replaceChildren();
    return;
  }
  const stage = activeWorkflowStage(job) || jobStage(job.kind);
  const counts = workflowStageCountText(info, stage, job);
  const activeItem = activeJobItem(job);
  const identifiers = [job.run_id ? `run ${job.run_id}` : "", job.job_id ? `job ${job.job_id}` : ""].filter(Boolean).join(" · ");
  let card = el.agentProgress.querySelector(".agent-progress-card");
  if (!card) {
    el.agentProgress.innerHTML = `
    <section class="agent-progress-card" aria-live="polite">
      <div class="agent-progress-top">
        <div><span data-agent-progress-status></span><strong data-agent-progress-title></strong></div>
        <em data-agent-progress-percent></em>
      </div>
      <div class="agent-progress-bar"><span></span></div>
      <div class="agent-progress-meta" data-agent-progress-meta></div>
      <details class="agent-progress-ids"><summary data-ui-text="任务标识">${uiText("任务标识")}</summary><span></span></details>
    </section>`;
    card = el.agentProgress.querySelector(".agent-progress-card");
  }
  if (!card) return;
  card.className = [
    "agent-progress-card",
    display.tone || "running",
    display.indeterminate ? "indeterminate" : "",
  ].filter(Boolean).join(" ");
  card.querySelector("[data-agent-progress-status]").textContent = display.status || uiText("运行中");
  card.querySelector("[data-agent-progress-title]").textContent = display.title || uiText("正在处理");
  card.querySelector("[data-agent-progress-percent]").textContent = display.percentLabel || (display.indeterminate
    ? uiText("处理中")
    : `${String(display.percent || 0)}%`);
  card.querySelector(".agent-progress-bar span").style.width = `${display.indeterminate
    ? 32
    : Math.max(0, Math.min(100, Number(display.percent || 0)))}%`;
  card.querySelector("[data-agent-progress-meta]").textContent = [
    activeItem ? uiText("当前：{0}", activeItem) : "",
    counts,
    display.desc,
  ].filter(Boolean).join(" · ");
  const identifierDetails = card.querySelector(".agent-progress-ids");
  identifierDetails.hidden = !identifiers;
  identifierDetails.querySelector("span").textContent = identifiers;
}

function workflowStageCountText(info, stage, job = null) {
  if (!info) return "";
  const progress = job?.progress && typeof job.progress === "object" ? job.progress : null;
  const progressTotal = Number(progress?.total || 0);
  if (progressTotal > 0) {
    const processed = Number(progress.processed || 0);
    const failed = Number(progress.failed || 0);
    const active = Array.isArray(progress.active) ? progress.active.length : 0;
    return [
      `${uiText(progress.label || stageAction(stage))} ${processed}/${progressTotal}`,
      active ? uiText("生成中 {0}", active) : "",
      failed ? uiText("失败 {0}", failed) : "",
    ].filter(Boolean).join(" · ");
  }
  const rows = {
    subjects: [uiText("主体图"), info.subjectCount, info.expectedSubjects],
    props: [uiText("道具图"), info.propCount, info.expectedProps],
    scenes: [uiText("场景图"), info.sceneCount, info.expectedScenes],
    storyboards: [uiText("分镜图"), info.storyboardCount, info.expectedShots],
    clips: [uiText("片段视频"), info.clipCount, info.expectedShots],
  };
  const row = rows[stage];
  if (row && Number(row[2] || 0) > 0) return `${row[0]} ${countText(row[1], row[2])}`;
  if (stage === "full") {
    return [
      info.expectedShots ? uiText("分镜 {0}", countText(info.storyboardCount, info.expectedShots)) : "",
      info.expectedShots ? uiText("片段 {0}", countText(info.clipCount, info.expectedShots)) : "",
    ].filter(Boolean).join(" · ");
  }
  return "";
}

function activeJobItem(job) {
  const progressActive = Array.isArray(job?.progress?.active) ? job.progress.active : [];
  if (progressActive.length) {
    const labels = progressActive
      .slice(0, 3)
      .map((item) => String(item?.name || item?.id || "").trim())
      .filter(Boolean);
    const remaining = progressActive.length - labels.length;
    return `${labels.join("、")}${remaining > 0 ? uiText(" 等 {0} 个", progressActive.length) : ""}`;
  }
  const events = Array.isArray(job?.events) ? job.events : [];
  const completed = new Set();
  for (let index = events.length - 1; index >= 0; index -= 1) {
    const event = events[index] || {};
    const type = String(event.type || "");
    const metadata = event.metadata && typeof event.metadata === "object" ? event.metadata : {};
    const id = String(metadata.id || metadata.shot_id || "").trim();
    if (["item_complete", "item_skipped"].includes(type) && id) {
      completed.add(id);
      continue;
    }
    if (["item_started", "provider_started"].includes(type) && id && !completed.has(id)) {
      const label = metadata.name || metadata.shot_title || id;
      const kind = event.stage || metadata.kind || uiText("素材");
      const localizedKind = agentStageLabel(kind) === kind ? assetKindLabel(kind) : agentStageLabel(kind);
      return `${localizedKind} ${label}`;
    }
  }
  return "";
}

function timelineItem(event) {
  return `
    <div class="timeline-item ${escapeAttr(event.tone || "")}">
      <div class="timeline-dot"></div>
      <div>
        <div class="timeline-title">${escapeHtml(event.title)}</div>
        ${event.detail ? `<div class="timeline-detail">${escapeHtml(event.detail)}</div>` : ""}
      </div>
    </div>
  `;
}

function timelineHeader(events, usage, data = null) {
  const apiCount = Number(usage?.call_count_total || usage?.call_count || usage?.calls?.length || 0);
  const eventCount = Array.isArray(events) ? events.length : 0;
  return `
    <div class="timeline-head">
      <span>${uiText("事件记录")}</span>
      ${runTraceLink(data)}
      ${imageAttemptsLink(data)}
      <em>${escapeHtml(uiText("{0} 条 · API {1} 条", formatInteger(eventCount), formatInteger(apiCount)))}</em>
    </div>
  `;
}

function usageTimelineEvents(usage) {
  const calls = Array.isArray(usage?.calls) ? usage.calls : [];
  return calls
    .filter((call) => call && typeof call === "object")
    .map((call, index) => {
      const meta = usageCallMeta(call);
      const stage = `${usageLabel(call.stage || "unknown")}${meta ? ` / ${meta}` : ""}`;
      const detail = [
        call.model || call.provider || "unknown model",
        `tokens ${formatInteger(call.total_tokens)}`,
        `in ${formatInteger(call.input_tokens)} / out ${formatInteger(call.output_tokens)}`,
        call.reasoning_tokens ? `reasoning ${formatInteger(call.reasoning_tokens)}` : "",
        call.image_tokens ? `image ${formatInteger(call.image_tokens)}` : "",
        `cost ${formatCallCost(call)}`,
        call.latency_ms ? uiText("耗时 {0}", formatDurationLongMs(call.latency_ms)) : "",
        call.retry_count ? `retry ${formatInteger(call.retry_count)}` : "",
        call.created_at ? formatUsageCallTime(call.created_at) : "",
      ].filter(Boolean).join(" · ");
      return {
        title: `API #${index + 1}：${stage}`,
        detail,
        tone: "api",
        stage: call.stage || "",
        created_at: Number(call.created_at || 0),
      };
    });
}

function mergeTimelineEvents(events) {
  return [...(events || [])]
    .filter((event) => event && typeof event === "object")
    .sort((left, right) => {
      const leftTime = Number(left.created_at || 0);
      const rightTime = Number(right.created_at || 0);
      if (leftTime && rightTime && leftTime !== rightTime) return leftTime - rightTime;
      return 0;
    });
}

function productionEventTitle(event, job) {
  if (uiLanguage !== "en") return String(event.message || "");
  if (event.type === "failed") return localizedJobError(job) || "Job failed";
  const metadata = event.metadata || {};
  if (event.type === "shot_count_adjusted") {
    return `Shot count adjusted from ${metadata.requested_shot_count} to ${metadata.actual_shot_count}`;
  }
  const label = ENGLISH_JOB_EVENTS[event.type] || "Production update";
  const stage = ENGLISH_JOB_STAGES[event.stage];
  const item = metadata.id || metadata.shot_id;
  return [stage, label, item].filter(Boolean).join(" · ");
}

function structuredJobEvents(job, data = null) {
  const events = Array.isArray(job?.events) ? job.events : [];
  const evaluations = Array.isArray(data?.evaluations?.evaluations) ? data.evaluations.evaluations : [];
  return events
    .filter((event) => event && typeof event === "object" && event.message)
    .map((event) => {
      const type = String(event.type || "");
      const rawMetadata = event.metadata && typeof event.metadata === "object" ? event.metadata : {};
      const metadata = {
        ...evaluationMetadataForTimeline(event, rawMetadata, evaluations),
        ...rawMetadata,
      };
      const detail = [
        event.stage ? `stage: ${uiLanguage === "en" ? ENGLISH_JOB_STAGES[event.stage] || event.stage : event.stage}` : "",
        metadata.id ? `id: ${metadata.id}` : "",
        metadata.attempt ? `attempt: ${metadata.attempt}${metadata.attempts ? `/${metadata.attempts}` : ""}` : "",
        timelineScore(metadata.semantic_score),
        ...(uiLanguage === "zh" ? [
          metadata.reason ? `reason: ${clipText(metadata.reason, 260)}` : "",
          metadata.semantic_reason && metadata.semantic_reason !== metadata.reason ? `semantic: ${clipText(metadata.semantic_reason, 220)}` : "",
          metadata.issues ? `issues: ${formatTimelineList(metadata.issues)}` : "",
          metadata.warnings ? `warnings: ${formatTimelineList(metadata.warnings)}` : "",
          metadata.repair_instruction ? `repair: ${clipText(metadata.repair_instruction, 260)}` : "",
        ] : []),
        referenceConsistencyTimelineDetail(metadata.reference_consistency),
        event.created_at ? formatUsageCallTime(event.created_at) : "",
      ].filter(Boolean).join(" · ");
      return {
        title: productionEventTitle(event, job),
        detail,
        type,
        tone: eventTone(type),
        stage: event.stage || "",
        item_id: String(metadata.id || metadata.shot_id || ""),
        created_at: Number(event.created_at || 0),
      };
    });
}

function evaluationMetadataForTimeline(event, metadata, evaluations) {
  const type = String(event?.type || "");
  if (!["quality_failed", "item_complete"].includes(type)) return {};
  const id = String(metadata?.id || metadata?.shot_id || "");
  if (!id || !Array.isArray(evaluations) || !evaluations.length) return {};
  const stage = String(event?.stage || "");
  const eventTime = Number(event?.created_at || 0);
  const matches = evaluations
    .filter((row) => {
      if (!row || typeof row !== "object") return false;
      if (String(row.id || "") !== id) return false;
      if (stage && String(row.stage || "") !== stage) return false;
      if (String(row.status || "") !== "fail") return false;
      const rowTime = Number(row.created_at || 0);
      return !eventTime || !rowTime || rowTime <= eventTime + 30;
    })
    .sort((left, right) => Number(right.created_at || 0) - Number(left.created_at || 0));
  const row = matches[0];
  if (!row) return {};
  const semantic = row.semantic && typeof row.semantic === "object" ? row.semantic : {};
  return {
    issues: row.issues || [],
    warnings: row.warnings || [],
    reason: semantic.reason || "",
    semantic_reason: semantic.reason || "",
    semantic_score: semantic.score,
    repair_instruction: semantic.repair_instruction || "",
    reference_consistency: semantic.reference_consistency || null,
  };
}

function formatTimelineList(value) {
  if (Array.isArray(value)) return clipText(value.filter(Boolean).slice(0, 6).join("; "), 320);
  return clipText(String(value || ""), 320);
}

function timelineScore(value) {
  if (value === undefined || value === null || value === "") return "";
  const number = Number(value);
  return Number.isFinite(number) ? `score: ${number.toFixed(2)}` : "";
}

function referenceConsistencyTimelineDetail(value) {
  if (!value || typeof value !== "object") return "";
  const status = String(value.status || "");
  const missing = formatTimelineList(value.missing_or_wrong_ids || []);
  const swapped = formatTimelineList(value.swapped_or_confused_ids || []);
  const reason = String(value.reason || "");
  const parts = [
    status && status !== "pass" && status !== "not_applicable" ? `reference: ${status}` : "",
    missing ? `missing/wrong: ${missing}` : "",
    swapped ? `swapped/confused: ${swapped}` : "",
    uiLanguage === "zh" && reason && status !== "not_applicable" ? `reference reason: ${reason}` : "",
  ].filter(Boolean);
  return parts.join(" · ");
}

function eventTone(type) {
  if (["failed", "error", "quality_failed", "provider_failed", "stale_lock"].includes(type)) return "danger";
  if (type === "quality_warning") return "warning";
  if (["complete", "item_complete", "stage_complete", "quality_pass", "provider_complete", "attempt_saved"].includes(type)) return "complete";
  if (["cancelled", "cancel_requested"].includes(type)) return "danger";
  if (["started", "item_started", "stage_started", "queued", "queue_waiting", "quality_retry", "parallel_started", "provider_started", "local_evaluation_started", "semantic_evaluation_started"].includes(type)) return "running";
  return "";
}

function jobTimeoutNoticeCard(job) {
  const event = jobTimeoutNotice(job);
  return event ? timelineItem(event) : "";
}

function jobTimeoutNotice(job) {
  if (!job?.started_at || !["queued", "running", "cancelling"].includes(job.status)) return null;
  const limitSeconds = jobTimeoutLimitSeconds(job.kind || "");
  if (!limitSeconds) return null;
  const elapsedSeconds = Math.max(0, Date.now() / 1000 - Number(job.started_at));
  if (elapsedSeconds < limitSeconds * 0.8) return null;
  const overLimit = elapsedSeconds >= limitSeconds;
  return {
    tone: overLimit ? "danger" : "running",
    title: overLimit ? uiText("任务可能超时") : uiText("任务接近超时"),
    detail: [
      uiText("已运行 {0}", formatDurationLongMs(elapsedSeconds * 1000)),
      uiText("建议上限 {0}", formatDurationLongMs(limitSeconds * 1000)),
      uiText("如果底层 API 超时，会自动进入任务错误并生成 debug_id。"),
    ].join(" · "),
  };
}

function jobTimeoutLimitSeconds(kind) {
  const stage = jobStage(kind || "");
  const limits = {
    plan: 10 * 60,
    subjects: 30 * 60,
    props: 30 * 60,
    scenes: 30 * 60,
    storyboards: 60 * 60,
    clips: 2 * 60 * 60,
    final: 15 * 60,
    asset: 15 * 60,
    full: 3 * 60 * 60,
  };
  return limits[stage] || 30 * 60;
}

function regeneratedPromptCard(job) {
  if (job?.kind !== "asset" || job.status !== "complete") return "";
  const asset = job.result?.asset || findCurrentAssetJobRecord();
  const prompt = asset?.prompt || "";
  if (!prompt) {
    return `
      <div class="job-prompt-card missing">
        <div class="job-prompt-title">${uiText("本次重生成 Prompt")}</div>
        <div class="job-prompt-empty">${uiText("任务已完成，但返回结果里没有读取到 prompt。请检查该图片旁边的 .prompt.txt 文件是否生成。")}</div>
      </div>
    `;
  }
  return `
    <details class="job-prompt-card" open>
      <summary>
        <span>${uiText("本次重生成 Prompt")}</span>
        <span>${escapeHtml(assetKindLabel(asset.kind))} · ${escapeHtml(asset.id || asset.name || "")}</span>
      </summary>
      <pre>${escapeHtml(prompt)}</pre>
    </details>
  `;
}

function findCurrentAssetJobRecord() {
  if (!state.currentAssetJob || !state.runData) return null;
  const key = assetKey(state.currentAssetJob);
  return allAssets(state.runData).find((asset) => assetKey(asset) === key) || null;
}

function friendlyEvents(logs, job = null) {
  const events = logs
    .map(parseTaskLogLine)
    .filter(Boolean)
    .slice(-12);
  if (!events.length && job?.kind === "asset" && state.currentAssetJob) {
    return [{
      tone: job.status === "failed" ? "danger" : job.status === "complete" ? "complete" : "running",
      title: job.status === "complete"
        ? uiText("已重新生成{0}", currentAssetJobText())
        : uiText("正在重新生成{0}", currentAssetJobText()),
      detail: job.status === "queued" ? uiText("等待服务调度") : job.status === "cancelling" ? uiText("正在停止，等待后台调用退出") : uiText("已提交到生成服务"),
      stage: "asset",
    }];
  }
  return events;
}

function shouldShowEventInAgentChat(event) {
  const action = String(event?.action || "");
  if (event?.kind === "clip" && ["skip", "reuse"].includes(action)) return false;
  return true;
}

function filteredDebugLogs(logs) {
  return (logs || [])
    .map((line) => String(line || "").trim())
    .filter((line) => line && !isNoisyLog(line));
}

function isNoisyLog(line) {
  return /^(\[[^\]]+\]\s*)?"(GET|POST|HEAD|OPTIONS)\s/i.test(line)
    || /^HTTP Request:/i.test(line)
    || /HTTP\/1\.[01]/i.test(line)
    || /^127\.0\.0\.1\b/.test(line)
    || /^::1\b/.test(line)
    || /^ShortDrama UI:/i.test(line)
    || /^Access token protection:/i.test(line)
    || /yp_bind_client_create/i.test(line);
}

function parseTaskLogLine(line) {
  const task = line.match(/^\[(generate|skip|reuse|complete)\]\s+(subject|prop|scene|storyboard|clip)\s+([^:]+):\s*(.*)$/i);
  if (task) {
    const action = task[1].toLowerCase();
    const kind = task[2].toLowerCase();
    const id = task[3].trim();
    const path = task[4].trim();
    const kindLabel = assetKindLabel(kind);
    const actionLabel = action === "generate" ? uiText("开始生成") : action === "complete" ? uiText("生成完成") : uiText("复用已有");
    return {
      tone: action === "generate" ? "running" : "complete",
      title: `${actionLabel}${kindLabel}：${id}`,
      detail: action === "generate" ? uiText("已提交到生成服务") : action === "complete" ? path : uiText("已存在 {0}", basename(path)),
      stage: kind,
      action,
      kind,
      item_id: id,
    };
  }
  if (/^\[srun\]\s+/.test(line)) {
    const isConcat = /--job-name\s+shortdrama_concat\b/.test(line) || /\bshortdrama_concat\b/.test(line);
    const shotMatch = line.match(/--job-name\s+(shot_[A-Za-z0-9_-]+)/);
    return {
      tone: "running",
      title: isConcat ? uiText("已提交最终拼接 CPU 任务") : uiText("已提交片段渲染 CPU 任务{0}", shotMatch ? `：${shotMatch[1]}` : ""),
      detail: uiText("Slurm 正在执行 ffmpeg"),
      stage: isConcat ? "final" : "clip",
    };
  }
  const srunStatus = parseSrunStatusLine(line);
  if (srunStatus) return srunStatus;
  return null;
}

function parseSrunStatusLine(line) {
  const text = String(line || "").replace(/^\[job\s+[^\]]+\]\s+/, "").trim();
  if (/^srun:\s*job\s+\d+\s+queued and waiting for resources/i.test(text)) {
    return {
      tone: "running",
      title: uiText("Slurm 队列等待中"),
      detail: uiText("CPU 任务已提交，正在等待资源"),
      stage: "system",
    };
  }
  if (/^srun:\s*job\s+\d+\s+has been allocated resources/i.test(text)) {
    return {
      tone: "running",
      title: uiText("Slurm 已分配资源"),
      detail: uiText("CPU 任务开始执行"),
      stage: "system",
    };
  }
  if (/^srun:\s*error:/i.test(text) && isRetryableSrunLog(text)) {
    return {
      tone: "running",
      title: uiText("Slurm 正在重试"),
      detail: uiText("调度器或资源暂时不可用，srun 会继续等待或由后端重试；这不代表生成失败"),
      stage: "system",
    };
  }
  return null;
}

function isRetryableSrunLog(line) {
  return /Slurm controller not responding|Socket timed out on send\/recv operation|Resource temporarily unavailable/i.test(line);
}

function basename(path) {
  const parts = String(path || "").split(/[\\/]/);
  return parts[parts.length - 1] || "";
}

function assetKindLabel(kind) {
  const labels = {
    cover: uiText("封面图"),
    subject: uiText("主体图"),
    prop: uiText("道具图"),
    scene: uiText("场景图"),
    storyboard: uiText("分镜图"),
    clip: uiText("片段视频"),
    voice_reference: uiText("角色音色"),
    intro_clip: uiText("动态片头"),
    intro_audio: uiText("片头旁白"),
    background_music: uiText("背景音乐"),
    final_video: uiText("最终成片"),
  };
  return labels[kind] || kind;
}

function stageAction(stage) {
  const labels = {
    plan: uiText("生成策划"),
    subjects: uiText("生成主体图"),
    props: uiText("生成道具图"),
    scenes: uiText("生成场景图"),
    storyboards: uiText("生成分镜图"),
    clips: uiText("生成片段视频"),
    preview: uiText("试做镜头"),
    final: uiText("拼接最终视频"),
    asset: uiText("重生成素材"),
    full: uiText("生成完整视频"),
  };
  return labels[stage] || uiText("执行任务");
}

function progressPercent(job, stage, info) {
  if (job.status === "complete") return 100;
  const itemPercent = Number(job?.progress?.percent);
  if (Number.isFinite(itemPercent) && Number(job?.progress?.total || 0) > 0) {
    return Math.max(3, Math.min(96, itemPercent));
  }
  if (stage === "plan") {
    if (job.status === "queued") return 3;
    if (job.status === "failed" || job.status === "cancelled") return 0;
    if (job.status === "cancelling") return 24;
    return 18;
  }
  if (job.status === "failed") return Math.max(8, completedPercent(stage, job.log || [], info));
  if (job.status === "queued") return 3;
  if (job.status === "cancelling") return Math.max(8, Math.min(96, completedPercent(stage, job.log || [], info)));
  return Math.max(8, Math.min(96, completedPercent(stage, job.log || [], info)));
}

function completedPercent(stage, logs, info) {
  const expected = expectedWorkForStage(stage, info);
  if (!expected) return 12;
  const done = completedWorkForStage(stage, logs);
  return Math.round((Math.min(done, expected) / expected) * 92) + 4;
}

function expectedWorkForStage(stage, info) {
  if (stage === "subjects") return info.expectedSubjects || 1;
  if (stage === "props") return info.expectedProps || 1;
  if (stage === "scenes") return info.expectedScenes || 1;
  if (stage === "storyboards") return info.expectedShots || 1;
  if (stage === "clips") return info.expectedShots || 1;
  if (stage === "full") {
    return (info.expectedSubjects || 0) + (info.expectedProps || 0) + (info.expectedScenes || 0) + (info.expectedShots || 0) * 2 + 1 || 1;
  }
  return 1;
}

function completedWorkForStage(stage, logs) {
  const events = friendlyEvents(filteredDebugLogs(logs));
  if (stage === "subjects") return events.filter((event) => event.stage === "subject").length;
  if (stage === "props") return events.filter((event) => event.stage === "prop").length;
  if (stage === "scenes") return events.filter((event) => event.stage === "scene").length;
  if (stage === "storyboards") return events.filter((event) => event.stage === "storyboard").length;
  if (stage === "clips") return events.filter((event) => event.stage === "clip" && event.tone === "complete").length;
  if (stage === "full") return events.filter((event) => event.stage).length;
  return events.length ? 1 : 0;
}

function workflowTotal(info) {
  return Number(Boolean(info.hasPlan))
    + (info.expectedSubjects || 0)
    + (info.expectedProps || 0)
    + (info.expectedScenes || 0)
    + (info.expectedShots || 0)
    + (info.expectedShots || 0)
    + Number(Boolean(info.finalVideo));
}

function workflowDone(info) {
  return Number(Boolean(info.hasPlan))
    + Math.min(info.subjectCount, info.expectedSubjects || info.subjectCount)
    + Math.min(info.propCount, info.expectedProps || info.propCount)
    + Math.min(info.sceneCount, info.expectedScenes || info.sceneCount)
    + Math.min(info.storyboardCount, info.expectedShots || info.storyboardCount)
    + Math.min(info.clipCount, info.expectedShots || info.clipCount)
    + Number(Boolean(info.finalVideo));
}

function elapsedText(job) {
  if (!job?.started_at) return "";
  const end = job.finished_at || Date.now() / 1000;
  const seconds = Math.max(0, Math.round(end - job.started_at));
  if (seconds < 60) return `${seconds}s`;
  const minutes = Math.floor(seconds / 60);
  const rest = seconds % 60;
  return `${minutes}m${String(rest).padStart(2, "0")}s`;
}

function countText(done, expected) {
  return expected ? `${done}/${expected}` : String(done || 0);
}

function apiUsageInfo(data) {
  const summary = data?.api_usage || data?.manifest?.api_usage || null;
  const calls = Array.isArray(data?.api_usage_calls)
    ? data.api_usage_calls
    : Array.isArray(data?.manifest?.api_usage_calls)
      ? data.manifest.api_usage_calls
      : [];
  if ((!summary || typeof summary !== "object") && !calls.length) return null;
  return {
    ...(summary && typeof summary === "object" ? summary : {}),
    calls,
    call_count_total: Number(data?.api_usage_call_count || calls.length || summary?.call_count || 0),
  };
}

function renderApiUsageDetails(usage, data = null, job = null) {
  const callCount = Number(usage?.call_count || usage?.call_count_total || usage?.calls?.length || 0);
  const timingHtml = renderRunTimingBreakdown(data, job);
  const speedHtml = renderUsageSpeedBreakdown(usage?.calls || []);
  const evaluationHtml = renderEvaluationBreakdown(data);
  if ((!usage || !callCount) && !timingHtml && !speedHtml && !evaluationHtml) {
    return `<div class="api-usage-empty">${uiText("暂无 API 调用记录。")}</div>`;
  }
  const safeUsage = usage || {};
  const summaryRows = [
    ["Calls", formatInteger(callCount)],
    ["Input", formatInteger(safeUsage.input_tokens)],
    ["Output", formatInteger(safeUsage.output_tokens)],
    ["Total", formatInteger(safeUsage.total_tokens)],
    ["Reasoning", formatInteger(safeUsage.reasoning_tokens)],
    ["Image", formatInteger(safeUsage.image_tokens)],
    ["Cached", formatInteger(safeUsage.cached_tokens)],
    ["Cost", formatCost(safeUsage)],
  ];
  return `
    <section class="api-usage-card">
      <div class="api-usage-head">
        <h3>${uiText("API 调用记录")}</h3>
      </div>
      ${callCount ? renderLatestApiStep(safeUsage.calls || []) : ""}
      ${callCount ? `
        <div class="api-usage-grid">
          ${summaryRows.map(([label, value]) => apiUsageMetric(label, value)).join("")}
        </div>
      ` : ""}
      <div class="api-usage-breakdowns">
        ${callCount ? renderUsageCalls(safeUsage.calls || [], safeUsage.call_count_total) : ""}
        ${callCount ? renderUsageStepBreakdown(safeUsage.calls || []) : ""}
        ${timingHtml}
        ${speedHtml}
        ${evaluationHtml}
        ${callCount ? renderUsageBreakdown(uiText("按阶段"), safeUsage.by_stage) : ""}
        ${callCount ? renderUsageBreakdown(uiText("按模型"), safeUsage.by_model) : ""}
      </div>
    </section>
  `;
}

function apiUsageMetric(label, value) {
  return `
    <div class="api-usage-metric">
      <span>${escapeHtml(label)}</span>
      <strong>${escapeHtml(value)}</strong>
    </div>
  `;
}

function runTraceLink(data) {
  const runId = data?.run_id || state.runId || "";
  if (!runId) return "";
  return `<a class="trace-link" href="${escapeAttr(runTraceUrl(runId))}" target="_blank" rel="noopener noreferrer">${uiText("完整 Trace")}</a>`;
}

function imageAttemptsLink(data) {
  const runId = data?.run_id || state.runId || "";
  if (!runId) return "";
  return `<a class="trace-link" href="${escapeAttr(imageAttemptsUrl(runId))}" target="_blank" rel="noopener noreferrer">${uiText("图片 Attempts")}</a>`;
}

function runTraceUrl(runId) {
  const token = new URLSearchParams(window.location.search).get("token") || "";
  const suffix = token ? `?token=${encodeURIComponent(token)}` : "";
  return `/api/runs/${encodeURIComponent(runId)}/trace${suffix}`;
}

function imageAttemptsUrl(runId) {
  const token = new URLSearchParams(window.location.search).get("token") || "";
  const suffix = token ? `?token=${encodeURIComponent(token)}` : "";
  return `/api/runs/${encodeURIComponent(runId)}/image-attempts/view${suffix}`;
}

function renderLatestApiStep(calls) {
  const latest = [...(calls || [])]
    .filter((call) => call && typeof call === "object")
    .sort((left, right) => Number(right.created_at || 0) - Number(left.created_at || 0))[0];
  if (!latest) return "";
  const meta = usageCallMeta(latest);
  const title = `${usageLabel(latest.stage || "unknown")}${meta ? ` / ${meta}` : ""}`;
  const details = [
    latest.provider ? `API: ${latest.provider}` : "API: unknown",
    latest.model ? `Model: ${latest.model}` : "Model: unknown",
    latest.latency_ms ? uiText("耗时 {0}", formatDurationLongMs(latest.latency_ms)) : "",
    Number(latest.retry_count || 0) ? uiText("重试 {0}", formatInteger(latest.retry_count)) : "",
    `total ${formatInteger(latest.total_tokens)}`,
    `cost ${formatCallCost(latest)}`,
  ].filter(Boolean).join(" · ");
  return `
    <div class="api-latest-step">
      <span>${uiText("最近 API 步骤")}</span>
      <strong>${escapeHtml(title)}</strong>
      <em>${escapeHtml(details)}</em>
    </div>
  `;
}

function renderUsageBreakdown(title, data) {
  const entries = Object.entries(data || {}).filter(([, value]) => value && typeof value === "object");
  if (!entries.length) return "";
  const rows = entries
    .sort((left, right) => Number(right[1].total_tokens || 0) - Number(left[1].total_tokens || 0))
    .map(([name, value]) => `
      <div class="api-usage-row">
        <div>
          <div class="api-usage-row-title">${escapeHtml(usageLabel(name))}</div>
          <div class="api-usage-row-meta">
            ${escapeHtml(formatInteger(value.call_count))} calls · in ${escapeHtml(formatInteger(value.input_tokens))} · out ${escapeHtml(formatInteger(value.output_tokens))}
          </div>
        </div>
        <div class="api-usage-row-tokens">
          <strong>${escapeHtml(formatInteger(value.total_tokens))}</strong>
          <span>r ${escapeHtml(formatInteger(value.reasoning_tokens))} / img ${escapeHtml(formatInteger(value.image_tokens))}</span>
          <span>${escapeHtml(formatCost(value))}</span>
        </div>
      </div>
    `)
    .join("");
  return `
    <div class="api-usage-breakdown">
      <div class="api-usage-breakdown-title">${escapeHtml(title)}</div>
      ${rows}
    </div>
  `;
}

function renderUsageStepBreakdown(calls) {
  const rows = usageStepRows(calls);
  if (!rows.length) return "";
  return `
    <div class="api-usage-breakdown">
      <div class="api-usage-breakdown-title">${uiText("按步骤汇总")} <span>step / API / tokens / cost</span></div>
      ${rows.map(renderUsageStepRow).join("")}
    </div>
  `;
}

function usageStepRows(calls) {
  const groups = new Map();
  for (const call of calls || []) {
    if (!call || typeof call !== "object") continue;
    const meta = usageCallMeta(call);
    const stage = String(call.stage || "unknown");
    const provider = String(call.provider || "unknown");
    const model = String(call.model || "unknown");
    const key = [stage, meta, provider, model].join("||");
    const group = groups.get(key) || {
      stage,
      meta,
      provider,
      model,
      created_at: Number(call.created_at || 0),
      call_count: 0,
      input_tokens: 0,
      output_tokens: 0,
      total_tokens: 0,
      reasoning_tokens: 0,
      image_tokens: 0,
      estimated_cost_usd: 0,
      priced: false,
      latency_ms: 0,
      latency_count: 0,
      retry_count: 0,
      attempts: 0,
    };
    group.created_at = Math.min(group.created_at || Number(call.created_at || 0), Number(call.created_at || 0) || group.created_at || 0);
    group.call_count += 1;
    group.input_tokens += Number(call.input_tokens || 0);
    group.output_tokens += Number(call.output_tokens || 0);
    group.total_tokens += Number(call.total_tokens || 0);
    group.reasoning_tokens += Number(call.reasoning_tokens || 0);
    group.image_tokens += Number(call.image_tokens || 0);
    if (typeof call.estimated_cost_usd === "number") {
      group.estimated_cost_usd += call.estimated_cost_usd;
      group.priced = true;
    }
    if (Number(call.latency_ms || 0) > 0) {
      group.latency_ms += Number(call.latency_ms || 0);
      group.latency_count += 1;
    }
    group.retry_count += Number(call.retry_count || 0);
    group.attempts += Number(call.attempts || 0);
    groups.set(key, group);
  }
  return [...groups.values()].sort((left, right) => Number(left.created_at || 0) - Number(right.created_at || 0));
}

function renderUsageStepRow(row) {
  const title = `${usageLabel(row.stage)}${row.meta ? ` / ${row.meta}` : ""}`;
  const apiLine = `API: ${row.provider} · Model: ${row.model}`;
  const metaLine = [
    `${formatInteger(row.call_count)} calls`,
    row.latency_ms ? uiText("累计耗时 {0}", formatDurationLongMs(row.latency_ms)) : "",
    row.latency_count > 1 ? uiText("平均 {0}", formatDurationLongMs(row.latency_ms / row.latency_count)) : "",
    row.retry_count ? uiText("重试 {0}", formatInteger(row.retry_count)) : "",
    row.attempts ? `attempts ${formatInteger(row.attempts)}` : "",
  ].filter(Boolean).join(" · ");
  return `
    <div class="api-usage-row">
      <div>
        <div class="api-usage-row-title">${escapeHtml(title)}</div>
        <div class="api-usage-row-meta">${escapeHtml(apiLine)}</div>
        <div class="api-usage-row-meta">${escapeHtml(metaLine)}</div>
      </div>
      <div class="api-usage-row-tokens">
        <strong>total ${escapeHtml(formatInteger(row.total_tokens))}</strong>
        <span>input ${escapeHtml(formatInteger(row.input_tokens))}</span>
        <span>output ${escapeHtml(formatInteger(row.output_tokens))}</span>
        <span>reasoning ${escapeHtml(formatInteger(row.reasoning_tokens))}</span>
        <span>image ${escapeHtml(formatInteger(row.image_tokens))}</span>
        <span>cost ${escapeHtml(row.priced ? `$${row.estimated_cost_usd.toFixed(4)}` : uiText("未定价"))}</span>
      </div>
    </div>
  `;
}

function renderUsageCalls(calls, totalCount = 0) {
  const rows = [...(calls || [])]
    .filter((call) => call && typeof call === "object")
    .sort((left, right) => Number(right.created_at || 0) - Number(left.created_at || 0))
    .map((call, index) => {
      const meta = usageCallMeta(call);
      const title = `${usageLabel(call.stage || "unknown")}${meta ? ` / ${meta}` : ""}`;
      const apiLine = [
        call.provider ? `API: ${call.provider}` : "API: unknown",
        call.model ? `Model: ${call.model}` : "Model: unknown",
      ].join(" · ");
      const timeLine = [
        formatUsageCallTime(call.created_at) ? uiText("时间: {0}", formatUsageCallTime(call.created_at)) : "",
        call.latency_ms ? uiText("耗时: {0}", formatDurationMs(call.latency_ms)) : "",
        Number(call.retry_count || 0) ? uiText("重试: {0}", formatInteger(call.retry_count)) : "",
        Number(call.attempts || 0) ? `attempts: ${formatInteger(call.attempts)}` : "",
      ].filter(Boolean).join(" · ");
      return `
        <div class="api-usage-call">
          <div class="api-usage-call-main">
            <div class="api-usage-call-title">${escapeHtml(title)}</div>
            <div class="api-usage-row-meta">${escapeHtml(apiLine)}</div>
            ${timeLine ? `<div class="api-usage-row-meta">${escapeHtml(timeLine)}</div>` : ""}
          </div>
          <div class="api-usage-call-tokens">
            <span>#${escapeHtml(String(index + 1))}</span>
            <strong>total ${escapeHtml(formatInteger(call.total_tokens))}</strong>
            <span>input ${escapeHtml(formatInteger(call.input_tokens))}</span>
            <span>output ${escapeHtml(formatInteger(call.output_tokens))}</span>
            <span>reasoning ${escapeHtml(formatInteger(call.reasoning_tokens))}</span>
            <span>image ${escapeHtml(formatInteger(call.image_tokens))}</span>
            <span>cost ${escapeHtml(formatCallCost(call))}</span>
          </div>
        </div>
      `;
    })
    .join("");
  if (!rows) return "";
  const hidden = Math.max(Number(totalCount || 0) - calls.length, 0);
  const note = hidden ? uiText("已显示 {0} 条，另有 {1} 条在 usage.json", formatInteger(calls.length), formatInteger(hidden)) : uiText("全部 {0} 条", formatInteger(calls.length));
  return `
    <div class="api-usage-breakdown">
      <div class="api-usage-breakdown-title">${uiText("逐次 API 明细")} <span>${escapeHtml(note)}</span></div>
      ${rows}
    </div>
  `;
}

function renderRunTimingBreakdown(data, job) {
  const events = runTimingEvents(data, job);
  if (!events.length) return "";
  const rows = events
    .sort((left, right) => Number(right.started_at || right.created_at || 0) - Number(left.started_at || left.created_at || 0))
    .slice(0, 12)
    .map((event) => {
      const stage = timingStageLabel(event.stage || event.kind || "");
      const durationMs = timingDurationMs(event);
      const status = timingStatusLabel(event.status || "");
      const error = event.error ? localizedJobError({
        error: event.error,
        error_detail: event.job_id && event.job_id === job?.job_id ? job.error_detail : event.error_detail,
      }) : "";
      const detail = [
        status,
        event.started_at ? formatUsageCallTime(event.started_at) : "",
        event.item_id ? `item ${event.item_id}` : "",
        event.job_id ? `job ${event.job_id}` : "",
      ].filter(Boolean).join(" · ");
      return `
        <div class="api-speed-row">
          <div>
            <div class="api-usage-row-title">${escapeHtml(stage)}</div>
            <div class="api-usage-row-meta">${escapeHtml(detail)}</div>
          </div>
          <div class="api-speed-metrics">
            <strong>${escapeHtml(durationMs !== null ? formatDurationLongMs(durationMs) : uiText("等待"))}</strong>
            ${error ? `<span>${escapeHtml(error)}</span>` : ""}
          </div>
        </div>
      `;
    })
    .join("");
  return `
    <div class="api-usage-breakdown">
      <div class="api-usage-breakdown-title">${uiText("任务耗时")} <span>${uiText("端到端")}</span></div>
      ${rows}
    </div>
  `;
}

function renderEvaluationBreakdown(data) {
  const payload = data?.evaluations && typeof data.evaluations === "object" ? data.evaluations : null;
  const rows = Array.isArray(payload?.evaluations) ? payload.evaluations : [];
  const summary = payload?.summary && typeof payload.summary === "object" ? payload.summary : {};
  if (!rows.length && !Object.keys(summary).length) return "";
  const failedRows = [...rows]
    .filter((row) => row && typeof row === "object" && String(row.status || "") === "fail")
    .sort((left, right) => Number(right.created_at || 0) - Number(left.created_at || 0))
    .slice(0, 20)
    .map((row) => renderEvaluationRow(row, { pinned: true }))
    .join("");
  const recentRows = [...rows]
    .filter((row) => row && typeof row === "object")
    .sort((left, right) => Number(right.created_at || 0) - Number(left.created_at || 0))
    .slice(0, 10)
    .map((row) => renderEvaluationRow(row))
    .join("");
  const summaryLine = [
    `pass ${formatInteger(summary.pass)}`,
    `fail ${formatInteger(summary.fail)}`,
    `warning ${formatInteger(summary.warning)}`,
    `retry ${formatInteger(summary.retry)}`,
  ].join(" · ");
  return `
    <div class="api-usage-breakdown">
      <div class="api-usage-breakdown-title">${uiText("图片评测")} <span>${escapeHtml(summaryLine)}</span></div>
      ${failedRows ? `
        <div class="api-usage-breakdown-title sub">${uiText("未通过评测")} <span>${uiText("固定保留最近 {0} 条", escapeHtml(formatInteger(Math.min(Number(summary.fail || 0), 20))))}</span></div>
        ${failedRows}
      ` : ""}
      <div class="api-usage-breakdown-title sub">${uiText("最近评测")} <span>latest 10</span></div>
      ${recentRows || `<div class="api-usage-row-meta">${uiText("暂无逐项评测记录")}</div>`}
    </div>
  `;
}

function renderEvaluationRow(row, options = {}) {
  const status = String(row.status || "unknown");
  const semantic = row.semantic && typeof row.semantic === "object" ? row.semantic : null;
  const criteria = Array.isArray(semantic?.review_plan?.checks) ? semantic.review_plan.checks : [];
  const observations = new Map((Array.isArray(semantic?.checks) ? semantic.checks : []).map(check => [check.id, check]));
  const criteriaHtml = criteria.length ? `
    <details class="api-usage-row-meta">
      <summary>${uiText("LLM 制定的检查项（{0}）", criteria.length)}</summary>
      <div>${uiText("图片用途：{0}", escapeHtml(semantic.review_plan.purpose || ""))}</div>
      <ol>${criteria.map(check => {
        const observation = observations.get(check.id);
        return `<li><strong>${escapeHtml(check.criterion || check.question || "")}</strong>
          ${check.criterion ? "" : `<div>${uiText("不合格条件：{0}", escapeHtml(check.fail_if || ""))}</div>`}
          <div>${uiText("对短剧的影响：{0}", escapeHtml(check.impact || ""))}</div>
          ${observation ? `<div>${uiText("实际观察：{0} · {1}", escapeHtml(observation.observed || ""), escapeHtml(observation.result || ""))}</div>` : ""}
        </li>`;
      }).join("")}</ol>
    </details>` : "";
  const showRepair = semantic?.status === "fail" && semantic?.repair_instruction;
  const title = [
    evaluationStatusLabel(status),
    usageLabel(row.stage || row.kind || "image"),
    row.id || row.name || "",
  ].filter(Boolean).join(" · ");
  const issues = Array.isArray(row.issues) ? row.issues.join(", ") : "";
  const warnings = Array.isArray(row.warnings) ? row.warnings.join(", ") : "";
  const attempt = row.attempt_asset && typeof row.attempt_asset === "object" ? row.attempt_asset : {};
  const attemptUrl = attempt.image_url || "";
  const reviewNotes = [
    semantic?.reason ? `reason: ${semantic.reason}` : "",
    issues ? `issues: ${issues}` : "",
    warnings ? `warnings: ${warnings}` : "",
    showRepair ? `repair: ${semantic.repair_instruction}` : "",
  ].filter(Boolean);
  const detail = [
    row.attempt ? `attempt ${row.attempt}` : "",
    row.retry_attempt ? "retry" : "",
    semantic ? `semantic ${semantic.status || "unknown"}` : "",
    semantic && Number.isFinite(Number(semantic.score)) ? `score ${Number(semantic.score).toFixed(2)}` : "",
    row.width && row.height ? `${row.width}x${row.height}` : "",
    row.bytes ? `${formatInteger(row.bytes)} bytes` : "",
    ...(uiLanguage === "zh" ? reviewNotes : []),
  ].filter(Boolean).join(" · ");
  return `
    <div class="api-speed-row ${status === "fail" ? "danger" : ""}${options.pinned ? " pinned" : ""}">
      <div>
        <div class="api-usage-row-title">${escapeHtml(title)}</div>
        <div class="api-usage-row-meta">${escapeHtml(detail || "local quality check")}</div>
        ${uiLanguage === "en" && reviewNotes.length ? `<details class="api-usage-row-meta"><summary>Original review notes</summary><div>${escapeHtml(reviewNotes.join(" · "))}</div></details>` : ""}
        ${attemptUrl ? `<a class="trace-link inline" href="${escapeAttr(attemptUrl)}" target="_blank" rel="noopener noreferrer">${uiText("打开 attempt 图片")}</a>` : ""}
        ${criteriaHtml}
      </div>
      <div class="api-speed-metrics">
        <strong>${escapeHtml(status === "pass" ? "pass" : "check")}</strong>
      </div>
    </div>
  `;
}

function evaluationStatusLabel(status) {
  return {
    pass: uiText("通过"),
    fail: uiText("未通过"),
    skipped: uiText("跳过"),
  }[String(status || "")] || uiText("未知");
}

function runTimingEvents(data, job) {
  const fromData = Array.isArray(data?.timings?.events)
    ? data.timings.events
    : Array.isArray(data?.timings)
      ? data.timings
      : [];
  const events = fromData
    .filter((event) => event && typeof event === "object")
    .map((event) => ({ ...event }));
  if (job?.started_at) {
    const exists = events.some((event) => event.job_id && event.job_id === job.job_id);
    if (!exists) {
      events.push({
        job_id: job.job_id || "",
        kind: job.kind || "",
        stage: timingStageFromJobKind(job.kind || ""),
        status: job.status || "",
        created_at: job.created_at || null,
        started_at: job.started_at || null,
        finished_at: job.finished_at || null,
        duration_ms: job.finished_at ? Math.max(0, Math.round((job.finished_at - job.started_at) * 1000)) : null,
        error: localizedJobError(job),
      });
    }
  }
  return events;
}

function timingDurationMs(event) {
  if (Number.isFinite(Number(event.duration_ms))) return Number(event.duration_ms);
  if (event.started_at) {
    const end = Number(event.finished_at || Date.now() / 1000);
    return Math.max(0, Math.round((end - Number(event.started_at)) * 1000));
  }
  return null;
}

function timingStageFromJobKind(kind) {
  const value = String(kind || "");
  if (value.startsWith("stage:")) return value.split(":", 2)[1];
  if (value === "generate") return "full";
  return value || "unknown";
}

function timingStageLabel(stage) {
  const labels = {
    plan: uiText("策划"),
    subjects: uiText("主体图"),
    props: uiText("道具图"),
    scenes: uiText("场景图"),
    storyboards: uiText("分镜图"),
    clips: uiText("片段视频"),
    clip: uiText("片段视频"),
    preview: uiText("试镜"),
    final: uiText("最终拼接"),
    full: uiText("完整生成"),
    asset: uiText("单素材重生成"),
  };
  return labels[stage] || usageLabel(stage || "unknown");
}

function timingStatusLabel(status) {
  return {
    queued: uiText("排队"),
    running: uiText("运行中"),
    cancelling: uiText("正在停止"),
    complete: uiText("完成"),
    failed: uiText("失败"),
    cancelled: uiText("已停止"),
  }[status] || status || "";
}

function renderUsageSpeedBreakdown(calls) {
  const rows = usageSpeedRows(calls);
  if (!rows.length) return "";
  const totalWallMs = usageWallMs(rows);
  const totalLatencyMs = rows.reduce((sum, row) => sum + row.sumLatencyMs, 0);
  const summary = [
    totalWallMs ? uiText("墙钟 {0}", formatDurationLongMs(totalWallMs)) : "",
    totalLatencyMs ? uiText("累计 {0}", formatDurationLongMs(totalLatencyMs)) : "",
  ].filter(Boolean).join(" · ");
  return `
    <div class="api-usage-breakdown">
      <div class="api-usage-breakdown-title">${uiText("API 速度")} <span>${escapeHtml(summary || uiText("按调用估算"))}</span></div>
      ${rows.map(renderUsageSpeedRow).join("")}
    </div>
  `;
}

function usageSpeedRows(calls) {
  const groups = new Map();
  for (const call of calls || []) {
    if (!call || typeof call !== "object") continue;
    const start = Number(call.created_at || 0);
    const latencyMs = Number(call.latency_ms || 0);
    if (!start && !latencyMs) continue;
    const groupKey = usageSpeedGroup(call.stage || "unknown");
    const group = groups.get(groupKey.key) || {
      key: groupKey.key,
      label: groupKey.label,
      order: groupKey.order,
      callCount: 0,
      minStart: start || null,
      maxEnd: start ? start + Math.max(latencyMs, 0) / 1000 : null,
      sumLatencyMs: 0,
      missingLatency: 0,
      totalTokens: 0,
      cost: 0,
    };
    group.callCount += 1;
    if (start) {
      group.minStart = group.minStart === null ? start : Math.min(group.minStart, start);
      const end = start + Math.max(latencyMs, 0) / 1000;
      group.maxEnd = group.maxEnd === null ? end : Math.max(group.maxEnd, end);
    }
    if (latencyMs > 0) {
      group.sumLatencyMs += latencyMs;
    } else {
      group.missingLatency += 1;
    }
    group.totalTokens += Number(call.total_tokens || 0);
    group.cost += Number(call.estimated_cost_usd || 0);
    groups.set(groupKey.key, group);
  }
  return [...groups.values()].sort((left, right) => left.order - right.order || left.label.localeCompare(right.label));
}

function usageSpeedGroup(stage) {
  const raw = String(stage || "unknown");
  if (raw.startsWith("planner")) return { key: "planner", label: uiText("策划"), order: 0 };
  if (raw === "subject") return { key: "subject", label: uiText("主体图"), order: 1 };
  if (raw === "prop") return { key: "prop", label: uiText("道具图"), order: 2 };
  if (raw === "scene") return { key: "scene", label: uiText("场景图"), order: 3 };
  if (raw === "storyboard") return { key: "storyboard", label: uiText("分镜图"), order: 4 };
  if (raw === "tts") return { key: "tts", label: uiText("语音"), order: 5 };
  if (raw === "i2v") return { key: "i2v", label: uiText("片段视频"), order: 6 };
  return { key: raw, label: usageLabel(raw), order: 50 };
}

function renderUsageSpeedRow(row) {
  const wallMs = row.minStart !== null && row.maxEnd !== null
    ? Math.max(0, Math.round((row.maxEnd - row.minStart) * 1000))
    : 0;
  const avgMs = row.sumLatencyMs && row.callCount ? Math.round(row.sumLatencyMs / Math.max(row.callCount - row.missingLatency, 1)) : 0;
  const tokensPerSecond = row.sumLatencyMs > 0 ? row.totalTokens / (row.sumLatencyMs / 1000) : 0;
  const meta = [
    `${formatInteger(row.callCount)} calls`,
    wallMs ? uiText("墙钟 {0}", formatDurationLongMs(wallMs)) : "",
    row.sumLatencyMs ? uiText("累计 {0}", formatDurationLongMs(row.sumLatencyMs)) : "",
    avgMs ? uiText("平均 {0}", formatDurationLongMs(avgMs)) : "",
    tokensPerSecond ? `${tokensPerSecond.toFixed(1)} tok/s` : "",
    row.missingLatency ? uiText("{0} 条缺 latency", formatInteger(row.missingLatency)) : "",
  ].filter(Boolean).join(" · ");
  return `
    <div class="api-speed-row">
      <div>
        <div class="api-usage-row-title">${escapeHtml(row.label)}</div>
        <div class="api-usage-row-meta">${escapeHtml(meta)}</div>
      </div>
      <div class="api-speed-metrics">
        <strong>${escapeHtml(wallMs ? formatDurationLongMs(wallMs) : "-")}</strong>
        <span>${escapeHtml(formatInteger(row.totalTokens))} tokens</span>
        <span>${escapeHtml(row.cost ? `$${row.cost.toFixed(4)}` : "")}</span>
      </div>
    </div>
  `;
}

function usageWallMs(rows) {
  const starts = rows.map((row) => row.minStart).filter((value) => value !== null);
  const ends = rows.map((row) => row.maxEnd).filter((value) => value !== null);
  if (!starts.length || !ends.length) return 0;
  return Math.max(0, Math.round((Math.max(...ends) - Math.min(...starts)) * 1000));
}

function usageCallMeta(call) {
  const meta = call?.metadata || {};
  return meta.shot_id || meta.id || meta.name || meta.shot_title || meta.kind || "";
}

function usageLabel(name) {
  const labels = {
    planner: uiText("策划"),
    subject: uiText("主体图"),
    prop: uiText("道具图"),
    scene: uiText("场景图"),
    storyboard: uiText("分镜图"),
    image: uiText("图片"),
    i2v: uiText("图生视频"),
    tts: uiText("语音"),
  };
  return labels[name] || name;
}

function formatInteger(value) {
  const number = Number(value || 0);
  return Number.isFinite(number) ? number.toLocaleString(document.documentElement.lang) : "0";
}

function formatCost(usage) {
  const cost = usage?.estimated_cost_usd;
  const missing = usage?.pricing_missing_models || [];
  if (typeof cost === "number") {
    const suffix = missing.length ? uiText(" +{0} 未定价", missing.length) : "";
    return `$${cost.toFixed(4)}${suffix}`;
  }
  if (missing.length || usage?.unpriced_call_count) return uiText("未配置单价");
  return "$0.0000";
}

function formatCallCost(call) {
  if (typeof call?.estimated_cost_usd === "number") return `$${call.estimated_cost_usd.toFixed(4)}`;
  return uiText("未定价");
}

function formatUsageCallTime(value) {
  const seconds = Number(value || 0);
  if (!Number.isFinite(seconds) || seconds <= 0) return "";
  return new Date(seconds * 1000).toLocaleTimeString(document.documentElement.lang, { hour: "2-digit", minute: "2-digit", second: "2-digit" });
}

function formatDurationMs(value) {
  const ms = Number(value || 0);
  if (!Number.isFinite(ms) || ms <= 0) return "";
  if (ms < 1000) return `${Math.round(ms)}ms`;
  return `${(ms / 1000).toFixed(ms < 10000 ? 1 : 0)}s`;
}

function formatDurationLongMs(value) {
  const ms = Number(value || 0);
  if (!Number.isFinite(ms) || ms < 0) return "";
  const seconds = Math.round(ms / 1000);
  if (seconds < 60) {
    return seconds <= 0 ? `${Math.round(ms)}ms` : `${seconds}s`;
  }
  const minutes = Math.floor(seconds / 60);
  const rest = seconds % 60;
  if (minutes < 60) return `${minutes}m${String(rest).padStart(2, "0")}s`;
  const hours = Math.floor(minutes / 60);
  const minuteRest = minutes % 60;
  return `${hours}h${String(minuteRest).padStart(2, "0")}m`;
}

function jobStage(kind) {
  if (!kind) return "";
  if (kind.startsWith("stage:")) return kind.split(":", 2)[1];
  if (kind === "asset") return "asset";
  if (kind === "clip") return "clips";
  if (kind === "final") return "final";
  if (kind === "generate") return "full";
  return kind;
}

function activeWorkflowStage(job) {
  const stage = jobStage(job?.kind || "");
  if (stage !== "full") return stage;
  const stages = {
    plan: "plan", subject: "subjects", subjects: "subjects", prop: "props", props: "props",
    scene: "scenes", scenes: "scenes", storyboard: "storyboards", storyboards: "storyboards",
    clip: "clips", clips: "clips", final: "final",
  };
  const events = Array.isArray(job?.events) ? job.events : [];
  for (let index = events.length - 1; index >= 0; index -= 1) {
    const declared = events[index]?.stage;
    if (Object.hasOwn(stages, declared)) return stages[declared];
  }
  return "full";
}

function renderAssetDetail(asset) {
  if (!asset) {
    el.assetDetail.innerHTML = uiText("选择一个素材后可查看详情或重新生成。");
    return;
  }
  const mediaType = asset.media_type || "image";
  const source = mediaUrl(asset);
  const preview = mediaType === "video"
    ? `<video class="asset-detail-media" controls preload="metadata" src="${escapeAttr(source)}"></video>`
    : mediaType === "audio"
      ? `<div class="asset-detail-audio"><span>${escapeHtml(assetKindLabel(asset.kind))}</span><audio controls preload="metadata" src="${escapeAttr(source)}"></audio></div>`
      : `<img src="${escapeAttr(source)}" alt="">`;
  const assetMetadata = asset.metadata && typeof asset.metadata === "object" ? asset.metadata : {};
  const narrationDelivery = Array.isArray(assetMetadata.narration_delivery) ? assetMetadata.narration_delivery : [];
  const narrationStyle = assetMetadata.narration_style && typeof assetMetadata.narration_style === "object"
    ? assetMetadata.narration_style
    : {};
  const narrationDirection = [
    narrationDelivery.length ? uiText("表演标签：{0}", narrationDelivery.join(" / ")) : "",
    Object.keys(narrationStyle).length ? uiText("语音设置：{0}", JSON.stringify(narrationStyle, null, 2)) : "",
  ].filter(Boolean).join("\n");
  const promptBlocks = asset.kind === "voice_reference"
    ? [
        [uiText("角色音色设定"), asset.prompt_preview || asset.voice],
        [uiText("ElevenLabs Voice Design 实际 Prompt"), asset.prompt],
      ]
    : asset.kind === "background_music"
      ? [
          [uiText("ElevenLabs Music 实际 Prompt"), asset.prompt],
        ]
      : asset.kind === "intro_audio"
        ? [
            [uiText("片头旁白正文"), assetMetadata.text],
            [uiText("旁白表演方向"), narrationDirection],
            [uiText("ElevenLabs 实际输入（标签 + 正文）"), asset.prompt],
          ]
      : asset.kind === "intro_clip"
        ? []
      : asset.kind === "clip"
        ? [
            [String(asset.prompt_compiler?.mode || "").toLowerCase() === "gpt" ? uiText("GPT-5.6 Context-IR 蒸馏编译 / 本次实际 I2V Prompt") : String(asset.prompt_compiler?.mode || "").toLowerCase() === "local" ? uiText("本地 H3 Prompt 编译器 / 本次实际 I2V Prompt") : asset.context_ir ? uiText("官方 H3-Context-IR / 本次实际 I2V Prompt") : uiText("本次实际 I2V Prompt"), asset.prompt],
            [uiText("格式预览（未用于当前片段）"), asset.prompt_preview],
          ]
        : [
            [uiText("本次生成 Prompt"), asset.prompt],
            [uiText("生成摘要"), asset.prompt_preview],
          ];
  const visiblePromptBlocks = promptBlocks.filter(([, value]) => String(value || "").trim());
  const provider = String(asset.provider || "").trim();
  const visibleProvider = provider.toLowerCase() === "existing" ? "" : provider;
  const generationMeta = [
    [uiText("角色"), asset.speaker],
    ["Voice ID", asset.voice_id],
    [uiText("模型"), asset.model_id],
    [uiText("语言"), asset.language_code],
    ["Provider", visibleProvider],
  ].filter(([, value]) => String(value || "").trim());
  const productionNode = productionNodeForAsset(asset);
  const staleReasons = productionStaleReasons(productionNode);
  const isStale = productionNode?.status === "stale";
  const musicDirection = asset.kind === "background_music" ? renderMusicDirection(asset) : "";
  const introComposition = asset.kind === "intro_clip" ? renderIntroCompositionDetails(asset) : "";
  const canReplace = mediaType === "image" && ["subject", "prop", "scene", "storyboard", "cover"].includes(asset.kind);
  el.assetDetail.innerHTML = `
    ${isStale ? `
      <div class="asset-stale-notice">
        <div><strong>${uiText("当前图片已过期")}</strong><span>${escapeHtml(staleReasons.join(uiLanguage === "en" ? " · " : "；") || uiText("设定或上游参考已经更新，请重新生成后再继续下游制作"))}</span></div>
        ${productionNodeRetryEndpoint(productionNode) ? `<button type="button" class="primary" data-production-start data-regenerate-stale-asset="${escapeAttr(productionNode.id)}">${uiText("重新生成当前素材")}</button>` : ""}
      </div>
    ` : ""}
    ${preview}
    <div class="run-title">${escapeHtml(assetKindLabel(asset.kind))} · ${escapeHtml(asset.id || asset.name)}</div>
    <div class="run-meta">${escapeHtml(asset.path || "")} ${source ? uiText("· <a href=\"{0}\" target=\"_blank\" rel=\"noopener\">打开原文件</a>", escapeAttr(source)) : ""}</div>
    ${canReplace ? `
      <div class="asset-action-head">
        <button type="button" data-production-start data-choose-replacement>${uiText("上传替换图片")}</button>
        <input type="file" data-production-start data-replace-asset accept="image/png,image/jpeg,image/webp" hidden>
        <span>${uiText("替换后需重新制作受影响的分镜、视频和成片；原图片保存在版本历史中。")}</span>
      </div>` : ""}
    ${generationMeta.length ? `<div class="asset-generation-meta">${generationMeta.map(([label, value]) => `<div><span>${escapeHtml(label)}</span><b>${escapeHtml(value)}</b></div>`).join("")}</div>` : ""}
    ${musicDirection}
    ${introComposition}
    ${visiblePromptBlocks.length ? visiblePromptBlocks.map(([label, value], index) => `
      <details class="asset-prompt-block" ${index === 0 && asset.kind !== "background_music" ? "open" : ""}>
        <summary><span>${escapeHtml(label)}</span><button type="button" data-copy-asset-prompt="${index}">${uiText("复制")}</button></summary>
        <pre class="asset-prompt">${escapeHtml(value)}</pre>
      </details>`).join("") : asset.kind === "intro_clip" && !introComposition ? `
      <div class="asset-prompt-block asset-prompt-missing">
        ${uiText("动态片头由多个闪回片段和标题落版拼接而成；各段实际 Prompt 请在“片头编排”中分别查看。")}
      </div>
    ` : asset.kind !== "intro_clip" ? `
      <div class="asset-prompt-block asset-prompt-missing">
        ${uiText("当前素材没有独立生成 Prompt，可能是上传资源或合成产物。")}
      </div>
    ` : ""}
    ${Array.isArray(asset.prompt_files) && asset.prompt_files.length ? `<div class="asset-prompt-files">${asset.prompt_files.map((item) => `<a href="${escapeAttr(mediaUrl({ url: item.url }))}" target="_blank" rel="noopener">${escapeHtml(item.label || uiText("Prompt 文件"))}</a>`).join("")}</div>` : ""}
    ${assetHasVersionHistory(asset) ? `
      <section class="asset-version-section">
        <div class="asset-action-head"><h3>${uiText("版本历史")}</h3><span>${uiText("生成候选")}</span></div>
        <div id="assetVersionHistory" class="asset-version-history"><div class="subtle">${uiText("正在读取历史版本")}</div></div>
      </section>
    ` : ""}
  `;
  syncProductionStartControls();
  el.assetDetail.querySelectorAll("[data-copy-asset-prompt]").forEach((button) => button.addEventListener("click", (event) => {
    event.preventDefault();
    event.stopPropagation();
    copyText(visiblePromptBlocks[Number(button.dataset.copyAssetPrompt)]?.[1] || "");
  }));
  el.assetDetail.querySelector("[data-regenerate-stale-asset]")?.addEventListener("click", (event) => {
    guard(() => retryProductionNode(event.currentTarget.dataset.regenerateStaleAsset));
  });
  const replacementInput = el.assetDetail.querySelector("[data-replace-asset]");
  el.assetDetail.querySelector("[data-choose-replacement]")?.addEventListener("click", () => replacementInput.click());
  replacementInput?.addEventListener("change", () => {
    const input = replacementInput;
    const file = input.files?.[0];
    if (!file) return;
    const project = projectContext();
    guard(async () => {
      try {
        await updateProjectImage(project, asset, "assets/replace", async () => {
          if (!(await finishPendingPlanSave(project))) return null;
          const query = new URLSearchParams({ kind: asset.kind, id: asset.id });
          const run = encodeURIComponent(project.runId);
          const { affected } = await apiGet(`/api/runs/${run}/assets/impact?${query}`);
          if (!isCurrentProject(project)) return null;
          const affectedLabels = (affected || []).map((item) => `${productionKindLabel(item.kind)} · ${item.label}`);
          const changes = affectedLabels.length ? uiText("\n需要更新：{0}{1}。", affectedLabels.slice(0, 6).join(uiLanguage === "en" ? ", " : "、"), affectedLabels.length > 6 ? uiText(" 等 {0} 项", affectedLabels.length) : "") : "";
          if (!window.confirm(uiText("替换这张图片？原图会保存在版本历史中。{0}", changes))) return null;
          return {
            ...basePayload(), kind: asset.kind, id: asset.id,
            data_url: await readFileAsDataUrl(file), note: uiText("用户上传：{0}", file.name),
          };
        });
      } catch (error) {
        if (isCurrentProject(project)) throw error;
      } finally {
        input.value = "";
      }
    });
  });
  if (assetHasVersionHistory(asset)) {
    loadAssetVersionHistory(asset);
  }
}

function renderMusicDirection(asset) {
  const acts = Array.isArray(asset.music_direction_acts) ? asset.music_direction_acts : [];
  if (!acts.length) return "";
  const actPurpose = (index, total) => {
    if (index === 0) return uiText("建立开场钩子与主题动机");
    if (index === total - 1) return uiText("承接结局并完成情绪收束");
    return uiText("推进冲突并提高节奏密度");
  };
  return `
    <section class="asset-music-plan">
      <div class="asset-music-plan-head">
        <div><span>${uiText("音乐方案")}</span><strong>${escapeHtml(uiText("{0} 个连续乐章", acts.length))}</strong></div>
        <p>${uiText("同一主题动机贯穿全片，按剧情节点改变情绪和能量；对白频段保持克制。")}</p>
      </div>
      <div class="asset-music-acts">
        ${acts.map((act, actIndex) => {
          const sections = Array.isArray(act.sections) ? act.sections : [];
          const duration = Math.max(0, Number(act.end || 0) - Number(act.start || 0));
          return `
            <article class="asset-music-act">
              <header><b>${uiText("乐章 {0}", escapeHtml(String(act.index || actIndex + 1)))}</b><span>${duration ? `${duration.toFixed(1)}s` : ""}</span></header>
              <p>${escapeHtml(actPurpose(actIndex, acts.length))}</p>
              <div class="asset-music-timeline">
                ${sections.map((section) => `
                  <div>
                    <time>${Number(section.start || 0).toFixed(1)}-${Number(section.end || 0).toFixed(1)}s</time>
                    <strong>${escapeHtml(bgmMoodLabel(section.mood) || uiText("中性"))} · ${escapeHtml(bgmEnergyLabel(section.energy) || uiText("中能量"))}</strong>
                    <span>${escapeHtml(section.purpose || uiText("配合当前剧情"))}</span>
                  </div>
                `).join("") || `<span class="subtle">${uiText("按当前剧情连续配乐")}</span>`}
              </div>
            </article>
          `;
        }).join("")}
      </div>
    </section>
  `;
}

function invalidateAssetVersionHistory(asset) {
  const key = `${state.runId}:${assetKey(asset)}`;
  state.assetHistoryCache.delete(key);
  state.assetHistoryInFlight.delete(key);
}

async function loadAssetVersionHistory(asset, { showLoading = true } = {}) {
  const target = document.getElementById("assetVersionHistory");
  if (!target || !state.runId || state.activeTab !== "assets") return;
  const project = projectContext();
  const cacheKey = `${project.runId}:${assetKey(asset)}`;
  const revision = assetDetailSignature(asset);
  const cached = state.assetHistoryCache.get(cacheKey);
  const stillSelected = () => target.isConnected && isCurrentProject(project)
    && state.activeTab === "assets" && state.assetDetailRenderSignature === revision;
  try {
    let entry = cached;
    if (!entry || entry.revision !== revision || Date.now() - entry.checkedAt >= 7000) {
      if (showLoading && !target.dataset.historySignature) {
        target.innerHTML = `<div class="subtle">${uiText("正在读取历史版本")}</div>`;
      }
      let request = state.assetHistoryInFlight.get(cacheKey);
      if (!request || request.revision !== revision) {
        const query = new URLSearchParams({ stage: asset.kind, id: asset.id });
        request = { revision };
        request.promise = apiGet(`/api/runs/${encodeURIComponent(project.runId)}/image-attempts?${query}`)
          .then((data) => {
            if (state.assetHistoryInFlight.get(cacheKey) !== request) return null;
            const group = (data.groups || []).find((item) => item.stage === asset.kind && String(item.id) === String(asset.id));
            const result = { revision, checkedAt: Date.now(), attempts: group?.attempts || [] };
            state.assetHistoryCache.set(cacheKey, result);
            return result;
          })
          .finally(() => {
            if (state.assetHistoryInFlight.get(cacheKey) === request) state.assetHistoryInFlight.delete(cacheKey);
          });
        state.assetHistoryInFlight.set(cacheKey, request);
      }
      entry = await request.promise;
    }
    if (!entry || !stillSelected()) return;
    const attempts = entry.attempts;
    if (!attempts.length) {
      if (target.dataset.historySignature !== "empty") {
        target.dataset.historySignature = "empty";
        target.innerHTML = `<div class="asset-version-empty">${uiText("当前素材还没有保存候选版本")}</div>`;
      }
      return;
    }
    const historySignature = JSON.stringify(attempts);
    if (target.dataset.historySignature === historySignature) return;
    target.dataset.historySignature = historySignature;
    target.innerHTML = attempts.slice().reverse().map((attempt) => {
      const status = String(attempt.status || "pending");
      const score = Number(attempt.score);
      const hasScore = attempt.score !== null && attempt.score !== undefined && Number.isFinite(score);
      const isCurrent = Boolean(attempt.is_current);
      return `
        <article class="asset-version-card ${escapeAttr(status)}">
          <div class="asset-version-compare">
            ${assetVersionComparisonMedia(uiText("当前"), mediaUrl(asset), true)}
            ${attempt.image_url
              ? assetVersionComparisonMedia(uiText("版本 ") + String(attempt.attempt || ""), attempt.image_url, false)
              : `<div class="asset-version-compare-item"><span>${uiText("版本 {0}", escapeHtml(String(attempt.attempt || "")))}</span><div class="asset-version-missing">${uiText("生成失败")}</div></div>`}
          </div>
          <div class="asset-version-copy">
            <div class="asset-version-title"><strong>${uiText("版本 {0}", escapeHtml(String(attempt.attempt || "")))}</strong><span>${isCurrent ? uiText("当前使用中") : escapeHtml(status)}${hasScore ? ` · ${score.toFixed(2)}` : ""}</span></div>
            <div class="asset-version-facts">
              ${attempt.aspect_ratio ? `<span>${escapeHtml(String(attempt.aspect_ratio))}</span>` : ""}
              ${attempt.reference_count ? `<span>${uiText("{0} 张参考图", escapeHtml(String(attempt.reference_count)))}</span>` : ""}
              ${attempt.generation_attempt ? `<span>${uiText("本轮第 {0} 次", escapeHtml(String(attempt.generation_attempt)))}</span>` : ""}
            </div>
            ${attempt.reason ? `<p>${escapeHtml(attempt.reason)}</p>` : ""}
            ${attempt.repair_instruction ? `<p class="asset-version-repair">${uiText("建议：{0}", escapeHtml(attempt.repair_instruction))}</p>` : ""}
            <div class="asset-version-actions">
              ${attempt.prompt_url ? `<a href="${escapeAttr(attempt.prompt_url)}" target="_blank">Prompt</a>` : ""}
              ${attempt.prompt_url ? `<button type="button" data-compare-version-prompt="${escapeAttr(attempt.prompt_url)}">${uiText("比较 Prompt")}</button>` : ""}
              ${attempt.meta_url ? `<a href="${escapeAttr(attempt.meta_url)}" target="_blank">${uiText("详情")}</a>` : ""}
              ${attempt.image_url && !isCurrent ? `<button type="button" class="primary" data-production-start data-restore-version="${escapeAttr(String(attempt.attempt || ""))}">${uiText("设为当前版本")}</button>` : ""}
              ${isCurrent ? `<span class="asset-version-current">${uiText("当前使用中")}</span>` : ""}
            </div>
            <div class="asset-version-prompt-compare hidden" data-version-prompt-result></div>
          </div>
        </article>`;
    }).join("");
    syncProductionStartControls();
    target.querySelectorAll("[data-open-version]").forEach((button) => button.addEventListener("click", () => window.open(button.dataset.openVersion, "_blank")));
    target.querySelectorAll("[data-restore-version]").forEach((button) => button.addEventListener("click", () => guard(() => restoreAssetVersion(asset, Number(button.dataset.restoreVersion)))));
    target.querySelectorAll("[data-compare-version-prompt]").forEach((button) => button.addEventListener("click", () => guard(async () => {
      const result = button.closest(".asset-version-copy")?.querySelector("[data-version-prompt-result]");
      if (!result) return;
      if (result.childElementCount) {
        result.classList.toggle("hidden");
        return;
      }
      button.disabled = true;
      try {
        const response = await fetch(button.dataset.compareVersionPrompt || "");
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        const candidatePrompt = await response.text();
        result.innerHTML = `
          <div><span>${uiText("当前 Prompt")}</span><pre>${escapeHtml(asset.prompt || uiText("当前素材未保存 Prompt"))}</pre></div>
          <div><span>${uiText("版本 Prompt")}</span><pre>${escapeHtml(candidatePrompt || uiText("该版本未保存 Prompt"))}</pre></div>
        `;
        result.classList.remove("hidden");
      } finally {
        button.disabled = false;
      }
    })));
  } catch (error) {
    if (stillSelected()) {
      const errorSignature = `error:${error.message || String(error)}`;
      if (target.dataset.historySignature !== errorSignature) {
        target.dataset.historySignature = errorSignature;
        target.innerHTML = `<div class="asset-version-empty">${uiText("版本历史读取失败：{0}", escapeHtml(error.message || String(error)))}</div>`;
      }
    }
  }
}

function assetVersionComparisonMedia(label, source, current) {
  return `
    <button class="asset-version-compare-item${current ? " current" : ""}" type="button" data-open-version="${escapeAttr(source)}">
      <span>${escapeHtml(label)}</span>
      <img src="${escapeAttr(source)}" alt="${escapeAttr(label)}" loading="lazy" decoding="async">
    </button>
  `;
}

function restoreAssetVersion(asset, attempt) {
  return updateProjectImage(projectContext(), asset, "image-attempts/restore", () => ({
    stage: asset.kind,
    id: asset.id,
    attempt,
  }));
}

function updateProjectImage(project, asset, endpoint, prepareBody) {
  return submitProjectGeneration(project, async () => {
    const body = await prepareBody();
    if (!body || !(await finishPendingPlanSave(project))) return;
    const planVersion = state.planVersion;
    const planRevision = state.planRevision;
    const artifactVersion = state.runArtifactVersion;
    const data = await apiPost(`/api/runs/${encodeURIComponent(project.runId)}/${endpoint}`, body);
    if (!isCurrentProject(project)) return;
    invalidateAssetVersionHistory(asset);
    if (state.planVersion !== planVersion || state.planRevision !== planRevision
        || state.planDirty || state.planSaveInFlight || state.runArtifactVersion !== artifactVersion) {
      await loadRun(project.runId, { preserveEditorFocus: true });
      return;
    }
    applyRunArtifactUpdate(data.run);
    renderJobOutput(currentRunJob(), state.runData);
  });
}

function selectedAsset() {
  const data = state.runData;
  if (!data) return null;
  const assets = allAssets(data);
  return assets.find((asset) => assetKey(asset) === state.selectedAssetKey) || null;
}

function allAssets(data) {
  return libraryAssetGroups(data).flatMap(([, assets]) => assets);
}

function productionNodeForAsset(asset) {
  if (!asset) return null;
  const nodes = Array.isArray(state.runData?.production_graph?.nodes) ? state.runData.production_graph.nodes : [];
  const path = String(asset.path || "").replace(/^\/+/, "");
  if (path) {
    const byArtifact = nodes.find((node) => (node.artifacts || []).some((artifact) => String(artifact?.path || "").replace(/^\/+/, "") === path));
    if (byArtifact) return byArtifact;
  }
  const prefixes = {
    subject: "subject",
    prop: "prop",
    scene: "scene",
    storyboard: "storyboard",
    clip: "clip",
  };
  const prefix = prefixes[asset.kind];
  return prefix ? nodes.find((node) => node.id === `${prefix}:${asset.id || ""}`) || null : null;
}

function libraryAssetGroups(data) {
  const images = (items, kind) => (items || []).map((item) => ({ ...item, kind: item.kind || kind, media_type: "image" }));
  const intro = data?.intro && typeof data.intro === "object" ? data.intro : {};
  const manifest = data?.manifest && typeof data.manifest === "object" ? data.manifest : {};
  const finalMeta = manifest.final_video?.metadata && typeof manifest.final_video.metadata === "object" ? manifest.final_video.metadata : {};
  const bgm = firstObject(data?.background_music, manifest.background_music, finalMeta.background_music);
  const media = {
    clips: (data?.clips || []).map((item) => ({ ...item, kind: "clip", media_type: "video" })),
    voices: (data?.character_voice_references || []).map((item, index) => ({
      ...item,
      kind: "voice_reference",
      id: item.id || `${item.speaker || "voice"}-${index + 1}`,
      name: item.name || uiText("{0} 音色 {1}", item.speaker || uiText("角色"), index + 1),
      media_type: "audio",
    })),
    intro: [
      intro.intro_clip ? { ...intro.intro_clip, kind: "intro_clip", id: "intro", name: uiText("动态片头"), media_type: "video" } : null,
      intro.intro_audio ? { ...intro.intro_audio, kind: "intro_audio", id: "intro-audio", name: uiText("片头旁白"), media_type: "audio" } : null,
    ].filter(Boolean),
    bgm: bgm ? [{ ...bgm, kind: "background_music", id: bgm.id || "bgm", name: bgm.name || bgm.title || uiText("背景音乐"), path: bgm.path || bgm.file || "", media_type: "audio" }] : [],
    final: data?.final_video ? [{ ...data.final_video, kind: "final_video", id: "final", name: uiText("最终视频"), media_type: "video" }] : [],
  };
  return [
    [uiText("封面图"), images(data?.assets?.cover, "cover")],
    [uiText("主体图"), images(data?.assets?.subjects, "subject")],
    [uiText("道具图"), images(data?.assets?.props, "prop")],
    [uiText("场景图"), images(data?.assets?.scenes, "scene")],
    [uiText("分镜图"), images(data?.assets?.storyboards, "storyboard")],
    [uiText("片段视频"), media.clips],
    [uiText("角色音色"), media.voices],
    [uiText("片头素材"), media.intro],
    [uiText("背景音乐"), media.bgm],
    [uiText("最终成片"), media.final],
  ];
}

function assetKey(asset) {
  return `${asset.kind}:${asset.id || asset.name}`;
}

function mediaUrl(record) {
  let url = record?.url || "";
  if (!url && record?.path) {
    const path = String(record.path).replace(/\\/g, "/");
    if (/^https?:\/\//i.test(path)) url = path;
    else if (path.includes("/outputs/")) {
      const outputPath = `outputs/${path.split("/outputs/").pop()}`;
      url = `/media/${outputPath.split("/").map(encodeURIComponent).join("/")}`;
    }
    else if (path.startsWith("outputs/")) url = `/media/${path.split("/").map(encodeURIComponent).join("/")}`;
    else if (state.runId) url = `/media/outputs/${encodeURIComponent(state.runId)}/${path.replace(/^\/+/, "").split("/").map(encodeURIComponent).join("/")}`;
  }
  if (!url) return "";
  const version = record.media_revision || record.mtime || record.size || "";
  if (!version) return url;
  const separator = url.includes("?") ? "&" : "?";
  return `${url}${separator}v=${encodeURIComponent(String(version))}`;
}

function selectAssetForStage(stage, data) {
  const assets = assetsForStage(data, stage);
  if (!assets.length) return;
  state.selectedAssetKey = assetKey(assets[0]);
}

function assetsForStage(data, stage) {
  const assets = data?.assets || {};
  if (stage === "subjects") return assets.subjects || [];
  if (stage === "props") return assets.props || [];
  if (stage === "scenes") return assets.scenes || [];
  if (stage === "storyboards" || stage === "clips") return assets.storyboards || [];
  if (stage === "asset") return allAssets(data);
  return allAssets(data);
}

function shouldOpenAssetsTab(stage) {
  return ["subjects", "props", "scenes", "storyboards", "asset", "full"].includes(stage);
}

function setTab(name) {
  if (!el.panels[name]) name = "overview";
  const changed = name !== state.activeTab;
  state.activeTab = name;
  document.body.dataset.activeTab = name;
  el.tabs.forEach((button) => button.classList.toggle("active", button.dataset.tab === name));
  el.assetWorkspace.setAttribute("aria-pressed", String(name === "assets"));
  el.videoWorkspace.setAttribute("aria-pressed", String(name === "videos"));
  Object.entries(el.panels).forEach(([key, panel]) => {
    if (!panel) return;
    panel.classList.toggle("hidden", key !== name);
  });
  if (changed && state.plan && (state.deferredViews.has(name) || name === "assets")) {
    renderWorkspaceTab(name);
  }
  if (changed) el.editor.scrollTo(0, 0);
}

function markPlanDirty() {
  if (!state.plan || !state.runId) return;
  state.planDirty = true;
  state.planVersion += 1;
  state.planSaveStatus = "dirty";
  updatePlanSaveUi();
  scheduleAutoSave();
}

function scheduleAutoSave() {
  clearPlanSaveTimer();
  if (!state.runId || !state.plan || !state.planDirty) return;
  if (state.planSaveInFlight) return;
  state.planSaveTimer = setTimeout(() => {
    autoSavePlan();
  }, AUTOSAVE_DELAY_MS);
}

async function autoSavePlan() {
  if (!state.planDirty || state.planSaveInFlight) return;
  try {
    await savePlan({ refreshEditor: false });
  } catch (error) {
    state.planSaveStatus = "error";
    updatePlanSaveUi();
    setStatus(() => uiText("自动保存失败：{0}", caughtErrorMessage(error)), true);
  }
}

function clearPlanSaveTimer() {
  if (state.planSaveTimer) {
    clearTimeout(state.planSaveTimer);
    state.planSaveTimer = null;
  }
}

function resetPlanSaveState(status = "idle") {
  clearPlanSaveTimer();
  state.planDirty = false;
  state.planVersion = 0;
  state.planSaveInFlight = false;
  state.planSavePromise = null;
  state.planSaveStatus = status;
  updatePlanSaveUi();
}

function updatePlanSaveUi() {
  if (el.savePlan) {
    const labels = {
      idle: uiText("保存"),
      saved: uiText("已保存"),
      dirty: uiText("保存修改"),
      saving: uiText("保存中"),
      error: uiText("重试保存"),
    };
    el.savePlan.textContent = labels[state.planSaveStatus] || uiText("保存");
    el.savePlan.classList.toggle("hidden", !state.plan);
    el.savePlan.disabled = !state.planDirty || state.planSaveInFlight;
  }
  el.discardPlan.classList.toggle("hidden", !state.planDirty || state.planSaveStatus !== "error");
  el.discardPlan.disabled = state.planSaveInFlight;
}

function field(labelText, name, value, className = "", attrs = "", type = "text") {
  return `
    <label class="${className}">
      ${escapeHtml(labelText)}
      <input type="${type}" name="${escapeAttr(name)}" value="${escapeAttr(value)}" ${attrs}>
    </label>
  `;
}

function area(labelText, name, value, className = "", rows = 4, attrs = "") {
  return `
    <label class="${className}">
      ${escapeHtml(labelText)}
      <textarea name="${escapeAttr(name)}" rows="${rows}" ${attrs}>${escapeHtml(value)}</textarea>
    </label>
  `;
}

const structuredFieldLabels = {
  setup: "开端", rise: "升级", turn: "反转", payoff: "回收", core_goal: "核心目标",
  core_obstacle: "主要阻碍", core_stakes: "失败代价", antagonist_stakes: "阻碍者代价",
  anchor_terms: "主线关键词", continuity_rule: "连续性规则", setup_ladder: "背景铺陈顺序",
  dramatic_question: "核心悬念", mini_turns: "小反转节奏", emotion_ladder: "情绪阶梯",
  sensory_motifs: "感官线索", cliffhanger_rule: "镜尾钩子规则", mode: "模式",
  narration_person: "叙述人称", narrator_identity: "叙述者", pronoun_policy: "代词规则",
  switch_policy: "视角切换规则", pov_subject_hint: "第一视角主体", visual_rules: "画面规则",
  continuity_rules: "连续性规则", allowed_exceptions: "允许例外", source: "来源",
  type: "类型", shape: "形状与结构", material: "材质", colors: "颜色", size: "尺寸与比例",
  unique_marks: "稳定标记", space_layout: "空间布局", scale: "空间尺度",
  foreground_background: "前中后景", lighting: "光线", palette: "色彩", materials: "材质",
  props: "环境物件", atmosphere: "氛围", referenced_prop_ids: "引用道具",
  fixed_prop_identity_anchors: "固定道具锚点", mood: "情绪", energy: "能量",
  purpose: "作用", audience_context_before: "观众已知信息", spoken_causal_bridge: "对白因果承接",
  turn_result: "本镜结果", outgoing_hook: "下一镜钩子", scene_unit: "场景单元",
  beat_role: "节拍作用", visual_change: "画面变化", incoming_action: "承接动作",
  outgoing_action: "离镜动作", power_before: "变化前权力", power_after: "变化后权力",
  new_information: "新增信息", shot_size: "景别", angle: "机位", focus: "视觉焦点",
  emotion: "表演情绪", action_moment: "关键动作瞬间", pov_subject_id: "第一视角角色",
  pov_visible_body_cues: "第一视角身体线索", pov_target: "视线目标",
  visible_subject_positions: "角色站位", visible_prop_positions: "道具位置",
  embedded_subject_ids: "嵌入角色", speaker: "说话角色", text: "中文台词", text_en: "英文台词",
  voice: "音色摘要", voice_en: "完整音色指令", delivery: "表达方式", intent: "表达意图",
  performance_tags: "表演标签", emotion_start: "起始情绪", emotion_turn: "情绪转折",
  emotion_end: "落点情绪", pace: "语速节奏", emphasis: "重音", pause: "停顿",
  pitch: "音高", volume: "音量", breath: "呼吸", id: "编号", description: "画面",
  subjects: "出镜角色", composition: "构图", transition: "转场", duration_weight: "时长权重",
  motion_style: "运动方式", image_prompt: "图片提示词",
};

function structuredObjectEditor(title, root, value, preferredKeys = []) {
  const source = value && typeof value === "object" && !Array.isArray(value) ? value : {};
  const entries = flattenStructuredEntries(source);
  const seen = new Set(entries.map(([path]) => path));
  preferredKeys.forEach((key) => {
    if (!seen.has(key)) entries.push([key, ""]);
  });
  return `
    <fieldset class="structured-editor span-2">
      <legend>${escapeHtml(title)}</legend>
      <div class="structured-editor-grid">
        ${entries.length ? entries.map(([path, item]) => structuredValueField(root, path, item)).join("") : `<p class="structured-empty">${uiText("暂无设定")}</p>`}
      </div>
    </fieldset>
  `;
}

function structuredCollectionEditor(title, root, items) {
  const rows = Array.isArray(items) ? items : [];
  return `
    <fieldset class="structured-editor structured-collection span-2">
      <legend>${escapeHtml(title)}</legend>
      <div class="structured-collection-list">
        ${rows.length ? rows.map((item, index) => {
          const entries = flattenStructuredEntries(item && typeof item === "object" ? item : {});
          const heading = item?.speaker || item?.id || `${title} ${index + 1}`;
          return `<details class="structured-item" ${index === 0 ? "open" : ""}>
            <summary><span>${escapeHtml(String(heading))}</span><button type="button" data-remove-structured-item="${escapeAttr(root)}" data-item-index="${index}">${uiText("删除")}</button></summary>
            <div class="structured-editor-grid">
              ${entries.map(([path, entry]) => structuredValueField(root, path, entry, index)).join("") || `<p class="structured-empty">${uiText("暂无内容")}</p>`}
            </div>
          </details>`;
        }).join("") : `<p class="structured-empty">${uiText("暂无{0}", escapeHtml(title))}</p>`}
      </div>
      <button class="secondary structured-add" type="button" data-add-structured-item="${escapeAttr(root)}">${uiText("新增{0}", escapeHtml(title))}</button>
    </fieldset>
  `;
}

function structuredValueField(root, path, value, index = null) {
  const type = Array.isArray(value) ? "array" : typeof value === "number" ? "number" : typeof value === "boolean" ? "boolean" : "string";
  const shown = Array.isArray(value) ? value.join("\n") : value == null ? "" : String(value);
  const leaf = path.split(".").at(-1);
  const label = uiText(structuredFieldLabels[path] || structuredFieldLabels[leaf] || leaf.replaceAll("_", " "));
  const collectionAttrs = index === null ? "" : `data-structured-index="${index}"`;
  return `<label>${escapeHtml(label)}<textarea rows="${shown.length > 120 ? 4 : 2}" data-structured-root="${escapeAttr(root)}" data-structured-path="${escapeAttr(path)}" data-structured-type="${type}" ${collectionAttrs}>${escapeHtml(shown)}</textarea></label>`;
}

function flattenStructuredEntries(value, prefix = "") {
  const rows = [];
  Object.entries(value || {}).forEach(([key, item]) => {
    const path = prefix ? `${prefix}.${key}` : key;
    if (item && typeof item === "object" && !Array.isArray(item)) rows.push(...flattenStructuredEntries(item, path));
    else rows.push([path, item]);
  });
  return rows;
}

function bindStructuredEditors(container, target, rerender = null) {
  container.querySelectorAll("[data-structured-root]").forEach((input) => {
    input.addEventListener("input", () => {
      const root = input.dataset.structuredRoot;
      const index = input.dataset.structuredIndex;
      let destination;
      if (index === undefined) {
        target[root] ||= {};
        destination = target[root];
      } else {
        target[root] ||= [];
        target[root][Number(index)] ||= {};
        destination = target[root][Number(index)];
      }
      setStructuredValue(destination, input.dataset.structuredPath, input.value, input.dataset.structuredType);
      markPlanDirty();
    });
  });
  container.querySelectorAll("[data-add-structured-item]").forEach((button) => {
    button.addEventListener("click", () => {
      const root = button.dataset.addStructuredItem;
      target[root] ||= [];
      target[root].push(defaultStructuredItem(root));
      markPlanDirty();
      rerender?.();
    });
  });
  container.querySelectorAll("[data-remove-structured-item]").forEach((button) => {
    button.addEventListener("click", (event) => {
      event.preventDefault();
      const root = button.dataset.removeStructuredItem;
      target[root]?.splice(Number(button.dataset.itemIndex), 1);
      markPlanDirty();
      rerender?.();
    });
  });
}

function setStructuredValue(target, path, raw, type) {
  const keys = String(path || "").split(".").filter(Boolean);
  if (!keys.length) return;
  let cursor = target;
  keys.slice(0, -1).forEach((key) => {
    if (!cursor[key] || typeof cursor[key] !== "object" || Array.isArray(cursor[key])) cursor[key] = {};
    cursor = cursor[key];
  });
  const value = type === "array" ? lines(raw)
    : type === "number" ? Number(raw || 0)
      : type === "boolean" ? !["false", "0", "no", "否"].includes(raw.trim().toLowerCase())
        : raw;
  cursor[keys.at(-1)] = value;
}

function defaultStructuredItem(root) {
  if (root === "dialogues") return { speaker: "", text: "", text_en: "", delivery: "dialogue", intent: "", performance_tags: [], performance: {} };
  if (root === "montage_beats") return { id: "", description: "", subjects: [], composition: "", transition: "cut", duration_weight: 1 };
  return {};
}

function bindValue(name, setter) {
  const input = el.editor.querySelector(`[name='${name}']`);
  if (input) {
    input.addEventListener("input", () => {
      setter(input.value);
      markPlanDirty();
    });
  }
}

function ensureArtStyle() {
  if (!state.plan.art_style) {
    state.plan.art_style = {
      base_style: "",
      visual_description: "",
      prompt_prefix: "",
      negative_prompt: "",
      aspect_ratio: "16:9",
    };
  }
}

function defaultShot(index) {
  return {
    id: `shot_${String(index).padStart(3, "0")}`,
    act: "",
    scene_id: state.plan.scenes?.[0]?.id || "",
    title: uiText("分镜 {0}", index),
    description: "",
    narration: "",
    narration_en: "",
    perspective: "",
    composition: "",
    camera: "",
    subjects: state.plan.subjects?.[0]?.id ? [state.plan.subjects[0].id] : [],
    props: state.plan.props?.[0]?.id ? [state.plan.props[0].id] : [],
    dialogues: [],
    image_prompt: "",
    video_prompt: "",
    duration_seconds: 4,
    frame_type: "normal",
    visual_directive: {},
    narration_delivery: [],
    music_cue: {},
    dialogue_continuity: {},
    editorial_beat: {},
    montage_beats: [],
    reference_images: [],
  };
}

function agentOperationPending() {
  return Boolean(state.agentBusy || state.agentTurnActive || state.agentJobId || state.agentAutoChain?.active);
}

function productionStartBlocked() {
  return projectGenerationBusy() || agentOperationPending() || state.agentSessionResolving || state.configSaves.has(state.runId);
}

function syncProductionStartControls() {
  const blocked = productionStartBlocked();
  el.editor.querySelectorAll("[data-production-start]").forEach((button) => {
    button.disabled = blocked || button.dataset.nodeBusy === "true" || button.hasAttribute("data-production-missing-input");
  });
}

function updateButtons(running = false) {
  const hasPlan = Boolean(state.plan && state.runId);
  const activeJob = Boolean(state.jobId && state.watchedJobRunId === state.runId);
  const pipelineBusy = Boolean(running || projectGenerationBusy());
  const agentWaiting = agentOperationPending();
  const agentResolving = state.agentSessionResolving || Boolean(state.workspaceRestore && !state.agentSessionId);
  const savingConfig = state.configSaves.has(state.runId);
  el.projectDiagnosticsButton.disabled = !state.runId;
  el.agentNewSession.disabled = agentResolving;
  el.agentInput.readOnly = agentResolving;
  for (const button of [el.agentAttach, el.agentImageButton, el.agentAssetButton]) {
    if (button) button.disabled = agentResolving;
  }
  if (el.stopJob) {
    const agentJob = state.agentJobId || state.agentAutoChain?.active_job_id;
    const agentControlsJob = agentWaiting && agentJob === state.jobId && agentWorkBelongsToCurrentProject();
    el.stopJob.classList.toggle("hidden", !activeJob || agentControlsJob);
    el.stopJob.disabled = el.stopJob.classList.contains("hidden");
  }
  if (el.stopAgent) {
    el.stopAgent.classList.toggle("hidden", !agentWaiting || !agentWorkBelongsToCurrentProject());
    el.stopAgent.disabled = el.stopAgent.classList.contains("hidden");
    el.stopAgent.textContent = uiText("停止生成");
  }
  updatePlanSaveUi();
  el.canvasRunAll.disabled = !hasPlan || pipelineBusy || agentWaiting || agentResolving || savingConfig
    || state.runData?.planning_lifecycle?.ready_for_production === false;
  el.canvasRunAll.textContent = state.generationSubmissions.has(state.runId) ? uiText("提交中…") : uiText("生成成片");
  el.config.disabled = pipelineBusy || agentWaiting;
  el.config.setAttribute("aria-busy", String(savingConfig));
  el.refreshRuns.disabled = state.runsRefreshing;
  el.agentSend.disabled = agentWaiting || agentResolving || savingConfig;
  el.agentSend.classList.toggle("waiting", agentWaiting || agentResolving || savingConfig);
  el.agentSend.textContent = agentResolving ? uiText("正在切换") : savingConfig ? uiText("保存模式中") : agentWaiting ? uiText("等待中") : uiText("发送");
  el.agentQuickButtons.forEach((button) => {
    button.disabled = agentWaiting || agentResolving || pipelineBusy || savingConfig;
  });
  syncProductionStartControls();
}

function swapShots(a, b) {
  const shots = state.plan.shots;
  [shots[a], shots[b]] = [shots[b], shots[a]];
}

function renderWorkspaceNoticeText() {
  if (state.workspaceNoticeMessage) {
    el.workspaceNotice.querySelector("span").textContent = state.workspaceNoticeMessage();
  }
}

function setStatus(message, isError = false, submissionId = "") {
  if (!isError) return;
  el.openCopy.hidden = true;
  el.workspaceNotice.dataset.submissionId = submissionId;
  el.workspaceNotice.classList.remove("is-success");
  state.workspaceNoticeMessage = typeof message === "function" ? message : () => message;
  renderWorkspaceNoticeText();
  el.workspaceNotice.classList.remove("hidden");
}

async function apiGet(path) {
  return apiRequest(path, {}, { attempts: 3 });
}

async function apiPost(path, body, retryOptions = {}) {
  return apiRequest(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  }, retryOptions);
}

function postProjectJob(path, body) {
  return postWithReceipt(path, body, "job_id", "任务");
}

async function postWithReceipt(path, body, receiptField, labelKey) {
  const { api_key, tts_api_key, bgm_api_key, ...action } = body;
  const signature = JSON.stringify(action);
  const slot = body.run_id ? `${path}/${encodeURIComponent(body.run_id)}` : path;
  const storageKey = PROJECT_JOB_STORAGE_PREFIX + slot;
  const fingerprint = globalThis.crypto?.subtle
    ? Array.from(new Uint8Array(await crypto.subtle.digest("SHA-256", new TextEncoder().encode(signature))),
      (value) => value.toString(16).padStart(2, "0")).join("")
    : signature;
  const saved = getSessionJson(storageKey);
  const pending = state.projectJobRequests.get(slot);
  const request = pending?.signature === signature ? pending : {
    signature,
    id: (!pending && saved?.fingerprint === fingerprint && saved.id)
      || Array.from(crypto.getRandomValues(new Uint8Array(16)), (value) =>
        value.toString(16).padStart(2, "0")).join(""),
  };
  state.projectJobRequests.set(slot, request);
  setSessionValue(storageKey, JSON.stringify({ id: request.id, fingerprint }));
  const forget = () => {
    if (state.projectJobRequests.get(slot) !== request) return;
    state.projectJobRequests.delete(slot);
    removeSessionValue(storageKey);
  };
  try {
    const result = await apiPost(path, { ...body, client_request_id: request.id }, { attempts: 3 });
    if (!result?.[receiptField]) {
      const renderMessage = () => uiText("响应缺少{0}标识", uiText(labelKey));
      throw Object.assign(new Error(renderMessage()), { renderMessage, retryable: true });
    }
    forget();
    if (el.workspaceNotice.dataset.submissionId === request.id) {
      el.workspaceNotice.classList.add("hidden");
    }
    return result;
  } catch (error) {
    if (isRetryableRequest(error)) {
      const originalMessage = error.message;
      const renderOriginal = error.renderMessage || (() => originalMessage);
      error.renderMessage = () => uiText("暂未收到{0}回执。按相同设置重试可找回{1}。 {2}", uiText(labelKey), uiText(labelKey), renderOriginal());
      error.message = error.renderMessage();
      error.submissionId = request.id;
    } else {
      forget();
    }
    throw error;
  }
}

function isRetryableRequest(error) {
  return error?.retryable === true || error instanceof TypeError;
}

async function apiRequest(path, fetchOptions = {}, retryOptions = {}) {
  const attempts = Math.max(1, Number(retryOptions.attempts || 1));
  let lastError = null;
  for (let attempt = 1; attempt <= attempts; attempt += 1) {
    try {
      const headers = new Headers(fetchOptions.headers);
      headers.set("X-ShortDrama-Language", uiLanguage);
      const response = await fetch(path, { ...fetchOptions, headers });
      return await readResponse(response);
    } catch (error) {
      lastError = error;
      if (!isRetryableRequest(error) || attempt >= attempts) throw error;
      await waitMs(400 * (2 ** (attempt - 1)));
    }
  }
  throw lastError || new Error("API request failed");
}

async function readResponse(response) {
  const contentType = response.headers.get("content-type") || "";
  const text = await response.text();
  let data = null;
  if (contentType.includes("application/json")) {
    try {
      data = JSON.parse(text || "{}");
    } catch (error) {
      throw Object.assign(uiError("API 返回了无效 JSON：{0}", error.message), { retryable: true });
    }
  } else {
    const preview = text.replace(/\s+/g, " ").trim().slice(0, 180);
    const error = preview.startsWith("<!DOCTYPE") || preview.startsWith("<html")
      ? uiError("API 返回了 HTML 页面，通常是 Cloudflare tunnel、登录态或服务路由异常。请刷新页面后重试。")
      : uiError("API 返回了非 JSON 响应：{0}", preview || response.statusText);
    error.retryable = true;
    error.status = response.status;
    throw error;
  }
  if (!response.ok) {
    const detail = data.error_detail && typeof data.error_detail === "object" ? data.error_detail : {};
    const message = data.error_message || data.error || detail.message || response.statusText;
    const error = new Error(message);
    error.detail = detail;
    error.renderMessage = () => (uiLanguage === "en" ? detail.message_en : detail.message) || message;
    error.status = response.status;
    error.retryable = [408, 425, 429, 500, 502, 503, 504].includes(response.status);
    throw error;
  }
  return data;
}

async function guard(fn) {
  try {
    await fn();
  } catch (error) {
    if (!error?.projectScope || isCurrentProject(error.projectScope)) {
      setStatus(() => formatCaughtError(error), true, error?.submissionId);
    }
  } finally {
    updateButtons();
  }
}

function localizedErrorText(detail, fallback = "") {
  if (uiLanguage === "en" && detail?.message_en) return detail.message_en;
  return fallback;
}

function localizedJobError(job) {
  if (uiLanguage === "zh") return job?.error || "";
  const detail = job?.error_detail;
  const message = localizedErrorText(detail, job?.error ? uiText("任务执行失败，请查看调试日志。") : "");
  return [message, detail?.debug_id ? `Debug ID: ${detail.debug_id}` : ""].filter(Boolean).join(" · ");
}

function uiError(key, ...values) {
  const renderMessage = () => uiText(key, ...values);
  return Object.assign(new Error(renderMessage()), { renderMessage });
}

function caughtErrorMessage(error) {
  return error?.renderMessage?.() || error?.message || String(error);
}

function formatCaughtError(error) {
  const detail = error?.detail && typeof error.detail === "object" ? error.detail : {};
  const parts = [caughtErrorMessage(error)];
  if (detail.code) parts.push(`code: ${detail.code}`);
  if (detail.debug_id) parts.push(`debug_id: ${detail.debug_id}`);
  return parts.filter(Boolean).join(" · ");
}

function readFileAsDataUrl(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result);
    reader.onerror = () => reject(reader.error);
    reader.readAsDataURL(file);
  });
}

async function copyText(text) {
  if (navigator.clipboard?.writeText) {
    await navigator.clipboard.writeText(text);
    setStatus(uiText("Prompt 已复制"));
    return;
  }
  const textarea = document.createElement("textarea");
  textarea.value = text;
  document.body.appendChild(textarea);
  textarea.select();
  document.execCommand("copy");
  textarea.remove();
  setStatus(uiText("Prompt 已复制"));
}

function lines(text) {
  return text
    .split("\n")
    .map((line) => line.trim())
    .filter(Boolean);
}

function escapeHtml(value) {
  return String(value ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function escapeAttr(value) {
  return escapeHtml(value).replaceAll("'", "&#39;");
}
