/* AskPage Frontend Controller */

const TOKEN_KEY = "askpage_rag_jwt";
const THEME_KEY = "askpage_theme";
const LEGACY_TOKEN_KEY = "veritas_rag_jwt";
const LEGACY_THEME_KEY = "veritas_theme";

function applyTheme(theme) {
  const active = theme === "dark" ? "dark" : "light";
  document.documentElement.setAttribute("data-theme", active);
  const icon = document.getElementById("themeIcon");
  const label = document.getElementById("themeLabel");
  if (icon) icon.innerHTML = active === "dark" ? "&#x2600;" : "&#x263E;";
  if (label) label.textContent = active === "dark" ? "Light" : "Dark";
}

function initTheme() {
  const saved = localStorage.getItem(THEME_KEY) || localStorage.getItem(LEGACY_THEME_KEY);
  applyTheme(saved || "light");
  const btn = document.getElementById("themeToggleBtn");
  if (btn) {
    btn.addEventListener("click", () => {
      const curr = document.documentElement.getAttribute("data-theme") === "dark" ? "dark" : "light";
      const next = curr === "dark" ? "light" : "dark";
      localStorage.setItem(THEME_KEY, next);
      applyTheme(next);
      if (typeof renderGoogleButton === "function") renderGoogleButton();
    });
  }
}

initTheme();

// Plain-Language Feature Explanations + Everyday Examples for #modes section
const MODE_EXPLANATIONS = {
  naive: {
    query: '"What is our lunch budget limit, and can I expense a surfboard?"',
    mechanism:
      "Looks through your uploaded files for pages with a similar topic to travel and budgets, even if exact words differ.",
    outputHtml:
      'Finds the lunch budget from <span class="mono-tag">[travel_policy.pdf, p.1]</span>, though it may still try to guess an answer about surfboards.',
  },
  hybrid: {
    query: '"What is our Form W-9 rule, and can I claim a surfboard on my travel bill?"',
    mechanism:
      "Searches for both the exact words ('Form W-9') and the general meaning at the same time so exact names and codes are never missed.",
    outputHtml:
      'Pulls up <span class="mono-tag">[travel_policy.pdf, p.2]</span> for the exact Form W-9 rule, with clickable proof links right under the answer.',
  },
  hybrid_rerank: {
    query: '"What is our Form W-9 rule, and can I claim a surfboard on my travel bill?"',
    mechanism:
      "Finds the exact Form W-9 section, double-checks whether surfboards appear anywhere in your files, and blocks unsupported guesses.",
    outputHtml:
      'Answers the Form W-9 question using <span class="mono-tag">[travel_policy.pdf, p.2]</span> and clearly says your documents do not mention surfboards.',
  },
  telemetry: {
    query: 'Ask a question on your PDFs, then open the "Benchmarks & Telemetry" tab',
    mechanism:
      "Measures how many milliseconds each search step took, counts tokens used, and saves everything privately under your own login.",
    outputHtml:
      'Displays a clean dashboard of <span class="mono-tag">Your Average Speed</span>, question count, and per-query timing logs—isolated from all other users.',
  },
  benchmarks: {
    query: "Compare Quick Topic Search vs. Fact-Checked Search on 72 sample questions",
    mechanism:
      "Tests all three search styles on real documents and measures how often each one picks the right page and avoids making things up.",
    outputHtml:
      'Shows a side-by-side scorecard inside your workspace: <span class="mono-tag">88.9% Fact-Checked</span> accuracy vs. 69.4% for basic search.',
  },
};

// Interactive Pipeline Stages (Plain Language)
const PIPELINE_STAGES = {
  ingest: {
    title: "01 · Upload & Page Organization",
    copy: "Supports PDF, Markdown, and text files up to 25 MB. Avoids duplicate uploads automatically and keeps every page number and heading intact.",
  },
  hybrid: {
    title: "02 · Word + Meaning Search",
    copy: "Searches both for your exact keywords (like names, dates, or form numbers) and for overall meaning at the same time so key details aren't missed.",
  },
  rerank: {
    title: "03 · Fact-Check Confidence Filter",
    copy: "Double-checks the strongest matching pages before writing a reply. If your documents don't actually contain the answer, AskPage stops instead of guessing.",
  },
  cite: {
    title: "04 · Verified Answer & Page Proof",
    copy: "Streams your answer live alongside clickable [file, page] proof snippets, speed stats, and saved personal history.",
  },
};

// Fallback snapshot from evals/results/latest_benchmark.json
const FALLBACK_BENCHMARK = {
  corpus: { documents: 12, chunks: 71 },
  threshold: 0.25,
  modes: [
    {
      mode: "naive",
      recall_at_5: 0.8867,
      mrr: 0.8383,
      faithfulness: 0.6944,
      citation_accuracy: 0.4792,
      abstention_accuracy: 0.6944,
      avg_latency_ms: 99.9,
      p95_latency_ms: 128.1,
      total_questions: 72,
    },
    {
      mode: "hybrid",
      recall_at_5: 0.9467,
      mrr: 0.8907,
      faithfulness: 0.6944,
      citation_accuracy: 0.4861,
      abstention_accuracy: 0.6944,
      avg_latency_ms: 100.3,
      p95_latency_ms: 124.6,
      total_questions: 72,
    },
    {
      mode: "hybrid_rerank",
      recall_at_5: 0.88,
      mrr: 0.95,
      faithfulness: 0.8889,
      citation_accuracy: 0.7639,
      abstention_accuracy: 0.8889,
      avg_latency_ms: 3647.8,
      p95_latency_ms: 9766.4,
      total_questions: 72,
    },
  ],
};

// Intersection Observer for smooth landing scroll reveals
const revealObserver = new IntersectionObserver(
  (entries) => {
    entries.forEach((entry) => {
      if (entry.isIntersecting) {
        entry.target.classList.add("visible");
      }
    });
  },
  { threshold: 0.08 }
);

function revealAllLandingSections() {
  document.querySelectorAll("#landingView .reveal").forEach((el) => {
    el.classList.add("visible");
  });
}

function scrollToLandingSection(sectionId) {
  showView("landing");
  revealAllLandingSections();
  const target = document.getElementById(sectionId);
  if (target) {
    requestAnimationFrame(() => {
      target.scrollIntoView({ behavior: "smooth", block: "start" });
    });
  }
}

document.querySelectorAll(".reveal").forEach((el) => revealObserver.observe(el));

// State
let authMode = "login";
let currentUser = null;
let documentsCache = [];
let historyCountCache = 0;
let selectedDocIds = new Set();
let selectedMode = "hybrid_rerank";
let selectedAvatarColor = "#d9531e";
let selectedAvatarIcon = "initials";
let selectedAvatarImage = "";
let pendingUploadFiles = [];
let sessionConversation = [];
let lastCompletedTurn = null;
let latestRawAnswer = "";
let authConfig = {
  google_enabled: false,
  google_client_id: null,
  password_signup_enabled: true,
};
let googleScriptRequested = false;
let googleInitialized = false;

const MODE_LABELS = {
  hybrid_rerank: "Fact-Checked Search",
  hybrid: "Word + Meaning Search",
  naive: "Quick Topic Search",
};

// DOM References
const landingView = document.getElementById("landingView");
const authView = document.getElementById("authView");
const signingInView = document.getElementById("signingInView");
const workspaceView = document.getElementById("workspaceView");

const publicNav = document.getElementById("publicNav");
const privateNav = document.getElementById("privateNav");
let authTransitionSeq = 0;

// Interactive Pipeline Stage Selector
document.querySelectorAll(".pipe-node").forEach((node) => {
  node.addEventListener("click", () => {
    document.querySelectorAll(".pipe-node").forEach((n) => n.classList.remove("active"));
    node.classList.add("active");
    const stage = PIPELINE_STAGES[node.dataset.stage];
    if (stage) {
      document.getElementById("stageDetailTitle").textContent = stage.title;
      document.getElementById("stageDetailCopy").textContent = stage.copy;
    }
  });
});

// Interactive Retrieval Mode Selector (#modes)
document.querySelectorAll(".mode-card").forEach((card) => {
  card.addEventListener("click", () => {
    document.querySelectorAll(".mode-card").forEach((c) => c.classList.remove("active"));
    card.classList.add("active");
    const info = MODE_EXPLANATIONS[card.dataset.rmode];
    if (info) {
      document.getElementById("modeExQuery").textContent = info.query;
      document.getElementById("modeExMechanism").textContent = info.mechanism;
      document.getElementById("modeExOutput").innerHTML = info.outputHtml;
    }
  });
});

// Navigation Buttons & Smooth Links
document.getElementById("brandHomeBtn").addEventListener("click", (e) => {
  e.preventDefault();
  if (currentUser) {
    showView("workspace");
  } else {
    scrollToLandingSection("top");
  }
});

[
  ["navWorkflowLink", "workflow"],
  ["navModesLink", "modes"],
].forEach(([id, sectionId]) => {
  const el = document.getElementById(id);
  if (el) {
    el.addEventListener("click", (e) => {
      e.preventDefault();
      scrollToLandingSection(sectionId);
    });
  }
});

document.getElementById("navLoginBtn").addEventListener("click", () => openAuth("login"));
document.getElementById("navJoinBtn").addEventListener("click", () => openAuth("register"));
document.getElementById("heroJoinBtn").addEventListener("click", () => openAuth("register"));
document.getElementById("heroLoginBtn").addEventListener("click", () => openAuth("login"));
document.getElementById("footerJoinBtn").addEventListener("click", () => openAuth("register"));
document.getElementById("authBackBtn").addEventListener("click", () => scrollToLandingSection("top"));
document.getElementById("logoutBtn").addEventListener("click", () => {
  closeAccountDropdown();
  logout();
});

// Auth Tabs
const tabLoginBtn = document.getElementById("tabLoginBtn");
const tabRegisterBtn = document.getElementById("tabRegisterBtn");
const nameFieldWrap = document.getElementById("nameFieldWrap");
const authTitle = document.getElementById("authTitle");
const authSubtitle = document.getElementById("authSubtitle");
const authSubmitBtn = document.getElementById("authSubmitBtn");
const authError = document.getElementById("authError");
const authPasswordInput = document.getElementById("authPassword");
const togglePwBtn = document.getElementById("togglePwBtn");

tabLoginBtn.addEventListener("click", () => setAuthMode("login"));
tabRegisterBtn.addEventListener("click", () => setAuthMode("register"));

if (togglePwBtn && authPasswordInput) {
  togglePwBtn.addEventListener("click", () => {
    const isHidden = authPasswordInput.type === "password";
    authPasswordInput.type = isHidden ? "text" : "password";
    togglePwBtn.textContent = isHidden ? "Hide" : "Show";
  });
}

function setAuthMode(mode) {
  authMode = mode;
  authError.classList.add("hidden");
  const authFormEl = document.getElementById("authForm");
  const googleSection = document.getElementById("googleAuthSection");
  const googleOnlyNotice = document.getElementById("googleOnlyNotice");
  const authOrDivider = document.getElementById("authOrDivider");
  const googleLoginHint = document.getElementById("googleLoginHint");
  authError.classList.remove("is-info");

  if (googleSection) {
    googleSection.classList.toggle("hidden", !authConfig.google_enabled);
  }

  if (mode === "register") {
    tabRegisterBtn.classList.add("active");
    tabLoginBtn.classList.remove("active");
    nameFieldWrap.classList.remove("hidden");
    authPasswordInput.setAttribute("autocomplete", "new-password");
    authTitle.textContent = "Create your account";
    const googleRequiredForSignup =
      authConfig.google_enabled && !authConfig.password_signup_enabled;
    if (authFormEl) authFormEl.classList.toggle("hidden", googleRequiredForSignup);
    if (googleOnlyNotice) googleOnlyNotice.classList.toggle("hidden", !googleRequiredForSignup);
    if (googleLoginHint) googleLoginHint.classList.add("hidden");
    if (authOrDivider) authOrDivider.classList.toggle("hidden", googleRequiredForSignup);
    authSubtitle.textContent = googleRequiredForSignup
      ? "Continue with Google to verify your email and create your private vault."
      : "Get your private RAG document vault and query history.";
    authSubmitBtn.textContent = "Create Account";
  } else {
    tabLoginBtn.classList.add("active");
    tabRegisterBtn.classList.remove("active");
    nameFieldWrap.classList.add("hidden");
    if (authFormEl) authFormEl.classList.remove("hidden");
    if (googleOnlyNotice) googleOnlyNotice.classList.add("hidden");
    if (googleLoginHint) googleLoginHint.classList.toggle("hidden", !authConfig.google_enabled);
    if (authOrDivider) authOrDivider.classList.toggle("hidden", !authConfig.google_enabled);
    authPasswordInput.setAttribute("autocomplete", "current-password");
    authTitle.textContent = "Welcome back";
    authSubtitle.textContent = "Sign in to access your indexed documents and query history.";
    authSubmitBtn.textContent = "Sign In";
  }
}

function openAuth(mode) {
  setAuthMode(mode);
  showView("auth");
}

function showView(name) {
  [landingView, authView, signingInView, workspaceView].forEach((v) => {
    if (v) v.classList.add("hidden");
  });
  if (name === "landing") {
    authTransitionSeq += 1;
    landingView.classList.remove("hidden");
    publicNav.classList.remove("hidden");
    privateNav.classList.add("hidden");
    revealAllLandingSections();
  } else if (name === "auth") {
    authTransitionSeq += 1;
    authView.classList.remove("hidden");
    publicNav.classList.remove("hidden");
    privateNav.classList.add("hidden");
  } else if (name === "signing-in") {
    if (signingInView) signingInView.classList.remove("hidden");
    publicNav.classList.add("hidden");
    privateNav.classList.add("hidden");
  } else if (name === "workspace") {
    workspaceView.classList.remove("hidden");
    publicNav.classList.add("hidden");
    privateNav.classList.remove("hidden");
  }
}

const SIGNING_IN_COPY = {
  login: {
    eyebrow: "SECURE SIGN-IN",
    title: "Signing you in…",
    subtitle: "Verifying your credentials and preparing your private document vault.",
    verifyLabel: "Verifying your credentials",
    doneTitle: "Welcome back",
    doneSubtitle: "Your private vault is ready. Opening AskPage…",
  },
  register: {
    eyebrow: "CREATING ACCOUNT",
    title: "Creating your account…",
    subtitle: "Setting up your private document vault and query history.",
    verifyLabel: "Creating your account profile",
    doneTitle: "You're all set",
    doneSubtitle: "Your private vault is ready. Opening AskPage…",
  },
  google: {
    eyebrow: "GOOGLE SIGN-IN",
    title: "Signing you in…",
    subtitle: "Confirming your verified Google account and loading your vault.",
    verifyLabel: "Verifying your Google account",
    doneTitle: "Signed in with Google",
    doneSubtitle: "Your private vault is ready. Opening AskPage…",
  },
};

function setSigningInStepState(stepName, state, defaultNum) {
  const stepEl = document.querySelector(`#signingInSteps .signing-step[data-step="${stepName}"]`);
  if (!stepEl) return;
  stepEl.classList.remove("active", "done");
  const dot = stepEl.querySelector(".signing-step-dot");
  if (state === "done") {
    stepEl.classList.add("done");
    if (dot) dot.textContent = "✓";
  } else if (state === "active") {
    stepEl.classList.add("active");
    if (dot) dot.textContent = defaultNum;
  } else if (dot) {
    dot.textContent = defaultNum;
  }
}

function showSigningInView(flow = "login") {
  const copy = SIGNING_IN_COPY[flow] || SIGNING_IN_COPY.login;
  const orb = document.getElementById("signingInOrb");
  const mark = document.getElementById("signingInMark");
  const eyebrow = document.getElementById("signingInEyebrow");
  const title = document.getElementById("signingInTitle");
  const subtitle = document.getElementById("signingInSubtitle");
  const verifyLabel = document.getElementById("signingStepVerifyLabel");
  const fill = document.getElementById("signingInProgressFill");

  if (orb) orb.classList.remove("is-ready");
  if (mark) mark.textContent = "A";
  if (eyebrow) eyebrow.textContent = copy.eyebrow;
  if (title) title.textContent = copy.title;
  if (subtitle) subtitle.textContent = copy.subtitle;
  if (verifyLabel) verifyLabel.textContent = copy.verifyLabel;
  if (fill) {
    fill.classList.remove("is-done");
    fill.style.width = "32%";
  }
  setSigningInStepState("verify", "active", "01");
  setSigningInStepState("vault", "pending", "02");
  setSigningInStepState("workspace", "pending", "03");

  authTransitionSeq += 1;
  const seq = authTransitionSeq;
  showView("signing-in");
  return { seq, startedAt: performance.now(), copy };
}

function waitMs(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

async function completeSigningInAndEnterWorkspace(data, transition) {
  localStorage.setItem(TOKEN_KEY, data.access_token);
  currentUser = data.user;

  if (!transition || transition.seq !== authTransitionSeq) {
    enterWorkspace();
    return;
  }

  const fill = document.getElementById("signingInProgressFill");
  setSigningInStepState("verify", "done", "01");
  setSigningInStepState("vault", "active", "02");
  if (fill) fill.style.width = "68%";

  const elapsed = performance.now() - transition.startedAt;
  const minVerifyMs = 450;
  if (elapsed < minVerifyMs) {
    await waitMs(minVerifyMs - elapsed);
  }
  if (transition.seq !== authTransitionSeq) return;

  setSigningInStepState("vault", "done", "02");
  setSigningInStepState("workspace", "done", "03");
  if (fill) {
    fill.style.width = "100%";
    fill.classList.add("is-done");
  }
  const orb = document.getElementById("signingInOrb");
  const mark = document.getElementById("signingInMark");
  const title = document.getElementById("signingInTitle");
  const subtitle = document.getElementById("signingInSubtitle");
  const eyebrow = document.getElementById("signingInEyebrow");
  if (orb) orb.classList.add("is-ready");
  if (mark) mark.textContent = "✓";
  if (eyebrow) eyebrow.textContent = "VERIFIED";
  if (title) title.textContent = transition.copy.doneTitle;
  if (subtitle) subtitle.textContent = transition.copy.doneSubtitle;

  await waitMs(520);
  if (transition.seq !== authTransitionSeq) return;
  enterWorkspace();
}

// Workspace sub-tabs & Account Navigation
function switchWorkspaceTab(target) {
  document.querySelectorAll(".ws-tab").forEach((b) => {
    b.classList.toggle("active", b.dataset.ws === target);
  });
  document.getElementById("ws-qa").classList.toggle("hidden", target !== "qa");
  document.getElementById("ws-metrics").classList.toggle("hidden", target !== "metrics");
  document.getElementById("ws-account").classList.toggle("hidden", target !== "account");
  if (target === "metrics") loadMetricsDashboard();
  if (target === "account") populateAccountSection();
}

document.querySelectorAll(".ws-tab").forEach((btn) => {
  btn.addEventListener("click", () => switchWorkspaceTab(btn.dataset.ws));
});

// Auth & API URL Helpers
const API_BASE = String(window.ASKPAGE_API_BASE || "").replace(/\/+$/, "");

function apiUrl(path) {
  return /^https?:\/\//i.test(path) ? path : `${API_BASE}${path}`;
}

function getToken() {
  return localStorage.getItem(TOKEN_KEY) || localStorage.getItem(LEGACY_TOKEN_KEY);
}

function authHeaders(extra = {}) {
  const token = getToken();
  return token ? { ...extra, Authorization: `Bearer ${token}` } : extra;
}

async function apiFetch(url, options = {}) {
  const headers = authHeaders(options.headers || {});
  const resp = await fetch(apiUrl(url), { ...options, headers });
  if (resp.status === 401) {
    logout();
    throw new Error("Session expired. Please sign in again.");
  }
  return resp;
}

async function safeParseJson(resp) {
  const text = await resp.text();
  if (!text) return {};
  try {
    return JSON.parse(text);
  } catch {
    const looksLikeHtml = /^\s*(?:<!doctype|<html)/i.test(text);
    if (looksLikeHtml || resp.status === 502 || resp.status === 503 || resp.status === 504) {
      return {
        detail: `The server is temporarily unavailable or restarting (HTTP ${resp.status}). Please wait a moment and try again.`,
      };
    }
    return { detail: text.slice(0, 200) || `Server error (${resp.status})` };
  }
}

function pulseGoogleButton() {
  const slot = document.getElementById("googleButtonSlot");
  if (!slot) return;
  slot.classList.remove("highlight-pulse");
  void slot.offsetWidth;
  slot.classList.add("highlight-pulse");
  setTimeout(() => slot.classList.remove("highlight-pulse"), 1900);
}

document.getElementById("authForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  authError.classList.add("hidden");
  authError.classList.remove("is-info");
  const email = document.getElementById("authEmail").value.trim();
  const password = document.getElementById("authPassword").value;
  const full_name = document.getElementById("authName").value.trim();

  const endpoint = authMode === "register" ? "/api/v1/auth/register" : "/api/v1/auth/login";
  const payload = authMode === "register" ? { email, password, full_name } : { email, password };

  authSubmitBtn.disabled = true;
  const flow = authMode === "register" ? "register" : "login";
  const transition = showSigningInView(flow);
  try {
    const resp = await fetch(apiUrl(endpoint), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await safeParseJson(resp);
    if (!resp.ok) {
      const msg = Array.isArray(data.detail)
        ? data.detail.map((d) => d.msg || JSON.stringify(d)).join("; ")
        : data.detail || "Authentication failed";
      const err = new Error(msg);
      err.status = resp.status;
      throw err;
    }
    await completeSigningInAndEnterWorkspace(data, transition);
  } catch (err) {
    showView("auth");
    if (flow === "login" && err.status === 401 && authConfig.google_enabled) {
      authError.textContent =
        "Couldn't sign in with those credentials. Check your email and password — or if you joined with Google, click Continue with Google above.";
      authError.classList.add("is-info");
      pulseGoogleButton();
    } else {
      authError.textContent = err.message;
      authError.classList.remove("is-info");
    }
    authError.classList.remove("hidden");
  } finally {
    authSubmitBtn.disabled = false;
  }
});

function resetWorkspaceState() {
  documentsCache = [];
  selectedDocIds.clear();
  pendingUploadFiles = [];
  sessionConversation = [];
  lastCompletedTurn = null;
  latestRawAnswer = "";
  selectedMode = "hybrid_rerank";
  syncWorkspaceModeCards("hybrid_rerank");
  updateDocScopeHint();
  const docList = document.getElementById("docList");
  if (docList) docList.innerHTML = `<div class="empty-state">Loading documents...</div>`;
  const histList = document.getElementById("historyList");
  if (histList) histList.innerHTML = `<div class="empty-state">Your past questions will appear here.</div>`;
  const ingestStatus = document.getElementById("ingestStatus");
  if (ingestStatus) {
    ingestStatus.textContent = "";
    ingestStatus.className = "status-msg hidden";
  }
  const progressWrap = document.getElementById("ingestProgressWrap");
  if (progressWrap) progressWrap.classList.add("hidden");
  const dropLabel = document.getElementById("dropFileLabel");
  if (dropLabel) {
    dropLabel.textContent = "";
    dropLabel.classList.add("hidden");
  }
  const fileInput = document.getElementById("fileInput");
  if (fileInput) fileInput.value = "";
  const queryInput = document.getElementById("queryInput");
  if (queryInput) queryInput.value = "";
  const pageInput = document.getElementById("pageFilterInput");
  if (pageInput) pageInput.value = "";
  const qaThread = document.getElementById("qaThread");
  if (qaThread) {
    qaThread.innerHTML = "";
    qaThread.classList.add("hidden");
  }
  const newChatBtn = document.getElementById("newChatBtn");
  if (newChatBtn) newChatBtn.classList.add("hidden");
  const chipsRow = document.getElementById("starterChipsRow");
  if (chipsRow) {
    chipsRow.innerHTML = "";
    chipsRow.classList.add("hidden");
  }
  const answerCard = document.getElementById("answerCard");
  if (answerCard) answerCard.classList.add("hidden");
  const answerBody = document.getElementById("answerBody");
  if (answerBody) answerBody.textContent = "";
  const citesPanel = document.getElementById("citationsPanel");
  if (citesPanel) citesPanel.classList.add("hidden");
  const citesList = document.getElementById("citationsList");
  if (citesList) citesList.innerHTML = "";
  const abstentionBadge = document.getElementById("abstentionBadge");
  if (abstentionBadge) abstentionBadge.classList.add("hidden");
  const timingInline = document.getElementById("stageTimingInline");
  if (timingInline) timingInline.textContent = "";
  const kpiGrid = document.getElementById("kpiGrid");
  if (kpiGrid) kpiGrid.innerHTML = "";
  const tracesWrap = document.getElementById("tracesContainer");
  if (tracesWrap) tracesWrap.innerHTML = "";

  // Reset active sub-tab back to Q&A workspace & close account dropdown
  closeAccountDropdown();
  historyCountCache = 0;
  selectedAvatarImage = "";
  switchWorkspaceTab("qa");
}

function logout() {
  localStorage.removeItem(TOKEN_KEY);
  localStorage.removeItem(LEGACY_TOKEN_KEY);
  currentUser = null;
  resetWorkspaceState();
  showView("landing");
}

async function handleGoogleCredentialResponse(response) {
  if (!response || !response.credential) return;
  authError.classList.add("hidden");
  const transition = showSigningInView("google");
  try {
    const resp = await fetch(apiUrl("/api/v1/auth/google"), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ id_token: response.credential }),
    });
    const data = await safeParseJson(resp);
    if (!resp.ok) throw new Error(data.detail || "Google Sign-In failed.");
    await completeSigningInAndEnterWorkspace(data, transition);
  } catch (err) {
    showView("auth");
    authError.textContent = err.message;
    authError.classList.remove("hidden");
  }
}

function renderGoogleButton() {
  const slot = document.getElementById("googleButtonSlot");
  if (!slot || !window.google?.accounts?.id || !authConfig.google_client_id) return;
  if (!googleInitialized) {
    window.google.accounts.id.initialize({
      client_id: authConfig.google_client_id,
      callback: handleGoogleCredentialResponse,
    });
    googleInitialized = true;
  }
  const isDark = document.documentElement.getAttribute("data-theme") === "dark";
  slot.innerHTML = "";
  window.google.accounts.id.renderButton(slot, {
    theme: isDark ? "filled_black" : "outline",
    size: "large",
    text: "continue_with",
    shape: "pill",
    width: 320,
  });
}

function loadGoogleScriptIfEnabled() {
  if (!authConfig.google_enabled || !authConfig.google_client_id) return;
  if (window.google?.accounts?.id) {
    renderGoogleButton();
    return;
  }
  if (googleScriptRequested) return;
  googleScriptRequested = true;
  const s = document.createElement("script");
  s.src = "https://accounts.google.com/gsi/client";
  s.async = true;
  s.defer = true;
  s.onload = () => renderGoogleButton();
  document.head.appendChild(s);
}

async function loadAuthConfig() {
  try {
    const resp = await fetch(apiUrl("/api/v1/auth/config"));
    if (resp.ok) {
      authConfig = await resp.json();
    }
  } catch {
    authConfig = { google_enabled: false, google_client_id: null, password_signup_enabled: true };
  }
  setAuthMode(authMode);
  loadGoogleScriptIfEnabled();
}

async function initApp() {
  loadLandingBenchmarks();
  loadAuthConfig();
  const token = getToken();
  if (!token) {
    showView("landing");
    return;
  }
  try {
    const resp = await fetch(apiUrl("/api/v1/auth/me"), { headers: authHeaders() });
    if (!resp.ok) throw new Error("Invalid session");
    currentUser = await resp.json();
    enterWorkspace();
  } catch {
    localStorage.removeItem(TOKEN_KEY);
    showView("landing");
  }
}

function enterWorkspace() {
  resetWorkspaceState();
  syncUserIdentityUI();
  showView("workspace");
  loadDocuments();
  loadHistory();
  checkHealth();
}

async function checkHealth() {
  const badge = document.getElementById("healthBadge");
  const label = document.getElementById("healthLabelText");
  try {
    const resp = await fetch(apiUrl("/health"));
    const data = await resp.json();
    const ok = data.status === "ok";
    if (badge) badge.className = ok ? "status-dot ok" : "status-dot";
    if (label) label.textContent = ok ? "Connected & Healthy" : "Degraded";
  } catch {
    if (badge) badge.className = "status-dot";
    if (label) label.textContent = "Disconnected";
  }
}

// Public Benchmarks (Landing Page)
async function loadLandingBenchmarks() {
  const wrap = document.getElementById("landingBenchmarkWrap");
  try {
    const resp = await fetch(apiUrl("/api/v1/benchmarks"));
    if (!resp.ok) throw new Error("Benchmark HTTP error");
    const data = await resp.json();
    if (wrap) renderBenchmarkTable(wrap, data.latest_benchmark || FALLBACK_BENCHMARK);
  } catch {
    if (wrap) renderBenchmarkTable(wrap, FALLBACK_BENCHMARK);
  }
}

function formatDurationHuman(ms) {
  const num = Number(ms || 0);
  if (!Number.isFinite(num) || num <= 0) return "0 ms";
  if (num < 1000) return `${Math.round(num)} ms`;
  return `${(num / 1000).toFixed(1)} s`;
}

function friendlyModeLabel(mode) {
  return MODE_LABELS[mode] || mode || "Search";
}

function renderBenchmarkChart(container, bm) {
  if (!container) return;
  if (!bm || !bm.modes || !bm.modes.length) {
    container.innerHTML = `<div class="empty-state">No benchmark data available yet.</div>`;
    return;
  }
  const toPct = (v) => Math.max(0, Math.min(100, Number(v || 0) * 100));
  container.innerHTML = bm.modes
    .map((m) => {
      const isRec = m.mode === "hybrid_rerank";
      const faith = toPct(m.faithfulness);
      const cite = toPct(m.citation_accuracy);
      const recall = toPct(m.recall_at_5);
      return `
      <div class="bench-chart-group${isRec ? " is-recommended" : ""}">
        <div class="bench-chart-head">
          <div class="bench-chart-name">
            <strong class="${isRec ? "text-orange" : ""}">${escapeHtml(friendlyModeLabel(m.mode))}</strong>
            ${isRec ? '<span class="ws-mode-pill">Recommended</span>' : ""}
          </div>
          <span class="mode-sub-tag">${escapeHtml(m.mode)}</span>
        </div>
        <div class="chart-bars">
          <div class="chart-bar-row">
            <span class="chart-bar-lbl">Answer Accuracy</span>
            <div class="chart-bar-track"><div class="chart-bar-fill primary" style="width:${faith.toFixed(1)}%"></div></div>
            <span class="chart-bar-val">${faith.toFixed(1)}%</span>
          </div>
          <div class="chart-bar-row">
            <span class="chart-bar-lbl">Citation Proof</span>
            <div class="chart-bar-track"><div class="chart-bar-fill secondary" style="width:${cite.toFixed(1)}%"></div></div>
            <span class="chart-bar-val">${cite.toFixed(1)}%</span>
          </div>
          <div class="chart-bar-row">
            <span class="chart-bar-lbl">Right Page Found</span>
            <div class="chart-bar-track"><div class="chart-bar-fill neutral" style="width:${recall.toFixed(1)}%"></div></div>
            <span class="chart-bar-val">${recall.toFixed(1)}%</span>
          </div>
        </div>
      </div>`;
    })
    .join("");
}

function renderLatencyChart(container, traces) {
  if (!container) return;
  if (!traces || !traces.length) {
    container.innerHTML = `<div class="empty-state">Ask a question in your Workspace to see your speed chart here.</div>`;
    return;
  }
  const recent = traces.slice(0, 7);
  const maxMs = Math.max(100, ...recent.map((t) => Number(t.total_ms || 0)));
  container.innerHTML = `
    <div class="latency-chart-list">
      ${recent
        .map((t, idx) => {
          const totalMs = Number(t.total_ms || 0);
          const widthPct = Math.max(6, Math.min(100, (totalMs / maxMs) * 100));
          const modeCls = t.abstained ? "abstained" : t.mode === "hybrid_rerank" ? "primary" : "secondary";
          const statusText = t.abstained ? "Refused to guess" : friendlyModeLabel(t.mode);
          return `
        <div class="latency-row">
          <div class="latency-meta">
            <span class="latency-q">#${recent.length - idx} &bull; ${escapeHtml(statusText)}</span>
            <strong class="latency-val">${formatDurationHuman(totalMs)}</strong>
          </div>
          <div class="chart-bar-track">
            <div class="chart-bar-fill ${modeCls}" style="width:${widthPct.toFixed(1)}%"></div>
          </div>
        </div>`;
        })
        .join("")}
    </div>`;
}

function renderBenchmarkTable(container, bm) {
  if (!container) return;
  if (!bm || !bm.modes || !bm.modes.length) {
    container.innerHTML = `<div class="skeleton-line">Run evals/run_eval.py to generate benchmark metrics.</div>`;
    return;
  }
  const fmtPct = (v) => `${(Number(v) * 100).toFixed(1)}%`;
  container.innerHTML = `
    <table class="data-table">
      <thead>
        <tr>
          <th>Search Mode</th>
          <th>Right Page Found</th>
          <th>First-Hit Score</th>
          <th>Answer Accuracy</th>
          <th>Citation Proof</th>
          <th>Refuses Bad Guesses</th>
          <th>Typical Speed</th>
        </tr>
      </thead>
      <tbody>
        ${bm.modes
          .map(
            (m) => `
          <tr>
            <td>
              <strong class="${m.mode === "hybrid_rerank" ? "text-orange" : ""}">${escapeHtml(friendlyModeLabel(m.mode))}</strong>
              <div class="mode-sub-tag">${escapeHtml(m.mode)}</div>
            </td>
            <td>${fmtPct(m.recall_at_5)}</td>
            <td>${Number(m.mrr).toFixed(2)} / 1.00</td>
            <td><strong>${fmtPct(m.faithfulness)}</strong></td>
            <td>${fmtPct(m.citation_accuracy)}</td>
            <td>${fmtPct(m.abstention_accuracy)}</td>
            <td>${formatDurationHuman(m.p95_latency_ms)}</td>
          </tr>`
          )
          .join("")}
      </tbody>
    </table>
  `;
}

// Documents Management
document.getElementById("refreshDocsBtn").addEventListener("click", loadDocuments);

const clearDocSelectionBtn = document.getElementById("clearDocSelectionBtn");
if (clearDocSelectionBtn) {
  clearDocSelectionBtn.addEventListener("click", () => {
    selectedDocIds.clear();
    renderDocumentList();
    updateDocScopeHint();
  });
}

function updateDocScopeHint() {
  const hintEl = document.getElementById("docScopeHint");
  const clearBtn = document.getElementById("clearDocSelectionBtn");
  const chipsWrap = document.getElementById("activeScopeChips");
  const count = selectedDocIds.size;

  if (hintEl) {
    if (count === 0) {
      hintEl.textContent = "Check documents to search only those";
    } else if (count === 1) {
      hintEl.textContent = "Searching 1 selected document";
    } else {
      hintEl.textContent = `Searching ${count} selected documents`;
    }
  }
  if (clearBtn) {
    clearBtn.classList.toggle("hidden", count === 0);
  }
  if (chipsWrap) {
    if (count === 0) {
      chipsWrap.innerHTML = `<span class="scope-pill muted-pill">Scope: All Uploaded Documents</span>`;
    } else {
      chipsWrap.innerHTML = Array.from(selectedDocIds)
        .map((id) => {
          const doc = documentsCache.find((d) => String(d.document_id || d.doc_id) === id);
          const label = doc ? doc.filename : "Selected doc";
          return `<span class="scope-pill">${escapeHtml(label)}<button type="button" class="scope-chip-remove" data-remove-id="${escapeHtml(id)}" title="Unselect">&times;</button></span>`;
        })
        .join("");
      chipsWrap.querySelectorAll(".scope-chip-remove").forEach((btn) => {
        btn.addEventListener("click", () => {
          selectedDocIds.delete(btn.dataset.removeId);
          renderDocumentList();
          updateDocScopeHint();
        });
      });
    }
  }
}

async function loadDocuments() {
  const resp = await apiFetch("/api/v1/documents?include_shared=false");
  if (!resp.ok) return;
  const data = await safeParseJson(resp);
  documentsCache = Array.isArray(data) ? data : data.documents || [];
  const validIds = new Set(documentsCache.map((d) => String(d.document_id || d.doc_id)));
  selectedDocIds.forEach((id) => {
    if (!validIds.has(id)) selectedDocIds.delete(id);
  });
  renderDocumentList();
  updateDocScopeHint();
  renderStarterChips();
}

function renderStarterChips() {
  const row = document.getElementById("starterChipsRow");
  if (!row) return;
  const answerVisible = !document.getElementById("answerCard")?.classList.contains("hidden");
  if (!documentsCache.length || sessionConversation.length > 0 || answerVisible) {
    row.innerHTML = "";
    row.classList.add("hidden");
    return;
  }
  const hasSample = documentsCache.some((d) =>
    String(d.filename || "").includes("Sample_Travel_Policy")
  );
  const prompts = hasSample
    ? [
        "What is the lunch limit and Form W-9 rule?",
        "What is the nightly hotel cap?",
        "Can I expense a surfboard or vacation?",
      ]
    : [
        "Summarize the key points from my documents",
        "List important rules, dates, or numbers",
        "What details are NOT covered in these files?",
      ];
  row.innerHTML = prompts
    .map((p) => `<button type="button" class="starter-chip">${escapeHtml(p)}</button>`)
    .join("");
  row.classList.remove("hidden");
  row.querySelectorAll(".starter-chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      document.getElementById("queryInput").value = chip.textContent;
      document.getElementById("queryForm").requestSubmit();
    });
  });
}

function renderDocumentList() {
  const list = document.getElementById("docList");
  if (!documentsCache.length) {
    list.innerHTML = `
      <div class="sample-onboard-wrap">
        <div class="empty-state">No documents yet. Upload a PDF/Markdown above or try our built-in sample guide.</div>
        <button type="button" id="loadSampleDocBtn" class="btn btn-outline btn-sm full-width">Try with Sample Travel Policy</button>
      </div>`;
    const sampleBtn = document.getElementById("loadSampleDocBtn");
    if (sampleBtn) {
      sampleBtn.addEventListener("click", async () => {
        const statusEl = document.getElementById("ingestStatus");
        sampleBtn.disabled = true;
        sampleBtn.textContent = "Loading sample...";
        try {
          const resp = await apiFetch("/api/v1/documents/sample", { method: "POST" });
          const data = await safeParseJson(resp);
          if (!resp.ok) throw new Error(data.detail || "Could not load sample document.");
          if (statusEl) {
            statusEl.className = "status-msg ok";
            statusEl.textContent = "Sample policy loaded — click a starter question!";
          }
          await loadDocuments();
        } catch (err) {
          if (statusEl) {
            statusEl.className = "status-msg err";
            statusEl.textContent = err.message;
          }
          sampleBtn.disabled = false;
          sampleBtn.textContent = "Try with Sample Travel Policy";
        }
      });
    }
    return;
  }
  list.innerHTML = documentsCache
    .map((d) => {
      const docId = String(d.document_id || d.doc_id);
      const isChecked = selectedDocIds.has(docId);
      return `
    <div class="doc-item ${isChecked ? "selected" : ""}">
      <label class="doc-check-label">
        <input type="checkbox" class="doc-check" data-id="${docId}" ${isChecked ? "checked" : ""} />
        <div class="doc-meta">
          <div class="doc-name" title="${escapeHtml(d.filename)}">${escapeHtml(d.filename)}</div>
          <div class="doc-sub">${d.chunk_count} chunks &bull; ${d.page_count || 1} pages</div>
        </div>
      </label>
      ${
        !d.is_shared
          ? `<button type="button" class="doc-del" data-id="${docId}" title="Delete document">&times;</button>`
          : ""
      }
    </div>`;
    })
    .join("");

  list.querySelectorAll(".doc-check").forEach((chk) => {
    chk.addEventListener("change", () => {
      const id = chk.dataset.id;
      if (chk.checked) selectedDocIds.add(id);
      else selectedDocIds.delete(id);
      renderDocumentList();
      updateDocScopeHint();
    });
  });

  list.querySelectorAll(".doc-del").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const id = btn.dataset.id;
      const docObj = documentsCache.find((d) => String(d.document_id || d.doc_id) === id);
      const docName = docObj?.filename || "document";
      const row = btn.closest(".doc-item");
      const subEl = row?.querySelector(".doc-sub");
      const wrap = document.getElementById("docDeleteProgressWrap");
      const fill = document.getElementById("docDeleteProgressFill");
      const textEl = document.getElementById("docDeleteProgressText");

      btn.disabled = true;
      if (row) row.classList.add("deleting");
      if (subEl) subEl.textContent = "Removing vectors & chunks...";
      if (wrap) wrap.classList.remove("hidden");
      if (fill) fill.style.width = "30%";
      if (textEl) textEl.textContent = `Deleting ${docName}...`;

      let timer = setInterval(() => {
        if (fill) {
          const cur = parseFloat(fill.style.width) || 30;
          if (cur < 85) fill.style.width = `${cur + 12}%`;
        }
      }, 280);

      try {
        selectedDocIds.delete(id);
        const resp = await apiFetch(`/api/v1/documents/${id}`, { method: "DELETE" });
        if (!resp.ok) {
          const err = await safeParseJson(resp);
          throw new Error(err.detail || "Could not delete document.");
        }
        if (fill) fill.style.width = "100%";
        if (textEl) textEl.textContent = `Removed ${docName}.`;
        await loadDocuments();
        setTimeout(() => {
          if (wrap) wrap.classList.add("hidden");
          if (fill) fill.style.width = "0%";
        }, 700);
      } catch (err) {
        if (row) row.classList.remove("deleting");
        btn.disabled = false;
        if (textEl) textEl.textContent = `Error: ${err.message}`;
        setTimeout(() => {
          if (wrap) wrap.classList.add("hidden");
        }, 2500);
      } finally {
        clearInterval(timer);
      }
    });
  });
}

// Drag-and-Drop & Multi-File Async Upload
const dropZoneEl = document.getElementById("dropZone");
const fileInputEl = document.getElementById("fileInput");
const dropFileLabelEl = document.getElementById("dropFileLabel");

function setPendingFiles(fileList) {
  pendingUploadFiles = Array.from(fileList || []);
  if (!dropFileLabelEl) return;
  if (!pendingUploadFiles.length) {
    dropFileLabelEl.textContent = "";
    dropFileLabelEl.classList.add("hidden");
    return;
  }
  dropFileLabelEl.textContent =
    pendingUploadFiles.length === 1
      ? `Selected: ${pendingUploadFiles[0].name}`
      : `${pendingUploadFiles.length} files queued: ${pendingUploadFiles.map((f) => f.name).join(", ")}`;
  dropFileLabelEl.classList.remove("hidden");
}

if (dropZoneEl && fileInputEl) {
  dropZoneEl.addEventListener("click", () => fileInputEl.click());
  dropZoneEl.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      fileInputEl.click();
    }
  });
  fileInputEl.addEventListener("change", () => setPendingFiles(fileInputEl.files));

  ["dragenter", "dragover"].forEach((evtName) => {
    dropZoneEl.addEventListener(evtName, (e) => {
      e.preventDefault();
      dropZoneEl.classList.add("dragover");
    });
  });
  ["dragleave", "drop"].forEach((evtName) => {
    dropZoneEl.addEventListener(evtName, (e) => {
      e.preventDefault();
      dropZoneEl.classList.remove("dragover");
    });
  });
  dropZoneEl.addEventListener("drop", (e) => {
    if (e.dataTransfer?.files?.length) {
      setPendingFiles(e.dataTransfer.files);
    }
  });
}

async function pollIngestJob(jobId, onProgress) {
  for (let i = 0; i < 450; i += 1) {
    const resp = await apiFetch(`/api/v1/ingest/jobs/${encodeURIComponent(jobId)}`);
    const job = await safeParseJson(resp);
    if (!resp.ok) throw new Error(job.detail || "Lost track of indexing progress.");
    if (onProgress) onProgress(job);
    if (job.status === "done") return job.result || {};
    if (job.status === "failed") throw new Error(job.error || job.message || "Indexing failed.");
    await new Promise((r) => setTimeout(r, 750));
  }
  throw new Error("Indexing timed out. Please refresh documents in a moment.");
}

document.getElementById("ingestForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const statusEl = document.getElementById("ingestStatus");
  const uploadBtn = document.getElementById("uploadBtn");
  const progressWrap = document.getElementById("ingestProgressWrap");
  const progressFill = document.getElementById("ingestProgressFill");
  const progressText = document.getElementById("ingestProgressText");
  const files = pendingUploadFiles.length ? pendingUploadFiles : Array.from(fileInputEl?.files || []);

  if (!files.length) {
    if (statusEl) {
      statusEl.className = "status-msg err";
      statusEl.textContent = "Please drop or choose at least one PDF, MD, or TXT file.";
    }
    return;
  }

  uploadBtn.disabled = true;
  uploadBtn.textContent = "Indexing...";
  statusEl.className = "status-msg hidden";
  if (progressWrap) progressWrap.classList.remove("hidden");
  if (progressFill) progressFill.style.width = "8%";

  const completedSummaries = [];
  try {
    for (let idx = 0; idx < files.length; idx += 1) {
      const f = files[idx];
      const prefix = files.length > 1 ? `[${idx + 1}/${files.length}] ` : "";
      if (progressText) progressText.textContent = `${prefix}Uploading ${f.name}...`;
      const formData = new FormData();
      formData.append("file", f);

      const qResp = await apiFetch("/api/v1/ingest/async", { method: "POST", body: formData });
      const qData = await safeParseJson(qResp);
      if (!qResp.ok) throw new Error(qData.detail || `Failed to upload ${f.name}`);

      const res = await pollIngestJob(qData.job_id, (job) => {
        if (progressFill) progressFill.style.width = `${Math.max(10, job.progress_pct || 10)}%`;
        if (progressText) progressText.textContent = `${prefix}${job.message || "Indexing..."}`;
      });
      const count = res.chunk_count ?? 0;
      const stateLabel = res.deduplicated ? "already indexed" : `${Math.round(res.ingest_ms || 0)} ms`;
      completedSummaries.push(`${res.filename || f.name}: ${count} chunks (${stateLabel})`);
    }
    statusEl.className = "status-msg ok";
    statusEl.textContent = completedSummaries.join(" • ");
    setPendingFiles([]);
    if (fileInputEl) fileInputEl.value = "";
    await loadDocuments();
  } catch (err) {
    statusEl.className = "status-msg err";
    statusEl.textContent = err.message;
  } finally {
    uploadBtn.disabled = false;
    uploadBtn.textContent = "Upload & Index";
    if (progressWrap) progressWrap.classList.add("hidden");
  }
});

// History
document.getElementById("clearHistoryBtn").addEventListener("click", async () => {
  await apiFetch("/api/v1/history", { method: "DELETE" });
  loadHistory();
});

async function loadHistory() {
  const resp = await apiFetch("/api/v1/history?limit=15");
  if (!resp.ok) return;
  const data = await safeParseJson(resp);
  const list = document.getElementById("historyList");
  const items = Array.isArray(data) ? data : data.items || [];
  historyCountCache = typeof data.total === "number" ? data.total : items.length;
  if (!items.length) {
    list.innerHTML = `<div class="empty-state">No query history yet.</div>`;
    return;
  }
  list.innerHTML = items
    .map((item, idx) => {
      const qText = item.query || item.question || "";
      const totalMs = item.telemetry?.total_ms ?? item.total_ms ?? 0;
      return `
    <div class="history-item" data-idx="${idx}">
      <div class="history-q">${escapeHtml(qText)}</div>
      <div class="history-meta">
        <span>${escapeHtml(item.mode)}</span>
        <span>${item.abstained ? "Abstained" : `${(item.citations || []).length} cites`} &bull; ${Math.round(totalMs)} ms</span>
      </div>
    </div>`;
    })
    .join("");

  list.querySelectorAll(".history-item").forEach((el) => {
    el.addEventListener("click", () => {
      const item = items[Number(el.dataset.idx)];
      list.querySelectorAll(".history-item").forEach((node) => node.classList.remove("active"));
      el.classList.add("active");
      const thread = document.getElementById("qaThread");
      if (thread) {
        thread.innerHTML = "";
        thread.classList.add("hidden");
      }
      lastCompletedTurn = null;
      renderQueryResult({
        query: item.query || item.question || "",
        mode: item.mode,
        abstained: item.abstained,
        answer: item.answer,
        citations: item.citations || [],
        telemetry: item.telemetry || { total_ms: item.total_ms },
      });
      document.getElementById("queryInput").value = item.query || item.question || "";
    });
  });
}

// Sync 3rd-section Retrieval Modes Guide cards <-> Active Mode Chip
function syncWorkspaceModeCards(mode) {
  selectedMode = mode || "hybrid_rerank";
  document.querySelectorAll(".ws-mode-card").forEach((card) => {
    card.classList.toggle("active", card.dataset.wsmode === selectedMode);
  });
  const chip = document.getElementById("activeModeChip");
  if (chip) {
    chip.textContent = `Mode: ${MODE_LABELS[selectedMode] || selectedMode}`;
  }
}

document.querySelectorAll(".ws-mode-card").forEach((card) => {
  card.addEventListener("click", () => {
    const mode = card.dataset.wsmode;
    if (mode) {
      syncWorkspaceModeCards(mode);
    }
  });
});

async function copyTextToClipboard(text, btnEl) {
  const val = String(text || "").trim();
  if (!val) return;
  try {
    await navigator.clipboard.writeText(val);
  } catch {
    const ta = document.createElement("textarea");
    ta.value = val;
    ta.style.position = "fixed";
    ta.style.opacity = "0";
    document.body.appendChild(ta);
    ta.select();
    document.execCommand("copy");
    ta.remove();
  }
  if (btnEl) {
    const orig = btnEl.textContent;
    btnEl.textContent = "Copied!";
    setTimeout(() => {
      btnEl.textContent = orig;
    }, 1500);
  }
}

function appendTurnToThread(turn) {
  const thread = document.getElementById("qaThread");
  if (!thread || !turn) return;
  const card = document.createElement("div");
  card.className = "qa-turn-card";

  const qHead = document.createElement("div");
  qHead.className = "qa-turn-q";
  const qSpan = document.createElement("span");
  qSpan.textContent = turn.query;
  const copyBtn = document.createElement("button");
  copyBtn.type = "button";
  copyBtn.className = "btn btn-ghost btn-sm";
  copyBtn.textContent = "Copy";
  copyBtn.addEventListener("click", () => copyTextToClipboard(turn.answer, copyBtn));
  qHead.appendChild(qSpan);
  qHead.appendChild(copyBtn);

  const body = document.createElement("div");
  body.className = "answer-body";
  body.innerHTML = formatAnswerWithClickableCitations(turn.answer, turn.citations || []);

  card.appendChild(qHead);
  card.appendChild(body);
  thread.appendChild(card);
  thread.classList.remove("hidden");
}

const copyAnswerBtn = document.getElementById("copyAnswerBtn");
if (copyAnswerBtn) {
  copyAnswerBtn.addEventListener("click", () => copyTextToClipboard(latestRawAnswer, copyAnswerBtn));
}

const newChatBtn = document.getElementById("newChatBtn");
if (newChatBtn) {
  newChatBtn.addEventListener("click", () => {
    sessionConversation = [];
    lastCompletedTurn = null;
    latestRawAnswer = "";
    const thread = document.getElementById("qaThread");
    if (thread) {
      thread.innerHTML = "";
      thread.classList.add("hidden");
    }
    const card = document.getElementById("answerCard");
    if (card) card.classList.add("hidden");
    const qLabel = document.getElementById("currentQuestionLabel");
    if (qLabel) {
      qLabel.textContent = "";
      qLabel.classList.add("hidden");
    }
    newChatBtn.classList.add("hidden");
    renderStarterChips();
  });
}

// Streaming Q&A (with Multi-Turn Context)
document.getElementById("queryForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const queryInput = document.getElementById("queryInput");
  const query = queryInput.value.trim();
  if (!query) return;

  // Show only the active query/answer in the center pane; previous turns live in Query History
  const thread = document.getElementById("qaThread");
  if (thread) {
    thread.innerHTML = "";
    thread.classList.add("hidden");
  }
  document.querySelectorAll("#historyList .history-item.active").forEach((el) => {
    el.classList.remove("active");
  });
  lastCompletedTurn = null;

  const mode = selectedMode;
  const checkedIds = Array.from(selectedDocIds);
  const pageVal = document.getElementById("pageFilterInput").value;
  const page = pageVal ? Number(pageVal) : null;

  const askBtn = document.getElementById("askBtn");
  const answerCard = document.getElementById("answerCard");
  const answerBody = document.getElementById("answerBody");
  const citationsPanel = document.getElementById("citationsPanel");
  const citationsList = document.getElementById("citationsList");
  const abstentionBadge = document.getElementById("abstentionBadge");
  const timingInline = document.getElementById("stageTimingInline");
  const qLabel = document.getElementById("currentQuestionLabel");

  askBtn.disabled = true;
  askBtn.textContent = "Retrieving...";
  answerCard.classList.remove("hidden");
  renderStarterChips();
  document.getElementById("answerModeBadge").textContent = MODE_LABELS[mode] || mode;
  abstentionBadge.classList.add("hidden");
  citationsPanel.classList.add("hidden");
  citationsList.innerHTML = "";
  timingInline.textContent = "";
  if (qLabel) {
    qLabel.textContent = query;
    qLabel.classList.remove("hidden");
  }
  answerBody.classList.add("streaming");
  answerBody.textContent = "";
  latestRawAnswer = "";

  let rawAnswer = "";
  let citations = [];
  let wasAbstained = false;

  try {
    const filters =
      checkedIds.length > 0 || page
        ? { doc_ids: checkedIds.length > 0 ? checkedIds : null, page }
        : null;
    const resp = await apiFetch("/api/v1/query/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        query,
        mode,
        top_k: 5,
        filters,
        include_shared_corpus: false,
        conversation_history: sessionConversation.slice(-6),
      }),
    });
    if (!resp.ok) {
      const errData = await safeParseJson(resp);
      throw new Error(
        Array.isArray(errData.detail)
          ? errData.detail.map((d) => d.msg || JSON.stringify(d)).join("; ")
          : errData.detail || "Query failed"
      );
    }

    queryInput.value = "";
    const reader = resp.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buffer = "";

    const processSseBlock = (block) => {
      const lines = block.split("\n");
      let eventName = "message";
      let dataStr = "";
      for (const line of lines) {
        if (line.startsWith("event:")) eventName = line.slice(6).trim();
        else if (line.startsWith("data:")) dataStr += line.slice(5).trim();
      }
      if (!dataStr) return;
      const payload = JSON.parse(dataStr);

      if (eventName === "token") {
        const delta = payload.delta ?? payload.text ?? "";
        rawAnswer += delta;
        latestRawAnswer = rawAnswer;
        answerBody.textContent = rawAnswer;
      } else if (eventName === "error") {
        throw new Error(payload.detail || "Stream error occurred.");
      } else if (eventName === "citations") {
        citations = payload.citations || [];
        wasAbstained = Boolean(payload.abstained);
        renderCitations(citations);
        if (wasAbstained) {
          abstentionBadge.textContent = `Abstained: ${payload.abstention_reason || "insufficient evidence"}`;
          abstentionBadge.className = "badge abstain";
          abstentionBadge.classList.remove("hidden");
        }
        answerBody.classList.remove("streaming");
        answerBody.innerHTML = formatAnswerWithClickableCitations(rawAnswer, citations);
        attachCitationHandlers();
      } else if (eventName === "telemetry") {
        timingInline.textContent = `total ${Math.round(payload.total_ms || 0)} ms | retrieve ${Math.round(payload.retrieve_ms || 0)} ms | rerank ${Math.round(payload.rerank_ms || 0)} ms`;
      }
    };

    while (true) {
      const { value, done } = await reader.read();
      if (done) {
        if (buffer.trim()) processSseBlock(buffer);
        break;
      }
      buffer += decoder.decode(value, { stream: true }).replace(/\r\n/g, "\n");
      const parts = buffer.split("\n\n");
      buffer = parts.pop() || "";
      for (const block of parts) {
        if (block.trim()) processSseBlock(block);
      }
    }

    if (rawAnswer.trim()) {
      latestRawAnswer = rawAnswer;
      sessionConversation.push({ role: "user", content: query });
      sessionConversation.push({ role: "assistant", content: rawAnswer.slice(0, 1000) });
      if (sessionConversation.length > 8) {
        sessionConversation = sessionConversation.slice(-8);
      }
      lastCompletedTurn = { query, answer: rawAnswer, citations };
      document.getElementById("newChatBtn")?.classList.remove("hidden");
    } else {
      answerBody.classList.remove("streaming");
      answerBody.textContent = "No answer was returned. Please try asking again.";
    }
    loadHistory();
  } catch (err) {
    answerBody.classList.remove("streaming");
    answerBody.textContent = `Error: ${err.message}`;
  } finally {
    askBtn.disabled = false;
    askBtn.textContent = "Ask & Stream";
    renderStarterChips();
  }
});

function renderQueryResult({ query = "", mode, abstained, answer, citations, telemetry }) {
  const answerCard = document.getElementById("answerCard");
  const answerBody = document.getElementById("answerBody");
  const abstentionBadge = document.getElementById("abstentionBadge");
  const timingInline = document.getElementById("stageTimingInline");
  const qLabel = document.getElementById("currentQuestionLabel");

  latestRawAnswer = answer || "";
  answerCard.classList.remove("hidden");
  if (qLabel) {
    qLabel.textContent = query;
    qLabel.classList.toggle("hidden", !query);
  }
  document.getElementById("answerModeBadge").textContent = MODE_LABELS[mode] || mode;
  abstentionBadge.classList.toggle("hidden", !abstained);
  if (abstained) {
    abstentionBadge.textContent = "Abstained";
    abstentionBadge.className = "badge abstain";
  }
  timingInline.textContent = telemetry?.total_ms ? `total ${Math.round(telemetry.total_ms)} ms` : "";
  renderCitations(citations);
  answerBody.classList.remove("streaming");
  answerBody.innerHTML = formatAnswerWithClickableCitations(answer || "", citations);
  attachCitationHandlers();
  renderStarterChips();
}

function formatAnswerWithClickableCitations(text, citations) {
  let html = escapeHtml(text);
  // Normalize numeric LLM refs like 【1†p.2】 into clickable evidence pills
  html = html.replace(/【(\d+)†p\.?(\d+)】/g, (_, refNum, pageStr) => {
    const pageNum = Number(pageStr);
    const rIdx = Number(refNum) - 1;
    const matched =
      (rIdx >= 0 && rIdx < citations.length ? citations[rIdx] : null) ||
      citations.find((c) => c.page === pageNum);
    const idx = matched ? citations.indexOf(matched) : -1;
    const label = matched ? `${escapeHtml(matched.doc_name)}, p.${pageNum}` : `p.${pageNum}`;
    const targetAttr = idx >= 0 ? `data-cite-idx="${idx}"` : "";
    return `<button type="button" class="inline-cite" ${targetAttr}>[${label}]</button>`;
  });
  // Standard [doc_name, p.N] inline citations
  html = html.replace(/[\[【]([^,\]】]+),\s*p\.?(\d+)[\]】]/g, (_, docName, pageStr) => {
    const pageNum = Number(pageStr);
    const idx = citations.findIndex(
      (c) => c.doc_name.toLowerCase().includes(docName.trim().toLowerCase()) && c.page === pageNum
    );
    const targetAttr = idx >= 0 ? `data-cite-idx="${idx}"` : "";
    return `<button type="button" class="inline-cite" ${targetAttr}>[${docName.trim()}, p.${pageNum}]</button>`;
  });
  // Safe formatting on already-escaped text
  html = html.replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>");
  html = html.replace(/`([^`\n]+)`/g, '<code class="mono-inline">$1</code>');

  const lines = html.split("\n");
  const blocks = [];
  let listType = null;
  let listItems = [];

  const flushList = () => {
    if (listType && listItems.length) {
      blocks.push(`<${listType} class="md-list">${listItems.join("")}</${listType}>`);
    }
    listType = null;
    listItems = [];
  };

  for (const rawLine of lines) {
    const line = rawLine.trim();
    if (!line) {
      flushList();
      continue;
    }
    const headingMatch = line.match(/^#{1,4}\s+(.+)$/);
    const ulMatch = line.match(/^[-*]\s+(.+)$/);
    const olMatch = line.match(/^\d+\.\s+(.+)$/);
    if (headingMatch) {
      flushList();
      blocks.push(`<h4 class="md-h">${headingMatch[1]}</h4>`);
    } else if (ulMatch) {
      if (listType !== "ul") flushList();
      listType = "ul";
      listItems.push(`<li>${ulMatch[1]}</li>`);
    } else if (olMatch) {
      if (listType !== "ol") flushList();
      listType = "ol";
      listItems.push(`<li>${olMatch[1]}</li>`);
    } else {
      flushList();
      blocks.push(`<p class="md-p">${line}</p>`);
    }
  }
  flushList();
  return blocks.join("") || html;
}

function attachCitationHandlers() {
  document.querySelectorAll(".inline-cite[data-cite-idx]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const idx = btn.dataset.citeIdx;
      document.querySelectorAll(".citation-card").forEach((c) => c.classList.remove("highlighted"));
      const card = document.getElementById(`cite-card-${idx}`);
      if (card) {
        card.classList.add("highlighted");
        card.scrollIntoView({ behavior: "smooth", block: "nearest" });
      }
    });
  });
}

function renderCitations(citations) {
  const panel = document.getElementById("citationsPanel");
  const list = document.getElementById("citationsList");
  if (!citations || !citations.length) {
    panel.classList.add("hidden");
    list.innerHTML = "";
    return;
  }
  panel.classList.remove("hidden");
  list.innerHTML = citations
    .map((c, idx) => {
      const sec = c.section_heading || c.section;
      const sc = c.rerank_score ?? c.rrf_score ?? c.dense_score ?? c.sparse_score ?? 0;
      const scoreLabel =
        c.rerank_score !== null && c.rerank_score !== undefined
          ? Number(sc).toFixed(3)
          : Number(sc).toFixed(4);
      return `
    <div class="citation-card" id="cite-card-${idx}">
      <div class="citation-meta">
        <span>[${escapeHtml(c.doc_name)}, p.${c.page}]${sec ? ` &bull; ${escapeHtml(sec)}` : ""}</span>
        <span>score: ${scoreLabel}</span>
      </div>
      <p class="citation-snippet">${escapeHtml(c.snippet)}</p>
    </div>`;
    })
    .join("");
}

// Metrics Dashboard (Workspace)
document.getElementById("refreshMetricsBtn").addEventListener("click", loadMetricsDashboard);

async function loadMetricsDashboard() {
  // Immediately render benchmark chart & table so the page never appears empty while loading
  renderBenchmarkChart(document.getElementById("benchmarkChartContainer"), FALLBACK_BENCHMARK);
  renderBenchmarkTable(document.getElementById("benchmarkContainer"), FALLBACK_BENCHMARK);

  let data = null;
  try {
    const resp = await apiFetch("/api/v1/metrics");
    if (!resp.ok) return;
    data = await safeParseJson(resp);
  } catch {
    return;
  }

  const agg = data.aggregate || data;
  const traces = data.recent_traces || [];
  const avgSearchMs = traces.length
    ? traces.reduce((acc, t) => acc + Number(t.retrieve_ms || 0) + Number(t.rerank_ms || 0), 0) /
      traces.length
    : Number(agg.avg_retrieve_ms ?? 0) + Number(agg.avg_rerank_ms ?? 0);

  document.getElementById("kpiGrid").innerHTML = `
    <div class="kpi-card">
      <div class="kpi-label">Questions Asked</div>
      <div class="kpi-value">${agg.total_queries ?? 0}</div>
      <div class="kpi-hint">Saved privately in your account</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Avg Response Time</div>
      <div class="kpi-value">${formatDurationHuman(agg.avg_total_ms ?? 0)}</div>
      <div class="kpi-hint">From clicking Ask to final answer</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Avg Search Speed</div>
      <div class="kpi-value">${formatDurationHuman(avgSearchMs)}</div>
      <div class="kpi-hint">Time spent finding the best pages</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Refused to Guess</div>
      <div class="kpi-value">${((agg.abstention_rate ?? 0) * 100).toFixed(1)}%</div>
      <div class="kpi-hint">Honest stops when info was missing</div>
    </div>
  `;

  const bm = data.latest_benchmark || FALLBACK_BENCHMARK;
  renderBenchmarkChart(document.getElementById("benchmarkChartContainer"), bm);
  renderBenchmarkTable(document.getElementById("benchmarkContainer"), bm);
  renderLatencyChart(document.getElementById("latencyChartContainer"), traces);

  const tracesWrap = document.getElementById("tracesContainer");
  if (!traces.length) {
    tracesWrap.innerHTML = `<div class="empty-state">No questions recorded yet. Ask a question in your Workspace first!</div>`;
    return;
  }
  tracesWrap.innerHTML = `
    <table class="data-table">
      <thead>
        <tr>
          <th>Search Mode</th>
          <th>Result</th>
          <th>Finding Pages</th>
          <th>Total Time</th>
          <th>Text Size (In / Out)</th>
        </tr>
      </thead>
      <tbody>
        ${traces
          .slice(0, 15)
          .map((t) => {
            const findMs = Number(t.retrieve_ms || 0) + Number(t.rerank_ms || 0);
            const pillCls = t.abstained ? "status-pill abstain" : "status-pill ok";
            const pillText = t.abstained ? "Refused to guess" : "Answered";
            return `
          <tr>
            <td>
              <strong>${escapeHtml(friendlyModeLabel(t.mode))}</strong>
              <div class="mode-sub-tag">${escapeHtml(t.mode)}</div>
            </td>
            <td><span class="${pillCls}">${pillText}</span></td>
            <td>${formatDurationHuman(findMs)}</td>
            <td><strong>${formatDurationHuman(t.total_ms)}</strong></td>
            <td>${t.tokens_in ?? 0} / ${t.tokens_out ?? 0} tokens</td>
          </tr>`;
          })
          .join("")}
      </tbody>
    </table>
  `;
}

// Account Avatar, Profile & Security Management
const ALLOWED_AVATAR_COLORS = new Set([
  "#d9531e",
  "#f59e0b",
  "#0f766e",
  "#2563eb",
  "#7c3aed",
  "#be123c",
  "#374151",
]);

const AVATAR_GLYPHS = {
  initials: null,
  shield: "\u25C8",
  compass: "\u2726",
  spark: "\u2736",
  terminal: ">_",
  book: "\u25A3",
};

const AVATAR_IMAGE_DATA_RE = /^data:image\/(?:png|jpeg|webp);base64,[A-Za-z0-9+/=]+$/;

function getUserInitials(name, email) {
  const src = String(name || email || "A").trim();
  const parts = src.split(/\s+/).filter(Boolean);
  if (parts.length >= 2) {
    return (parts[0][0] + parts[1][0]).toUpperCase();
  }
  return src.slice(0, 2).toUpperCase();
}

function renderAvatarBadge(el, userObj) {
  if (!el || !userObj) return;
  el.textContent = "";
  const customImage = userObj.avatar_image;
  if (typeof customImage === "string" && AVATAR_IMAGE_DATA_RE.test(customImage)) {
    el.style.backgroundColor = "transparent";
    const img = document.createElement("img");
    img.className = "avatar-img";
    img.alt = "";
    img.src = customImage;
    el.appendChild(img);
    return;
  }
  const color = ALLOWED_AVATAR_COLORS.has(userObj.avatar_color) ? userObj.avatar_color : "#d9531e";
  const iconKey = Object.prototype.hasOwnProperty.call(AVATAR_GLYPHS, userObj.avatar_icon)
    ? userObj.avatar_icon
    : "initials";
  const glyph = AVATAR_GLYPHS[iconKey];
  el.style.backgroundColor = color;
  el.textContent = glyph || getUserInitials(userObj.full_name, userObj.email);
}

function syncUserIdentityUI() {
  if (!currentUser) return;
  const displayName = currentUser.full_name || currentUser.email || "Account";
  const nameEl = document.getElementById("userDisplayName");
  const ddNameEl = document.getElementById("dropdownName");
  const ddEmailEl = document.getElementById("dropdownEmail");
  if (nameEl) nameEl.textContent = displayName;
  if (ddNameEl) ddNameEl.textContent = displayName;
  if (ddEmailEl) ddEmailEl.textContent = currentUser.email || "";
  renderAvatarBadge(document.getElementById("navAvatarBadge"), currentUser);
  renderAvatarBadge(document.getElementById("dropdownAvatarBadge"), currentUser);
}

function closeAccountDropdown() {
  const dd = document.getElementById("accountDropdown");
  const btn = document.getElementById("accountMenuBtn");
  if (dd) dd.classList.add("hidden");
  if (btn) btn.setAttribute("aria-expanded", "false");
}

function showInlineStatus(el, msg, isOk) {
  if (!el) return;
  el.textContent = msg;
  el.className = isOk ? "status-msg ok" : "status-msg err";
}

function hideInlineStatus(el) {
  if (!el) return;
  el.textContent = "";
  el.className = "status-msg hidden";
}

const accountMenuBtn = document.getElementById("accountMenuBtn");
const accountMenuWrap = document.getElementById("accountMenuWrap");
const accountDropdown = document.getElementById("accountDropdown");

if (accountMenuBtn && accountDropdown) {
  accountMenuBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    const isHidden = accountDropdown.classList.toggle("hidden");
    accountMenuBtn.setAttribute("aria-expanded", String(!isHidden));
  });
}

document.addEventListener("click", (e) => {
  if (accountMenuWrap && !accountMenuWrap.contains(e.target)) {
    closeAccountDropdown();
  }
});

document.addEventListener("keydown", (e) => {
  if (e.key === "Escape") closeAccountDropdown();
});

const openAccountBtn = document.getElementById("openAccountBtn");
if (openAccountBtn) {
  openAccountBtn.addEventListener("click", () => {
    closeAccountDropdown();
    switchWorkspaceTab("account");
  });
}

const backToWorkspaceBtn = document.getElementById("backToWorkspaceBtn");
if (backToWorkspaceBtn) {
  backToWorkspaceBtn.addEventListener("click", () => switchWorkspaceTab("qa"));
}

function refreshAvatarCustomizerPreview() {
  const nameVal = (document.getElementById("profileNameInput")?.value || "").trim();
  const previewName = document.getElementById("profilePreviewName");
  if (previewName) {
    previewName.textContent = nameVal || currentUser?.full_name || currentUser?.email || "Account";
  }
  renderAvatarBadge(document.getElementById("profileAvatarPreview"), {
    full_name: nameVal || currentUser?.full_name,
    email: currentUser?.email,
    avatar_color: selectedAvatarColor,
    avatar_icon: selectedAvatarIcon,
    avatar_image: selectedAvatarImage || null,
  });
  const removeBtn = document.getElementById("removeAvatarPhotoBtn");
  if (removeBtn) removeBtn.classList.toggle("hidden", !selectedAvatarImage);
  document.querySelectorAll("#avatarColorGrid .color-swatch").forEach((sw) => {
    sw.classList.toggle("selected", !selectedAvatarImage && sw.dataset.color === selectedAvatarColor);
  });
  document.querySelectorAll("#avatarIconGrid .icon-choice").forEach((ic) => {
    ic.classList.toggle("selected", !selectedAvatarImage && ic.dataset.icon === selectedAvatarIcon);
  });
}

function populateAccountSection() {
  if (!currentUser) return;
  selectedAvatarColor = ALLOWED_AVATAR_COLORS.has(currentUser.avatar_color)
    ? currentUser.avatar_color
    : "#d9531e";
  selectedAvatarIcon = Object.prototype.hasOwnProperty.call(AVATAR_GLYPHS, currentUser.avatar_icon)
    ? currentUser.avatar_icon
    : "initials";
  selectedAvatarImage =
    typeof currentUser.avatar_image === "string" && AVATAR_IMAGE_DATA_RE.test(currentUser.avatar_image)
      ? currentUser.avatar_image
      : "";

  const nameInput = document.getElementById("profileNameInput");
  if (nameInput) nameInput.value = currentUser.full_name || "";
  const emailEl = document.getElementById("profilePreviewEmail");
  if (emailEl) emailEl.textContent = currentUser.email || "";
  const verifiedPill = document.getElementById("emailVerifiedPill");
  if (verifiedPill) verifiedPill.classList.toggle("hidden", !currentUser.email_verified);

  const hasPw = currentUser.has_password !== false;
  const currentPwWrap = document.getElementById("currentPwWrap");
  const currentPwInp = document.getElementById("currentPwInput");
  const setLocalPwHint = document.getElementById("setLocalPwHint");
  const savePwBtn = document.getElementById("savePwBtn");
  if (currentPwWrap) currentPwWrap.classList.toggle("hidden", !hasPw);
  if (currentPwInp) currentPwInp.required = hasPw;
  if (setLocalPwHint) setLocalPwHint.classList.toggle("hidden", hasPw);
  if (savePwBtn) savePwBtn.textContent = hasPw ? "Update Password" : "Set Local Password";

  const delPwWrap = document.getElementById("delAccPwWrap");
  const delPwInp = document.getElementById("delAccPwInput");
  const delEmailWrap = document.getElementById("delAccEmailWrap");
  const delEmailInp = document.getElementById("delAccEmailInput");
  if (delPwWrap) delPwWrap.classList.toggle("hidden", !hasPw);
  if (delPwInp) delPwInp.required = hasPw;
  if (delEmailWrap) delEmailWrap.classList.toggle("hidden", hasPw);
  if (delEmailInp) delEmailInp.required = !hasPw;

  const memberEl = document.getElementById("accMemberSince");
  if (memberEl) {
    memberEl.textContent = currentUser.created_at
      ? new Date(currentUser.created_at).toLocaleDateString(undefined, {
          year: "numeric",
          month: "short",
          day: "numeric",
        })
      : "Active";
  }
  const docCountEl = document.getElementById("accDocCount");
  if (docCountEl) docCountEl.textContent = String(documentsCache.length);
  const queryCountEl = document.getElementById("accQueryCount");
  if (queryCountEl) queryCountEl.textContent = String(historyCountCache);

  hideInlineStatus(document.getElementById("profileStatus"));
  hideInlineStatus(document.getElementById("pwStatus"));
  hideInlineStatus(document.getElementById("exportStatus"));
  hideInlineStatus(document.getElementById("delAccStatus"));

  ["currentPwInput", "newPwInput", "confirmNewPwInput", "delAccPwInput", "delAccConfirmInput"].forEach(
    (id) => {
      const inp = document.getElementById(id);
      if (inp) inp.value = "";
    }
  );
  const fileInp = document.getElementById("avatarFileInput");
  if (fileInp) fileInp.value = "";

  refreshAvatarCustomizerPreview();
  checkHealth();
}

function processAvatarImageFile(file) {
  return new Promise((resolve, reject) => {
    if (!file || !file.type.startsWith("image/")) {
      reject(new Error("Please choose a valid image file (PNG, JPEG, WebP, or GIF)."));
      return;
    }
    if (file.size > 15 * 1024 * 1024) {
      reject(new Error("Image is over 15 MB. Please choose a smaller photo."));
      return;
    }
    const objectUrl = URL.createObjectURL(file);
    const img = new Image();
    img.onload = () => {
      try {
        const size = 192;
        const canvas = document.createElement("canvas");
        canvas.width = size;
        canvas.height = size;
        const ctx = canvas.getContext("2d");
        const side = Math.min(img.naturalWidth || img.width, img.naturalHeight || img.height);
        const sx = Math.max(0, Math.floor(((img.naturalWidth || img.width) - side) / 2));
        const sy = Math.max(0, Math.floor(((img.naturalHeight || img.height) - side) / 2));
        ctx.drawImage(img, sx, sy, side, side, 0, 0, size, size);

        let out = canvas.toDataURL("image/webp", 0.86);
        if (!out.startsWith("data:image/webp")) {
          out = canvas.toDataURL("image/jpeg", 0.88);
        }
        if (out.length > 200000) {
          out = canvas.toDataURL("image/jpeg", 0.72);
        }
        resolve(out);
      } catch (err) {
        reject(err);
      } finally {
        URL.revokeObjectURL(objectUrl);
      }
    };
    img.onerror = () => {
      URL.revokeObjectURL(objectUrl);
      reject(new Error("Could not read the selected image."));
    };
    img.src = objectUrl;
  });
}

const uploadAvatarPhotoBtn = document.getElementById("uploadAvatarPhotoBtn");
const avatarFileInput = document.getElementById("avatarFileInput");
const removeAvatarPhotoBtn = document.getElementById("removeAvatarPhotoBtn");

if (uploadAvatarPhotoBtn && avatarFileInput) {
  uploadAvatarPhotoBtn.addEventListener("click", () => avatarFileInput.click());
  avatarFileInput.addEventListener("change", async () => {
    const file = avatarFileInput.files && avatarFileInput.files[0];
    if (!file) return;
    const statusEl = document.getElementById("profileStatus");
    hideInlineStatus(statusEl);
    try {
      selectedAvatarImage = await processAvatarImageFile(file);
      refreshAvatarCustomizerPreview();
      showInlineStatus(statusEl, "Photo loaded — click Save Profile Changes to apply.", true);
    } catch (err) {
      showInlineStatus(statusEl, err.message, false);
    } finally {
      avatarFileInput.value = "";
    }
  });
}

if (removeAvatarPhotoBtn) {
  removeAvatarPhotoBtn.addEventListener("click", () => {
    selectedAvatarImage = "";
    refreshAvatarCustomizerPreview();
    showInlineStatus(
      document.getElementById("profileStatus"),
      "Custom photo cleared — click Save Profile Changes to save.",
      true
    );
  });
}

document.querySelectorAll("#avatarColorGrid .color-swatch").forEach((btn) => {
  btn.addEventListener("click", () => {
    selectedAvatarColor = btn.dataset.color;
    selectedAvatarImage = "";
    refreshAvatarCustomizerPreview();
  });
});

document.querySelectorAll("#avatarIconGrid .icon-choice").forEach((btn) => {
  btn.addEventListener("click", () => {
    selectedAvatarIcon = btn.dataset.icon;
    selectedAvatarImage = "";
    refreshAvatarCustomizerPreview();
  });
});

const profileNameInput = document.getElementById("profileNameInput");
if (profileNameInput) {
  profileNameInput.addEventListener("input", refreshAvatarCustomizerPreview);
}

const profileForm = document.getElementById("profileForm");
if (profileForm) {
  profileForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const statusEl = document.getElementById("profileStatus");
    const saveBtn = document.getElementById("saveProfileBtn");
    const fullName = (document.getElementById("profileNameInput")?.value || "").trim();
    hideInlineStatus(statusEl);
    saveBtn.disabled = true;
    try {
      const resp = await apiFetch("/api/v1/auth/me", {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          full_name: fullName,
          avatar_color: selectedAvatarColor,
          avatar_icon: selectedAvatarIcon,
          avatar_image: selectedAvatarImage || "",
        }),
      });
      const data = await safeParseJson(resp);
      if (!resp.ok) throw new Error(data.detail || "Could not update profile.");
      currentUser = data;
      syncUserIdentityUI();
      refreshAvatarCustomizerPreview();
      showInlineStatus(statusEl, "Profile and avatar saved.", true);
    } catch (err) {
      showInlineStatus(statusEl, err.message, false);
    } finally {
      saveBtn.disabled = false;
    }
  });
}

const changePwForm = document.getElementById("changePwForm");
if (changePwForm) {
  changePwForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const statusEl = document.getElementById("pwStatus");
    const saveBtn = document.getElementById("savePwBtn");
    const currentPassword = document.getElementById("currentPwInput").value;
    const newPassword = document.getElementById("newPwInput").value;
    const confirmPassword = document.getElementById("confirmNewPwInput").value;
    hideInlineStatus(statusEl);

    if (newPassword !== confirmPassword) {
      showInlineStatus(statusEl, "New passwords do not match.", false);
      return;
    }
    saveBtn.disabled = true;
    try {
      const resp = await apiFetch("/api/v1/auth/change-password", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          current_password: currentUser?.has_password === false ? null : currentPassword,
          new_password: newPassword,
        }),
      });
      const data = await safeParseJson(resp);
      if (!resp.ok) throw new Error(data.detail || "Password update failed.");
      if (currentUser) {
        currentUser.has_password = true;
        populateAccountSection();
      } else {
        changePwForm.reset();
      }
      showInlineStatus(statusEl, "Password updated cleanly.", true);
    } catch (err) {
      showInlineStatus(statusEl, err.message, false);
    } finally {
      saveBtn.disabled = false;
    }
  });
}

const exportDataBtn = document.getElementById("exportDataBtn");
if (exportDataBtn) {
  exportDataBtn.addEventListener("click", async () => {
    const statusEl = document.getElementById("exportStatus");
    hideInlineStatus(statusEl);
    exportDataBtn.disabled = true;
    try {
      const resp = await apiFetch("/api/v1/auth/export");
      const data = await safeParseJson(resp);
      if (!resp.ok) throw new Error(data.detail || "Export failed.");
      const blob = new Blob([JSON.stringify(data, null, 2)], { type: "application/json" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = "askpage-account-export.json";
      document.body.appendChild(a);
      a.click();
      a.remove();
      URL.revokeObjectURL(url);
      showInlineStatus(statusEl, "Personal data archive downloaded.", true);
    } catch (err) {
      showInlineStatus(statusEl, err.message, false);
    } finally {
      exportDataBtn.disabled = false;
    }
  });
}

const deleteAccountForm = document.getElementById("deleteAccountForm");
if (deleteAccountForm) {
  deleteAccountForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const statusEl = document.getElementById("delAccStatus");
    const delBtn = document.getElementById("deleteAccountBtn");
    const password = document.getElementById("delAccPwInput")?.value || "";
    const confirmEmail = (document.getElementById("delAccEmailInput")?.value || "").trim();
    const confirmText = (document.getElementById("delAccConfirmInput").value || "").trim();
    hideInlineStatus(statusEl);

    if (confirmText !== "DELETE") {
      showInlineStatus(statusEl, 'Please type DELETE in all caps to confirm.', false);
      return;
    }
    delBtn.disabled = true;
    try {
      const payload =
        currentUser?.has_password === false
          ? { confirm_email: confirmEmail, confirm_text: confirmText }
          : { password, confirm_text: confirmText };
      const resp = await apiFetch("/api/v1/auth/me", {
        method: "DELETE",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await safeParseJson(resp);
      if (!resp.ok) throw new Error(data.detail || "Account deletion failed.");
      logout();
    } catch (err) {
      showInlineStatus(statusEl, err.message, false);
      delBtn.disabled = false;
    }
  });
}

function escapeHtml(str) {
  return String(str || "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

initApp();
