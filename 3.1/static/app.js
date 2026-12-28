/* Tracking 3.1 · Stitch V3 指挥工作台前端逻辑（零外部依赖，严格对齐 3.1 server.py 6 路由契约） */
'use strict';

const $ = id => document.getElementById(id);
const on = (id, ev, fn) => $(id).addEventListener(ev, fn);
const setHidden = (ids, flag) => { for (const id of ids) $(id).hidden = flag; };

function appendChildren(node, children) {
  if (children === null || children === undefined || children === false) return;
  if (Array.isArray(children)) { for (const c of children) appendChildren(node, c); }
  else node.append(typeof children === 'object' && children.nodeType ? children : document.createTextNode(String(children)));
}

function mkNode(ns, tag, attrs = {}, children = null, parent = null) {
  const node = ns ? document.createElementNS(ns, tag) : document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === undefined || v === null || v === false) continue;
    if (!ns && k === 'class') node.className = v;
    else if (!ns && k === 'dataset') Object.assign(node.dataset, v);
    else if (!ns && k === 'style' && typeof v === 'object') Object.assign(node.style, v);
    else if (!ns && k.startsWith('on') && typeof v === 'function') node.addEventListener(k.slice(2), v);
    else if (v === true) node.setAttribute(k, '');
    else node.setAttribute(k, String(v));
  }
  appendChildren(node, children);
  if (parent) parent.append(node);
  return node;
}

const h = (tag, attrs, children, parent) => mkNode(null, tag, attrs, children, parent);
const svgEl = (tag, attrs, children, parent) => mkNode('http://www.w3.org/2000/svg', tag, attrs, children, parent);
const btn = (cls, label, onclick, extra = {}, parent = null) => h('button', { type: 'button', class: cls, onclick, ...extra }, label, parent);
const safeMediaUrl = key => '/video/' + encodeURIComponent(String(key || ''));
const isSafeImgSrc = src => typeof src === 'string' && src.startsWith('data:image/');

class ApiClientError extends Error {
  constructor(status, code, message, data = {}) {
    super(message || '请求未完成');
    this.status = status;
    this.code = code || 'REQUEST_FAILED';
    this.data = data || {};
  }
}

async function apiWithMeta(path, payload, { headers: extraHeaders = {}, timeoutMs } = {}) {
  const isFile = payload instanceof File;
  const timeout = timeoutMs !== undefined ? timeoutMs : (isFile ? 0 : (payload === undefined ? 15000 : 30000));
  const controller = (timeout > 0 && typeof AbortController === 'function') ? new AbortController() : null;
  const timerId = controller ? setTimeout(() => controller.abort(), timeout) : null;
  let response;
  try {
    const opts = payload === undefined
      ? { method: 'GET', headers: { ...extraHeaders } }
      : { method: 'POST', body: isFile ? payload : JSON.stringify(payload), headers: { 'Content-Type': isFile ? 'application/octet-stream' : 'application/json', ...extraHeaders } };
    if (controller) opts.signal = controller.signal;
    response = await fetch(path, opts);
  } catch (err) {
    if (err?.name === 'AbortError') throw new ApiClientError(0, 'REQUEST_TIMEOUT', '请求超时，请检查本机服务状态后重试');
    throw new ApiClientError(0, 'NETWORK_ERROR', '无法连接本机服务，请确认 3.1 后端服务正在运行');
  } finally {
    if (timerId) clearTimeout(timerId);
  }
  let parsed = null;
  const rawText = await response.text();
  if (rawText) { try { parsed = JSON.parse(rawText); } catch (_) { parsed = null; } }
  if (!response.ok) {
    const msg = parsed?.error || (response.status === 413 ? '提交内容体积超过服务端限制' : `服务返回异常（HTTP ${response.status}）`);
    throw new ApiClientError(response.status, parsed?.code || `HTTP_${response.status}`, msg, parsed || {});
  }
  if (parsed === null) throw new ApiClientError(response.status, 'INVALID_RESPONSE', '服务返回了无法解析的响应内容');
  return { data: parsed, etag: response.headers?.get('ETag') || response.headers?.get('etag') || null, status: response.status };
}
const api = async (path, payload, opts = {}) => (await apiWithMeta(path, payload, opts)).data;

/* === 常量、全局状态与有界缓存 === */
const RATES = [0.5, 1, 2];
const POLL_BACKOFF_MS = [0, 60, 150, 300, 600];
const WIDE_REF_ASPECT = 1.25;
const MAX_SUMMARY_FAILS = 3, MAX_FULL_SNAPSHOT_FAILS = 3, MAX_CONCURRENT_PROBES = 4, MAX_JOB_CACHE_SIZE = 25;
const JOB_REF_KEY_PREFIX = 'tracking31_job_ref_';
const DERIVED_CAMERA_FIELDS = ['media_duration_s', 'source_kind'];
const COV_META = {
  queued: ['排队', '排队中'], scanning: ['扫描中', '扫描中'], scanned: ['已扫', '已扫描无匹配候选'],
  outside_window: ['窗外', '位于本次查询时窗外'], missing: ['缺录像', '缺少录像文件'], failed: ['失败', '扫描失败'],
};
const REVIEW_LABELS = { pending: '待核对', confirmed: '已确认', excluded: '已排除' };
const clipStatus = (snap, id) => snap?.reviews?.[id] || 'pending';
const isWideImage = (w, h) => w > 0 && h > 0 && (w / h) >= WIDE_REF_ASPECT;
const todayMidnight = () => new Date().setHours(0, 0, 0, 0) / 1000;

const state = {
  page: 'workbench', cameras: {}, camerasLoadState: 'idle', camerasLoadGen: 0, camerasEtag: null, camerasSaving: false,
  probedDurations: {}, probingMedia: new Set(), probedFailedMedia: new Set(),
  windowMode: 'full', userEditedWindow: false, editingConditions: true, searchRunning: false,
  committedRef: { dataUrl: '', sourceDataUrl: '', sourceMode: 'upload', rect: null, fullImage: false },
  jobRefCache: new Map(), jobCameraMetaCache: new Map(),
  cropDraft: { open: false, mode: 'upload', loadGen: 0, activeFileReader: null, sourceDataUrl: '', imgW: 0, imgH: 0, rect: null, fullImage: false, isWideHint: false },
  jobGen: 0, activeJobId: null, pollTimer: null, pollAttempt: 0, shouldHydrateQuery: false,
  summaryFailCount: 0, fullSnapshotFailCount: 0, fullSnapshotFailed: null, runningStartMs: 0, elapsedTimer: null,
  summaryState: null, snapshot: null, reviewInFlightGen: null, lastReviewFeedback: null,
  selectedClipId: null, inspectMode: false, inspectSampleIdx: 0, showTrackBox: true, playbackRate: 1,
  playerMode: 'idle', playingClip: null, loadedMediaKey: null, loadedClipId: null, playbackOrigin: 0, mediaLoadGen: 0, mediaReady: false,
  clipCamFilter: '', clipStateFilter: 'all', rerankMode: 'none', rerankReqSeq: 0,
  expandedBreaks: new Set(), _overviewBounds: null, _rulerBounds: null, _scrollSelectedQueueCard: false,
  draft: {}, draftGen: 0, draftDirty: false, selectedCameraId: null, neighborSearch: '', pendingUploads: 0, uploadSeq: {}, camFlags: {},
};

const isReviewInFlight = () => state.reviewInFlightGen !== null && state.reviewInFlightGen === state.jobGen;
const isPreviewMode = () => state.playerMode === 'preview';
const isStaleJob = (gen, id = undefined) => gen !== state.jobGen || (id !== undefined && id !== state.activeJobId);

function lruSet(map, key, val, max, onEvict = null) {
  if (map.has(key)) map.delete(key);
  map.set(key, val);
  while (map.size > max) {
    const oldest = map.keys().next().value;
    map.delete(oldest);
    if (onEvict) onEvict(oldest);
  }
}

const removeStoredJobRef = jobId => { try { sessionStorage.removeItem(JOB_REF_KEY_PREFIX + jobId); } catch (_) { /* ignore */ } };

function cacheJobRef(jobId, dataUrl) {
  if (!jobId || !dataUrl) return;
  lruSet(state.jobRefCache, jobId, dataUrl, MAX_JOB_CACHE_SIZE, removeStoredJobRef);
  const storeKey = JOB_REF_KEY_PREFIX + jobId;
  try {
    sessionStorage.setItem(storeKey, dataUrl);
  } catch (_) {
    // A-22：配额满时淘汰旧任务键后重试一次
    try {
      const stale = [];
      for (let i = 0; i < sessionStorage.length; i++) {
        const k = sessionStorage.key(i);
        if (k && k.startsWith(JOB_REF_KEY_PREFIX) && k !== storeKey) stale.push(k);
      }
      for (const k of stale) {
        sessionStorage.removeItem(k);
        try { sessionStorage.setItem(storeKey, dataUrl); return; } catch (_) { /* continue */ }
      }
    } catch (_) { /* ignore */ }
  }
}

function getJobRefImage(jobId) {
  if (!jobId) return '';
  if (state.jobRefCache.has(jobId)) return state.jobRefCache.get(jobId);
  try {
    const stored = sessionStorage.getItem(JOB_REF_KEY_PREFIX + jobId);
    if (stored) { lruSet(state.jobRefCache, jobId, stored, MAX_JOB_CACHE_SIZE, removeStoredJobRef); return stored; }
  } catch (_) { /* ignore */ }
  return '';
}

function freezeJobCameraMeta(jobId, sourceCameras, snap = null) {
  if (!jobId) return {};
  let frozen = state.jobCameraMetaCache.get(jobId);
  if (!frozen) {
    frozen = {};
    Object.entries(sourceCameras || {}).forEach(([cid, cam], idx) => {
      frozen[cid] = {
        name: cam.name || '', floor: typeof cam.floor === 'string' ? cam.floor : '',
        neighbors: Array.isArray(cam.neighbors) ? [...cam.neighbors] : [],
        media_duration_s: Number.isFinite(cam.media_duration_s) && cam.media_duration_s > 0 ? cam.media_duration_s : null,
        orderIdx: idx,
      };
    });
    lruSet(state.jobCameraMetaCache, jobId, frozen, MAX_JOB_CACHE_SIZE);
  }
  if (snap?.clips) {
    let nextIdx = Object.keys(frozen).length;
    for (const c of snap.clips) {
      if (c.camera && !frozen[c.camera]) frozen[c.camera] = { name: c.name || c.camera.slice(0, 6), floor: '', neighbors: [], media_duration_s: null, orderIdx: nextIdx++ };
    }
  }
  return frozen;
}

const getJobCamMap = (jobId = null) => {
  const id = jobId || state.snapshot?.id || state.summaryState?.id || state.activeJobId;
  return (id && state.jobCameraMetaCache.get(id)) || state.cameras;
};

/* === Toast 与显式错误横幅 === */
let toastTimer = null, errorActionHandlers = [null, null];
function showToast(msg) {
  const box = $('toast');
  box.textContent = msg;
  box.hidden = false;
  if (toastTimer) clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { box.hidden = true; }, 2800);
}

function showError(message, actionLabel = null, onAction = null, action2Label = null, onAction2 = null) {
  $('errorText').textContent = message;
  errorActionHandlers = [onAction || null, onAction2 || null];
  for (const [idx, id, label, fn] of [[0, 'errorActionBtn', actionLabel, onAction], [1, 'errorActionBtn2', action2Label, onAction2]]) {
    const b = $(id);
    if (!b) continue;
    b.hidden = !(label && fn);
    if (label && fn) b.textContent = label;
  }
  $('errorBanner').hidden = false;
}
function clearError() { $('errorBanner').hidden = true; errorActionHandlers = [null, null]; }
on('errorDismissBtn', 'click', clearError);
for (const [idx, id] of [[0, 'errorActionBtn'], [1, 'errorActionBtn2']]) {
  $(id)?.addEventListener('click', () => { const fn = errorActionHandlers[idx]; clearError(); if (fn) fn(); });
}
const formatApiError = (err, fallback = '操作未完成') =>
  err instanceof ApiClientError ? (err.code && err.code !== 'HTTP_400' ? `${err.message}（${err.code}）` : err.message) : (err?.message || fallback);

/* === 时间与机位元数据工具（A-06 / A-17 / A-21） === */
const absEpoch = t => (Number.isFinite(t) ? t : todayMidnight());
const hasValidRecordedAt = cam => Boolean(cam && cam.recorded_at !== null && cam.recorded_at !== undefined && Number.isFinite(cam.recorded_at));
const hasValidOffset = cam => Boolean(cam && cam.offset !== null && cam.offset !== undefined && Number.isFinite(cam.offset));
const camStartEpoch = cam => (!cam ? todayMidnight() : (hasValidRecordedAt(cam) ? cam.recorded_at : (hasValidOffset(cam) ? todayMidnight() + cam.offset : todayMidnight())));
const pad2 = n => String(Math.floor(Math.abs(n))).padStart(2, '0');
const dateParts = ts => { const d = new Date(ts * 1000); return { y: d.getFullYear(), mo: pad2(d.getMonth() + 1), da: pad2(d.getDate()), h: pad2(d.getHours()), mi: pad2(d.getMinutes()), s: pad2(d.getSeconds()) }; };
const fmtDate = ep => { const p = dateParts(absEpoch(ep)); return `${p.y}-${p.mo}-${p.da}`; };

function fmtClock(epoch, withCentis = false) {
  const ts = absEpoch(epoch);
  if (!withCentis) { const p = dateParts(Math.round(ts)); return `${p.h}:${p.mi}:${p.s}`; }
  const cs = Math.round(ts * 100), p = dateParts(Math.floor(cs / 100));
  return `${p.h}:${p.mi}:${p.s}.${pad2(((cs % 100) + 100) % 100)}`;
}

function fmtClockWithDay(epoch, refEpoch, withCentis = false) {
  const c = fmtClock(epoch, withCentis);
  if (refEpoch !== undefined && fmtDate(epoch) !== fmtDate(refEpoch)) { const p = dateParts(absEpoch(epoch)); return `${p.mo}-${p.da} ${c}`; }
  return c;
}
const fmtShortRange = (s, e) => { const a = fmtClock(s, true), b = fmtClock(e, true); return a.slice(0, 6) === b.slice(0, 6) ? `${a}–${b.slice(6)}` : `${a}–${b}`; };

function fmtRelMMSS(sec, withCentis = false) {
  const s = Math.max(0, Number.isFinite(sec) ? sec : 0);
  if (!withCentis) { const w = Math.round(s); return `${pad2(Math.floor(w / 60))}:${pad2(w % 60)}`; }
  const cs = Math.round(s * 100), ts = Math.floor(cs / 100);
  return `${pad2(Math.floor(ts / 60))}:${pad2(ts % 60)}.${pad2(cs % 100)}`;
}
const fmtSec2 = sec => { const s = Math.max(0, Number.isFinite(sec) ? sec : 0); return s < 10 ? `0${s.toFixed(2)}` : s.toFixed(2); };
const toLocalInputValueExact = ep => { if (!Number.isFinite(ep)) return ''; const p = dateParts(ep); return `${p.y}-${p.mo}-${p.da}T${p.h}:${p.mi}:${p.s}`; };
const toLocalInputValue = ep => toLocalInputValueExact(absEpoch(ep));
const camToLocalInputValue = (cam, cleared = false) => (!cam || cleared ? '' : (hasValidRecordedAt(cam) ? toLocalInputValueExact(cam.recorded_at) : (hasValidOffset(cam) ? toLocalInputValueExact(todayMidnight() + cam.offset) : '')));
const parseLocalInputValue = val => { if (!val || typeof val !== 'string') return NaN; const ms = Date.parse(val); return Number.isFinite(ms) ? ms / 1000 : NaN; };

function detectFloor(cam) {
  const exp = typeof cam?.floor === 'string' ? cam.floor.trim() : '';
  if (exp) return exp;
  const m = (cam?.name || '').trim().match(/^(B\d+F?|\d+F|L\d+|[一二三四五六七八九十]+层)/i);
  return m ? m[1].toUpperCase() : '';
}

const CN_FLOOR_NUM = { 一: 1, 二: 2, 三: 3, 四: 4, 五: 5, 六: 6, 七: 7, 八: 8, 九: 9, 十: 10 };
function floorSortKey(floor) {
  if (!floor) return [999, ''];
  const f = floor.toUpperCase();
  let m;
  if ((m = f.match(/^B(\d+)/))) return [-parseInt(m[1], 10), f];
  if ((m = f.match(/^(\d+)F$/)) || (m = f.match(/^L(\d+)$/))) return [parseInt(m[1], 10), f];
  if ((m = f.match(/^([一二三四五六七八九十])层$/)) && CN_FLOOR_NUM[m[1]]) return [CN_FLOOR_NUM[m[1]], f];
  return [500, f];
}

// A-21：优先匹配尾部短码，避免 "1F-C2区扶梯M04" 误提 C2
function parseCamLabel(cam, fallbackIdx = 0) {
  const raw = (cam?.name || '').trim() || `未命名 #${fallbackIdx + 1}`;
  const floor = detectFloor(cam);
  const matches = [...raw.matchAll(/(M\d+|CAM\d+|C\d+)/gi)];
  const codeMatch = matches.length ? matches[matches.length - 1] : null;
  const code = codeMatch ? codeMatch[1].toUpperCase() : `#${fallbackIdx + 1}`;
  let title = codeMatch ? (raw.slice(0, codeMatch.index) + raw.slice(codeMatch.index + codeMatch[0].length)).trim() : raw;
  if (floor) title = title.replace(new RegExp(`^${floor.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}[-_\\s]*`, 'i'), '');
  title = title.replace(/^[-_\s]+|[-_\s]+$/g, '') || raw;
  return { raw, floor, code, title };
}

const fmtCamTitle = meta => `${meta.floor ? meta.floor + ' ' : ''}${meta.title}`;
const getCamIndex = (id, map = state.cameras) => (Number.isInteger(map?.[id]?.orderIdx) ? map[id].orderIdx : Math.max(0, Object.keys(map || {}).indexOf(id)));
const getCamCodeById = (id, map = state.cameras) => (map?.[id] ? parseCamLabel(map[id], getCamIndex(id, map)).code : (id ? id.slice(0, 6) : ''));
const parseClipCamMeta = (clip, jobId = null) => { const m = getJobCamMap(jobId), f = m?.[clip.camera]; return parseCamLabel({ name: f?.name || clip.name, floor: f?.floor || '' }, getCamIndex(clip.camera, m)); };
const getCamMediaDuration = cam => (!cam || cam.stream ? null : (Number.isFinite(cam.media_duration_s) && cam.media_duration_s > 0 ? cam.media_duration_s : (cam.media && Number.isFinite(state.probedDurations[cam.media]) ? state.probedDurations[cam.media] : null)));
const isFileCam = cam => Boolean(cam && (cam.source_kind ? cam.source_kind === 'file' : (cam.media && !(cam.stream && cam.stream.trim()))));
const isRtspCam = cam => Boolean(cam && (cam.source_kind ? cam.source_kind === 'rtsp' : (cam.stream && cam.stream.trim())));

function getReachableCameraIds(seedId, map = state.cameras) {
  const visited = new Set();
  if (!seedId || !map[seedId]) return visited;
  const q = [seedId];
  visited.add(seedId);
  while (q.length) {
    for (const nb of map[q.shift()]?.neighbors || []) if (map[nb] && !visited.has(nb)) { visited.add(nb); q.push(nb); }
  }
  return visited;
}

/* === 整段时窗计算与预览态（P0-05, P1-I, P1-P） === */
function probeMissingMediaDurations() {
  const missing = Object.values(state.cameras).filter(
    c => isFileCam(c) && c.media && getCamMediaDuration(c) === null && !state.probingMedia.has(c.media) && !state.probedFailedMedia.has(c.media)
  );
  for (const cam of missing.slice(0, Math.max(0, MAX_CONCURRENT_PROBES - state.probingMedia.size))) {
    const key = cam.media;
    state.probingMedia.add(key);
    const v = document.createElement('video');
    v.preload = 'metadata'; v.muted = true; v.src = safeMediaUrl(key);
    let settled = false;
    const finish = (ok, dur) => {
      if (settled) return;
      settled = true;
      state.probingMedia.delete(key);
      v.onloadedmetadata = v.onerror = null; v.removeAttribute('src'); v.load();
      if (ok && Number.isFinite(dur) && dur > 0) state.probedDurations[key] = dur;
      else state.probedFailedMedia.add(key);
      syncWindowControls(false);
      probeMissingMediaDurations();
    };
    v.onloadedmetadata = () => finish(true, v.duration);
    v.onerror = () => finish(false, null);
  }
}

function computeFullWindow(seedId) {
  const allEntries = Object.entries(state.cameras), seedCam = state.cameras[seedId];
  if (seedCam && isRtspCam(seedCam)) {
    const now = Math.floor(Date.now() / 1000), dur = Math.max(1, Math.round(Number(seedCam.duration) || 20)), span = Math.max(60, dur * 2);
    return { mode: 'rtsp', basis: 'rtsp', start: now - 2, end: now + span, span: span + 2, captureDuration: dur, knownCount: 0, unknownCount: 0, hasLegacyOffset: false };
  }
  const reachable = getReachableCameraIds(seedId);
  const calcUnion = entries => {
    let minS = Infinity, maxE = -Infinity, known = 0, unknown = 0, legacy = false;
    for (const [, cam] of entries) {
      if (!isFileCam(cam)) continue;
      if (!hasValidRecordedAt(cam) && hasValidOffset(cam)) legacy = true;
      const st = camStartEpoch(cam), dur = getCamMediaDuration(cam);
      if (dur !== null) { minS = Math.min(minS, st); maxE = Math.max(maxE, st + dur); known++; } else unknown++;
    }
    if (!known) return null;
    const start = Math.floor(minS), end = Math.max(start + 1, Math.ceil(maxE));
    return { start, end, span: end - start, known, unknown, legacy };
  };
  const allFiles = allEntries.filter(([, c]) => isFileCam(c));
  let chosen = calcUnion(allFiles), basis = 'all';
  const reachUnion = calcUnion(allEntries.filter(([id, c]) => reachable.has(id) && isFileCam(c)));
  if ((chosen && chosen.span > 86400 && reachUnion) || (!chosen && reachUnion)) { chosen = reachUnion; basis = 'reachable'; }
  if (chosen) return { mode: 'file', basis, start: chosen.start, end: chosen.end, span: chosen.span, knownCount: chosen.known, unknownCount: chosen.unknown, hasLegacyOffset: chosen.legacy };
  const fb = Math.floor(camStartEpoch(seedCam));
  return { mode: 'unknown', basis: 'unknown', start: fb, end: fb + 60, span: 60, knownCount: 0, unknownCount: allFiles.length, hasLegacyOffset: Boolean(seedCam && !hasValidRecordedAt(seedCam) && hasValidOffset(seedCam)) };
}

function syncWindowControls(forceApplyFull = false) {
  const seedId = $('seedSelect').value, full = computeFullWindow(seedId);
  $('seedShortBadge').textContent = seedId ? `${getCamCodeById(seedId)} 起点` : '';
  if (state.windowMode === 'full' || forceApplyFull) {
    if (forceApplyFull) { state.windowMode = 'full'; state.userEditedWindow = false; }
    $('startInput').value = toLocalInputValue(full.start);
    $('endInput').value = toLocalInputValue(full.end);
  }
  const curS = parseLocalInputValue($('startInput').value), curE = parseLocalInputValue($('endInput').value), isFull = state.windowMode === 'full';
  const isReadonly = state.snapshot?.status === 'done' && !state.editingConditions;
  $('winFullBtn').classList.toggle('active', isFull);
  $('winCustomBtn').classList.toggle('active', !isFull);
  $('winFullBtn').textContent = full.mode === 'rtsp' ? '当前实时窗' : (full.mode === 'file' ? `整段 ${fmtRelMMSS(full.span)}` : '整段');
  $('customWindowInputs').hidden = isFull || isReadonly;

  if (full.mode === 'rtsp' && isFull) {
    $('queryDateDisplay').textContent = fmtDate(full.start);
    $('windowRangeText').textContent = `提交时按当前时刻实时采集（约 ${full.span}s 窗口）`;
  } else if (Number.isFinite(curS) && Number.isFinite(curE)) {
    $('queryDateDisplay').textContent = fmtDate(curS);
    $('windowRangeText').textContent = `${fmtClock(curS)} 至 ${fmtClockWithDay(curE, curS)}`;
  } else {
    $('queryDateDisplay').textContent = '--';
    $('windowRangeText').textContent = '请填写有效起止时间';
  }

  const legacyNote = full.hasLegacyOffset ? ' · 含旧相对偏移' : '';
  $('windowBasisText').textContent = full.mode === 'file'
    ? `${full.basis === 'reachable' ? `按起点可达 ${full.knownCount}` : `按 ${full.knownCount}`} 路实测跨度${full.unknownCount > 0 ? `（另有 ${full.unknownCount} 路时长未知）` : ''}${legacyNote}`
    : (full.mode === 'rtsp'
      ? `RTSP 实时采集口径 · 提交时生效（单路约 ${full.captureDuration}s，跨镜时刻为采集估计）`
      : `${full.unknownCount > 0 ? `仅默认 60s · ${full.unknownCount} 路时长未知，请核对结束时间` : '尚未绑定离线录像'}${legacyNote}`);

  const warnBox = $('windowWarnBox'), restoreBtn = $('restoreFullWinBtn');
  warnBox.hidden = true; restoreBtn.hidden = false;
  restoreBtn.textContent = full.mode === 'rtsp' ? '恢复实时窗' : '恢复整段';

  let warnMsg = '';
  if (Number.isFinite(curS) && Number.isFinite(curE)) {
    if (curE <= curS) warnMsg = '结束时间必须晚于开始时间';
    else if (curE - curS > 86400) { warnMsg = '查询跨度超过 24 小时上限，请切换自定义缩短范围'; restoreBtn.hidden = true; }
    else if (full.mode === 'rtsp' && !isFull && curE < Math.floor(Date.now() / 1000) - 5) warnMsg = '起点为 RTSP 实时流，自定义结束时间早于当前时刻无法回溯历史录像';
    else if (!isFull && full.mode === 'file') {
      const late = [...getReachableCameraIds(seedId)].filter(cid => isFileCam(state.cameras[cid]) && camStartEpoch(state.cameras[cid]) >= curE).map(cid => getCamCodeById(cid));
      if (late.length) warnMsg = `结束时间早于 ${late.slice(0, 4).join('、')}${late.length > 4 ? ` 等 ${late.length} 路` : ''} 起录，后段不在本次范围内`;
    }
    if (!warnMsg && full.unknownCount > 0 && full.mode !== 'rtsp') {
      warnMsg = state.probingMedia.size > 0
        ? `正在补探测 ${full.unknownCount} 路录像时长，请核对查询结束时间`
        : (full.mode === 'unknown' ? `${full.unknownCount} 路录像时长未知，当前默认 60 秒范围，请手动核对查询结束时间` : `有 ${full.unknownCount} 路录像时长未知，整段范围可能偏短，请核对查询结束时间`);
      restoreBtn.hidden = isFull;
    }
  }
  if (warnMsg) { $('windowWarnText').textContent = warnMsg; warnBox.hidden = false; }
}

on('winFullBtn', 'click', () => { state.windowMode = 'full'; state.userEditedWindow = false; syncWindowControls(true); });
on('winCustomBtn', 'click', () => {
  state.windowMode = 'custom'; state.userEditedWindow = true;
  if (state.snapshot?.status === 'done' && !state.editingConditions) { state.editingConditions = true; renderQueryPanelMode(); }
  syncWindowControls(false);
});
on('restoreFullWinBtn', 'click', () => {
  const full = computeFullWindow($('seedSelect').value);
  state.windowMode = 'full'; state.userEditedWindow = false; syncWindowControls(true);
  showToast(full.mode === 'rtsp' ? '已恢复 RTSP 当前实时窗口径' : '已恢复按实测录像计算的整段时窗');
});
for (const id of ['startInput', 'endInput']) on(id, 'input', () => { state.windowMode = 'custom'; state.userEditedWindow = true; syncWindowControls(false); });
on('seedSelect', 'change', () => { syncWindowControls(false); if (!state.snapshot || state.editingConditions) previewSeedCamera(); });

function previewSeedCamera() {
  const cam = state.cameras[$('seedSelect').value];
  if (state.inspectMode) setInspectMode(false);
  Object.assign(state, { selectedClipId: null, playingClip: null, playerMode: 'preview' });
  if (cam && isFileCam(cam) && cam.media) {
    loadVideo(cam.media, 0, `${cam.name} · 起点预览`, false, null, camStartEpoch(cam), 'preview');
    $('playerMetaBadge').textContent = '预览模式 · 点击片段后可核对';
  } else {
    clearVideoPlayer(cam ? `${cam.name} · 暂无本地 MP4 预览` : '当前查看录像');
    state.playerMode = 'preview';
    $('playerMetaBadge').textContent = '预览模式 · 禁审';
  }
  renderWorkspace();
}

/* === 单人参考图裁图弹层（V3 02，P0-04, P1-M, A-19） === */
const CROP_HINT_DEFAULT = '拖动青框可移动位置，拖动四角可调整范围，或在画面空白处重新框选';
const CROP_HINT_WIDE = '检测到横宽图（常见于左右双视图参考图），已默认框选左半区以避开中缝，仍可自由拖动调整';

function defaultCropRect(w, h) {
  if (!w || !h) return { x: 0.25, y: 0.12, w: 0.5, h: 0.76 };
  if (isWideImage(w, h)) return { x: 0.06, y: 0.08, w: 0.38, h: 0.84 };
  const rw = Math.min(0.45, Math.max(0.24, (h * 0.42) / w));
  return { x: Math.max(0.05, (1 - rw) / 2), y: 0.13, w: Math.min(0.9, rw), h: 0.74 };
}

function invalidateCropLoads() {
  const nextGen = ++state.cropDraft.loadGen;
  if (state.cropDraft.activeFileReader) { try { state.cropDraft.activeFileReader.abort(); } catch (_) { /* ignore */ } state.cropDraft.activeFileReader = null; }
  $('cropSourceImg').onload = $('cropSourceImg').onerror = null;
  $('cropApplyBtn').disabled = true;
  return nextGen;
}

function computeCropPixelBox(r, imgW, imgH) {
  const x1 = Math.max(0, Math.min(imgW - 1, Math.round(r.x * imgW)));
  const y1 = Math.max(0, Math.min(imgH - 1, Math.round(r.y * imgH)));
  const x2 = Math.max(x1 + 1, Math.min(imgW, Math.round((r.x + r.w) * imgW)));
  const y2 = Math.max(y1 + 1, Math.min(imgH, Math.round((r.y + r.h) * imgH)));
  return { sx: x1, sy: y1, sw: x2 - x1, sh: y2 - y1 };
}

function loadCommittedUploadIntoCrop(myGen) {
  resetCropDraftVisual();
  if (state.committedRef.sourceMode === 'upload' && state.committedRef.sourceDataUrl) {
    loadCropSourceImage(state.committedRef.sourceDataUrl, state.committedRef.rect ? { ...state.committedRef.rect } : null, Boolean(state.committedRef.fullImage), myGen);
  }
}

function openCropModal(initialTab = null) {
  if ($('openCropModalBtn').disabled) return;
  const myGen = invalidateCropLoads();
  state.cropDraft.open = true;
  state.cropDraft.mode = initialTab || (state.committedRef.sourceDataUrl ? (state.committedRef.sourceMode || 'upload') : 'upload');
  updateCropModalTabs();
  state.cropDraft.mode === 'video' ? captureVideoFrameToCrop() : loadCommittedUploadIntoCrop(myGen);
  $('cropModalBackdrop').hidden = false;
}

function closeCropModal() { invalidateCropLoads(); state.cropDraft.open = false; cropDrag = null; $('cropModalBackdrop').hidden = true; }

function resetCropDraftVisual() {
  Object.assign(state.cropDraft, { sourceDataUrl: '', imgW: 0, imgH: 0, rect: null, fullImage: false, isWideHint: false });
  $('cropFullCheck').checked = false;
  $('cropUploadPrompt').hidden = $('cropPreviewEmpty').hidden = false;
  $('cropUploadPrompt').querySelector('p').textContent = '选择一张包含目标人物的照片，或在上方切换「在录像中框选」';
  $('pickPhotoBtn').hidden = state.cropDraft.mode !== 'upload';
  setHidden(['cropCanvasWrap', 'cropStageHint'], true);
  $('cropStageHint').textContent = CROP_HINT_DEFAULT;
  $('cropStageHint').classList.remove('wide-hint');
  $('cropDimInfo').textContent = '';
  $('cropApplyBtn').disabled = true;
  const c = $('cropPreviewCanvas'); c.getContext('2d').clearRect(0, 0, c.width, c.height);
}

function updateCropModalTabs() {
  const isUp = state.cropDraft.mode === 'upload';
  $('cropTabUpload').classList.toggle('active', isUp); $('cropTabUpload').setAttribute('aria-selected', String(isUp));
  $('cropTabVideo').classList.toggle('active', !isUp); $('cropTabVideo').setAttribute('aria-selected', String(!isUp));
  $('cropRepickBtn').hidden = !isUp; $('cropRefreshFrameBtn').hidden = isUp;
}

function updateCropStageHint() {
  const showWide = Boolean(state.cropDraft.isWideHint && !state.cropDraft.fullImage);
  $('cropStageHint').textContent = showWide ? CROP_HINT_WIDE : CROP_HINT_DEFAULT;
  $('cropStageHint').classList.toggle('wide-hint', showWide);
}

function loadCropSourceImage(dataUrl, presetRect = null, fullImage = false, expectedGen = null) {
  const myGen = expectedGen !== null ? expectedGen : invalidateCropLoads();
  $('cropApplyBtn').disabled = true;
  const img = $('cropSourceImg');
  img.onload = () => {
    if (myGen !== state.cropDraft.loadGen || !state.cropDraft.open) return;
    Object.assign(state.cropDraft, {
      sourceDataUrl: dataUrl, imgW: img.naturalWidth, imgH: img.naturalHeight, fullImage,
      isWideHint: Boolean(isWideImage(img.naturalWidth, img.naturalHeight) && !presetRect && !fullImage),
      rect: fullImage ? { x: 0, y: 0, w: 1, h: 1 } : (presetRect || defaultCropRect(img.naturalWidth, img.naturalHeight)),
    });
    $('cropFullCheck').checked = fullImage;
    $('cropUploadPrompt').hidden = true;
    setHidden(['cropCanvasWrap', 'cropStageHint'], false);
    updateCropStageHint(); renderCropOverlayAndPreview();
  };
  img.onerror = () => {
    if (myGen !== state.cropDraft.loadGen || !state.cropDraft.open) return;
    showError('无法解码所选图片，请更换常见 JPG/PNG/WebP 图片重试');
    resetCropDraftVisual();
  };
  img.src = dataUrl;
}

function waitVideoFrame(v, ms = 2500) {
  if (v.readyState >= 2 && !v.seeking) return Promise.resolve();
  return new Promise(resolve => {
    let settled = false;
    const done = () => { if (settled) return; settled = true; v.removeEventListener('seeked', chk); v.removeEventListener('loadeddata', chk); clearTimeout(tid); resolve(); };
    const chk = () => { if (v.readyState >= 2 && !v.seeking) done(); };
    const tid = setTimeout(done, ms);
    v.addEventListener('seeked', chk); v.addEventListener('loadeddata', chk);
  });
}

async function captureVideoFrameToCrop() {
  const myGen = invalidateCropLoads();
  resetCropDraftVisual();
  const v = $('video');
  const setPrompt = txt => { $('cropUploadPrompt').querySelector('p').textContent = txt; $('pickPhotoBtn').hidden = true; };
  if (!v.getAttribute('src') || !v.videoWidth || !v.videoHeight) { setPrompt('当前播放器尚未加载录像画面。请先在工作台选择带 MP4 录像的机位，或切回「上传照片」。'); return; }
  v.pause();
  if (v.readyState < 2 || v.seeking) { setPrompt('正在等待当前录像帧解码就绪…'); await waitVideoFrame(v, 2500); }
  if (myGen !== state.cropDraft.loadGen || !state.cropDraft.open || state.cropDraft.mode !== 'video') return;
  if (v.readyState < 2 || v.seeking || !v.videoWidth || !v.videoHeight) { setPrompt('录像当前帧尚未解码就绪，请稍候点击「抓取当前录像帧」重试。'); return; }
  const off = document.createElement('canvas');
  off.width = v.videoWidth; off.height = v.videoHeight;
  off.getContext('2d').drawImage(v, 0, 0, off.width, off.height);
  loadCropSourceImage(off.toDataURL('image/jpeg', 0.92), null, false, myGen);
}

function renderCropOverlayAndPreview() {
  const { imgW, imgH, rect } = state.cropDraft;
  if (!imgW || !imgH || !rect) { $('cropApplyBtn').disabled = true; return; }
  Object.assign($('cropRect').style, { left: `${(rect.x * 100).toFixed(3)}%`, top: `${(rect.y * 100).toFixed(3)}%`, width: `${(rect.w * 100).toFixed(3)}%`, height: `${(rect.h * 100).toFixed(3)}%` });
  const { sx, sy, sw, sh } = computeCropPixelBox(rect, imgW, imgH);
  const p = $('cropPreviewCanvas'), sc = Math.min(240 / sw, 208 / sh);
  p.width = Math.max(1, Math.round(sw * sc)); p.height = Math.max(1, Math.round(sh * sc));
  const ctx = p.getContext('2d'); ctx.clearRect(0, 0, p.width, p.height);
  ctx.drawImage($('cropSourceImg'), sx, sy, sw, sh, 0, 0, p.width, p.height);
  $('cropPreviewEmpty').hidden = true;
  const valid = sw >= 8 && sh >= 8;
  $('cropDimInfo').textContent = valid ? `裁切原图尺寸：${sw} × ${sh} px（原图 ${imgW} × ${imgH}）` : `选区过小（${sw} × ${sh} px），请拉大选区以包含目标全身`;
  $('cropDimInfo').classList.toggle('red', !valid);
  $('cropApplyBtn').disabled = !valid;
}

let cropDrag = null;
const cropPoint = e => {
  const b = $('cropOverlay').getBoundingClientRect();
  return b.width && b.height ? [Math.max(0, Math.min(1, (e.clientX - b.left) / b.width)), Math.max(0, Math.min(1, (e.clientY - b.top) / b.height))] : null;
};
on('cropOverlay', 'pointerdown', e => {
  if (!state.cropDraft.sourceDataUrl) return;
  const pt = cropPoint(e); if (!pt) return;
  const handle = e.target.dataset?.handle || null;
  cropDrag = { kind: handle ? 'resize' : (e.target === $('cropRect') ? 'move' : 'draw'), handle, startX: pt[0], startY: pt[1], orig: state.cropDraft.rect ? { ...state.cropDraft.rect } : { x: pt[0], y: pt[1], w: 0, h: 0 } };
  $('cropOverlay').setPointerCapture(e.pointerId);
  e.preventDefault();
});
on('cropOverlay', 'pointermove', e => {
  if (!cropDrag) return;
  const pt = cropPoint(e); if (!pt) return;
  const [px, py] = pt, { kind, handle, startX, startY, orig } = cropDrag, minS = 0.03;
  let next;
  if (kind === 'move') {
    next = { ...orig, x: Math.max(0, Math.min(1 - orig.w, orig.x + px - startX)), y: Math.max(0, Math.min(1 - orig.h, orig.y + py - startY)) };
  } else {
    let [x1, y1, x2, y2] = kind === 'draw' ? [Math.min(startX, px), Math.min(startY, py), Math.max(startX, px), Math.max(startY, py)] : [orig.x, orig.y, orig.x + orig.w, orig.y + orig.h];
    if (kind === 'draw') {
      if (x2 - x1 < minS) { x2 = Math.min(1, x1 + minS); x1 = Math.max(0, x2 - minS); }
      if (y2 - y1 < minS) { y2 = Math.min(1, y1 + minS); y1 = Math.max(0, y2 - minS); }
    } else {
      if (handle.includes('w')) x1 = Math.max(0, Math.min(x2 - minS, px));
      if (handle.includes('e')) x2 = Math.min(1, Math.max(x1 + minS, px));
      if (handle.includes('n')) y1 = Math.max(0, Math.min(y2 - minS, py));
      if (handle.includes('s')) y2 = Math.min(1, Math.max(y1 + minS, py));
    }
    next = { x: x1, y: y1, w: x2 - x1, h: y2 - y1 };
  }
  state.cropDraft.rect = next; state.cropDraft.fullImage = false; $('cropFullCheck').checked = false;
  updateCropStageHint(); renderCropOverlayAndPreview();
});
for (const ev of ['pointerup', 'pointercancel']) on('cropOverlay', ev, () => { cropDrag = null; });
on('cropFullCheck', 'change', e => {
  if (!state.cropDraft.sourceDataUrl) { e.target.checked = false; return; }
  state.cropDraft.fullImage = e.target.checked;
  state.cropDraft.rect = e.target.checked ? { x: 0, y: 0, w: 1, h: 1 } : defaultCropRect(state.cropDraft.imgW, state.cropDraft.imgH);
  updateCropStageHint(); renderCropOverlayAndPreview();
});
on('cropTabUpload', 'click', () => { const g = invalidateCropLoads(); state.cropDraft.mode = 'upload'; updateCropModalTabs(); loadCommittedUploadIntoCrop(g); });
on('cropTabVideo', 'click', () => { state.cropDraft.mode = 'video'; updateCropModalTabs(); captureVideoFrameToCrop(); });
on('pickPhotoBtn', 'click', () => $('photoFileInput').click());
on('cropRepickBtn', 'click', () => $('photoFileInput').click());
on('cropRefreshFrameBtn', 'click', captureVideoFrameToCrop);
on('cropResetRectBtn', 'click', () => { // A-19：统一 >=1.25 宽图阈值
  if (!state.cropDraft.sourceDataUrl) return;
  state.cropDraft.fullImage = false; state.cropDraft.isWideHint = isWideImage(state.cropDraft.imgW, state.cropDraft.imgH);
  $('cropFullCheck').checked = false; state.cropDraft.rect = defaultCropRect(state.cropDraft.imgW, state.cropDraft.imgH);
  updateCropStageHint(); renderCropOverlayAndPreview();
});
on('photoFileInput', 'change', e => {
  const file = e.target.files?.[0]; e.target.value = ''; if (!file) return;
  const myGen = invalidateCropLoads();
  state.cropDraft.mode = 'upload'; updateCropModalTabs(); resetCropDraftVisual();
  $('cropUploadPrompt').querySelector('p').textContent = '正在读取所选照片…'; $('pickPhotoBtn').hidden = true;
  const reader = new FileReader();
  state.cropDraft.activeFileReader = reader;
  reader.onload = () => {
    if (state.cropDraft.activeFileReader === reader) state.cropDraft.activeFileReader = null;
    if (myGen !== state.cropDraft.loadGen || !state.cropDraft.open || state.cropDraft.mode !== 'upload') return;
    loadCropSourceImage(reader.result, null, false, myGen);
  };
  reader.onerror = () => {
    if (state.cropDraft.activeFileReader === reader) state.cropDraft.activeFileReader = null;
    if (myGen !== state.cropDraft.loadGen || !state.cropDraft.open) return;
    resetCropDraftVisual(); showError('读取本地照片失败，请重试');
  };
  reader.readAsDataURL(file);
});
on('cropApplyBtn', 'click', () => {
  const { imgW, imgH, rect, sourceDataUrl, mode, fullImage } = state.cropDraft;
  if (!sourceDataUrl || !rect || !imgW || !imgH) return;
  const { sx, sy, sw, sh } = computeCropPixelBox(rect, imgW, imgH);
  if (sw < 8 || sh < 8) { showError('选区尺寸过小，请框住完整单人目标后再确认'); return; }
  const sc = Math.min(1, 1280 / Math.max(sw, sh)), out = document.createElement('canvas');
  out.width = Math.max(4, Math.round(sw * sc)); out.height = Math.max(4, Math.round(sh * sc));
  out.getContext('2d').drawImage($('cropSourceImg'), sx, sy, sw, sh, 0, 0, out.width, out.height);
  const dataUrl = out.toDataURL('image/jpeg', 0.92);
  if (dataUrl.length > 10_000_000) { showError('裁切图像编码过大，请缩小选区后重试'); return; }
  state.committedRef = { dataUrl, sourceDataUrl, sourceMode: mode, rect: { ...rect }, fullImage };
  syncRefCardUI();
  if (state.snapshot?.status === 'done' && !state.editingConditions) { state.editingConditions = true; renderQueryPanelMode(); }
  closeCropModal();
  showToast(fullImage ? '已确认使用整张单人参考图' : `已确认单人参考裁图（${out.width}×${out.height}）`);
});
on('cropCancelBtn', 'click', closeCropModal);
on('cropCloseBtn', 'click', closeCropModal);
on('openCropModalBtn', 'click', () => openCropModal());
on('refThumbBox', 'click', () => { if (!$('openCropModalBtn').disabled) openCropModal(); });

function syncRefCardUI() {
  const hasRef = Boolean(state.committedRef.dataUrl);
  $('refPreviewImg').hidden = !hasRef; $('refEmptyText').hidden = hasRef;
  if (hasRef) $('refPreviewImg').src = state.committedRef.dataUrl;
  $('refStatusLabel').textContent = hasRef ? (state.committedRef.fullImage ? '整图单人已确认' : '单人裁图已确认') : '仅提交单人裁区';
  $('openCropModalLabel').textContent = hasRef ? '更换参考' : '选择参考';
}

/* === 播放器、离散跟踪框与倍速控制（V3 01 & V3 03，P0-B, P1-L） === */
const video = $('video');

function isClipAligned(clip) {
  if (!clip || state.playerMode !== 'clip' || state.playingClip?.id !== clip.id) return false;
  if (state.loadedMediaKey !== clip.media || state.loadedClipId !== clip.id) return false;
  return Number.isFinite(state.playbackOrigin) && Math.abs(state.playbackOrigin - (clip.start - clip.seek)) <= 1e-3;
}

function nearestBoxIdx(boxes, origin, targetEpoch) {
  let bestIdx = -1, bestDiff = Infinity;
  for (let i = 0; i < boxes.length; i++) {
    const diff = Math.abs((origin + boxes[i][0]) - targetEpoch);
    if (diff < bestDiff) { bestDiff = diff; bestIdx = i; }
  }
  return bestDiff <= 0.25 ? bestIdx : -1;
}

function getAlertBoxIndexMap(clip) {
  const map = new Map(), boxes = clip?.boxes || [];
  if (!boxes.length) return map;
  const origin = clip.start - clip.seek, alerts = clip?.alerts || [];
  const items = alerts.length ? alerts : (clip.edge != null ? [{ time: clip.edge, kind: clip.edge_kind === 'occluded' ? 'occluded' : 'direct', targets: [] }] : []);
  for (const a of items) { const idx = nearestBoxIdx(boxes, origin, a.time); if (idx >= 0) map.set(idx, a); }
  return map;
}

function clearVideoPlayer(title = '当前查看录像') {
  ++state.mediaLoadGen;
  Object.assign(state, { playerMode: 'idle', playingClip: null, loadedMediaKey: null, loadedClipId: null, playbackOrigin: 0, mediaReady: false });
  video.onloadedmetadata = null; video.pause(); video.removeAttribute('src'); video.load();
  $('viewTitle').textContent = title; $('videoPlaceholder').hidden = false;
  setHidden(['trackBox', 'edgeNotice', 'overviewPlayhead', 'rulerPlayhead'], true);
  $('wbClockText').textContent = '00.00 / 00.00'; $('insClockText').textContent = '片内 00.00 / 00.00';
  $('wbScrub').value = 0; $('wbTogglePlayBtn').textContent = $('insTogglePlayBtn').textContent = '▶ 播放';
}

function loadVideo(mediaKey, seekSec, title, autoplay, clip, origin, mode = null) {
  const loadGen = ++state.mediaLoadGen;
  state.playerMode = mode || (clip ? 'clip' : 'preview');
  state.playingClip = state.playerMode === 'clip' ? (clip || null) : null;
  state.loadedMediaKey = mediaKey || null; state.loadedClipId = state.playingClip?.id || null;
  state.playbackOrigin = Number.isFinite(origin) ? origin : 0; state.mediaReady = false;
  setHidden(['trackBox', 'edgeNotice', 'videoPlaceholder'], true);
  $('viewTitle').textContent = title; video.onloadedmetadata = null; video.pause();
  const url = safeMediaUrl(mediaKey), targetTime = Math.max(0, Number.isFinite(seekSec) ? seekSec : 0);
  const applySeek = () => {
    if (loadGen !== state.mediaLoadGen) return;
    const clamped = video.duration > 0 ? Math.min(targetTime, Math.max(0, video.duration - 0.02)) : targetTime;
    video.playbackRate = state.playbackRate;
    if (Math.abs((video.currentTime || 0) - clamped) > 0.015) video.currentTime = clamped;
    if (!video.seeking && video.readyState >= 2) state.mediaReady = true;
    paintPlayback();
    if (state.inspectMode) renderInspectRuler();
    if (autoplay) video.play().catch(() => paintPlayback());
  };
  if (video.getAttribute('src') === url && video.readyState >= 1) applySeek();
  else { video.onloadedmetadata = () => { video.onloadedmetadata = null; applySeek(); }; video.src = url; }
}

function setPlaybackRate(rate) {
  state.playbackRate = rate; video.playbackRate = rate; $('wbRateBtn').textContent = `${rate}×`;
  for (const b of document.querySelectorAll('.rate-btn')) b.classList.toggle('active', Number(b.dataset.rate) === rate);
}
on('wbRateBtn', 'click', () => setPlaybackRate(RATES[(RATES.indexOf(state.playbackRate) + 1) % RATES.length]));
for (const b of document.querySelectorAll('.rate-btn')) b.addEventListener('click', () => setPlaybackRate(Number(b.dataset.rate)));

function toggleVideoPlay() {
  if (!video.getAttribute('src')) { showToast('请先选择一段已绑定 MP4 的录像'); return; }
  if (video.paused) { video.playbackRate = state.playbackRate; video.play().catch(() => showError('浏览器阻止了播放或录像格式无法解码')); }
  else video.pause();
}
on('wbTogglePlayBtn', 'click', toggleVideoPlay);
on('insTogglePlayBtn', 'click', toggleVideoPlay);
on('wbScrub', 'input', () => { if (video.duration > 0) { video.currentTime = (video.duration * Number($('wbScrub').value)) / 1000; paintPlayback(); } });
on('insRewind2Btn', 'click', () => { if (video.getAttribute('src')) { video.currentTime = Math.max(0, video.currentTime - 2); paintPlayback(); } });
on('insToggleBoxBtn', 'click', () => {
  state.showTrackBox = !state.showTrackBox;
  const b = $('insToggleBoxBtn');
  b.setAttribute('aria-pressed', String(state.showTrackBox));
  b.textContent = state.showTrackBox ? '显示框（已开启）' : '显示框（已隐藏）';
  b.classList.toggle('btn-outline-cyan', state.showTrackBox);
  b.classList.toggle('btn-overlay', !state.showTrackBox);
  paintPlayback();
});

function jumpSampleBox(delta) {
  const boxes = state.playingClip?.boxes || [];
  if (!boxes.length) { showToast('当前片段无离散框采样点'); return; }
  video.pause();
  const cur = video.currentTime;
  const idx = delta < 0 ? boxes.findLastIndex(b => b[0] < cur - 0.02) : boxes.findIndex(b => b[0] > cur + 0.02);
  video.currentTime = boxes[idx >= 0 ? idx : (delta < 0 ? 0 : boxes.length - 1)][0];
  paintPlayback();
}
on('insPrevPointBtn', 'click', () => jumpSampleBox(-1));
on('insNextPointBtn', 'click', () => jumpSampleBox(1));

function paintPlayback(frameMeta = null) {
  const t = Number.isFinite(frameMeta?.mediaTime) ? frameMeta.mediaTime : (Number.isFinite(video.currentTime) ? video.currentTime : 0);
  const dur = Number.isFinite(video.duration) && video.duration > 0 ? video.duration : 0;
  const clip = state.playerMode === 'clip' && isClipAligned(state.playingClip) ? state.playingClip : null;
  const camMap = getJobCamMap();
  if (video.readyState >= 2 && !video.seeking && video.getAttribute('src')) state.mediaReady = true;

  // 1. 离散跟踪框（未对齐/seeking/超出末采样点留空不插值）
  const boxes = clip?.boxes || [];
  let activeBox = null, activeBoxIdx = -1;
  for (let i = boxes.length - 1; i >= 0; i--) { if (boxes[i][0] <= t + 0.015) { activeBox = boxes[i]; activeBoxIdx = i; break; } }
  const lastBoxTime = boxes.length ? boxes[boxes.length - 1][0] : -Infinity;
  const withinWin = Boolean(clip && state.mediaReady && !video.seeking && video.readyState >= 2 && activeBox && (t - activeBox[0]) <= 0.34 && t <= lastBoxTime + 0.05);
  const tb = $('trackBox');
  if (state.showTrackBox && withinWin && video.videoWidth > 0 && video.clientWidth > 0) {
    const ratio = Math.min(video.clientWidth / video.videoWidth, video.clientHeight / video.videoHeight);
    const dw = ratio * video.videoWidth, dh = ratio * video.videoHeight, ox = (video.clientWidth - dw) / 2, oy = (video.clientHeight - dh) / 2;
    const [, x1, y1, x2, y2] = activeBox;
    Object.assign(tb.style, { left: `${ox + x1 * dw}px`, top: `${oy + y1 * dh}px`, width: `${Math.max(2, (x2 - x1) * dw)}px`, height: `${Math.max(2, (y2 - y1) * dh)}px` });
    tb.classList.toggle('edge-right', x2 > 0.76); tb.classList.toggle('edge-top', y1 < 0.08);
    const boxLabel = $('trackBoxLabel');
    boxLabel.textContent = `跟踪框 · ${REVIEW_LABELS[clipStatus(state.snapshot, clip.id)] || '待核对'}`;
    boxLabel.hidden = !state.inspectMode;
    tb.hidden = false;
  } else tb.hidden = true;

  // 2. 出口触发徽章（P1-L：严格按 alert.time / clip.edge 对齐；P2-6：精查态遮挡徽章紧凑显示）
  const nowEpoch = state.playbackOrigin + t, en = $('edgeNotice');
  if (clip && state.mediaReady && !video.seeking) {
    const alerts = clip.alerts || [];
    let trig = null;
    for (let i = alerts.length - 1; i >= 0; i--) { if (alerts[i].time <= nowEpoch + 0.02 && nowEpoch - alerts[i].time <= 2.5) { trig = alerts[i]; break; } }
    if (!trig && !alerts.length && clip.edge != null && clip.edge <= nowEpoch + 0.02 && nowEpoch - clip.edge <= 2.5) {
      const nbs = camMap[clip.camera]?.neighbors || [];
      trig = { time: clip.edge, kind: clip.edge_kind === 'occluded' ? 'occluded' : 'direct', targets: nbs.map(nid => camMap[nid]?.name || nid), target_ids: nbs };
    }
    if (trig) {
      const isOcc = trig.kind === 'occluded';
      en.classList.toggle('occluded', isOcc);
      if (state.inspectMode && isOcc) {
        en.textContent = '◇ 遮挡推断';
      } else {
        const tStr = trig.targets?.length ? `已触发 ${trig.targets.map((n, i) => (trig.target_ids?.[i] ? getCamCodeById(trig.target_ids[i], camMap) : n)).join('、')}` : '无出向邻接';
        en.textContent = `${isOcc ? '◇ 遮挡推断' : '● 触边'} · ${tStr}`;
      }
      en.hidden = false;
    } else if (state.inspectMode && clip.edge_kind === 'occluded') {
      en.classList.add('occluded'); en.textContent = '◇ 遮挡推断'; en.hidden = false;
    } else en.hidden = true;
  } else en.hidden = true;

  // 3. 播放时间与控制条
  const clk = `${fmtSec2(t)} / ${fmtSec2(dur)}`;
  $('wbClockText').textContent = clk; $('insClockText').textContent = `片内 ${clk}`;
  if (dur > 0) $('wbScrub').value = String(Math.round((t / dur) * 1000));
  $('wbTogglePlayBtn').textContent = $('insTogglePlayBtn').textContent = video.paused ? '▶ 播放' : '⏸ 暂停';
  if (clip && !state.inspectMode) {
    const gIdx = findClipGroupIndex(clip.id), meta = parseClipCamMeta(clip);
    $('viewTitle').textContent = `${fmtCamTitle(meta)} ${meta.code} · ${fmtClock(nowEpoch, true)}`;
    $('playerMetaBadge').textContent = gIdx >= 0 ? `16:9 原生画幅 · 第 ${gIdx + 1} 组` : '16:9 原生画幅 · 已排除';
  }

  // 4. 总览与精查播放头
  const ovHead = $('overviewPlayhead'), ob = state._overviewBounds;
  if (clip && state.snapshot && ob && ob.max > ob.min && nowEpoch >= ob.min && nowEpoch <= ob.max) {
    ovHead.style.left = `${((nowEpoch - ob.min) / (ob.max - ob.min) * 100).toFixed(3)}%`; ovHead.hidden = false;
  } else ovHead.hidden = true;

  if (state.inspectMode && clip) {
    const rHead = $('rulerPlayhead'), rb = state._rulerBounds, ws = rb ? rb.start : 0, we = rb ? rb.end : dur;
    if (we > ws && t >= ws - 0.05 && t <= we + 0.05) {
      rHead.style.left = `${Math.min(100, Math.max(0, ((t - ws) / (we - ws)) * 100)).toFixed(3)}%`; rHead.hidden = false;
    } else rHead.hidden = true;
    const info = $('rulerActiveInfo');
    if (withinWin && activeBoxIdx >= 0) {
      const mA = getAlertBoxIndexMap(clip).get(activeBoxIdx);
      info.textContent = `第 ${activeBoxIdx + 1} 点 · ${fmtSec2(activeBox[0])}s${mA ? (mA.kind === 'occluded' ? ' ◇ 遮挡推断' : ' ● 触边') : ''}`;
      info.className = `tick tabular-nums ${mA?.kind === 'occluded' ? 'amber' : 'cyan'}`;
    } else {
      info.textContent = boxes.length ? `${fmtSec2(t)}s · 无框（不插值）` : '无框采样数据';
      info.className = 'tick muted tabular-nums';
    }
    for (const tk of $('sampleTicksLayer').children) tk.classList.toggle('active', withinWin && Number(tk.dataset.idx) === activeBoxIdx);

    // P2-6：4 张代表性采样缩略图随当前播放时间动态高亮最接近采样点
    const samples = (clip.samples || []).slice(0, 4);
    if (samples.length) {
      let nearIdx = 0, nearDist = Infinity;
      for (let i = 0; i < samples.length; i++) {
        const st = Number(samples[i].time), d = Number.isFinite(st) ? Math.abs(st - t) : Infinity;
        if (d < nearDist) { nearDist = d; nearIdx = i; }
      }
      if (nearIdx !== state.inspectSampleIdx) {
        state.inspectSampleIdx = nearIdx;
        if (isSafeImgSrc(samples[nearIdx]?.image)) $('inspectClipImg').src = samples[nearIdx].image;
      }
      for (const b of $('inspectSamplesGrid').children) {
        const bi = Number(b.dataset.sampleIdx);
        if (Number.isNaN(bi)) continue;
        const cur = bi === nearIdx;
        b.classList.toggle('active', cur);
        const lbl = b.querySelector('span');
        if (lbl) lbl.className = `micro ${cur ? 'cyan' : 'muted'}`;
      }
    }
  }
}

for (const ev of ['timeupdate', 'seeked', 'loadeddata', 'pause', 'play', 'emptied']) video.addEventListener(ev, () => paintPlayback());
new ResizeObserver(() => paintPlayback()).observe(video);
video.addEventListener('error', () => { if (video.getAttribute('src')) showError('无法播放此录像文件，请检查 MP4 编码格式或确认文件存在'); });
if (typeof video.requestVideoFrameCallback === 'function') {
  const tick = (_n, meta) => { paintPlayback(meta); video.requestVideoFrameCallback(tick); };
  video.requestVideoFrameCallback(tick);
}

/* === 任务生命周期、渐进退避轮询与快照拉取（P0-A/B/D, P1-F/G/I, H8, H12） === */
function stopPolling() {
  if (state.pollTimer) { clearTimeout(state.pollTimer); state.pollTimer = null; }
  if (state.elapsedTimer) { clearInterval(state.elapsedTimer); state.elapsedTimer = null; }
}

function setRunningUI(running) {
  state.searchRunning = Boolean(running);
  $('searchSubmitBtn').disabled = $('openCropModalBtn').disabled = $('seedSelect').disabled = $('thresholdInput').disabled = running;
  $('searchSubmitBtn').textContent = running ? '正在查找…' : '开始查找';
  $('refThumbBox').classList.toggle('disabled', running);
  $('refThumbBox').setAttribute('aria-disabled', String(running));
  const lockedWin = running || (state.snapshot?.status === 'done' && !state.editingConditions);
  $('winFullBtn').disabled = $('winCustomBtn').disabled = lockedWin;
}

function startElapsedClock() {
  if (state.elapsedTimer) clearInterval(state.elapsedTimer);
  state.elapsedTimer = setInterval(() => { if (state.summaryState?.status === 'running') renderSummaryBar(); }, 1000);
}

function resetJobState(playerTitle, { hydrateQuery = false, activeJobId = null } = {}) {
  const myGen = ++state.jobGen;
  stopPolling();
  Object.assign(state, {
    reviewInFlightGen: null, fullSnapshotFailed: null, activeJobId, shouldHydrateQuery: hydrateQuery,
    snapshot: null, summaryState: null, selectedClipId: null, inspectMode: false, lastReviewFeedback: null,
    rerankMode: 'none', summaryFailCount: 0, fullSnapshotFailCount: 0, pollAttempt: 0,
  });
  state.rerankReqSeq++;
  state.expandedBreaks.clear();
  syncRerankToggleUI(); setInspectMode(false); clearVideoPlayer(playerTitle); setRunningUI(true);
  return myGen;
}

function handleJobNotFound() {
  stopPolling(); setRunningUI(false);
  Object.assign(state, { activeJobId: null, summaryState: null, fullSnapshotFailed: null, editingConditions: true });
  history.replaceState(null, '', '#');
  showError('该查找任务已过期或服务已重启（JOB_NOT_FOUND），请重新创建查找');
  safeRenderWorkspace();
}

const nextPollDelayMs = () => POLL_BACKOFF_MS[Math.min(++state.pollAttempt, POLL_BACKOFF_MS.length - 1)];

async function executeSearch(params, replaceActive = false) {
  const { seed, image, entryMode, start, end, threshold, cameras } = params;
  const myGen = resetJobState('正在准备查找任务…', { hydrateQuery: false, activeJobId: null });
  renderWorkspace();
  const body = { camera: seed, image, start, end, threshold, entry_mode: entryMode, ...(replaceActive ? { replace_active: true } : {}) };
  try {
    const res = await api('/api/search', body);
    if (isStaleJob(myGen)) return;
    cacheJobRef(res.id, image);
    freezeJobCameraMeta(res.id, cameras);
    Object.assign(state, { activeJobId: res.id, runningStartMs: Date.now(), editingConditions: false });
    history.replaceState(null, '', '#' + res.id);
    startElapsedClock();
    pollJobSummary(res.id, myGen);
  } catch (err) {
    if (isStaleJob(myGen)) return;
    setRunningUI(false);
    if (err instanceof ApiClientError && (err.code === 'JOB_BUSY' || err.status === 409)) {
      const busyId = err.data?.active_job_id;
      showError(`${err.message}（JOB_BUSY）`, busyId ? '查看运行中任务' : null, busyId ? () => attachToJob(busyId) : null, '取消旧任务并立即重查', () => executeSearch(params, true));
    } else showError(formatApiError(err, '创建查找任务失败'));
    renderWorkspace();
  }
}

on('searchForm', 'submit', e => {
  e.preventDefault(); clearError();
  const seed = $('seedSelect').value, seedCam = state.cameras[seed];
  if (!seed || !seedCam) return showError('请先在「摄像头管理」中配置起点摄像头');
  if (!state.committedRef.dataUrl) return showError('请先选择并确认单人参考裁图，再开始查找', '打开单人裁图', () => openCropModal());

  let start, end;
  if (isRtspCam(seedCam) && state.windowMode === 'full') {
    const lw = computeFullWindow(seed);
    start = lw.start; end = lw.end;
    $('startInput').value = toLocalInputValue(start); $('endInput').value = toLocalInputValue(end);
    syncWindowControls(false);
  } else {
    start = parseLocalInputValue($('startInput').value); end = parseLocalInputValue($('endInput').value);
  }
  const threshold = Number($('thresholdInput').value);
  if (!Number.isFinite(start) || !Number.isFinite(end) || start < 0 || end <= start) return showError('请检查查询起止时间：结束时间必须晚于开始时间');
  if (end - start > 86400) return showError('单次查询时间跨度不能超过 24 小时，请切至「自定义」缩短时窗');
  if (isRtspCam(seedCam) && end < Math.floor(Date.now() / 1000) - 5) return showError('RTSP 实时源不支持历史时段查询，请切换「当前实时窗」或调整结束时间至当前时段');
  if (!Number.isFinite(threshold) || threshold < 0.05 || threshold > 0.99) return showError('相似度阈值必须在 0.05 到 0.99 之间');

  executeSearch({
    seed, image: state.committedRef.dataUrl, entryMode: state.committedRef.sourceMode === 'video' ? 'camera' : 'photo',
    start, end, threshold, cameras: structuredClone(state.cameras),
  }, false);
});
on('editCondBtn', 'click', () => { state.editingConditions = true; renderQueryPanelMode(); syncWindowControls(false); });

function attachToJob(jobId) {
  clearError();
  const myGen = resetJobState('正在加载任务结果…', { hydrateQuery: true, activeJobId: jobId });
  state.runningStartMs = Date.now();
  history.replaceState(null, '', '#' + jobId);
  startElapsedClock();
  pollJobSummary(jobId, myGen);
}
const safeRenderWorkspace = () => { try { renderWorkspace(); } catch (err) { showError(`界面渲染异常：${err?.message || '未知错误'}`); } };

async function pollJobSummary(jobId, myGen) {
  if (isStaleJob(myGen, jobId)) return;
  let summary;
  try {
    summary = await api(`/api/job/${jobId}?view=summary`, undefined, { timeoutMs: 15000 });
    if (isStaleJob(myGen, jobId)) return;
  } catch (err) {
    if (isStaleJob(myGen, jobId)) return;
    if (err instanceof ApiClientError && err.status === 404) return handleJobNotFound();
    if (++state.summaryFailCount <= MAX_SUMMARY_FAILS) {
      state.pollTimer = setTimeout(() => pollJobSummary(jobId, myGen), 1000 * state.summaryFailCount);
    } else {
      stopPolling(); setRunningUI(false);
      showError(`获取任务进度中断：${formatApiError(err)}`, '恢复轮询', () => {
        if (isStaleJob(myGen, jobId)) return;
        state.summaryFailCount = state.pollAttempt = 0; setRunningUI(true); startElapsedClock(); pollJobSummary(jobId, myGen);
      });
    }
    return;
  }
  if (summary.id && summary.id !== jobId) return;
  if (state.summaryState?.id === jobId && summary.revision < state.summaryState.revision) {
    if (state.summaryState.status === 'running') state.pollTimer = setTimeout(() => pollJobSummary(jobId, myGen), nextPollDelayMs());
    return;
  }
  state.summaryFailCount = 0; state.summaryState = summary;
  freezeJobCameraMeta(jobId, state.cameras);
  if (summary.status === 'running') {
    setLogsExpanded(true); safeRenderWorkspace();
    state.pollTimer = setTimeout(() => pollJobSummary(jobId, myGen), nextPollDelayMs());
    return;
  }
  stopPolling(); setRunningUI(false);
  if (summary.status === 'error') {
    state.editingConditions = true;
    showError(`${summary.error || '查找任务执行失败'}${summary.code ? `（${summary.code}）` : ''}`);
    return safeRenderWorkspace();
  }
  state.fullSnapshotFailCount = 0; state.fullSnapshotFailed = null;
  pollFullSnapshot(jobId, myGen, true, Boolean(state.shouldHydrateQuery));
}

async function pollFullSnapshot(jobId, myGen, autoOpenClip = true, hydrateQuery = false) {
  if (isStaleJob(myGen, jobId)) return;
  try {
    await fetchFullSnapshot(jobId, myGen, autoOpenClip, hydrateQuery);
    if (isStaleJob(myGen, jobId)) return;
    state.fullSnapshotFailCount = 0; state.fullSnapshotFailed = null; state.shouldHydrateQuery = false;
    clearError(); safeRenderWorkspace();
  } catch (err) {
    if (isStaleJob(myGen, jobId)) return;
    if (err instanceof ApiClientError && err.status === 404) return handleJobNotFound();
    if (++state.fullSnapshotFailCount <= MAX_FULL_SNAPSHOT_FAILS) {
      state.fullSnapshotFailed = null; safeRenderWorkspace();
      state.pollTimer = setTimeout(() => pollFullSnapshot(jobId, myGen, autoOpenClip, hydrateQuery), 1000 * state.fullSnapshotFailCount);
    } else {
      stopPolling(); setRunningUI(false);
      const message = formatApiError(err, '拉取完整结果失败');
      state.fullSnapshotFailed = { jobId, myGen, autoOpenClip, hydrateQuery, message };
      showError(`任务已完成，但拉取完整结果失败：${message}`, '重试拉取结果', () => {
        if (isStaleJob(myGen, jobId)) return;
        state.fullSnapshotFailCount = 0; state.fullSnapshotFailed = null; safeRenderWorkspace();
        pollFullSnapshot(jobId, myGen, autoOpenClip, hydrateQuery);
      });
      safeRenderWorkspace();
    }
  }
}

async function fetchFullSnapshot(jobId, myGen, autoOpenClip = false, hydrateQuery = false) {
  const requestedMode = state.rerankMode === 'feedback' ? 'feedback' : 'none';
  const reqSeq = ++state.rerankReqSeq;
  const full = await api(`/api/job/${jobId}${requestedMode === 'feedback' ? '?rerank=feedback' : ''}`, undefined, { timeoutMs: 20000 });
  if (isStaleJob(myGen, jobId)) return null;
  if (reqSeq !== state.rerankReqSeq || requestedMode !== state.rerankMode) return null;
  if (full.id && full.id !== jobId) throw new ApiClientError(0, 'INVALID_RESPONSE', '服务端返回了不匹配的任务快照');
  if (state.snapshot?.id === jobId && full.revision < state.snapshot.revision) return state.snapshot;
  if (state.lastReviewFeedback && (state.lastReviewFeedback.jobId !== jobId || state.lastReviewFeedback.boundRevision !== full.revision)) state.lastReviewFeedback = null;

  freezeJobCameraMeta(jobId, state.cameras, full);
  state.snapshot = state.summaryState = full;
  setLogsExpanded(false);

  if (hydrateQuery && full.query && !state.userEditedWindow) {
    if (state.cameras[full.query.camera]) $('seedSelect').value = full.query.camera;
    $('thresholdInput').value = String(full.query.threshold);
    $('startInput').value = toLocalInputValue(full.query.start);
    $('endInput').value = toLocalInputValue(full.query.end);
    const fw = computeFullWindow(full.query.camera);
    state.windowMode = (fw.mode === 'file' && Math.abs(full.query.start - fw.start) <= 1 && Math.abs(full.query.end - fw.end) <= 1) ? 'full' : 'custom';
    syncWindowControls(false);
  }
  if (autoOpenClip) {
    if (full.clips.length) { const p = full.clips.find(c => clipStatus(full, c.id) !== 'excluded') || full.clips[0]; openClip(p, p.start, false); }
    else { state.selectedClipId = null; previewSeedCamera(); }
  } else if (state.selectedClipId && state.playerMode === 'clip') {
    const still = full.clips.find(c => c.id === state.selectedClipId);
    if (still && state.loadedClipId === still.id && state.loadedMediaKey === still.media) state.playingClip = still;
  }
  safeRenderWorkspace();
  return full;
}

/* === 审核提交与 409/428 冲突保护（P0-C/D） === */
function showReviewRefreshError(jobId, myGen, prefix, err) {
  showError(`${prefix}：${formatApiError(err)}`, '重试刷新', () => {
    if (isStaleJob(myGen, jobId)) return;
    fetchFullSnapshot(jobId, myGen, false).catch(e => { if (!isStaleJob(myGen, jobId)) showError(formatApiError(e)); });
  });
}

async function submitReview(boundJobId, boundClipId, decision, boundRevision) {
  if (isReviewInFlight()) return;
  if (isPreviewMode()) return showError('当前处于机位预览模式，请先在队列或时间轴选中目标片段后再核对');
  if (!state.snapshot || state.snapshot.id !== boundJobId || state.snapshot.status !== 'done') return showError('当前任务未处于可审核的完成状态');
  if (!Number.isInteger(boundRevision)) return showError('审核版本号缺失或无效，请刷新任务结果后重试');

  const myGen = state.jobGen, prevSnap = state.snapshot, targetClip = prevSnap.clips.find(c => c.id === boundClipId);
  if (!targetClip) return;
  const prevDec = clipStatus(prevSnap, boundClipId), prevGIdx = findClipGroupIndex(boundClipId, prevSnap);
  const prevGCount = prevGIdx >= 0 ? prevSnap.nodes[prevGIdx].clips.length : 0;

  state.reviewInFlightGen = myGen; clearError(); safeRenderWorkspace();
  let postRes;
  try {
    postRes = await api('/api/review', { job: boundJobId, clip: boundClipId, decision, expected_revision: boundRevision });
    if (isStaleJob(myGen, boundJobId)) { if (state.reviewInFlightGen === myGen) state.reviewInFlightGen = null; return; }
  } catch (err) {
    if (state.reviewInFlightGen === myGen) state.reviewInFlightGen = null;
    if (isStaleJob(myGen, boundJobId)) return;
    if (err instanceof ApiClientError && (err.code === 'REVISION_CONFLICT' || err.status === 409 || err.status === 428)) {
      state.lastReviewFeedback = null; safeRenderWorkspace();
      showError(`审核版本冲突${err.data?.current_revision !== undefined ? `（服务端最新 rev ${err.data.current_revision}）` : ''}，正在刷新最新结果…`);
      try {
        const fresh = await fetchFullSnapshot(boundJobId, myGen, false);
        if (isStaleJob(myGen, boundJobId)) return;
        if (fresh) {
          const code = getCamCodeById(targetClip.camera, getJobCamMap(boundJobId)) || targetClip.name;
          showError(`审核版本冲突，已同步至 rev ${fresh.revision}：${code} 当前为「${REVIEW_LABELS[clipStatus(fresh, boundClipId)]}」，请核对后再操作`);
        }
      } catch (rErr) {
        if (isStaleJob(myGen, boundJobId)) return;
        showReviewRefreshError(boundJobId, myGen, '版本冲突后刷新失败', rErr);
      }
      return;
    }
    showError(formatApiError(err, '提交审核决策失败')); return safeRenderWorkspace();
  }

  const writtenRev = Number.isInteger(postRes?.revision) ? postRes.revision : null;
  try {
    const fresh = await fetchFullSnapshot(boundJobId, myGen, false);
    if (state.reviewInFlightGen === myGen) state.reviewInFlightGen = null;
    if (isStaleJob(myGen, boundJobId) || !fresh) return;
    const camMap = getJobCamMap(boundJobId), code = getCamCodeById(targetClip.camera, camMap) || targetClip.name, actual = clipStatus(fresh, boundClipId);
    if (writtenRev === null || fresh.revision !== writtenRev || actual !== decision) {
      state.lastReviewFeedback = null;
      showError(`你的操作（${REVIEW_LABELS[decision]}，写入 rev ${writtenRev ?? '?'}）已被更新至 rev ${fresh.revision}：${code} 当前实际状态为「${REVIEW_LABELS[actual]}」，旧撤回已失效，请核对最新结果`);
      return safeRenderWorkspace();
    }
    const actLbl = { confirmed: '已确认', excluded: '已排除', pending: '已撤回' }[decision];
    const parts = [`${actLbl} ${code}（rev ${writtenRev} 已同步）`];
    if (prevGIdx >= 0 && decision === 'excluded') {
      const same = fresh.nodes.find(n => n.clips.some(c => prevSnap.nodes[prevGIdx].clips.some(oc => oc.id === c.id)));
      parts.push(`第 ${prevGIdx + 1} 组 ${prevGCount} → ${same ? same.clips.length : 0} 段`);
    } else if (decision === 'pending' && prevDec === 'excluded') parts.push(`共 ${fresh.nodes.length} 组有效节点`);
    const pL = prevSnap.last, nL = fresh.last;
    if (!nL) parts.push('全部候选已排除');
    else if (!pL || pL.id !== nL.id) parts.push(`最后出现变更：${pL ? `${getCamCodeById(pL.camera, camMap)} ${fmtClock(pL.end)}` : '无'} → ${getCamCodeById(nL.camera, camMap)} ${fmtClock(nL.end)}`);
    else parts.push(`最后出现仍为 ${getCamCodeById(nL.camera, camMap)} ${fmtClock(nL.end)}`);

    state.lastReviewFeedback = { jobId: boundJobId, text: parts.join(' · '), undoClipId: boundClipId, undoDecision: prevDec, boundRevision: writtenRev };
    safeRenderWorkspace(); showToast(`${actLbl} ${code}（rev ${writtenRev}）`);
  } catch (rErr) {
    if (state.reviewInFlightGen === myGen) state.reviewInFlightGen = null;
    if (isStaleJob(myGen, boundJobId)) return;
    state.lastReviewFeedback = null; showReviewRefreshError(boundJobId, myGen, '审核已提交，但拉取最新快照失败', rErr); safeRenderWorkspace();
  }
}

/* === 片段选中、精查切换与工作台总渲染（V3 01 & V3 03） === */
function openClip(clip, atEpoch = null, autoplay = false) {
  if (!clip) return;
  state.selectedClipId = clip.id; state.inspectSampleIdx = 0; state._scrollSelectedQueueCard = true;
  const origin = clip.start - clip.seek, seekSec = atEpoch !== null ? Math.max(0, atEpoch - origin) : Math.max(0, clip.seek), meta = parseClipCamMeta(clip);
  loadVideo(clip.media, seekSec, `${fmtCamTitle(meta)} ${meta.code} · ${fmtClock(origin + seekSec, true)}`, autoplay, clip, origin, 'clip');
  safeRenderWorkspace();
}

function setInspectMode(enabled) {
  if (enabled) {
    const clip = getSelectedClip();
    if (!state.snapshot || !clip) return;
    if (!isClipAligned(clip)) {
      const meta = parseClipCamMeta(clip);
      loadVideo(clip.media, Math.max(0, clip.seek), `${fmtCamTitle(meta)} ${meta.code} · ${fmtClock(clip.start, true)}`, false, clip, clip.start - clip.seek, 'clip');
    }
  }
  state.inspectMode = Boolean(enabled);
  $('workView').classList.toggle('mode-inspect', state.inspectMode);
  $('workView').classList.toggle('mode-workbench', !state.inspectMode);
  setHidden(['inspectHeader', 'inspectControlsWrap', 'inspectSidebar', 'inspectBottomBar'], !state.inspectMode);
  if (state.inspectMode) renderInspectView();
  paintPlayback();
}
on('enterInspectBtn', 'click', () => setInspectMode(true));
on('backToWorkbenchBtn', 'click', () => setInspectMode(false));

const findClipGroupIndex = (id, snap = state.snapshot) => (snap?.nodes ? snap.nodes.findIndex(n => n.clips.some(c => c.id === id)) : -1);
const getSelectedClip = () => (state.snapshot && state.selectedClipId ? (state.snapshot.clips.find(c => c.id === state.selectedClipId) || null) : null);

function renderWorkspace() {
  renderQueryPanelMode(); renderSummaryBar(); renderQueue(); renderTimeline(); renderLogs();
  $('enterInspectBtn').disabled = !(Boolean(getSelectedClip()) && !isPreviewMode());
  if (state.inspectMode) renderInspectView();
}

function renderQueryPanelMode() {
  const snap = state.snapshot, compact = snap?.status === 'done' && !state.editingConditions;
  $('queryPanel').classList.toggle('is-readonly', compact);
  $('queryPanelTitle').textContent = compact ? '查询条件' : '创建查找';
  $('searchSubmitBtn').hidden = compact; $('editCondBtn').hidden = !compact;
  $('seedSelect').hidden = compact; $('seedReadonlyPill').hidden = !compact;
  $('thresholdInput').hidden = compact; $('thresholdReadonlyPill').hidden = !compact;
  $('winFullBtn').disabled = $('winCustomBtn').disabled = compact || state.searchRunning;
  if (compact) {
    const camMap = getJobCamMap(snap?.id), seedId = snap?.query?.camera || $('seedSelect').value, cam = camMap[seedId] || state.cameras[seedId];
    const pill = $('seedReadonlyPill'); pill.replaceChildren();
    if (cam) {
      const m = parseCamLabel(cam, Math.max(0, getCamIndex(seedId, camMap)));
      pill.append(`${m.floor ? m.floor + '-' : ''}${m.title} `, h('span', { class: 'mono cyan' }, m.code));
      pill.title = cam.name || m.code;
    } else { pill.textContent = seedId || '--'; pill.title = ''; }
    $('seedShortBadge').textContent = seedId ? `${getCamCodeById(seedId, camMap)} 起点` : '';
    const th = Number.isFinite(snap?.query?.threshold) ? snap.query.threshold : Number($('thresholdInput').value);
    $('thresholdReadonlyPill').textContent = Number.isFinite(th) ? (Math.round(th * 100) === th * 100 ? th.toFixed(2) : String(th)) : '--';
    if (Number.isFinite(snap?.query?.start) && Number.isFinite(snap?.query?.end)) {
      $('queryDateDisplay').textContent = fmtDate(snap.query.start);
      $('windowRangeText').textContent = `${fmtClock(snap.query.start)} 至 ${fmtClockWithDay(snap.query.end, snap.query.start)}`;
    }
    $('customWindowInputs').hidden = true;
  } else {
    $('customWindowInputs').hidden = state.windowMode !== 'custom';
  }
  $('enterInspectBtn').className = compact ? 'btn btn-primary' : 'btn btn-outline-cyan';
}

function renderSummaryBar() {
  const camCount = Object.keys(state.cameras).length;
  const dot = $('statusDot'), statusText = $('statusText'), covStrip = $('coverageStrip'), retryBtn = $('summaryRetryBtn'), lastSummary = $('lastSummary'), idleMeta = $('idleMeta');
  const snap = state.snapshot, sum = state.summaryState, camMap = getJobCamMap();
  covStrip.replaceChildren();
  setHidden(['coverageStrip', 'summaryRetryBtn', 'lastSummary'], true);
  retryBtn.onclick = null; idleMeta.hidden = false;

  if (!sum) {
    dot.className = 'status-dot dot-idle';
    statusText.textContent = camCount ? `准备就绪 · ${camCount} 路配置 · 请选择单人参考并开始查找` : '尚未配置摄像头 · 请先前往「摄像头管理」添加机位与录像';
    idleMeta.textContent = '未运行'; return;
  }

  const covItems = Array.isArray(sum.coverage) ? sum.coverage : [];
  const covC = { queued: 0, scanning: 0, scanned: 0, outside_window: 0, missing: 0, failed: 0 };
  for (const it of covItems) if (Object.prototype.hasOwnProperty.call(covC, it.state)) covC[it.state]++;
  if (covItems.length) {
    if (sum.status === 'running') {
      for (const it of covItems) h('span', { class: `cov-pill mono tabular-nums ${it.state}` }, `${getCamCodeById(it.camera, camMap)} ${COV_META[it.state]?.[0] || it.state}`, covStrip);
    } else {
      for (const st of ['scanned', 'outside_window', 'missing', 'failed']) if (covC[st]) h('span', { class: `cov-pill tabular-nums ${st}` }, `${COV_META[st][0]} ${covC[st]} 路`, covStrip);
    }
    covStrip.hidden = covStrip.children.length === 0;
  }
  const covExtra = ['outside_window', 'missing', 'failed'].filter(k => covC[k]).map(k => `${COV_META[k][0]} ${covC[k]}`);

  if (sum.status === 'running') {
    dot.className = 'status-dot dot-running';
    const prog = sum.progress || {}, act = prog.active_camera_id ? (camMap[prog.active_camera_id]?.name || getCamCodeById(prog.active_camera_id, camMap)) : '初始化中';
    const scannedN = covItems.length ? covC.scanned : (prog.scanned_count ?? 0), queuedN = covItems.length ? covC.queued : (prog.queued_count ?? 0);
    statusText.textContent = `正在查找 · 当前：${act} · 已扫 ${scannedN} 路 · 排队 ${queuedN} 路${covExtra.length ? ` · ${covExtra.join(' / ')}` : ''} · 已用 ${Math.max(0, Math.floor((Date.now() - state.runningStartMs) / 1000))}s`;
    idleMeta.textContent = `rev ${sum.revision ?? 1}`; return;
  }
  if (sum.status === 'error') {
    dot.className = 'status-dot dot-error'; statusText.textContent = `查找失败 · ${sum.error || '请检查录像与配置后重试'}`; idleMeta.textContent = sum.code || 'ERROR'; return;
  }
  if (!snap) {
    if (state.fullSnapshotFailed) {
      const f = state.fullSnapshotFailed;
      dot.className = 'status-dot dot-error'; statusText.textContent = `任务已完成，但拉取完整结果失败（${f.message}）`; idleMeta.textContent = '拉取中断';
      retryBtn.hidden = false;
      retryBtn.onclick = () => { if (isStaleJob(f.myGen, f.jobId)) return; state.fullSnapshotFailCount = 0; state.fullSnapshotFailed = null; clearError(); safeRenderWorkspace(); pollFullSnapshot(f.jobId, f.myGen, f.autoOpenClip, f.hydrateQuery); };
    } else {
      dot.className = 'status-dot dot-running';
      statusText.textContent = `扫描已完成，正在拉取完整结果${state.fullSnapshotFailCount > 0 ? `（第 ${state.fullSnapshotFailCount}/${MAX_FULL_SNAPSHOT_FAILS} 次重试）` : ''}…`;
      idleMeta.textContent = `rev ${sum.revision ?? 1}`;
    }
    return;
  }

  dot.className = 'status-dot dot-done'; idleMeta.hidden = true;
  statusText.textContent = ['查找完成', `已扫 ${covC.scanned} 路`, ...covExtra, `${snap.clips.length} 个片段 / ${snap.nodes.length} 组`, `rev ${snap.revision}`].join(' · ');
  lastSummary.hidden = false; $('lastConfirmedHint').hidden = true;

  if (!snap.clips.length || !snap.last) {
    const empty = !snap.clips.length;
    $('lastCamName').textContent = empty ? '未发现匹配片段' : '全部候选已排除';
    $('lastClock').textContent = '--:--:--';
    $('lastStateBadge').className = empty ? 'state-pill' : 'state-pill excluded';
    $('lastStateBadge').textContent = empty ? '请检查时窗 / 参考 / 邻接' : '可在队列或时间轴撤回';
    $('lastJumpBtn').onclick = null; return;
  }

  const lastClip = snap.last, meta = parseClipCamMeta(lastClip, snap.id), tiedN = (snap.last_ids || []).length;
  $('lastCamName').replaceChildren(...[`${fmtCamTitle(meta)} `, h('span', { class: 'mono cyan' }, meta.code), tiedN > 1 ? h('span', { class: 'tick muted' }, ` (+${tiedN - 1} 并列)`) : null].filter(Boolean));
  $('lastClock').textContent = fmtClock(lastClip.end, true);
  const lastRev = clipStatus(snap, lastClip.id);
  $('lastStateBadge').className = `state-pill tabular-nums ${lastRev}`;
  $('lastStateBadge').textContent = lastRev === 'confirmed' ? '✓ 已确认' : '○ 待核对';
  $('lastJumpBtn').onclick = () => openClip(lastClip, lastClip.end, false);

  const confIds = snap.last_confirmed_ids || [];
  if (confIds.length && lastRev !== 'confirmed') {
    const confClip = snap.clips.find(c => c.id === confIds[confIds.length - 1]);
    if (confClip) {
      $('lastConfirmedHint').textContent = `最后已确认：${getCamCodeById(confClip.camera, camMap)} ${fmtClock(confClip.end, true)}${confIds.length > 1 ? ` (+${confIds.length - 1} 并列)` : ''}`;
      $('lastConfirmedHint').hidden = false;
    }
  }
}

/* === 核对队列渲染与反馈重排（V3 01 右栏） === */
on('clipCamFilter', 'change', e => { state.clipCamFilter = e.target.value; renderQueue(); });
for (const chip of $('queueStateTabs').querySelectorAll('.chip')) {
  chip.addEventListener('click', () => {
    state.clipStateFilter = chip.dataset.filter;
    for (const c of $('queueStateTabs').querySelectorAll('.chip')) c.classList.toggle('active', c === chip);
    renderQueue();
  });
}

function syncRerankToggleUI() {
  const toggle = $('rerankFeedbackToggle'), hint = $('rerankStatusHint');
  if (!toggle || !hint) return;
  const enabled = state.rerankMode === 'feedback', snap = state.snapshot;
  toggle.checked = enabled; toggle.disabled = !snap || snap.status !== 'done';
  if (!enabled) {
    hint.textContent = '默认时间序'; hint.hidden = true;
    toggle.parentElement.title = '反馈重排（默认关闭，按时间序展示）';
  } else if (snap?.rerank_mode === 'feedback' && snap.feedback_active) {
    hint.textContent = '已重排'; hint.className = 'micro cyan tabular-nums'; hint.hidden = false;
    toggle.parentElement.title = '待核对已按确认/排除反馈重排';
  } else {
    hint.textContent = '待反馈'; hint.className = 'micro muted tabular-nums'; hint.hidden = false;
    toggle.parentElement.title = '已开启反馈重排，跨镜确认/排除后生效';
  }
}

on('rerankFeedbackToggle', 'change', async e => {
  const nextMode = e.target.checked ? 'feedback' : 'none';
  state.rerankMode = nextMode; syncRerankToggleUI();
  if (!state.activeJobId || state.snapshot?.status !== 'done') { renderQueue(); return; }
  if (nextMode === 'none') renderQueue();
  const jobId = state.activeJobId, myGen = state.jobGen;
  try {
    await fetchFullSnapshot(jobId, myGen, false, false);
    if (isStaleJob(myGen, jobId)) return;
  } catch (err) {
    if (isStaleJob(myGen, jobId)) return;
    showError(`切换反馈重排失败：${formatApiError(err)}`); syncRerankToggleUI();
  }
});

function renderQueue() {
  const list = $('queueList'), countsEl = $('queueCounts'), filterSel = $('clipCamFilter');
  list.replaceChildren(); syncRerankToggleUI();
  const snap = state.snapshot;
  if (!snap) {
    const running = state.summaryState?.status === 'running';
    countsEl.textContent = running ? '正在扫描生成候选…' : '等待查找结果';
    h('div', { class: 'empty-box' }, running ? '正在按邻接拓扑扫描，请查看下方实时日志…' : '提交单人参考后生成候选片段', list);
    return;
  }
  const camMap = getJobCamMap(snap.id), reviewDisabled = isReviewInFlight() || isPreviewMode(), prevVal = state.clipCamFilter;
  const seenCams = new Map();
  for (const c of snap.clips) if (!seenCams.has(c.camera)) seenCams.set(c.camera, camMap[c.camera]?.name || c.name);
  filterSel.replaceChildren(h('option', { value: '' }, `全部机位 (${snap.clips.length})`), ...[...seenCams].map(([cid, cn]) => h('option', { value: cid }, cn)));
  filterSel.value = seenCams.has(prevVal) ? prevVal : (state.clipCamFilter = '');

  const counts = { pending: 0, confirmed: 0, excluded: 0 };
  for (const c of snap.clips) counts[clipStatus(snap, c.id)]++;
  countsEl.textContent = [`待核对 ${counts.pending}`, counts.confirmed ? `已确认 ${counts.confirmed}` : '', counts.excluded ? `已排除 ${counts.excluded}` : ''].filter(Boolean).join(' · ');

  const lastIds = new Set(snap.last_ids || (snap.last ? [snap.last.id] : []));
  const filtered = snap.clips.filter(c => (!state.clipCamFilter || c.camera === state.clipCamFilter) && (state.clipStateFilter === 'all' || clipStatus(snap, c.id) === state.clipStateFilter));
  const rerankOn = state.rerankMode === 'feedback' && snap.rerank_mode === 'feedback' && Boolean(snap.feedback_active) && Array.isArray(snap.pending_order);
  if (rerankOn && filtered.length > 1) {
    const orderMap = new Map(snap.pending_order.map((cid, i) => [cid, i])), origIdx = new Map(filtered.map((c, i) => [c.id, i]));
    filtered.sort((a, b) => {
      const aP = clipStatus(snap, a.id) === 'pending', bP = clipStatus(snap, b.id) === 'pending';
      if (aP !== bP) return aP ? -1 : 1;
      if (aP && bP) { const d = (orderMap.get(a.id) ?? 1e9) - (orderMap.get(b.id) ?? 1e9); if (d) return d; }
      return origIdx.get(a.id) - origIdx.get(b.id);
    });
  }
  if (!filtered.length) { h('div', { class: 'empty-box' }, snap.clips.length ? '当前筛选条件下无片段' : '本次查找未发现匹配片段', list); return; }

  const bJob = snap.id, bRev = snap.revision;
  for (const clip of filtered) {
    const st = clipStatus(snap, clip.id), isSel = !isPreviewMode() && clip.id === state.selectedClipId;
    const isLast = st !== 'excluded' && lastIds.has(clip.id), isOcc = clip.edge != null && clip.edge_kind === 'occluded';
    const gIdx = findClipGroupIndex(clip.id, snap), meta = parseClipCamMeta(clip, snap.id), thumb = clip.samples?.[0]?.image;
    const dlt = (rerankOn && st === 'pending' && Number.isFinite(clip.feedback_delta) && Math.abs(clip.feedback_delta) >= 0.001)
      ? h('span', { class: `rerank-delta mono tabular-nums ${clip.feedback_delta > 0 ? 'pos' : 'neg'}`, title: `原始分 ${(Number.isFinite(clip.appearance_score) ? clip.appearance_score : clip.score).toFixed(3)}，反馈调整 ${clip.feedback_delta > 0 ? '+' : ''}${clip.feedback_delta.toFixed(3)}` }, `${clip.feedback_delta > 0 ? '+' : ''}${clip.feedback_delta.toFixed(3)}`) : null;

    const botRight = st === 'excluded'
      ? btn('btn-link-sm', '撤回', ev => { ev.stopPropagation(); submitReview(bJob, clip.id, 'pending', bRev); }, { disabled: reviewDisabled, title: isPreviewMode() ? '预览模式下禁止审核，请先点击选中片段' : '撤回排除，恢复为待核对' })
      : (isOcc ? h('span', { class: 'tick amber' }, '◇ 遮挡推断') : (isLast ? h('span', { class: 'tick cyan' }, '最后出现') : (gIdx >= 0 ? h('span', { class: 'tick muted tabular-nums' }, `第 ${gIdx + 1} 组`) : null)));

    const selActs = !isSel ? null : (st === 'pending'
      ? h('div', { class: 'queue-actions' }, [
          btn('btn btn-sm btn-outline-green', [
            svgEl('svg', { width: 15, height: 15, viewBox: '0 0 24 24', fill: 'none', stroke: 'currentColor', 'stroke-width': 2.2, 'aria-hidden': 'true' }, svgEl('polyline', { points: '20 6 9 17 4 12' })),
            h('span', {}, '确认'),
          ], ev => { ev.stopPropagation(); submitReview(bJob, clip.id, 'confirmed', bRev); }, { disabled: reviewDisabled }),
          btn('btn btn-sm btn-danger-outline', [
            svgEl('svg', { width: 15, height: 15, viewBox: '0 0 24 24', fill: 'none', stroke: 'currentColor', 'stroke-width': 2.2, 'aria-hidden': 'true' }, [
              svgEl('line', { x1: 18, y1: 6, x2: 6, y2: 18 }), svgEl('line', { x1: 6, y1: 6, x2: 18, y2: 18 }),
            ]),
            h('span', {}, '排除'),
          ], ev => { ev.stopPropagation(); submitReview(bJob, clip.id, 'excluded', bRev); }, { disabled: reviewDisabled }),
        ])
      : (st === 'confirmed' ? h('div', { class: 'queue-actions single' }, btn('btn btn-sm btn-overlay', '撤回待核对', ev => { ev.stopPropagation(); submitReview(bJob, clip.id, 'pending', bRev); }, { disabled: reviewDisabled })) : null));

    h('div', { class: `queue-item ${st}${isSel ? ' selected' : ''}`, dataset: { clipId: clip.id }, onclick: () => openClip(clip, clip.start, false) }, [
      h('div', { class: 'queue-item-main' }, [
        isSafeImgSrc(thumb) ? h('img', { class: 'queue-thumb', src: thumb, alt: `${meta.code} 缩略图` }) : h('div', { class: 'queue-thumb-ph mono' }, meta.code),
        h('div', { class: 'queue-info' }, [
          h('div', { class: 'queue-row-top' }, [
            h('span', { class: 'queue-cam-name', title: meta.raw }, [`${fmtCamTitle(meta)} `, h('span', { class: `mono ${isSel ? 'cyan' : 'muted'}` }, meta.code)]),
            h('span', { class: st === 'confirmed' ? 'green' : (st === 'excluded' ? 'tick gray' : 'text-main'), title: REVIEW_LABELS[st] }, st === 'confirmed' ? '✓' : (st === 'excluded' ? '已排除' : '○')),
          ]),
          h('div', { class: 'queue-row-bot' }, [h('span', { class: 'queue-time mono tabular-nums' }, [fmtShortRange(clip.start, clip.end), dlt]), botRight]),
        ]),
      ]),
      selActs,
    ], list);
  }
  if (state._scrollSelectedQueueCard) {
    state._scrollSelectedQueueCard = false;
    const selCard = list.querySelector('.queue-item.selected');
    if (selCard && typeof selCard.scrollIntoView === 'function') requestAnimationFrame(() => selCard.scrollIntoView({ block: 'nearest' }));
  }
}

/* === 两级轨迹时间轴（V3 01 下带，严格按后端 nodes / last / 断轴 // 渲染） === */
function renderScale(container, steps, labelFn, absPos = false) {
  for (let i = 0; i <= steps; i++) {
    const sp = h('span', {}, labelFn(i, steps), container);
    if (absPos) {
      if (i === 0) sp.style.left = '0';
      else if (i === steps) sp.style.right = '0';
      else { sp.style.left = `${(i / steps * 100).toFixed(2)}%`; sp.style.transform = 'translateX(-50%)'; }
    }
  }
}

function renderOverviewScale(container, min, max) {
  const span = Math.max(1, max - min);
  if (span <= 3600 && span >= 45) {
    const step = span <= 300 ? 30 : (span <= 600 ? 60 : (span <= 1800 ? 300 : 600));
    h('span', { style: { left: '0' } }, fmtRelMMSS(0), container);
    for (let s = step; s < span; s += step) {
      if (span - s < step * 0.35) break;
      h('span', { style: { left: `${((s / span) * 100).toFixed(2)}%`, transform: 'translateX(-50%)' } }, fmtRelMMSS(s), container);
    }
    h('span', { style: { right: '0' } }, fmtRelMMSS(span), container);
    return;
  }
  renderScale(container, 5, (i, n) => { const t = min + (span * i) / n; return span <= 3600 ? fmtRelMMSS(t - min) : fmtClock(t); }, true);
}

function renderTimeline() {
  const ovTrack = $('overviewTrack'), ovScale = $('overviewScale'), nodesRow = $('nodesRow');
  const subtitle = $('timelineSubtitle'), feedback = $('timelineFeedback'), undoBtn = $('timelineUndoBtn');
  ovTrack.replaceChildren($('overviewPlayhead')); ovScale.replaceChildren(); nodesRow.replaceChildren();

  const snap = state.snapshot;
  if (!snap) {
    const st = parseLocalInputValue($('startInput').value), en = parseLocalInputValue($('endInput').value);
    if (Number.isFinite(st) && Number.isFinite(en) && en > st) {
      renderOverviewScale(ovScale, st, en);
      subtitle.textContent = `当前时窗 ${fmtRelMMSS(en - st)} · 等待查找结果`;
    } else subtitle.textContent = '线性总览与分组节点展开';
    h('div', { class: 'nodes-empty' }, state.summaryState?.status === 'running' ? '正在按邻接顺序扫描录像，完成后生成轨迹分组…' : '等待开始查找…', nodesRow);
    feedback.textContent = '按起点与出向邻接追踪，审核改动自动同步版本'; undoBtn.hidden = true; return;
  }

  let min = Number.isFinite(snap.query?.start) ? snap.query.start : Infinity, max = Number.isFinite(snap.query?.end) ? snap.query.end : -Infinity;
  for (const c of snap.clips) { min = Math.min(min, c.start); max = Math.max(max, c.end); }
  if (!Number.isFinite(min) || !Number.isFinite(max) || max <= min) { min = todayMidnight(); max = min + 60; }
  state._overviewBounds = { min, max };
  const span = max - min, pct = t => Math.max(0, Math.min(100, ((t - min) / span) * 100));
  subtitle.textContent = `0–${Math.round(span)} 秒全程总览与 ${snap.nodes.length} 组节点展开`;
  renderOverviewScale(ovScale, min, max);

  const camMap = getJobCamMap(snap.id), lastIds = new Set(snap.last_ids || (snap.last ? [snap.last.id] : []));
  for (let i = 0; i < snap.nodes.length - 1; i++) {
    const gs = snap.nodes[i].end, ge = snap.nodes[i + 1].start, gap = ge - gs;
    if (gap > 30) {
      const left = pct(gs), w = pct(ge) - left;
      if (w > 6) h('div', { class: 'ov-gap-band', style: { left: `${left.toFixed(2)}%`, width: `${w.toFixed(2)}%` } }, h('span', { class: 'micro mono muted tabular-nums' }, `${gap.toFixed(2)}s 无有效候选`), ovTrack);
    }
  }
  for (const clip of snap.clips) {
    const st = clipStatus(snap, clip.id), isSel = !isPreviewMode() && clip.id === state.selectedClipId, isLast = st !== 'excluded' && lastIds.has(clip.id);
    const left = pct(clip.start), w = Math.max(0.55, pct(clip.end) - left), code = getCamCodeById(clip.camera, camMap);
    btn(`ov-bar ${st}${isSel ? ' selected' : ''}${isLast ? ' last' : ''}`, null, () => openClip(clip, clip.start, false),
      { style: { left: `${left.toFixed(3)}%`, width: `${w.toFixed(3)}%` }, title: `${code} ${fmtShortRange(clip.start, clip.end)}${st === 'excluded' ? ' (已排除)' : ''}` }, ovTrack);
    if (st !== 'excluded' && clip.edge != null && clip.edge_kind === 'occluded') {
      h('span', { class: 'ov-diamond', style: { left: `${pct(clip.edge).toFixed(3)}%` }, title: `${code} ◇ 遮挡推断 ${fmtClock(clip.edge, true)}` }, '◇', ovTrack);
    }
  }

  const excludedClips = snap.clips.filter(c => clipStatus(snap, c.id) === 'excluded'), assignedExcl = new Set();
  if (!snap.nodes.length) {
    if (!snap.clips.length) h('div', { class: 'nodes-empty' }, '本次查找未发现匹配片段 · 请检查查询时窗、参考裁图与邻接配置', nodesRow);
    else for (const ex of excludedClips) renderStandaloneExcludedCard(ex, nodesRow, snap);
  } else {
    for (let idx = 0; idx < snap.nodes.length; idx++) {
      const node = snap.nodes[idx];
      if (idx > 0) {
        const pe = snap.nodes[idx - 1].end, gap = node.start - pe;
        if (gap > 30) {
          const gEx = excludedClips.filter(c => !assignedExcl.has(c.id) && c.start >= pe && c.end <= node.start);
          gEx.forEach(c => assignedExcl.add(c.id));
          renderBreakCard(idx, pe, node.start, gap, min, node.clips[0], gEx, nodesRow, snap);
        }
      }
      const ovEx = excludedClips.filter(c => !assignedExcl.has(c.id) && c.start < node.end + 1.5 && c.end > node.start - 1.5);
      ovEx.forEach(c => assignedExcl.add(c.id));
      renderNodeCard(node, idx, min, lastIds, ovEx, nodesRow, snap);
    }
    for (const ex of excludedClips) if (!assignedExcl.has(ex.id)) renderStandaloneExcludedCard(ex, nodesRow, snap);
  }

  const fb = state.lastReviewFeedback;
  const undoValid = Boolean(fb && fb.jobId === snap.id && Number.isInteger(fb.boundRevision) && fb.boundRevision === snap.revision);
  if (fb && !undoValid) state.lastReviewFeedback = null;
  if (undoValid) {
    feedback.textContent = fb.text; undoBtn.hidden = false; undoBtn.disabled = isReviewInFlight() || isPreviewMode();
    undoBtn.title = isPreviewMode() ? '预览模式下禁止撤回，请先点击片段' : `按 rev ${fb.boundRevision} 撤回上一步审核`;
    undoBtn.onclick = () => {
      if (!state.snapshot || state.snapshot.id !== fb.jobId || state.snapshot.revision !== fb.boundRevision) {
        state.lastReviewFeedback = null; renderTimeline(); return showError('审核版本已变更，旧撤回已失效，请核对最新结果');
      }
      submitReview(fb.jobId, fb.undoClipId, fb.undoDecision, fb.boundRevision);
    };
  } else {
    const covScanned = (snap.coverage || []).filter(c => c.state === 'scanned').length;
    feedback.textContent = isPreviewMode()
      ? `机位预览模式（禁审）· 点击任意片段卡片进入播放与核对 · rev ${snap.revision}`
      : `已完成 ${covScanned} 路扫描 · 严格按服务端 nodes 分组（rev ${snap.revision}），点击任意卡片查看并核对`;
    undoBtn.hidden = true; undoBtn.onclick = null;
  }
  paintPlayback();
}

function renderNodeCard(node, idx, baseEpoch, lastIds, excludedList, parent, snap) {
  const camMap = getJobCamMap(snap.id), clips = node.clips || [], multi = clips.length > 1;
  const hasSel = !isPreviewMode() && clips.some(c => c.id === state.selectedClipId), hasLast = clips.some(c => lastIds.has(c.id));
  const anyOcc = clips.some(c => c.edge != null && c.edge_kind === 'occluded');
  const singleNoOut = !multi && clips[0] && !(camMap[clips[0].camera]?.neighbors?.length);
  const codes = [...new Set(clips.map(c => getCamCodeById(c.camera, camMap)))], nodeSpan = Math.max(0.5, node.end - node.start);

  const lanes = clips.map(clip => {
    const rev = clipStatus(snap, clip.id), isSel = !isPreviewMode() && clip.id === state.selectedClipId, isLast = lastIds.has(clip.id);
    const isOcc = clip.edge != null && clip.edge_kind === 'occluded', hasDir = clip.edge != null && !isOcc;
    const lp = multi ? Math.max(0, ((clip.start - node.start) / nodeSpan) * 55) : 0, wp = multi ? Math.max(24, ((clip.end - clip.start) / nodeSpan) * 75) : 100;
    const cross = findCrossFloorTargetCode(clip, snap.id);
    return btn(`lane-btn ${rev}${isSel ? ' selected' : ''}${isLast ? ' last' : ''}`, [
      multi ? h('span', { class: `micro mono ${isSel ? 'cyan' : 'muted'}` }, getCamCodeById(clip.camera, camMap)) : null,
      h('span', { class: 'lane-bar-wrap' }, [
        h('span', { class: 'lane-bar', style: { marginLeft: `${lp.toFixed(1)}%`, flex: multi ? `0 1 ${Math.min(100 - lp, wp).toFixed(1)}%` : '1' } }),
        isOcc ? h('span', { class: 'lane-dash-occ', 'aria-hidden': 'true' }) : null,
        isOcc ? h('span', { class: 'tick amber', title: `◇ 遮挡推断 ${fmtClock(clip.edge, true)}` }, '◇') : null,
        hasDir ? h('span', { class: `lane-dot${isLast ? ' last' : ''}`, title: `● 触边 ${fmtClock(clip.edge, true)}` }) : null,
      ]),
      multi && cross ? h('span', { class: 'micro cyan nowrap' }, `跨层→${cross}`) : (rev === 'confirmed' ? h('span', { class: 'micro green' }, '✓') : null),
    ], ev => { ev.stopPropagation(); openClip(clip, clip.start, false); }, { title: `${camMap[clip.camera]?.name || clip.name} ${fmtShortRange(clip.start, clip.end)}` });
  });

  const relS = node.start - baseEpoch, relE = node.end - baseEpoch;
  const footRight = hasLast
    ? h('span', { class: 'mono cyan tabular-nums', title: '全局最后出现' }, fmtRelMMSS(Math.max(...clips.filter(c => lastIds.has(c.id)).map(c => c.end)) - baseEpoch, true))
    : (anyOcc ? h('span', { class: 'amber' }, '遮挡推断') : null);

  h('div', { class: `node-card${multi ? ' multi' : ''}${hasSel ? ' has-selected' : ''}${hasLast ? ' is-last' : ''}${anyOcc && !multi ? ' has-occ' : ''}`, onclick: () => openClip(clips[0], clips[0].start, false) }, [
    h('div', { class: 'node-head' }, [
      h('span', { class: 'node-cam-title mono', title: clips.map(c => camMap[c.camera]?.name || c.name).join(' / ') }, codes.join(' / ') + (hasSel && !multi ? ' · 选中' : '')),
      h('span', { class: `micro tabular-nums nowrap ${hasSel ? 'cyan' : 'muted'}` }, `${idx + 1} 组${multi ? ' · 重叠' : (singleNoOut ? ' · 无出向' : '')}`),
    ]),
    h('div', { class: 'node-lanes' }, lanes),
    excludedList.length ? h('div', { class: 'node-excluded-strip' }, excludedList.map(ex =>
      btn('node-excl-btn', [h('span', { class: 'mono strike tabular-nums' }, `${getCamCodeById(ex.camera, camMap)} ${fmtSec2(ex.start - baseEpoch)}–${fmtSec2(ex.end - baseEpoch)}`), h('span', {}, '已排除')], ev => { ev.stopPropagation(); openClip(ex, ex.start, false); })
    )) : null,
    h('div', { class: 'node-foot' }, [h('span', { class: `mono tabular-nums ${hasSel ? 'text-main' : 'muted'}` }, (relS >= 0 && relE < 3600) ? `${fmtSec2(relS)}–${fmtSec2(relE)}` : fmtShortRange(node.start, node.end)), footRight]),
  ], parent);
}

function renderStandaloneExcludedCard(clip, parent, snap) {
  const camMap = getJobCamMap(snap.id);
  h('div', { class: `node-card excluded-only${!isPreviewMode() && clip.id === state.selectedClipId ? ' has-selected' : ''}`, onclick: () => openClip(clip, clip.start, false) }, [
    h('div', { class: 'node-head' }, [h('span', { class: 'mono gray', style: { textDecoration: 'line-through' } }, getCamCodeById(clip.camera, camMap)), h('span', { class: 'micro gray' }, '已排除')]),
    h('span', { class: 'micro mono gray tabular-nums', style: { textDecoration: 'line-through' } }, fmtShortRange(clip.start, clip.end)),
    btn('btn-link-sm', '撤回排除', ev => { ev.stopPropagation(); submitReview(snap.id, clip.id, 'pending', snap.revision); }, { disabled: isReviewInFlight() || isPreviewMode() }),
  ], parent);
}

function renderBreakCard(idx, prevEnd, nextStart, gap, baseEpoch, nextClip, gapExcl, parent, snap) {
  const camMap = getJobCamMap(snap.id), key = `${idx}-${Math.round(prevEnd)}-${Math.round(nextStart)}`, exp = state.expandedBreaks.has(key);
  h('div', { class: `break-card${exp ? ' expanded' : ''}` }, [
    h('div', { class: 'break-top' }, [h('span', { class: 'break-slash mono' }, '//'), h('span', { class: 'micro mono muted tabular-nums' }, `${fmtRelMMSS(prevEnd - baseEpoch, true)} — ${fmtRelMMSS(nextStart - baseEpoch, true)}`)]),
    h('div', { class: 'break-mid' }, [
      h('span', { class: 'muted tabular-nums' }, `${gap.toFixed(2)} 秒无有效候选${gapExcl.length ? `（含${gapExcl.length}排除）` : ''}`),
      btn('btn-link-sm', exp ? '收起' : '展开', () => { exp ? state.expandedBreaks.delete(key) : state.expandedBreaks.add(key); renderTimeline(); }),
    ]),
    exp ? h('div', { class: 'break-detail' }, [
      h('span', { class: 'micro muted' }, `绝对时钟：${fmtClock(prevEnd, true)} 至 ${fmtClock(nextStart, true)}（盲区无连续轨迹，不插值补画）`),
      ...gapExcl.map(ex => h('div', { class: 'node-excl-btn' }, [h('span', { class: 'mono strike tabular-nums' }, `${getCamCodeById(ex.camera, camMap)} ${fmtShortRange(ex.start, ex.end)}`), btn('btn-link-sm', '查看', () => openClip(ex, ex.start, false))])),
      nextClip ? btn('btn btn-sm btn-overlay', `跳至下次出现（${getCamCodeById(nextClip.camera, camMap)}）`, () => openClip(nextClip, nextClip.start, false)) : null,
    ]) : null,
  ], parent);
}

function findCrossFloorTargetCode(clip, jobId = null) {
  const alerts = clip.alerts || [];
  if (!alerts.length && clip.edge == null) return '';
  const camMap = getJobCamMap(jobId), src = camMap[clip.camera], srcF = src ? detectFloor(src) : '';
  if (!srcF) return '';
  for (const nbId of (alerts.length ? alerts.flatMap(a => a.target_ids || []) : (src.neighbors || []))) {
    const nbF = camMap[nbId] ? detectFloor(camMap[nbId]) : '';
    if (nbF && nbF !== srcF) return getCamCodeById(nbId, camMap);
  }
  return '';
}

/* === 同页带框精查模式（V3 03，P0-A, P0-B, P1-L, A-20） === */
function renderInspectView() {
  const snap = state.snapshot, clip = getSelectedClip();
  if (!snap || !clip) { setInspectMode(false); return; }
  const meta = parseClipCamMeta(clip, snap.id), rev = clipStatus(snap, clip.id);
  $('inspectTitle').replaceChildren(`${fmtCamTitle(meta)} `, h('span', { class: 'mono cyan' }, meta.code), h('span', { class: 'mono muted', style: { marginLeft: '10px', fontWeight: '400', fontSize: '14px' } }, fmtShortRange(clip.start, clip.end)));
  $('inspectStateBadge').className = `state-pill tabular-nums ${rev}`;
  $('inspectStateBadge').textContent = `${{ pending: '○ 待核对', confirmed: '✓ 已确认', excluded: '已排除' }[rev]} · rev ${snap.revision}`;
  $('inspectCamCode').textContent = meta.code;

  const refUrl = getJobRefImage(snap.id), hasRef = isSafeImgSrc(refUrl);
  $('inspectRefImg').hidden = !hasRef; $('inspectRefEmpty').hidden = hasRef;
  if (hasRef) $('inspectRefImg').src = refUrl;
  else { $('inspectRefImg').removeAttribute('src'); $('inspectRefEmpty').textContent = '当前会话未缓存该任务提交的参考图'; }

  const samples = (clip.samples || []).slice(0, 4);
  if (state.inspectSampleIdx >= samples.length) state.inspectSampleIdx = 0;
  const actS = samples[state.inspectSampleIdx], hasS = Boolean(actS && isSafeImgSrc(actS.image));
  $('inspectClipImg').hidden = !hasS; $('inspectClipEmpty').hidden = hasS;
  if (hasS) $('inspectClipImg').src = actS.image;
  $('samplesCountHint').textContent = samples.length ? `共 ${samples.length} 张` : '无采样图';

  const grid = $('inspectSamplesGrid'), origin = clip.start - clip.seek;
  grid.replaceChildren();
  if (samples.length) {
    samples.forEach((s, i) => btn(`sample-thumb-btn${i === state.inspectSampleIdx ? ' active' : ''}`, [
      isSafeImgSrc(s.image) ? h('img', { src: s.image, alt: `采样 ${i + 1}` }) : null,
      h('span', { class: `micro ${i === state.inspectSampleIdx ? 'cyan' : 'muted'}` }, `采样 ${i + 1}`),
    ], () => {
      state.inspectSampleIdx = i;
      if (!isClipAligned(clip)) { openClip(clip, origin + Math.max(0, s.time), false); state.inspectSampleIdx = i; renderInspectView(); return; }
      video.pause(); video.currentTime = Math.max(0, s.time); paintPlayback(); renderInspectView();
    }, { dataset: { sampleIdx: i, sampleTime: Number.isFinite(s.time) ? s.time : '' } }, grid));
  } else h('div', { class: 'tick muted', style: { gridColumn: '1 / -1' } }, '本段未包含代表性采样裁图', grid);

  $('inspectScoreVal').textContent = Number.isFinite(clip.score) ? clip.score.toFixed(3) : '--';
  renderInspectRelayCard(clip, snap); renderInspectActionButtons(clip, snap, rev); renderInspectRuler(); renderInspectBottomBar(clip, snap);
}

function renderInspectRelayCard(clip, snap) {
  const box = $('inspectRelayList'), camMap = getJobCamMap(snap.id), origin = clip.start - clip.seek, alerts = clip.alerts || [];
  box.replaceChildren();
  const jump = ep => { if (!isClipAligned(clip)) return openClip(clip, ep, false); video.pause(); video.currentTime = Math.max(0, ep - origin); paintPlayback(); };
  if (!alerts.length) {
    if (clip.edge != null) {
      const occ = clip.edge_kind === 'occluded';
      h('div', { class: 'relay-row' }, h('div', { class: 'relay-row-left' }, [
        btn('btn-link-sm mono tabular-nums', fmtClock(clip.edge, true), () => jump(clip.edge)),
        h('span', { class: occ ? 'amber' : 'text-main' }, `${occ ? '◇ 遮挡推断' : '● 触边'} · 无出向邻接`),
      ]), box);
    } else h('div', { class: 'tick muted' }, '本段未触发出向邻接查找', box);
    return;
  }
  for (const a of alerts) {
    const occ = a.kind === 'occluded', targets = a.targets || [], tids = a.target_ids || [];
    const tLabel = targets.map((n, i) => (tids[i] ? getCamCodeById(tids[i], camMap) : n)).join('、');
    h('div', { class: 'relay-row' }, h('div', { class: 'relay-row-left' }, [
      btn('btn-link-sm mono tabular-nums', fmtClock(a.time, true), () => jump(a.time), { title: '点击跳至触发时刻' }),
      h('span', { class: occ ? 'amber' : 'text-main' }, `${occ ? '◇ 遮挡推断' : '● 触边'}${targets.length ? `，触发 ${tLabel} 查找` : ' · 无出向邻接'}`),
    ]), box);
    for (const tid of tids) {
      const tCode = getCamCodeById(tid, camMap), after = snap.clips.filter(c => c.camera === tid && c.start >= a.time - 0.02);
      const nextM = after.filter(c => clipStatus(snap, c.id) !== 'excluded').sort((x, y) => x.start - y.start)[0] || null;
      const exclN = after.filter(c => clipStatus(snap, c.id) === 'excluded').length;
      if (nextM) {
        h('div', { class: 'relay-row' }, [
          h('div', { class: 'relay-row-left' }, [h('span', { class: 'mono tick muted tabular-nums' }, fmtClock(nextM.start, true)), h('span', { class: 'tabular-nums' }, `${tCode} 出现有效候选，间隔 ${Math.max(0, nextM.start - a.time).toFixed(1)} 秒`)]),
          btn('btn btn-sm btn-overlay cyan', `查看 ${tCode}`, () => openClip(nextM, nextM.start, false)),
        ], box);
      } else if (exclN) {
        h('div', { class: 'relay-row' }, h('div', { class: 'relay-row-left' }, h('span', { class: 'tick gray tabular-nums' }, `${tCode} · 后续候选均已排除（${exclN} 段）`)), box);
      } else {
        const cov = (snap.coverage || []).find(it => it.camera === tid);
        h('div', { class: 'relay-row' }, h('div', { class: 'relay-row-left' }, h('span', { class: 'tick muted' }, `${tCode} · ${!cov ? '未调度扫描' : (COV_META[cov.state]?.[1] || '无匹配候选')}`)), box);
      }
    }
  }
}

function renderInspectActionButtons(clip, snap, rev) {
  const box = $('inspectActionBox'), camMap = getJobCamMap(snap.id), dis = isReviewInFlight() || isPreviewMode() || !isClipAligned(clip);
  box.replaceChildren();
  const idx = snap.clips.findIndex(c => c.id === clip.id);
  let nextP = null;
  for (let off = 1; off <= snap.clips.length; off++) { const c = snap.clips[(idx + off) % snap.clips.length]; if (c.id !== clip.id && clipStatus(snap, c.id) === 'pending') { nextP = c; break; } }
  const mkNext = cls => btn(cls, nextP ? `下一待核对 (${getCamCodeById(nextP.camera, camMap)})` : '无更多待核对', () => { if (nextP) openClip(nextP, nextP.start, false); }, { disabled: !nextP });
  if (rev === 'pending') {
    btn('btn btn-primary btn-block', '确认此段', () => submitReview(snap.id, clip.id, 'confirmed', snap.revision), { disabled: dis }, box);
    h('div', { class: 'inspect-actions-sub' }, [btn('btn btn-danger-outline', '排除此段', () => submitReview(snap.id, clip.id, 'excluded', snap.revision), { disabled: dis }), mkNext('btn btn-text-cyan')], box);
  } else {
    btn(`btn ${rev === 'excluded' ? 'btn-primary' : 'btn-overlay'} btn-block`, rev === 'excluded' ? '撤回排除（恢复待核对）' : '撤回确认（恢复待核对）', () => submitReview(snap.id, clip.id, 'pending', snap.revision), { disabled: dis }, box);
    box.append(mkNext('btn btn-text-cyan btn-block'));
  }
}

// A-20：长录像下精查采样尺自动聚焦局部窗口，短片行为完全不变
function computeInspectRulerWindow(boxes, dur) {
  if (!boxes.length) return { start: 0, end: dur, dur, zoomed: false };
  const f = boxes[0][0], l = boxes[boxes.length - 1][0], span = Math.max(0.5, l - f);
  if (dur > 60 && span < dur * 0.25) {
    const pad = Math.max(2, Math.min(10, span * 0.5)), ws = Math.max(0, Math.floor(f - pad)), we = Math.max(ws + 1, Math.min(dur, Math.ceil(l + pad)));
    return { start: ws, end: we, dur, zoomed: ws > 0 || we < dur };
  }
  return { start: 0, end: dur, dur, zoomed: false };
}

function renderInspectRuler() {
  const clip = getSelectedClip(), layer = $('sampleTicksLayer'), scaleEl = $('sampleRulerTicks'), emptyZone = $('sampleEmptyZone');
  layer.replaceChildren(); scaleEl.replaceChildren(); emptyZone.hidden = true;
  if (!clip) { state._rulerBounds = null; return; }
  const boxes = clip.boxes || [], fDur = getJobCamMap(state.snapshot?.id)?.[clip.camera]?.media_duration_s;
  const dur = (Number.isFinite(video.duration) && video.duration > 0 ? video.duration : null) || (Number.isFinite(fDur) && fDur > 0 ? fDur : null) || getCamMediaDuration(state.cameras[clip.camera]) || Math.max(1, (boxes.at(-1)?.[0] || 0) + 1);
  const b = computeInspectRulerWindow(boxes, dur), winSpan = Math.max(0.5, b.end - b.start), alertByBox = getAlertBoxIndexMap(clip);
  state._rulerBounds = b;

  if (boxes.length) {
    const fT = boxes[0][0], lT = boxes.at(-1)[0];
    $('rulerSummary').textContent = `离散框采样时间尺（${fmtSec2(fT)}–${fmtSec2(lT)}s 共 ${boxes.length} 个采样点${lT < dur - 0.1 ? `，${fmtSec2(lT)}s 后留空` : ''}${b.zoomed ? ` · 聚焦 ${fmtSec2(b.start)}–${fmtSec2(b.end)}s / 全片 ${fmtRelMMSS(dur)}` : ''}）`;
    boxes.forEach((pt, idx) => {
      const mA = alertByBox.get(idx);
      btn(mA ? (mA.kind === 'occluded' ? 'sample-tick occluded-last' : 'sample-tick direct-alert') : 'sample-tick', null,
        ev => { ev.stopPropagation(); video.pause(); video.currentTime = pt[0]; paintPlayback(); },
        { dataset: { idx }, style: { left: `${Math.min(100, Math.max(0, ((pt[0] - b.start) / winSpan) * 100)).toFixed(3)}%` }, title: `第 ${idx + 1} 点 · ${fmtSec2(pt[0])}s${mA ? (mA.kind === 'occluded' ? ' · ◇ 遮挡推断' : ' · ● 触边') : ''}` }, layer);
    });
    if (lT < b.end - 0.15) { const ep = Math.max(0, ((b.end - lT) / winSpan) * 100); emptyZone.style.width = `${ep.toFixed(2)}%`; emptyZone.hidden = ep < 6; }
  } else $('rulerSummary').textContent = '离散框采样时间尺（本段无框采样点）';
  const fmtTk = v => (b.end >= 600 ? fmtRelMMSS(v) : fmtSec2(v));
  const origin = clip.start - clip.seek, alerts = clip.alerts || [];
  let trigRel = alerts.length ? (alerts.at(-1).time - origin) : (clip.edge != null ? clip.edge - origin : null);
  const inWinTrig = Number.isFinite(trigRel) && trigRel >= b.start - 0.05 && trigRel <= b.end + 0.05 ? Math.min(b.end, Math.max(b.start, trigRel)) : null;
  const steps = 5;
  let trigMatched = false;
  for (let i = 0; i <= steps; i++) {
    const tkT = b.start + (winSpan * i) / steps, pct = (i / steps) * 100;
    const isTrig = inWinTrig !== null && Math.abs(tkT - inWinTrig) <= Math.max(0.15, winSpan * 0.045);
    if (isTrig) trigMatched = true;
    if (!isTrig && inWinTrig !== null && i > 0 && i < steps && Math.abs(((inWinTrig - b.start) / winSpan) * 100 - pct) < 7) continue;
    const sp = h('span', { class: isTrig ? 'trigger-tick' : '' }, fmtTk(isTrig ? inWinTrig : tkT), scaleEl);
    if (i === 0) sp.style.left = '0';
    else if (i === steps) sp.style.right = '0';
    else { sp.style.left = `${pct.toFixed(2)}%`; sp.style.transform = 'translateX(-50%)'; }
  }
  if (inWinTrig !== null && !trigMatched) {
    h('span', { class: 'trigger-tick', style: { left: `${Math.min(96, Math.max(4, ((inWinTrig - b.start) / winSpan) * 100)).toFixed(2)}%`, transform: 'translateX(-50%)' } }, fmtTk(inWinTrig), scaleEl);
  }
}

on('sampleRulerTrack', 'click', e => {
  const rb = state._rulerBounds, s = rb ? rb.start : 0, en = rb ? rb.end : (video.duration > 0 ? video.duration : 0);
  if (en <= s) return;
  const r = $('sampleRulerTrack').getBoundingClientRect();
  video.pause(); video.currentTime = s + Math.max(0, Math.min(1, (e.clientX - r.left) / r.width)) * (en - s); paintPlayback();
});

function renderInspectBottomBar(clip, snap) {
  const bar = $('inspectBottomBar'); bar.replaceChildren();
  const chain = (clipStatus(snap, clip.id) === 'excluded' ? [...snap.clips] : snap.clips.filter(c => clipStatus(snap, c.id) !== 'excluded')).sort((a, b) => a.start - b.start);
  const idx = chain.findIndex(c => c.id === clip.id), prev = idx > 0 ? chain[idx - 1] : null, next = idx >= 0 && idx < chain.length - 1 ? chain[idx + 1] : null;
  const mkAdj = (item, isCur, empty) => !item ? btn('adj-clip-btn', empty, null, { disabled: true }, bar) : (() => {
    const m = parseClipCamMeta(item, snap.id);
    return btn(`adj-clip-btn${isCur ? ' current' : ''}`, [
      h('span', { class: `tick ${isCur ? 'cyan' : 'text-main'}` }, [`${isCur ? '当前：' : ''}${fmtCamTitle(m)} `, h('span', { class: `mono ${isCur ? 'cyan' : 'muted'}` }, m.code)]),
      h('span', { class: `mono tick tabular-nums ${isCur ? 'text-main' : 'muted'}` }, [fmtShortRange(item.start, item.end), item.edge != null && item.edge_kind === 'occluded' ? h('span', { class: 'amber' }, ' ◇') : null]),
    ], isCur ? null : () => openClip(item, item.start, false), {}, bar);
  })();
  const mkGap = g => h('span', { class: 'adj-gap mono tabular-nums' }, g >= 0 ? `→ 间隔 ${g.toFixed(2)}s →` : `⇄ 重叠 ${Math.abs(g).toFixed(2)}s`, bar);
  mkAdj(prev, false, '已是首段候选'); if (prev) mkGap(clip.start - prev.end);
  mkAdj(clip, true, ''); if (next) mkGap(next.start - clip.end); mkAdj(next, false, '已是末段候选');
}

/* === 查找日志折叠抽屉 === */
const setLogsExpanded = exp => { $('logsToggleBtn').setAttribute('aria-expanded', String(exp)); $('logsDrawer').hidden = !exp; };
on('logsToggleBtn', 'click', () => setLogsExpanded($('logsToggleBtn').getAttribute('aria-expanded') !== 'true'));
function renderLogs() {
  const logs = state.snapshot?.logs || state.summaryState?.logs || [], exp = $('logsToggleBtn').getAttribute('aria-expanded') === 'true';
  $('logsToggleLabel').textContent = `查找日志 ${logs.length} 条（${exp ? '点击收起' : '点击展开'}）`;
  const ol = $('logsList'); ol.replaceChildren();
  if (!logs.length) { h('li', {}, '暂无运行日志', ol); return; }
  for (const e of [...logs].sort((a, b) => a.time - b.time)) h('li', {}, `[${fmtClock(e.time, true)}] ${e.text}`, ol);
}

/* === 视图二：摄像头管理与自适应多层正交 SVG 拓扑（V3 04，P0-E, P1-J, P1-K） === */
const isCamerasEditable = () => state.camerasLoadState === 'loaded' && !state.camerasSaving;
const getCamFlag = (id, cam = state.draft[id]) => (state.camFlags[id] ||= { mode: isRtspCam(cam) ? 'rtsp' : 'file', sourceTouched: false, timeEdited: false, timeCleared: false });

function switchPage(target) {
  if (target === state.page) return;
  if (state.page === 'cameras' && state.camerasSaving) return showToast('配置正在保存中，请稍候…');
  if (state.page === 'cameras' && state.draftDirty) { $('leaveConfirmBackdrop').hidden = false; return; }
  applyPageSwitch(target);
}
function applyPageSwitch(target) {
  state.page = target; const isCam = target === 'cameras';
  $('workView').hidden = isCam; $('camerasView').hidden = !isCam;
  $('navWorkbench').toggleAttribute('aria-current', !isCam); if (!isCam) $('navWorkbench').setAttribute('aria-current', 'page');
  $('navCameras').toggleAttribute('aria-current', isCam); if (isCam) $('navCameras').setAttribute('aria-current', 'page');
  if (isCam) { if (state.camerasLoadState === 'loaded') initCameraDraft(); renderCamerasPage(); }
}
on('navWorkbench', 'click', () => switchPage('workbench'));
on('navCameras', 'click', () => switchPage('cameras'));
on('leaveStayBtn', 'click', () => { $('leaveConfirmBackdrop').hidden = true; });
on('leaveDiscardBtn', 'click', () => { $('leaveConfirmBackdrop').hidden = true; ++state.draftGen; state.draftDirty = false; applyPageSwitch('workbench'); });

function initCameraDraft() {
  ++state.draftGen; state.draft = structuredClone(state.cameras); state.draftDirty = false; state.camFlags = {};
  for (const [id, cam] of Object.entries(state.draft)) state.camFlags[id] = { mode: isRtspCam(cam) ? 'rtsp' : 'file', sourceTouched: false, timeEdited: false, timeCleared: false };
  const ids = Object.keys(state.draft);
  if (!state.selectedCameraId || !state.draft[state.selectedCameraId]) state.selectedCameraId = ids[0] || null;
  state.neighborSearch = ''; $('neighborSearchInput').value = ''; $('removeConfirmBox').hidden = true;
}
const markDraftDirty = () => { state.draftDirty = true; setHidden(['draftDirtyBadge', 'resetDraftBtn'], false); };

function updateSaveButtonState() {
  const loaded = state.camerasLoadState === 'loaded', saving = state.camerasSaving, up = state.pendingUploads > 0;
  $('saveCamerasBtn').disabled = !loaded || saving || up;
  $('saveCamerasBtn').textContent = !loaded ? (state.camerasLoadState === 'loading' ? '加载中…' : '等待加载') : (saving ? '保存中…' : (up ? `上传中 (${state.pendingUploads})…` : '保存配置'));
  $('addCameraBtn').disabled = $('resetDraftBtn').disabled = !loaded || saving;
}

function renderCamerasPage() {
  updateSaveButtonState();
  if (state.camerasLoadState !== 'loaded') {
    const isErr = state.camerasLoadState === 'error';
    $('camerasSummaryTitle').textContent = isErr ? '摄像头管理　配置加载失败' : '摄像头管理　正在加载配置…';
    $('topologyTitle').textContent = '有向邻接拓扑图';
    setHidden(['draftDirtyBadge', 'resetDraftBtn', 'cameraEditorContent'], true);
    $('cameraEditorEmpty').hidden = false;
    $('cameraEditorEmpty').textContent = isErr ? '摄像头配置加载失败，请重新加载后再编辑或保存' : '正在加载摄像头配置，加载完成前暂不可编辑或保存…';
    $('topologyStage').replaceChildren(h('div', { class: 'empty-box', style: { flexDirection: 'column', gap: '10px' } }, [
      h('span', {}, isErr ? '未能获取服务端摄像头配置，为防止空表覆盖已锁定保存' : '正在加载服务端摄像头配置…'),
      isErr ? btn('btn btn-sm btn-overlay', '重新加载配置', () => loadCameras({ reinitDraft: true, showLoadedToast: true })) : null,
    ]));
    return;
  }
  const entries = Object.entries(state.draft);
  const edgesN = entries.reduce((s, [id, c]) => s + new Set((c.neighbors || []).filter(nb => nb !== id && state.draft[nb])).size, 0);
  const fSet = new Set(entries.map(([, c]) => detectFloor(c)).filter(Boolean));
  $('camerasSummaryTitle').textContent = `摄像头管理　${entries.length} 路 · ${fSet.size ? `${fSet.size} 层` : '单层视图'} · ${edgesN} 条有向邻接`;
  $('topologyTitle').textContent = fSet.size >= 2 ? `${fSet.size} 层有向拓扑图` : '有向邻接拓扑图';
  setHidden(['draftDirtyBadge', 'resetDraftBtn'], !state.draftDirty);
  $('cameraEditorEmpty').textContent = '点击左侧拓扑中的机位进行编辑，或点击「添加摄像头」';
  renderTopologySVG(); renderCameraEditor();
}

function computeAdaptiveTopologyLayout(camMap) {
  const ids = Object.keys(camMap);
  if (!ids.length) return { floors: [], pos: {}, svgW: 928, svgH: 320, edges: [] };
  const buckets = new Map(), anyFloor = ids.some(id => Boolean(detectFloor(camMap[id])));
  for (const id of ids) {
    const f = anyFloor ? (detectFloor(camMap[id]) || '未分组') : '全部机位';
    if (!buckets.has(f)) buckets.set(f, []);
    buckets.get(f).push(id);
  }
  const sortedFloors = [...buckets.keys()].sort((a, b) => {
    if (a === '未分组' || b === '未分组') return a === '未分组' ? 1 : -1;
    const [ka0, ka1] = floorSortKey(a), [kb0, kb1] = floorSortKey(b);
    return ka0 !== kb0 ? ka0 - kb0 : ka1.localeCompare(kb1);
  });
  const floorOf = {};
  for (const f of sortedFloors) for (const id of buckets.get(f)) floorOf[id] = f;
  const edges = [];
  for (const id of ids) { const seen = new Set(); for (const nb of camMap[id].neighbors || []) if (nb !== id && camMap[nb] && !seen.has(nb)) { seen.add(nb); edges.push({ from: id, to: nb }); } }

  const maxPer = Math.max(...sortedFloors.map(f => buckets.get(f).length));
  const cols = maxPer <= 2 ? Math.max(1, maxPer) : (maxPer <= 9 ? 3 : 4);
  const colOrder = cols === 3 ? [0, 2, 1] : Array.from({ length: cols }, (_, i) => i);
  const prefCol = {}, bBot = new Set(), bTop = new Set();

  for (let fi = 0; fi < sortedFloors.length - 1; fi++) {
    const uF = sortedFloors[fi], lF = sortedFloors[fi + 1], pairs = [], seenP = new Set();
    for (const e of edges) {
      const [u, l] = floorOf[e.from] === uF && floorOf[e.to] === lF ? [e.from, e.to] : (floorOf[e.from] === lF && floorOf[e.to] === uF ? [e.to, e.from] : [null, null]);
      if (u && l && !seenP.has(`${u}|${l}`)) {
        seenP.add(`${u}|${l}`);
        pairs.push({ u, l, bi: edges.some(x => x.from === l && x.to === u) && edges.some(x => x.from === u && x.to === l) });
      }
    }
    pairs.sort((a, b) => (b.bi ? 1 : 0) - (a.bi ? 1 : 0)).forEach((p, i) => {
      const c = colOrder[i % colOrder.length];
      if (prefCol[p.u] === undefined) prefCol[p.u] = c;
      if (prefCol[p.l] === undefined) prefCol[p.l] = c;
      bBot.add(p.u); bTop.add(p.l);
    });
  }

  const cardW = 240, cardH = 74, colGap = 70, rowGap = 56, padX = 34, hdrH = 44, padBot = 24, corH = 120;
  const svgW = Math.max(928, padX * 2 + cols * cardW + (cols - 1) * colGap), pos = {}, floors = [];
  let cy = 12;

  sortedFloors.forEach((fname, fi) => {
    const fIds = buckets.get(fname), rows = Math.max(1, Math.ceil(fIds.length / cols));
    const grid = Array.from({ length: rows }, () => Array(cols).fill(null)), placed = new Set();
    for (const id of fIds) {
      if (prefCol[id] === undefined) continue;
      const tr = bTop.has(id) ? 0 : (bBot.has(id) ? rows - 1 : 0);
      if (grid[tr][prefCol[id]] === null) { grid[tr][prefCol[id]] = id; placed.add(id); }
    }
    const unplaced = fIds.filter(id => !placed.has(id)), inDeg = Object.fromEntries(fIds.map(id => [id, 0]));
    for (const e of edges) if (floorOf[e.from] === fname && floorOf[e.to] === fname) inDeg[e.to]++;
    const ordered = [], seenO = new Set(placed);
    const pushChain = sId => { const q = [sId]; while (q.length) for (const nb of camMap[q.shift()]?.neighbors || []) if (floorOf[nb] === fname && !seenO.has(nb)) { seenO.add(nb); ordered.push(nb); q.push(nb); } };
    const rightA = grid[0][cols - 1], leftA = grid[0][0];
    const intraOut = id => (camMap[id]?.neighbors || []).filter(nb => floorOf[nb] === fname && nb !== id).length;
    const topRight = Boolean(rightA && (!leftA || intraOut(rightA) > intraOut(leftA)));
    for (const a of [...grid[0].filter(Boolean)].reverse()) pushChain(a);
    for (const r of unplaced.filter(id => !seenO.has(id)).sort((a, b) => inDeg[a] - inDeg[b])) if (!seenO.has(r)) { seenO.add(r); ordered.push(r); pushChain(r); }
    for (const id of unplaced) if (!seenO.has(id)) { seenO.add(id); ordered.push(id); }

    const slots = [];
    for (let r = 0; r < rows; r++) {
      const rtl = topRight ? (r % 2 === 0) : (r % 2 === 1 && rows > 1);
      for (let s = 0; s < cols; s++) { const c = rtl ? (cols - 1 - s) : s; if (grid[r][c] === null) slots.push([r, c]); }
    }
    ordered.forEach((id, i) => { if (slots[i]) grid[slots[i][0]][slots[i][1]] = id; });

    const fH = hdrH + rows * cardH + (rows - 1) * rowGap + padBot, totalW = cols * cardW + (cols - 1) * colGap, baseX = Math.round((svgW - totalW) / 2);
    for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) {
      const id = grid[r][c]; if (!id) continue;
      const x = baseX + c * (cardW + colGap), y = cy + hdrH + r * (cardH + rowGap);
      pos[id] = { id, floor: fname, floorIdx: fi, row: r, col: c, x, y, w: cardW, h: cardH, cx: x + cardW / 2, cy: y + cardH / 2, baseX, totalRowW: totalW };
    }
    floors.push({ name: fname, floorIdx: fi, x: 12, y: cy, w: svgW - 24, h: fH, rows });
    cy += fH + (fi < sortedFloors.length - 1 ? corH : 12);
  });
  return { floors, pos, svgW, svgH: cy, edges, corridorH: corH };
}

function routeOrthoEdge(a, b, layout, lanes) {
  if (a.floorIdx === b.floorIdx) {
    if (a.row === b.row && Math.abs(a.col - b.col) === 1) { const r = b.col > a.col; return { d: `M ${r ? a.x + a.w : a.x} ${a.cy} L ${r ? b.x : b.x + b.w} ${b.cy}`, pillPos: null }; }
    if (a.col === b.col && Math.abs(a.row - b.row) === 1) {
      if (b.row > a.row) return { d: `M ${a.cx} ${a.y + a.h} L ${b.cx} ${b.y}`, pillPos: null };
      const l = a.col === 0, gx = l ? 20 : layout.svgW - 20;
      return { d: `M ${l ? a.x : a.x + a.w} ${a.cy} L ${gx} ${a.cy} L ${gx} ${b.cy} L ${l ? b.x : b.x + b.w} ${b.cy}`, pillPos: null };
    }
    if (a.row !== b.row) {
      const down = b.row > a.row, midY = (down ? a.y + a.h : b.y + b.h) + 26 + ((lanes.gutter++ % 3) - 1) * 8, sx = a.cx + (b.col < a.col ? -36 : 36);
      return { d: `M ${sx} ${down ? a.y + a.h : a.y} L ${sx} ${midY} L ${b.cx} ${midY} L ${b.cx} ${down ? b.y : b.y + b.h}`, pillPos: null };
    }
    const midY = a.y + a.h + 18 + (lanes.gutter++ % 2) * 8;
    return { d: `M ${a.cx} ${a.y + a.h} L ${a.cx} ${midY} L ${b.cx} ${midY} L ${b.cx} ${b.y + b.h}`, pillPos: null };
  }
  const upper = a.floorIdx < b.floorIdx ? a : b, aUp = a.floorIdx < b.floorIdx;
  const y1 = aUp ? a.y + a.h : a.y, y2 = aUp ? b.y : b.y + b.h;
  const corMidY = layout.floors[upper.floorIdx].y + layout.floors[upper.floorIdx].h + layout.corridorH / 2;
  if (Math.abs(a.cx - b.cx) <= 2) return { d: `M ${a.cx} ${y1} L ${b.cx} ${y2}`, pillPos: { x: a.cx < layout.svgW / 2 ? a.cx + 102 : a.cx - 94, y: corMidY + 4 } };
  const laneY = corMidY + ((lanes.cross++ % 3) - 1) * 18;
  return { d: `M ${a.cx} ${y1} L ${a.cx} ${laneY} L ${b.cx} ${laneY} L ${b.cx} ${y2}`, pillPos: { x: (a.cx + b.cx) / 2, y: laneY - 12 } };
}

function renderTopologySVG() {
  const stage = $('topologyStage'); stage.replaceChildren();
  const camMap = state.draft, ids = Object.keys(camMap);
  if (!ids.length) { h('div', { class: 'empty-box' }, '暂无摄像头配置，请点击右上角「添加摄像头」', stage); return; }
  const layout = computeAdaptiveTopologyLayout(camMap), selId = state.selectedCameraId;
  const outSet = new Set(selId && camMap[selId] ? (camMap[selId].neighbors || []).filter(k => camMap[k] && k !== selId) : []);
  const inSet = new Set(selId ? Object.entries(camMap).filter(([k, c]) => k !== selId && (c.neighbors || []).includes(selId)).map(([k]) => k) : []);
  const sC = selId ? getCamCodeById(selId, camMap) : '';
  $('topologyLegend').replaceChildren(...[
    ['cyan', ` 当前选中出向${sC && outSet.size ? `（${sC}→${[...outSet].map(k => getCamCodeById(k, camMap)).join('/')}）` : ''}`],
    ['light', ` 入向${sC && inSet.size ? `（${[...inSet].map(k => getCamCodeById(k, camMap)).join('/')}→${sC}）` : ''}`],
    ['dim', ' 其余邻接'],
  ].map(([sw, t]) => h('span', { class: 'legend-item' }, [h('span', { class: `line-swatch ${sw}` }), t])));

  const svg = svgEl('svg', { class: 'topology-svg', viewBox: `0 0 ${layout.svgW} ${layout.svgH}`, role: 'img', 'aria-label': '摄像头有向邻接拓扑图' }, null, stage);
  const defs = svgEl('defs', {}, null, svg);
  for (const [mid, fill, sz] of [['v3-arrow-dim', '#4B6680', 6], ['v3-arrow-in', '#A9BED1', 7], ['v3-arrow-cyan', '#4DD9F5', 7]]) {
    svgEl('marker', { id: mid, viewBox: '0 0 10 10', refX: 8, refY: 5, markerWidth: sz, markerHeight: sz, orient: 'auto-start-reverse' }, svgEl('path', { d: 'M 0 1.5 L 9 5 L 0 8.5 z', fill }), defs);
  }
  layout.floors.forEach((fl, i) => {
    svgEl('rect', { x: fl.x, y: fl.y, width: fl.w, height: fl.h, rx: 8, fill: '#101E2C', stroke: '#30465B', 'stroke-width': 1 }, null, svg);
    svgEl('text', { x: fl.x + 16, y: fl.y + 24, fill: '#A9BED1', 'font-size': 13, 'font-weight': 600 }, fl.name, svg);
    if (i < layout.floors.length - 1) {
      const cy = fl.y + fl.h + 12;
      svgEl('rect', { x: fl.x, y: cy, width: fl.w, height: layout.corridorH - 24, rx: 8, fill: '#09121D', stroke: '#30465B', 'stroke-width': 1, 'stroke-dasharray': '4 4' }, null, svg);
      svgEl('text', { x: layout.svgW / 2, y: cy + 20, 'text-anchor': 'middle', fill: '#4B6680', 'font-size': 12 }, `跨层连线走廊（${fl.name} ↔ ${layout.floors[i + 1].name}）`, svg);
    }
  });

  const edgeSet = new Set(layout.edges.map(e => `${e.from}|${e.to}`)), handled = new Set(), rendered = [];
  for (const e of layout.edges) {
    const isBi = edgeSet.has(`${e.to}|${e.from}`);
    if (isBi) { const pk = [e.from, e.to].sort().join('||'); if (handled.has(pk)) continue; handled.add(pk); }
    const role = (e.from === selId || (isBi && e.to === selId)) ? 'cyan' : (e.to === selId ? 'in' : 'dim');
    rendered.push({ ...e, isBi, role, p: role === 'cyan' ? 2 : (role === 'in' ? 1 : 0) });
  }
  rendered.sort((a, b) => a.p - b.p);
  const styles = { cyan: ['#4DD9F5', 2.4, 'url(#v3-arrow-cyan)'], in: ['#A9BED1', 1.9, 'url(#v3-arrow-in)'], dim: ['#4B6680', 1.5, 'url(#v3-arrow-dim)'] };
  const lanes = { gutter: 0, cross: 0 };
  for (const e of rendered) {
    const a = layout.pos[e.from], b = layout.pos[e.to]; if (!a || !b) continue;
    const [stroke, sw, mk] = styles[e.role], { d, pillPos } = routeOrthoEdge(a, b, layout, lanes);
    svgEl('path', { d, fill: 'none', stroke, 'stroke-width': sw, 'marker-end': mk, 'marker-start': e.isBi ? mk : null }, null, svg);
    if (pillPos) {
      const cA = getCamCodeById(e.from, camMap), cB = getCamCodeById(e.to, camMap), txt = e.isBi ? `跨层 ${cA}↔${cB}（双向）` : `跨层 ${cA}→${cB}`, pw = Math.max(118, txt.length * 10 + 18), ic = e.role === 'cyan';
      svgEl('rect', { x: pillPos.x - pw / 2, y: pillPos.y - 13, width: pw, height: 24, rx: 4, fill: '#182A3B', stroke: ic ? '#4DD9F5' : '#30465B', 'stroke-width': 1 }, null, svg);
      svgEl('text', { x: pillPos.x, y: pillPos.y + 3, 'text-anchor': 'middle', fill: ic ? '#4DD9F5' : '#A9BED1', 'font-size': 11, 'font-weight': ic ? 600 : 400 }, txt, svg);
    }
  }
  ids.forEach((id, idx) => {
    const p = layout.pos[id], cam = camMap[id]; if (!p || !cam) return;
    const meta = parseCamLabel(cam, idx), isSel = id === selId, isOut = outSet.has(id), isIn = inSet.has(id), hasOut = (cam.neighbors || []).some(k => k !== id && camMap[k]);
    const pick = () => { if (!isCamerasEditable()) return; state.selectedCameraId = id; $('removeConfirmBox').hidden = true; renderCamerasPage(); };
    const sub = [getCamFlag(id, cam).mode === 'rtsp' ? 'RTSP' : (cam.media ? 'MP4' : '未绑源'), fmtClock(camStartEpoch(cam)), isSel ? '已选中' : (!hasOut ? '无出向' : '')].filter(Boolean).join(' · ');
    const g = svgEl('g', { class: `topo-node${isSel ? ' selected' : ''}${isOut ? ' out-target' : ''}${isIn ? ' in-source' : ''}`, tabindex: '0', role: 'button', 'aria-label': `选择机位 ${cam.name || meta.code}` }, [
      svgEl('rect', { class: 'topo-card-rect', x: p.x, y: p.y, width: p.w, height: p.h, rx: 8, fill: '#182A3B', stroke: (isSel || isOut) ? '#4DD9F5' : (isIn ? '#A9BED1' : '#30465B'), 'stroke-width': isSel ? 2.5 : ((isOut || isIn) ? 1.3 : 1) }),
      svgEl('text', { x: p.x + 14, y: p.y + 28, fill: isSel ? '#4DD9F5' : '#F1F6FC', 'font-size': 14, 'font-weight': 600 }, `${meta.code} ${meta.title.length > 10 ? meta.title.slice(0, 10) + '…' : meta.title}`),
      svgEl('text', { x: p.x + 14, y: p.y + 54, fill: isSel ? '#F1F6FC' : (hasOut ? '#A9BED1' : '#93A6BA'), 'font-size': 12, 'font-family': 'SF Mono, JetBrains Mono, ui-monospace, monospace' }, sub),
    ], svg);
    g.addEventListener('click', pick);
    g.addEventListener('keydown', ev => { if (ev.key === 'Enter' || ev.key === ' ') { ev.preventDefault(); pick(); } });
  });
}

/* === 单机位编辑抽屉、守卫封装与保存校验 === */
const EDITOR_IDS = ['camNameInput', 'camRecordedInput', 'camUploadBtn', 'camClearFileBtn', 'camStreamInput', 'camDurationInput', 'camClearStreamBtn', 'neighborSearchInput', 'removeCameraBtn', 'removeConfirmBtn', 'removeCancelBtn'];

function renderCameraEditor() {
  const id = state.selectedCameraId, cam = id ? state.draft[id] : null;
  $('cameraEditorEmpty').hidden = Boolean(cam); $('cameraEditorContent').hidden = !cam;
  if (!cam) return;
  const locked = !isCamerasEditable(), flags = getCamFlag(id, cam), meta = parseCamLabel(cam, Math.max(0, Object.keys(state.draft).indexOf(id)));
  $('editorTitle').replaceChildren(h('span', { class: 'mono cyan' }, meta.code), ` ${meta.title}`);

  const hasStream = Boolean((cam.stream || '').trim());
  const saved = state.cameras[id], sameMedia = Boolean(cam.media && saved?.media === cam.media), sMissing = Boolean(sameMedia && saved?.source_kind === 'missing');
  const legacyDual = Boolean((cam.media || '').trim() && hasStream && !flags.sourceTouched);
  const srcBadge = $('editorSourceBadge');
  if (legacyDual) { srcBadge.className = 'source-pill rtsp'; srcBadge.textContent = '来源冲突（需二选一）'; }
  else if (sMissing) { srcBadge.className = 'source-pill missing'; srcBadge.textContent = '录像文件缺失'; }
  else { srcBadge.className = 'source-pill editing'; srcBadge.textContent = '当前编辑'; }

  const dur = getCamMediaDuration(cam);
  $('editorDurBadge').hidden = true;

  const inc = Object.entries(state.draft).filter(([k, c]) => k !== id && (c.neighbors || []).includes(id)).map(([k]) => getCamCodeById(k, state.draft));
  const out = (cam.neighbors || []).filter(k => k !== id && state.draft[k]).map(k => getCamCodeById(k, state.draft));
  $('editorInBadge').textContent = `入向：${inc.length ? inc.join('、') : '无'}`;
  $('editorOutBadge').textContent = `出向：${out.length ? out.join('、') : '无'}`;

  $('camNameInput').value = cam.name || '';
  $('camRecordedInput').value = camToLocalInputValue(cam, flags.timeCleared);

  if (cam.media) {
    $('camFileStatus').textContent = sMissing ? '录像文件缺失（请重新上传 MP4）' : (dur !== null ? `已绑定 MP4 · 实测 ${dur.toFixed(1)}s` : '已绑定 MP4 · 时长未知');
    $('camFileSub').textContent = sMissing ? `原媒体标识 ${cam.media.slice(0, 8)}… 在服务端不存在` : (sameMedia ? `媒体标识 ${cam.media.slice(0, 8)}…` : '已上传待保存绑定');
    $('camUploadBtn').textContent = '更换 MP4'; $('camClearFileBtn').hidden = false;
  } else {
    $('camFileStatus').textContent = hasStream ? '已启用 RTSP（未绑 MP4）' : '尚未上传 MP4 录像';
    $('camFileSub').textContent = hasStream ? '上传本地 MP4 将自动切换并清空 RTSP 地址' : '单份 MP4 文件，上传后点击右上角保存生效';
    $('camUploadBtn').textContent = '上传 MP4'; $('camClearFileBtn').hidden = true;
  }

  // P1-3：RTSP 收纳在默认折叠的 <details>（已配置或双源冲突时自动展开）
  const rtspDetails = $('rtspDetails'), rtspSummary = rtspDetails.querySelector('summary'), rtspSummaryText = $('rtspSummaryText');
  $('camStreamInput').value = cam.stream || '';
  $('camDurationInput').value = Number.isFinite(cam.duration) ? String(cam.duration) : '20';
  $('camClearStreamBtn').hidden = !hasStream;
  if (hasStream || legacyDual) {
    rtspDetails.open = true;
    rtspSummaryText.textContent = legacyDual ? '无凭据 RTSP · 来源冲突（请清除其一）' : '无凭据 RTSP · 按需采集（已启用）';
    rtspSummary.classList.add('active');
  } else {
    rtspDetails.open = false;
    rtspSummaryText.textContent = '无凭据 RTSP · 按需采集（未启用）';
    rtspSummary.classList.remove('active');
  }
  for (const cid of EDITOR_IDS) if ($(cid)) $(cid).disabled = locked;
  renderNeighborCheckboxes(id, cam, locked);
}

function renderNeighborCheckboxes(selfId, selfCam, locked = !isCamerasEditable()) {
  const list = $('neighborCheckList'); list.replaceChildren();
  const q = state.neighborSearch.trim().toLowerCase(), selNbs = new Set((selfCam.neighbors || []).filter(k => k !== selfId && state.draft[k]));
  $('camNeighborsCount').textContent = `已选 ${selNbs.size} 路`;
  const others = Object.entries(state.draft).filter(([k]) => k !== selfId);
  if (!others.length) { h('div', { class: 'tick muted', style: { padding: '8px' } }, '请先添加其他机位', list); return; }
  const groups = new Map(), allKeys = Object.keys(state.draft);
  for (const [k, c] of others) {
    const meta = parseCamLabel(c, allKeys.indexOf(k));
    if (q && !`${meta.floor} ${meta.code} ${c.name}`.toLowerCase().includes(q)) continue;
    const gName = meta.floor || '全部机位';
    if (!groups.has(gName)) groups.set(gName, []);
    groups.get(gName).push({ id: k, meta, checked: selNbs.has(k) });
  }
  // P1-4：含已勾选项的楼层分组置顶，组内已勾选项置顶并青框高亮
  const sortedG = [...groups.keys()].sort((a, b) => {
    const ha = groups.get(a).some(x => x.checked) ? 1 : 0, hb = groups.get(b).some(x => x.checked) ? 1 : 0;
    if (ha !== hb) return hb - ha;
    const [ka0, ka1] = floorSortKey(a), [kb0, kb1] = floorSortKey(b);
    return ka0 !== kb0 ? ka0 - kb0 : ka1.localeCompare(kb1);
  });
  if (!sortedG.length) { h('div', { class: 'tick muted', style: { padding: '8px' } }, '无匹配机位', list); return; }
  for (const gName of sortedG) {
    h('div', { class: 'nb-group-title' }, gName, list);
    for (const item of groups.get(gName).sort((a, b) => (b.checked ? 1 : 0) - (a.checked ? 1 : 0))) {
      const cb = h('input', { type: 'checkbox', checked: item.checked, disabled: locked, onchange: () => {
        if (!isCamerasEditable()) return;
        const cur = new Set((selfCam.neighbors || []).filter(k => k !== selfId && state.draft[k]));
        cb.checked ? cur.add(item.id) : cur.delete(item.id);
        selfCam.neighbors = [...cur]; markDraftDirty(); renderCamerasPage();
      } });
      h('label', { class: `nb-item${item.checked ? ' checked' : ''}` }, [cb, h('span', { class: 'tabular-nums' }, `${item.meta.floor ? item.meta.floor + ' · ' : ''}${item.meta.code} ${item.meta.title}`)], list);
    }
  }
}

function onCamEdit(elemId, evt, handler, requireSel = true) {
  on(elemId, evt, e => {
    if (!isCamerasEditable()) return;
    if (!requireSel) return handler(e);
    const id = state.selectedCameraId, cam = state.draft[id];
    if (cam) handler(e, id, cam, getCamFlag(id, cam));
  });
}

onCamEdit('camNameInput', 'input', (e, id, cam) => {
  cam.name = e.target.value; markDraftDirty();
  const m = parseCamLabel(cam, Math.max(0, Object.keys(state.draft).indexOf(id)));
  $('editorTitle').replaceChildren(h('span', { class: 'mono cyan' }, m.code), ` ${m.title}`);
  renderTopologySVG();
});
onCamEdit('camRecordedInput', 'input', (e, _id, cam, f) => {
  f.timeEdited = true;
  if (!e.target.value) { f.timeCleared = true; delete cam.recorded_at; delete cam.offset; markDraftDirty(); return renderTopologySVG(); }
  const parsed = parseLocalInputValue(e.target.value);
  if (Number.isFinite(parsed)) { f.timeCleared = false; cam.recorded_at = parsed; delete cam.offset; markDraftDirty(); renderTopologySVG(); }
});
onCamEdit('camUploadBtn', 'click', () => $('camFileInput').click(), false);

on('camFileInput', 'change', async e => {
  const file = e.target.files?.[0]; e.target.value = '';
  const camId = state.selectedCameraId;
  if (!isCamerasEditable() || !file || !camId || !state.draft[camId]) return;
  const myDraftGen = state.draftGen, seq = (state.uploadSeq[camId] || 0) + 1;
  state.uploadSeq[camId] = seq; state.pendingUploads++; updateSaveButtonState(); clearError();
  try {
    const res = await api('/api/upload', file);
    if (myDraftGen !== state.draftGen || state.uploadSeq[camId] !== seq || !state.draft[camId] || state.camerasSaving) return;
    const durVal = Number.isFinite(res.media_duration_s) && res.media_duration_s > 0 ? res.media_duration_s : null;
    const hadStream = Boolean((state.draft[camId].stream || '').trim());
    Object.assign(state.draft[camId], { media: res.media, media_duration_s: durVal });
    delete state.draft[camId].stream;
    Object.assign(getCamFlag(camId), { mode: 'file', sourceTouched: true });
    markDraftDirty();
    showToast(`录像上传成功（${durVal !== null ? `实测 ${durVal.toFixed(1)}s` : '时长未知（保存后请核对查询结束时间）'}）${hadStream ? '，已自动清空 RTSP' : ''}，点击「保存配置」生效`);
  } catch (err) {
    if (myDraftGen === state.draftGen && state.uploadSeq[camId] === seq) showError(`上传录像失败：${formatApiError(err)}`);
  } finally {
    state.pendingUploads = Math.max(0, state.pendingUploads - 1); updateSaveButtonState();
    if (state.page === 'cameras') renderCamerasPage();
  }
});

onCamEdit('camClearFileBtn', 'click', (_e, id, cam, f) => {
  state.uploadSeq[id] = (state.uploadSeq[id] || 0) + 1;
  delete cam.media; cam.media_duration_s = null;
  f.sourceTouched = true; f.mode = (cam.stream || '').trim() ? 'rtsp' : 'file';
  markDraftDirty(); renderCamerasPage();
});
onCamEdit('camStreamInput', 'input', (e, id, cam, f) => {
  state.uploadSeq[id] = (state.uploadSeq[id] || 0) + 1; f.sourceTouched = true;
  const val = e.target.value.trim(), hadMedia = Boolean(cam.media), sum = $('rtspDetails').querySelector('summary'), srcBadge = $('editorSourceBadge');
  if (val) {
    cam.stream = val; delete cam.media; cam.media_duration_s = null; f.mode = 'rtsp';
    $('rtspSummaryText').textContent = '无凭据 RTSP · 按需采集（已启用）'; sum.classList.add('active'); $('camClearStreamBtn').hidden = false;
    srcBadge.className = 'source-pill editing'; srcBadge.textContent = '当前编辑'; $('editorDurBadge').hidden = true;
    if (hadMedia) {
      $('camFileStatus').textContent = '已启用 RTSP（未绑 MP4）'; $('camFileSub').textContent = '上传本地 MP4 将自动切换并清空 RTSP 地址';
      $('camUploadBtn').textContent = '上传 MP4'; $('camClearFileBtn').hidden = true;
      showToast('已填写 RTSP 地址，原本地 MP4 绑定已清除');
    }
  } else {
    delete cam.stream; f.mode = 'file';
    $('rtspSummaryText').textContent = '无凭据 RTSP · 按需采集（未启用）'; sum.classList.remove('active'); $('camClearStreamBtn').hidden = true;
    srcBadge.className = 'source-pill editing'; srcBadge.textContent = '当前编辑'; $('editorDurBadge').hidden = true;
    if (!cam.media) { $('camFileStatus').textContent = '尚未上传 MP4 录像'; $('camFileSub').textContent = '单份 MP4 文件，上传后点击右上角保存生效'; }
  }
  markDraftDirty(); renderTopologySVG();
});
onCamEdit('camClearStreamBtn', 'click', (_e, _id, cam, f) => {
  delete cam.stream; f.mode = 'file'; f.sourceTouched = true;
  markDraftDirty(); renderCamerasPage(); showToast('已清除 RTSP 地址并切回本地 MP4 模式');
});
onCamEdit('camDurationInput', 'input', (e, _id, cam) => { cam.duration = e.target.valueAsNumber; markDraftDirty(); });
on('neighborSearchInput', 'input', e => { state.neighborSearch = e.target.value; if (state.selectedCameraId && state.draft[state.selectedCameraId]) renderNeighborCheckboxes(state.selectedCameraId, state.draft[state.selectedCameraId]); });
onCamEdit('addCameraBtn', 'click', () => {
  const newId = crypto.randomUUID(), existing = Object.values(state.draft);
  state.draft[newId] = { name: `机位 ${existing.length + 1}`, recorded_at: existing.length ? camStartEpoch(existing[0]) : todayMidnight(), duration: 20, neighbors: [] };
  state.camFlags[newId] = { mode: 'file', sourceTouched: true, timeEdited: true, timeCleared: false };
  state.selectedCameraId = newId; markDraftDirty(); renderCamerasPage(); $('camNameInput').focus();
}, false);
onCamEdit('resetDraftBtn', 'click', () => { initCameraDraft(); clearError(); renderCamerasPage(); showToast('已放弃草稿并恢复上次保存的配置'); }, false);
onCamEdit('removeCameraBtn', 'click', (_e, id, cam) => {
  const inc = Object.entries(state.draft).filter(([k, c]) => k !== id && (c.neighbors || []).includes(id)).length;
  const out = (cam.neighbors || []).filter(k => state.draft[k]).length;
  $('removeConfirmText').textContent = `确认从草稿移除「${cam.name || '未命名'}」？将同时清理 ${inc} 条入向和 ${out} 条出向邻接（不会删除硬盘录像文件）。`;
  $('removeConfirmBox').hidden = false;
});
on('removeCancelBtn', 'click', () => { $('removeConfirmBox').hidden = true; });
onCamEdit('removeConfirmBtn', 'click', (_e, id) => {
  state.uploadSeq[id] = (state.uploadSeq[id] || 0) + 1; delete state.draft[id]; delete state.camFlags[id];
  for (const rem of Object.values(state.draft)) rem.neighbors = (rem.neighbors || []).filter(k => k !== id);
  state.selectedCameraId = Object.keys(state.draft)[0] || null; $('removeConfirmBox').hidden = true;
  markDraftDirty(); renderCamerasPage();
});

function validateCamerasDraft(draftMap) {
  const payload = {};
  for (const [id, raw] of Object.entries(draftMap)) {
    const f = getCamFlag(id, raw), name = (raw.name || '').trim();
    if (!name) return { error: `存在未填写名称的机位（${id.slice(0, 6)}），请先补全名称`, focusId: id };
    if ((raw.media || '').trim() && (raw.stream || '').trim() && !f.sourceTouched) return { error: `机位「${name}」同时包含本地录像与 RTSP 流配置，请先明确切换二选一后再保存`, focusId: id };
    const item = structuredClone(raw);
    for (const k of DERIVED_CAMERA_FIELDS) delete item[k];
    item.name = name;
    if (f.timeCleared) return { error: `机位「${name}」的录像起始时间已清空，请填写有效起录时间`, focusId: id };
    if (f.timeEdited) { if (!hasValidRecordedAt(item)) return { error: `机位「${name}」的录像起始时间无效`, focusId: id }; delete item.offset; }
    else if (hasValidRecordedAt(item)) item.recorded_at = Number(item.recorded_at);
    else if (hasValidOffset(item)) { item.offset = Number(item.offset); delete item.recorded_at; }
    else return { error: `机位「${name}」缺少有效的录像起始时间`, focusId: id };

    const dur = raw.duration === undefined ? 20 : Number(raw.duration);
    if (!Number.isFinite(dur) || dur < 1 || dur > 300) return { error: `机位「${name}」的采集秒数必须在 1 到 300 之间`, focusId: id };
    item.duration = dur;
    item.neighbors = [...new Set((raw.neighbors || []).filter(nb => nb !== id && draftMap[nb]))];
    if (typeof raw.floor === 'string') { const fl = raw.floor.trim(); if (fl) item.floor = fl; else delete item.floor; }

    if (f.mode === 'rtsp') {
      const stream = (raw.stream || '').trim(); delete item.media;
      if (stream) {
        let u = null; try { u = new URL(stream); } catch (_) { /* invalid */ }
        if (!u || u.protocol !== 'rtsp:' || !u.hostname || u.username || u.password) return { error: `机位「${name}」的 RTSP 地址无效：请使用无账号密码的 rtsp:// 地址`, focusId: id };
        item.stream = stream;
      } else delete item.stream;
    } else {
      const media = (raw.media || '').trim(); delete item.stream;
      if (media) item.media = media; else delete item.media;
    }
    if (item.media && item.stream) return { error: `机位「${name}」不能同时配置本地录像与 RTSP 流`, focusId: id };
    payload[id] = item;
  }
  return { payload };
}

on('saveCamerasBtn', 'click', async () => {
  if (!isCamerasEditable() || state.pendingUploads > 0) return;
  clearError();
  const check = validateCamerasDraft(state.draft);
  if (check.error) { if (check.focusId) { state.selectedCameraId = check.focusId; renderCamerasPage(); } return showError(check.error); }
  state.camerasSaving = true; updateSaveButtonState(); renderCameraEditor();
  try {
    const saved = await apiWithMeta('/api/cameras', check.payload, { headers: state.camerasEtag ? { 'If-Match': state.camerasEtag } : {} });
    state.cameras = saved.data; if (saved.etag) state.camerasEtag = saved.etag;
    state.probedFailedMedia.clear(); initCameraDraft(); refreshCameraDependentUI();
    showToast(`已保存 ${Object.keys(saved.data).length} 路机位与邻接配置`);
  } catch (err) {
    if (err instanceof ApiClientError && (err.code === 'CAMERAS_CONFLICT' || err.status === 409 || err.status === 412)) {
      showError(`保存摄像头配置发生并发冲突（${err.code || 'CAMERAS_CONFLICT'}），当前草稿已保留。请刷新最新配置后再重新确认修改`, '刷新最新配置', () => loadCameras({ reinitDraft: true, showLoadedToast: true }));
    } else showError(`保存配置失败：${formatApiError(err)}`);
  } finally {
    state.camerasSaving = false; updateSaveButtonState(); if (state.page === 'cameras') renderCamerasPage();
  }
});

/* === 摄像头同步、快捷键与启动初始化（P0-E） === */
async function loadCameras({ reinitDraft = false, showLoadedToast = false } = {}) {
  const loadGen = ++state.camerasLoadGen;
  state.camerasLoadState = 'loading';
  if (state.page === 'cameras') renderCamerasPage();
  try {
    const res = await apiWithMeta('/api/cameras', undefined, { timeoutMs: 20000 });
    if (loadGen !== state.camerasLoadGen) return false;
    state.cameras = res.data; state.camerasEtag = res.etag || null; state.camerasLoadState = 'loaded'; state.probedFailedMedia.clear();
    refreshCameraDependentUI();
    if (state.page === 'cameras') { if (reinitDraft || !state.draftDirty) initCameraDraft(); renderCamerasPage(); }
    else renderWorkspace();
    if (showLoadedToast) showToast(`已刷新最新摄像头配置（共 ${Object.keys(res.data).length} 路）`);
    return true;
  } catch (err) {
    if (loadGen !== state.camerasLoadGen) return false;
    state.camerasLoadState = 'error'; if (state.page === 'cameras') renderCamerasPage();
    showError(`加载摄像头配置失败：${formatApiError(err)}`, '重试加载', () => loadCameras({ reinitDraft: true, showLoadedToast: true }));
    return false;
  }
}

function refreshCameraDependentUI() {
  const sel = $('seedSelect'), prev = sel.value, entries = Object.entries(state.cameras);
  sel.replaceChildren(...entries.map(([id, cam]) => h('option', { value: id }, cam.name)));
  sel.value = state.cameras[prev] ? prev : (entries[0]?.[0] || '');
  const edgesN = entries.reduce((s, [id, c]) => s + (c.neighbors || []).filter(nb => nb !== id && state.cameras[nb]).length, 0);
  $('topologyBadge').textContent = entries.length ? `本机 · ${entries.length} 路 · ${edgesN} 条邻接` : '本机 · 未配置机位';
  syncWindowControls(false); probeMissingMediaDurations();
  if (!state.snapshot && !state.activeJobId) { previewSeedCamera(); renderSummaryBar(); }
}

document.addEventListener('keydown', e => {
  if (e.key !== 'Escape') return;
  if (!$('leaveConfirmBackdrop').hidden) $('leaveConfirmBackdrop').hidden = true;
  else if (state.cropDraft.open) closeCropModal();
  else if (state.inspectMode) setInspectMode(false);
});

async function bootstrap() {
  syncRefCardUI(); setPlaybackRate(1);
  if (await loadCameras({ reinitDraft: true })) {
    const hashKey = location.hash.slice(1);
    if (/^[a-f0-9]{32}$/.test(hashKey)) attachToJob(hashKey);
  }
}
bootstrap();
