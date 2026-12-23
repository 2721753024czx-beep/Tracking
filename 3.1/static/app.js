/* Tracking 3.1 · Stitch V3 指挥工作台前端逻辑（零外部依赖，严格对齐 3.1 server.py 6 路由契约） */
'use strict';

const $ = id => document.getElementById(id);

const el = (tag, attrs = {}, text = null, parent = null) => {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v === undefined || v === null || v === false) continue;
    if (k === 'class') node.className = v;
    else if (k === 'dataset') Object.assign(node.dataset, v);
    else if (k === 'style' && typeof v === 'object') Object.assign(node.style, v);
    else if (k.startsWith('on') && typeof v === 'function') node.addEventListener(k.slice(2), v);
    else if (v === true) node.setAttribute(k, '');
    else node.setAttribute(k, String(v));
  }
  if (text !== null && text !== undefined) node.textContent = String(text);
  if (parent) parent.append(node);
  return node;
};

const svgEl = (tag, attrs = {}, parent = null) => {
  const node = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v !== undefined && v !== null) node.setAttribute(k, String(v));
  }
  if (parent) parent.append(node);
  return node;
};

class ApiClientError extends Error {
  constructor(status, code, message, data = {}) {
    super(message || '请求未完成');
    this.status = status;
    this.code = code || 'REQUEST_FAILED';
    this.data = data || {};
  }
}

async function apiWithMeta(path, payload, extraOpts = {}) {
  const { headers: extraHeaders = {}, timeoutMs } = extraOpts;
  const isFile = payload instanceof File;
  const effectiveTimeout = timeoutMs !== undefined
    ? timeoutMs
    : (isFile ? 0 : (payload === undefined ? 15000 : 30000));

  let controller = null;
  let timerId = null;
  if (effectiveTimeout > 0 && typeof AbortController === 'function') {
    controller = new AbortController();
    timerId = setTimeout(() => controller.abort(), effectiveTimeout);
  }

  let response;
  try {
    const reqHeaders = { ...extraHeaders };
    const opts = payload === undefined
      ? { method: 'GET', headers: reqHeaders }
      : {
          method: 'POST',
          body: isFile ? payload : JSON.stringify(payload),
          headers: {
            'Content-Type': isFile ? 'application/octet-stream' : 'application/json',
            ...reqHeaders,
          },
        };
    if (controller) opts.signal = controller.signal;
    response = await fetch(path, opts);
  } catch (err) {
    if (timerId) clearTimeout(timerId);
    if (err && err.name === 'AbortError') {
      throw new ApiClientError(0, 'REQUEST_TIMEOUT', '请求超时，请检查本机服务状态后重试');
    }
    throw new ApiClientError(0, 'NETWORK_ERROR', '无法连接本机服务，请确认 3.1 后端服务正在运行');
  } finally {
    if (timerId) clearTimeout(timerId);
  }

  let parsed = null;
  const rawText = await response.text();
  if (rawText) {
    try { parsed = JSON.parse(rawText); } catch (_) { parsed = null; }
  }

  if (!response.ok) {
    const code = parsed?.code || `HTTP_${response.status}`;
    const msg = parsed?.error || (response.status === 413
      ? '提交内容体积超过服务端限制'
      : `服务返回异常（HTTP ${response.status}）`);
    throw new ApiClientError(response.status, code, msg, parsed || {});
  }
  if (parsed === null) {
    throw new ApiClientError(response.status, 'INVALID_RESPONSE', '服务返回了无法解析的响应内容');
  }
  return {
    data: parsed,
    etag: response.headers ? (response.headers.get('ETag') || response.headers.get('etag') || null) : null,
    status: response.status,
  };
}

async function api(path, payload, extraOpts = {}) {
  const res = await apiWithMeta(path, payload, extraOpts);
  return res.data;
}

/* ========================================================================= */
/* 全局状态                                                                   */
/* ========================================================================= */
const MIDNIGHT = new Date().setHours(0, 0, 0, 0) / 1000;
const RATES = [0.5, 1, 2];
const MAX_SUMMARY_FAILS = 3;
const MAX_FULL_SNAPSHOT_FAILS = 3;
const MAX_CONCURRENT_PROBES = 4;
const MAX_JOB_CACHE_SIZE = 25;
const DERIVED_CAMERA_FIELDS = ['media_duration_s', 'source_kind'];

const state = {
  page: 'workbench',        // 'workbench' | 'cameras'
  cameras: {},              // 已保存配置（含服务端派生 media_duration_s, source_kind）
  camerasLoadState: 'idle', // 'idle' | 'loading' | 'loaded' | 'error'
  camerasLoadGen: 0,
  camerasEtag: null,
  camerasSaving: false,
  probedDurations: {},      // 前端兜底探测缓存 { [mediaKey]: number }
  probingMedia: new Set(),
  probedFailedMedia: new Set(),

  // 查询条件与时窗保护
  windowMode: 'full',       // 'full' | 'custom'
  userEditedWindow: false,
  editingConditions: true,  // 结果完成后可切为紧凑摘要态，点「修改条件」恢复编辑
  committedRef: {
    dataUrl: '',
    sourceDataUrl: '',
    sourceMode: 'upload',
    rect: null,
    fullImage: false,
  },
  // 按 job_id 持久化/缓存每次提交的参考图与任务期机位元数据（绝不串任务）
  jobRefCache: new Map(),         // Map<jobId, dataUrl>
  jobCameraMetaCache: new Map(),  // Map<jobId, { [camId]: { name, floor, neighbors, orderIdx } }>

  // 单人裁图弹层草稿
  cropDraft: {
    open: false,
    mode: 'upload',         // 'upload' | 'video'
    loadGen: 0,
    activeFileReader: null,
    sourceDataUrl: '',
    imgW: 0,
    imgH: 0,
    rect: null,             // { x, y, w, h } 归一化 0..1
    fullImage: false,
    isWideHint: false,
  },

  // 查找任务生命周期 & P0 防串写代次
  jobGen: 0,
  activeJobId: null,
  pollTimer: null,
  summaryFailCount: 0,
  fullSnapshotFailCount: 0,
  fullSnapshotFailed: null, // { jobId, myGen, autoOpenClip, hydrateQuery, message }
  runningStartMs: 0,
  elapsedTimer: null,
  summaryState: null,       // 运行中 summary 快照
  snapshot: null,           // 完整任务快照（done 后原子替换）
  reviewInFlightGen: null,  // 绑定 jobGen 的审核请求锁
  lastReviewFeedback: null, // { jobId, text, undoClipId, undoDecision, boundRevision }

  // 选中、精查、筛选、回放（严格区分 preview vs clip 模式）
  selectedClipId: null,
  inspectMode: false,
  inspectSampleIdx: 0,
  showTrackBox: true,
  playbackRate: 1,
  playerMode: 'idle',       // 'idle' | 'preview' | 'clip'
  playingClip: null,
  loadedMediaKey: null,
  loadedClipId: null,
  playbackOrigin: 0,
  mediaLoadGen: 0,
  mediaReady: false,
  clipCamFilter: '',
  clipStateFilter: 'all',   // 'all' | 'pending' | 'confirmed' | 'excluded'
  rerankMode: 'none',       // 'none' | 'feedback' (默认关闭，切换任务自动复位)
  rerankReqSeq: 0,
  expandedBreaks: new Set(),

  // 摄像头管理草稿
  draft: {},
  draftGen: 0,
  draftDirty: false,
  selectedCameraId: null,
  neighborSearch: '',
  pendingUploads: 0,
  uploadSeq: {},
  cameraSourceModes: {},    // { [camId]: 'file' | 'rtsp' }
  cameraSourceTouched: {},  // { [camId]: boolean } 显式切换过双源冲突
  cameraTimeEdited: {},     // { [camId]: boolean } 是否手动修改过起录时间
  cameraTimeCleared: {},    // { [camId]: boolean } 是否显式清空了起录时间
};

function isReviewInFlight() {
  return state.reviewInFlightGen !== null && state.reviewInFlightGen === state.jobGen;
}

function isPreviewMode() {
  return state.playerMode === 'preview';
}

function cacheJobRef(jobId, dataUrl) {
  if (!jobId || !dataUrl) return;
  if (state.jobRefCache.has(jobId)) state.jobRefCache.delete(jobId);
  state.jobRefCache.set(jobId, dataUrl);
  while (state.jobRefCache.size > MAX_JOB_CACHE_SIZE) {
    const oldest = state.jobRefCache.keys().next().value;
    state.jobRefCache.delete(oldest);
  }
  try {
    sessionStorage.setItem(`tracking31_job_ref_${jobId}`, dataUrl);
  } catch (_) {
    // 忽略 sessionStorage 配额限制，内存 Map 为主缓存
  }
}

function getJobRefImage(jobId) {
  if (!jobId) return '';
  if (state.jobRefCache.has(jobId)) return state.jobRefCache.get(jobId);
  try {
    const stored = sessionStorage.getItem(`tracking31_job_ref_${jobId}`);
    if (stored) {
      state.jobRefCache.set(jobId, stored);
      return stored;
    }
  } catch (_) {
    // ignore
  }
  return '';
}

function freezeJobCameraMeta(jobId, sourceCameras, snap = null) {
  if (!jobId) return {};
  let frozen = state.jobCameraMetaCache.get(jobId);
  if (!frozen) {
    frozen = {};
    const entries = Object.entries(sourceCameras || {});
    entries.forEach(([cid, cam], idx) => {
      frozen[cid] = {
        name: cam.name || '',
        floor: typeof cam.floor === 'string' ? cam.floor : '',
        neighbors: Array.isArray(cam.neighbors) ? [...cam.neighbors] : [],
        orderIdx: idx,
      };
    });
    if (state.jobCameraMetaCache.size >= MAX_JOB_CACHE_SIZE) {
      const oldest = state.jobCameraMetaCache.keys().next().value;
      state.jobCameraMetaCache.delete(oldest);
    }
    state.jobCameraMetaCache.set(jobId, frozen);
  }
  // 补充接管任务中可能已删除机位的 clip.name（仅补缺，不覆盖已冻结项）
  if (snap?.clips) {
    let nextIdx = Object.keys(frozen).length;
    for (const c of snap.clips) {
      if (c.camera && !frozen[c.camera]) {
        frozen[c.camera] = {
          name: c.name || c.camera.slice(0, 6),
          floor: '',
          neighbors: [],
          orderIdx: nextIdx++,
        };
      }
    }
  }
  return frozen;
}

function getJobCamMap(jobId = null) {
  const id = jobId || state.snapshot?.id || state.summaryState?.id || state.activeJobId;
  if (id && state.jobCameraMetaCache.has(id)) {
    return state.jobCameraMetaCache.get(id);
  }
  return state.cameras;
}

/* ========================================================================= */
/* 通用提示与显式错误横幅                                                     */
/* ========================================================================= */
let toastTimer = null;
function showToast(msg) {
  const box = $('toast');
  box.textContent = msg;
  box.hidden = false;
  if (toastTimer) clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { box.hidden = true; }, 2800);
}

let errorActionHandler = null;
function showError(message, actionLabel = null, onAction = null) {
  $('errorText').textContent = message;
  const actBtn = $('errorActionBtn');
  errorActionHandler = onAction;
  if (actionLabel && onAction) {
    actBtn.textContent = actionLabel;
    actBtn.hidden = false;
  } else {
    actBtn.hidden = true;
  }
  $('errorBanner').hidden = false;
}

function clearError() {
  $('errorBanner').hidden = true;
  errorActionHandler = null;
}

$('errorDismissBtn').addEventListener('click', clearError);
$('errorActionBtn').addEventListener('click', () => {
  const fn = errorActionHandler;
  clearError();
  if (fn) fn();
});

function formatApiError(err, fallback = '操作未完成') {
  if (err instanceof ApiClientError) {
    return err.code && err.code !== 'HTTP_400' ? `${err.message}（${err.code}）` : err.message;
  }
  return err?.message || fallback;
}

/* ========================================================================= */
/* 时间与机位元数据工具                                                       */
/* ========================================================================= */
function absEpoch(t) {
  if (!Number.isFinite(t)) return MIDNIGHT;
  return t < 86400 ? MIDNIGHT + t : t;
}

function hasValidRecordedAt(cam) {
  return Boolean(cam && cam.recorded_at !== null && cam.recorded_at !== undefined && Number.isFinite(cam.recorded_at));
}

function hasValidOffset(cam) {
  return Boolean(cam && cam.offset !== null && cam.offset !== undefined && Number.isFinite(cam.offset));
}

function camStartEpoch(cam) {
  if (!cam) return MIDNIGHT;
  if (hasValidRecordedAt(cam)) return cam.recorded_at;
  if (hasValidOffset(cam)) return MIDNIGHT + cam.offset;
  return MIDNIGHT;
}

function pad2(n) {
  return String(Math.floor(Math.abs(n))).padStart(2, '0');
}

function fmtDate(epoch, treatAsAbsolute = false) {
  const ts = treatAsAbsolute ? epoch : absEpoch(epoch);
  const d = new Date(ts * 1000);
  return `${d.getFullYear()}-${pad2(d.getMonth() + 1)}-${pad2(d.getDate())}`;
}

function fmtClock(epoch, withCentis = false, treatAsAbsolute = false) {
  const ts = treatAsAbsolute ? epoch : absEpoch(epoch);
  if (!withCentis) {
    const d = new Date(Math.round(ts) * 1000);
    return `${pad2(d.getHours())}:${pad2(d.getMinutes())}:${pad2(d.getSeconds())}`;
  }
  const totalCs = Math.round(ts * 100);
  const sec = Math.floor(totalCs / 100);
  const cs = ((totalCs % 100) + 100) % 100;
  const d = new Date(sec * 1000);
  return `${pad2(d.getHours())}:${pad2(d.getMinutes())}:${pad2(d.getSeconds())}.${pad2(cs)}`;
}

function fmtClockWithDay(epoch, refEpoch, withCentis = false) {
  const c = fmtClock(epoch, withCentis);
  if (refEpoch !== undefined && fmtDate(epoch) !== fmtDate(refEpoch)) {
    const d = new Date(absEpoch(epoch) * 1000);
    return `${pad2(d.getMonth() + 1)}-${pad2(d.getDate())} ${c}`;
  }
  return c;
}

function fmtShortRange(start, end) {
  const s = fmtClock(start, true);
  const e = fmtClock(end, true);
  if (s.slice(0, 6) === e.slice(0, 6)) return `${s}–${e.slice(6)}`;
  return `${s}–${e}`;
}

function fmtRelMMSS(sec, withCentis = false) {
  const s = Math.max(0, Number.isFinite(sec) ? sec : 0);
  if (!withCentis) {
    const whole = Math.round(s);
    const wm = Math.floor(whole / 60);
    const ws = whole % 60;
    return `${pad2(wm)}:${pad2(ws)}`;
  }
  const totalCs = Math.round(s * 100);
  const totalSec = Math.floor(totalCs / 100);
  const cs = totalCs % 100;
  const mins = Math.floor(totalSec / 60);
  const remSec = totalSec % 60;
  return `${pad2(mins)}:${pad2(remSec)}.${pad2(cs)}`;
}

function fmtSec2(sec) {
  const s = Math.max(0, Number.isFinite(sec) ? sec : 0);
  return s < 10 ? `0${s.toFixed(2)}` : s.toFixed(2);
}

function toLocalInputValueExact(epoch) {
  if (!Number.isFinite(epoch)) return '';
  const d = new Date(epoch * 1000);
  return `${d.getFullYear()}-${pad2(d.getMonth() + 1)}-${pad2(d.getDate())}T${pad2(d.getHours())}:${pad2(d.getMinutes())}:${pad2(d.getSeconds())}`;
}

function toLocalInputValue(epoch) {
  return toLocalInputValueExact(absEpoch(epoch));
}

function camToLocalInputValue(cam, isCleared = false) {
  if (!cam || isCleared) return '';
  if (hasValidRecordedAt(cam)) return toLocalInputValueExact(cam.recorded_at);
  if (hasValidOffset(cam)) return toLocalInputValueExact(MIDNIGHT + cam.offset);
  return '';
}

function parseLocalInputValue(val) {
  if (!val || typeof val !== 'string') return NaN;
  const ms = Date.parse(val);
  return Number.isFinite(ms) ? ms / 1000 : NaN;
}

function detectFloor(cam) {
  const explicit = typeof cam?.floor === 'string' ? cam.floor.trim() : '';
  if (explicit) return explicit;
  const name = (cam?.name || '').trim();
  const m = name.match(/^(B\d+F?|\d+F|L\d+|[一二三四五六七八九十]+层)/i);
  return m ? m[1].toUpperCase() : '';
}

function floorSortKey(floor) {
  if (!floor) return [999, ''];
  const f = floor.toUpperCase();
  const bm = f.match(/^B(\d+)/);
  if (bm) return [-parseInt(bm[1], 10), f];
  const nm = f.match(/^(\d+)F$/);
  if (nm) return [parseInt(nm[1], 10), f];
  const lm = f.match(/^L(\d+)$/);
  if (lm) return [parseInt(lm[1], 10), f];
  const cnMap = { '一': 1, '二': 2, '三': 3, '四': 4, '五': 5, '六': 6, '七': 7, '八': 8, '九': 9, '十': 10 };
  const cm = f.match(/^([一二三四五六七八九十])层$/);
  if (cm && cnMap[cm[1]]) return [cnMap[cm[1]], f];
  return [500, f];
}

function parseCamLabel(cam, fallbackIdx = 0) {
  const raw = (cam?.name || '').trim() || `未命名 #${fallbackIdx + 1}`;
  const floor = detectFloor(cam);
  const codeMatch = raw.match(/(M\d+|CAM\d+|C\d+)/i);
  const code = codeMatch ? codeMatch[1].toUpperCase() : `#${fallbackIdx + 1}`;
  let title = raw;
  if (floor) {
    title = title.replace(new RegExp(`^${floor.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}[-_\\s]*`, 'i'), '');
  }
  if (codeMatch) {
    title = title.replace(codeMatch[0], '').replace(/^[-_\s]+|[-_\s]+$/g, '');
  }
  if (!title) title = raw;
  return { raw, floor, code, title };
}

function getCamIndex(camId, map = state.cameras) {
  const cam = map?.[camId];
  if (cam && Number.isInteger(cam.orderIdx)) return cam.orderIdx;
  const keys = Object.keys(map || {});
  const idx = keys.indexOf(camId);
  return Math.max(0, idx);
}

function getCamCodeById(camId, map = state.cameras) {
  const cam = map?.[camId];
  if (!cam) return camId ? camId.slice(0, 6) : '';
  return parseCamLabel(cam, getCamIndex(camId, map)).code;
}

function parseClipCamMeta(clip, jobId = null) {
  const camMap = getJobCamMap(jobId);
  const frozenCam = camMap?.[clip.camera];
  const fallbackIdx = getCamIndex(clip.camera, camMap);
  return parseCamLabel(
    { name: frozenCam?.name || clip.name, floor: frozenCam?.floor || '' },
    fallbackIdx
  );
}

function getCamMediaDuration(cam) {
  if (!cam || cam.stream) return null;
  if (Number.isFinite(cam.media_duration_s) && cam.media_duration_s > 0) return cam.media_duration_s;
  if (cam.media && Number.isFinite(state.probedDurations[cam.media])) return state.probedDurations[cam.media];
  return null;
}

function isFileCam(cam) {
  if (!cam) return false;
  if (cam.source_kind) return cam.source_kind === 'file';
  return Boolean(cam.media && !(cam.stream && cam.stream.trim()));
}

function isRtspCam(cam) {
  if (!cam) return false;
  if (cam.source_kind) return cam.source_kind === 'rtsp';
  return Boolean(cam.stream && cam.stream.trim());
}

function getReachableCameraIds(seedId, map = state.cameras) {
  const visited = new Set();
  if (!seedId || !map[seedId]) return visited;
  const q = [seedId];
  visited.add(seedId);
  while (q.length) {
    const cur = q.shift();
    for (const nb of map[cur]?.neighbors || []) {
      if (map[nb] && !visited.has(nb)) {
        visited.add(nb);
        q.push(nb);
      }
    }
  }
  return visited;
}

/* ========================================================================= */
/* 整段时窗计算与用户自定义编辑保护（P0-05, P1-I, P1-P）                       */
/* ========================================================================= */
function probeMissingMediaDurations() {
  const missing = Object.values(state.cameras).filter(
    cam => isFileCam(cam)
      && cam.media
      && getCamMediaDuration(cam) === null
      && !state.probingMedia.has(cam.media)
      && !state.probedFailedMedia.has(cam.media)
  );
  if (!missing.length) return;
  const slots = Math.max(0, MAX_CONCURRENT_PROBES - state.probingMedia.size);
  if (!slots) return;

  for (const cam of missing.slice(0, slots)) {
    const mediaKey = cam.media;
    state.probingMedia.add(mediaKey);
    const v = document.createElement('video');
    v.preload = 'metadata';
    v.muted = true;
    v.src = '/video/' + mediaKey;
    let settled = false;
    const finish = (ok, durationVal) => {
      if (settled) return;
      settled = true;
      state.probingMedia.delete(mediaKey);
      v.onloadedmetadata = null;
      v.onerror = null;
      v.removeAttribute('src');
      v.load();
      if (ok && Number.isFinite(durationVal) && durationVal > 0) {
        state.probedDurations[mediaKey] = durationVal;
      } else {
        state.probedFailedMedia.add(mediaKey);
      }
      syncWindowControls(false);
      // 持续补探测剩余未知时长文件源
      probeMissingMediaDurations();
    };
    v.onloadedmetadata = () => finish(true, v.duration);
    v.onerror = () => finish(false, null);
  }
}

function computeFullWindow(seedId) {
  const allEntries = Object.entries(state.cameras);
  const seedCam = state.cameras[seedId];

  // P1-I：起点为 RTSP 实时流时，优先使用提交时的当前实时窗语义，绝不套用历史录像整段窗
  if (seedCam && isRtspCam(seedCam)) {
    const now = Math.floor(Date.now() / 1000);
    const dur = Math.max(1, Math.round(Number(seedCam.duration) || 20));
    const span = Math.max(60, dur * 2);
    return {
      mode: 'rtsp',
      basis: 'rtsp',
      start: now - 2,
      end: now + span,
      span: span + 2,
      captureDuration: dur,
      knownCount: 0,
      unknownCount: 0,
      totalCount: allEntries.length,
      over24h: false,
    };
  }

  const reachable = getReachableCameraIds(seedId, state.cameras);

  const calcUnion = entries => {
    let minStart = Infinity;
    let maxEnd = -Infinity;
    let known = 0;
    let unknown = 0;
    for (const [, cam] of entries) {
      if (!isFileCam(cam)) continue;
      const st = camStartEpoch(cam);
      const dur = getCamMediaDuration(cam);
      if (dur !== null) {
        minStart = Math.min(minStart, st);
        maxEnd = Math.max(maxEnd, st + dur);
        known++;
      } else {
        unknown++;
      }
    }
    if (!known) return null;
    const start = Math.floor(minStart);
    const end = Math.max(start + 1, Math.ceil(maxEnd));
    return { start, end, span: end - start, known, unknown };
  };

  const allFileEntries = allEntries.filter(([, c]) => isFileCam(c));
  const reachFileEntries = allEntries.filter(([id, c]) => reachable.has(id) && isFileCam(c));

  const allUnion = calcUnion(allFileEntries);
  const reachUnion = calcUnion(reachFileEntries);

  // 优先取全体离线录像外边界（切换 M01/M02 均保持完整 154s）；若全库跨度超 24 小时则自动收缩为起点可达并集
  let chosen = allUnion;
  let basis = 'all';
  if (chosen && chosen.span > 86400 && reachUnion) {
    chosen = reachUnion;
    basis = 'reachable';
  } else if (!chosen && reachUnion) {
    chosen = reachUnion;
    basis = 'reachable';
  }

  if (chosen) {
    return {
      mode: 'file',
      basis,
      start: chosen.start,
      end: chosen.end,
      span: chosen.span,
      knownCount: chosen.known,
      unknownCount: chosen.unknown,
      totalCount: allEntries.length,
      over24h: chosen.span > 86400,
    };
  }

  const fallbackStart = camStartEpoch(seedCam);
  return {
    mode: 'unknown',
    basis: 'unknown',
    start: Math.floor(fallbackStart),
    end: Math.floor(fallbackStart) + 60,
    span: 60,
    knownCount: 0,
    unknownCount: allFileEntries.length,
    totalCount: allEntries.length,
    over24h: false,
  };
}

function syncWindowControls(forceApplyFull = false) {
  const seedId = $('seedSelect').value;
  const full = computeFullWindow(seedId);

  $('seedShortBadge').textContent = seedId ? `${getCamCodeById(seedId)} 起点` : '';

  if (state.windowMode === 'full' || forceApplyFull) {
    if (forceApplyFull) {
      state.windowMode = 'full';
      state.userEditedWindow = false;
    }
    $('startInput').value = toLocalInputValue(full.start);
    $('endInput').value = toLocalInputValue(full.end);
  }

  const curStart = parseLocalInputValue($('startInput').value);
  const curEnd = parseLocalInputValue($('endInput').value);

  $('winFullBtn').classList.toggle('active', state.windowMode === 'full');
  $('winCustomBtn').classList.toggle('active', state.windowMode === 'custom');
  $('winFullBtn').textContent = full.mode === 'rtsp'
    ? '当前实时窗'
    : (full.mode === 'file' ? `整段 ${fmtRelMMSS(full.span)}` : '整段');
  $('customWindowInputs').hidden = state.windowMode !== 'custom';

  if (full.mode === 'rtsp' && state.windowMode === 'full') {
    $('queryDateDisplay').textContent = fmtDate(full.start);
    $('windowRangeText').textContent = `提交时按当前时刻实时采集（约 ${full.span}s 窗口）`;
  } else if (Number.isFinite(curStart) && Number.isFinite(curEnd)) {
    $('queryDateDisplay').textContent = fmtDate(curStart);
    $('windowRangeText').textContent = `${fmtClock(curStart)} 至 ${fmtClockWithDay(curEnd, curStart)}`;
  } else {
    $('queryDateDisplay').textContent = '--';
    $('windowRangeText').textContent = '请填写有效起止时间';
  }

  if (full.mode === 'file') {
    const scopeText = full.basis === 'reachable'
      ? `按起点可达 ${full.knownCount} 路实测跨度`
      : `按 ${full.knownCount} 路实测跨度`;
    $('windowBasisText').textContent = full.unknownCount > 0
      ? `${scopeText}（另有 ${full.unknownCount} 路时长未知）`
      : scopeText;
  } else if (full.mode === 'rtsp') {
    $('windowBasisText').textContent = `RTSP 实时采集口径 · 提交时生效（单路约 ${full.captureDuration}s，跨镜时刻为采集估计）`;
  } else {
    $('windowBasisText').textContent = full.unknownCount > 0
      ? `仅默认 60s · ${full.unknownCount} 路时长未知，请核对结束时间`
      : '尚未绑定离线录像';
  }

  // 检查自定义截断、超 24h、RTSP 历史窗或未知时长告警
  const warnBox = $('windowWarnBox');
  const warnText = $('windowWarnText');
  const restoreBtn = $('restoreFullWinBtn');
  warnBox.hidden = true;
  restoreBtn.hidden = false;
  restoreBtn.textContent = full.mode === 'rtsp' ? '恢复实时窗' : '恢复整段';

  if (Number.isFinite(curStart) && Number.isFinite(curEnd)) {
    if (curEnd <= curStart) {
      warnText.textContent = '结束时间必须晚于开始时间';
      warnBox.hidden = false;
    } else if (curEnd - curStart > 86400) {
      warnText.textContent = '查询跨度超过 24 小时上限，请切换自定义缩短范围';
      restoreBtn.hidden = true;
      warnBox.hidden = false;
    } else if (full.mode === 'rtsp' && state.windowMode === 'custom' && curEnd < Math.floor(Date.now() / 1000) - 5) {
      warnText.textContent = '起点为 RTSP 实时流，自定义结束时间早于当前时刻无法回溯历史录像';
      warnBox.hidden = false;
    } else if (state.windowMode === 'custom' && full.mode === 'file') {
      const reachable = getReachableCameraIds(seedId, state.cameras);
      const lateCams = [];
      for (const cid of reachable) {
        const cam = state.cameras[cid];
        if (!isFileCam(cam)) continue;
        if (camStartEpoch(cam) >= curEnd) {
          lateCams.push(getCamCodeById(cid));
        }
      }
      if (lateCams.length) {
        const shown = lateCams.slice(0, 4).join('、') + (lateCams.length > 4 ? ` 等 ${lateCams.length} 路` : '');
        warnText.textContent = `结束时间早于 ${shown} 起录，后段不在本次范围内`;
        warnBox.hidden = false;
      }
    }

    // P1-P：存在未知 media_duration_s 的文件源时给出明确提示并提醒核对结束时间
    if (warnBox.hidden && full.unknownCount > 0 && full.mode !== 'rtsp') {
      const probing = state.probingMedia.size > 0;
      if (probing) {
        warnText.textContent = `正在补探测 ${full.unknownCount} 路录像时长，请核对查询结束时间`;
      } else if (full.mode === 'unknown') {
        warnText.textContent = `${full.unknownCount} 路录像时长未知，当前默认 60 秒范围，请手动核对查询结束时间`;
      } else {
        warnText.textContent = `有 ${full.unknownCount} 路录像时长未知，整段范围可能偏短，请核对查询结束时间`;
      }
      restoreBtn.hidden = state.windowMode === 'full';
      warnBox.hidden = false;
    }
  }
}

$('winFullBtn').addEventListener('click', () => {
  state.windowMode = 'full';
  state.userEditedWindow = false;
  syncWindowControls(true);
});

$('winCustomBtn').addEventListener('click', () => {
  state.windowMode = 'custom';
  state.userEditedWindow = true;
  syncWindowControls(false);
});

$('restoreFullWinBtn').addEventListener('click', () => {
  const seedId = $('seedSelect').value;
  const full = computeFullWindow(seedId);
  state.windowMode = 'full';
  state.userEditedWindow = false;
  syncWindowControls(true);
  showToast(full.mode === 'rtsp' ? '已恢复 RTSP 当前实时窗口径' : '已恢复按实测录像计算的整段时窗');
});

for (const inputId of ['startInput', 'endInput']) {
  $(inputId).addEventListener('input', () => {
    state.windowMode = 'custom';
    state.userEditedWindow = true;
    syncWindowControls(false);
  });
}

$('seedSelect').addEventListener('change', () => {
  syncWindowControls(false);
  if (!state.snapshot || state.editingConditions) {
    previewSeedCamera();
  }
});

function previewSeedCamera() {
  const seedId = $('seedSelect').value;
  const cam = state.cameras[seedId];
  // P0-B：切入机位预览态时退出精查、清除片段选中并明确标注预览模式，防止看着 B 画面误审 A 片段
  if (state.inspectMode) {
    state.inspectMode = false;
    const workView = $('workView');
    workView.classList.remove('mode-inspect');
    workView.classList.add('mode-workbench');
    $('inspectHeader').hidden = true;
    $('inspectControlsWrap').hidden = true;
    $('inspectSidebar').hidden = true;
    $('inspectBottomBar').hidden = true;
  }
  state.selectedClipId = null;
  state.playingClip = null;
  state.playerMode = 'preview';
  if (cam && isFileCam(cam) && cam.media) {
    const start = camStartEpoch(cam);
    loadVideo(cam.media, 0, `${cam.name} · 起点预览`, false, null, start, 'preview');
    $('playerMetaBadge').textContent = '预览模式 · 点击片段后可核对';
  } else {
    clearVideoPlayer(cam ? `${cam.name} · 暂无本地 MP4 预览` : '当前查看录像');
    state.playerMode = 'preview';
    $('playerMetaBadge').textContent = '预览模式 · 禁审';
  }
  renderWorkspace();
}

/* ========================================================================= */
/* 单人参考图裁图弹层（V3 02，P0-04, P1-M, 浏览器 P2 #3）                     */
/* ========================================================================= */
const CROP_HINT_DEFAULT = '拖动青框可移动位置，拖动四角可调整范围，或在画面空白处重新框选';
const CROP_HINT_WIDE = '检测到横宽图（常见于左右双视图参考图），已默认框选左半区以避开中缝，仍可自由拖动调整';

function defaultCropRect(w, h) {
  if (!w || !h) return { x: 0.25, y: 0.12, w: 0.5, h: 0.76 };
  // 浏览器 P2 #3：横宽图（width/height >= 1.25，含 4:3 双视图参考图）默认将初始框置于左半区单人范围，避免横跨两视图中缝
  if (w / h >= 1.25) {
    return { x: 0.06, y: 0.08, w: 0.38, h: 0.84 };
  }
  const rw = Math.min(0.45, Math.max(0.24, (h * 0.42) / w));
  const rh = 0.74;
  return {
    x: Math.max(0.05, (1 - rw) / 2),
    y: 0.13,
    w: Math.min(0.9, rw),
    h: rh,
  };
}

function invalidateCropLoads() {
  const nextGen = ++state.cropDraft.loadGen;
  if (state.cropDraft.activeFileReader) {
    try { state.cropDraft.activeFileReader.abort(); } catch (_) { /* ignore */ }
    state.cropDraft.activeFileReader = null;
  }
  const img = $('cropSourceImg');
  img.onload = null;
  img.onerror = null;
  $('cropApplyBtn').disabled = true;
  return nextGen;
}

function computeCropPixelBox(rect, imgW, imgH) {
  const x1 = Math.max(0, Math.min(imgW - 1, Math.round(rect.x * imgW)));
  const y1 = Math.max(0, Math.min(imgH - 1, Math.round(rect.y * imgH)));
  const x2 = Math.max(x1 + 1, Math.min(imgW, Math.round((rect.x + rect.w) * imgW)));
  const y2 = Math.max(y1 + 1, Math.min(imgH, Math.round((rect.y + rect.h) * imgH)));
  return { sx: x1, sy: y1, sw: x2 - x1, sh: y2 - y1 };
}

function openCropModal(initialTab = null) {
  if ($('openCropModalBtn').disabled) return;
  const modal = $('cropModalBackdrop');
  const myGen = invalidateCropLoads();
  state.cropDraft.open = true;

  if (initialTab) {
    state.cropDraft.mode = initialTab;
  } else if (state.committedRef.sourceDataUrl) {
    state.cropDraft.mode = state.committedRef.sourceMode || 'upload';
  } else {
    state.cropDraft.mode = 'upload';
  }

  if (state.cropDraft.mode === 'video') {
    captureVideoFrameToCrop();
  } else if (state.committedRef.sourceDataUrl && state.committedRef.sourceMode === 'upload') {
    resetCropDraftVisual();
    loadCropSourceImage(
      state.committedRef.sourceDataUrl,
      state.committedRef.rect ? { ...state.committedRef.rect } : null,
      Boolean(state.committedRef.fullImage),
      myGen
    );
  } else {
    resetCropDraftVisual();
  }

  updateCropModalTabs();
  modal.hidden = false;
}

function closeCropModal() {
  invalidateCropLoads();
  state.cropDraft.open = false;
  cropDrag = null;
  $('cropModalBackdrop').hidden = true;
}

function resetCropDraftVisual() {
  state.cropDraft.sourceDataUrl = '';
  state.cropDraft.imgW = 0;
  state.cropDraft.imgH = 0;
  state.cropDraft.rect = null;
  state.cropDraft.fullImage = false;
  state.cropDraft.isWideHint = false;
  $('cropFullCheck').checked = false;
  $('cropUploadPrompt').hidden = false;
  $('cropUploadPrompt').querySelector('p').textContent = '选择一张包含目标人物的照片，或在上方切换「在录像中框选」';
  $('pickPhotoBtn').hidden = state.cropDraft.mode !== 'upload';
  $('cropCanvasWrap').hidden = true;
  $('cropStageHint').hidden = true;
  $('cropStageHint').textContent = CROP_HINT_DEFAULT;
  $('cropStageHint').classList.remove('wide-hint');
  $('cropPreviewEmpty').hidden = false;
  $('cropDimInfo').textContent = '';
  $('cropApplyBtn').disabled = true;
  const ctx = $('cropPreviewCanvas').getContext('2d');
  ctx.clearRect(0, 0, $('cropPreviewCanvas').width, $('cropPreviewCanvas').height);
}

function updateCropModalTabs() {
  const isUpload = state.cropDraft.mode === 'upload';
  $('cropTabUpload').classList.toggle('active', isUpload);
  $('cropTabUpload').setAttribute('aria-selected', String(isUpload));
  $('cropTabVideo').classList.toggle('active', !isUpload);
  $('cropTabVideo').setAttribute('aria-selected', String(!isUpload));
  $('cropRepickBtn').hidden = !isUpload;
  $('cropRefreshFrameBtn').hidden = isUpload;
}

function updateCropStageHint() {
  const hintEl = $('cropStageHint');
  const showWide = Boolean(state.cropDraft.isWideHint && !state.cropDraft.fullImage);
  hintEl.textContent = showWide ? CROP_HINT_WIDE : CROP_HINT_DEFAULT;
  hintEl.classList.toggle('wide-hint', showWide);
}

function loadCropSourceImage(dataUrl, presetRect = null, fullImage = false, expectedGen = null) {
  const myGen = expectedGen !== null ? expectedGen : invalidateCropLoads();
  $('cropApplyBtn').disabled = true;
  const img = $('cropSourceImg');
  img.onload = () => {
    if (myGen !== state.cropDraft.loadGen || !state.cropDraft.open) return;
    const isWide = img.naturalWidth > 0 && img.naturalHeight > 0 && (img.naturalWidth / img.naturalHeight) >= 1.25;
    state.cropDraft.sourceDataUrl = dataUrl;
    state.cropDraft.imgW = img.naturalWidth;
    state.cropDraft.imgH = img.naturalHeight;
    state.cropDraft.fullImage = fullImage;
    state.cropDraft.isWideHint = Boolean(isWide && !presetRect && !fullImage);
    state.cropDraft.rect = fullImage
      ? { x: 0, y: 0, w: 1, h: 1 }
      : (presetRect || defaultCropRect(img.naturalWidth, img.naturalHeight));
    $('cropFullCheck').checked = fullImage;
    $('cropUploadPrompt').hidden = true;
    $('cropCanvasWrap').hidden = false;
    $('cropStageHint').hidden = false;
    updateCropStageHint();
    renderCropOverlayAndPreview();
  };
  img.onerror = () => {
    if (myGen !== state.cropDraft.loadGen || !state.cropDraft.open) return;
    showError('无法解码所选图片，请更换常见 JPG/PNG/WebP 图片重试');
    resetCropDraftVisual();
  };
  img.src = dataUrl;
}

function captureVideoFrameToCrop() {
  const myGen = invalidateCropLoads();
  resetCropDraftVisual();
  const v = $('video');
  if (!v.getAttribute('src') || !v.videoWidth || !v.videoHeight) {
    $('cropUploadPrompt').querySelector('p').textContent = '当前播放器尚未加载录像画面。请先在工作台选择带 MP4 录像的机位，或切回「上传照片」。';
    $('pickPhotoBtn').hidden = true;
    return;
  }
  v.pause();

  const drawFrameNow = () => {
    if (myGen !== state.cropDraft.loadGen || !state.cropDraft.open || state.cropDraft.mode !== 'video') return;
    if (v.readyState < 2 || v.seeking || !v.videoWidth || !v.videoHeight) {
      $('cropUploadPrompt').querySelector('p').textContent = '录像当前帧尚未解码就绪，请稍候点击「抓取当前录像帧」重试。';
      $('pickPhotoBtn').hidden = true;
      return;
    }
    const off = document.createElement('canvas');
    off.width = v.videoWidth;
    off.height = v.videoHeight;
    off.getContext('2d').drawImage(v, 0, 0, off.width, off.height);
    const frameUrl = off.toDataURL('image/jpeg', 0.92);
    loadCropSourceImage(frameUrl, null, false, myGen);
  };

  // P1-M：抓帧前核验 video.readyState >= 2 且 !video.seeking，未就绪时短暂等待 seeked/loadeddata
  if (v.readyState >= 2 && !v.seeking) {
    drawFrameNow();
    return;
  }

  $('cropUploadPrompt').querySelector('p').textContent = '正在等待当前录像帧解码就绪…';
  $('pickPhotoBtn').hidden = true;
  let settled = false;
  const cleanupWait = () => {
    v.removeEventListener('seeked', onReady);
    v.removeEventListener('loadeddata', onReady);
    clearTimeout(waitTimer);
  };
  const onReady = () => {
    if (settled) return;
    if (v.readyState >= 2 && !v.seeking) {
      settled = true;
      cleanupWait();
      drawFrameNow();
    }
  };
  const waitTimer = setTimeout(() => {
    if (settled) return;
    settled = true;
    cleanupWait();
    drawFrameNow();
  }, 2500);
  v.addEventListener('seeked', onReady);
  v.addEventListener('loadeddata', onReady);
}

function renderCropOverlayAndPreview() {
  const { imgW, imgH, rect } = state.cropDraft;
  const rectEl = $('cropRect');
  if (!imgW || !imgH || !rect) {
    $('cropApplyBtn').disabled = true;
    return;
  }

  rectEl.style.left = `${(rect.x * 100).toFixed(3)}%`;
  rectEl.style.top = `${(rect.y * 100).toFixed(3)}%`;
  rectEl.style.width = `${(rect.w * 100).toFixed(3)}%`;
  rectEl.style.height = `${(rect.h * 100).toFixed(3)}%`;

  const { sx, sy, sw, sh } = computeCropPixelBox(rect, imgW, imgH);

  const preview = $('cropPreviewCanvas');
  const maxW = 240;
  const maxH = 208;
  const scale = Math.min(maxW / sw, maxH / sh);
  preview.width = Math.max(1, Math.round(sw * scale));
  preview.height = Math.max(1, Math.round(sh * scale));
  const ctx = preview.getContext('2d');
  ctx.clearRect(0, 0, preview.width, preview.height);
  ctx.drawImage($('cropSourceImg'), sx, sy, sw, sh, 0, 0, preview.width, preview.height);

  $('cropPreviewEmpty').hidden = true;
  const valid = sw >= 8 && sh >= 8;
  $('cropDimInfo').textContent = valid
    ? `裁切原图尺寸：${sw} × ${sh} px（原图 ${imgW} × ${imgH}）`
    : `选区过小（${sw} × ${sh} px），请拉大选区以包含目标全身`;
  $('cropDimInfo').classList.toggle('red', !valid);
  $('cropApplyBtn').disabled = !valid;
}

// 交互拖拽：移动、四角缩放、重画
let cropDrag = null;
$('cropOverlay').addEventListener('pointerdown', e => {
  const { rect } = state.cropDraft;
  if (!state.cropDraft.sourceDataUrl) return;
  const overlay = $('cropOverlay');
  const bounds = overlay.getBoundingClientRect();
  if (!bounds.width || !bounds.height) return;

  const px = Math.max(0, Math.min(1, (e.clientX - bounds.left) / bounds.width));
  const py = Math.max(0, Math.min(1, (e.clientY - bounds.top) / bounds.height));
  const handle = e.target.dataset?.handle || null;
  let kind = 'draw';
  if (handle) kind = 'resize';
  else if (e.target === $('cropRect')) kind = 'move';

  cropDrag = {
    kind,
    handle,
    startX: px,
    startY: py,
    orig: rect ? { ...rect } : { x: px, y: py, w: 0, h: 0 },
  };
  overlay.setPointerCapture(e.pointerId);
  e.preventDefault();
});

$('cropOverlay').addEventListener('pointermove', e => {
  if (!cropDrag) return;
  const bounds = $('cropOverlay').getBoundingClientRect();
  if (!bounds.width || !bounds.height) return;
  const { kind, handle, startX, startY, orig } = cropDrag;
  const px = Math.max(0, Math.min(1, (e.clientX - bounds.left) / bounds.width));
  const py = Math.max(0, Math.min(1, (e.clientY - bounds.top) / bounds.height));
  const minSize = 0.03;

  let next = { ...orig };
  if (kind === 'move') {
    const dx = px - startX;
    const dy = py - startY;
    next.x = Math.max(0, Math.min(1 - orig.w, orig.x + dx));
    next.y = Math.max(0, Math.min(1 - orig.h, orig.y + dy));
  } else if (kind === 'draw') {
    let x1 = Math.min(startX, px);
    let y1 = Math.min(startY, py);
    let x2 = Math.max(startX, px);
    let y2 = Math.max(startY, py);
    if (x2 - x1 < minSize) {
      x2 = Math.min(1, x1 + minSize);
      x1 = Math.max(0, x2 - minSize);
    }
    if (y2 - y1 < minSize) {
      y2 = Math.min(1, y1 + minSize);
      y1 = Math.max(0, y2 - minSize);
    }
    next = { x: x1, y: y1, w: x2 - x1, h: y2 - y1 };
  } else if (kind === 'resize') {
    let x1 = orig.x;
    let y1 = orig.y;
    let x2 = orig.x + orig.w;
    let y2 = orig.y + orig.h;
    if (handle.includes('w')) x1 = Math.max(0, Math.min(x2 - minSize, px));
    if (handle.includes('e')) x2 = Math.min(1, Math.max(x1 + minSize, px));
    if (handle.includes('n')) y1 = Math.max(0, Math.min(y2 - minSize, py));
    if (handle.includes('s')) y2 = Math.min(1, Math.max(y1 + minSize, py));
    next = { x: x1, y: y1, w: x2 - x1, h: y2 - y1 };
  }

  state.cropDraft.rect = next;
  state.cropDraft.fullImage = false;
  $('cropFullCheck').checked = false;
  updateCropStageHint();
  renderCropOverlayAndPreview();
});

$('cropOverlay').addEventListener('pointerup', () => { cropDrag = null; });
$('cropOverlay').addEventListener('pointercancel', () => { cropDrag = null; });

$('cropFullCheck').addEventListener('change', e => {
  if (!state.cropDraft.sourceDataUrl) {
    e.target.checked = false;
    return;
  }
  state.cropDraft.fullImage = e.target.checked;
  state.cropDraft.rect = e.target.checked
    ? { x: 0, y: 0, w: 1, h: 1 }
    : defaultCropRect(state.cropDraft.imgW, state.cropDraft.imgH);
  updateCropStageHint();
  renderCropOverlayAndPreview();
});

$('cropTabUpload').addEventListener('click', () => {
  const myGen = invalidateCropLoads();
  state.cropDraft.mode = 'upload';
  updateCropModalTabs();
  resetCropDraftVisual();
  if (state.committedRef.sourceMode === 'upload' && state.committedRef.sourceDataUrl) {
    loadCropSourceImage(
      state.committedRef.sourceDataUrl,
      state.committedRef.rect ? { ...state.committedRef.rect } : null,
      Boolean(state.committedRef.fullImage),
      myGen
    );
  }
});

$('cropTabVideo').addEventListener('click', () => {
  state.cropDraft.mode = 'video';
  updateCropModalTabs();
  captureVideoFrameToCrop();
});

$('pickPhotoBtn').addEventListener('click', () => $('photoFileInput').click());
$('cropRepickBtn').addEventListener('click', () => $('photoFileInput').click());
$('cropRefreshFrameBtn').addEventListener('click', captureVideoFrameToCrop);

$('cropResetRectBtn').addEventListener('click', () => {
  if (!state.cropDraft.sourceDataUrl) return;
  state.cropDraft.fullImage = false;
  state.cropDraft.isWideHint = state.cropDraft.imgW > 0 && state.cropDraft.imgH > 0 && (state.cropDraft.imgW / state.cropDraft.imgH) > 1.35;
  $('cropFullCheck').checked = false;
  state.cropDraft.rect = defaultCropRect(state.cropDraft.imgW, state.cropDraft.imgH);
  updateCropStageHint();
  renderCropOverlayAndPreview();
});

$('photoFileInput').addEventListener('change', e => {
  const file = e.target.files?.[0];
  e.target.value = '';
  if (!file) return;
  // P1-M：选择新图立即禁用确认按钮、清空旧选区并按代次接收 FileReader 与解码结果
  const myGen = invalidateCropLoads();
  state.cropDraft.mode = 'upload';
  updateCropModalTabs();
  resetCropDraftVisual();
  $('cropUploadPrompt').querySelector('p').textContent = '正在读取所选照片…';
  $('pickPhotoBtn').hidden = true;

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
    resetCropDraftVisual();
    showError('读取本地照片失败，请重试');
  };
  reader.readAsDataURL(file);
});

$('cropApplyBtn').addEventListener('click', () => {
  const { imgW, imgH, rect, sourceDataUrl, mode, fullImage } = state.cropDraft;
  if (!sourceDataUrl || !rect || !imgW || !imgH) return;
  const { sx, sy, sw, sh } = computeCropPixelBox(rect, imgW, imgH);
  if (sw < 8 || sh < 8) {
    showError('选区尺寸过小，请框住完整单人目标后再确认');
    return;
  }

  // 按原图像素裁切，长边限制 <= 1280px 以远低于服务端 12MB JSON 上限
  const maxDim = 1280;
  const scale = Math.min(1, maxDim / Math.max(sw, sh));
  const out = document.createElement('canvas');
  out.width = Math.max(4, Math.round(sw * scale));
  out.height = Math.max(4, Math.round(sh * scale));
  out.getContext('2d').drawImage($('cropSourceImg'), sx, sy, sw, sh, 0, 0, out.width, out.height);
  const dataUrl = out.toDataURL('image/jpeg', 0.92);
  if (dataUrl.length > 10_000_000) {
    showError('裁切图像编码过大，请缩小选区后重试');
    return;
  }

  state.committedRef = {
    dataUrl,
    sourceDataUrl,
    sourceMode: mode,
    rect: { ...rect },
    fullImage,
  };
  syncRefCardUI();
  closeCropModal();
  showToast(fullImage ? '已确认使用整张单人参考图' : `已确认单人参考裁图（${out.width}×${out.height}）`);
});

$('cropCancelBtn').addEventListener('click', closeCropModal);
$('cropCloseBtn').addEventListener('click', closeCropModal);
$('openCropModalBtn').addEventListener('click', () => openCropModal());
$('refThumbBox').addEventListener('click', () => {
  if ($('openCropModalBtn').disabled) return;
  openCropModal();
});

function syncRefCardUI() {
  const hasRef = Boolean(state.committedRef.dataUrl);
  $('refPreviewImg').hidden = !hasRef;
  $('refEmptyText').hidden = hasRef;
  if (hasRef) {
    $('refPreviewImg').src = state.committedRef.dataUrl;
    $('refStatusLabel').textContent = state.committedRef.fullImage ? '整图单人已确认' : '单人裁图已确认';
    $('openCropModalBtn').textContent = '更换参考';
  } else {
    $('refStatusLabel').textContent = '仅提交单人裁区';
    $('openCropModalBtn').textContent = '选择参考';
  }
}

/* ========================================================================= */
/* 播放器、离散跟踪框绘制与倍速控制（V3 01 & V3 03，P0-B, P1-L）              */
/* ========================================================================= */
const video = $('video');

function isClipAligned(clip) {
  if (!clip) return false;
  if (state.playerMode !== 'clip' || !state.playingClip || state.playingClip.id !== clip.id) return false;
  if (state.loadedMediaKey !== clip.media || state.loadedClipId !== clip.id) return false;
  const expectedOrigin = clip.start - clip.seek;
  return Number.isFinite(state.playbackOrigin) && Math.abs(state.playbackOrigin - expectedOrigin) <= 1e-3;
}

function getAlertBoxIndexMap(clip) {
  const map = new Map(); // boxIdx -> alert
  const boxes = clip?.boxes || [];
  const alerts = clip?.alerts || [];
  if (!boxes.length) return map;
  const origin = clip.start - clip.seek;

  for (const alert of alerts) {
    let bestIdx = -1;
    let bestDiff = Infinity;
    for (let i = 0; i < boxes.length; i++) {
      const diff = Math.abs((origin + boxes[i][0]) - alert.time);
      if (diff < bestDiff) {
        bestDiff = diff;
        bestIdx = i;
      }
    }
    if (bestIdx >= 0 && bestDiff <= 0.25) {
      map.set(bestIdx, alert);
    }
  }
  // 仅当 alerts 为空且存在 clip.edge 时，按 clip.edge 时刻精确匹配对应采样点
  if (!alerts.length && clip.edge !== null && clip.edge !== undefined) {
    let bestIdx = -1;
    let bestDiff = Infinity;
    for (let i = 0; i < boxes.length; i++) {
      const diff = Math.abs((origin + boxes[i][0]) - clip.edge);
      if (diff < bestDiff) {
        bestDiff = diff;
        bestIdx = i;
      }
    }
    if (bestIdx >= 0 && bestDiff <= 0.25) {
      map.set(bestIdx, { time: clip.edge, kind: clip.edge_kind === 'occluded' ? 'occluded' : 'direct', targets: [] });
    }
  }
  return map;
}

function clearVideoPlayer(title = '当前查看录像') {
  ++state.mediaLoadGen;
  state.playerMode = 'idle';
  state.playingClip = null;
  state.loadedMediaKey = null;
  state.loadedClipId = null;
  state.playbackOrigin = 0;
  state.mediaReady = false;
  video.onloadedmetadata = null;
  video.pause();
  video.removeAttribute('src');
  video.load();
  $('viewTitle').textContent = title;
  $('videoPlaceholder').hidden = false;
  $('trackBox').hidden = true;
  $('edgeNotice').hidden = true;
  $('wbClockText').textContent = '00.00 / 00.00';
  $('insClockText').textContent = '片内 00.00 / 00.00';
  $('wbScrub').value = 0;
  $('wbTogglePlayBtn').textContent = '▶ 播放';
  $('insTogglePlayBtn').textContent = '▶ 播放';
  $('overviewPlayhead').hidden = true;
  $('rulerPlayhead').hidden = true;
}

function loadVideo(mediaKey, seekSec, title, autoplay, clip, origin, mode = null) {
  const loadGen = ++state.mediaLoadGen;
  state.playerMode = mode || (clip ? 'clip' : 'preview');
  state.playingClip = state.playerMode === 'clip' ? (clip || null) : null;
  state.loadedMediaKey = mediaKey || null;
  state.loadedClipId = state.playingClip ? state.playingClip.id : null;
  state.playbackOrigin = Number.isFinite(origin) ? origin : 0;
  state.mediaReady = false;

  // 媒体就绪前立即隐藏旧跟踪框和触发徽章，杜绝跨机位错叠
  $('trackBox').hidden = true;
  $('edgeNotice').hidden = true;
  $('viewTitle').textContent = title;
  $('videoPlaceholder').hidden = true;

  video.onloadedmetadata = null;
  video.pause();

  const url = '/video/' + mediaKey;
  const targetTime = Math.max(0, Number.isFinite(seekSec) ? seekSec : 0);

  const applySeek = () => {
    if (loadGen !== state.mediaLoadGen) return;
    const clamped = video.duration > 0 ? Math.min(targetTime, Math.max(0, video.duration - 0.02)) : targetTime;
    const needsSeek = Math.abs((video.currentTime || 0) - clamped) > 0.015;
    video.playbackRate = state.playbackRate;
    if (needsSeek) {
      video.currentTime = clamped;
    }
    if (!video.seeking && video.readyState >= 2) {
      state.mediaReady = true;
    }
    paintPlayback();
    if (state.inspectMode) renderInspectRuler();
    if (autoplay) {
      video.play().catch(() => { paintPlayback(); });
    }
  };

  if (video.getAttribute('src') === url && video.readyState >= 1) {
    applySeek();
  } else {
    video.onloadedmetadata = () => {
      video.onloadedmetadata = null;
      applySeek();
    };
    video.src = url;
  }
}

function setPlaybackRate(rate) {
  state.playbackRate = rate;
  video.playbackRate = rate;
  $('wbRateBtn').textContent = `${rate}×`;
  for (const btn of document.querySelectorAll('.rate-btn')) {
    btn.classList.toggle('active', Number(btn.dataset.rate) === rate);
  }
}

$('wbRateBtn').addEventListener('click', () => {
  const idx = RATES.indexOf(state.playbackRate);
  setPlaybackRate(RATES[(idx + 1) % RATES.length]);
});

for (const btn of document.querySelectorAll('.rate-btn')) {
  btn.addEventListener('click', () => setPlaybackRate(Number(btn.dataset.rate)));
}

function toggleVideoPlay() {
  if (!video.getAttribute('src')) {
    showToast('请先选择一段已绑定 MP4 的录像');
    return;
  }
  if (video.paused) {
    video.playbackRate = state.playbackRate;
    video.play().catch(() => showError('浏览器阻止了播放或录像格式无法解码'));
  } else {
    video.pause();
  }
}

$('wbTogglePlayBtn').addEventListener('click', toggleVideoPlay);
$('insTogglePlayBtn').addEventListener('click', toggleVideoPlay);

$('wbScrub').addEventListener('input', () => {
  if (video.duration > 0) {
    video.currentTime = (video.duration * Number($('wbScrub').value)) / 1000;
    paintPlayback();
  }
});

$('insRewind2Btn').addEventListener('click', () => {
  if (!video.getAttribute('src')) return;
  const clip = state.playingClip;
  const baseSeek = clip ? Math.max(0, video.currentTime - 2) : Math.max(0, video.currentTime - 2);
  video.currentTime = baseSeek;
  paintPlayback();
});

$('insToggleBoxBtn').addEventListener('click', () => {
  state.showTrackBox = !state.showTrackBox;
  const btn = $('insToggleBoxBtn');
  btn.setAttribute('aria-pressed', String(state.showTrackBox));
  btn.textContent = state.showTrackBox ? '显示框（已开启）' : '显示框（已隐藏）';
  btn.classList.toggle('btn-outline-cyan', state.showTrackBox);
  btn.classList.toggle('btn-overlay', !state.showTrackBox);
  paintPlayback();
});

function jumpSampleBox(delta) {
  const clip = state.playingClip;
  const boxes = clip?.boxes || [];
  if (!boxes.length) {
    showToast('当前片段无离散框采样点');
    return;
  }
  video.pause();
  const cur = video.currentTime;
  let targetIdx = 0;
  if (delta < 0) {
    // 找严格早于当前时间的最后一个采样点
    let found = -1;
    for (let i = boxes.length - 1; i >= 0; i--) {
      if (boxes[i][0] < cur - 0.02) { found = i; break; }
    }
    targetIdx = found >= 0 ? found : 0;
  } else {
    let found = -1;
    for (let i = 0; i < boxes.length; i++) {
      if (boxes[i][0] > cur + 0.02) { found = i; break; }
    }
    targetIdx = found >= 0 ? found : boxes.length - 1;
  }
  video.currentTime = boxes[targetIdx][0];
  paintPlayback();
}

$('insPrevPointBtn').addEventListener('click', () => jumpSampleBox(-1));
$('insNextPointBtn').addEventListener('click', () => jumpSampleBox(1));

function paintPlayback(frameMeta = null) {
  const t = Number.isFinite(frameMeta?.mediaTime)
    ? frameMeta.mediaTime
    : (Number.isFinite(video.currentTime) ? video.currentTime : 0);
  const dur = Number.isFinite(video.duration) && video.duration > 0 ? video.duration : 0;
  const clip = state.playerMode === 'clip' && isClipAligned(state.playingClip) ? state.playingClip : null;
  const camMap = getJobCamMap();

  if (video.readyState >= 2 && !video.seeking && video.getAttribute('src')) {
    state.mediaReady = true;
  }

  // 1. 离散跟踪框（仅在片段播放态且当前帧已就绪未 seek 时绘制，超出末采样点留空绝不插值）
  const boxes = clip?.boxes || [];
  let activeBox = null;
  let activeBoxIdx = -1;
  for (let i = boxes.length - 1; i >= 0; i--) {
    if (boxes[i][0] <= t + 0.015) {
      activeBox = boxes[i];
      activeBoxIdx = i;
      break;
    }
  }
  const lastBoxTime = boxes.length ? boxes[boxes.length - 1][0] : -Infinity;
  const withinDiscreteWindow = Boolean(
    clip && state.mediaReady && !video.seeking && video.readyState >= 2
    && activeBox && (t - activeBox[0]) <= 0.34 && t <= lastBoxTime + 0.05
  );
  const trackBox = $('trackBox');

  if (state.showTrackBox && withinDiscreteWindow && video.videoWidth > 0 && video.clientWidth > 0) {
    const ratio = Math.min(video.clientWidth / video.videoWidth, video.clientHeight / video.videoHeight);
    const drawW = ratio * video.videoWidth;
    const drawH = ratio * video.videoHeight;
    const offsetX = (video.clientWidth - drawW) / 2;
    const offsetY = (video.clientHeight - drawH) / 2;

    const [, x1, y1, x2, y2] = activeBox;
    trackBox.style.left = `${offsetX + x1 * drawW}px`;
    trackBox.style.top = `${offsetY + y1 * drawH}px`;
    trackBox.style.width = `${Math.max(2, (x2 - x1) * drawW)}px`;
    trackBox.style.height = `${Math.max(2, (y2 - y1) * drawH)}px`;
    trackBox.classList.toggle('edge-right', x2 > 0.76);
    trackBox.classList.toggle('edge-top', y1 < 0.08);

    const revState = (clip && state.snapshot?.reviews?.[clip.id]) || 'pending';
    const stateLabel = { pending: '待核对', confirmed: '已确认', excluded: '已排除' }[revState] || '待核对';
    $('trackBoxLabel').textContent = `跟踪框 · ${stateLabel}`;
    trackBox.hidden = false;
  } else {
    trackBox.hidden = true;
  }

  // 2. 出口触发徽章（P1-L：严格按 alert.time 对齐，绝不在触发前伪造无出向邻接）
  const nowEpoch = state.playbackOrigin + t;
  const edgeNotice = $('edgeNotice');
  if (clip && state.mediaReady && !video.seeking) {
    const alerts = clip.alerts || [];
    let trig = null;
    for (let i = alerts.length - 1; i >= 0; i--) {
      if (alerts[i].time <= nowEpoch + 0.02 && nowEpoch - alerts[i].time <= 2.5) {
        trig = alerts[i];
        break;
      }
    }
    // 仅在无 alerts 记录时回退到 clip.edge，且同样要求已到达或越过触发时刻（绝不提前误报）
    if (!trig && !alerts.length && clip.edge !== null && clip.edge !== undefined
      && clip.edge <= nowEpoch + 0.02 && nowEpoch - clip.edge <= 2.5) {
      const nbs = camMap[clip.camera]?.neighbors || [];
      trig = {
        time: clip.edge,
        kind: clip.edge_kind === 'occluded' ? 'occluded' : 'direct',
        targets: nbs.map(nid => camMap[nid]?.name || nid),
        target_ids: nbs,
      };
    }
    if (trig) {
      const isOcc = trig.kind === 'occluded';
      edgeNotice.classList.toggle('occluded', isOcc);
      const targetStr = trig.targets?.length
        ? `已触发 ${trig.targets.map((n, idx) => (trig.target_ids?.[idx] ? getCamCodeById(trig.target_ids[idx], camMap) : n)).join('、')}`
        : '无出向邻接';
      edgeNotice.textContent = isOcc ? `◇ 遮挡推断 · ${targetStr}` : `● 触边 · ${targetStr}`;
      edgeNotice.hidden = false;
    } else if (state.inspectMode && clip.edge_kind === 'occluded') {
      edgeNotice.classList.add('occluded');
      edgeNotice.textContent = '◇ 遮挡推断';
      edgeNotice.hidden = false;
    } else {
      edgeNotice.hidden = true;
    }
  } else {
    edgeNotice.hidden = true;
  }

  // 3. 播放时间与控制条
  const clockStr = `${fmtSec2(t)} / ${fmtSec2(dur)}`;
  $('wbClockText').textContent = clockStr;
  $('insClockText').textContent = `片内 ${clockStr}`;
  if (dur > 0) $('wbScrub').value = String(Math.round((t / dur) * 1000));

  const playLabel = video.paused ? '▶ 播放' : '⏸ 暂停';
  $('wbTogglePlayBtn').textContent = playLabel;
  $('insTogglePlayBtn').textContent = playLabel;

  // 工作台播放器标题实时钟点
  if (clip && !state.inspectMode) {
    const groupIdx = findClipGroupIndex(clip.id);
    const meta = parseClipCamMeta(clip);
    $('viewTitle').textContent = `${meta.floor ? meta.floor + ' ' : ''}${meta.title} ${meta.code} · ${fmtClock(nowEpoch, true)}`;
    $('playerMetaBadge').textContent = groupIdx >= 0 ? `16:9 原生画幅 · 第 ${groupIdx + 1} 组` : '16:9 原生画幅 · 已排除';
  }

  // 4. 总览时间轴播放头
  const ovHead = $('overviewPlayhead');
  if (clip && state.snapshot && state._overviewBounds) {
    const { min, max } = state._overviewBounds;
    if (max > min && nowEpoch >= min && nowEpoch <= max) {
      ovHead.style.left = `${((nowEpoch - min) / (max - min) * 100).toFixed(3)}%`;
      ovHead.hidden = false;
    } else {
      ovHead.hidden = true;
    }
  } else {
    ovHead.hidden = true;
  }

  // 5. 精查模式离散采样尺播放头与激活点（严格按 alert.time 标注触边/遮挡推断，不盲标末点）
  if (state.inspectMode && clip) {
    const rHead = $('rulerPlayhead');
    if (dur > 0) {
      rHead.style.left = `${Math.min(100, Math.max(0, (t / dur) * 100)).toFixed(3)}%`;
      rHead.hidden = false;
    } else {
      rHead.hidden = true;
    }

    const activeInfo = $('rulerActiveInfo');
    if (withinDiscreteWindow && activeBoxIdx >= 0) {
      const alertByBox = getAlertBoxIndexMap(clip);
      const matchedAlert = alertByBox.get(activeBoxIdx);
      const suffix = matchedAlert
        ? (matchedAlert.kind === 'occluded' ? ' ◇ 遮挡推断' : ' ● 触边')
        : '';
      activeInfo.textContent = `第 ${activeBoxIdx + 1} 点 · ${fmtSec2(activeBox[0])}s${suffix}`;
      activeInfo.className = `tick tabular-nums ${matchedAlert?.kind === 'occluded' ? 'amber' : 'cyan'}`;
    } else if (boxes.length) {
      activeInfo.textContent = `${fmtSec2(t)}s · 无框（不插值）`;
      activeInfo.className = 'tick muted tabular-nums';
    } else {
      activeInfo.textContent = '无框采样数据';
      activeInfo.className = 'tick muted';
    }

    for (const tickEl of $('sampleTicksLayer').children) {
      tickEl.classList.toggle('active', withinDiscreteWindow && Number(tickEl.dataset.idx) === activeBoxIdx);
    }
  }
}

for (const ev of ['timeupdate', 'seeked', 'loadeddata', 'pause', 'play', 'emptied']) {
  video.addEventListener(ev, () => paintPlayback());
}
new ResizeObserver(() => paintPlayback()).observe(video);
video.addEventListener('error', () => {
  if (video.getAttribute('src')) {
    showError('无法播放此录像文件，请检查 MP4 编码格式或确认文件存在');
  }
});

// 使用 requestVideoFrameCallback 保证回放时跟踪框与真实帧时间同步
function bindVideoFrameLoop() {
  if (typeof video.requestVideoFrameCallback !== 'function') return;
  const tick = (_now, metadata) => {
    paintPlayback(metadata);
    video.requestVideoFrameCallback(tick);
  };
  video.requestVideoFrameCallback(tick);
}
bindVideoFrameLoop();

/* ========================================================================= */
/* 查找任务生命周期、请求代次与轮询（P0-A/B/D, P1-F/G/I）                     */
/* ========================================================================= */
function stopPolling() {
  if (state.pollTimer) { clearTimeout(state.pollTimer); state.pollTimer = null; }
  if (state.elapsedTimer) { clearInterval(state.elapsedTimer); state.elapsedTimer = null; }
}

function setRunningUI(isRunning) {
  $('searchSubmitBtn').disabled = isRunning;
  $('searchSubmitBtn').textContent = isRunning ? '正在查找…' : '开始查找';
  $('openCropModalBtn').disabled = isRunning;
  $('refThumbBox').classList.toggle('disabled', isRunning);
  $('refThumbBox').setAttribute('aria-disabled', String(isRunning));
  $('seedSelect').disabled = isRunning;
  $('thresholdInput').disabled = isRunning;
}

$('searchForm').addEventListener('submit', async e => {
  e.preventDefault();
  clearError();

  const seed = $('seedSelect').value;
  const seedCam = state.cameras[seed];
  if (!seed || !seedCam) {
    showError('请先在「摄像头管理」中配置起点摄像头');
    return;
  }
  if (!state.committedRef.dataUrl) {
    showError('请先选择并确认单人参考裁图，再开始查找', '打开单人裁图', () => openCropModal());
    return;
  }

  // P1-I：起点为 RTSP 实时流且处于实时窗模式时，在提交瞬间刷新当前实时窗语义
  let start;
  let end;
  if (isRtspCam(seedCam) && state.windowMode === 'full') {
    const liveWin = computeFullWindow(seed);
    start = liveWin.start;
    end = liveWin.end;
    $('startInput').value = toLocalInputValue(start);
    $('endInput').value = toLocalInputValue(end);
    syncWindowControls(false);
  } else {
    start = parseLocalInputValue($('startInput').value);
    end = parseLocalInputValue($('endInput').value);
  }

  const threshold = Number($('thresholdInput').value);

  if (!Number.isFinite(start) || !Number.isFinite(end) || start < 0 || end <= start) {
    showError('请检查查询起止时间：结束时间必须晚于开始时间');
    return;
  }
  if (end - start > 86400) {
    showError('单次查询时间跨度不能超过 24 小时，请切至「自定义」缩短时窗');
    return;
  }
  if (isRtspCam(seedCam) && end < Math.floor(Date.now() / 1000) - 5) {
    showError('RTSP 实时源不支持历史时段查询，请切换「当前实时窗」或调整结束时间至当前时段');
    return;
  }
  if (!Number.isFinite(threshold) || threshold <= 0 || threshold > 1) {
    showError('相似度阈值必须在 0.01 到 1.00 之间');
    return;
  }

  // 提交前冻结参考图与当前机位快照，防止后续改图/改配置污染本任务
  const frozenImage = state.committedRef.dataUrl;
  const frozenCameras = structuredClone(state.cameras);

  // 新请求代次：立即冻结旧操作、重置审核锁、取消旧轮询、清空旧结果与播放器状态
  const myGen = ++state.jobGen;
  stopPolling();
  state.reviewInFlightGen = null;
  state.fullSnapshotFailed = null;
  state.activeJobId = null;
  state.snapshot = null;
  state.summaryState = null;
  state.selectedClipId = null;
  state.inspectMode = false;
  state.lastReviewFeedback = null;
  state.rerankMode = 'none';
  state.rerankReqSeq++;
  syncRerankToggleUI();
  state.expandedBreaks.clear();
  state.summaryFailCount = 0;
  state.fullSnapshotFailCount = 0;
  setInspectMode(false);
  clearVideoPlayer('正在准备查找任务…');
  setRunningUI(true);
  renderWorkspace();

  try {
    const res = await api('/api/search', {
      camera: seed,
      image: frozenImage,
      start,
      end,
      threshold,
    });
    if (myGen !== state.jobGen) return;

    // P0-A & P1-L：成功后按 job_id 绑定本次提交的参考图与机位元数据
    cacheJobRef(res.id, frozenImage);
    freezeJobCameraMeta(res.id, frozenCameras);

    state.activeJobId = res.id;
    state.runningStartMs = Date.now();
    state.editingConditions = false;
    history.replaceState(null, '', '#' + res.id);
    startElapsedClock();
    pollJobSummary(res.id, myGen);
  } catch (err) {
    if (myGen !== state.jobGen) return;
    setRunningUI(false);
    if (err instanceof ApiClientError && err.code === 'JOB_BUSY' && err.data?.active_job_id) {
      const busyId = err.data.active_job_id;
      showError(`${err.message}（JOB_BUSY）`, '查看运行中任务', () => attachToJob(busyId));
    } else {
      showError(formatApiError(err, '创建查找任务失败'));
    }
    renderWorkspace();
  }
});

$('editCondBtn').addEventListener('click', () => {
  state.editingConditions = true;
  renderQueryPanelMode();
});

function startElapsedClock() {
  if (state.elapsedTimer) clearInterval(state.elapsedTimer);
  state.elapsedTimer = setInterval(() => {
    if (state.summaryState && state.summaryState.status === 'running') {
      renderSummaryBar();
    }
  }, 1000);
}

function attachToJob(jobId) {
  clearError();
  const myGen = ++state.jobGen;
  stopPolling();
  // P1-G：切换/接管任务立即重置审核锁与失败态；绝不把当前草稿参考图绑定给被接管任务
  state.reviewInFlightGen = null;
  state.fullSnapshotFailed = null;
  state.activeJobId = jobId;
  state.shouldHydrateQuery = true;
  state.snapshot = null;
  state.summaryState = null;
  state.selectedClipId = null;
  state.inspectMode = false;
  state.lastReviewFeedback = null;
  state.rerankMode = 'none';
  state.rerankReqSeq++;
  syncRerankToggleUI();
  state.summaryFailCount = 0;
  state.fullSnapshotFailCount = 0;
  state.runningStartMs = Date.now();
  setInspectMode(false);
  clearVideoPlayer('正在加载任务结果…');
  history.replaceState(null, '', '#' + jobId);
  setRunningUI(true);
  startElapsedClock();
  pollJobSummary(jobId, myGen);
}

function safeRenderWorkspace() {
  try {
    renderWorkspace();
  } catch (renderErr) {
    showError(`界面渲染异常：${renderErr?.message || '未知错误'}`);
  }
}

async function pollJobSummary(jobId, myGen) {
  if (myGen !== state.jobGen || jobId !== state.activeJobId) return;
  let summary;
  try {
    summary = await api(`/api/job/${jobId}?view=summary`, undefined, { timeoutMs: 15000 });
  } catch (err) {
    if (myGen !== state.jobGen || jobId !== state.activeJobId) return;
    if (err instanceof ApiClientError && err.status === 404) {
      stopPolling();
      setRunningUI(false);
      state.activeJobId = null;
      state.summaryState = null;
      state.editingConditions = true;
      history.replaceState(null, '', '#');
      showError('该查找任务已过期或服务已重启（JOB_NOT_FOUND），请重新创建查找');
      safeRenderWorkspace();
      return;
    }

    state.summaryFailCount++;
    if (state.summaryFailCount <= MAX_SUMMARY_FAILS) {
      state.pollTimer = setTimeout(() => pollJobSummary(jobId, myGen), 1000 * state.summaryFailCount);
    } else {
      stopPolling();
      setRunningUI(false);
      showError(`获取任务进度中断：${formatApiError(err)}`, '恢复轮询', () => {
        if (myGen !== state.jobGen || jobId !== state.activeJobId) return;
        state.summaryFailCount = 0;
        setRunningUI(true);
        startElapsedClock();
        pollJobSummary(jobId, myGen);
      });
    }
    return;
  }

  if (myGen !== state.jobGen || jobId !== state.activeJobId) return;

  // 严格校验响应任务 id，防止跨任务错乱
  if (summary.id && summary.id !== jobId) return;

  // 单调版本保护：丢弃乱序低版本摘要，绝不按低版 status 分支
  if (state.summaryState && state.summaryState.id === jobId && summary.revision < state.summaryState.revision) {
    if (state.summaryState.status === 'running') {
      state.pollTimer = setTimeout(() => pollJobSummary(jobId, myGen), 650);
    }
    return;
  }

  state.summaryFailCount = 0;
  state.summaryState = summary;
  freezeJobCameraMeta(jobId, state.cameras);

  if (summary.status === 'running') {
    setLogsExpanded(true);
    safeRenderWorkspace();
    state.pollTimer = setTimeout(() => pollJobSummary(jobId, myGen), 650);
    return;
  }

  stopPolling();
  setRunningUI(false);

  if (summary.status === 'error') {
    state.editingConditions = true;
    showError(`${summary.error || '查找任务执行失败'}${summary.code ? `（${summary.code}）` : ''}`);
    safeRenderWorkspace();
    return;
  }

  // status === 'done' -> 独立统计完整快照拉取失败，有限次重试后停止轮询
  state.fullSnapshotFailCount = 0;
  state.fullSnapshotFailed = null;
  const hydrate = Boolean(state.shouldHydrateQuery);
  pollFullSnapshot(jobId, myGen, true, hydrate);
}

async function pollFullSnapshot(jobId, myGen, autoOpenClip = true, hydrateQuery = false) {
  if (myGen !== state.jobGen || jobId !== state.activeJobId) return;
  try {
    await fetchFullSnapshot(jobId, myGen, autoOpenClip, hydrateQuery);
    if (myGen !== state.jobGen || jobId !== state.activeJobId) return;
    state.fullSnapshotFailCount = 0;
    state.fullSnapshotFailed = null;
    state.shouldHydrateQuery = false;
    clearError();
    safeRenderWorkspace();
  } catch (err) {
    if (myGen !== state.jobGen || jobId !== state.activeJobId) return;
    if (err instanceof ApiClientError && err.status === 404) {
      stopPolling();
      setRunningUI(false);
      state.activeJobId = null;
      state.summaryState = null;
      state.fullSnapshotFailed = null;
      state.editingConditions = true;
      history.replaceState(null, '', '#');
      showError('该查找任务已过期或服务已重启（JOB_NOT_FOUND），请重新创建查找');
      safeRenderWorkspace();
      return;
    }

    state.fullSnapshotFailCount++;
    if (state.fullSnapshotFailCount <= MAX_FULL_SNAPSHOT_FAILS) {
      state.fullSnapshotFailed = null;
      safeRenderWorkspace();
      state.pollTimer = setTimeout(
        () => pollFullSnapshot(jobId, myGen, autoOpenClip, hydrateQuery),
        1000 * state.fullSnapshotFailCount
      );
    } else {
      // 耗尽重试后立即停止轮询，展示显式「重试拉取结果」按钮
      stopPolling();
      setRunningUI(false);
      const errMsg = formatApiError(err, '拉取完整结果失败');
      state.fullSnapshotFailed = {
        jobId,
        myGen,
        autoOpenClip,
        hydrateQuery,
        message: errMsg,
      };
      showError(`任务已完成，但拉取完整结果失败：${errMsg}`, '重试拉取结果', () => {
        if (myGen !== state.jobGen || jobId !== state.activeJobId) return;
        state.fullSnapshotFailCount = 0;
        state.fullSnapshotFailed = null;
        safeRenderWorkspace();
        pollFullSnapshot(jobId, myGen, autoOpenClip, hydrateQuery);
      });
      safeRenderWorkspace();
    }
  }
}

async function fetchFullSnapshot(jobId, myGen, autoOpenClip = false, hydrateQuery = false) {
  const requestedMode = state.rerankMode === 'feedback' ? 'feedback' : 'none';
  const reqSeq = ++state.rerankReqSeq;
  const querySuffix = requestedMode === 'feedback' ? '?rerank=feedback' : '';
  const full = await api(`/api/job/${jobId}${querySuffix}`, undefined, { timeoutMs: 20000 });
  if (myGen !== state.jobGen || jobId !== state.activeJobId) return null;
  if (reqSeq !== state.rerankReqSeq || requestedMode !== state.rerankMode) return null;
  if (full.id && full.id !== jobId) {
    throw new ApiClientError(0, 'INVALID_RESPONSE', '服务端返回了不匹配的任务快照');
  }
  if (state.snapshot && state.snapshot.id === jobId && full.revision < state.snapshot.revision) {
    return state.snapshot;
  }

  // 若版本变化或切换任务，立即令旧撤回反馈失效
  if (state.lastReviewFeedback && (
    state.lastReviewFeedback.jobId !== jobId
    || state.lastReviewFeedback.boundRevision !== full.revision
  )) {
    state.lastReviewFeedback = null;
  }

  freezeJobCameraMeta(jobId, state.cameras, full);
  state.snapshot = full;
  state.summaryState = full;
  setLogsExpanded(false);

  // 仅在通过 #hash / attachToJob 恢复任务时回填条件表单，避免审核刷新覆盖用户草稿
  if (hydrateQuery && full.query && !state.userEditedWindow) {
    if (state.cameras[full.query.camera]) $('seedSelect').value = full.query.camera;
    $('thresholdInput').value = String(full.query.threshold);
    $('startInput').value = toLocalInputValue(full.query.start);
    $('endInput').value = toLocalInputValue(full.query.end);
    state.windowMode = 'custom';
    const fullWin = computeFullWindow(full.query.camera);
    if (fullWin.mode === 'file' && Math.abs(full.query.start - fullWin.start) <= 1 && Math.abs(full.query.end - fullWin.end) <= 1) {
      state.windowMode = 'full';
    }
    syncWindowControls(false);
  }

  if (autoOpenClip) {
    if (full.clips.length) {
      const preferred = full.clips.find(c => (full.reviews[c.id] || 'pending') !== 'excluded') || full.clips[0];
      openClip(preferred, preferred.start, false);
    } else {
      state.selectedClipId = null;
      previewSeedCamera();
    }
  } else if (state.selectedClipId && state.playerMode === 'clip') {
    // P0-B：仅在播放器确实对齐到该 clip 时更新 playingClip 引用，预览态绝不强行赋回
    const stillExists = full.clips.find(c => c.id === state.selectedClipId);
    if (stillExists && state.loadedClipId === stillExists.id && state.loadedMediaKey === stillExists.media) {
      state.playingClip = stillExists;
    }
  }

  safeRenderWorkspace();
  return full;
}

/* ========================================================================= */
/* 审核操作（强绑定 job + clip + 整数 expected_revision，409/428 冲突保护）   */
/* ========================================================================= */
function reviewDecisionLabel(decision) {
  return { confirmed: '已确认', excluded: '已排除', pending: '待核对' }[decision] || '待核对';
}

async function submitReview(boundJobId, boundClipId, decision, boundRevision) {
  if (isReviewInFlight()) return;
  if (isPreviewMode()) {
    showError('当前处于机位预览模式，请先在队列或时间轴选中目标片段后再核对');
    return;
  }
  if (!state.snapshot || state.snapshot.id !== boundJobId || state.snapshot.status !== 'done') {
    showError('当前任务未处于可审核的完成状态');
    return;
  }
  if (!Number.isInteger(boundRevision)) {
    showError('审核版本号缺失或无效，请刷新任务结果后重试');
    return;
  }

  const myGen = state.jobGen;
  const prevSnap = state.snapshot;
  const targetClip = prevSnap.clips.find(c => c.id === boundClipId);
  if (!targetClip) return;
  const prevDecision = prevSnap.reviews?.[boundClipId] || 'pending';
  const prevGroupIdx = findClipGroupIndex(boundClipId, prevSnap);
  const prevGroupCount = prevGroupIdx >= 0 ? prevSnap.nodes[prevGroupIdx].clips.length : 0;

  state.reviewInFlightGen = myGen;
  clearError();
  safeRenderWorkspace();

  let postRes = null;
  try {
    postRes = await api('/api/review', {
      job: boundJobId,
      clip: boundClipId,
      decision,
      expected_revision: boundRevision,
    });
  } catch (err) {
    if (state.reviewInFlightGen === myGen) state.reviewInFlightGen = null;
    if (myGen !== state.jobGen || boundJobId !== state.activeJobId) return;

    const isRevConflict = err instanceof ApiClientError && (
      err.code === 'REVISION_CONFLICT'
      || err.status === 409
      || err.status === 428
    );

    if (isRevConflict) {
      // P0-D：冲突或版本过期立即清除旧撤回，先提示正在刷新，再按最新读取结果报告
      state.lastReviewFeedback = null;
      safeRenderWorkspace();
      const serverRevText = err.data?.current_revision !== undefined ? `（服务端最新 rev ${err.data.current_revision}）` : '';
      showError(`审核版本冲突${serverRevText}，正在刷新最新结果…`);
      try {
        const fresh = await fetchFullSnapshot(boundJobId, myGen, false);
        if (myGen !== state.jobGen || boundJobId !== state.activeJobId) return;
        if (fresh) {
          const curDec = fresh.reviews?.[boundClipId] || 'pending';
          const code = getCamCodeById(targetClip.camera, getJobCamMap(boundJobId)) || targetClip.name;
          showError(`审核版本冲突，已同步至 rev ${fresh.revision}：${code} 当前为「${reviewDecisionLabel(curDec)}」，请核对后再操作`);
        }
      } catch (refreshErr) {
        if (myGen !== state.jobGen || boundJobId !== state.activeJobId) return;
        showError(`版本冲突后刷新失败：${formatApiError(refreshErr)}`, '重试刷新', () => {
          if (myGen !== state.jobGen || boundJobId !== state.activeJobId) return;
          fetchFullSnapshot(boundJobId, myGen, false).catch(e => {
            if (myGen === state.jobGen && boundJobId === state.activeJobId) showError(formatApiError(e));
          });
        });
      }
      return;
    }

    showError(formatApiError(err, '提交审核决策失败'));
    safeRenderWorkspace();
    return;
  }

  if (myGen !== state.jobGen || boundJobId !== state.activeJobId) {
    if (state.reviewInFlightGen === myGen) state.reviewInFlightGen = null;
    return;
  }

  const writtenRev = Number.isInteger(postRes?.revision) ? postRes.revision : null;

  // POST 成功后重拉完整快照，严格核对 POST 返回 revision 与重拉 GET 后的实际决策
  try {
    const fresh = await fetchFullSnapshot(boundJobId, myGen, false);
    if (state.reviewInFlightGen === myGen) state.reviewInFlightGen = null;
    if (!fresh || myGen !== state.jobGen || boundJobId !== state.activeJobId) return;

    const camMap = getJobCamMap(boundJobId);
    const code = getCamCodeById(targetClip.camera, camMap) || targetClip.name;
    const actualDecision = fresh.reviews?.[boundClipId] || 'pending';
    const revMatches = writtenRev !== null && fresh.revision === writtenRev;
    const decisionMatches = actualDecision === decision;

    // P0-D：若写入后已被他人更新覆盖（版本或实际决策不一致），绝不冒充成功，旧撤回立即失效
    if (!revMatches || !decisionMatches) {
      state.lastReviewFeedback = null;
      showError(
        `你的操作（${reviewDecisionLabel(decision)}，写入 rev ${writtenRev ?? '?'}）已被更新至 rev ${fresh.revision}：`
        + `${code} 当前实际状态为「${reviewDecisionLabel(actualDecision)}」，旧撤回已失效，请核对最新结果`
      );
      safeRenderWorkspace();
      return;
    }

    const actionLabel = { confirmed: '已确认', excluded: '已排除', pending: '已撤回' }[decision];
    const parts = [`${actionLabel} ${code}（rev ${writtenRev} 已同步）`];

    // 组内段数变化说明
    if (prevGroupIdx >= 0 && decision === 'excluded') {
      const sameNode = fresh.nodes.find(n => n.clips.some(c => prevSnap.nodes[prevGroupIdx].clips.some(oc => oc.id === c.id)));
      const nextCount = sameNode ? sameNode.clips.length : 0;
      parts.push(`第 ${prevGroupIdx + 1} 组 ${prevGroupCount} → ${nextCount} 段`);
    } else if (decision === 'pending' && prevDecision === 'excluded') {
      parts.push(`共 ${fresh.nodes.length} 组有效节点`);
    }

    // 全局 last 变化说明
    const prevLast = prevSnap.last;
    const nextLast = fresh.last;
    if (!nextLast) {
      parts.push('全部候选已排除');
    } else if (!prevLast || prevLast.id !== nextLast.id) {
      const oldText = prevLast ? `${getCamCodeById(prevLast.camera, camMap)} ${fmtClock(prevLast.end)}` : '无';
      const newText = `${getCamCodeById(nextLast.camera, camMap)} ${fmtClock(nextLast.end)}`;
      parts.push(`最后出现变更：${oldText} → ${newText}`);
    } else {
      parts.push(`最后出现仍为 ${getCamCodeById(nextLast.camera, camMap)} ${fmtClock(nextLast.end)}`);
    }

    state.lastReviewFeedback = {
      jobId: boundJobId,
      text: parts.join(' · '),
      undoClipId: boundClipId,
      undoDecision: prevDecision,
      boundRevision: writtenRev,
    };
    safeRenderWorkspace();
    showToast(`${actionLabel} ${code}（rev ${writtenRev}）`);
  } catch (refreshErr) {
    if (state.reviewInFlightGen === myGen) state.reviewInFlightGen = null;
    if (myGen !== state.jobGen || boundJobId !== state.activeJobId) return;
    state.lastReviewFeedback = null;
    showError(`审核已提交，但拉取最新快照失败：${formatApiError(refreshErr)}`, '立即刷新', () => {
      if (myGen !== state.jobGen || boundJobId !== state.activeJobId) return;
      fetchFullSnapshot(boundJobId, myGen, false).catch(e => {
        if (myGen === state.jobGen && boundJobId === state.activeJobId) showError(formatApiError(e));
      });
    });
    safeRenderWorkspace();
  }
}

/* ========================================================================= */
/* 片段选中与同页精查模式切换（V3 01 ↔ V3 03，P0-B）                          */
/* ========================================================================= */
function openClip(clip, atEpoch = null, autoplay = false) {
  if (!clip) return;
  state.selectedClipId = clip.id;
  state.inspectSampleIdx = 0;
  const origin = clip.start - clip.seek;
  const seekSec = atEpoch !== null ? Math.max(0, atEpoch - origin) : Math.max(0, clip.seek);
  const meta = parseClipCamMeta(clip);
  const title = `${meta.floor ? meta.floor + ' ' : ''}${meta.title} ${meta.code} · ${fmtClock(origin + seekSec, true)}`;
  loadVideo(clip.media, seekSec, title, autoplay, clip, origin, 'clip');
  safeRenderWorkspace();
}

function setInspectMode(enabled) {
  if (enabled) {
    const clip = getSelectedClip();
    if (!state.snapshot || !clip) return;
    // P0-B：进入精查时严格核对当前播放器与选中 clip 的 media 与 origin，不一致即重载视频源
    if (!isClipAligned(clip)) {
      const origin = clip.start - clip.seek;
      const meta = parseClipCamMeta(clip);
      const title = `${meta.floor ? meta.floor + ' ' : ''}${meta.title} ${meta.code} · ${fmtClock(clip.start, true)}`;
      loadVideo(clip.media, Math.max(0, clip.seek), title, false, clip, origin, 'clip');
    }
  }
  state.inspectMode = Boolean(enabled);
  const workView = $('workView');
  workView.classList.toggle('mode-inspect', state.inspectMode);
  workView.classList.toggle('mode-workbench', !state.inspectMode);
  $('inspectHeader').hidden = !state.inspectMode;
  $('inspectControlsWrap').hidden = !state.inspectMode;
  $('inspectSidebar').hidden = !state.inspectMode;
  $('inspectBottomBar').hidden = !state.inspectMode;

  if (state.inspectMode) {
    renderInspectView();
  }
  paintPlayback();
}

$('enterInspectBtn').addEventListener('click', () => setInspectMode(true));
$('backToWorkbenchBtn').addEventListener('click', () => setInspectMode(false));

function findClipGroupIndex(clipId, snap = state.snapshot) {
  if (!snap?.nodes) return -1;
  return snap.nodes.findIndex(node => node.clips.some(c => c.id === clipId));
}

function getSelectedClip() {
  if (!state.snapshot || !state.selectedClipId) return null;
  return state.snapshot.clips.find(c => c.id === state.selectedClipId) || null;
}

/* ========================================================================= */
/* 工作台总渲染（V3 01 + V3 03）                                              */
/* ========================================================================= */
function renderWorkspace() {
  renderQueryPanelMode();
  renderSummaryBar();
  renderQueue();
  renderTimeline();
  renderLogs();
  const hasSelected = Boolean(getSelectedClip()) && !isPreviewMode();
  $('enterInspectBtn').disabled = !hasSelected;
  if (state.inspectMode) renderInspectView();
}

function renderQueryPanelMode() {
  const isDone = state.snapshot?.status === 'done';
  const showCompact = isDone && !state.editingConditions;
  $('queryPanelTitle').textContent = showCompact ? '查询条件' : '创建查找';
  $('searchSubmitBtn').hidden = showCompact;
  $('editCondBtn').hidden = !showCompact;

  // 在完成态展示「精查片段」作为主按钮，创建/修改态展示「开始查找」作为主按钮（全屏唯一实心青蓝按钮）
  $('enterInspectBtn').className = showCompact ? 'btn btn-primary' : 'btn btn-outline-cyan';
}

function renderSummaryBar() {
  const camCount = Object.keys(state.cameras).length;
  const dot = $('statusDot');
  const statusText = $('statusText');
  const covStrip = $('coverageStrip');
  const retryBtn = $('summaryRetryBtn');
  const lastSummary = $('lastSummary');
  const idleMeta = $('idleMeta');
  const snap = state.snapshot;
  const sum = state.summaryState;
  const camMap = getJobCamMap();

  covStrip.replaceChildren();
  covStrip.hidden = true;
  retryBtn.hidden = true;
  retryBtn.onclick = null;
  lastSummary.hidden = true;
  idleMeta.hidden = false;

  if (!sum) {
    dot.className = 'status-dot dot-idle';
    statusText.textContent = camCount
      ? `准备就绪 · ${camCount} 路配置 · 请选择单人参考并开始查找`
      : '尚未配置摄像头 · 请先前往「摄像头管理」添加机位与录像';
    idleMeta.textContent = '未运行';
    return;
  }

  // P1-O：严格仅将 state === 'scanned' 计入已扫数，清晰区分 outside_window / missing / failed
  const covItems = Array.isArray(sum.coverage) ? sum.coverage : [];
  const covCounts = {
    queued: 0,
    scanning: 0,
    scanned: 0,
    outside_window: 0,
    missing: 0,
    failed: 0,
  };
  for (const item of covItems) {
    if (Object.prototype.hasOwnProperty.call(covCounts, item.state)) {
      covCounts[item.state]++;
    }
  }

  if (covItems.length) {
    const covStateLabels = {
      queued: '排队',
      scanning: '扫描中',
      scanned: '已扫',
      outside_window: '窗外',
      missing: '缺录像',
      failed: '失败',
    };
    if (sum.status === 'running') {
      for (const item of covItems) {
        const code = getCamCodeById(item.camera, camMap);
        el('span', { class: `cov-pill mono tabular-nums ${item.state}` }, `${code} ${covStateLabels[item.state] || item.state}`, covStrip);
      }
    } else {
      const order = ['scanned', 'outside_window', 'missing', 'failed'];
      for (const st of order) {
        if (!covCounts[st]) continue;
        el('span', { class: `cov-pill tabular-nums ${st}` }, `${covStateLabels[st]} ${covCounts[st]} 路`, covStrip);
      }
    }
    covStrip.hidden = covStrip.children.length === 0;
  }

  if (sum.status === 'running') {
    dot.className = 'status-dot dot-running';
    const prog = sum.progress || {};
    const activeName = prog.active_camera_id
      ? (camMap[prog.active_camera_id]?.name || getCamCodeById(prog.active_camera_id, camMap))
      : '初始化中';
    const elapsed = Math.max(0, Math.floor((Date.now() - state.runningStartMs) / 1000));
    const scannedCount = covItems.length ? covCounts.scanned : (prog.scanned_count ?? 0);
    const queuedCount = covItems.length ? covCounts.queued : (prog.queued_count ?? 0);
    const extraParts = [];
    if (covCounts.outside_window) extraParts.push(`窗外 ${covCounts.outside_window}`);
    if (covCounts.missing) extraParts.push(`缺录像 ${covCounts.missing}`);
    if (covCounts.failed) extraParts.push(`失败 ${covCounts.failed}`);
    const extraStr = extraParts.length ? ` · ${extraParts.join(' / ')}` : '';
    statusText.textContent = `正在查找 · 当前：${activeName} · 已扫 ${scannedCount} 路 · 排队 ${queuedCount} 路${extraStr} · 已用 ${elapsed}s`;
    idleMeta.textContent = `rev ${sum.revision ?? 1}`;
    return;
  }

  if (sum.status === 'error') {
    dot.className = 'status-dot dot-error';
    statusText.textContent = `查找失败 · ${sum.error || '请检查录像与配置后重试'}`;
    idleMeta.textContent = sum.code || 'ERROR';
    return;
  }

  // P1-F：终态但完整快照尚未拉回或拉取失败
  if (!snap) {
    if (state.fullSnapshotFailed) {
      const failed = state.fullSnapshotFailed;
      dot.className = 'status-dot dot-error';
      statusText.textContent = `任务已完成，但拉取完整结果失败（${failed.message}）`;
      idleMeta.textContent = '拉取中断';
      retryBtn.hidden = false;
      retryBtn.onclick = () => {
        if (failed.myGen !== state.jobGen || failed.jobId !== state.activeJobId) return;
        state.fullSnapshotFailCount = 0;
        state.fullSnapshotFailed = null;
        clearError();
        safeRenderWorkspace();
        pollFullSnapshot(failed.jobId, failed.myGen, failed.autoOpenClip, failed.hydrateQuery);
      };
    } else {
      dot.className = 'status-dot dot-running';
      const retryNote = state.fullSnapshotFailCount > 0
        ? `（第 ${state.fullSnapshotFailCount}/${MAX_FULL_SNAPSHOT_FAILS} 次重试）`
        : '';
      statusText.textContent = `扫描已完成，正在拉取完整结果${retryNote}…`;
      idleMeta.textContent = `rev ${sum.revision ?? 1}`;
    }
    return;
  }

  dot.className = 'status-dot dot-done';
  idleMeta.hidden = true;
  const doneParts = [`查找完成`, `已扫 ${covCounts.scanned} 路`];
  if (covCounts.outside_window) doneParts.push(`窗外 ${covCounts.outside_window}`);
  if (covCounts.missing) doneParts.push(`缺录像 ${covCounts.missing}`);
  if (covCounts.failed) doneParts.push(`失败 ${covCounts.failed}`);
  doneParts.push(`${snap.clips.length} 个片段 / ${snap.nodes.length} 组`, `rev ${snap.revision}`);
  statusText.textContent = doneParts.join(' · ');

  lastSummary.hidden = false;
  const lastCamEl = $('lastCamName');
  const lastClockEl = $('lastClock');
  const lastBadge = $('lastStateBadge');
  const confirmedHint = $('lastConfirmedHint');
  confirmedHint.hidden = true;

  if (!snap.clips.length) {
    lastCamEl.textContent = '未发现匹配片段';
    lastClockEl.textContent = '--:--:--';
    lastBadge.className = 'state-pill';
    lastBadge.textContent = '请检查时窗 / 参考 / 邻接';
    $('lastJumpBtn').onclick = null;
    return;
  }

  if (!snap.last) {
    lastCamEl.textContent = '全部候选已排除';
    lastClockEl.textContent = '--:--:--';
    lastBadge.className = 'state-pill excluded';
    lastBadge.textContent = '可在队列或时间轴撤回';
    $('lastJumpBtn').onclick = null;
    return;
  }

  const lastClip = snap.last;
  const meta = parseClipCamMeta(lastClip, snap.id);
  const tiedCount = (snap.last_ids || []).length;
  lastCamEl.replaceChildren();
  lastCamEl.append(`${meta.floor ? meta.floor + ' ' : ''}${meta.title} `);
  el('span', { class: 'mono cyan' }, meta.code, lastCamEl);
  if (tiedCount > 1) {
    el('span', { class: 'tick muted' }, ` (+${tiedCount - 1} 并列)`, lastCamEl);
  }
  lastClockEl.textContent = fmtClock(lastClip.end, true);

  const lastRev = snap.reviews?.[lastClip.id] || 'pending';
  lastBadge.className = `state-pill tabular-nums ${lastRev}`;
  lastBadge.textContent = lastRev === 'confirmed' ? '✓ 已确认' : '○ 待核对';

  $('lastJumpBtn').onclick = () => openClip(lastClip, lastClip.end, false);

  // 区分「最近候选 (last)」与「最后已确认 (last_confirmed_ids)」
  const confIds = snap.last_confirmed_ids || [];
  if (confIds.length && lastRev !== 'confirmed') {
    const confClip = snap.clips.find(c => c.id === confIds[confIds.length - 1]);
    if (confClip) {
      const tieNote = confIds.length > 1 ? ` (+${confIds.length - 1} 并列)` : '';
      confirmedHint.textContent = `最后已确认：${getCamCodeById(confClip.camera, camMap)} ${fmtClock(confClip.end, true)}${tieNote}`;
      confirmedHint.hidden = false;
    }
  }
}

/* ========================================================================= */
/* 核对队列渲染（V3 01 右栏）                                                 */
/* ========================================================================= */
$('clipCamFilter').addEventListener('change', e => {
  state.clipCamFilter = e.target.value;
  renderQueue();
});

for (const chip of $('queueStateTabs').querySelectorAll('.chip')) {
  chip.addEventListener('click', () => {
    state.clipStateFilter = chip.dataset.filter;
    for (const c of $('queueStateTabs').querySelectorAll('.chip')) {
      c.classList.toggle('active', c === chip);
    }
    renderQueue();
  });
}

function syncRerankToggleUI() {
  const toggle = $('rerankFeedbackToggle');
  const hint = $('rerankStatusHint');
  if (!toggle || !hint) return;
  const enabled = state.rerankMode === 'feedback';
  toggle.checked = enabled;
  const snap = state.snapshot;
  toggle.disabled = !snap || snap.status !== 'done';
  if (!enabled) {
    hint.textContent = '默认时间序';
    hint.className = 'micro muted tabular-nums';
  } else if (snap && snap.rerank_mode === 'feedback' && snap.feedback_active) {
    hint.textContent = '待核对已按反馈重排';
    hint.className = 'micro cyan tabular-nums';
  } else {
    hint.textContent = '已开启 · 待跨镜确认/排除';
    hint.className = 'micro muted tabular-nums';
  }
}

$('rerankFeedbackToggle').addEventListener('change', async e => {
  const nextMode = e.target.checked ? 'feedback' : 'none';
  state.rerankMode = nextMode;
  syncRerankToggleUI();
  if (!state.activeJobId || !state.snapshot || state.snapshot.status !== 'done') {
    renderQueue();
    return;
  }
  if (nextMode === 'none') {
    // 立即按 snap.clips 原始时间序还原队列，避免请求返回前出现瞬态序不一致
    renderQueue();
  }
  const jobId = state.activeJobId;
  const myGen = state.jobGen;
  try {
    await fetchFullSnapshot(jobId, myGen, false, false);
  } catch (err) {
    if (myGen === state.jobGen && jobId === state.activeJobId) {
      showError(`切换反馈重排失败：${formatApiError(err)}`);
      syncRerankToggleUI();
    }
  }
});

function renderQueue() {
  const list = $('queueList');
  const countsEl = $('queueCounts');
  const filterSel = $('clipCamFilter');
  list.replaceChildren();
  syncRerankToggleUI();

  const snap = state.snapshot;
  if (!snap) {
    countsEl.textContent = state.summaryState?.status === 'running' ? '正在扫描生成候选…' : '等待查找结果';
    el('div', { class: 'empty-box' }, state.summaryState?.status === 'running' ? '正在按邻接拓扑扫描，请查看下方实时日志…' : '提交单人参考后生成候选片段', list);
    return;
  }

  const camMap = getJobCamMap(snap.id);
  const reviewDisabled = isReviewInFlight() || isPreviewMode();

  // 同步机位筛选选项（冻结任务期名称）
  const prevVal = state.clipCamFilter;
  filterSel.replaceChildren();
  el('option', { value: '' }, `全部机位 (${snap.clips.length})`, filterSel);
  const seenCams = new Map();
  for (const c of snap.clips) {
    if (!seenCams.has(c.camera)) seenCams.set(c.camera, camMap[c.camera]?.name || c.name);
  }
  for (const [cid, cname] of seenCams) {
    el('option', { value: cid }, cname, filterSel);
  }
  if ([...filterSel.options].some(o => o.value === prevVal)) {
    filterSel.value = prevVal;
  } else {
    state.clipCamFilter = '';
    filterSel.value = '';
  }

  // 计数（严格以 reviews[id] ?? 'pending' 计算）
  let pendingN = 0, confirmedN = 0, excludedN = 0;
  for (const c of snap.clips) {
    const st = snap.reviews?.[c.id] || 'pending';
    if (st === 'confirmed') confirmedN++;
    else if (st === 'excluded') excludedN++;
    else pendingN++;
  }
  const countParts = [`待核对 ${pendingN}`];
  if (confirmedN > 0) countParts.push(`已确认 ${confirmedN}`);
  if (excludedN > 0) countParts.push(`已排除 ${excludedN}`);
  countsEl.textContent = countParts.join(' · ');

  const lastIds = new Set(snap.last_ids || (snap.last ? [snap.last.id] : []));
  const filtered = snap.clips.filter(c => {
    if (state.clipCamFilter && c.camera !== state.clipCamFilter) return false;
    const st = snap.reviews?.[c.id] || 'pending';
    if (state.clipStateFilter !== 'all' && st !== state.clipStateFilter) return false;
    return true;
  });

  const rerankActive = (
    state.rerankMode === 'feedback'
    && snap.rerank_mode === 'feedback'
    && Boolean(snap.feedback_active)
    && Array.isArray(snap.pending_order)
  );
  if (rerankActive && filtered.length > 1) {
    const orderMap = new Map(snap.pending_order.map((cid, idx) => [cid, idx]));
    const origIdx = new Map(filtered.map((c, idx) => [c.id, idx]));
    filtered.sort((a, b) => {
      const aPend = (snap.reviews?.[a.id] || 'pending') === 'pending';
      const bPend = (snap.reviews?.[b.id] || 'pending') === 'pending';
      if (aPend !== bPend) return aPend ? -1 : 1;
      if (aPend && bPend) {
        const ra = orderMap.has(a.id) ? orderMap.get(a.id) : Number.MAX_SAFE_INTEGER;
        const rb = orderMap.has(b.id) ? orderMap.get(b.id) : Number.MAX_SAFE_INTEGER;
        if (ra !== rb) return ra - rb;
      }
      return origIdx.get(a.id) - origIdx.get(b.id);
    });
  }

  if (!filtered.length) {
    el('div', { class: 'empty-box' }, snap.clips.length ? '当前筛选条件下无片段' : '本次查找未发现匹配片段', list);
    return;
  }

  // 捕获不可变绑定上下文
  const boundJobId = snap.id;
  const boundRev = snap.revision;

  for (const clip of filtered) {
    const st = snap.reviews?.[clip.id] || 'pending';
    const isSel = !isPreviewMode() && clip.id === state.selectedClipId;
    const isLast = st !== 'excluded' && lastIds.has(clip.id);
    const isOcc = clip.edge != null && clip.edge_kind === 'occluded';
    const groupIdx = findClipGroupIndex(clip.id, snap);
    const meta = parseClipCamMeta(clip, snap.id);

    const card = el('div', {
      class: `queue-item ${st}${isSel ? ' selected' : ''}`,
      dataset: { clipId: clip.id },
      onclick: () => openClip(clip, clip.start, false),
    }, null, list);

    const mainRow = el('div', { class: 'queue-item-main' }, null, card);
    if (clip.samples?.[0]?.image) {
      el('img', { class: 'queue-thumb', src: clip.samples[0].image, alt: `${meta.code} 缩略图` }, null, mainRow);
    } else {
      el('div', { class: 'queue-thumb-ph mono' }, meta.code, mainRow);
    }

    const info = el('div', { class: 'queue-info' }, null, mainRow);
    const rowTop = el('div', { class: 'queue-row-top' }, null, info);
    const titleSpan = el('span', { class: 'queue-cam-name', title: meta.raw }, null, rowTop);
    titleSpan.append(`${meta.floor ? meta.floor + ' ' : ''}${meta.title} `);
    el('span', { class: `mono ${isSel ? 'cyan' : 'muted'}` }, meta.code, titleSpan);

    const iconText = st === 'confirmed' ? '✓' : (st === 'excluded' ? '已排除' : '○');
    const iconCls = st === 'confirmed' ? 'green' : (st === 'excluded' ? 'tick gray' : 'text-main');
    el('span', { class: iconCls, title: st === 'confirmed' ? '已确认' : (st === 'excluded' ? '已排除' : '待核对') }, iconText, rowTop);

    const rowBot = el('div', { class: 'queue-row-bot' }, null, info);
    const timeWrap = el('span', { class: 'queue-time mono tabular-nums' }, fmtShortRange(clip.start, clip.end), rowBot);
    if (rerankActive && st === 'pending' && Number.isFinite(clip.feedback_delta) && Math.abs(clip.feedback_delta) >= 0.001) {
      const sign = clip.feedback_delta > 0 ? '+' : '';
      el('span', {
        class: `rerank-delta mono tabular-nums ${clip.feedback_delta > 0 ? 'pos' : 'neg'}`,
        title: `原始分 ${(Number.isFinite(clip.appearance_score) ? clip.appearance_score : clip.score).toFixed(3)}，反馈调整 ${sign}${clip.feedback_delta.toFixed(3)}`,
      }, `${sign}${clip.feedback_delta.toFixed(3)}`, timeWrap);
    }

    if (st === 'excluded') {
      const undoBtn = el('button', {
        type: 'button',
        class: 'btn-link-sm',
        disabled: reviewDisabled,
        onclick: ev => {
          ev.stopPropagation();
          submitReview(boundJobId, clip.id, 'pending', boundRev);
        },
      }, '撤回', rowBot);
      undoBtn.title = isPreviewMode() ? '预览模式下禁止审核，请先点击选中片段' : '撤回排除，恢复为待核对';
    } else if (isOcc) {
      el('span', { class: 'tick amber' }, '◇ 遮挡推断', rowBot);
    } else if (isLast) {
      el('span', { class: 'tick cyan' }, '最后出现', rowBot);
    } else if (groupIdx >= 0) {
      el('span', { class: 'tick muted tabular-nums' }, `第 ${groupIdx + 1} 组`, rowBot);
    }

    // 选中行展开直接操作按钮（确认 / 排除 / 撤回），预览态严格禁用
    if (isSel) {
      if (st === 'pending') {
        const acts = el('div', { class: 'queue-actions' }, null, card);
        el('button', {
          type: 'button',
          class: 'btn btn-sm btn-outline-green',
          disabled: reviewDisabled,
          onclick: ev => {
            ev.stopPropagation();
            submitReview(boundJobId, clip.id, 'confirmed', boundRev);
          },
        }, '✓ 确认', acts);
        el('button', {
          type: 'button',
          class: 'btn btn-sm btn-danger-outline',
          disabled: reviewDisabled,
          onclick: ev => {
            ev.stopPropagation();
            submitReview(boundJobId, clip.id, 'excluded', boundRev);
          },
        }, '× 排除', acts);
      } else if (st === 'confirmed') {
        const acts = el('div', { class: 'queue-actions single' }, null, card);
        el('button', {
          type: 'button',
          class: 'btn btn-sm btn-overlay',
          disabled: reviewDisabled,
          onclick: ev => {
            ev.stopPropagation();
            submitReview(boundJobId, clip.id, 'pending', boundRev);
          },
        }, '撤回待核对', acts);
      }
    }
  }
}

/* ========================================================================= */
/* 两级轨迹时间轴（V3 01 下带，严格按后端 nodes / last / 断轴 // 渲染）        */
/* ========================================================================= */
function renderTimeline() {
  const ovTrack = $('overviewTrack');
  const ovScale = $('overviewScale');
  const nodesRow = $('nodesRow');
  const subtitle = $('timelineSubtitle');
  const feedback = $('timelineFeedback');
  const undoBtn = $('timelineUndoBtn');

  // 保留播放头节点
  const playhead = $('overviewPlayhead');
  ovTrack.replaceChildren(playhead);
  ovScale.replaceChildren();
  nodesRow.replaceChildren();

  const snap = state.snapshot;
  if (!snap) {
    const start = parseLocalInputValue($('startInput').value);
    const end = parseLocalInputValue($('endInput').value);
    if (Number.isFinite(start) && Number.isFinite(end) && end > start) {
      renderOverviewScale(ovScale, start, end);
      subtitle.textContent = `当前时窗 ${fmtRelMMSS(end - start)} · 等待查找结果`;
    } else {
      subtitle.textContent = '线性总览与分组节点展开';
    }
    el('div', { class: 'nodes-empty' }, state.summaryState?.status === 'running' ? '正在按邻接顺序扫描录像，完成后生成轨迹分组…' : '等待开始查找…', nodesRow);
    feedback.textContent = '按起点与出向邻接追踪，审核改动自动同步版本';
    undoBtn.hidden = true;
    return;
  }

  const qStart = snap.query?.start;
  const qEnd = snap.query?.end;
  let min = Number.isFinite(qStart) ? qStart : Infinity;
  let max = Number.isFinite(qEnd) ? qEnd : -Infinity;
  for (const c of snap.clips) {
    min = Math.min(min, c.start);
    max = Math.max(max, c.end);
  }
  if (!Number.isFinite(min) || !Number.isFinite(max) || max <= min) {
    min = MIDNIGHT;
    max = MIDNIGHT + 60;
  }
  state._overviewBounds = { min, max };
  const span = max - min;
  const pct = t => Math.max(0, Math.min(100, ((t - min) / span) * 100));

  subtitle.textContent = `0–${Math.round(span)} 秒全程总览与 ${snap.nodes.length} 组节点展开`;
  renderOverviewScale(ovScale, min, max);

  const camMap = getJobCamMap(snap.id);
  const lastIds = new Set(snap.last_ids || (snap.last ? [snap.last.id] : []));

  // 上带：长盲区标注（>30s，不画虚线连接）
  for (let i = 0; i < snap.nodes.length - 1; i++) {
    const gStart = snap.nodes[i].end;
    const gEnd = snap.nodes[i + 1].start;
    const gap = gEnd - gStart;
    if (gap > 30) {
      const left = pct(gStart);
      const width = pct(gEnd) - left;
      if (width > 6) {
        const band = el('div', {
          class: 'ov-gap-band',
          style: { left: `${left.toFixed(2)}%`, width: `${width.toFixed(2)}%` },
        }, null, ovTrack);
        el('span', { class: 'micro mono muted tabular-nums' }, `${gap.toFixed(2)}s 无有效候选`, band);
      }
    }
  }

  // 上带：各片段线性比例条
  for (const clip of snap.clips) {
    const st = snap.reviews?.[clip.id] || 'pending';
    const isSel = !isPreviewMode() && clip.id === state.selectedClipId;
    const isLast = st !== 'excluded' && lastIds.has(clip.id);
    const left = pct(clip.start);
    const width = Math.max(0.55, pct(clip.end) - left);
    const code = getCamCodeById(clip.camera, camMap);

    el('button', {
      type: 'button',
      class: `ov-bar ${st}${isSel ? ' selected' : ''}${isLast ? ' last' : ''}`,
      style: { left: `${left.toFixed(3)}%`, width: `${width.toFixed(3)}%` },
      title: `${code} ${fmtShortRange(clip.start, clip.end)}${st === 'excluded' ? ' (已排除)' : ''}`,
      onclick: () => openClip(clip, clip.start, false),
    }, null, ovTrack);

    if (st !== 'excluded' && clip.edge != null && clip.edge_kind === 'occluded') {
      el('span', {
        class: 'ov-diamond',
        style: { left: `${pct(clip.edge).toFixed(3)}%` },
        title: `${code} ◇ 遮挡推断 ${fmtClock(clip.edge, true)}`,
      }, '◇', ovTrack);
    }
  }

  // 归类已排除片段（不混入 nodes，独立灰显复核入口）
  const excludedClips = snap.clips.filter(c => snap.reviews?.[c.id] === 'excluded');
  const assignedExcl = new Set();

  if (!snap.nodes.length) {
    if (!snap.clips.length) {
      el('div', { class: 'nodes-empty' }, '本次查找未发现匹配片段 · 请检查查询时窗、参考裁图与邻接配置', nodesRow);
    } else {
      // 全部已排除：展示独立灰色复核卡
      for (const ex of excludedClips) {
        renderStandaloneExcludedCard(ex, nodesRow, snap);
      }
    }
  } else {
    // 严格按后端 snap.nodes 渲染
    for (let idx = 0; idx < snap.nodes.length; idx++) {
      const node = snap.nodes[idx];

      // 组间 >30s 插入双斜线断轴 //（绝不画误导性虚线）
      if (idx > 0) {
        const prevEnd = snap.nodes[idx - 1].end;
        const gap = node.start - prevEnd;
        if (gap > 30) {
          const gapExcl = excludedClips.filter(c => !assignedExcl.has(c.id) && c.start >= prevEnd && c.end <= node.start);
          gapExcl.forEach(c => assignedExcl.add(c.id));
          renderBreakCard(idx, prevEnd, node.start, gap, min, node.clips[0], gapExcl, nodesRow, snap);
        }
      }

      // 找出与该组时间重叠的已排除片段，附在该卡底部的独立灰色轨道
      const overlappingExcl = excludedClips.filter(
        c => !assignedExcl.has(c.id) && c.start < node.end + 1.5 && c.end > node.start - 1.5
      );
      overlappingExcl.forEach(c => assignedExcl.add(c.id));

      renderNodeCard(node, idx, min, lastIds, overlappingExcl, nodesRow, snap);
    }

    // 剩余未归属任何组或断轴的已排除片段
    for (const ex of excludedClips) {
      if (!assignedExcl.has(ex.id)) {
        renderStandaloneExcludedCard(ex, nodesRow, snap);
      }
    }
  }

  // 底部反馈条（P0-D：撤回严格绑定原写入 revision，版本不符立即失效；P0-B：预览态禁审）
  const fb = state.lastReviewFeedback;
  const undoValid = Boolean(
    fb
    && fb.jobId === snap.id
    && Number.isInteger(fb.boundRevision)
    && fb.boundRevision === snap.revision
  );
  if (fb && !undoValid) {
    state.lastReviewFeedback = null;
  }

  if (undoValid) {
    feedback.textContent = fb.text;
    undoBtn.hidden = false;
    undoBtn.disabled = isReviewInFlight() || isPreviewMode();
    undoBtn.title = isPreviewMode() ? '预览模式下禁止撤回，请先点击片段' : `按 rev ${fb.boundRevision} 撤回上一步审核`;
    undoBtn.onclick = () => {
      if (!state.snapshot || state.snapshot.id !== fb.jobId || state.snapshot.revision !== fb.boundRevision) {
        state.lastReviewFeedback = null;
        renderTimeline();
        showError('审核版本已变更，旧撤回已失效，请核对最新结果');
        return;
      }
      submitReview(fb.jobId, fb.undoClipId, fb.undoDecision, fb.boundRevision);
    };
  } else {
    const covScanned = (snap.coverage || []).filter(c => c.state === 'scanned').length;
    feedback.textContent = isPreviewMode()
      ? `机位预览模式（禁审）· 点击任意片段卡片进入播放与核对 · rev ${snap.revision}`
      : `已完成 ${covScanned} 路扫描 · 严格按服务端 nodes 分组（rev ${snap.revision}），点击任意卡片查看并核对`;
    undoBtn.hidden = true;
    undoBtn.onclick = null;
  }

  paintPlayback();
}

function renderOverviewScale(container, min, max) {
  const span = Math.max(1, max - min);
  const tickCount = 5;
  for (let i = 0; i <= tickCount; i++) {
    const t = min + (span * i) / tickCount;
    const label = span <= 3600 ? fmtRelMMSS(t - min) : fmtClock(t);
    const sp = el('span', {}, label, container);
    if (i === 0) sp.style.left = '0';
    else if (i === tickCount) sp.style.right = '0';
    else {
      sp.style.left = `${(i / tickCount * 100).toFixed(2)}%`;
      sp.style.transform = 'translateX(-50%)';
    }
  }
}

function renderNodeCard(node, idx, baseEpoch, lastIds, excludedList, parent, snap) {
  const camMap = getJobCamMap(snap.id);
  const clips = node.clips || [];
  const multi = clips.length > 1;
  const hasSelected = !isPreviewMode() && clips.some(c => c.id === state.selectedClipId);
  const hasLast = clips.some(c => lastIds.has(c.id));
  const singleNoOut = !multi && clips[0] && !(camMap[clips[0].camera]?.neighbors?.length);

  const card = el('div', {
    class: `node-card${multi ? ' multi' : ''}${hasSelected ? ' has-selected' : ''}${hasLast ? ' is-last' : ''}`,
    onclick: () => openClip(clips[0], clips[0].start, false),
  }, null, parent);

  // 顶部：机位短码 + 紧凑组号标签（适配 1440px 零溢出）
  const head = el('div', { class: 'node-head' }, null, card);
  const codes = [...new Set(clips.map(c => getCamCodeById(c.camera, camMap)))];
  el('span', { class: 'node-cam-title mono', title: clips.map(c => camMap[c.camera]?.name || c.name).join(' / ') },
    codes.join('/') + (hasSelected && !multi ? ' · 选' : ''), head);
  let badge = `${idx + 1} 组`;
  if (multi) badge += ` · ${clips.length} 段`;
  else if (singleNoOut) badge += ' · 末';
  el('span', { class: `micro tabular-nums nowrap ${hasSelected ? 'cyan' : 'muted'}` }, badge, head);

  // 中部：组内片段泳道
  const lanes = el('div', { class: 'node-lanes' }, null, card);
  const nodeSpan = Math.max(0.5, node.end - node.start);

  for (const clip of clips) {
    const rev = snap.reviews?.[clip.id] || 'pending';
    const isSel = !isPreviewMode() && clip.id === state.selectedClipId;
    const isLast = lastIds.has(clip.id);
    const isOcc = clip.edge != null && clip.edge_kind === 'occluded';
    const hasDirect = clip.edge != null && !isOcc;
    const clipName = camMap[clip.camera]?.name || clip.name;

    const btn = el('button', {
      type: 'button',
      class: `lane-btn ${rev}${isSel ? ' selected' : ''}${isLast ? ' last' : ''}`,
      title: `${clipName} ${fmtShortRange(clip.start, clip.end)}`,
      onclick: ev => {
        ev.stopPropagation();
        openClip(clip, clip.start, false);
      },
    }, null, lanes);

    if (multi) {
      el('span', { class: `micro mono ${isSel ? 'cyan' : 'muted'}` }, getCamCodeById(clip.camera, camMap), btn);
    }

    const barWrap = el('span', { class: 'lane-bar-wrap' }, null, btn);
    const leftPct = multi ? Math.max(0, ((clip.start - node.start) / nodeSpan) * 55) : 0;
    const widthPct = multi ? Math.max(24, ((clip.end - clip.start) / nodeSpan) * 75) : 100;
    const bar = el('span', { class: 'lane-bar' }, null, barWrap);
    bar.style.marginLeft = `${leftPct.toFixed(1)}%`;
    bar.style.flex = multi ? `0 1 ${Math.min(100 - leftPct, widthPct).toFixed(1)}%` : '1';

    if (isOcc) {
      el('span', { class: 'lane-dash-occ', 'aria-hidden': 'true' }, null, barWrap);
      el('span', { class: 'tick amber', title: `◇ 遮挡推断 ${fmtClock(clip.edge, true)}` }, '◇', barWrap);
    } else if (hasDirect) {
      el('span', { class: `lane-dot${isLast ? ' last' : ''}`, title: `● 触边 ${fmtClock(clip.edge, true)}` }, null, barWrap);
    }

    // P1-L：跨层触发短提示仅基于冻结任务期机位元数据且存在实际触发
    const crossFloorTarget = findCrossFloorTargetCode(clip, snap.id);
    if (multi && crossFloorTarget) {
      el('span', { class: 'micro cyan nowrap' }, `→${crossFloorTarget}`, btn);
    } else if (rev === 'confirmed') {
      el('span', { class: 'micro green' }, '✓', btn);
    }
  }

  // 独立灰色已排除轨道（严禁参与组内有效计数）
  if (excludedList.length) {
    const strip = el('div', { class: 'node-excluded-strip' }, null, card);
    for (const ex of excludedList) {
      const exBtn = el('button', {
        type: 'button',
        class: 'node-excl-btn',
        onclick: ev => {
          ev.stopPropagation();
          openClip(ex, ex.start, false);
        },
      }, null, strip);
      el('span', { class: 'mono strike tabular-nums' }, `${getCamCodeById(ex.camera, camMap)} ${fmtSec2(ex.start - baseEpoch)}–${fmtSec2(ex.end - baseEpoch)}`, exBtn);
      el('span', {}, '已排除', exBtn);
    }
  }

  // 底部：相对起止时刻 + 性质/全局最后标记
  const foot = el('div', { class: 'node-foot' }, null, card);
  const relStart = node.start - baseEpoch;
  const relEnd = node.end - baseEpoch;
  const rangeStr = (relStart >= 0 && relEnd < 3600)
    ? `${fmtSec2(relStart)}–${fmtSec2(relEnd)}`
    : fmtShortRange(node.start, node.end);
  el('span', { class: `mono tabular-nums ${hasSelected ? 'text-main' : 'muted'}` }, rangeStr, foot);

  const anyOcc = clips.some(c => c.edge != null && c.edge_kind === 'occluded');
  if (hasLast) {
    const lastEnd = Math.max(...clips.filter(c => lastIds.has(c.id)).map(c => c.end));
    el('span', { class: 'mono cyan tabular-nums', title: '全局最后出现' }, fmtRelMMSS(lastEnd - baseEpoch, true), foot);
  } else if (anyOcc) {
    el('span', { class: 'amber' }, '遮挡', foot);
  }
}

function renderStandaloneExcludedCard(clip, parent, snap) {
  const camMap = getJobCamMap(snap.id);
  const card = el('div', {
    class: `node-card excluded-only${!isPreviewMode() && clip.id === state.selectedClipId ? ' has-selected' : ''}`,
    onclick: () => openClip(clip, clip.start, false),
  }, null, parent);
  const head = el('div', { class: 'node-head' }, null, card);
  el('span', { class: 'mono gray', style: { textDecoration: 'line-through' } }, getCamCodeById(clip.camera, camMap), head);
  el('span', { class: 'micro gray' }, '已排除', head);
  el('span', { class: 'micro mono gray tabular-nums', style: { textDecoration: 'line-through' } }, fmtShortRange(clip.start, clip.end), card);
  el('button', {
    type: 'button',
    class: 'btn-link-sm',
    disabled: isReviewInFlight() || isPreviewMode(),
    onclick: ev => {
      ev.stopPropagation();
      submitReview(snap.id, clip.id, 'pending', snap.revision);
    },
  }, '撤回排除', card);
}

function renderBreakCard(idx, prevEnd, nextStart, gap, baseEpoch, nextClip, gapExcl, parent, snap) {
  const camMap = getJobCamMap(snap.id);
  const breakKey = `${idx}-${Math.round(prevEnd)}-${Math.round(nextStart)}`;
  const isExpanded = state.expandedBreaks.has(breakKey);
  const card = el('div', { class: `break-card${isExpanded ? ' expanded' : ''}` }, null, parent);

  const top = el('div', { class: 'break-top' }, null, card);
  el('span', { class: 'break-slash mono' }, '//', top);
  el('span', { class: 'micro mono muted tabular-nums' },
    `${fmtRelMMSS(prevEnd - baseEpoch, true)}–${fmtRelMMSS(nextStart - baseEpoch, true)}`, top);

  const mid = el('div', { class: 'break-mid' }, null, card);
  const exclSuffix = gapExcl.length ? `（含${gapExcl.length}排除）` : '';
  el('span', { class: 'muted tabular-nums' }, `${gap.toFixed(2)}s 空档${exclSuffix}`, mid);
  el('button', {
    type: 'button',
    class: 'btn-link-sm',
    onclick: () => {
      if (isExpanded) state.expandedBreaks.delete(breakKey);
      else state.expandedBreaks.add(breakKey);
      renderTimeline();
    },
  }, isExpanded ? '收起' : '展开', mid);

  if (isExpanded) {
    const detail = el('div', { class: 'break-detail' }, null, card);
    el('span', { class: 'micro muted' }, `绝对时钟：${fmtClock(prevEnd, true)} 至 ${fmtClock(nextStart, true)}（盲区无连续轨迹，不插值补画）`, detail);
    if (gapExcl.length) {
      for (const ex of gapExcl) {
        const row = el('div', { class: 'node-excl-btn' }, null, detail);
        el('span', { class: 'mono strike tabular-nums' }, `${getCamCodeById(ex.camera, camMap)} ${fmtShortRange(ex.start, ex.end)}`, row);
        el('button', {
          type: 'button',
          class: 'btn-link-sm',
          onclick: () => openClip(ex, ex.start, false),
        }, '查看', row);
      }
    }
    if (nextClip) {
      el('button', {
        type: 'button',
        class: 'btn btn-sm btn-overlay',
        onclick: () => openClip(nextClip, nextClip.start, false),
      }, `跳至下次出现（${getCamCodeById(nextClip.camera, camMap)}）`, detail);
    }
  }
}

function findCrossFloorTargetCode(clip, jobId = null) {
  // P1-L：仅当片段实际存在出口触发时才计算跨层目标，且严格读取冻结任务期机位元数据
  const alerts = clip.alerts || [];
  if (!alerts.length && clip.edge === null && clip.edge === undefined) return '';
  const camMap = getJobCamMap(jobId);
  const srcCam = camMap[clip.camera];
  if (!srcCam) return '';
  const srcFloor = detectFloor(srcCam);
  if (!srcFloor) return '';
  const targetIds = alerts.length
    ? alerts.flatMap(a => a.target_ids || [])
    : (srcCam.neighbors || []);
  for (const nbId of targetIds) {
    const nb = camMap[nbId];
    if (!nb) continue;
    const nbFloor = detectFloor(nb);
    if (nbFloor && nbFloor !== srcFloor) return getCamCodeById(nbId, camMap);
  }
  return '';
}

/* ========================================================================= */
/* 同页带框精查模式渲染（V3 03，P0-A, P0-B, P1-L）                            */
/* ========================================================================= */
function renderInspectView() {
  const snap = state.snapshot;
  const clip = getSelectedClip();
  if (!snap || !clip) {
    setInspectMode(false);
    return;
  }

  const meta = parseClipCamMeta(clip, snap.id);
  const rev = snap.reviews?.[clip.id] || 'pending';

  // 顶部返回栏
  const titleEl = $('inspectTitle');
  titleEl.replaceChildren();
  titleEl.append(`${meta.floor ? meta.floor + ' ' : ''}${meta.title} `);
  el('span', { class: 'mono cyan' }, meta.code, titleEl);
  el('span', { class: 'mono muted', style: { marginLeft: '10px', fontWeight: '400', fontSize: '14px' } },
    fmtShortRange(clip.start, clip.end), titleEl);

  const badge = $('inspectStateBadge');
  badge.className = `state-pill tabular-nums ${rev}`;
  badge.textContent = `${{ pending: '○ 待核对', confirmed: '✓ 已确认', excluded: '已排除' }[rev]} · rev ${snap.revision}`;

  $('inspectCamCode').textContent = meta.code;

  // P0-A：精查参考图严格按 snap.id 从 jobRefCache 读取，绝不张冠李戴当前输入框草稿图
  const jobRefUrl = getJobRefImage(snap.id);
  const hasRef = Boolean(jobRefUrl);
  const refImgEl = $('inspectRefImg');
  const refEmptyEl = $('inspectRefEmpty');
  refImgEl.hidden = !hasRef;
  refEmptyEl.hidden = hasRef;
  if (hasRef) {
    refImgEl.src = jobRefUrl;
  } else {
    refImgEl.removeAttribute('src');
    refEmptyEl.textContent = '当前会话未缓存该任务提交的参考图';
  }

  // 严格限制最多 4 张代表性采样（对齐后端上限 4，绝不 slice(0, 8)）
  const samples = (clip.samples || []).slice(0, 4);
  if (state.inspectSampleIdx >= samples.length) state.inspectSampleIdx = 0;

  const activeSample = samples[state.inspectSampleIdx];
  $('inspectClipImg').hidden = !activeSample;
  $('inspectClipEmpty').hidden = Boolean(activeSample);
  if (activeSample) $('inspectClipImg').src = activeSample.image;

  $('samplesCountHint').textContent = samples.length ? `共 ${samples.length} 张` : '无采样图';
  const grid = $('inspectSamplesGrid');
  grid.replaceChildren();
  const origin = clip.start - clip.seek;
  if (samples.length) {
    samples.forEach((s, idx) => {
      const btn = el('button', {
        type: 'button',
        class: `sample-thumb-btn${idx === state.inspectSampleIdx ? ' active' : ''}`,
        onclick: () => {
          state.inspectSampleIdx = idx;
          // P0-B：样图跳转前核对播放器是否对齐当前片段，未对齐时严格重载视频源
          if (!isClipAligned(clip)) {
            openClip(clip, origin + Math.max(0, s.time), false);
            state.inspectSampleIdx = idx;
            renderInspectView();
            return;
          }
          video.pause();
          video.currentTime = Math.max(0, s.time);
          paintPlayback();
          renderInspectView();
        },
      }, null, grid);
      el('img', { src: s.image, alt: `采样 ${idx + 1}` }, null, btn);
      el('span', { class: `micro ${idx === state.inspectSampleIdx ? 'cyan' : 'muted'}` }, `采样 ${idx + 1}`, btn);
    });
  } else {
    el('div', { class: 'tick muted', style: { gridColumn: '1 / -1' } }, '本段未包含代表性采样裁图', grid);
  }

  // 外观相似度（明确标注仅供核对）
  $('inspectScoreVal').textContent = Number.isFinite(clip.score) ? clip.score.toFixed(3) : '--';

  // 触发与接力说明卡
  renderInspectRelayCard(clip, snap);

  // 底部固定操作按钮
  renderInspectActionButtons(clip, snap, rev);

  // 离散框采样时间尺
  renderInspectRuler();

  // 页面最底部同链相邻片段快捷切换条
  renderInspectBottomBar(clip, snap);
}

function renderInspectRelayCard(clip, snap) {
  const box = $('inspectRelayList');
  box.replaceChildren();
  const camMap = getJobCamMap(snap.id);
  const origin = clip.start - clip.seek;
  const alerts = clip.alerts || [];

  const jumpToClipEpoch = targetEpoch => {
    if (!isClipAligned(clip)) {
      openClip(clip, targetEpoch, false);
      return;
    }
    video.pause();
    video.currentTime = Math.max(0, targetEpoch - origin);
    paintPlayback();
  };

  if (!alerts.length) {
    if (clip.edge !== null && clip.edge !== undefined) {
      const isOcc = clip.edge_kind === 'occluded';
      const row = el('div', { class: 'relay-row' }, null, box);
      const left = el('div', { class: 'relay-row-left' }, null, row);
      el('button', {
        type: 'button',
        class: 'btn-link-sm mono tabular-nums',
        onclick: () => jumpToClipEpoch(clip.edge),
      }, fmtClock(clip.edge, true), left);
      el('span', { class: isOcc ? 'amber' : 'text-main' }, isOcc ? '◇ 遮挡推断 · 无出向邻接' : '● 触边 · 无出向邻接', left);
    } else {
      el('div', { class: 'tick muted' }, '本段未触发出向邻接查找', box);
    }
    return;
  }

  for (const alert of alerts) {
    const isOcc = alert.kind === 'occluded';
    const targets = alert.targets || [];
    const targetIds = alert.target_ids || [];

    const row = el('div', { class: 'relay-row' }, null, box);
    const left = el('div', { class: 'relay-row-left' }, null, row);
    el('button', {
      type: 'button',
      class: 'btn-link-sm mono tabular-nums',
      title: '点击跳至触发时刻',
      onclick: () => jumpToClipEpoch(alert.time),
    }, fmtClock(alert.time, true), left);

    const targetLabel = targets.length
      ? targets.map((name, i) => (targetIds[i] ? getCamCodeById(targetIds[i], camMap) : name)).join('、')
      : '';
    const desc = targets.length
      ? (isOcc ? `◇ 遮挡推断，触发 ${targetLabel} 查找` : `● 触边，触发 ${targetLabel} 查找`)
      : (isOcc ? '◇ 遮挡推断 · 无出向邻接' : '● 触边 · 无出向邻接');
    el('span', { class: isOcc ? 'amber' : 'text-main' }, desc, left);

    // P1-L：接力候选严格只从当前未排除且位于触发时刻之后的片段中匹配，绝不把已排除项复活为有效候选
    for (let i = 0; i < targetIds.length; i++) {
      const tid = targetIds[i];
      const tCode = getCamCodeById(tid, camMap);
      const activeMatches = snap.clips
        .filter(c => c.camera === tid && c.start >= alert.time - 0.02 && (snap.reviews?.[c.id] || 'pending') !== 'excluded')
        .sort((a, b) => a.start - b.start);
      const nextMatch = activeMatches[0] || null;
      const excludedMatches = snap.clips.filter(
        c => c.camera === tid && c.start >= alert.time - 0.02 && snap.reviews?.[c.id] === 'excluded'
      );

      const subRow = el('div', { class: 'relay-row' }, null, box);
      const subLeft = el('div', { class: 'relay-row-left' }, null, subRow);
      if (nextMatch) {
        const dt = Math.max(0, nextMatch.start - alert.time);
        el('span', { class: 'mono tick muted tabular-nums' }, fmtClock(nextMatch.start, true), subLeft);
        el('span', { class: 'tabular-nums' }, `${tCode} 出现有效候选，间隔 ${dt.toFixed(1)} 秒`, subLeft);
        el('button', {
          type: 'button',
          class: 'btn btn-sm btn-overlay cyan',
          onclick: () => openClip(nextMatch, nextMatch.start, false),
        }, `查看 ${tCode}`, subRow);
      } else if (excludedMatches.length) {
        el('span', { class: 'tick gray tabular-nums' }, `${tCode} · 后续候选均已排除（${excludedMatches.length} 段）`, subLeft);
      } else {
        const cov = (snap.coverage || []).find(item => item.camera === tid);
        const covText = !cov
          ? '未调度扫描'
          : ({
              scanned: '已扫描无匹配候选',
              outside_window: '位于本次查询时窗外',
              missing: '缺少录像文件',
              failed: '扫描失败',
              queued: '排队中',
              scanning: '扫描中',
            }[cov.state] || '无匹配候选');
        el('span', { class: 'tick muted' }, `${tCode} · ${covText}`, subLeft);
      }
    }
  }
}

function renderInspectActionButtons(clip, snap, rev) {
  const box = $('inspectActionBox');
  box.replaceChildren();
  const camMap = getJobCamMap(snap.id);
  const boundJobId = snap.id;
  const boundRev = snap.revision;
  const reviewDisabled = isReviewInFlight() || isPreviewMode() || !isClipAligned(clip);

  const findNextPending = () => {
    const idx = snap.clips.findIndex(c => c.id === clip.id);
    for (let offset = 1; offset <= snap.clips.length; offset++) {
      const cand = snap.clips[(idx + offset) % snap.clips.length];
      if (cand.id !== clip.id && (snap.reviews?.[cand.id] || 'pending') === 'pending') return cand;
    }
    return null;
  };

  if (rev === 'pending') {
    el('button', {
      type: 'button',
      class: 'btn btn-primary btn-block',
      disabled: reviewDisabled,
      onclick: () => submitReview(boundJobId, clip.id, 'confirmed', boundRev),
    }, '确认此段', box);

    const sub = el('div', { class: 'inspect-actions-sub' }, null, box);
    el('button', {
      type: 'button',
      class: 'btn btn-danger-outline',
      disabled: reviewDisabled,
      onclick: () => submitReview(boundJobId, clip.id, 'excluded', boundRev),
    }, '排除此段', sub);

    const nextPend = findNextPending();
    el('button', {
      type: 'button',
      class: 'btn btn-ghost cyan',
      disabled: !nextPend,
      onclick: () => { if (nextPend) openClip(nextPend, nextPend.start, false); },
    }, nextPend ? `下一待核对 (${getCamCodeById(nextPend.camera, camMap)})` : '无更多待核对', sub);
  } else {
    el('button', {
      type: 'button',
      class: rev === 'excluded' ? 'btn btn-primary btn-block' : 'btn btn-overlay btn-block',
      disabled: reviewDisabled,
      onclick: () => submitReview(boundJobId, clip.id, 'pending', boundRev),
    }, rev === 'excluded' ? '撤回排除（恢复待核对）' : '撤回确认（恢复待核对）', box);

    const nextPend = findNextPending();
    el('button', {
      type: 'button',
      class: 'btn btn-ghost cyan btn-block',
      disabled: !nextPend,
      onclick: () => { if (nextPend) openClip(nextPend, nextPend.start, false); },
    }, nextPend ? `下一待核对 (${getCamCodeById(nextPend.camera, camMap)})` : '无更多待核对', box);
  }
}

function renderInspectRuler() {
  const clip = getSelectedClip();
  const layer = $('sampleTicksLayer');
  const scaleEl = $('sampleRulerTicks');
  const emptyZone = $('sampleEmptyZone');
  layer.replaceChildren();
  scaleEl.replaceChildren();
  emptyZone.hidden = true;
  if (!clip) return;

  const boxes = clip.boxes || [];
  const camDur = getCamMediaDuration(state.cameras[clip.camera]);
  const videoDur = Number.isFinite(video.duration) && video.duration > 0 ? video.duration : null;
  const maxBoxT = boxes.length ? boxes[boxes.length - 1][0] : 0;
  const dur = videoDur || camDur || Math.max(1, maxBoxT + 1);
  const alertByBox = getAlertBoxIndexMap(clip);

  if (boxes.length) {
    const firstT = boxes[0][0];
    const lastT = boxes[boxes.length - 1][0];
    $('rulerSummary').textContent = `离散框采样时间尺（${fmtSec2(firstT)}–${fmtSec2(lastT)}s 共 ${boxes.length} 个采样点${lastT < dur - 0.1 ? `，${fmtSec2(lastT)}s 后留空` : ''}）`;

    boxes.forEach((b, idx) => {
      const pct = Math.min(100, Math.max(0, (b[0] / dur) * 100));
      const matchedAlert = alertByBox.get(idx);
      const tickCls = matchedAlert
        ? (matchedAlert.kind === 'occluded' ? 'sample-tick occluded-last' : 'sample-tick direct-alert')
        : 'sample-tick';
      const alertSuffix = matchedAlert
        ? (matchedAlert.kind === 'occluded' ? ' · ◇ 遮挡推断' : ' · ● 触边')
        : '';
      el('button', {
        type: 'button',
        class: tickCls,
        dataset: { idx },
        style: { left: `${pct.toFixed(3)}%` },
        title: `第 ${idx + 1} 点 · ${fmtSec2(b[0])}s${alertSuffix}`,
        onclick: ev => {
          ev.stopPropagation();
          video.pause();
          video.currentTime = b[0];
          paintPlayback();
        },
      }, null, layer);
    });

    if (lastT < dur - 0.15) {
      const emptyPct = Math.max(0, (1 - lastT / dur) * 100);
      emptyZone.style.width = `${emptyPct.toFixed(2)}%`;
      emptyZone.hidden = emptyPct < 6;
    }
  } else {
    $('rulerSummary').textContent = '离散框采样时间尺（本段无框采样点）';
  }

  const steps = 5;
  for (let i = 0; i <= steps; i++) {
    el('span', {}, fmtSec2((dur * i) / steps), scaleEl);
  }
}

$('sampleRulerTrack').addEventListener('click', e => {
  const dur = video.duration > 0 ? video.duration : 0;
  if (!dur) return;
  const rect = $('sampleRulerTrack').getBoundingClientRect();
  const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
  video.pause();
  video.currentTime = ratio * dur;
  paintPlayback();
});

function renderInspectBottomBar(clip, snap) {
  const bar = $('inspectBottomBar');
  bar.replaceChildren();
  // 按有效链顺序展示前后相邻片段（若当前已排除则在全量片段中找相邻）
  const isExcluded = snap.reviews?.[clip.id] === 'excluded';
  const chain = isExcluded
    ? [...snap.clips].sort((a, b) => a.start - b.start)
    : snap.clips.filter(c => (snap.reviews?.[c.id] || 'pending') !== 'excluded').sort((a, b) => a.start - b.start);

  const idx = chain.findIndex(c => c.id === clip.id);
  const prev = idx > 0 ? chain[idx - 1] : null;
  const next = idx >= 0 && idx < chain.length - 1 ? chain[idx + 1] : null;

  const makeAdjBtn = (item, isCur, emptyLabel) => {
    if (!item) {
      return el('button', { type: 'button', class: 'adj-clip-btn', disabled: true }, emptyLabel, bar);
    }
    const meta = parseClipCamMeta(item, snap.id);
    const btn = el('button', {
      type: 'button',
      class: `adj-clip-btn${isCur ? ' current' : ''}`,
      onclick: isCur ? null : () => openClip(item, item.start, false),
    }, null, bar);
    const left = el('span', { class: `tick ${isCur ? 'cyan' : 'text-main'}` }, null, btn);
    left.append(`${isCur ? '当前：' : ''}${meta.floor ? meta.floor + ' ' : ''}${meta.title} `);
    el('span', { class: `mono ${isCur ? 'cyan' : 'muted'}` }, meta.code, left);

    const right = el('span', { class: `mono tick tabular-nums ${isCur ? 'text-main' : 'muted'}` },
      fmtShortRange(item.start, item.end), btn);
    if (item.edge != null && item.edge_kind === 'occluded') {
      el('span', { class: 'amber' }, ' ◇', right);
    }
    return btn;
  };

  makeAdjBtn(prev, false, '已是首段候选');
  if (prev) {
    const gap = clip.start - prev.end;
    el('span', { class: 'adj-gap mono tabular-nums' }, gap >= 0 ? `→ 间隔 ${gap.toFixed(2)}s →` : `⇄ 重叠 ${Math.abs(gap).toFixed(2)}s`, bar);
  }
  makeAdjBtn(clip, true, '');
  if (next) {
    const gap = next.start - clip.end;
    el('span', { class: 'adj-gap mono tabular-nums' }, gap >= 0 ? `→ 间隔 ${gap.toFixed(2)}s →` : `⇄ 重叠 ${Math.abs(gap).toFixed(2)}s`, bar);
  }
  makeAdjBtn(next, false, '已是末段候选');
}

/* ========================================================================= */
/* 查找日志折叠抽屉                                                           */
/* ========================================================================= */
function setLogsExpanded(expanded) {
  $('logsToggleBtn').setAttribute('aria-expanded', String(expanded));
  $('logsDrawer').hidden = !expanded;
}

$('logsToggleBtn').addEventListener('click', () => {
  const cur = $('logsToggleBtn').getAttribute('aria-expanded') === 'true';
  setLogsExpanded(!cur);
});

function renderLogs() {
  const logs = state.snapshot?.logs || state.summaryState?.logs || [];
  const expanded = $('logsToggleBtn').getAttribute('aria-expanded') === 'true';
  $('logsToggleLabel').textContent = `查找日志 ${logs.length} 条（${expanded ? '点击收起' : '点击展开'}）`;
  const ol = $('logsList');
  ol.replaceChildren();
  if (!logs.length) {
    el('li', {}, '暂无运行日志', ol);
    return;
  }
  const sorted = [...logs].sort((a, b) => a.time - b.time);
  for (const entry of sorted) {
    el('li', {}, `[${fmtClock(entry.time, true)}] ${entry.text}`, ol);
  }
}

/* ========================================================================= */
/* 视图二：摄像头管理与自适应双层正交拓扑（V3 04，P0-E, P1-J, P1-K, P1-P）     */
/* ========================================================================= */
function isCamerasEditable() {
  return state.camerasLoadState === 'loaded' && !state.camerasSaving;
}

function switchPage(target) {
  if (target === state.page) return;
  if (state.page === 'cameras' && state.camerasSaving) {
    showToast('配置正在保存中，请稍候…');
    return;
  }
  if (state.page === 'cameras' && state.draftDirty) {
    $('leaveConfirmBackdrop').hidden = false;
    return;
  }
  applyPageSwitch(target);
}

function applyPageSwitch(target) {
  state.page = target;
  const isCam = target === 'cameras';
  $('workView').hidden = isCam;
  $('camerasView').hidden = !isCam;
  $('navWorkbench').toggleAttribute('aria-current', !isCam);
  if (!isCam) $('navWorkbench').setAttribute('aria-current', 'page');
  $('navCameras').toggleAttribute('aria-current', isCam);
  if (isCam) $('navCameras').setAttribute('aria-current', 'page');

  if (isCam) {
    if (state.camerasLoadState === 'loaded') {
      initCameraDraft();
    }
    renderCamerasPage();
  }
}

$('navWorkbench').addEventListener('click', () => switchPage('workbench'));
$('navCameras').addEventListener('click', () => switchPage('cameras'));

$('leaveStayBtn').addEventListener('click', () => { $('leaveConfirmBackdrop').hidden = true; });
$('leaveDiscardBtn').addEventListener('click', () => {
  $('leaveConfirmBackdrop').hidden = true;
  ++state.draftGen;
  state.draftDirty = false;
  applyPageSwitch('workbench');
});

function initCameraDraft() {
  ++state.draftGen;
  state.draft = structuredClone(state.cameras);
  state.draftDirty = false;
  state.cameraSourceModes = {};
  state.cameraSourceTouched = {};
  state.cameraTimeEdited = {};
  state.cameraTimeCleared = {};
  for (const [id, cam] of Object.entries(state.draft)) {
    state.cameraSourceModes[id] = isRtspCam(cam) ? 'rtsp' : 'file';
    state.cameraSourceTouched[id] = false;
    state.cameraTimeEdited[id] = false;
    state.cameraTimeCleared[id] = false;
  }
  const ids = Object.keys(state.draft);
  if (!state.selectedCameraId || !state.draft[state.selectedCameraId]) {
    state.selectedCameraId = ids[0] || null;
  }
  state.neighborSearch = '';
  $('neighborSearchInput').value = '';
  $('removeConfirmBox').hidden = true;
}

function markDraftDirty() {
  state.draftDirty = true;
  $('draftDirtyBadge').hidden = false;
  $('resetDraftBtn').hidden = false;
}

function updateSaveButtonState() {
  const loaded = state.camerasLoadState === 'loaded';
  const saving = state.camerasSaving;
  const uploading = state.pendingUploads > 0;

  $('saveCamerasBtn').disabled = !loaded || saving || uploading;
  if (!loaded) {
    $('saveCamerasBtn').textContent = state.camerasLoadState === 'loading' ? '加载中…' : '等待加载';
  } else if (saving) {
    $('saveCamerasBtn').textContent = '保存中…';
  } else if (uploading) {
    $('saveCamerasBtn').textContent = `上传中 (${state.pendingUploads})…`;
  } else {
    $('saveCamerasBtn').textContent = '保存配置';
  }

  $('addCameraBtn').disabled = !loaded || saving;
  $('resetDraftBtn').disabled = !loaded || saving;
}

function renderCamerasPage() {
  updateSaveButtonState();

  // P0-E：GET /api/cameras 成功加载前禁止表单编辑与保存，杜绝空表盲覆写
  if (state.camerasLoadState !== 'loaded') {
    const isErr = state.camerasLoadState === 'error';
    $('camerasSummaryTitle').textContent = isErr ? '摄像头管理　配置加载失败' : '摄像头管理　正在加载配置…';
    $('topologyTitle').textContent = '有向邻接拓扑图';
    $('draftDirtyBadge').hidden = true;
    $('resetDraftBtn').hidden = true;
    $('cameraEditorContent').hidden = true;
    $('cameraEditorEmpty').hidden = false;
    $('cameraEditorEmpty').textContent = isErr
      ? '摄像头配置加载失败，请重新加载后再编辑或保存'
      : '正在加载摄像头配置，加载完成前暂不可编辑或保存…';

    const stage = $('topologyStage');
    stage.replaceChildren();
    const box = el('div', { class: 'empty-box', style: { flexDirection: 'column', gap: '10px' } }, null, stage);
    el('span', {}, isErr ? '未能获取服务端摄像头配置，为防止空表覆盖已锁定保存' : '正在加载服务端摄像头配置…', box);
    if (isErr) {
      el('button', {
        type: 'button',
        class: 'btn btn-sm btn-overlay',
        onclick: () => loadCameras({ reinitDraft: true, showLoadedToast: true }),
      }, '重新加载配置', box);
    }
    return;
  }

  const entries = Object.entries(state.draft);
  const edgeCount = entries.reduce((sum, [id, cam]) => {
    const valid = new Set((cam.neighbors || []).filter(nb => nb !== id && state.draft[nb]));
    return sum + valid.size;
  }, 0);

  const floorSet = new Set(entries.map(([, c]) => detectFloor(c)).filter(Boolean));
  const floorDesc = floorSet.size ? `${floorSet.size} 层` : '单层视图';
  $('camerasSummaryTitle').textContent = `摄像头管理　${entries.length} 路 · ${floorDesc} · ${edgeCount} 条有向邻接`;
  $('topologyTitle').textContent = floorSet.size >= 2 ? `${floorSet.size} 层有向拓扑图` : '有向邻接拓扑图';
  $('draftDirtyBadge').hidden = !state.draftDirty;
  $('resetDraftBtn').hidden = !state.draftDirty;
  $('cameraEditorEmpty').textContent = '点击左侧拓扑中的机位进行编辑，或点击「添加摄像头」';

  renderTopologySVG();
  renderCameraEditor();
}

/* --- 通用自适应多层拓扑布局与正交 SVG 路由引擎（绝不硬编码特定场景） --- */
function computeAdaptiveTopologyLayout(camMap) {
  const ids = Object.keys(camMap);
  if (!ids.length) return { floors: [], pos: {}, svgW: 928, svgH: 320, edges: [] };

  // 1. 按楼层分组（优先 cam.floor，其次自动识别楼层前缀；若都无则合并为单层）
  const floorBuckets = new Map();
  const anyFloor = ids.some(id => Boolean(detectFloor(camMap[id])));
  for (const id of ids) {
    const f = anyFloor ? (detectFloor(camMap[id]) || '未分组') : '全部机位';
    if (!floorBuckets.has(f)) floorBuckets.set(f, []);
    floorBuckets.get(f).push(id);
  }

  const sortedFloorNames = [...floorBuckets.keys()].sort((a, b) => {
    if (a === '未分组') return 1;
    if (b === '未分组') return -1;
    const ka = floorSortKey(a);
    const kb = floorSortKey(b);
    return ka[0] !== kb[0] ? ka[0] - kb[0] : ka[1].localeCompare(kb[1]);
  });

  const floorOf = {};
  for (const fname of sortedFloorNames) {
    for (const id of floorBuckets.get(fname)) floorOf[id] = fname;
  }

  // 收集全部有效有向边
  const edges = [];
  for (const id of ids) {
    const seen = new Set();
    for (const nb of camMap[id].neighbors || []) {
      if (nb !== id && camMap[nb] && !seen.has(nb)) {
        seen.add(nb);
        edges.push({ from: id, to: nb });
      }
    }
  }

  // 2. 为每层决定列数与节点网格排布，智能对齐跨层边两端到同列
  const maxPerFloor = Math.max(...sortedFloorNames.map(f => floorBuckets.get(f).length));
  const cols = maxPerFloor <= 2 ? Math.max(1, maxPerFloor) : (maxPerFloor <= 9 ? 3 : 4);
  const colOrderForCross = cols === 3 ? [0, 2, 1] : Array.from({ length: cols }, (_, i) => i);

  // 统计相邻层之间的跨层连接对
  const preferredCol = {};
  const boundaryBottom = new Set(); // 放在该层末行（靠近下方走廊）
  const boundaryTop = new Set();    // 放在该层首行（靠近上方走廊）

  for (let fi = 0; fi < sortedFloorNames.length - 1; fi++) {
    const upperF = sortedFloorNames[fi];
    const lowerF = sortedFloorNames[fi + 1];
    const pairs = [];
    const seenPair = new Set();
    for (const e of edges) {
      let u = null, l = null;
      if (floorOf[e.from] === upperF && floorOf[e.to] === lowerF) { u = e.from; l = e.to; }
      else if (floorOf[e.from] === lowerF && floorOf[e.to] === upperF) { u = e.to; l = e.from; }
      if (u && l) {
        const pk = `${u}|${l}`;
        if (!seenPair.has(pk)) {
          seenPair.add(pk);
          const bi = edges.some(x => x.from === l && x.to === u) && edges.some(x => x.from === u && x.to === l);
          pairs.push({ u, l, bi });
        }
      }
    }
    // 双向跨层（如直梯）放最左，单向跨层（如扶梯）放最右，视觉清晰对称且不交叉
    pairs.sort((a, b) => (b.bi ? 1 : 0) - (a.bi ? 1 : 0));
    pairs.forEach((p, i) => {
      const c = colOrderForCross[i % colOrderForCross.length];
      if (preferredCol[p.u] === undefined) preferredCol[p.u] = c;
      if (preferredCol[p.l] === undefined) preferredCol[p.l] = c;
      boundaryBottom.add(p.u);
      boundaryTop.add(p.l);
    });
  }

  // 计算每层的行/列网格位置
  const cardW = 240;
  const cardH = 74;
  const colGap = 70;
  const rowGap = 56;
  const padX = 34;
  const floorHeaderH = 44;
  const floorPadBot = 24;
  const corridorH = 120;

  const svgW = Math.max(928, padX * 2 + cols * cardW + (cols - 1) * colGap);
  const pos = {};
  const floors = [];
  let cursorY = 12;

  for (let fi = 0; fi < sortedFloorNames.length; fi++) {
    const fname = sortedFloorNames[fi];
    const floorIds = floorBuckets.get(fname);
    const rows = Math.max(1, Math.ceil(floorIds.length / cols));
    const grid = Array.from({ length: rows }, () => Array(cols).fill(null));
    const placed = new Set();

    // 先放置需要贴走廊对齐的跨层端点
    for (const id of floorIds) {
      if (preferredCol[id] === undefined) continue;
      const targetRow = boundaryTop.has(id) ? 0 : (boundaryBottom.has(id) ? rows - 1 : 0);
      const targetCol = preferredCol[id];
      if (grid[targetRow][targetCol] === null) {
        grid[targetRow][targetCol] = id;
        placed.add(id);
      }
    }

    // 按层内邻接顺序（入度小者优先，BFS/蛇形）填入其余空位
    const unplaced = floorIds.filter(id => !placed.has(id));
    const inDeg = {};
    for (const id of floorIds) inDeg[id] = 0;
    for (const e of edges) {
      if (floorOf[e.from] === fname && floorOf[e.to] === fname) inDeg[e.to]++;
    }

    // 若上层已有锚点在首行（如 2F 的 M07 在 col 2），沿着它的出向边紧邻排布
    const ordered = [];
    const seenOrd = new Set(placed);
    const pushChain = startId => {
      const q = [startId];
      while (q.length) {
        const cur = q.shift();
        for (const nb of camMap[cur]?.neighbors || []) {
          if (floorOf[nb] === fname && !seenOrd.has(nb)) {
            seenOrd.add(nb);
            ordered.push(nb);
            q.push(nb);
          }
        }
      }
    };

    // 先处理从首行已放锚点出发的链（按层内出度决定首行流动方向）
    const topAnchored = grid[0].filter(Boolean);
    const rightAnchor = grid[0][cols - 1];
    const leftAnchor = grid[0][0];
    const intraOut = id => (camMap[id]?.neighbors || []).filter(nb => floorOf[nb] === fname && nb !== id).length;
    const topRightAnchored = Boolean(rightAnchor && (!leftAnchor || intraOut(rightAnchor) > intraOut(leftAnchor)));
    for (const anchor of [...topAnchored].reverse()) pushChain(anchor);

    const roots = unplaced.filter(id => !seenOrd.has(id)).sort((a, b) => inDeg[a] - inDeg[b]);
    for (const r of roots) {
      if (seenOrd.has(r)) continue;
      seenOrd.add(r);
      ordered.push(r);
      pushChain(r);
    }
    for (const id of unplaced) {
      if (!seenOrd.has(id)) { seenOrd.add(id); ordered.push(id); }
    }

    // 蛇形顺序填格（若首行右侧有跨层到达锚点如 M07，则首行从右向左流、次行从左向右流）
    const slotCoords = [];
    for (let r = 0; r < rows; r++) {
      const rightToLeft = topRightAnchored ? (r % 2 === 0) : (r % 2 === 1 && rows > 1);
      for (let step = 0; step < cols; step++) {
        const c = rightToLeft ? (cols - 1 - step) : step;
        if (grid[r][c] === null) slotCoords.push([r, c]);
      }
    }
    ordered.forEach((id, i) => {
      if (slotCoords[i]) {
        const [r, c] = slotCoords[i];
        grid[r][c] = id;
      }
    });

    const floorH = floorHeaderH + rows * cardH + (rows - 1) * rowGap + floorPadBot;
    const totalRowW = cols * cardW + (cols - 1) * colGap;
    const baseX = Math.round((svgW - totalRowW) / 2);

    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const id = grid[r][c];
        if (!id) continue;
        const x = baseX + c * (cardW + colGap);
        const y = cursorY + floorHeaderH + r * (cardH + rowGap);
        pos[id] = {
          id, floor: fname, floorIdx: fi, row: r, col: c,
          x, y, w: cardW, h: cardH,
          cx: x + cardW / 2, cy: y + cardH / 2,
          baseX, totalRowW,
        };
      }
    }

    floors.push({
      name: fname,
      floorIdx: fi,
      x: 12,
      y: cursorY,
      w: svgW - 24,
      h: floorH,
      rows,
    });
    cursorY += floorH + (fi < sortedFloorNames.length - 1 ? corridorH : 12);
  }

  return { floors, pos, svgW, svgH: cursorY, edges, corridorH };
}

function renderTopologySVG() {
  const stage = $('topologyStage');
  stage.replaceChildren();
  const camMap = state.draft;
  const ids = Object.keys(camMap);
  if (!ids.length) {
    el('div', { class: 'empty-box' }, '暂无摄像头配置，请点击右上角「添加摄像头」', stage);
    return;
  }

  const layout = computeAdaptiveTopologyLayout(camMap);
  const selId = state.selectedCameraId;
  const outSet = new Set(selId && camMap[selId] ? (camMap[selId].neighbors || []).filter(k => camMap[k] && k !== selId) : []);
  const inSet = new Set();
  if (selId) {
    for (const [k, c] of Object.entries(camMap)) {
      if (k !== selId && (c.neighbors || []).includes(selId)) inSet.add(k);
    }
  }

  // 更新图例说明
  const legend = $('topologyLegend');
  legend.replaceChildren();
  const selCode = selId ? getCamCodeById(selId, camMap) : '';
  const outLabel = selCode && outSet.size ? `（${selCode}→${[...outSet].map(k => getCamCodeById(k, camMap)).join('/')}）` : '';
  const inLabel = selCode && inSet.size ? `（${[...inSet].map(k => getCamCodeById(k, camMap)).join('/')}→${selCode}）` : '';
  const l1 = el('span', { class: 'legend-item' }, null, legend);
  el('span', { class: 'line-swatch cyan' }, null, l1);
  l1.append(` 当前选中出向${outLabel}`);
  const l2 = el('span', { class: 'legend-item' }, null, legend);
  el('span', { class: 'line-swatch light' }, null, l2);
  l2.append(` 入向${inLabel}`);
  const l3 = el('span', { class: 'legend-item' }, null, legend);
  el('span', { class: 'line-swatch dim' }, null, l3);
  l3.append(' 其余邻接');

  const svg = svgEl('svg', {
    class: 'topology-svg',
    viewBox: `0 0 ${layout.svgW} ${layout.svgH}`,
    role: 'img',
    'aria-label': '摄像头有向邻接拓扑图',
  }, stage);

  const defs = svgEl('defs', {}, svg);
  const addMarker = (id, fill, size = 6) => {
    const m = svgEl('marker', {
      id, viewBox: '0 0 10 10', refX: 8, refY: 5,
      markerWidth: size, markerHeight: size, orient: 'auto-start-reverse',
    }, defs);
    svgEl('path', { d: 'M 0 1.5 L 9 5 L 0 8.5 z', fill }, m);
  };
  addMarker('v3-arrow-dim', '#4B6680', 6);
  addMarker('v3-arrow-in', '#A9BED1', 7);
  addMarker('v3-arrow-cyan', '#4DD9F5', 7);

  // 1. 绘制楼层容器与跨层连线走廊
  for (let i = 0; i < layout.floors.length; i++) {
    const fl = layout.floors[i];
    svgEl('rect', {
      x: fl.x, y: fl.y, width: fl.w, height: fl.h, rx: 8,
      fill: '#101E2C', stroke: '#30465B', 'stroke-width': 1,
    }, svg);
    const titleT = svgEl('text', {
      x: fl.x + 16, y: fl.y + 24, fill: '#A9BED1', 'font-size': 13, 'font-weight': 600,
    }, svg);
    titleT.textContent = fl.name;

    if (i < layout.floors.length - 1) {
      const corY = fl.y + fl.h + 12;
      const corH = layout.corridorH - 24;
      svgEl('rect', {
        x: fl.x, y: corY, width: fl.w, height: corH, rx: 8,
        fill: '#09121D', stroke: '#30465B', 'stroke-width': 1, 'stroke-dasharray': '4 4',
      }, svg);
      const ct = svgEl('text', {
        x: layout.svgW / 2, y: corY + 20, 'text-anchor': 'middle', fill: '#4B6680', 'font-size': 12,
      }, svg);
      ct.textContent = `跨层连线走廊（${fl.name} ↔ ${layout.floors[i + 1].name}）`;
    }
  }

  // 2. 去重处理双向边，先画弱化边，再画入向边，最后画青色选中出向边（保证高亮永远在最上层）
  const edgeSet = new Set(layout.edges.map(e => `${e.from}|${e.to}`));
  const handledPair = new Set();
  const renderedEdges = [];

  for (const e of layout.edges) {
    const revKey = `${e.to}|${e.from}`;
    const pairKey = [e.from, e.to].sort().join('||');
    const isBi = edgeSet.has(revKey);
    if (isBi) {
      if (handledPair.has(pairKey)) continue;
      handledPair.add(pairKey);
    }
    let priority = 0;
    let role = 'dim';
    if (e.from === selId || (isBi && e.to === selId)) { priority = 2; role = 'cyan'; }
    else if (e.to === selId) { priority = 1; role = 'in'; }
    renderedEdges.push({ from: e.from, to: e.to, isBi, priority, role });
  }
  renderedEdges.sort((a, b) => a.priority - b.priority);

  let gutterLane = 0;
  let crossLane = 0;

  for (const e of renderedEdges) {
    const a = layout.pos[e.from];
    const b = layout.pos[e.to];
    if (!a || !b) continue;

    const stroke = e.role === 'cyan' ? '#4DD9F5' : (e.role === 'in' ? '#A9BED1' : '#4B6680');
    const strokeW = e.role === 'cyan' ? 2.4 : (e.role === 'in' ? 1.9 : 1.5);
    const marker = e.role === 'cyan' ? 'url(#v3-arrow-cyan)' : (e.role === 'in' ? 'url(#v3-arrow-in)' : 'url(#v3-arrow-dim)');

    let d = '';
    let pillPos = null;

    if (a.floorIdx === b.floorIdx) {
      // 同层正交路由
      if (a.row === b.row && Math.abs(a.col - b.col) === 1) {
        const right = b.col > a.col;
        const x1 = right ? a.x + a.w : a.x;
        const x2 = right ? b.x : b.x + b.w;
        d = `M ${x1} ${a.cy} L ${x2} ${b.cy}`;
      } else if (a.col === b.col && Math.abs(a.row - b.row) === 1) {
        if (b.row > a.row) {
          d = `M ${a.cx} ${a.y + a.h} L ${b.cx} ${b.y}`;
        } else {
          // 向上回连：走左侧或右侧外走廊，避免与下行线重叠
          const useLeft = a.col === 0;
          const gx = useLeft ? 20 : layout.svgW - 20;
          const x1 = useLeft ? a.x : a.x + a.w;
          const x2 = useLeft ? b.x : b.x + b.w;
          d = `M ${x1} ${a.cy} L ${gx} ${a.cy} L ${gx} ${b.cy} L ${x2} ${b.cy}`;
        }
      } else if (a.row !== b.row) {
        // 不同行不同列：经由行间专用水平通道绕开卡片
        const down = b.row > a.row;
        const offset = (gutterLane++ % 3 - 1) * 8;
        const midY = down
          ? a.y + a.h + 26 + offset
          : b.y + b.h + 26 + offset;
        const startX = a.cx + (b.col < a.col ? -36 : 36);
        const y1 = down ? a.y + a.h : a.y;
        const y2 = down ? b.y : b.y + b.h;
        d = `M ${startX} ${y1} L ${startX} ${midY} L ${b.cx} ${midY} L ${b.cx} ${y2}`;
      } else {
        // 同行跨列：走卡片上方或下方绕行
        const offset = (gutterLane++ % 2) * 8;
        const midY = a.y + a.h + 18 + offset;
        d = `M ${a.cx} ${a.y + a.h} L ${a.cx} ${midY} L ${b.cx} ${midY} L ${b.cx} ${b.y + b.h}`;
      }
    } else {
      // 跨层正交路由
      const upper = a.floorIdx < b.floorIdx ? a : b;
      const lower = a.floorIdx < b.floorIdx ? b : a;
      const aIsUpper = a.floorIdx < b.floorIdx;
      const y1 = aIsUpper ? a.y + a.h : a.y;
      const y2 = aIsUpper ? b.y : b.y + b.h;
      const corMidY = layout.floors[upper.floorIdx].y + layout.floors[upper.floorIdx].h + layout.corridorH / 2;

      if (Math.abs(a.cx - b.cx) <= 2) {
        d = `M ${a.cx} ${y1} L ${b.cx} ${y2}`;
        pillPos = {
          x: a.cx < layout.svgW / 2 ? a.cx + 102 : a.cx - 94,
          y: corMidY + 4,
        };
      } else {
        const laneY = corMidY + ((crossLane++ % 3) - 1) * 18;
        d = `M ${a.cx} ${y1} L ${a.cx} ${laneY} L ${b.cx} ${laneY} L ${b.cx} ${y2}`;
        pillPos = { x: (a.cx + b.cx) / 2, y: laneY - 12 };
      }
    }

    svgEl('path', {
      d,
      fill: 'none',
      stroke,
      'stroke-width': strokeW,
      'marker-end': marker,
      'marker-start': e.isBi ? marker : null,
    }, svg);

    if (pillPos) {
      const cA = getCamCodeById(e.from, camMap);
      const cB = getCamCodeById(e.to, camMap);
      const txt = e.isBi ? `跨层 ${cA}↔${cB}（双向）` : `跨层 ${cA}→${cB}`;
      const pillW = Math.max(118, txt.length * 10 + 18);
      svgEl('rect', {
        x: pillPos.x - pillW / 2, y: pillPos.y - 13, width: pillW, height: 24, rx: 4,
        fill: '#182A3B', stroke: e.role === 'cyan' ? '#4DD9F5' : '#30465B', 'stroke-width': 1,
      }, svg);
      const tNode = svgEl('text', {
        x: pillPos.x, y: pillPos.y + 3, 'text-anchor': 'middle',
        fill: e.role === 'cyan' ? '#4DD9F5' : '#A9BED1', 'font-size': 11, 'font-weight': e.role === 'cyan' ? 600 : 400,
      }, svg);
      tNode.textContent = txt;
    }
  }

  // 3. 绘制唯一机位节点卡片
  ids.forEach((id, idx) => {
    const p = layout.pos[id];
    const cam = camMap[id];
    if (!p || !cam) return;
    const meta = parseCamLabel(cam, idx);
    const isSel = id === selId;
    const isOut = outSet.has(id);
    const isIn = inSet.has(id);
    const hasOut = (cam.neighbors || []).some(k => k !== id && camMap[k]);

    const g = svgEl('g', {
      class: `topo-node${isSel ? ' selected' : ''}${isOut ? ' out-target' : ''}${isIn ? ' in-source' : ''}`,
      tabindex: '0',
      role: 'button',
      'aria-label': `选择机位 ${cam.name || meta.code}`,
    }, svg);
    g.addEventListener('click', () => {
      if (!isCamerasEditable()) return;
      state.selectedCameraId = id;
      $('removeConfirmBox').hidden = true;
      renderCamerasPage();
    });
    g.addEventListener('keydown', ev => {
      if (ev.key === 'Enter' || ev.key === ' ') {
        ev.preventDefault();
        if (!isCamerasEditable()) return;
        state.selectedCameraId = id;
        $('removeConfirmBox').hidden = true;
        renderCamerasPage();
      }
    });

    svgEl('rect', {
      class: 'topo-card-rect',
      x: p.x, y: p.y, width: p.w, height: p.h, rx: 8,
      fill: '#182A3B',
      stroke: isSel ? '#4DD9F5' : (isOut ? '#4DD9F5' : (isIn ? '#A9BED1' : '#30465B')),
      'stroke-width': isSel ? 2.5 : (isOut || isIn ? 1.3 : 1),
    }, g);

    const t1 = svgEl('text', {
      x: p.x + 14, y: p.y + 28,
      fill: isSel ? '#4DD9F5' : '#F1F6FC',
      'font-size': 14, 'font-weight': 600,
    }, g);
    const shortTitle = meta.title.length > 10 ? meta.title.slice(0, 10) + '…' : meta.title;
    t1.textContent = `${meta.code} ${shortTitle}`;

    const mode = state.cameraSourceModes[id] || (isRtspCam(cam) ? 'rtsp' : 'file');
    const srcTag = mode === 'rtsp' ? 'RTSP' : (cam.media ? 'MP4' : '未绑源');
    const subParts = [srcTag, fmtClock(camStartEpoch(cam))];
    if (isSel) subParts.push('已选中');
    else if (!hasOut) subParts.push('无出向');

    const t2 = svgEl('text', {
      x: p.x + 14, y: p.y + 54,
      fill: isSel ? '#F1F6FC' : (hasOut ? '#A9BED1' : '#93A6BA'),
      'font-size': 12,
      'font-family': 'SF Mono, JetBrains Mono, ui-monospace, monospace',
    }, g);
    t2.textContent = subParts.join(' · ');
  });
}

/* --- 右侧单机位编辑抽屉 --- */
function setEditorControlsDisabled(disabled) {
  const controlIds = [
    'camNameInput', 'camFloorInput', 'camRecordedInput',
    'srcModeFileBtn', 'srcModeRtspBtn', 'camUploadBtn', 'camClearFileBtn',
    'camStreamInput', 'camDurationInput', 'neighborSearchInput',
    'removeCameraBtn', 'removeConfirmBtn', 'removeCancelBtn',
  ];
  for (const cid of controlIds) {
    const node = $(cid);
    if (node) node.disabled = disabled;
  }
}

function renderCameraEditor() {
  const id = state.selectedCameraId;
  const cam = id ? state.draft[id] : null;
  $('cameraEditorEmpty').hidden = Boolean(cam);
  $('cameraEditorContent').hidden = !cam;
  if (!cam) return;

  const locked = !isCamerasEditable();
  const idx = Object.keys(state.draft).indexOf(id);
  const meta = parseCamLabel(cam, Math.max(0, idx));

  const titleEl = $('editorTitle');
  titleEl.replaceChildren();
  el('span', { class: 'mono cyan' }, meta.code, titleEl);
  titleEl.append(` ${meta.title}`);

  // 优先核对服务端 source_kind（防止文件缺失仍误标已绑定）及旧双源冲突
  const mode = state.cameraSourceModes[id] || (isRtspCam(cam) ? 'rtsp' : 'file');
  const savedCam = state.cameras[id];
  const savedSameMedia = Boolean(cam.media && savedCam?.media === cam.media);
  const serverMissingFile = Boolean(savedSameMedia && savedCam?.source_kind === 'missing');
  const hasLegacyDual = Boolean((cam.media || '').trim() && (cam.stream || '').trim() && !state.cameraSourceTouched[id]);

  let srcKind;
  if (hasLegacyDual) {
    srcKind = 'missing';
  } else if (mode === 'rtsp') {
    srcKind = (cam.stream || '').trim() ? 'rtsp' : 'missing';
  } else {
    srcKind = cam.media && !serverMissingFile ? 'file' : 'missing';
  }

  const srcBadge = $('editorSourceBadge');
  srcBadge.className = `source-pill ${srcKind}`;
  srcBadge.textContent = hasLegacyDual
    ? '来源冲突（需二选一）'
    : (serverMissingFile
        ? '录像文件缺失'
        : ({ file: 'MP4 本地录像', rtsp: 'RTSP 实时流', missing: '未配置来源' }[srcKind]));

  const dur = getCamMediaDuration(cam);
  const durBadge = $('editorDurBadge');
  if (srcKind === 'file' && dur !== null) {
    durBadge.textContent = `实测 ${dur.toFixed(1)}s`;
    durBadge.hidden = false;
  } else {
    durBadge.hidden = true;
  }

  // 入向 / 出向摘要
  const incoming = Object.entries(state.draft)
    .filter(([k, c]) => k !== id && (c.neighbors || []).includes(id))
    .map(([k]) => getCamCodeById(k, state.draft));
  const outgoing = (cam.neighbors || [])
    .filter(k => k !== id && state.draft[k])
    .map(k => getCamCodeById(k, state.draft));

  $('editorInBadge').textContent = `入向：${incoming.length ? incoming.join('、') : '无'}`;
  $('editorOutBadge').textContent = `出向：${outgoing.length ? outgoing.join('、') : '无'}`;

  // 表单字段赋值（保留 offset 与 recorded_at 精确语义，清空态保持空值）
  $('camNameInput').value = cam.name || '';
  $('camFloorInput').value = cam.floor || '';
  $('camRecordedInput').value = camToLocalInputValue(cam, Boolean(state.cameraTimeCleared[id]));

  // 来源互斥面板
  const isFileMode = mode === 'file';
  $('srcModeFileBtn').classList.toggle('active', isFileMode);
  $('srcModeRtspBtn').classList.toggle('active', !isFileMode);
  $('fileSourceBox').hidden = !isFileMode;
  $('rtspSourceBox').hidden = isFileMode;

  if (cam.media) {
    if (serverMissingFile) {
      $('camFileStatus').textContent = '录像文件缺失（请重新上传 MP4）';
      $('camFileSub').textContent = `原媒体标识 ${cam.media.slice(0, 8)}… 在服务端不存在`;
    } else {
      $('camFileStatus').textContent = dur !== null
        ? `已绑定 MP4 · 实测 ${dur.toFixed(1)}s`
        : '已绑定 MP4 · 时长未知';
      $('camFileSub').textContent = savedSameMedia ? `媒体标识 ${cam.media.slice(0, 8)}…` : '已上传待保存绑定';
    }
    $('camUploadBtn').textContent = '更换 MP4';
    $('camClearFileBtn').hidden = false;
  } else {
    $('camFileStatus').textContent = '尚未上传 MP4 录像';
    $('camFileSub').textContent = '单份 MP4 文件，上传后点击右上角保存生效';
    $('camUploadBtn').textContent = '上传 MP4';
    $('camClearFileBtn').hidden = true;
  }

  $('camStreamInput').value = cam.stream || '';
  $('camDurationInput').value = Number.isFinite(cam.duration) ? String(cam.duration) : '20';

  setEditorControlsDisabled(locked);
  // 出向邻接多选（按楼层分组 + 搜索筛选 + 屏蔽自身）
  renderNeighborCheckboxes(id, cam, locked);
}

function renderNeighborCheckboxes(selfId, selfCam, locked = !isCamerasEditable()) {
  const list = $('neighborCheckList');
  list.replaceChildren();
  const q = state.neighborSearch.trim().toLowerCase();
  const selectedNbs = new Set((selfCam.neighbors || []).filter(k => k !== selfId && state.draft[k]));
  $('camNeighborsCount').textContent = `已选 ${selectedNbs.size} 路`;

  const others = Object.entries(state.draft).filter(([k]) => k !== selfId);
  if (!others.length) {
    el('div', { class: 'tick muted', style: { padding: '8px' } }, '请先添加其他机位', list);
    return;
  }

  const groups = new Map();
  for (const [k, c] of others) {
    const idx = Object.keys(state.draft).indexOf(k);
    const meta = parseCamLabel(c, idx);
    const hay = `${meta.floor} ${meta.code} ${c.name}`.toLowerCase();
    if (q && !hay.includes(q)) continue;
    const gName = meta.floor || '全部机位';
    if (!groups.has(gName)) groups.set(gName, []);
    groups.get(gName).push({ id: k, cam: c, meta, checked: selectedNbs.has(k) });
  }

  const sortedG = [...groups.keys()].sort((a, b) => {
    const ka = floorSortKey(a);
    const kb = floorSortKey(b);
    return ka[0] !== kb[0] ? ka[0] - kb[0] : ka[1].localeCompare(kb[1]);
  });

  if (!sortedG.length) {
    el('div', { class: 'tick muted', style: { padding: '8px' } }, '无匹配机位', list);
    return;
  }

  for (const gName of sortedG) {
    el('div', { class: 'nb-group-title' }, gName, list);
    const items = groups.get(gName).sort((a, b) => (b.checked ? 1 : 0) - (a.checked ? 1 : 0));
    for (const item of items) {
      const lbl = el('label', { class: `nb-item${item.checked ? ' checked' : ''}` }, null, list);
      const cb = el('input', {
        type: 'checkbox',
        checked: item.checked,
        disabled: locked,
        onchange: () => {
          if (!isCamerasEditable()) return;
          const cur = new Set((selfCam.neighbors || []).filter(k => k !== selfId && state.draft[k]));
          if (cb.checked) cur.add(item.id);
          else cur.delete(item.id);
          selfCam.neighbors = [...cur];
          markDraftDirty();
          renderCamerasPage();
        },
      }, null, lbl);
      el('span', { class: 'tabular-nums' }, `${item.meta.floor ? item.meta.floor + ' · ' : ''}${item.meta.code} ${item.meta.title}`, lbl);
    }
  }
}

// 绑定编辑表单事件（保存期间及加载完成前一律锁定）
$('camNameInput').addEventListener('input', e => {
  if (!isCamerasEditable()) return;
  const id = state.selectedCameraId;
  const cam = state.draft[id];
  if (!cam) return;
  cam.name = e.target.value;
  markDraftDirty();
  const idx = Object.keys(state.draft).indexOf(id);
  const meta = parseCamLabel(cam, Math.max(0, idx));
  const titleEl = $('editorTitle');
  titleEl.replaceChildren();
  el('span', { class: 'mono cyan' }, meta.code, titleEl);
  titleEl.append(` ${meta.title}`);
  renderTopologySVG();
});

$('camFloorInput').addEventListener('input', e => {
  if (!isCamerasEditable()) return;
  const cam = state.draft[state.selectedCameraId];
  if (!cam) return;
  const v = e.target.value.trim();
  if (v) cam.floor = v;
  else delete cam.floor;
  markDraftDirty();
  renderTopologySVG();
});

$('camRecordedInput').addEventListener('input', e => {
  if (!isCamerasEditable()) return;
  const id = state.selectedCameraId;
  const cam = state.draft[id];
  if (!cam) return;
  state.cameraTimeEdited[id] = true;
  if (!e.target.value) {
    state.cameraTimeCleared[id] = true;
    delete cam.recorded_at;
    delete cam.offset;
    markDraftDirty();
    renderTopologySVG();
    return;
  }
  const parsed = parseLocalInputValue(e.target.value);
  if (Number.isFinite(parsed)) {
    state.cameraTimeCleared[id] = false;
    cam.recorded_at = parsed;
    delete cam.offset;
    markDraftDirty();
    renderTopologySVG();
  }
});

// 来源互斥切换（彻底防止同时存在 media 与 stream，并使在途上传失效）
$('srcModeFileBtn').addEventListener('click', () => {
  if (!isCamerasEditable()) return;
  const id = state.selectedCameraId;
  const cam = state.draft[id];
  if (!cam) return;
  state.cameraSourceModes[id] = 'file';
  state.cameraSourceTouched[id] = true;
  if (cam.stream) {
    delete cam.stream;
    markDraftDirty();
    showToast('已切换为本地 MP4 来源，RTSP 地址已清空');
  }
  renderCamerasPage();
});

$('srcModeRtspBtn').addEventListener('click', () => {
  if (!isCamerasEditable()) return;
  const id = state.selectedCameraId;
  const cam = state.draft[id];
  if (!cam) return;
  // P1-J：切至 RTSP 立即使该机位任何在途 MP4 上传失效
  state.uploadSeq[id] = (state.uploadSeq[id] || 0) + 1;
  state.cameraSourceModes[id] = 'rtsp';
  state.cameraSourceTouched[id] = true;
  if (cam.media) {
    delete cam.media;
    cam.media_duration_s = null;
    markDraftDirty();
    showToast('已切换为 RTSP 来源，本地 MP4 绑定已清空');
  }
  renderCamerasPage();
});

$('camUploadBtn').addEventListener('click', () => {
  if (!isCamerasEditable()) return;
  $('camFileInput').click();
});

$('camFileInput').addEventListener('change', async e => {
  const file = e.target.files?.[0];
  e.target.value = '';
  if (!isCamerasEditable()) return;
  const camId = state.selectedCameraId;
  if (!file || !camId || !state.draft[camId]) return;

  // P1-J：上传绑定草稿代次 draftGen、机位序号 uploadSeq 与来源类型 'file'
  const myDraftGen = state.draftGen;
  const seq = (state.uploadSeq[camId] || 0) + 1;
  state.uploadSeq[camId] = seq;
  state.pendingUploads++;
  updateSaveButtonState();
  clearError();

  try {
    const res = await api('/api/upload', file);
    // 若期间放弃草稿、切至 RTSP、清除文件、移除机位、开始保存或发起新上传，一律丢弃旧响应
    if (
      myDraftGen !== state.draftGen
      || state.uploadSeq[camId] !== seq
      || !state.draft[camId]
      || state.cameraSourceModes[camId] !== 'file'
      || state.camerasSaving
    ) {
      return;
    }
    const durVal = Number.isFinite(res.media_duration_s) && res.media_duration_s > 0
      ? res.media_duration_s
      : null;
    state.draft[camId].media = res.media;
    state.draft[camId].media_duration_s = durVal;
    delete state.draft[camId].stream;
    state.cameraSourceModes[camId] = 'file';
    state.cameraSourceTouched[camId] = true;
    markDraftDirty();
    const durMsg = durVal !== null
      ? `实测 ${durVal.toFixed(1)}s`
      : '时长未知（保存后请核对查询结束时间）';
    showToast(`录像上传成功（${durMsg}），点击「保存配置」生效`);
  } catch (err) {
    if (myDraftGen === state.draftGen && state.uploadSeq[camId] === seq) {
      showError(`上传录像失败：${formatApiError(err)}`);
    }
  } finally {
    state.pendingUploads = Math.max(0, state.pendingUploads - 1);
    updateSaveButtonState();
    if (state.page === 'cameras') renderCamerasPage();
  }
});

$('camClearFileBtn').addEventListener('click', () => {
  if (!isCamerasEditable()) return;
  const id = state.selectedCameraId;
  const cam = state.draft[id];
  if (!cam) return;
  // 使该机位在途上传失效
  state.uploadSeq[id] = (state.uploadSeq[id] || 0) + 1;
  delete cam.media;
  cam.media_duration_s = null;
  markDraftDirty();
  renderCamerasPage();
});

$('camStreamInput').addEventListener('input', e => {
  if (!isCamerasEditable()) return;
  const id = state.selectedCameraId;
  const cam = state.draft[id];
  if (!cam) return;
  state.uploadSeq[id] = (state.uploadSeq[id] || 0) + 1;
  state.cameraSourceTouched[id] = true;
  const val = e.target.value.trim();
  if (val) {
    cam.stream = val;
    delete cam.media;
    cam.media_duration_s = null;
  } else {
    delete cam.stream;
  }
  markDraftDirty();
  renderTopologySVG();
});

$('camDurationInput').addEventListener('input', e => {
  if (!isCamerasEditable()) return;
  const cam = state.draft[state.selectedCameraId];
  if (!cam) return;
  cam.duration = e.target.valueAsNumber;
  markDraftDirty();
});

$('neighborSearchInput').addEventListener('input', e => {
  state.neighborSearch = e.target.value;
  if (state.selectedCameraId && state.draft[state.selectedCameraId]) {
    renderNeighborCheckboxes(state.selectedCameraId, state.draft[state.selectedCameraId]);
  }
});

$('addCameraBtn').addEventListener('click', () => {
  if (!isCamerasEditable()) return;
  const newId = crypto.randomUUID();
  const existing = Object.values(state.draft);
  const baseStart = existing.length ? camStartEpoch(existing[0]) : MIDNIGHT;
  const nextNum = existing.length + 1;
  state.draft[newId] = {
    name: `机位 ${nextNum}`,
    recorded_at: baseStart,
    duration: 20,
    neighbors: [],
  };
  state.cameraSourceModes[newId] = 'file';
  state.cameraSourceTouched[newId] = true;
  state.cameraTimeEdited[newId] = true;
  state.cameraTimeCleared[newId] = false;
  state.selectedCameraId = newId;
  markDraftDirty();
  renderCamerasPage();
  $('camNameInput').focus();
});

$('resetDraftBtn').addEventListener('click', () => {
  if (!isCamerasEditable()) return;
  initCameraDraft();
  clearError();
  renderCamerasPage();
  showToast('已放弃草稿并恢复上次保存的配置');
});

$('removeCameraBtn').addEventListener('click', () => {
  if (!isCamerasEditable()) return;
  const id = state.selectedCameraId;
  const cam = state.draft[id];
  if (!cam) return;
  const inc = Object.entries(state.draft).filter(([k, c]) => k !== id && (c.neighbors || []).includes(id)).map(([, c]) => c.name);
  const out = (cam.neighbors || []).filter(k => state.draft[k]).map(k => state.draft[k].name);
  $('removeConfirmText').textContent = `确认从草稿移除「${cam.name || '未命名'}」？将同时清理 ${inc.length} 条入向和 ${out.length} 条出向邻接（不会删除硬盘录像文件）。`;
  $('removeConfirmBox').hidden = false;
});

$('removeCancelBtn').addEventListener('click', () => { $('removeConfirmBox').hidden = true; });

$('removeConfirmBtn').addEventListener('click', () => {
  if (!isCamerasEditable()) return;
  const id = state.selectedCameraId;
  if (!id || !state.draft[id]) return;
  state.uploadSeq[id] = (state.uploadSeq[id] || 0) + 1;
  delete state.draft[id];
  delete state.cameraSourceModes[id];
  delete state.cameraSourceTouched[id];
  delete state.cameraTimeEdited[id];
  delete state.cameraTimeCleared[id];
  for (const rem of Object.values(state.draft)) {
    rem.neighbors = (rem.neighbors || []).filter(k => k !== id);
  }
  const nextIds = Object.keys(state.draft);
  state.selectedCameraId = nextIds[0] || null;
  $('removeConfirmBox').hidden = true;
  markDraftDirty();
  renderCamerasPage();
});

function validateCamerasDraft(draftMap) {
  const payload = {};
  for (const [id, raw] of Object.entries(draftMap)) {
    const name = (raw.name || '').trim();
    if (!name) return { error: `存在未填写名称的机位（${id.slice(0, 6)}），请先补全名称`, focusId: id };

    // P1-K：禁止静默丢弃旧双源配置中的另一源，要求用户显式二选一
    if ((raw.media || '').trim() && (raw.stream || '').trim() && !state.cameraSourceTouched[id]) {
      return {
        error: `机位「${name}」同时包含本地录像与 RTSP 流配置，请先明确切换二选一后再保存`,
        focusId: id,
      };
    }

    // P1-K：保留原对象未编辑字段（含未知自定义字段）与 offset/recorded_at 语义，仅剥离派生只读字段
    const item = structuredClone(raw);
    for (const derivedKey of DERIVED_CAMERA_FIELDS) {
      delete item[derivedKey];
    }

    item.name = name;

    // 显式校验时间字段：清空态报错；未编辑则保留原 recorded_at 或 offset 语义
    if (state.cameraTimeCleared[id]) {
      return { error: `机位「${name}」的录像起始时间已清空，请填写有效起录时间`, focusId: id };
    }
    if (state.cameraTimeEdited[id]) {
      if (!hasValidRecordedAt(item)) {
        return { error: `机位「${name}」的录像起始时间无效`, focusId: id };
      }
      delete item.offset;
    } else if (hasValidRecordedAt(item)) {
      item.recorded_at = Number(item.recorded_at);
    } else if (hasValidOffset(item)) {
      item.offset = Number(item.offset);
      delete item.recorded_at;
    } else {
      return { error: `机位「${name}」缺少有效的录像起始时间`, focusId: id };
    }

    const dur = Number(raw.duration);
    if (!Number.isFinite(dur) || dur < 1 || dur > 300) {
      return { error: `机位「${name}」的采集秒数必须在 1 到 300 之间`, focusId: id };
    }
    item.duration = dur;

    item.neighbors = [...new Set((raw.neighbors || []).filter(nb => nb !== id && draftMap[nb]))];

    if (typeof raw.floor === 'string') {
      const trimmedFloor = raw.floor.trim();
      if (trimmedFloor) item.floor = trimmedFloor;
      else delete item.floor;
    }

    const mode = state.cameraSourceModes[id] || (isRtspCam(raw) ? 'rtsp' : 'file');
    if (mode === 'rtsp') {
      const stream = (raw.stream || '').trim();
      delete item.media;
      if (stream) {
        let u;
        try { u = new URL(stream); } catch (_) { u = null; }
        if (!u || u.protocol !== 'rtsp:' || !u.hostname || u.username || u.password) {
          return { error: `机位「${name}」的 RTSP 地址无效：请使用无账号密码的 rtsp:// 地址`, focusId: id };
        }
        item.stream = stream;
      } else {
        delete item.stream;
      }
    } else {
      const media = (raw.media || '').trim();
      delete item.stream;
      if (media) item.media = media;
      else delete item.media;
    }

    if (item.media && item.stream) {
      return { error: `机位「${name}」不能同时配置本地录像与 RTSP 流`, focusId: id };
    }

    payload[id] = item;
  }
  return { payload };
}

$('saveCamerasBtn').addEventListener('click', async () => {
  if (!isCamerasEditable() || state.pendingUploads > 0) return;
  clearError();
  const check = validateCamerasDraft(state.draft);
  if (check.error) {
    if (check.focusId) {
      state.selectedCameraId = check.focusId;
      renderCamerasPage();
    }
    showError(check.error);
    return;
  }

  // P1-J：保存期间锁定摄像头表单编辑，杜绝保存响应回包覆盖在途新增改动
  state.camerasSaving = true;
  updateSaveButtonState();
  renderCameraEditor();

  try {
    // P0-E：携带 If-Match 头做乐观锁校验
    const reqHeaders = {};
    if (state.camerasEtag) reqHeaders['If-Match'] = state.camerasEtag;
    const savedRes = await apiWithMeta('/api/cameras', check.payload, { headers: reqHeaders });
    state.cameras = savedRes.data;
    if (savedRes.etag) state.camerasEtag = savedRes.etag;
    state.probedFailedMedia.clear();
    initCameraDraft();
    refreshCameraDependentUI();
    showToast(`已保存 ${Object.keys(savedRes.data).length} 路机位与邻接配置`);
  } catch (err) {
    const isConflict = err instanceof ApiClientError && (
      err.code === 'CAMERAS_CONFLICT'
      || err.status === 409
      || err.status === 412
    );
    if (isConflict) {
      // P0-E：并发冲突时保留当前草稿，显式提示并提供刷新最新配置按钮
      showError(
        `保存摄像头配置发生并发冲突（${err.code || 'CAMERAS_CONFLICT'}），当前草稿已保留。请刷新最新配置后再重新确认修改`,
        '刷新最新配置',
        () => loadCameras({ reinitDraft: true, showLoadedToast: true })
      );
    } else {
      showError(`保存配置失败：${formatApiError(err)}`);
    }
  } finally {
    state.camerasSaving = false;
    updateSaveButtonState();
    if (state.page === 'cameras') renderCamerasPage();
  }
});

/* ========================================================================= */
/* 摄像头列表同步 & 初始化启动（P0-E）                                        */
/* ========================================================================= */
async function loadCameras({ reinitDraft = false, showLoadedToast = false } = {}) {
  const loadGen = ++state.camerasLoadGen;
  state.camerasLoadState = 'loading';
  if (state.page === 'cameras') renderCamerasPage();

  try {
    const res = await apiWithMeta('/api/cameras', undefined, { timeoutMs: 20000 });
    if (loadGen !== state.camerasLoadGen) return false;
    state.cameras = res.data;
    state.camerasEtag = res.etag || null;
    state.camerasLoadState = 'loaded';
    state.probedFailedMedia.clear();
    refreshCameraDependentUI();
    if (state.page === 'cameras') {
      if (reinitDraft || !state.draftDirty) initCameraDraft();
      renderCamerasPage();
    } else {
      renderWorkspace();
    }
    if (showLoadedToast) {
      showToast(`已刷新最新摄像头配置（共 ${Object.keys(res.data).length} 路）`);
    }
    return true;
  } catch (err) {
    if (loadGen !== state.camerasLoadGen) return false;
    state.camerasLoadState = 'error';
    if (state.page === 'cameras') renderCamerasPage();
    showError(`加载摄像头配置失败：${formatApiError(err)}`, '重试加载', () => {
      loadCameras({ reinitDraft: true, showLoadedToast: true });
    });
    return false;
  }
}

function refreshCameraDependentUI() {
  const sel = $('seedSelect');
  const prev = sel.value;
  sel.replaceChildren();

  const entries = Object.entries(state.cameras);
  for (const [id, cam] of entries) {
    el('option', { value: id }, cam.name, sel);
  }
  if (state.cameras[prev]) sel.value = prev;
  else if (entries.length) sel.value = entries[0][0];

  const edgeCount = entries.reduce((sum, [id, cam]) => sum + (cam.neighbors || []).filter(nb => nb !== id && state.cameras[nb]).length, 0);
  $('topologyBadge').textContent = entries.length
    ? `本机 · ${entries.length} 路 · ${edgeCount} 条邻接`
    : '本机 · 未配置机位';

  // 若用户在整段模式，同步更新整段时窗；若用户已手动自定义，严禁覆盖！
  syncWindowControls(false);
  probeMissingMediaDurations();

  if (!state.snapshot && !state.activeJobId) {
    previewSeedCamera();
    renderSummaryBar();
  }
}

// 全局键盘辅助：Esc 关闭弹层或退出精查模式
document.addEventListener('keydown', e => {
  if (e.key !== 'Escape') return;
  if (!$('leaveConfirmBackdrop').hidden) {
    $('leaveConfirmBackdrop').hidden = true;
    return;
  }
  if (state.cropDraft.open) {
    closeCropModal();
    return;
  }
  if (state.inspectMode) {
    setInspectMode(false);
  }
});

async function bootstrap() {
  syncRefCardUI();
  setPlaybackRate(1);
  const ok = await loadCameras({ reinitDraft: true });
  if (ok) {
    // 恢复 URL hash 中存活的任务
    const hashKey = location.hash.slice(1);
    if (/^[a-f0-9]{32}$/.test(hashKey)) {
      attachToJob(hashKey);
    }
  }
}

bootstrap();
