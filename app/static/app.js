/* =========================================================
   Smash Score — 프런트엔드
   단계: 0 업로드 → 1 프레임 → 2 코트 → 3 선수 → 4 경기 설정 → 5 분석 → 7 결과 (영상·움직임·모자이크·내보내기)
   6 = 점수 수정: 단계 표시 없는 별도 페이지 (#/v/<영상>/edit). 결과 페이지의 '점수 수정하기'로 들어감
   ========================================================= */
const STEPS = ["영상 업로드", "프레임 선택", "코트 지정", "선수 선택", "경기 설정", "분석", "점수 수정", "결과"];
const STEP_SHOWN = [0, 1, 2, 3, 4, 5, 7];   // 단계 표시줄에 보이는 단계 (6 점수 수정은 별도 페이지)
const HINTS = [
  "mp4 · mov 지원",
  "←/→ 1프레임 · Shift+←/→ 1초 이동",
  "영상에서 교차점 클릭 · 누른 채 끌면 확대경으로 미세 조정 · Ctrl+Z 되돌리기 · 방향키 1px",
  "팀을 고르고 선수 박스를 클릭 · 다시 클릭하면 해제",
  "왼쪽 위 스코어보드 미리보기 · 결과 영상에도 그대로 들어가요",
  "분석은 서버 GPU에서 진행돼요",
  "Space 재생 · ←/→ 2초 · 1/2 놓친 득점 추가 · [ ] 이전/다음 서브 · 검토 중 X/Enter/A/B/N",
  "점수 영상 · 공개용 모자이크를 만들어 받으세요 · 점수가 틀렸으면 '점수 수정하기'",
];
const W_M = 6.10, L_M = 13.40, NET = L_M / 2;
const NS = "http://www.w3.org/2000/svg";
const SKELETON = [[5, 7], [7, 9], [6, 8], [8, 10], [5, 6], [5, 11], [6, 12], [11, 12], [11, 13], [13, 15], [12, 14], [14, 16]];

const S = {
  step: 0, vid: null, meta: null, frame: 0,
  corners: null, showLines: true,
  cpts: [], clines: [], pick: null, sel: null, drag: null, fit: null, wide: false, inner: false, guide: null,
  cmode: "auto", half: "near", htgt: null, hskip: [], hist: [], autoRes: null, snap: null,   // 코트 지정: 자동 → 반코트 찍기 → 반대편 맞추기 (free = 점·라인 직접)
  people: [], detFrame: -1, detecting: false, assign: {}, activeTeam: "A", showPose: true,
  teams: { A: { name: "팀 A" }, B: { name: "팀 B" } },
  fmt: { mode: "doubles", first: "A", scoreA: 0, scoreB: 0, target: 21, games_to_win: 1, ours: "A", ours_row: "bottom", scoreboard: true, scoreboard_scale: 1, game: 1 },
  _resultDraftTs: 0, _manualDraftTs: 0,
  suggest: null, config: null, job: null, renderJob: null, result: null, selEvent: null,
  pub: { exclude: [], scoreboard: true }, publicJob: null, players: null,
  pnames: {},          // 선수 이름 {사람 id: 이름} (선수 선택 단계)
  move: null,          // 움직임 분석 결과 (결과 페이지)
};

/* ---------------- 유틸 ---------------- */
const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
const boardScalePercent = st => Math.round(clamp(Number(st.scoreboard_scale) || 1, .6, 1.6) * 100);
function boardScaleField(st, id = "boardScale") {
  const percent = boardScalePercent(st);
  return `<div class="field board-scale-field"><label for="${id}">스코어보드 크기 <small class="opt" id="${id}Value">${percent}%</small></label>
    <input id="${id}" type="range" min="60" max="160" step="5" value="${percent}" aria-label="스코어보드 크기"></div>`;
}
function bindBoardScale(root, id, onInput, onCommit = () => {}) {
  const input = $(`#${id}`, root), value = $(`#${id}Value`, root);
  if (!input) return;
  const current = () => +input.value / 100;
  input.oninput = () => { if (value) value.textContent = `${input.value}%`; onInput(current()); };
  input.onchange = () => onCommit(current());
}
// 게임 규칙 버튼 값: 늘 단판. 21 · 25 · 직접 입력(5~50점, 듀스·코트 교대는 서버 rules_for 기본값)
const ruleKey = f => [21, 25].includes(+f.target) ? String(+f.target) : "custom";   // 그 밖의 점수 = 직접 입력
const SW_PAD = 1.5;   // s, '교대 후 첫 서브 시각'을 받아 이만큼 앞을 교대 시각으로 저장
let commitTimes = () => true;
const parseMSS = str => { const q = String(str || "").trim().split(":").map(Number); return q.length && q.every(x => !isNaN(x)) && String(str).trim() ? q.reduce((a, b) => a * 60 + b, 0) : null; };
const fmtTime = s => { s = Math.max(0, s || 0); const m = Math.floor(s / 60), r = Math.floor(s % 60); return `${m}:${String(r).padStart(2, "0")}`; };
const fmtBytes = b => b > 1e9 ? (b / 1e9).toFixed(1) + "GB" : (b / 1e6).toFixed(0) + "MB";
function el(tag, attrs = {}, parent) { const e = document.createElementNS(NS, tag); for (const k in attrs) e.setAttribute(k, attrs[k]); if (parent) parent.appendChild(e); return e; }
const pts = a => a.map(p => p.join(",")).join(" ");
let tt; function toast(m, err = false) { const t = $("#toast"); t.textContent = m; t.classList.toggle("err", err); t.classList.add("show"); clearTimeout(tt); tt = setTimeout(() => t.classList.remove("show"), err ? 4200 : 2000); }

async function api(path, opts = {}) {
  const o = { ...opts };
  if (o.json !== undefined) { o.body = JSON.stringify(o.json); o.headers = { "Content-Type": "application/json", ...(o.headers || {}) }; delete o.json; }
  const r = await fetch(path, o);
  if (r.status === 401 && !path.startsWith("/api/auth/")) window.location.replace("/login");
  if (!r.ok) {
    let msg = `${r.status} ${r.statusText}`;
    try { const j = await r.json(); msg = typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail); } catch { }
    throw new Error(msg);
  }
  return r.headers.get("content-type")?.includes("json") ? r.json() : r;
}

/* ---------------- 호모그래피 (코트 m ↔ 픽셀) ---------------- */
function solve(A, b) {
  const n = b.length;
  for (let i = 0; i < n; i++) {
    let m = i; for (let r = i + 1; r < n; r++) if (Math.abs(A[r][i]) > Math.abs(A[m][i])) m = r;
    [A[i], A[m]] = [A[m], A[i]];[b[i], b[m]] = [b[m], b[i]];
    for (let r = i + 1; r < n; r++) { const f = A[r][i] / A[i][i]; for (let c = i; c < n; c++) A[r][c] -= f * A[i][c]; b[r] -= f * b[i]; }
  }
  const x = Array(n).fill(0);
  for (let i = n - 1; i >= 0; i--) { let s = b[i]; for (let c = i + 1; c < n; c++) s -= A[i][c] * x[c]; x[i] = s / A[i][i]; }
  return x;
}
function homography(src, dst) {
  const A = [], b = [];
  for (let i = 0; i < 4; i++) { const [X, Y] = src[i], [x, y] = dst[i]; A.push([X, Y, 1, 0, 0, 0, -x * X, -x * Y]); b.push(x); A.push([0, 0, 0, X, Y, 1, -y * X, -y * Y]); b.push(y); }
  return [...solve(A, b), 1];
}
const COURT = [[0, 0], [W_M, 0], [W_M, L_M], [0, L_M]];
const map = (H, [X, Y]) => { const d = H[6] * X + H[7] * Y + H[8]; return [(H[0] * X + H[1] * Y + H[2]) / d, (H[3] * X + H[4] * Y + H[5]) / d]; };
function courtLines() {
  const s = 0.46, ss = 1.98, ls = 0.76;
  return [[[0, 0], [W_M, 0]], [[0, L_M], [W_M, L_M]], [[0, 0], [0, L_M]], [[W_M, 0], [W_M, L_M]], [[s, 0], [s, L_M]], [[W_M - s, 0], [W_M - s, L_M]],
  [[0, NET - ss], [W_M, NET - ss]], [[0, NET + ss], [W_M, NET + ss]], [[0, ls], [W_M, ls]], [[0, L_M - ls], [W_M, L_M - ls]],
  [[W_M / 2, 0], [W_M / 2, NET - ss]], [[W_M / 2, NET + ss], [W_M / 2, L_M]]];
}
function convex(q) { // 꼭짓점 4개가 볼록 사각형인지
  let sign = 0;
  for (let i = 0; i < 4; i++) {
    const [a, b, c] = [q[i], q[(i + 1) % 4], q[(i + 2) % 4]];
    const z = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0]);
    if (Math.abs(z) < 1e-6) return false;
    if (!sign) sign = Math.sign(z); else if (Math.sign(z) !== sign) return false;
  }
  return true;
}

/* ---------------- 코트 지정: 교차점·네트 기둥(점) + 라인(보이는 곳 아무 데나) → 호모그래피 ----------------
   꼭짓점이 화면 밖이어도 된다. 서버가 최소제곱으로 맞추고 점·라인별 오차(px)를 돌려준다. */
const SHORT = 1.98, LONG_DBL = 0.76;
const XS = [[0, "왼쪽 복식"], [0.46, "왼쪽 단식"], [W_M / 2, "센터"], [W_M - 0.46, "오른쪽 단식"], [W_M, "오른쪽 복식"]];
const YS = [[0, "먼 쪽 엔드"], [LONG_DBL, "먼 쪽 롱서비스"], [NET - SHORT, "먼 쪽 숏서비스"], [NET + SHORT, "가까운 쪽 숏서비스"], [L_M - LONG_DBL, "가까운 쪽 롱서비스"], [L_M, "가까운 쪽 엔드"]];
const CATALOG = [];
for (const [y, yn] of YS) for (const [x, xn] of XS) CATALOG.push({ c: [x, y], name: `${yn} × ${xn}` });
CATALOG.push({ c: [0, NET], name: "왼쪽 네트 기둥 바닥" }, { c: [W_M, NET], name: "오른쪽 네트 기둥 바닥" });
for (const q of CATALOG) q.outer = (q.c[0] === 0 || q.c[0] === W_M) && (q.c[1] === 0 || q.c[1] === L_M || q.c[1] === NET);
const LINE_CATALOG = [
  { l: [[0, 0], [0, L_M]], name: "왼쪽 복식 사이드라인" }, { l: [[0.46, 0], [0.46, L_M]], name: "왼쪽 단식 사이드라인" },
  { l: [[W_M - 0.46, 0], [W_M - 0.46, L_M]], name: "오른쪽 단식 사이드라인" }, { l: [[W_M, 0], [W_M, L_M]], name: "오른쪽 복식 사이드라인" },
  { l: [[0, 0], [W_M, 0]], name: "먼 쪽 엔드라인" }, { l: [[0, LONG_DBL], [W_M, LONG_DBL]], name: "먼 쪽 롱서비스 라인" },
  { l: [[0, NET - SHORT], [W_M, NET - SHORT]], name: "먼 쪽 숏서비스 라인" }, { l: [[0, NET + SHORT], [W_M, NET + SHORT]], name: "가까운 쪽 숏서비스 라인" },
  { l: [[0, L_M - LONG_DBL], [W_M, L_M - LONG_DBL]], name: "가까운 쪽 롱서비스 라인" }, { l: [[0, L_M], [W_M, L_M]], name: "가까운 쪽 엔드라인" },
  { l: [[W_M / 2, 0], [W_M / 2, NET - SHORT]], name: "먼 쪽 센터라인" }, { l: [[W_M / 2, NET + SHORT], [W_M / 2, L_M]], name: "가까운 쪽 센터라인" },
];
for (const c of LINE_CATALOG) { const [[x1, y1], [x2, y2]] = c.l; c.outer = (x1 === x2 && (x1 === 0 || x1 === W_M)) || (y1 === y2 && (y1 === 0 || y1 === L_M)); }
const sameC = (a, b) => Math.abs(a[0] - b[0]) < 1e-6 && Math.abs(a[1] - b[1]) < 1e-6;
const sameL = (a, b) => sameC(a[0], b[0]) && sameC(a[1], b[1]);
// 순서대로 찍기: 라인이 만나는 교차점 위주 (선 두 개가 만나는 곳은 영상에서 정확히 짚기 쉽다). 안 보이면 건너뛰기
const ptIdx = c => CATALOG.findIndex(q => sameC(q.c, c));
const HOW_X = "두 라인이 만나는 곳을 한 번 클릭 (안 보이면 건너뛰기)";
const GUIDE = [
  { kind: "p", i: ptIdx([0, 0]), how: HOW_X }, { kind: "p", i: ptIdx([W_M, 0]), how: HOW_X },
  { kind: "p", i: ptIdx([0, NET]), how: "기둥이 바닥에 닿은 곳을 한 번 클릭" }, { kind: "p", i: ptIdx([W_M, NET]), how: "기둥이 바닥에 닿은 곳을 한 번 클릭" },
  { kind: "p", i: ptIdx([0, NET + SHORT]), how: HOW_X }, { kind: "p", i: ptIdx([W_M, NET + SHORT]), how: HOW_X },
  { kind: "p", i: ptIdx([0, L_M - LONG_DBL]), how: HOW_X }, { kind: "p", i: ptIdx([W_M, L_M - LONG_DBL]), how: HOW_X },
  { kind: "p", i: ptIdx([0, L_M]), how: HOW_X + " · 화면 아래로 잘렸으면 건너뛰기" }, { kind: "p", i: ptIdx([W_M, L_M]), how: HOW_X + " · 화면 아래로 잘렸으면 건너뛰기" },
];
const guideDone = g => g.kind === "p" ? S.cpts.some(q => sameC(q.court, CATALOG[g.i].c)) : S.clines.some(l => sameL(l.line, LINE_CATALOG[g.i].l) && l.px.length >= 2);
function guideNext(from = 0) {
  for (let k = from; k < GUIDE.length; k++) if (!guideDone(GUIDE[k])) { S.guide = k; S.pick = { kind: GUIDE[k].kind, i: GUIDE[k].i }; S.sel = null; return true; }
  S.guide = null; S.pick = null; return false;
}
function startGuide() {
  if (!guideNext(0)) { toast("안내 순서를 모두 찍었어요. 오차가 큰 건 끌어서 고치세요"); }
  drawOverlay(); renderPanel();
}
function skipGuide() { if (S.guide == null) return; if (!guideNext(S.guide + 1)) toast("안내 순서를 마쳤어요"); drawOverlay(); renderPanel(); }
const cName = c => CATALOG.find(q => sameC(q.c, c))?.name || "점";
const lName = l => LINE_CATALOG.find(c => sameL(c.l, l))?.name || "라인";
const goodLines = () => S.clines.filter(l => l.px.length >= 2);
// 맞출 때 보낼 점: 반대편 모서리를 사람이 끌어 고친 손잡이(adj)는 무게 3 (끈 곳으로 라인이 따라오게)
// 반코트 모드에서 찍은 점을 끄는 동안은 예전 반대편 손잡이(auto)를 빼고 맞춘다 → 놓을 때와 같은 모양 (놓으면 손잡이를 새로 받음)
// 다른 교차점으로 보이는 점(out)은 무게 0: 코트를 끌고 가지 않고, 어디가 맞는 자리인지만 보여 준다
const fitPts = () => {
  const dm = S.drag?.kind === "p" ? S.cpts[S.drag.i] : null, dragNear = S.cmode === "half" && dm && !dm.role;
  return S.cpts.map(q => ({ court: q.court, px: q.px, w: q.out || (dragNear && q.role === "auto") ? 0 : q.w ?? (q.role === "adj" ? 3 : 1) }));
};
const eqCount = () => 2 * S.cpts.length + 2 * goodLines().length;
// 카메라 뒤로 넘어가는 점은 null
const mapS = (H, [X, Y]) => { const d = H[6] * X + H[7] * Y + H[8]; if (d <= 1e-9) return null; return [(H[0] * X + H[1] * Y + H[2]) / d, (H[3] * X + H[4] * Y + H[5]) / d]; };
const curH = () => S.fit && !S.fit.error ? S.fit.H : null;
// 바깥 네 면이 각각 '라인 하나' 또는 '그 면 위 점 2개'로 정해졌나. 식 수만 채우면 찍은 곳에만 맞고
// 안 찍은 쪽(예: 먼 쪽 오른 꼭짓점)이 1m 넘게 틀어져도 오차가 작게 나온다 → 서브를 놓친다
const SIDES = [{ k: "left", nm: "왼쪽 사이드라인", ax: 0, v: 0 }, { k: "right", nm: "오른쪽 사이드라인", ax: 0, v: W_M },
  { k: "far", nm: "먼 쪽 엔드라인", ax: 1, v: 0 }, { k: "near", nm: "가까운 쪽 엔드라인", ax: 1, v: L_M }];
const onSide = (c, sd) => Math.abs(c[sd.ax] - sd.v) < 1e-6;
// 면에서 0.8m 안쪽(롱서비스 · 단식 사이드라인)의 교차점 2개도 그 면을 정한 걸로 본다 (조금만 바깥으로 이어 그리면 됨)
const nearSide = (c, sd) => Math.abs(c[sd.ax] - sd.v) <= 0.8;
const sideFixed = sd => goodLines().some(l => nearSide(l.line[0], sd) && nearSide(l.line[1], sd))
  || new Set(S.cpts.filter(q => nearSide(q.court, sd)).map(q => q.court[1 - sd.ax].toFixed(2))).size >= 2;
const sidesMissing = () => SIDES.filter(sd => !sideFixed(sd));
// 가장 크게 어긋난 점·라인을 짚어 준다 (8px 넘고, 나머지보다 눈에 띄게 클 때)
function worstMsg(f, thr = 8) {
  if (!f || f.error) return "";
  const gl = goodLines();
  const all = [...(f.errors || []).map((e, i) => ({ e, nm: `${i + 1}번 ${cName(S.cpts[i].court)}` })),
    ...(f.line_errors || []).map((e, i) => ({ e, nm: `L${S.clines.indexOf(gl[i]) + 1} ${lName(gl[i].line)}` }))];
  if (!all.length) return "";
  const w = all.reduce((a, b) => b.e > a.e ? b : a);
  if (w.e <= thr) return "";
  return `<span class="bad-t"><b>${esc(w.nm)}</b>이(가) ${w.e.toFixed(1)}px 어긋나요.</span> 다른 교차점을 찍었거나 화면 밖을 어림으로 찍었을 수 있어요. 끌어서 고치거나 지워 보세요`;
}
function courtOk() {
  const f = S.fit;
  return !!(f && !f.error && eqCount() >= 8 && f.mean_err <= 12 && !sidesMissing().length && S.corners && convex(S.corners));
}
let fitSeq = 0, fitTimer;
function refit(now = false) {
  clearTimeout(fitTimer);
  const run = async () => {
    const seq = ++fitSeq;
    if (eqCount() < 8 || (S.cmode === "half" && !halfReady())) { S.fit = null; afterFit(); return; }
    try {
      const r = await api("/api/court/fit", { method: "POST", json: { points: fitPts(), lines: goodLines() } });
      if (seq !== fitSeq) return;
      S.fit = { ...r, H: r.h_court2px.flat() };
      const cs = COURT.map(c => mapS(S.fit.H, c));
      if (cs.every(Boolean)) S.corners = cs.map(q => [Math.round(q[0] * 10) / 10, Math.round(q[1] * 10) / 10]);
    } catch (e) { if (seq !== fitSeq) return; S.fit = { error: e.message }; }
    afterFit();
  };
  if (now) run(); else fitTimer = setTimeout(run, 60);
}
function afterFit() {
  if (S.step === 2 && S.cmode === "half" && !S.drag && S.htgt && !S.htgtPinned) halfNext();
  if (S.step === 2 || S.step === 3) drawOverlay(); if (S.step === 2) renderPanel(); saveLocal();
}
function placeCourt(px) {
  pushHist();
  if (S.pick.kind === "p") {
    const c = CATALOG[S.pick.i].c, i = S.cpts.findIndex(q => sameC(q.court, c));
    if (i >= 0) S.cpts[i].px = px; else S.cpts.push({ court: [...c], px });
    S.sel = { kind: "p", i: i >= 0 ? i : S.cpts.length - 1 }; S.pick = null;
  } else {
    const c = LINE_CATALOG[S.pick.i].l;
    let i = S.clines.findIndex(l => sameL(l.line, c));
    if (i < 0) { S.clines.push({ line: c.map(q => [...q]), px: [] }); i = S.clines.length - 1; }
    S.clines[i].px.push(px); S.sel = { kind: "l", i, j: S.clines[i].px.length - 1 };
  }
  if (S.guide != null && guideDone(GUIDE[S.guide]) && !guideNext(S.guide + 1)) toast("안내 순서를 다 찍었어요. 오차가 큰 건 끌어서 고치세요");
  drawOverlay(); renderPanel(); refit();
}
function selRef() { return !S.sel ? null : S.sel.kind === "p" ? S.cpts[S.sel.i]?.px : S.clines[S.sel.i]?.px[S.sel.j]; }
function delSel() {
  if (!S.sel) return;
  pushHist();
  if (S.sel.kind === "p") S.cpts.splice(S.sel.i, 1);
  else { const l = S.clines[S.sel.i]; l.px.splice(S.sel.j, 1); if (!l.px.length) S.clines.splice(S.sel.i, 1); }
  S.sel = null;
  if (S.cmode === "half") { halfNext(); requestSnap(); }   // 손잡이를 지우면 자동 위치로 돌아온다
  else refit(true);
  drawOverlay(); renderPanel();
}
// 긴 선을 잘게 나눠 그린다 (화면 밖 꼭짓점 때문에 원근이 크게 걸려도 모양 유지)
function segLine(g, H, [a, b], attrs) {
  let seg = [];
  const flush = () => { if (seg.length > 1) el("polyline", { points: seg.map(q => q.join(",")).join(" "), fill: "none", ...attrs }, g); seg = []; };
  for (let i = 0; i <= 40; i++) {
    const t = i / 40, q = mapS(H, [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]);
    if (!q || Math.abs(q[0]) > 2e4 || Math.abs(q[1]) > 2e4) flush(); else seg.push(q);
  }
  flush();
}
// 오른쪽 패널의 코트 도면: 점·라인을 눌러 고른다 (위 = 네트 너머, 아래 = 카메라 쪽)
function courtDiagram() {
  const m = .9, done = c => S.cpts.some(q => sameC(q.court, c)), ldone = l => goodLines().some(x => sameL(x.line, l));
  let h = `<svg class="diag" id="diag" viewBox="${-m} ${-m - .2} ${W_M + 2 * m} ${L_M + 2 * m + .4}" role="group" aria-label="코트 도면">
    <rect x="0" y="0" width="${W_M}" height="${L_M}" class="d-court"/>
    <text x="${W_M / 2}" y="-.35" class="d-side">네트 너머</text><text x="${W_M / 2}" y="${L_M + .75}" class="d-side">카메라 쪽</text>`;
  LINE_CATALOG.forEach((c, i) => {
    const [[x1, y1], [x2, y2]] = c.l, show = c.outer || S.inner || S.clines.some(l => sameL(l.line, c.l));
    if (!show) { h += `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" class="d-ln dim"/>`; return; }
    const pick = S.pick?.kind === "l" && S.pick.i === i;
    const vert = x1 === x2;
    const marks = vert ? (y2 - y1 > 10 ? [(NET - SHORT) / 2, (NET + SHORT + L_M - LONG_DBL) / 2] : [(y1 + y2) / 2]).map(y => [x1, y]) : [[W_M * .25, y1], [W_M * .75, y1]];
    h += `<g class="d-l ${ldone(c.l) ? "done" : ""} ${pick ? "pick" : ""}" data-l="${i}" tabindex="0" role="button" aria-label="${c.name}"><title>${c.name} · 영상에서 이 라인 위를 2곳 이상 클릭</title>
      <line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" class="hit"/><line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" class="vis"/>
      ${marks.map(([mx, my]) => `<path d="M${mx},${my - .34}L${mx + .34},${my}L${mx},${my + .34}L${mx - .34},${my}Z" class="dm"/>`).join("")}</g>`;
  });
  h += `<line x1="-.45" y1="${NET}" x2="${W_M + .45}" y2="${NET}" class="d-net"/>`;
  CATALOG.forEach((q, i) => {
    const pick = S.pick?.kind === "p" && S.pick.i === i;   // 교차점은 모두 항상 보임 (안쪽도)
    h += `<g class="d-p ${done(q.c) ? "done" : ""} ${pick ? "pick" : ""}" data-p="${i}" tabindex="0" role="button" aria-label="${q.name}"><title>${q.name} · 영상에서 이 교차점을 한 번 클릭</title><circle cx="${q.c[0]}" cy="${q.c[1]}" r="${q.outer ? .28 : .21}" class="vis"/></g>`;
  });
  return h + "</svg>";
}
function bindDiagram() {
  const choose = (kind, i) => { S.guide = null; S.pick = S.pick?.kind === kind && S.pick.i === i ? null : { kind, i }; S.sel = null; drawOverlay(); renderPanel(); };
  $$("#diag [data-p]").forEach(g => { g.onclick = () => choose("p", +g.dataset.p); g.onkeydown = e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); choose("p", +g.dataset.p); } }; });
  $$("#diag [data-l]").forEach(g => { g.onclick = () => choose("l", +g.dataset.l); g.onkeydown = e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); choose("l", +g.dataset.l); } }; });
}
// 화면 밖 여백 단계: 0 끔 · 1 조금 · 2 넓게 · 3 아주 넓게 (영상 너비·높이 대비 한쪽 여백). 예전 저장값 true 는 1
const WIDE = [[0, 0], [.25, .45], [.5, 1.0], [1.0, 2.0]];
function stagePad() { const [fx, fy] = (S.step === 2 && WIDE[Math.max(+S.wide || 0, wideNeeded())]) || WIDE[0]; return { x: Math.round(S.meta.width * fx), y: Math.round(S.meta.height * fy) }; }
function wideNeeded() {
  const W = S.meta.width, H = S.meta.height;
  const pts = [...(S.cpts || []).map(p => p.px), ...(S.clines || []).flatMap(l => l.px || [])];
  for (let lv = 0; lv < WIDE.length; lv++) {
    const [fx, fy] = WIDE[lv];
    if (pts.every(([x, y]) => x >= -W * fx && x <= W * (1 + fx) && y >= -H * fy && y <= H * (1 + fy))) return lv;
  }
  return WIDE.length - 1;
}
function applyView() {
  if (!svg) return;
  const W = S.meta.width, H = S.meta.height, p = stagePad();
  svg.setAttribute("viewBox", `${-p.x} ${-p.y} ${W + 2 * p.x} ${H + 2 * p.y}`);
  $("#stage").style.aspectRatio = `${W + 2 * p.x}/${H + 2 * p.y}`;
}
// 자동 1차 코트: 이 프레임에서 서버가 코트 라인·선수 위치로 코트를 찾는다. 서로 다른 후보를 최대 3개까지 받아 고르게 한다
async function autoCourt(silent = false) {
  if (S.autoBusy) return;
  if (!silent && S.cmode !== "auto" && (S.cpts.length || S.clines.length) && !confirm("지금 찍은 점을 지우고 자동으로 찾은 코트로 바꿀까요?")) return;
  pushHist();
  S.cmode = "auto"; S.autoBusy = true; S.autoRes = null; S.autoLineOnly = false; S.pick = null; S.sel = null; S.guide = null;
  S.cpts = []; S.clines = []; S.fit = null; fitSeq++; drawOverlay(); renderPanel();
  try {
    const r = await api(`/api/videos/${S.vid}/court/auto`, { method: "POST", json: { frame: S.frame } });
    S.autoLineOnly = r.people_detection === false;
    S.autoRes = { sets: [{ points: r.points, lines: r.lines }, ...(r.alts || [])], idx: 0, sure: !!r.sure, frame: S.frame, peopleDetection: r.people_detection };
    applyAuto(0);
  } catch (e) { S.autoLineOnly = false; S.autoRes = { err: e.message, sets: [] }; S.cpts = []; S.clines = []; S.fit = null; drawOverlay(); }
  S.autoBusy = false; renderPanel(); saveLocal();
}
function applyAuto(i) {
  const st = S.autoRes?.sets?.[i]; if (!st) return;
  S.autoRes.idx = i; S.cmode = "auto";
  S.cpts = st.points.map(q => ({ court: [...q.court], px: [...q.px] }));
  S.clines = st.lines.map(l => ({ line: l.line.map(q => [...q]), px: l.px.map(q => [...q]) }));
  S.pick = null; S.sel = null; S.guide = null;
  applyView(); refit(true);
}

/* ---------------- 반코트 찍기: 한쪽 반코트 교차점만 찍으면 반대편은 자동 (안 맞으면 반대편 모서리를 끌어서) ---------------- */
const HALF_REC = 9;   // 앞 9개 = 차례로 안내하는 교차점 (넓게 퍼진 네 모서리 → 센터 → 엔드라인). 나머지는 도면에서 골라 찍기
// 점 4개 중 어느 3개도 한 줄 위에 있지 않은 묶음이 있어야 코트가 정해진다 (한 라인 위 점만 많으면 안 됨)
function generalPos(cs) {
  const col = (a, b, c) => Math.abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])) < 1e-6, n = cs.length;
  for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) for (let k = j + 1; k < n; k++) {
    if (col(cs[i], cs[j], cs[k])) continue;
    for (let l = k + 1; l < n; l++) if (!col(cs[i], cs[j], cs[l]) && !col(cs[i], cs[k], cs[l]) && !col(cs[j], cs[k], cs[l])) return true;
  }
  return false;
}
const halfReady = () => generalPos(halfClicked().map(q => q.court));
function halfPts(h = S.half) {
  const n = [[0, NET + SHORT], [W_M, NET + SHORT], [0, L_M - LONG_DBL], [W_M, L_M - LONG_DBL], [W_M / 2, NET + SHORT], [W_M / 2, L_M - LONG_DBL],
    [0, L_M], [W_M, L_M], [W_M / 2, L_M],
    [0.46, NET + SHORT], [W_M - 0.46, NET + SHORT], [0.46, L_M - LONG_DBL], [W_M - 0.46, L_M - LONG_DBL], [0.46, L_M], [W_M - 0.46, L_M], [0, NET], [W_M, NET]];
  return h === "near" ? n : n.map(([x, y]) => [x, y === NET ? NET : L_M - y]);
}
const inHalf = (c, h = S.half) => h === "near" ? c[1] >= NET - 1e-6 : c[1] <= NET + 1e-6;
const halfClicked = () => S.cpts.filter(q => !q.role && inHalf(q.court));
const oppName = (h = S.half) => h === "near" ? "먼 쪽(네트 너머)" : "가까운 쪽(카메라 쪽)";
const halfName = (h = S.half) => h === "near" ? "가까운 쪽(카메라 쪽)" : "먼 쪽(네트 너머)";
const ckey = c => c[0].toFixed(2) + "," + c[1].toFixed(2);
function halfNext() {
  const done = c => S.cpts.some(q => sameC(q.court, c)), sk = new Set(S.hskip || []);
  // 찍은 점으로 코트가 정해졌으면(4개 이상) 화면 밖으로 예상되는 교차점은 건너뛴다
  const H = halfReady() ? curH() : null, W = S.meta?.width || 1, Hh = S.meta?.height || 1;
  const off = c => { if (!H) return false; const q = mapS(H, c); return !q || q[0] < -8 || q[1] < -8 || q[0] > W + 8 || q[1] > Hh + 8; };
  S.htgt = halfPts().slice(0, HALF_REC).find(c => !done(c) && !sk.has(ckey(c)) && !off(c)) || null;
}
function enterHalf(h = S.half) {
  if (S.cmode === "half" && h !== S.half && halfClicked().length && !confirm(`${halfName(S.half)} 반코트에 찍은 점을 지우고 ${halfName(h)} 반코트로 바꿀까요?`)) return;
  pushHist();
  Object.assign(S, { cmode: "half", half: h, cpts: [], clines: [], fit: null, snap: null, sel: null, pick: null, guide: null, hskip: [] });
  halfNext(); applyView(); drawOverlay(); renderPanel(); saveLocal();
}
function halfSkip() {
  if (!S.htgt) return;
  S.hskip = [...(S.hskip || []), ckey(S.htgt)]; S.htgtPinned = false;
  halfNext(); drawOverlay(); renderPanel();
}
// 영상 클릭 = 지금 고른 교차점 놓기. 누른 채 끌면 그대로 미세 조정 (놓을 때 반대편 맞추기)
function halfPlace(px, e) {
  if (px[0] < 0 || px[1] < 0 || px[0] > S.meta.width || px[1] > S.meta.height) {
    toast("화면 밖은 어림으로 찍으면 크게 틀어져요. 안 보이는 점은 건너뛰기(S) 해 주세요", true); return;
  }
  pushHist();
  const c = S.htgt; S.htgtPinned = false; let i = S.cpts.findIndex(q => sameC(q.court, c));
  if (i >= 0) S.cpts[i] = { court: [...c], px }; else { S.cpts.push({ court: [...c], px }); i = S.cpts.length - 1; }
  S.sel = { kind: "p", i }; S.drag = { kind: "p", i };
  if (e) try { svg.setPointerCapture(e.pointerId); } catch { }
  halfNext();
  showLoupe(px); drawOverlay(); renderPanel(); refit();
}
let snapSeq = 0, snapT;
async function requestSnap() {
  if (S.cmode !== "half") return;
  const pts = halfClicked();
  const keepSel = S.sel?.kind === "p" ? S.cpts[S.sel.i] : null;
  const reSel = () => { S.sel = keepSel && S.cpts.includes(keepSel) ? { kind: "p", i: S.cpts.indexOf(keepSel) } : null; };
  if (pts.length < 4 || !halfReady()) { S.cpts = S.cpts.filter(q => q.role !== "auto"); S.cpts.forEach(q => { q.out = false; }); S.snap = null; reSel(); refit(true); return; }
  const seq = ++snapSeq; S.snapBusy = true; renderPanel();
  let r = null;
  try {
    r = await api(`/api/videos/${S.vid}/court/half`, { method: "POST", json: { frame: S.frame, half: S.half, points: pts.map(q => ({ court: q.court, px: q.px })) } });
  } catch (e) { r = { error: e.message, handles: [] }; }
  if (seq !== snapSeq || S.cmode !== "half") return;
  S.snapBusy = false;
  if (S.drag) { renderPanel(); return; }   // 끄는 중이면 놓을 때 다시
  if (r.error) {   // 서버에서 못 맞추면 찍은 점만으로 구한 코트의 모서리를 손잡이로
    const H = curH(); r.handles = H ? (S.half === "near" ? [[0, 0], [W_M, 0]] : [[0, L_M], [W_M, L_M]]).map(c => ({ court: c, px: mapS(H, c) })).filter(q => q.px) : [];
  }
  S.snap = r;
  pts.forEach((q, i) => { q.out = r.outlier === i; });
  S.cpts = S.cpts.filter(q => q.role !== "auto");
  for (const hd of r.handles) if (!S.cpts.some(q => sameC(q.court, hd.court))) S.cpts.push({ court: [...hd.court], px: hd.px.map(v => Math.round(v * 10) / 10), role: "auto" });
  reSel(); applyView(); refit(true);
}
// 되돌리기 (Ctrl+Z): 점을 놓기·끌기·지우기 전 상태를 쌓아 둔다
function pushHist() {
  S.hist = [...(S.hist || []).slice(-40), JSON.stringify({ cpts: S.cpts, clines: S.clines, cmode: S.cmode, half: S.half, hskip: S.hskip, autoIdx: S.autoRes?.idx })];
}
function undo() {
  const h = S.hist?.pop(); if (!h) { toast("되돌릴 게 없어요"); return; }
  const o = JSON.parse(h);
  Object.assign(S, { cpts: o.cpts, clines: o.clines, cmode: o.cmode, half: o.half, hskip: o.hskip || [], sel: null, pick: null, drag: null });
  if (S.autoRes && o.autoIdx != null) S.autoRes.idx = o.autoIdx;
  if (S.cmode === "half") { halfNext(); requestSnap(); } else refit(true);
  applyView(); drawOverlay(); renderPanel();
}
const isPicking = () => !!(S.pick || (S.cmode === "half" && S.htgt));
async function loadLabCourt() {
  try {
    const c = (await api(`/api/lab/${S.vid}`)).config;
    if (!c?.points?.length && !c?.lines?.length) { toast("라벨 데이터에 저장된 코트 설정이 없어요", true); return; }
    S.cpts = (c.points || []).map(q => ({ court: [...q.court], px: [...q.px] })); S.clines = (c.lines || []).map(l => ({ line: l.line.map(q => [...q]), px: l.px.map(q => [...q]) }));
    S.pick = null; S.sel = null; toast(`라벨 데이터의 코트 설정을 불러왔어요 (점 ${S.cpts.length} · 라인 ${S.clines.length})`);
    refit(true);
  } catch (e) { toast(e.message, true); }
}

/* ---------------- 상태 저장 (새로고침해도 이어서) ---------------- */
function saveLocal() {
  if (!S.vid) return;
  const keep = { ts: Date.now() / 1000, frame: S.frame, corners: S.corners, cpts: S.cpts, clines: S.clines, wide: S.wide, inner: S.inner, cmode: S.cmode, half: S.half, autoLineOnly: S.autoLineOnly, assign: S.assign, people: S.people, detFrame: S.detFrame, teams: S.teams, pnames: S.pnames, fmt: S.fmt, resultSetup: S.result?.setup || null, resultDraftTs: S._resultDraftTs || 0, manual: S.man || null, manualDraftTs: S._manualDraftTs || 0, showLines: S.showLines, showPose: S.showPose };
  localStorage.setItem("ss:" + S.vid, JSON.stringify(keep));
}
function loadLocal(vid) { try { return JSON.parse(localStorage.getItem("ss:" + vid) || "null"); } catch { return null; } }
window.addEventListener("pagehide", saveLocal);
function setHash() { history.replaceState(null, "", S.vid ? `#/v/${S.vid}/${S.step === 6 ? "edit" : S.step}` : "#/"); }

/* ---------------- 테마 ---------------- */
const root = document.documentElement;
const savedTheme = localStorage.getItem("ss:theme"); if (savedTheme) root.dataset.theme = savedTheme;
function curTheme() { return root.dataset.theme || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light"); }
function setThemeLabel() { $("#themeLabel").textContent = curTheme() === "dark" ? "다크" : "라이트"; }
$("#themeBtn").onclick = () => { root.dataset.theme = curTheme() === "dark" ? "light" : "dark"; localStorage.setItem("ss:theme", root.dataset.theme); setThemeLabel(); };
setThemeLabel();

async function bindAccount() {
  try {
    const { user } = await api("/api/auth/me");
    if (!user || user.status !== "active") { window.location.replace("/login"); return; }
    S.user = user;
    $("#userChip").textContent = user.display_name;
    $("#userChip").classList.remove("hidden");
    $("#logoutBtn").classList.remove("hidden");
    if (user.role === "admin") { $("#adminLink").classList.remove("hidden"); document.body.classList.add("is-admin"); }
    $("#logoutBtn").onclick = async () => {
      try { await fetch("/auth/logout", { method: "POST" }); window.location.replace("/login"); }
      catch (error) { toast("로그아웃하지 못했어요: " + error.message, true); }
    };
  } catch (error) {
    toast("계정 정보를 불러오지 못했어요: " + error.message, true);
  }
}

let installPrompt = null;
const installBtn = $("#installBtn");
const standalone = matchMedia("(display-mode: standalone)").matches || navigator.standalone === true;
if (matchMedia("(max-width: 640px)").matches && !standalone) installBtn.classList.remove("hidden");
window.addEventListener("beforeinstallprompt", event => {
  event.preventDefault();
  installPrompt = event;
  installBtn.classList.remove("hidden");
});
installBtn.onclick = async () => {
  if (installPrompt) {
    try {
      await installPrompt.prompt();
      const choice = await installPrompt.userChoice;
      if (choice.outcome === "accepted") installBtn.classList.add("hidden");
    } catch (error) {
      toast("앱 설치 창을 열지 못했어요: " + error.message, true);
    } finally {
      installPrompt = null;
    }
  } else if (/iPad|iPhone|iPod/.test(navigator.userAgent)) {
    toast("공유 버튼을 누른 뒤 ‘홈 화면에 추가’를 선택해 주세요.");
  } else {
    toast("앱 설치는 HTTPS 주소에서 지원돼요.", true);
  }
};
window.addEventListener("appinstalled", () => installBtn.classList.add("hidden"));
if ("serviceWorker" in navigator && window.isSecureContext) {
  window.addEventListener("load", () => navigator.serviceWorker.register("/sw.js").catch(error => console.error("Service worker registration failed:", error)));
}

/* ---------------- 헤더 칩 ---------------- */
async function checkHealth() {
  const c = $("#gpuChip");
  try {
    const h = await api("/api/health");
    const gpu = h.providers.includes("CUDAExecutionProvider");
    c.innerHTML = h.ok ? `<span class="dot" style="background:var(--ok)"></span>${gpu ? "GPU 준비됨" : "CPU 모드"}`
      : `<span class="dot" style="background:var(--warn)"></span>모델 파일 없음`;
    c.title = h.ok ? `Detector · Pose 모델 준비됨 (${h.providers[0]})` : "Models 폴더를 확인하세요";
  } catch { c.innerHTML = `<span class="dot" style="background:var(--bad)"></span>서버 연결 안 됨`; }
}
function setVideoChip() {
  const c = $("#videoChip");
  if (!S.meta) { c.classList.add("hidden"); return; }
  const m = S.meta;
  c.classList.remove("hidden"); const mb = $("#modeBtn"); if (mb) { mb.classList.remove("hidden"); mb.onclick = () => goM(1); }
  c.innerHTML = `<span class="dot" style="background:var(--ok)"></span>${esc(m.name)} · ${m.width}×${m.height} · ${Math.round(m.fps)}fps · ${fmtTime(m.duration)}`;
}

/* ---------------- 단계 ---------------- */
function maxStep() {
  if (!S.vid) return 0;
  if (S.result) return 7;
  if (S.config) return 5;
  return 4;
}
function renderStepper() {
  if (S.step === 8) return renderMStepper();
  if (S.step === 0) {   // 시작 화면: 방식은 올린 뒤에 고른다
    $("#stepper").innerHTML = `<button class="step active"><b>1</b>영상 업로드</button><button class="step locked" aria-disabled="true"><b>2</b>방식 고르기</button>
      <div class="step-ph">AI 자동 분석 또는 직접 기록 · 고른 방식에 따라 다음 단계가 달라져요</div>`;
    return;
  }
  const s = $("#stepper"); const mx = maxStep();
  s.classList.toggle("hidden", S.step === 6);
  s.innerHTML = STEP_SHOWN.map((i, k) => { const n = STEPS[i];
    return `<button class="step ${i < S.step ? "done" : ""} ${i === S.step ? "active" : ""} ${i > mx ? "locked" : ""}" data-i="${i}" ${i > mx ? 'aria-disabled="true"' : ""}><b>${i < S.step ? "✓" : k + 1}</b>${n}</button>`; }).join("");
  $$(".step", s).forEach(d => d.onclick = () => { const i = +d.dataset.i; if (i > mx) { toast(i >= 6 ? "분석이 끝나면 결과를 볼 수 있어요" : "앞 단계를 먼저 마쳐 주세요"); return; } go(i); });
}
function go(step) {
  if (step === 4 && S.detFrame >= 0) S.frame = S.detFrame;   // 경기 설정 화면도 선수를 고른 장면으로 (박스가 맞게)
  if (step === 7 && S.step !== 7) { S.move = null; S.hl = null; }   // 점수를 고쳤을 수 있으니 움직임·하이라이트 후보는 다시   // 점수를 고쳤을 수 있으니 움직임(랠리 득점 팀)은 다시 받기
  S.step = step; setHash(); saveLocal();
  if (step === 2) {   // 코트 지정: 아무것도 없으면 자동으로 먼저 찾아 본다
    if (S.cmode === "half") halfNext();
    if (S.cmode === "auto" && !S.cpts.length && !S.clines.length && !S.autoRes && !S.autoBusy) setTimeout(() => autoCourt(true), 0);
  }
  if (S.vid) applyTeamColors(colorSetup());
  if (S.vid) api(`/api/videos/${S.vid}/meta`, { method: "PATCH", json: { step } }).catch(() => { });
  render();
}
function render() {
  renderStepper();
  const v = $("#view");
  stopVideoLoop();
  if (S.step === 0) return renderUpload(v);
  if (S.step === 8) return renderManual(v);   // 방식 고르기 · 직접 기록
  if (S.step <= 4) return renderStage(v);
  if (S.step === 5) return renderAnalyze(v);
  return renderResult(v);
}

/* =========================================================
   0. 업로드 — 코트 모양 드롭존
   ========================================================= */
function courtSVG() {
  const k = 100, L = [];
  for (const [[x1, y1], [x2, y2]] of courtLines()) L.push(`<line class="cl" x1="${x1 * k}" y1="${y1 * k}" x2="${x2 * k}" y2="${y2 * k}"/>`);
  return `<svg viewBox="-8 -8 626 1356" preserveAspectRatio="none" aria-hidden="true">${L.join("")}<line class="net" x1="-8" y1="${NET * k}" x2="618" y2="${NET * k}"/></svg>`;
}
async function renderUpload(v) {
  v.innerHTML = `<main class="wide"><section class="card upload-hero">
    <div>
      <h1 class="display">영상만 올리면<span class="line2">점수는 저절로.</span></h1>
      <p class="lead">복식 경기 영상을 올리고, 점수를 셀 방법을 고르세요. 어느 쪽이든 마지막에 점수판이 합성된 영상을 받아요.</p>
      <div class="up-modes">
        <div class="up-mode ai"><span class="mc-ic ai"><svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="3" y="4" width="18" height="16" rx="2"/><path d="M3 12h18M12 4v16"/><circle cx="7.5" cy="8" r="1.4" fill="currentColor"/><circle cx="16.5" cy="16" r="1.4" fill="currentColor"/></svg></span><div><b>AI 자동 분석</b><span>코트와 선수만 알려 주면 서브를 찾아 점수를 셉니다</span></div></div>
        <div class="up-mode man"><span class="mc-ic man"><svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M8 13V5.5a1.5 1.5 0 0 1 3 0V12"/><path d="M11 11.5V4a1.5 1.5 0 0 1 3 0v7.5"/><path d="M14 11.5V6a1.5 1.5 0 0 1 3 0v8a6 6 0 0 1-6 6h-.5a6 6 0 0 1-4.6-2.2L3.5 14.6a1.6 1.6 0 0 1 2.4-2.1L8 14.5"/></svg></span><div><b>직접 기록 <em>설정 없이 바로</em></b><span>영상을 보며 득점할 때마다 <kbd>A</kbd> <kbd>B</kbd>만 누르면 끝</span></div></div>
      </div>
      <p class="hint-s">영상을 올리면 바로 고를 수 있어요 · 나중에 바꿔도 돼요</p>
      <div class="recent" id="recent"></div>
    </div>
    <div>
      <div class="drop" id="drop" tabindex="0" role="button" aria-label="영상 파일 올리기">
        ${courtSVG()}
        <div class="fill" style="height:0"></div>
        <svg class="shuttle" style="top:80%"><use href="#i-shuttle"/></svg>
        <div class="label"><span class="big">영상 놓기</span><span class="small">또는 클릭해서 고르기 · mp4 · mov · 1GB까지</span></div>
      </div>
      <p class="keep-note admin-hide">영상은 가장 최근 1개만 보관돼요. 새 영상을 올리면 이전 영상과 분석 결과가 지워지니, 필요한 영상은 먼저 받아 두세요.</p>
      <input type="file" id="file" accept="video/*,.mp4,.mov,.mkv,.avi,.webm" hidden>
    </div>
  </section></main>
  <nav class="mobile-home-nav" id="homeNav" aria-label="홈 화면 바로가기">
    <button type="button" data-home-scroll="drop" aria-current="true"><span aria-hidden="true">＋</span>영상 올리기</button>
    <button type="button" data-home-scroll="recent"><span aria-hidden="true">▤</span>최근 경기</button>
  </nav>
  <p class="footnote">카메라가 고정된 영상을 가정해요. 파일명은 상관없어요 (서버에는 영문 ID로 저장돼요).</p>`;
  $$("#homeNav button").forEach(button => button.onclick = () => {
    const target = document.getElementById(button.dataset.homeScroll);
    target?.scrollIntoView({ behavior: "smooth", block: "start" });
    $$("#homeNav button").forEach(item => item.setAttribute("aria-current", String(item === button)));
  });
  const drop = $("#drop"), file = $("#file");
  drop.onclick = () => !drop.classList.contains("uploading") && file.click();
  drop.onkeydown = e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); drop.click(); } };
  ["dragenter", "dragover"].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.add("over"); }));
  ["dragleave", "drop"].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.remove("over"); }));
  drop.addEventListener("drop", e => { const f = e.dataTransfer.files[0]; if (f) upload(f); });
  file.onchange = () => file.files[0] && upload(file.files[0]);
  renderRecent();
}
async function renderRecent() {
  const box = $("#recent"); if (!box) return;
  let list = [];
  try { list = await api("/api/videos"); } catch { return; }
  S.recentList = list;
  if (!list.length) { box.innerHTML = ""; return; }
  box.innerHTML = `<h3>이어서 작업하기 <small class="cnt">${list.length}개</small></h3><div class="recent-list${list.length > 5 ? " scroll" : ""}">${list.map(m => `
    <div class="recent-item" data-id="${m.id}" role="button" tabindex="0">
      <img src="/api/videos/${m.id}/thumb" alt="" loading="lazy">
      <div style="min-width:0"><div class="t">${esc(m.name)}</div>
      <div class="m">${fmtTime(m.duration)} · ${m.width}×${m.height} · ${m.mode === "manual" ? "직접 기록" + (m.has_result ? " · 저장됨" : "") : m.has_result ? "AI 분석 완료" : m.mode || (m.step || 0) > 1 ? STEPS[Math.min(m.step || 1, 5)] + " 단계" : "방식 고르기"}</div></div>
      <button class="del" data-del="${m.id}" title="삭제" aria-label="${esc(m.name)} 삭제">✕</button>
    </div>`).join("")}</div>`;
  $$(".recent-item", box).forEach(it => {
    it.onclick = e => { if (e.target.closest(".del")) return; openVideo(it.dataset.id); };
    it.onkeydown = e => { if (e.key === "Enter") openVideo(it.dataset.id); };
  });
  $$(".del", box).forEach(b => b.onclick = async () => {
    if (!confirm("이 영상과 분석 결과를 삭제할까요?")) return;
    await api(`/api/videos/${b.dataset.del}`, { method: "DELETE" }); localStorage.removeItem("ss:" + b.dataset.del); toast("삭제했어요"); renderRecent();
  });
}
const MAX_UPLOAD = 1 << 30;   // 서버 main.MAX_UPLOAD 와 같게
function upload(f) {
  if (f.size > MAX_UPLOAD) { toast(`영상은 1GB까지 올릴 수 있어요 (이 파일은 ${fmtBytes(f.size)})`, true); return; }
  const prev = S.user?.role === "admin" ? [] : (S.recentList || []);
  if (prev.length && !confirm(`새 영상을 올리면 이전 영상 '${prev.map(m => m.name).join("', '")}'과 분석 결과가 지워져요. 받아 둘 영상이 있으면 먼저 받으세요.\n\n계속 올릴까요?`)) return;
  const drop = $("#drop"); drop.classList.add("uploading");
  const fill = $(".fill", drop), sh = $(".shuttle", drop), label = $(".label", drop);
  label.innerHTML = `<span class="big">${esc(f.name)}</span><span class="small">${fmtBytes(f.size)} 올리는 중</span>`;
  const pct = document.createElement("div"); pct.className = "pct"; drop.appendChild(pct);
  const xhr = new XMLHttpRequest();
  xhr.open("POST", "/api/videos");
  xhr.upload.onprogress = e => {
    if (!e.lengthComputable) return;
    const p = e.loaded / e.total;
    fill.style.height = (p * 100) + "%"; sh.style.top = (80 - p * 78) + "%"; pct.textContent = Math.round(p * 100) + "%";
    if (p >= 1) label.innerHTML = `<span class="big">영상 확인 중</span><span class="small">프레임 정보를 읽고 있어요</span>`;
  };
  xhr.onload = () => {
    let j; try { j = JSON.parse(xhr.responseText); } catch { j = {}; }
    if (xhr.status >= 300) { toast(j.detail || (xhr.status === 413 ? "영상은 1GB까지 올릴 수 있어요" : "업로드 실패"), true); renderUpload($("#view")); return; }
    toast(j.removed?.length ? `업로드했어요 · 이전 영상 ${j.removed.length}개를 지웠어요` : "업로드했어요");
    (j.removed || []).forEach(id => { try { localStorage.removeItem("ss:" + id); } catch { } });
    openVideo(j.id, 1);
  };
  xhr.onerror = () => { toast("네트워크 오류로 업로드하지 못했어요", true); renderUpload($("#view")); };
  const fd = new FormData(); fd.append("file", f); xhr.send(fd);
}

async function openVideo(id, step) {
  try {
    const meta = await api(`/api/videos/${id}`);
    Object.assign(S, { vid: id, meta, man: null, mSel: -1, mode: null, suggest: null, result: null, review: null, people: [], detFrame: -1, assign: {}, pnames: {}, move: null, hl: null, hlJob: null, job: null, renderJob: null, selEvent: null, _resultDraftTs: 0, _manualDraftTs: 0,
      cpts: [], clines: [], pick: null, sel: null, drag: null, fit: null, autoRes: null, autoLineOnly: false, snap: null, hist: [], hskip: [], htgt: null });
    S.config = meta.config || null;
    const loc = loadLocal(id);
    const W = meta.width, H = meta.height;
    S.corners = [[W * .3, H * .36], [W * .7, H * .36], [W * .9, H * .92], [W * .1, H * .92]];
    S.frame = Math.round(meta.frames * 0.25);
    if (S.config) { // 서버에 저장된 설정 우선
      const c = S.config;
      S.corners = c.court_corners_px; S.frame = c.ref_frame;
      if (c.points?.length || c.lines?.length) { S.cpts = c.points || []; S.clines = c.lines || []; }
      else if (c.court_corners_px) S.cpts = COURT.map((cc, i) => ({ court: [...cc], px: c.court_corners_px[i] }));   // 예전 꼭짓점 설정
      S.teams = { A: { name: c.teams["1"].name }, B: { name: c.teams["2"].name } };
      S.fmt = { ...S.fmt, ...c.match };
    }
    // 브라우저에 남은 작업은 서버 설정보다 나중 것일 때만 코트를 덮는다 (서버에서 고친 설정이 옛 작업에 가려지지 않게)
    const locCourt = loc && (!S.config || (loc.ts || 0) > (S.config.saved || 0));
    if (loc) {
      S.wide = loc.wide === true ? 1 : (+loc.wide || 0); S.inner = !!loc.inner;
      S.showLines = loc.showLines ?? true; S.showPose = loc.showPose ?? true;
    }
    if (locCourt) {
      S.autoLineOnly = !!loc.autoLineOnly;
      S.assign = loc.assign || {}; S.people = loc.people || [];
      S.detFrame = loc.detFrame ?? -1; S.teams = loc.teams || S.teams; S.pnames = loc.pnames || {}; S.fmt = { ...S.fmt, ...(loc.fmt || {}) };
    } else if (S.config) {
      // 서버 설정의 선수·심판 박스를 그대로 깔아 둔다. 선수 단계에서 다시 찾으면 박스 겹침으로 이어 붙는다
      const c = S.config, add = (box, t, extra = {}) => { const id = "s" + (S.people.length + 1); S.people.push({ id, box, conf: 1, ...extra }); S.assign[id] = t; };
      S.pnames = {};
      [["A", "1"], ["B", "2"]].forEach(([t, k]) => (c.teams[k].bboxes || []).forEach((b, i) => { add(b, t, { court: c.teams[k].court_pos?.[i], side: c.teams[k].side, in_play: true }); const n = c.teams[k].players?.[i]; if (n) S.pnames["s" + S.people.length] = n; }));
      (c.officials || []).forEach(o => add(o.bbox, "R", { court: o.court_pos, in_play: false }));
      if (c.ref_frame != null) S.detFrame = c.ref_frame;   // 저장된 박스는 설정 프레임 기준 (경기 설정 화면에 선수를 그리려면 필요)
    }
    if (locCourt) {
      S.frame = loc.frame ?? S.frame; S.corners = loc.corners || S.corners;
      if (loc.cpts) { S.cpts = loc.cpts; S.clines = loc.clines || []; }
      else if (loc.corners && !S.cpts.length) S.cpts = COURT.map((cc, i) => ({ court: [...cc], px: loc.corners[i] }));   // 예전 꼭짓점 작업 이어받기
    }
    S.half = loc?.half === "far" ? "far" : "near";
    S.cmode = (locCourt && loc.cmode) || (S.cpts.length || S.clines.length ? "free" : "auto");
    if (S.cmode === "half") halfNext();
    refit(true);
    if (meta.has_result) { try { S.result = await api(`/api/videos/${id}/result`); } catch { } }
    if (S.result && loc?.resultSetup && (loc.resultDraftTs || 0) > (S.result.updated || 0)) {
      const fields = ["ours", "ours_row", "scoreboard_scale", "tournament", "event", "division", "colorA", "colorB"];
      const draft = Object.fromEntries(fields.filter(k => k in loc.resultSetup).map(k => [k, loc.resultSetup[k]]));
      const input = S.result.setup.input;
      Object.assign(S.result.setup, draft);
      Object.assign(S.fmt, draft);
      try {
        S.result.setup = await api(`/api/videos/${id}/board`, { method: "PATCH", json: draft });
        if (input) S.result.setup.input = input;
        S._resultDraftTs = 0; saveLocal();
      }
      catch (e) { toast("새로고침 전 작성한 내용은 복구했지만 서버 저장에 실패했어요: " + e.message, true); }
    }
    applyTeamColors(colorSetup());
    const aj = meta.active_jobs?.analyze; if (aj && ["queued", "running"].includes(aj.state)) S.job = aj;
    const rj = meta.active_jobs?.render; if (rj && ["queued", "running"].includes(rj.state)) S.renderJob = rj;
    const pj = meta.active_jobs?.public; S.publicJob = pj && ["queued", "running"].includes(pj.state) ? pj : null;
    const tj = meta.active_jobs?.track; S.trackJob = tj && ["queued", "running"].includes(tj.state) ? tj : null; S.pubPick = false;
    S.players = null; S.pub = { exclude: meta.public?.exclude || [], scoreboard: meta.public?.scoreboard ?? true };
    setVideoChip();
    // 방식: manual(직접 기록) · auto(AI 분석) · 아직 안 고름(새 영상) → 방식 고르기
    S.mode = meta.mode || ((meta.config || meta.has_result || (meta.step || 0) > 1) ? "auto" : null);
    const ms = typeof step === "string" && step.startsWith("m") ? +step.slice(1) : null;
    if (ms != null || S.mode === "manual" || (!S.mode && !S.job)) {
      if (S.mode === "manual") await mLoad();
      goM(ms ?? (S.mode === "manual" ? (meta.mstep || 2) : 1)); return;
    }
    if (typeof step === "string") step = +step;
    go(Math.min(step ?? (S.job ? 5 : S.result ? 7 : (meta.step || 1)), S.job ? 5 : maxStep()) || 1);   // 분석 결과가 있으면 결과 페이지부터
  } catch (e) { toast(e.message, true); S.vid = null; S.meta = null; applyTeamColors(null); setVideoChip(); go(0); }
}

/* =========================================================
   1~4. 영상 위 작업 (프레임 · 코트 · 선수 · 설정)
   ========================================================= */
let svg, imgEl;
function renderStage(v) {
  const m = S.meta, W = m.width, H = m.height;
  v.innerHTML = `<main>
    <section class="card stage-wrap">
      <div class="stage-top"><span class="chip" id="modeChip"></span><span class="chip" id="hintChip">${HINTS[S.step]}</span><span class="spacer"></span><span class="chip hidden" id="detChip"></span></div>
      <div class="stage" id="stage" style="aspect-ratio:${W}/${H}">
        <svg class="scene" id="svg" viewBox="0 0 ${W} ${H}">
          <defs><clipPath id="loupeClip"><circle id="loupeClipC" r="1"/></clipPath></defs>
          <g id="scene"><image id="frameImg" x="0" y="0" width="${W}" height="${H}" preserveAspectRatio="none"/></g>
          <g id="overlay"></g>
          <g id="loupe" class="hidden">
            <circle id="loupeBg" fill="#000"/>
            <g clip-path="url(#loupeClip)"><use id="loupeUse" href="#scene"/><use id="loupeUse2" href="#overlayStatic"/></g>
            <circle id="loupeRing" class="loupe-ring"/><path id="loupeCross" stroke="var(--accent)"/>
          </g>
        </svg>
        <div class="spin"><svg class="shuttle-loader"><use href="#i-shuttle"/></svg></div>
      </div>
      <div class="scrub ${S.step >= 4 ? "hidden" : ""}">
        <button class="fbtn" id="prev10" title="1초 뒤로 (Shift+←)">«</button>
        <button class="fbtn" id="prevF" title="이전 프레임 (←)">‹</button>
        <input type="range" id="frameRange" min="0" max="${m.frames - 1}" value="${S.frame}" aria-label="프레임">
        <button class="fbtn" id="nextF" title="다음 프레임 (→)">›</button>
        <button class="fbtn" id="next10" title="1초 앞으로 (Shift+→)">»</button>
        <span class="num" id="frameNum"></span>
      </div>
      <div class="suggest ${S.step !== 1 ? "hidden" : ""}" id="suggest"></div>
    </section>
    <aside><div class="card panel" id="panel"></div></aside>
  </main>`;
  svg = $("#svg"); imgEl = $("#frameImg");
  applyView();
  bindStage();
  loadFrame(S.frame);
  if (S.step === 1) loadSuggest();
  if (S.step === 3 && S.detFrame !== S.frame) runDetect();
  drawOverlay(); renderPanel();
}

function loadFrame(f) {
  S.frame = clamp(Math.round(f), 0, S.meta.frames - 1);
  const r = $("#frameRange"); if (r) r.value = S.frame;
  const s = S.frame / S.meta.fps;
  const n = $("#frameNum"); if (n) n.textContent = `#${S.frame} · ${fmtTime(s)}`;
  const url = `/api/videos/${S.vid}/frames/${S.frame}`;
  const stage = $("#stage"); stage.classList.add("loading");
  const pre = new Image();
  pre.onload = () => { if (imgEl) imgEl.setAttribute("href", url); stage.classList.remove("loading"); };
  pre.onerror = () => stage.classList.remove("loading");
  pre.src = url;
  $$(".thumb").forEach(t => t.classList.toggle("sel", +t.dataset.f === S.frame));
  saveLocal();
}
let detTimer;
function frameChanged() {
  if (S.step === 3) { clearTimeout(detTimer); detTimer = setTimeout(runDetect, 350); }
}

function bindStage() {
  const fr = $("#frameRange");
  if (fr) {
    fr.oninput = () => loadFrame(+fr.value);
    fr.onchange = frameChanged;
    const fps = Math.round(S.meta.fps);
    $("#prevF").onclick = () => { loadFrame(S.frame - 1); frameChanged(); };
    $("#nextF").onclick = () => { loadFrame(S.frame + 1); frameChanged(); };
    $("#prev10").onclick = () => { loadFrame(S.frame - fps); frameChanged(); };
    $("#next10").onclick = () => { loadFrame(S.frame + fps); frameChanged(); };
  }
  const rpx = p => [Math.round(p.x * 10) / 10, Math.round(p.y * 10) / 10];
  svg.addEventListener("pointerdown", e => {   // 도면에서 고른 상태면 영상 클릭 = 찍기 (점은 한 번, 라인은 Esc까지 계속)
    if (S.step !== 2) return;
    if (S.cmode === "half" && S.htgt && !S.pick) { e.preventDefault(); halfPlace(rpx(svgPoint(e)), e); return; }
    if (!S.pick) return;
    placeCourt(rpx(svgPoint(e)));
  });
  svg.addEventListener("pointermove", e => {
    if (S.step !== 2) return;
    const p = svgPoint(e);
    if (S.drag) {
      const px = rpx(p);
      if (S.drag.kind === "p") S.cpts[S.drag.i].px = px; else S.clines[S.drag.i].px[S.drag.j] = px;
      drawOverlay(); showLoupe(px); refit();
    } else if (isPicking()) showLoupe([p.x, p.y]);
  });
  svg.addEventListener("pointerleave", () => { if (!S.drag) $("#loupe").classList.add("hidden"); });
  const end = () => {
    if (!S.drag) return;
    const d = S.drag, moved = d.kind === "p" ? S.cpts[d.i] : null; S.drag = null;
    if (!isPicking()) $("#loupe").classList.add("hidden");
    if (S.cmode === "half" && moved && !moved.role) requestSnap(); else refit(true);
    drawOverlay(); renderPanel(); saveLocal();
  };
  svg.addEventListener("pointerup", end); svg.addEventListener("pointercancel", end);
}
function svgPoint(evt) { const p = svg.createSVGPoint(); p.x = evt.clientX; p.y = evt.clientY; return p.matrixTransform(svg.getScreenCTM().inverse()); }
const U = () => S.meta.width / 1600; // 화면 단위 배율
// 화면 밖 여백을 켜면 화면 전체가 줄어든다 → 확대경 · 표시 크기를 그만큼 키워 화면에서 같은 크기 · 같은 확대로
const viewScale = () => { const p = stagePad(); return (S.meta.width + 2 * p.x) / S.meta.width; };

function showLoupe([px, py]) {
  const vs = viewScale(), u = U() * vs, Z = 3 * vs, R = 80 * u, pad = stagePad();
  const x0 = -pad.x, y0 = -pad.y, x1 = S.meta.width + pad.x;   // 여백까지 포함한 보이는 범위
  let lx = px, ly = py - 140 * u; if (ly < y0 + R + 6) ly = py + 140 * u;
  lx = clamp(lx, x0 + R + 4, x1 - R - 4);
  $("#loupe").classList.remove("hidden");
  for (const id of ["loupeBg", "loupeRing"]) { const c = $("#" + id); c.setAttribute("cx", lx); c.setAttribute("cy", ly); c.setAttribute("r", R); }
  $("#loupeRing").setAttribute("stroke-width", 4 * u);
  const c = $("#loupeClipC"); c.setAttribute("cx", lx); c.setAttribute("cy", ly); c.setAttribute("r", R);
  const tr = `translate(${lx} ${ly}) scale(${Z}) translate(${-px} ${-py})`;
  $("#loupeUse").setAttribute("transform", tr); $("#loupeUse2").setAttribute("transform", tr);
  const k = 14 * u; $("#loupeCross").setAttribute("d", `M${lx - k},${ly}H${lx + k}M${lx},${ly - k}V${ly + k}`); $("#loupeCross").setAttribute("stroke-width", 1.5 * u);
}

function drawOverlay() {
  const g = $("#overlay"); if (!g) return; g.innerHTML = "";
  const u = U();
  const stat = el("g", { id: "overlayStatic" }, g);
  if (S.step === 2) { drawCourtStep(g, stat, u * viewScale()); return; }
  if (S.step === 3 || S.step === 4) {   // 경기 설정도 선수 선택 화면 그대로 (코트 선 · 네트)
    const ok = convex(S.corners);
    if (ok) {
      const H = homography(COURT, S.corners);
      for (const [a, b] of courtLines()) { const [p, q] = [map(H, a), map(H, b)]; el("line", { x1: p[0], y1: p[1], x2: q[0], y2: q[1], class: "preview-line", "stroke-width": 1.4 * u, opacity: .45 }, stat); }
      const n1 = map(H, [0, NET]), n2 = map(H, [W_M, NET]); el("line", { x1: n1[0], y1: n1[1], x2: n2[0], y2: n2[1], class: "net-line", "stroke-width": 3 * u }, stat);
    }
  }
  if (S.step === 3) drawPeople(g);
  if (S.step === 4 && S.detFrame >= 0 && S.frame === S.detFrame) drawPeople(g, true);   // 선수 선택 때 그 화면 그대로 (모든 사람 · 색 · 이름표 · 자세), 누를 수만 없게
  if (S.step === 4 && S.fmt.scoreboard) {
    drawScoreboard(g, { score: { A: S.fmt.scoreA, B: S.fmt.scoreB }, server: S.fmt.first, game: S.fmt.game }, setupNow(), u);
  }
}

// 반코트 h 안의 코트 라인 조각들 (세로 라인은 네트에서 자름)
function halfLines(h) {
  const [y0, y1] = h === "near" ? [NET, L_M] : [0, NET], out = [];
  for (const [a, b] of courtLines()) {
    const lo = Math.max(y0, Math.min(a[1], b[1])), hi = Math.min(y1, Math.max(a[1], b[1]));
    if (a[1] === b[1]) { if (a[1] >= y0 - 1e-6 && a[1] <= y1 + 1e-6) out.push([a, b]); }
    else if (hi - lo > 1e-6) out.push([[a[0], lo], [b[0], hi]]);
  }
  return out;
}
// 코트 단계: 맞춘 코트 라인 + 찍은 점(연두 원 · 계산 위치까지 오차 선) + 라인 위 점(하늘색 네모)
// 반코트 모드: 찍은 반코트 = 연두, 반대편 = 주황(확인할 곳) + 주황 손잡이(끌어서 맞추기) + 다음에 찍을 곳 예상 위치
function drawCourtStep(g, stat, u) {
  const H = curH(), W = S.meta.width, Hh = S.meta.height, half = S.cmode === "half";
  if (S.wide || wideNeeded()) el("rect", { x: 0, y: 0, width: W, height: Hh, class: "frame-edge", "stroke-width": 3 * u }, stat);
  if (H && S.showLines) {
    if (half) {
      for (const ln of halfLines(S.half)) segLine(stat, H, ln, { class: "preview-line", "stroke-width": 2.2 * u });
      for (const ln of halfLines(S.half === "near" ? "far" : "near")) segLine(stat, H, ln, { class: "opp-line", "stroke-width": 2.6 * u });
    } else for (const ln of courtLines()) segLine(stat, H, ln, { class: "preview-line", "stroke-width": 2.2 * u });
    segLine(stat, H, [[0, NET], [W_M, NET]], { class: "net-line", "stroke-width": 3 * u });
  }
  if (half && H && S.htgt) {   // 다음에 찍을 교차점의 예상 위치 (점선 원)
    const q = mapS(H, S.htgt);
    if (q && q[0] > -W && q[0] < 2 * W && q[1] > -Hh && q[1] < 2 * Hh) {
      const gh = el("g", { class: "ghost-pt" }, g);
      el("circle", { cx: q[0], cy: q[1], r: 18 * u, "stroke-width": 2.5 * u, "stroke-dasharray": `${6 * u} ${5 * u}` }, gh);
      const t = el("text", { x: q[0] + 24 * u, y: q[1] + 7 * u, "font-size": 19 * u }, gh); t.textContent = "다음 점 · 이쯤?";
    }
  }
  const gl = goodLines();
  S.clines.forEach((ln, li) => {
    const on = (S.pick?.kind === "l" && sameL(LINE_CATALOG[S.pick.i].l, ln.line)) || (S.sel?.kind === "l" && S.sel.i === li);
    if (H) segLine(g, H, ln.line, { class: "cl-fit" + (on ? " on" : ""), "stroke-width": (on ? 5 : 3) * u });
    ln.px.forEach((q, j) => {
      const m = el("g", { class: "lpm" + (S.sel?.kind === "l" && S.sel.i === li && S.sel.j === j ? " sel" : "") }, g);
      el("rect", { x: q[0] - 11 * u, y: q[1] - 11 * u, width: 22 * u, height: 22 * u, rx: 4 * u, "stroke-width": 3 * u }, m);
      m.addEventListener("pointerdown", e => { e.stopPropagation(); pushHist(); S.drag = { kind: "l", i: li, j }; S.sel = { kind: "l", i: li, j }; svg.setPointerCapture(e.pointerId); showLoupe(q); drawOverlay(); renderPanel(); });
    });
    const q = ln.px[ln.px.length - 1];
    if (q && S.cmode === "free") {
      const er = S.fit?.line_errors?.[gl.indexOf(ln)];
      const t = el("text", { x: q[0] + 14 * u, y: q[1] + 26 * u, "font-size": 20 * u, class: "lbl-l" }, g);
      t.textContent = `L${li + 1}${er != null ? ` · ${er.toFixed(1)}px` : ln.px.length < 2 ? " · 1곳 더" : ""}`;
    }
  });
  S.cpts.forEach((p, i) => {
    const sel = S.sel?.kind === "p" && S.sel.i === i, er = S.fit?.errors?.[i];
    const dm = S.drag?.kind === "p" ? S.cpts[S.drag.i] : null, stale = half && p.role === "auto" && dm && !dm.role;
    const m = el("g", { class: (p.role ? "hnd" + (p.role === "adj" ? " adj" : "") + (stale ? " stale" : "") : "ptm" + (p.out ? " out" : "")) + (sel ? " sel" : "") }, g);
    const q = H && mapS(H, p.court);
    if (q && p.out) {   // 코트 모양으로 보면 이 점이 있어야 할 자리
      el("circle", { cx: q[0], cy: q[1], r: 16 * u, class: "want", "stroke-width": 2.5 * u, "stroke-dasharray": `${5 * u} ${4 * u}` }, m);
    }
    if (q && !p.role) el("line", { x1: p.px[0], y1: p.px[1], x2: q[0], y2: q[1], "stroke-width": 2 * u }, m);
    el("circle", { cx: p.px[0], cy: p.px[1], r: (p.role ? 34 : 16) * u, class: "grab" }, m);   // 잡기 쉬운 넓은 투명 영역
    if (p.role) {   // 반대편 손잡이: 마름모
      const r = 20 * u;
      el("path", { d: `M${p.px[0]},${p.px[1] - r}L${p.px[0] + r},${p.px[1]}L${p.px[0]},${p.px[1] + r}L${p.px[0] - r},${p.px[1]}Z`, "stroke-width": 3 * u }, m);
      el("circle", { cx: p.px[0], cy: p.px[1], r: 2.5 * u, class: "dot" }, m);
      const t = el("text", { x: p.px[0] + 26 * u, y: p.px[1] - 16 * u, "font-size": 24 * u }, m);
      t.textContent = p.role === "adj" ? "고친 모서리" : "끌어서 맞추기";
    } else {
      el("circle", { cx: p.px[0], cy: p.px[1], r: 12 * u, "stroke-width": 3 * u }, m);
      el("circle", { cx: p.px[0], cy: p.px[1], r: 2.2 * u, class: "dot" }, m);
      const t = el("text", { x: p.px[0] + 16 * u, y: p.px[1] - 13 * u, "font-size": 20 * u }, m);
      t.textContent = p.out ? "다른 교차점 같아요" : half || S.cmode === "auto" ? (er != null && er > 10 ? `${er.toFixed(0)}px 어긋남` : "") : `${i + 1}${er != null ? ` · ${er.toFixed(1)}px` : ""}`;
      if (S.cmode !== "free" && (er > 10 || p.out)) t.classList.add("bad");
    }
    m.addEventListener("pointerdown", e => {
      e.stopPropagation(); pushHist();
      if (p.role === "auto") p.role = "adj";
      S.drag = { kind: "p", i }; S.sel = { kind: "p", i }; svg.setPointerCapture(e.pointerId); showLoupe(p.px); drawOverlay(); renderPanel();
    });
  });
  $("#stage")?.classList.toggle("picking", isPicking());
  if (!isPicking() && !S.drag) $("#loupe")?.classList.add("hidden");
}
// 같은 팀 두 선수를 색으로 구분 (선수A = 진한 색 · 선수B = 밝은 색). 순서 = 고른 순서 = 이름 칸 순서
const PLAYER_COLORS = { A: ["#1f5eff", "#36c5ff"], B: ["#e5302a", "#ff8f3a"] };
/* 팀 색: 고른 색은 setup.colorA / colorB (#rrggbb). 안 고르면 기본 파랑/빨강(테마 색) */
const TEAM_PALETTE = [["#2f6ff2", "파랑"], ["#f2553f", "빨강"], ["#1f9d5c", "초록"], ["#ff8a1f", "주황"], ["#8b5cf6", "보라"],
  ["#f5c400", "노랑"], ["#ff5fa2", "분홍"], ["#22b8cf", "하늘"], ["#2a2d31", "검정"], ["#f4f4f4", "흰색"]];
const DEF_TEAM = { A: "#2f6ff2", B: "#f2553f" };
const okHex = c => /^#[0-9a-f]{6}$/i.test(c || "");
const hexRgb = c => [1, 3, 5].map(i => parseInt(c.slice(i, i + 2), 16));
const rgbHex = a => "#" + a.map(v => Math.round(Math.max(0, Math.min(255, v))).toString(16).padStart(2, "0")).join("");
const mixHex = (c, d, w) => { const a = hexRgb(c), b = hexRgb(d); return rgbHex(a.map((v, i) => v + (b[i] - v) * w)); };
const lumHex = c => { const [r, g, b] = hexRgb(c).map(v => { v /= 255; return v <= .03928 ? v / 12.92 : ((v + .055) / 1.055) ** 2.4; }); return .2126 * r + .7152 * g + .0722 * b; };
const inkOn = c => lumHex(c) > .4 ? "#141a16" : "#fff";   // 밝은 색(노랑·흰색) 위 글자는 검게
const colorSetup = () => (S.step >= 5 && S.result?.setup) || S.fmt;   // 설정 단계는 지금 고르는 값, 결과부터는 결과의 값
function teamHex(t, st) { const c = (st || colorSetup())?.["color" + t]; return okHex(c) ? c.toLowerCase() : DEF_TEAM[t]; }
const customTeam = (t, st) => teamHex(t, st) !== DEF_TEAM[t];
function applyTeamColors(st) {   // 화면 전체(--teamA/B)에 반영. 글자용(--teamAtx)은 밝은 색이면 어둡게
  const r = document.documentElement.style;
  ["A", "B"].forEach(t => {
    if (!st || !customTeam(t, st)) { ["", "tx", "ink"].forEach(k => r.removeProperty("--team" + t + k)); return; }
    const c = teamHex(t, st); r.setProperty("--team" + t, c); r.setProperty("--team" + t + "ink", inkOn(c));
    r.setProperty("--team" + t + "tx", lumHex(c) > .4 ? mixHex(c, "#000000", .45) : lumHex(c) < .03 ? "#8a9096" : c);
  });
}
function playerColors(t) {   // [선수A, 선수B]
  if (!customTeam(t)) return PLAYER_COLORS[t];
  const c = teamHex(t); return [c, lumHex(c) > .45 ? mixHex(c, "#000000", .38) : mixHex(c, "#ffffff", .45)];
}
function colorPick(t, st) {   // 팀 색 고르기 (동그라미 10개)
  const cur = teamHex(t, st), other = teamHex(t === "A" ? "B" : "A", st);
  return `<div class="cpick" data-t="${t}" role="radiogroup" aria-label="${t}팀 색">${TEAM_PALETTE.map(([c, n]) =>
    `<button data-c="${c}" class="${c === cur ? "on" : ""} ${c === other ? "taken" : ""}" style="--c:${c}" role="radio" aria-checked="${c === cur}" title="${n}" aria-label="${n}"></button>`).join("")}</div>`;
}
function bindColorPick(root, st, save) {   // save({colorA|colorB}) — 상대 팀과 같은 색은 막음
  $$(".cpick button", root).forEach(b => b.onclick = () => {
    const t = b.closest(".cpick").dataset.t, c = b.dataset.c;
    if (c === teamHex(t === "A" ? "B" : "A", st)) { toast("상대 팀과 다른 색을 골라 주세요", true); return; }
    save({ ["color" + t]: c });
  });
}
function playerSlot(id) {   // → { t, j, color, label } (팀 선수가 아니면 null)
  const t = S.assign[id]; if (t !== "A" && t !== "B") return null;
  const j = Object.keys(S.assign).filter(k => S.assign[k] === t).indexOf(String(id));
  const nmDefault = `${t}팀-선수${"AB"[j] || j + 1}`;
  const pc = playerColors(t);
  return { t, j, color: pc[j] || pc[0], label: S.pnames?.[id] || nmDefault, def: nmDefault };
}
function drawPeople(g, view = false) {   // view: 경기 설정 단계 — 지정한 선수·심판만, 누를 수 없게
  const u = U();
  S.people.forEach(p => {
    const [x1, y1, x2, y2] = p.box; const t = S.assign[p.id], ps = playerSlot(p.id);
    const b = el("g", { class: "pbox" + (t ? " " + t : "") + (p.in_play === false ? " out" : ""), tabindex: 0, role: "button", "aria-label": ps ? ps.label : t === "R" ? "심판" : "사람" }, g);
    const fr = el("rect", { x: x1, y: y1, width: x2 - x1, height: y2 - y1, rx: 8 * u, class: "frame", "stroke-width": (t ? 4 : 2) * u }, b);
    if (ps) { fr.style.stroke = ps.color; fr.style.fill = ps.color + "33"; }
    if (S.showPose && p.kps) {
      const col = ps ? ps.color : t ? `var(--team${t})` : "var(--accent)";
      for (const [a, c] of SKELETON) {
        const A = p.kps[a], C = p.kps[c]; if (A[2] < .3 || C[2] < .3) continue;
        el("line", { x1: A[0], y1: A[1], x2: C[0], y2: C[1], class: "pose-bone", stroke: col, "stroke-width": 2.5 * u }, b);
      }
      p.kps.forEach((k, i) => { if (k[2] >= .3 && i >= 5) el("circle", { cx: k[0], cy: k[1], r: 3 * u, fill: "#fff" }, b); });
    }
    // 이름표는 지정한 사람만 (번호 #id 는 안 보임 — 사람이 많으면 겹쳐서 못 읽음)
    const label = ps ? ps.label : t === "R" ? "심판" : "";
    if (label) {
      const fs = 15 * u, tw = ([...label].reduce((a, ch) => a + (/[가-힣]/.test(ch) ? 16 : 9.6), 0) + 20) * u;
      const tg = el("g", { class: "tag", transform: `translate(${x1},${Math.max(0, y1 - 28 * u)})` }, b);
      el("rect", { width: tw, height: 24 * u, rx: 7 * u, fill: ps ? ps.color : `var(--team${t})` }, tg);
      const tx = el("text", { x: 9 * u, y: 12 * u, "font-size": fs }, tg); tx.textContent = label; if (ps) tx.style.fill = inkOn(ps.color);
    }
    if (view) { b.style.pointerEvents = "none"; return; }
    b.addEventListener("click", () => togglePlayer(p));
    b.addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); togglePlayer(p); } });
  });
}

/* ---------------- 스코어보드 (팀 순서 설정 반영) ---------------- */
function setupNow() { return { ...S.fmt, nameA: S.teams.A.name, nameB: S.teams.B.name }; }
const titleText = st => [String(st.tournament || "").trim(), [st.event, st.division].map(x => String(x || "").trim()).filter(Boolean).join(" ")].filter(Boolean).join(" · ");
function drawScoreboard(g, state, setup, u, popTeam = null) {
  const ours = setup.ours || "A", opp = ours === "A" ? "B" : "A";
  const rows = [opp, ours];
  if (setup.ours_row === "top") rows.reverse();   // 우리 팀을 윗줄로
  const title = [String(setup.tournament || "").trim(), [setup.event, setup.division].map(x => String(x || "").trim()).filter(Boolean).join(" ")].filter(Boolean).join(" · ");
  const titleH = title ? 42 : 8;
  const X = 24 * u, Y = 24 * u, Wd = 380, RH = 58;
  const size = clamp(Number(setup.scoreboard_scale) || 1, .6, 1.6);
  const sb = el("g", { transform: `translate(${X},${Y}) scale(${u * size})` }, g);
  el("rect", { x: 0, y: 0, width: Wd, height: titleH + RH * 2 + 8, rx: 14, class: "sb-bg" }, sb);
  if (title) {
    el("rect", { x: 12, y: 11, width: 5, height: titleH - 22, rx: 3, fill: "var(--accent)" }, sb);
    const hd = el("text", { x: 28, y: titleH / 2, class: "sb-head", "letter-spacing": 0, style: "font-family:'Noto Sans KR',sans-serif" }, sb);
    let label = title;
    hd.textContent = label;
    while ((hd.getComputedTextLength?.() || label.length * 10) > Wd - 44 && label.length > 4) {
      label = label.slice(0, -2) + "…";
      hd.textContent = label;
    }
  }
  const names = { A: setup.nameA, B: setup.nameB };
  rows.forEach((t, i) => {
    const y = titleH + i * RH; const row = el("g", { transform: `translate(0,${y})` }, sb);
    if (i === 1) el("line", { x1: 12, y1: 0, x2: Wd - 12, y2: 0, stroke: "rgba(255,255,255,.10)" }, row);
    const tc = teamHex(t, setup), dark = lumHex(tc) < .03;   // 검정 팀은 테두리로 보이게
    el("rect", { x: 12, y: 10, width: 7, height: RH - 20, rx: 3, fill: `var(--team${t})`, ...(dark ? { stroke: "rgba(255,255,255,.55)", "stroke-width": 1.2 } : {}) }, row);
    let label = names[t] || ("팀 " + t);
    const nmEl = el("text", { x: 32, y: RH / 2, class: "sb-name" }, row);
    nmEl.textContent = label;
    while (label.length > 1 && (nmEl.getComputedTextLength?.() || label.length * 20) > Wd - 182) {
      label = Array.from(label).slice(0, -1).join("");
      nmEl.textContent = label + "…";
    }
    if (state.server === t) {
      const sv = el("g", { transform: `translate(${Wd - 118},${RH / 2})` }, row);
      el("circle", { r: 13, fill: "var(--accent)" }, sv);
      el("path", { d: "M-4,4 L-6,-6 L6,-6 L4,4 Z", fill: "none", stroke: "var(--accent-ink)", "stroke-width": 1.8, "stroke-linejoin": "round" }, sv);
      el("circle", { cy: 5, r: 3, fill: "var(--accent-ink)" }, sv);
    }
    el("rect", { x: Wd - 86, y: 6, width: 74, height: RH - 12, rx: 10, fill: `color-mix(in srgb,var(--team${t}) 85%,#000)`, class: popTeam === t ? "sb-flash" : "", ...(dark ? { stroke: "rgba(255,255,255,.45)", "stroke-width": 1.5 } : {}) }, row);
    const scg = el("g", { transform: `translate(${Wd - 49},${RH / 2})` }, row);
    const sc = el("text", { x: 0, y: 1, class: "sb-score" + (popTeam === t ? " sb-pop" : "") }, scg); sc.textContent = state.score[t];
    if (inkOn(mixHex(tc, "#000000", .15)) !== "#fff" && popTeam !== r.t) sc.style.fill = "#141a16";
  });
}

/* ---------------- 프레임 추천 ---------------- */
async function loadSuggest() {
  const box = $("#suggest"); if (!box) return;
  if (!S.suggest) {
    box.innerHTML = Array.from({ length: 6 }, () => `<div class="thumb skel"></div>`).join("") ;
    try { S.suggest = await api(`/api/videos/${S.vid}/suggest-frames`); }
    catch (e) { box.innerHTML = `<div class="empty">추천 프레임을 못 불러왔어요: ${esc(e.message)}</div>`; return; }
  }
  if (S.step !== 1 || !$("#suggest")) return;
  if (!S.suggest.length) { box.innerHTML = `<div class="empty">추천할 만한 프레임이 없어요. 슬라이더로 직접 골라 주세요.</div>`; return; }
  box.innerHTML = S.suggest.map(s => `<button class="thumb ${s.frame === S.frame ? "sel" : ""}" data-f="${s.frame}" title="#${s.frame}">
    <img src="/api/videos/${S.vid}/frames/${s.frame}?w=300" alt="" loading="lazy"><span>${fmtTime(s.frame / S.meta.fps)}</span>
    <span class="badge ${s.people === 4 ? "" : "low"}">${s.people}명</span></button>`).join("");
  $$(".thumb", box).forEach(t => t.onclick = () => { loadFrame(+t.dataset.f); toast("추천 프레임으로 이동했어요"); });
}

/* ---------------- 선수 검출 ---------------- */
async function runDetect() {
  if (S.step !== 3) return;
  const chip = $("#detChip"); chip.classList.remove("hidden"); chip.className = "chip"; chip.innerHTML = `<span class="dot" style="background:var(--accent)"></span>선수 찾는 중`;
  $("#stage").classList.add("loading"); S.detecting = true;
  const frame = S.frame;
  try {
    const r = await api(`/api/videos/${S.vid}/detect`, { method: "POST", json: { frame, corners: convex(S.corners) ? S.corners : null } });
    if (frame !== S.frame) return;
    // 이전 선택을 박스 IoU로 이어 붙이기
    const old = S.people, oldAssign = S.assign; S.assign = {};
    for (const p of r.people) {
      let best = null, bi = 0;
      for (const o of old) { const v = iou(o.box, p.box); if (v > bi) { bi = v; best = o; } }
      if (best && bi > .3 && oldAssign[best.id]) S.assign[p.id] = oldAssign[best.id];
    }
    S.people = r.people; S.detFrame = frame;
    const inPlay = r.people.filter(p => p.in_play !== false).length;
    chip.className = "chip " + (inPlay >= (S.fmt.mode === "doubles" ? 4 : 2) ? "ok" : "warn");
    chip.innerHTML = `<span class="dot" style="background:currentColor"></span>코트 안 ${inPlay}명 · 전체 ${r.people.length}명`;
    if (!Object.keys(S.assign).length) autoAssign(true);
  } catch (e) { toast("검출 실패: " + e.message, true); chip.classList.add("hidden"); }
  finally { S.detecting = false; $("#stage")?.classList.remove("loading"); drawOverlay(); renderPanel(); saveLocal(); }
}
function iou(a, b) {
  const x1 = Math.max(a[0], b[0]), y1 = Math.max(a[1], b[1]), x2 = Math.min(a[2], b[2]), y2 = Math.min(a[3], b[3]);
  const i = Math.max(0, x2 - x1) * Math.max(0, y2 - y1); return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9);
}
function autoAssign(quiet = false) {
  const per = S.fmt.mode === "doubles" ? 2 : 1;
  const inPlay = S.people.filter(p => p.in_play !== false && p.court);
  const centered = p => Math.abs(p.court[0] - W_M / 2) + Math.max(0, -p.court[1]) + Math.max(0, p.court[1] - L_M);
  const far = inPlay.filter(p => p.side === "far").sort((a, b) => centered(a) - centered(b) || b.conf - a.conf).slice(0, per);
  const near = inPlay.filter(p => p.side === "near").sort((a, b) => centered(a) - centered(b) || b.conf - a.conf).slice(0, per);
  if (!far.length && !near.length) { if (!quiet) toast("코트 안에서 선수를 찾지 못했어요. '다시 찾기'를 누르거나 직접 골라 주세요", true); return; }
  if (!quiet && Object.values(S.assign).some(t => t !== "R") && !confirm("지금 고른 선수를 자동으로 찾은 선수로 바꿀까요?")) return;
  for (const k in S.assign) if (S.assign[k] !== "R") delete S.assign[k];   // 심판 지정은 그대로
  far.forEach(p => S.assign[p.id] = "A"); near.forEach(p => S.assign[p.id] = "B");
  let ref = null;
  if (!Object.values(S.assign).includes("R")) {
    const out = p => p.court && !S.assign[p.id] && p.in_play === false;
    const dx = p => p.court[0] < 0 ? -p.court[0] : p.court[0] - W_M;     // 사이드라인 바깥으로 얼마나
    const cand = S.people.filter(p => out(p) && dx(p) > 0.1 && dx(p) < 3 && Math.abs(p.court[1] - NET) < 4)
      .sort((a, b) => Math.abs(a.court[1] - NET) - Math.abs(b.court[1] - NET));
    if (cand.length) { ref = cand[0]; S.assign[ref.id] = "R"; }
  }
  const full = far.length >= per && near.length >= per;
  S.autoAssigned = full ? "ok" : "part";
  toast(full ? `위쪽 선수를 ${S.teams.A.name}, 아래쪽 선수를 ${S.teams.B.name}로 지정했어요${ref ? ` · 네트 옆 #${ref.id}는 심판으로` : ""}. 틀린 선수만 고치세요`
    : `${S.teams.A.name} ${far.length}/${per}명 · ${S.teams.B.name} ${near.length}/${per}명만 찾았어요. 나머지는 팀을 고르고 선수를 클릭하세요`, !full);
  drawOverlay(); renderPanel(); saveLocal();
}
function togglePlayer(p) {
  S.autoAssigned = null;
  const cur = S.assign[p.id];
  if (cur === S.activeTeam) delete S.assign[p.id];
  else {
    const max = S.activeTeam === "R" ? 6 : S.fmt.mode === "doubles" ? 2 : 1;
    if (Object.values(S.assign).filter(t => t === S.activeTeam).length >= max) { toast(`${S.activeTeam === "R" ? "심판" : S.teams[S.activeTeam].name}은 최대 ${max}명이에요`); return; }
    S.assign[p.id] = S.activeTeam;
  }
  drawOverlay(); renderPanel(); saveLocal();
}
function playerChecks() {
  const max = S.fmt.mode === "doubles" ? 2 : 1;
  const by = t => S.people.filter(p => S.assign[p.id] === t);
  const sides = t => [...new Set(by(t).map(p => p.side).filter(Boolean))];
  const cA = by("A").length, cB = by("B").length, sA = sides("A"), sB = sides("B");
  return {
    max, cA, cB,
    okCount: cA === max && cB === max,
    okSame: sA.length <= 1 && sB.length <= 1,
    okSide: sA.length === 1 && sB.length === 1 && sA[0] !== sB[0],
  };
}

/* ---------------- 패널 ---------------- */
function renderPanel() {
  renderPanel0();
  const P = $("#panel"); if (!P || !S.pubPick || S.step < 1 || S.step > 3) return;
  P.insertAdjacentHTML("afterbegin", `<div class="pub-pick"><b>공개용 영상 · 선수 지정</b><span>얼굴을 보일 선수를 영상 내내 따라가려고 코트와 선수를 지정해요. 점수 기록은 그대로예요.</span>
    <button class="link-btn" id="pubPickCancel">‹ 직접 기록 저장 화면으로</button></div>`);
  $("#pubPickCancel").onclick = () => { S.pubPick = false; goM(4); };
  if (S.step === 3 && $("#next")) { $("#next").textContent = "선수 지정 완료 · 선수 추적 시작"; $("#next").onclick = pubPickDone; }
}
// 직접 기록 → 공개용: 코트·선수 설정 저장 후 추적만 돌리고 저장 화면으로
async function pubPickDone() {
  const btn = $("#next"); btn.disabled = true; btn.textContent = "설정 저장 중";
  try {
    const box = id => S.people.find(p => String(p.id) === String(id))?.box;
    const teams = {};
    for (const t of ["A", "B"]) { const ids = Object.keys(S.assign).filter(k => S.assign[k] === t && box(k)); teams[t] = { name: S.teams[t].name, bboxes: ids.map(box), players: ids.map(k => S.pnames?.[k] || "") }; }
    const officials = Object.keys(S.assign).filter(k => S.assign[k] === "R").map(box).filter(Boolean);
    await api(`/api/videos/${S.vid}/config`, { method: "PUT", json: { ref_frame: S.detFrame >= 0 ? S.detFrame : S.frame, corners: S.corners, points: fitPts(), lines: goodLines(), teams, officials, match: { mode: S.fmt.mode } } });
    S.trackJob = await api(`/api/videos/${S.vid}/track`, { method: "POST" });
    S.pubPick = false; S.players = null; S.pub.exclude = []; S.mPubOpen = true;
    toast("선수 추적을 시작했어요. 끝나면 얼굴을 보일 선수를 고를 수 있어요");
    goM(4);
  } catch (e) { toast(e.message, true); btn.disabled = false; btn.textContent = "선수 지정 완료 · 선수 추적 시작"; }
}
/* ---------------- 코트 지정 패널: ① 자동 찾기 → ② 반코트 찍기 → ③ 반대편 확인 ---------------- */
function courtFlow() {
  const hasH = S.cpts.some(q => q.role), st = S.cmode === "auto" ? 1 : hasH ? 3 : 2;
  const li = (k, t) => `<li class="${st === k ? "on" : st > k ? "done" : ""} ${S.cmode === "half" && k === 1 ? "skip" : ""}"><b>${st > k && !(S.cmode === "half" && k === 1) ? "✓" : k}</b>${t}</li>`;
  return `<ol class="cflow">${li(1, "자동 찾기")}${li(2, "반코트 찍기")}${li(3, "반대편 확인")}</ol>`;
}
function courtNextBtn(label = "네, 맞아요 · 다음: 선수 선택") {
  const ok = courtOk(), m = sidesMissing();
  const why = ok ? "" : S.fit?.error ? S.fit.error : !S.fit ? "코트가 아직 정해지지 않았어요"
    : m.length ? `${m.map(x => x.nm).join(", ")}이(가) 안 정해졌어요` : S.fit.mean_err > 12 ? "점끼리 잘 안 맞아요 (어긋난 점을 끌어서 고쳐 주세요)" : "";
  return `<button class="cta" id="next" ${ok ? "" : "disabled"}>${label}</button>${why ? `<p class="next-why">${esc(why)}</p>` : ""}`;
}
function viewOpts() {
  return `<details class="vopts"><summary>보기 설정</summary>
    <div class="toggle-row">화면 밖 여백<div class="seg wide-seg" id="wideSeg">${["끔", "조금", "넓게", "아주 넓게"].map((x, i) => `<button data-v="${i}" class="${(+S.wide || 0) === i ? "on" : ""}">${x}</button>`).join("")}</div></div>
    <div class="toggle-row">코트 라인 보이기<button class="switch ${S.showLines ? "on" : ""}" id="lineSw" role="switch" aria-checked="${S.showLines}" aria-label="코트 라인 보이기"></button></div></details>`;
}
function bindViewOpts() {
  $$("#wideSeg button").forEach(b => b.onclick = () => {
    const v = +b.dataset.v;
    if (v < wideNeeded()) { toast("점이 화면 밖에 있어 더 줄일 수 없어요", true); return; }
    S.wide = v; applyView(); drawOverlay(); renderPanel(); saveLocal();
  });
  $("#lineSw").onclick = () => { S.showLines = !S.showLines; drawOverlay(); renderPanel(); saveLocal(); };
}
// 반코트 도면: 그 반코트의 교차점만. 지금 찍을 곳이 깜빡이고, 눌러서 다른 점을 고를 수 있다
function halfDiagram() {
  const near = S.half === "near", y0 = near ? NET : 0, y1 = near ? L_M : NET, m = .8;
  const done = c => S.cpts.some(q => !q.role && sameC(q.court, c)), sk = new Set(S.hskip || []);
  let h = `<svg class="diag hdiag" id="hdiag" viewBox="${-m} ${y0 - 1.05} ${W_M + 2 * m} ${y1 - y0 + 2.1}" role="group" aria-label="${halfName()} 반코트 도면">
    <rect x="0" y="${y0}" width="${W_M}" height="${y1 - y0}" class="d-court"/>
    <text x="${W_M / 2}" y="${y0 - .45}" class="d-side">${near ? "네트" : "네트 너머 끝"}</text><text x="${W_M / 2}" y="${y1 + .8}" class="d-side">${near ? "카메라 쪽" : "네트"}</text>`;
  for (const [[x1, ya], [x2, yb]] of halfLines(S.half)) h += `<line x1="${x1}" y1="${ya}" x2="${x2}" y2="${yb}" class="d-hl"/>`;
  h += `<line x1="-.45" y1="${NET}" x2="${W_M + .45}" y2="${NET}" class="d-net"/>`;
  halfPts().forEach((c, k) => {
    const cls = [done(c) ? "done" : "", S.htgt && sameC(S.htgt, c) ? "pick" : "", sk.has(ckey(c)) && !done(c) ? "skip" : "", k >= HALF_REC ? "opt" : ""].join(" ");
    const r = k >= HALF_REC ? .2 : .3, nm = cName(c);
    h += `<g class="d-p ${cls}" data-h="${k}" tabindex="0" role="button" aria-label="${nm}"><title>${nm}${done(c) ? " · 찍음 (누르면 다시 찍기)" : ""}</title>
      <circle cx="${c[0]}" cy="${c[1]}" r=".55" class="hit"/><circle cx="${c[0]}" cy="${c[1]}" r="${r}" class="vis"/></g>`;
  });
  return h + "</svg>";
}
function courtPanel(P, chip) {
  const n = halfClicked().length, f = S.fit;
  // 새로고침 뒤: 자동 결과(후보)는 없지만 그때 고른 코트 점·라인은 남아 있다
  const ar = S.autoRes || (S.cmode === "auto" && (S.cpts.length || S.clines.length) ? { sets: [{}], idx: 0, restored: true } : null);
  chip.innerHTML = `<span class="dot" style="background:var(--accent)"></span>${S.cmode === "auto" ? "자동 코트 확인" : S.htgt ? "영상에서 찍는 중" : "반코트 찍기"}`;
  let h = `<h2>코트 지정</h2>${courtFlow()}`;
  if (S.cmode === "auto") {
    if (S.autoBusy) h += `<div class="ask busy"><span class="spin-s" aria-hidden="true"></span><div><b>코트를 자동으로 찾는 중이에요</b><span>몇 초 걸려요</span></div></div>`;
    else if (!ar || ar.err || !ar.sets.length) {
      h += `<div class="ask warn"><div><b>${ar?.err ? "자동으로 찾지 못했어요" : "자동으로 코트를 찾아볼까요?"}</b><span>${ar?.err ? esc(ar.err.replace(/\. 직접 찍어 주세요$/, "")) + ". 반코트를 직접 찍어 주세요." : "이 장면에서 코트 라인을 찾아요."}</span></div></div>
        <button class="cta" id="toHalf">반코트 직접 찍기 · 교차점 4번 클릭부터</button>
        <button class="cta ghost" id="autoRun">${ar?.err ? "자동으로 다시 찾기" : "자동으로 찾기"}</button>`;
    } else {
      const stale = !ar.restored && ar.frame != null && ar.frame !== S.frame;
      if (ar.sets.length > 1) h += `<div class="cands"><span class="lbl">후보</span><div class="seg">${ar.sets.map((_, i) => `<button data-c="${i}" class="${ar.idx === i ? "on" : ""}">${i + 1}${i === 0 ? " · 추천" : ""}</button>`).join("")}</div></div>
        <p class="hint-s">라인이 어긋나 보이면 다른 후보를 눌러 비교해 보세요</p>`;
      const lineOnly = ar.peopleDetection === false || (ar.restored && S.autoLineOnly);
      h += `<div class="ask ${ar.sure || ar.restored ? "" : "warn"}"><div><b>연두 라인이 영상의 코트 라인과 겹치나요?</b>
        <span>${lineOnly ? "선수 감지 모델이 없어 코트 라인만으로 찾았어요. 자동 결과를 확인해 주세요. " : ar.restored ? "앞서 자동으로 찾은 코트예요. " : ar.idx > 0 ? `${ar.idx + 1}번 후보예요. ` : ar.sure ? "자동 검사로는 잘 맞아요. " : "자동 검사로는 확실하지 않아요. "}네트 앞뒤 양쪽 반코트를 모두 확인해 주세요.</span></div></div>
        ${stale ? `<p class="next-why">장면을 바꿨어요. <button class="link-btn" id="autoRun">이 장면에서 다시 찾기</button></p>` : ""}
        ${courtNextBtn()}
        <button class="cta ghost" id="toHalf">아니요 · 반코트를 직접 찍을게요</button>
        <p class="hint-s">조금만 어긋나면 영상의 네모 손잡이를 끌어서 고쳐도 돼요</p>`;
    }
  } else {   // half
    const tg = S.htgt, again = tg && S.cpts.some(q => !q.role && sameC(q.court, tg));
    h += `<div class="seg half-seg" id="halfSeg"><button data-h="near" class="${S.half === "near" ? "on" : ""}">가까운 쪽 반코트</button><button data-h="far" class="${S.half === "far" ? "on" : ""}">먼 쪽 반코트</button></div>
      <p class="hint-s">카메라에 가까운 쪽이 크게 보여 찍기 쉬워요. 가까운 쪽이 화면 아래로 잘렸으면 먼 쪽을 고르세요</p>
      <div class="half-pick">${halfDiagram()}
        <div class="tgt">${tg ? `<span class="lbl">${again ? "다시 찍을 곳" : "지금 찍을 곳"}</span><b class="tgt-nm">${esc(cName(tg))}</b>
            <span class="tgt-how">영상에서 이 교차점을 클릭하세요. <b>누른 채 끌면</b> 확대경을 보며 맞출 수 있어요. 화면 밖이거나 가려졌으면 건너뛰세요</span>
            <button class="icon-btn sm" id="hSkip">안 보여요 · 건너뛰기 <kbd>S</kbd></button>`
          : n >= 4 && halfReady() ? `<span class="lbl">다 찍었어요</span><b class="tgt-nm">${n}개</b><span class="tgt-how">더 찍으려면 도면에서 점을 누르세요. 찍은 점은 영상에서 끌어 고쳐요</span>`
          : `<span class="lbl">점을 고르세요</span><span class="tgt-how">안내한 점이 안 보이면, 도면에서 영상에 보이는 다른 교차점(작은 점)을 눌러 고르세요</span>`}</div></div>
      <div class="hprog"><div class="bar"><i style="width:${Math.min(n / 6, 1) * 100}%"></i></div>
        <span>${n}개 찍음 · ${n < 4 ? `${4 - n}개 더 찍으면 코트 전체가 그려져요` : !halfReady() ? "한 줄 위 점이 많아요. 다른 줄의 점을 찍어 주세요" : n < 6 ? "6개 이상이면 더 정확해요" : "충분해요"}</span></div>`;
    if (n >= 4 && halfReady()) {
      const sn = S.snap, camBad = sn && !sn.error && sn.cam_ok === false;
      h += S.snapBusy ? `<p class="snap-st"><span class="spin-s" aria-hidden="true"></span>${oppName()} 라인을 영상에 맞추는 중…</p>`
        : sn?.snapped ? `<p class="snap-st ok"><i>✓</i>${oppName()} 반코트를 영상의 라인에 자동으로 맞췄어요</p>`
        : sn && !camBad ? `<p class="snap-st"><i>i</i>${oppName()} 라인을 영상에서 또렷이 찾지 못해, 찍은 점으로만 그렸어요</p>` : "";
      if (camBad) h += `<p class="snap-st bad"><i>!</i>찍은 점끼리 잘 안 맞아요. 이름과 다른 교차점을 찍었는지 확인해 주세요</p>`;
      const op = S.cpts.find(q => q.out && !q.role);
      if (op) h += `<div class="snap-st bad out-box"><i>!</i><span><b>${esc(cName(op.court))}</b>이(가) 다른 점들과 맞지 않아요. 다른 교차점을 찍었을 수 있어요.
          영상의 <b>빨간 점선 원</b> 자리로 끌거나 지워 주세요 <button class="icon-btn sm" id="outDel">이 점 지우기</button></span></div>`;
      else { const wm = worstMsg(f, 10); if (wm) h += `<p class="snap-st bad">${wm}</p>`; }
      if (!op && n === 5 && f && !f.error && f.mean_err > 6) h += `<p class="snap-st"><i>i</i>점이 서로 조금 안 맞아요. 하나 더 찍으면 어느 점이 틀렸는지 찾아 드려요</p>`;
      h += `<div class="ask opp"><div><b>주황 라인(${oppName()})도 영상의 코트 라인과 겹치나요?</b>
        <span>어긋나면 영상의 <b class="o">◆ 주황 손잡이</b>를 실제 모서리로 끌어 주세요. 끌면 찍은 점과 함께 다시 맞춰요</span></div></div>
        ${courtNextBtn()}`;
    }
  }
  const canAuto = S.autoRes?.sets?.length && S.cmode === "half";
  h += `<div class="btn-row"><button class="icon-btn sm" id="undo" ${S.hist?.length ? "" : "disabled"} title="Ctrl+Z">되돌리기</button>
      ${S.cmode === "half" ? `<button class="icon-btn sm" id="${canAuto ? "toAuto" : "autoRun"}">${canAuto ? "자동 결과 보기" : "자동으로 찾기"}</button>` : ""}
      <button class="icon-btn sm" id="toFree" title="점·라인을 하나씩 직접 지정 (라벨 코트 불러오기 포함)">고급</button></div>
    ${viewOpts()}`;
  P.innerHTML = h;
  $$(".cands button", P).forEach(b => b.onclick = () => { pushHist(); applyAuto(+b.dataset.c); renderPanel(); saveLocal(); });
  $("#autoRun") && ($("#autoRun").onclick = () => autoCourt(true));
  $("#toHalf") && ($("#toHalf").onclick = () => enterHalf(S.half || "near"));
  $("#toAuto") && ($("#toAuto").onclick = () => { pushHist(); applyAuto(S.autoRes.idx || 0); renderPanel(); saveLocal(); });
  $("#toFree").onclick = () => { S.cmode = "free"; S.cpts.forEach(q => { if (q.role) { q.w = q.w ?? (q.role === "adj" ? 3 : 1); delete q.role; } }); S.htgt = null; drawOverlay(); renderPanel(); saveLocal(); };
  $("#undo").onclick = undo;
  $("#hSkip") && ($("#hSkip").onclick = halfSkip);
  $("#outDel") && ($("#outDel").onclick = () => {
    const i = S.cpts.findIndex(q => q.out && !q.role); if (i < 0) return;
    pushHist(); S.cpts.splice(i, 1); S.sel = null; halfNext(); requestSnap(); drawOverlay(); renderPanel();
  });
  $$("#halfSeg button").forEach(b => b.onclick = () => { if (b.dataset.h !== S.half || S.cmode !== "half") enterHalf(b.dataset.h); });
  $$("#hdiag [data-h]").forEach(g => {
    const pick = () => { const c = halfPts()[+g.dataset.h]; S.hskip = (S.hskip || []).filter(k => k !== ckey(c)); S.htgt = c; S.htgtPinned = true; S.sel = null; drawOverlay(); renderPanel(); };
    g.onclick = pick; g.onkeydown = e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); pick(); } };
  });
  $("#next") && ($("#next").onclick = () => { S.pick = null; S.guide = null; S.htgt = null; S.detFrame = -1; go(3); });
  bindViewOpts();
}
function renderPanel0() {
  const P = $("#panel"), chip = $("#modeChip"); if (!P) return;
  if (S.step === 1) {
    chip.innerHTML = '<span class="dot" style="background:var(--accent)"></span>프레임 선택';
    P.innerHTML = `<h2>프레임 선택</h2><p class="desc">코트 라인이 잘 보이고 선수 ${S.fmt.mode === "doubles" ? 4 : 2}명이 모두 코트 안에 서 있는 장면을 골라 주세요. 서브 직전 장면이 가장 좋아요.</p>
      <ul class="checks">
        <li class="ok"><i>✓</i>네트 기둥과 코트 라인이 잘 보여요 (귀퉁이는 화면 밖이어도 돼요)</li>
        <li class="ok"><i>✓</i>선수끼리 겹치지 않아요</li>
        <li class="ok"><i>✓</i>아래 추천 프레임은 사람 수로 골랐어요</li>
      </ul>
      <button class="cta" id="next">이 프레임으로 · 코트 지정</button>`;
    $("#next").onclick = () => { S.people = []; S.detFrame = -1; go(2); };
  }
  else if (S.step === 2 && S.cmode !== "free") courtPanel(P, chip);
  else if (S.step === 2) {
    const f = S.fit, eq = eqCount(), ok = courtOk(), gl = goodLines();
    chip.innerHTML = `<span class="dot" style="background:${S.pick ? (S.pick.kind === "p" ? "var(--accent)" : "#4fe3ff") : "var(--accent)"}"></span>${S.pick ? "영상에서 찍는 중" : "코트 지정 모드"}`;
    const gd = S.guide != null ? GUIDE[S.guide] : null;
    const msg = gd ? `<span class="gstep">${S.guide + 1} / ${GUIDE.length}</span><b>${gd.kind === "p" ? CATALOG[gd.i].name : LINE_CATALOG[gd.i].name}</b><br>${gd.how}
        <span class="gbtns"><button class="icon-btn sm" id="gSkip">건너뛰기</button><button class="icon-btn sm" id="gStop">그만</button></span>`
      : S.pick?.kind === "p" ? `<b>${CATALOG[S.pick.i].name}</b> · 영상에서 이 자리를 클릭하세요 <kbd>Esc</kbd> 취소`
      : S.pick?.kind === "l" ? `<b>${LINE_CATALOG[S.pick.i].name}</b> · 영상에서 이 라인 위를 클릭하세요. 서로 멀리 2곳 이상 · 다 찍었으면 <kbd>Esc</kbd>`
      : eq < 8 ? "<b>순서대로 찍기</b>를 누르면 라인이 만나는 <b>교차점</b>을 하나씩 안내해요. 영상에서 또렷이 보이는 교차점만 찍고, 안 보이는 건 건너뛰세요. 넓게 퍼진 교차점 5~6개면 충분해요"
      : f?.error ? `<span class="bad-t">${esc(f.error)}</span>`
      : f && f.spare < 2 ? "교차점을 하나 더 찍으면 잘못 찍은 걸 오차로 알아챌 수 있어요"
      : worstMsg(f) || "오차가 큰 점·라인은 끌어서 옮기거나 지우세요";
    const errCls = e => e != null && e > 8 ? "bad-t" : "";
    const items = S.cpts.map((q, i) => { const e = f?.errors?.[i]; return `<li class="${S.sel?.kind === "p" && S.sel.i === i ? "hot" : ""}" data-k="p" data-i="${i}"><span class="n">${i + 1}</span><span class="nm">${esc(cName(q.court))}</span><span class="xy ${errCls(e)}">${e != null ? e.toFixed(1) + "px" : "–"}</span><button class="x" data-del="1" aria-label="${i + 1}번 점 지우기">×</button></li>`; }).join("")
      + S.clines.map((l, i) => { const e = f?.line_errors?.[gl.indexOf(l)]; return `<li class="ln ${S.sel?.kind === "l" && S.sel.i === i ? "hot" : ""}" data-k="l" data-i="${i}"><span class="n">L${i + 1}</span><span class="nm">${esc(lName(l.line))} · ${l.px.length}곳</span><span class="xy ${errCls(e)}">${e != null ? e.toFixed(1) + "px" : l.px.length < 2 ? "1곳 더" : "–"}</span><button class="x" data-del="1" aria-label="L${i + 1} 지우기">×</button></li>`; }).join("");
    const big = f && !f.error ? f.mean_err.toFixed(1) : "–";
    P.innerHTML = `<button class="link-btn back-easy" id="toEasy">‹ 쉬운 방법으로 (자동 · 반코트 찍기)</button><h2>코트 지정 · 고급</h2><p class="desc">도면에서 점이나 라인을 고른 뒤, 영상에서 그 자리를 클릭하세요. 형광 라인이 실제 코트 라인에 겹치면 맞은 거예요.</p>
      <div class="court-pick">${courtDiagram()}
        <div class="fit-stat"><span class="lbl">평균 오차</span><b class="display ${f && !f.error && f.mean_err > 8 ? "warn" : ""}">${big}<small>px</small></b>
          <span class="lbl">식 ${eq} / 8${f && !f.error ? ` · 여유 ${f.spare}` : ""}</span>
          <span class="legend"><i class="lp"></i>교차점 · 1번 클릭</span><span class="legend"><i class="ll"></i>라인 · 2곳 이상</span></div></div>
      ${S.guide == null ? `<button class="cta ${S.cpts.length || S.clines.length ? "ghost " : ""}guide-btn" id="autoCourt" ${S.autoBusy ? "disabled" : ""}>${S.autoBusy ? "코트 찾는 중… (몇 초 걸려요)" : "자동으로 1차 코트 찾기"}</button>` : ""}
      ${S.guide == null ? `<button class="cta ${S.cpts.length || S.clines.length ? "ghost " : ""}guide-btn" id="gStart">${S.cpts.length || S.clines.length ? "빠진 교차점 순서대로 찍기" : "순서대로 찍기 · 교차점"}</button>` : ""}
      <p class="pick-msg">${msg}</p>
      ${items ? `<ul class="corners cp-list">${items}</ul>` : ""}
      <div class="toggle-row">안쪽 라인도 고르기<button class="switch ${S.inner ? "on" : ""}" id="innerSw" role="switch" aria-checked="${S.inner}" aria-label="안쪽 라인도 고르기"></button></div>
      <div class="toggle-row">화면 밖 여백<div class="seg wide-seg" id="wideSeg">${["끔", "조금", "넓게", "아주 넓게"].map((x, i) => `<button data-v="${i}" class="${(+S.wide || 0) === i ? "on" : ""}">${x}</button>`).join("")}</div></div>
      <div class="toggle-row">코트 라인 미리보기<button class="switch ${S.showLines ? "on" : ""}" id="lineSw" role="switch" aria-checked="${S.showLines}" aria-label="코트 라인 미리보기"></button></div>
      <div class="btn-row"><button class="icon-btn sm admin-only" id="labCourt" title="같은 영상의 라벨 데이터 코트 설정(점·라인)을 가져와요">라벨 코트 불러오기</button><button class="icon-btn sm" id="clearCourt">모두 지우기</button></div>
      <ul class="checks" style="margin-top:12px">
        <li class="${eq >= 8 ? "ok" : "bad"}"><i>${eq >= 8 ? "✓" : "!"}</i>점·라인 충분 (식 8개 이상)</li>
        ${(() => { const m = sidesMissing(); return `<li class="${m.length ? "bad" : "ok"}"><i>${m.length ? "!" : "✓"}</i>${m.length ? `안 정해진 쪽: <b>${m.map(x => x.nm).join(", ")}</b> · 그쪽 교차점 2개(또는 라인)를 찍어 주세요` : "바깥 네 면 모두 정해짐"}</li>`; })()}
        <li class="${f && !f.error && f.mean_err <= 8 ? "ok" : "bad"}"><i>${f && !f.error && f.mean_err <= 8 ? "✓" : "!"}</i>평균 오차 8px 이하</li>
        <li class="${f && !f.error && !f.mirrored ? "ok" : "bad"}"><i>${f && !f.error && !f.mirrored ? "✓" : "!"}</i>${f?.mirrored ? "좌우가 뒤집힌 것 같아요 (왼쪽·오른쪽은 카메라에서 볼 때)" : "좌우 방향 맞음"}</li>
      </ul>
      <button class="cta" id="next" ${ok ? "" : "disabled"}>다음 · 선수 선택</button>`;
    bindDiagram();
    $("#toEasy").onclick = () => { if ((S.cpts.length || S.clines.length) && !confirm("찍은 점·라인을 지우고 반코트 찍기로 바꿀까요? (되돌리기로 돌아올 수 있어요)")) return; enterHalf("near"); };
    $("#gStart")?.addEventListener("click", startGuide);
    $("#autoCourt")?.addEventListener("click", () => autoCourt(false));
    $("#gSkip")?.addEventListener("click", skipGuide);
    $("#gStop")?.addEventListener("click", () => { S.guide = null; S.pick = null; drawOverlay(); renderPanel(); });
    $$(".cp-list li", P).forEach(li => li.onclick = e => {
      const k = li.dataset.k, i = +li.dataset.i;
      if (e.target.dataset.del) { (k === "p" ? S.cpts : S.clines).splice(i, 1); S.sel = null; drawOverlay(); renderPanel(); refit(true); return; }
      S.guide = null;
      if (k === "l") { S.pick = { kind: "l", i: LINE_CATALOG.findIndex(c => sameL(c.l, S.clines[i].line)) }; S.sel = { kind: "l", i, j: S.clines[i].px.length - 1 }; }
      else { S.sel = { kind: "p", i }; S.pick = null; }
      drawOverlay(); renderPanel();
    });
    $("#innerSw").onclick = () => { S.inner = !S.inner; renderPanel(); saveLocal(); };
    $$("#wideSeg button").forEach(b => b.onclick = () => {
      const v = +b.dataset.v;
      if (v < wideNeeded()) { toast("찍어 둔 점이 화면 밖에 있어 더 줄일 수 없어요", true); return; }
      S.wide = v; applyView(); drawOverlay(); renderPanel(); saveLocal();
    });
    $("#lineSw").onclick = () => { S.showLines = !S.showLines; drawOverlay(); renderPanel(); saveLocal(); };
    $("#labCourt").onclick = loadLabCourt;
    $("#clearCourt").onclick = () => { if (!S.cpts.length && !S.clines.length) return; if (!confirm("찍은 점·라인을 모두 지울까요?")) return; S.cpts = []; S.clines = []; S.sel = null; S.pick = null; S.guide = null; S.fit = null; drawOverlay(); renderPanel(); saveLocal(); };
    $("#next").onclick = () => { S.pick = null; S.guide = null; S.detFrame = -1; go(3); };
  }
  else if (S.step === 3) {
    const actName = S.activeTeam === "R" ? "심판" : S.teams[S.activeTeam].name;
    chip.innerHTML = `<span class="dot" style="background:var(--team${S.activeTeam})"></span>${esc(actName)} 선택 중`;
    const c = playerChecks();
    const nR = Object.values(S.assign).filter(t => t === "R").length;
    const mem = t => {
      const ids = Object.keys(S.assign).filter(k => S.assign[k] === t);
      let h = ids.map((i, j) => { const ps = playerSlot(i);
        return `<label class="member-row"><span class="member ${t}" style="background:${ps.color}">선수${"AB"[j] || j + 1}</span><input class="pname" data-pid="${i}" value="${esc(S.pnames?.[i] || "")}" placeholder="${ps.def}" maxlength="16" style="border-left:4px solid ${ps.color}" aria-label="${ps.def} 이름"></label>`; }).join("");
      for (let i = ids.length; i < c.max; i++) h += `<span class="member empty">빈 자리</span>`; return h;
    };
    P.innerHTML = `<h2>선수 선택</h2><p class="desc">팀을 고른 뒤 영상에서 선수 박스를 클릭하세요. 다시 클릭하면 해제돼요. 점선 박스는 코트 밖 사람(심판·관중)이에요.</p>
      <button class="cta ${c.okCount && c.okSide ? "ghost " : ""}guide-btn" id="autoBtn" ${S.detecting ? "disabled" : ""}>${S.detecting ? "선수 찾는 중…" : "자동으로 1차 선수 지정"}</button>
      ${S.autoAssigned ? `<p class="desc auto-note ${S.autoAssigned}">${S.autoAssigned === "ok" ? "✓ 자동으로 지정했어요 (위쪽 = 팀 A, 아래쪽 = 팀 B). 틀린 선수만 팀 탭을 고르고 클릭해 고치세요" : "일부만 자동으로 지정했어요. 빈 자리는 팀 탭을 고르고 선수를 클릭하세요"}</p>` : ""}
      <div class="team-tabs">
        <button class="team-tab A ${S.activeTeam === "A" ? "on" : ""}" data-t="A"><div class="t" style="color:var(--teamAtx,var(--teamA))">Team A</div><div class="c">${c.cA}/${c.max}명</div></button>
        <button class="team-tab B ${S.activeTeam === "B" ? "on" : ""}" data-t="B"><div class="t" style="color:var(--teamBtx,var(--teamB))">Team B</div><div class="c">${c.cB}/${c.max}명</div></button>
        <button class="team-tab R ${S.activeTeam === "R" ? "on" : ""}" data-t="R" title="코트 옆 심판·선심. 지정하면 추적이 선수로 잡지 않아요"><div class="t" style="color:var(--teamR)">심판</div><div class="c">${nR}명</div></button>
      </div>
      <div class="team-card A"><input value="${esc(S.teams.A.name)}" data-n="A" maxlength="12" aria-label="팀 A 이름"><div class="members">${mem("A")}</div></div>
      <div class="team-card B"><input value="${esc(S.teams.B.name)}" data-n="B" maxlength="12" aria-label="팀 B 이름"><div class="members">${mem("B")}</div></div>
      <div class="btn-row"><button class="icon-btn sm" id="redetBtn">선수 다시 찾기</button></div>
      <div class="toggle-row">관절(자세) 표시<button class="switch ${S.showPose ? "on" : ""}" id="poseSw" role="switch" aria-checked="${S.showPose}" aria-label="관절 표시"></button></div>
      <ul class="checks" style="margin-top:12px">
        <li class="${c.okCount ? "ok" : "bad"}"><i>${c.okCount ? "✓" : "!"}</i>팀당 ${c.max}명 선택</li>
        <li class="${c.okSame ? "ok" : "bad"}"><i>${c.okSame ? "✓" : "!"}</i>같은 팀은 네트 같은 쪽</li>
        <li class="${c.okSide ? "ok" : "bad"}"><i>${c.okSide ? "✓" : "!"}</i>두 팀이 네트 반대편</li>
        <li class="${nR ? "ok" : "opt"}"><i>${nR ? "✓" : "–"}</i>${nR ? `심판 ${nR}명 지정 · 선수로 잡지 않아요` : "코트 옆 심판이 있으면 <b>심판</b> 탭을 누르고 그 사람을 클릭 (선택)"}</li>
      </ul>
      <button class="cta" id="next" ${c.okCount && c.okSide ? "" : "disabled"}>다음 · 경기 설정</button>`;
    $$(".team-tab", P).forEach(b => b.onclick = () => { S.activeTeam = b.dataset.t; renderPanel(); });
    $$("input.pname", P).forEach(i => i.oninput = () => { S.pnames = S.pnames || {}; S.pnames[i.dataset.pid] = i.value.trim(); saveLocal(); drawOverlay(); });
    $$("input[data-n]", P).forEach(i => i.oninput = () => { S.teams[i.dataset.n].name = i.value.trim() || ("팀 " + i.dataset.n); drawOverlay(); saveLocal(); chip.innerHTML = `<span class="dot" style="background:var(--team${S.activeTeam})"></span>${esc(S.activeTeam === "R" ? "심판" : S.teams[S.activeTeam].name)} 선택 중`; });
    $("#autoBtn").onclick = () => autoAssign(false);
    $("#redetBtn").onclick = runDetect;
    $("#poseSw").onclick = () => { S.showPose = !S.showPose; drawOverlay(); renderPanel(); saveLocal(); };
    $("#next").onclick = () => go(4);
  }
  else if (S.step === 4) {
    chip.innerHTML = '<span class="dot" style="background:var(--court)"></span>경기 설정';
    const f = S.fmt, T = S.teams;
    f.game = 1;   // 경기는 늘 단판 (시작 게임 고르기는 뺌)
    const sb = (t, k) => `<div class="box"><span class="nm" style="color:var(--team${t}tx,var(--team${t}))">${esc(T[t].name)}</span><b>${f[k]}</b>
      <span class="pm"><button data-k="${k}" data-d="1" aria-label="${esc(T[t].name)} 점수 올리기">+</button><button data-k="${k}" data-d="-1" aria-label="${esc(T[t].name)} 점수 내리기">−</button></span></div>`;
    const seg = (g, opts) => `<div class="seg" data-g="${g}">${opts.map(([v, l]) => `<button data-v="${v}" class="${String(f[g]) === String(v) ? "on" : ""}">${esc(l)}</button>`).join("")}</div>`;
    P.innerHTML = `<h2>경기 설정</h2><p class="desc">첫 서브 팀은 영상의 첫 서브 기준이에요. 경기 중간부터 찍은 영상이면 아래에서 시작 점수를 맞춰 주세요.</p>
      <div class="field"><label>우리 팀</label>${seg("ours", [["A", T.A.name], ["B", T.B.name]])}</div>
      <div class="field"><label>팀 색 <small class="opt">유니폼 색에 맞추면 보기 좋아요</small></label>
        ${["A", "B"].map(t => `<div class="cpick-row"><span class="nm" style="color:var(--team${t}tx,var(--team${t}))">${esc(T[t].name)}</span>${colorPick(t, f)}</div>`).join("")}</div>
      <div class="field"><label>첫 서브 팀</label>${seg("first", [["A", T.A.name], ["B", T.B.name]])}</div>
      <div class="field"><label>스코어보드 팀 위치 변경</label>${seg("ours_row", [["top", "우리 팀 위"], ["bottom", "우리 팀 아래"]])}</div>
      ${boardScaleField(f)}
      <div class="field"><label>게임 규칙</label><div class="seg" id="ruleSeg">${[["21", "21점"], ["25", "25점"], ["custom", "직접 입력"]].map(([v, l]) => `<button data-v="${v}" class="${ruleKey(f) === v ? "on" : ""}">${l}</button>`).join("")}</div>
        ${ruleKey(f) === "custom" ? `<div class="rule-in"><input type="number" id="ruleN" min="5" max="50" value="${+f.target > 0 ? +f.target : ""}" placeholder="예: 15" aria-label="경기 점수"><span>점 경기</span>
          <small>${+f.target > 0 ? `${+f.target}점 먼저 · ${+f.target - 1}:${+f.target - 1} 부터 2점 차 · 최대 ${+f.target + 9}점 · ${Math.ceil(+f.target / 2)}점에 코트 교대` : "5~50 사이로 넣어 주세요"}</small></div>` : ""}</div>
      ${titleFields(f)}
      <div class="field"><label>최종 점수 <small class="opt">알면 넣으세요 · 분석이 이 점수에 맞춰요</small></label>
        <div class="fin-row big"><span class="nm" style="color:var(--teamAtx,var(--teamA))">${esc(T.A.name)}</span><input type="number" id="fA" min="0" max="40" value="${f.final?.A ?? ""}" placeholder="-" aria-label="${esc(T.A.name)} 최종 점수">
          <span>:</span><input type="number" id="fB" min="0" max="40" value="${f.final?.B ?? ""}" placeholder="-" aria-label="${esc(T.B.name)} 최종 점수"><span class="nm" style="color:var(--teamBtx,var(--teamB))">${esc(T.B.name)}</span></div></div>
      <details class="field more"${f.scoreA || f.scoreB ? " open" : ""}><summary>경기 중간부터 찍은 영상이면 · 시작 점수</summary>
        <div class="score-in">${sb("A", "scoreA")}<span class="vs">VS</span>${sb("B", "scoreB")}</div></details>
      <div class="field tfield"><label>첫 서브 시각 <small class="opt">알면 · 그 전 장면은 경기 전 준비로 봐요</small></label>
        <div class="t-row"><input class="t-in" id="stIn0" value="${f.start_t != null ? fmtTime(f.start_t) : ""}" placeholder="예: 0:14" aria-label="첫 서브 시각 (분:초)"><button class="icon-btn t-ok" id="stOk0">확인</button></div>
        <p class="t-msg" id="stMsg0"></p></div>
      <div class="field tfield"><label>코트 교대 후 첫 서브 시각 <small class="opt">자동이 틀렸을 때만</small></label>
        <div class="t-row"><input class="t-in" id="swIn" value="${f.switch_manual?.length ? fmtTime(Math.round(f.switch_manual[0] + SW_PAD)) : ""}" placeholder="예: 3:50" aria-label="코트 교대 후 첫 서브 시각 (분:초)"><button class="icon-btn t-ok" id="swOk">확인</button></div>
        <p class="t-msg" id="swMsg"></p></div>
      <div class="toggle-row">스코어보드 미리보기<button class="switch ${f.scoreboard ? "on" : ""}" id="boardSw" role="switch" aria-checked="${f.scoreboard}" aria-label="스코어보드 미리보기"></button></div>
      <button class="cta" id="next">분석 시작</button>`;
    $$(".seg", P).forEach(s => $$("button", s).forEach(b => b.onclick = () => {
      const g = s.dataset.g; f[g] = ["game", "target"].includes(g) ? +b.dataset.v : b.dataset.v; renderPanel(); drawOverlay(); saveLocal();
    }));
    bindColorPick(P, f, upd => { Object.assign(f, upd); applyTeamColors(f); renderPanel(); drawOverlay(); saveLocal(); });
    $$(".pm button", P).forEach(b => b.onclick = () => {
      f[b.dataset.k] = clamp(f[b.dataset.k] + +b.dataset.d, 0, 29); renderPanel();
      const g = $("#overlay"); g.innerHTML = ""; drawScoreboard(g, { score: { A: f.scoreA, B: f.scoreB }, server: f.first, game: f.game }, setupNow(), U(), b.dataset.k.slice(-1)); saveLocal();
    });
    $$("#ruleSeg button").forEach(b => b.onclick = () => {
      const v = b.dataset.v;
      f.target = v === "custom" ? ([21, 25].includes(+f.target) ? 15 : (+f.target || 15)) : +v; f.games_to_win = 1;
      renderPanel(); drawOverlay(); saveLocal();
    });
    $("#ruleN")?.addEventListener("change", e => {
      const n = Math.round(+e.target.value);
      if (!(n >= 5 && n <= 50)) { toast("5~50점 사이로 넣어 주세요", true); e.target.value = f.target || ""; return; }
      f.target = n; f.games_to_win = 1; renderPanel(); drawOverlay(); saveLocal();
    });
    $("#boardSw").onclick = () => { f.scoreboard = !f.scoreboard; renderPanel(); drawOverlay(); saveLocal(); };
    bindBoardScale(P, "boardScale", scale => { f.scoreboard_scale = scale; drawOverlay(); saveLocal(); });
    bindTitleFields(f, (upd, quiet) => { Object.assign(f, upd); saveLocal(); if (!quiet) renderPanel(); drawOverlay(); });
    ["fA", "fB"].forEach(id => $("#" + id).oninput = () => {
      const a = $("#fA").value, b = $("#fB").value;
      f.final = a !== "" && b !== "" ? { A: +a, B: +b } : null; saveLocal();
    });
    const tMsg = (id, html, cls = "") => { const m = $("#" + id); m.innerHTML = html; m.className = "t-msg " + cls; };
    const stShow = () => tMsg("stMsg0", f.start_t != null ? `✓ 첫 서브 <b>${fmtTime(f.start_t)}</b>로 정했어요` : "비우면 자동으로 찾아요", f.start_t != null ? "ok" : "");
    const swShow = () => tMsg("swMsg", f.switch_manual?.length ? `✓ 교대 후 첫 서브 <b>${f.switch_manual.map(t => fmtTime(Math.round(t + SW_PAD))).join(", ")}</b>로 정했어요` : "비우면 선수 옷 색으로 자동으로 찾아요", f.switch_manual?.length ? "ok" : "");
    commitTimes = () => {   // 확인을 안 눌렀어도 분석 시작 때 한 번 더 확인
      const sv = $("#stIn0").value.trim(), t = sv ? parseMSS(sv) : null;
      if (sv && (t == null || !/^\d+:[0-5]\d$/.test(sv))) { tMsg("stMsg0", "분:초로 적어 주세요 (예: 0:14 · 초는 59까지)", "bad"); $("#stIn0").focus(); return false; }
      const out = [], part = $("#swIn").value.trim();   // 단판이라 교대는 한 번
      if (part) {
        const q = parseMSS(part);
        if (q == null || !/^\d+:[0-5]\d$/.test(part)) { tMsg("swMsg", "분:초로 적어 주세요 (예: 3:50 · 초는 59까지)", "bad"); $("#swIn").focus(); return false; }
        out.push(Math.max(0, q - SW_PAD));   // 그 서브보다 조금 앞을 교대 시각으로 (교대는 그 시각 뒤 서브부터)
      }
      f.start_t = t; f.switch_manual = out.sort((a, b) => a - b); saveLocal();
      $("#stIn0").value = t != null ? fmtTime(t) : ""; $("#swIn").value = out.map(x => fmtTime(Math.round(x + SW_PAD))).join(", ");
      stShow(); swShow(); return true;
    };
    stShow(); swShow();
    $("#stOk0").onclick = () => commitTimes() && toast(f.start_t != null ? `첫 서브 ${fmtTime(f.start_t)}로 정했어요` : "첫 서브 시각은 자동으로 찾아요");
    $("#swOk").onclick = () => commitTimes() && toast(f.switch_manual.length ? "코트 교대 후 첫 서브 시각을 정했어요" : "코트 교대는 자동으로 찾아요");
    for (const [id, msg] of [["stIn0", "stMsg0"], ["swIn", "swMsg"]]) {
      $("#" + id).inputMode = "numeric"; $("#" + id).maxLength = 5;
      $("#" + id).oninput = e => {   // 숫자만 쳐도 뒤 두 자리를 초로: 07 → 0:07, 350 → 3:50, 1234 → 12:34
        const d = e.target.value.replace(/\D/g, "").replace(/^0+(?=\d{3})/, "").slice(0, 4);
        e.target.value = d.length >= 2 ? `${+d.slice(0, -2) || 0}:${d.slice(-2)}` : d;
        tMsg(msg, "확인을 눌러야 적용돼요", "pend");
      };
      $("#" + id).onkeydown = e => { if (e.key === "Enter") { e.preventDefault(); $("#" + (id === "stIn0" ? "stOk0" : "swOk")).click(); } };
    }
    $("#next").onclick = () => { if (commitTimes()) startAnalyze(); };
  }
}

async function startAnalyze() {
  if (!(+S.fmt.target >= 5 && +S.fmt.target <= 50)) { toast("게임 규칙의 경기 점수를 넣어 주세요 (5~50)", true); return; }
  const btn = $("#next"); btn.disabled = true; btn.textContent = "설정 저장 중";
  try {
    const box = id => S.people.find(p => String(p.id) === String(id))?.box;
    const teams = {};
    for (const t of ["A", "B"]) { const ids = Object.keys(S.assign).filter(k => S.assign[k] === t && box(k)); teams[t] = { name: S.teams[t].name, bboxes: ids.map(box), players: ids.map(k => S.pnames?.[k] || "") }; }
    const officials = Object.keys(S.assign).filter(k => S.assign[k] === "R").map(box).filter(Boolean);
    const { scoreboard, ...match } = S.fmt;
    S.config = await api(`/api/videos/${S.vid}/config`, { method: "PUT", json: { ref_frame: S.detFrame >= 0 ? S.detFrame : S.frame, corners: S.corners, points: fitPts(), lines: goodLines(), teams, officials, match: { ...match, scoreboard } } });
    if (teams.A.bboxes.length && JSON.stringify(S.config.teams["2"].bboxes) === JSON.stringify(teams.A.bboxes)) {   // 서버가 팀 A = 위 코트로 맞바꿈 → 화면도
      for (const k in S.assign) if (S.assign[k] === "A" || S.assign[k] === "B") S.assign[k] = S.assign[k] === "A" ? "B" : "A";
      S.teams.A.name = S.config.teams["1"].name; S.teams.B.name = S.config.teams["2"].name;
      for (const k of ["first", "ours", "scoreA", "scoreB", "final"]) if (k in S.config.match) S.fmt[k] = S.config.match[k];
      saveLocal(); toast("팀 A는 위 코트(먼 쪽)로 정해져 있어 두 팀을 맞바꿨어요");
    }
    S.job = await api(`/api/videos/${S.vid}/analyze`, { method: "POST" });
    go(5);
  } catch (e) { toast(e.message, true); btn.disabled = false; btn.textContent = "분석 시작"; }
}

/* =========================================================
   5. 분석 진행
   ========================================================= */
let pollTimer;
function renderAnalyze(v) {
  const j = S.job;
  v.innerHTML = `<main class="wide"><section class="card analyze" style="max-width:960px;margin:0 auto;width:100%">
    <div style="display:flex;align-items:flex-end;gap:16px;flex-wrap:wrap">
      <div><h2 class="display" style="margin:0;font-size:34px">${j ? "경기를 읽는 중" : "분석 준비"}</h2>
      <p class="desc" style="margin:4px 0 0;color:var(--muted)">${esc(S.meta.name)} · ${fmtTime(S.meta.duration)}</p></div>
      <div class="spacer"></div><div class="big-pct" id="bigPct">0<small>%</small></div>
    </div>
    <div class="rally" aria-hidden="true"><div class="progress" id="rp" style="width:0"></div><div class="lines"></div><div class="netpost"></div>
      <svg class="bird" id="bird" style="left:4%"><use href="#i-shuttle"/></svg></div>
    <ul class="stage-list" id="stages"></ul>
    <div id="jobErr"></div>
    <div class="btn-row" style="margin:0">
      ${j ? `<button class="icon-btn" id="cancelBtn">분석 취소</button>` : ""}
      <button class="icon-btn" id="backBtn">설정으로 돌아가기</button>
      ${S.result ? `<button class="icon-btn" id="resBtn">이전 결과 편집</button>` : ""}
      ${!j ? `<button class="icon-btn" id="startBtn">분석 시작</button>` : ""}
    </div>
  </section></main>`;
  $("#backBtn").onclick = () => go(4);
  $("#resBtn") && ($("#resBtn").onclick = () => go(7));
  $("#startBtn") && ($("#startBtn").onclick = async () => { try { S.job = await api(`/api/videos/${S.vid}/analyze`, { method: "POST" }); render(); } catch (e) { toast(e.message, true); } });
  $("#cancelBtn") && ($("#cancelBtn").onclick = async () => { if (confirm("분석을 취소할까요?")) await api(`/api/jobs/${S.job.id}/cancel`, { method: "POST" }).catch(() => { }); });
  if (j) { paintJob(j); pollJob(); }
}
function paintJob(j) {
  const p = Math.round(j.progress * 100);
  const big = $("#bigPct"); if (!big) return;
  big.innerHTML = `${p}<small>%</small>`;
  $("#rp").style.width = p + "%"; $("#bird").style.left = clamp(p, 4, 96) + "%";
  $("#stages").innerHTML = j.stages.map((s, i) => `<li class="${s.state}"><i>${s.state === "done" ? "✓" : i + 1}</i>${esc(s.name)}<span class="sub">${esc(s.msg || (s.state === "run" ? Math.round(s.progress * 100) + "%" : ""))}</span></li>`).join("");
  $("#jobErr").innerHTML = j.state === "error" ? `<div class="err-box">분석 중 오류가 났어요.\n${esc(j.error)}</div>` : j.state === "cancelled" ? `<div class="err-box">분석을 취소했어요.</div>` : "";
}
function pollJob() {
  clearTimeout(pollTimer);
  pollTimer = setTimeout(async () => {
    if (!S.job || S.step !== 5) return;
    try {
      const j = await api(`/api/jobs/${S.job.id}`); S.job = j; paintJob(j);
      if (j.state === "done") {
        S.result = await api(`/api/videos/${S.vid}/result`); S.job = null;
        toast(`분석 완료 · 서브 ${S.result.events.length}개를 찾았어요`); go(7); return;
      }
      if (["error", "cancelled"].includes(j.state)) { S.job = null; renderStepper(); const c = $("#cancelBtn"); c && c.remove(); return; }
    } catch (e) { toast(e.message, true); S.job = null; return; }
    pollJob();
  }, 900);
}

/* =========================================================
   6. 결과 — 영상 + 실시간 스코어보드 + 점수 흐름 + 이벤트 수정
   ========================================================= */
let video, rafId, lastStateKey = null;
function stopVideoLoop() { cancelAnimationFrame(rafId); rafId = null; clearTimeout(pollTimer); }

function activeEvents() { return (S.result?.events || []).filter(e => !e.removed && e.server); }
// 마지막 랠리(뒤에 서브 없음)가 끝난 때: 랠리 끝을 따로 찾지 않아 마지막 서브 + 8초 (영상 끝까지)
const LAST_RALLY_S = 8;
function lastRallyEnd(e) { return Math.min(S.meta?.duration || Infinity, e.rally_end > e.t ? e.rally_end : e.t + LAST_RALLY_S); }
// evs[k] 의 점수가 화면에 보이기 시작하는 때 = 직전 서브(evs[k-1])의 랠리가 끝난 때. 모르면 이번 서브 준비(정지 시작)
function scoreAt(evs, k) {
  const e = evs[k], pv = evs[k - 1], ts = e.t_still ?? e.t;
  return pv && pv.rally_end > pv.t && pv.rally_end < ts ? pv.rally_end : ts;
}
function stateAt(t) {
  const st = S.result.setup;
  let s = { score: { A: +st.scoreA || 0, B: +st.scoreB || 0 }, server: st.first || "A", game: +st.game || 1, ev: null, prev: null };
  const evs = activeEvents();
  for (const [k, e] of evs.entries()) {
    if (scoreAt(evs, k) > t + 1e-3) break;
    s = { score: e.score, server: e.server, game: e.game, ev: e, prev: s };
  }
  // 마지막 랠리 득점: 그 랠리가 끝난 뒤엔 최종 점수
  const last = evs[evs.length - 1];
  if (last && s.ev === last && last.won && last.score_after && t >= lastRallyEnd(last))
    s = { score: last.score_after, server: last.won, game: last.game, ev: last, prev: s };
  return s;
}
function renderResult(v) {
  const r = S.result; if (!r) { go(5); return; }
  const m = S.meta;
  v.innerHTML = `<main>
    <section class="card stage-wrap">
      <div class="stage-top">${S.step === 6 ? `<button class="icon-btn sm" id="backRes">← 결과로</button>` : ""}<span class="chip"><span class="dot" style="background:var(--ok)"></span>${S.step === 7 ? "결과" : "점수 수정"}</span><span class="chip" id="hintChip">${HINTS[S.step]}</span></div>
      <div class="player-wrap" style="aspect-ratio:${m.width}/${m.height}">
        <video id="vid" src="/api/videos/${S.vid}/stream?kind=auto" controls playsinline preload="metadata"></video>
        <svg class="ov" id="ov" viewBox="0 0 ${m.width} ${m.height}"></svg>
        <div class="flag" id="flag">확인 필요</div>
      </div>
      ${S.step === 6 ? `<div class="edit-dock" id="editDock"></div><div class="worm" id="worm"></div>`
        : `<div class="seg res-tabs" id="resTabs">${[["report", "경기 리포트"], ["hl", "하이라이트 · 챕터"], ["flow", "점수 흐름"], ["move", "움직임 분석"]].map(([k, l]) => `<button data-r="${k}" class="${(S.resTab || "report") === k ? "on" : ""}">${l}</button>`).join("")}</div>
          <div class="res-pane ${(S.resTab || "report") === "report" ? "" : "hidden"}" data-p="report"><div class="report-dock" id="reportDock"></div></div>
          <div class="res-pane ${S.resTab === "hl" ? "" : "hidden"}" data-p="hl"><div class="hl-dock" id="hlDock"></div></div>
          <div class="res-pane ${S.resTab === "flow" ? "" : "hidden"}" data-p="flow"><div class="flow-stats" id="flowStats"></div><div class="worm" id="worm"></div></div>
          <div class="res-pane ${S.resTab === "move" ? "" : "hidden"}" data-p="move"><div class="move-dock" id="moveDock"></div></div>`}
    </section>
    <aside>
      <div class="card panel" id="rpanel"></div>
    </aside>
  </main>`;
  video = $("#vid");
  video.addEventListener("error", () => { if (!S.meta.has_preview) toast("브라우저가 이 영상 형식을 재생하지 못해요. 잠시 후 변환된 영상으로 다시 열어 주세요", true); });
  $("#backRes")?.addEventListener("click", () => { S.review = null; go(7); });
  lastStateKey = "";   // 새로 그린 영상 위에 스코어보드를 다시 그리게
  $$("#resTabs button").forEach(b => b.onclick = () => { S.resTab = b.dataset.r; $$("#resTabs button").forEach(x => x.classList.toggle("on", x === b)); renderResTab(); });
  renderWorm(); renderRPanel(); loop();
  if (S.step === 7) renderResTab();
  if (S.renderJob) pollRender();
}
function loop() {
  const t = video?.currentTime || 0;
  const st = stateAt(t);
  const key = `${st.score.A}-${st.score.B}-${st.server}-${st.game}`;
  if (key !== lastStateKey) {
    const g = $("#ov"); g.innerHTML = "";
    let pop = null;
    if (st.prev && lastStateKey) { for (const k of ["A", "B"]) if (st.score[k] !== st.prev.score[k]) pop = k; }
    drawScoreboard(g, st, S.result.setup, S.meta.width / 1600, pop);
    lastStateKey = key;
    $("#flag").classList.toggle("show", !!(st.ev && st.ev.flags?.length));
    if (st.ev) $("#flag").textContent = st.ev.flags?.[0] || "";
  }
  markCurrent(t);
  if (S.review?.t != null && video && !video.paused && t > S.review.t + 3) seek(S.review.t - 3, true);
  if (S.step === 6) { const n = $("#mbNow"); if (n) { const tx = `${fmtTime(t)} · 점수 ${st.score.A}:${st.score.B}`; if (n.textContent !== tx) n.textContent = tx; } }
  const head = $("#wormHead");
  if (head && S._worm) { const x = S._worm.x(t); head.setAttribute("x1", x); head.setAttribute("x2", x); }
  if (S.step === 7 && S.resTab === "move" && S.move) drawMinimap(t);
  rafId = requestAnimationFrame(loop);
}
function seek(t, play = false) { if (!video) return; video.currentTime = Math.max(0, t); if (play) video.play().catch(() => { }); }

/* ---------------- 움직임 분석 (GET /api/videos/{id}/movement · app/movement.py) ---------------- */
const PIDS = ["A0", "A1", "B0", "B1"];
const f1 = (v, d = 1) => v == null ? "–" : Number(v).toFixed(d);
async function renderMove(reload = false) {
  const d = $("#moveDock"); if (!d) return;
  if (!S.move || reload) {
    d.innerHTML = `<div class="mv-empty">움직임을 계산하는 중… (처음 한 번만 몇 초 걸려요)</div>`;
    try { S.move = await api(`/api/videos/${S.vid}/movement`); } catch (e) { d.innerHTML = `<div class="mv-empty">${esc(e.message)}</div>`; return; }
  }
  const M = S.move, st = S.result.setup, tn = t => t === "A" ? st.nameA : st.nameB;
  const se = S.result.events.filter(e => !e.removed && e.score_after), sc = se.length ? se[se.length - 1].score_after : (S.result.summary?.score || {});
  const row = pid => { const p = M.players[pid];
    return `<div class="mv-p"><span class="mv-nm" title="${esc(M.names[pid])}">${esc(M.names[pid])}</span>
      <span><b>${p.dist}</b><i>m</i></span><span><b>${f1(p.avg, 2)}</b><i>m/s</i></span><span><b>${f1(p.max)}</b><i>m/s</i></span><span><b>${p.front == null ? "–" : Math.round(p.front * 100)}</b><i>%</i></span></div>`; };
  const card = t => { const ps = PIDS.filter(x => x[0] === t), tot = ps.reduce((a, x) => a + (M.players[x].dist || 0), 0);
    return `<div class="mv-card ${t}"><div class="mv-h"><span class="dot" style="background:var(--team${t})"></span><b>${esc(tn(t))}</b>
      <span class="mv-sc">${sc[t] ?? ""}점${st.ours === t ? " · 우리" : ""}</span><span class="spacer"></span><button class="link-btn mv-edit" data-t="${t}">이름 바꾸기</button></div>
      <div class="mv-p mv-hd"><span>선수</span><span>이동 거리</span><span>평균 속도</span><span>최고 속도</span><span>네트 앞</span></div>
      ${ps.map(row).join("")}
      <div class="mv-tot">팀 합계 <b>${tot}m</b> · 랠리 ${M.rallies.length}개 · 랠리 시간 ${fmtTime(M.players[ps[0]].rally_time || 0)}</div>
      <div class="mv-editor hidden" data-t="${t}">${ps.map((x, j) => `<input data-pid="${x}" value="${esc(M.names[x] === `${t}팀-선수${"AB"[j]}` ? "" : M.names[x])}" placeholder="${t}팀-선수${"AB"[j]}" maxlength="16">`).join("")}<button class="cta sm mv-save" data-t="${t}">저장</button></div></div>`; };
  const warn = M.id_conf != null && M.id_conf < 0.6
    ? `<p class="mv-warn">같은 팀 두 선수를 옷 색으로 잘 구분하지 못했어요 (구분된 서브 ${Math.round(M.id_conf * 100)}%). 개인 값은 서로 바뀌었을 수 있고, 팀 합계는 그대로 맞아요.</p>` : "";
  d.innerHTML = `<div class="mv-top"><b class="display" style="font-size:18px">움직임 분석</b><span class="mv-note">랠리 중 움직임만 · 위치 흔들림 때문에 추정치 · 최고 속도는 상위 2% 값 · 네트 앞 = 네트에서 2.5m 안</span></div>
    ${warn}<div class="mv-cards">${card("A")}${card("B")}</div>
    <div class="mv-row"><div class="mv-map"><div class="mv-sub">실시간 미니맵 <span>영상과 함께 움직여요</span></div><svg id="mvMap" viewBox="-8 -8 77 150"></svg></div>
      <div class="mv-bars"><div class="mv-sub">랠리별 움직임 <span>막대 = 팀 이동 거리 · 아래 점 = 득점 팀 · 누르면 그 랠리로</span></div><svg id="mvBars" preserveAspectRatio="none"></svg></div></div>`;
  $$(".mv-edit", d).forEach(b => b.onclick = () => $(`.mv-editor[data-t="${b.dataset.t}"]`, d).classList.toggle("hidden"));
  $$(".mv-save", d).forEach(b => b.onclick = async () => {
    const body = { A: [], B: [] };
    for (const t of ["A", "B"]) body[t] = PIDS.filter(x => x[0] === t).map(x => { const i = $(`.mv-editor input[data-pid="${x}"]`, d); return i ? i.value.trim() : ""; });
    try { const r = await api(`/api/videos/${S.vid}/players`, { method: "PATCH", json: body }); S.move.names = r.names; renderMove(); toast("선수 이름을 바꿨어요"); }
    catch (e) { toast(e.message, true); }
  });
  drawMapCourt(); drawRallyBars();
}
function drawMapCourt() {
  const g = $("#mvMap"); if (!g) return;
  const L = (x1, y1, x2, y2, c = "rgba(255,255,255,.75)", w = .5) => `<line x1="${x1 * 10}" y1="${y1 * 10}" x2="${x2 * 10}" y2="${y2 * 10}" stroke="${c}" stroke-width="${w}"/>`;
  let h = `<rect x="0" y="0" width="61" height="134" rx="1.5" fill="var(--court, #1f6b47)"/>`;
  h += `<rect x="0" y="0" width="61" height="134" fill="none" stroke="rgba(255,255,255,.8)" stroke-width=".7"/>`;
  h += L(.46, 0, .46, 13.4) + L(5.64, 0, 5.64, 13.4) + L(0, .76, 6.1, .76) + L(0, 12.64, 6.1, 12.64) + L(0, 4.72, 6.1, 4.72) + L(0, 8.68, 6.1, 8.68)
     + L(3.05, 0, 3.05, 4.72) + L(3.05, 8.68, 3.05, 13.4) + L(-0.3, 6.7, 6.4, 6.7, "#ff7ac6", 1.4);
  h += `<text x="30.5" y="141" font-size="5" fill="var(--muted)" text-anchor="middle">카메라 쪽</text>`;
  for (const pid of PIDS) h += `<polyline id="mvTr${pid}" fill="none" stroke="var(--team${pid[0]})" stroke-width="1" opacity=".55"/>
    <g id="mvP${pid}" class="hidden"><circle r="4" fill="var(--team${pid[0]})" stroke="#fff" stroke-width=".7"/><text y="1.3" font-size="3.6" text-anchor="middle" fill="#fff" font-weight="700">${esc(mapLabel(pid))}</text><title>${esc(S.move.names[pid])}</title></g>`;
  g.innerHTML = h; S._mvIdx = -1;
}
function mapLabel(pid) {   // 기본 이름이면 A1·A2, 직접 지은 이름이면 앞 두 글자
  const n = S.move.names[pid] || "", j = +pid[1];
  return n === `${pid[0]}팀-선수${"AB"[j]}` ? `${pid[0]}${j + 1}` : n.slice(0, 2);
}
function drawMinimap(t) {
  const M = S.move, T = M.map.t; if (!T.length || !$("#mvMap")) return;
  let lo = 0, hi = T.length - 1; while (lo < hi) { const mid = (lo + hi + 1) >> 1; if (T[mid] <= t) lo = mid; else hi = mid - 1; }
  if (lo === S._mvIdx) return; S._mvIdx = lo;
  for (const pid of PIDS) {
    const P = M.map.pos[pid], q = P[lo], g = $("#mvP" + pid);
    if (!g) continue;
    g.classList.toggle("hidden", !q);
    if (q) g.setAttribute("transform", `translate(${q[0] * 10},${q[1] * 10})`);
    const pts = []; for (let i = Math.max(0, lo - 10); i <= lo; i++) if (P[i]) pts.push(`${P[i][0] * 10},${P[i][1] * 10}`);
    $("#mvTr" + pid).setAttribute("points", pts.join(" "));
  }
}
function drawRallyBars() {
  const g = $("#mvBars"); if (!g) return;
  const R = S.move.rallies; if (!R.length) { g.outerHTML = `<div class="mv-empty">랠리 끝 정보가 없어요</div>`; return; }
  const W = Math.max(600, R.length * 24), H = 150, bw = W / R.length;
  const tot = r => ({ A: (r.dist.A0 || 0) + (r.dist.A1 || 0), B: (r.dist.B0 || 0) + (r.dist.B1 || 0) });
  const mx = Math.max(1, ...R.map(r => Math.max(tot(r).A, tot(r).B)));
  const st = S.result.setup, tn = t => t === "A" ? st.nameA : st.nameB;
  g.setAttribute("viewBox", `0 0 ${W} ${H}`);
  let h = "", best = 0;
  R.forEach((r, i) => { const x = i * bw, v = tot(r), ha = v.A / mx * 105, hb = v.B / mx * 105;
    if (v.A + v.B > tot(R[best]).A + tot(R[best]).B) best = i;
    const tip = `랠리 ${r.n} · ${fmtTime(r.t0)} ~ ${fmtTime(r.t1)} (${(r.t1 - r.t0).toFixed(1)}초) · ${tn("A")} ${Math.round(v.A)}m · ${tn("B")} ${Math.round(v.B)}m · ${r.won ? tn(r.won) + " 득점" : ""}`;
    h += `<g class="mv-bar" data-t="${r.t0}"><rect x="${x}" y="0" width="${bw}" height="${H}" fill="transparent"/><title>${esc(tip)}</title>
      <rect x="${x + bw * .14}" y="${118 - ha}" width="${bw * .34}" height="${ha}" rx="1.5" fill="var(--teamA)"/>
      <rect x="${x + bw * .52}" y="${118 - hb}" width="${bw * .34}" height="${hb}" rx="1.5" fill="var(--teamB)"/>
      ${r.won ? `<circle cx="${x + bw / 2}" cy="128" r="3.2" fill="var(--team${r.won})"/>` : ""}
      ${(r.n % 5 === 0 || r.n === 1) ? `<text x="${x + bw / 2}" y="146" font-size="10" fill="var(--muted)" text-anchor="middle">${r.n}</text>` : ""}</g>`; });
  const b = R[best], bv = tot(b);
  const bx = best * bw + bw / 2, anc = bx < W * 0.15 ? "start" : bx > W * 0.85 ? "end" : "middle";
  h += `<text x="${anc === "start" ? best * bw : anc === "end" ? (best + 1) * bw : bx}" y="${Math.max(10, 112 - Math.max(bv.A, bv.B) / mx * 105)}" font-size="10" fill="var(--accent, #c8f04a)" text-anchor="${anc}">가장 많이 뛴 랠리 · ${(b.t1 - b.t0).toFixed(0)}초</text>`;
  g.innerHTML = h;
  $$(".mv-bar", g).forEach(el => el.onclick = () => seek(+el.dataset.t - 1, true));
}

/* ---------------- 결과 페이지 탭 (경기 리포트 · 점수 흐름 · 움직임 분석) ---------------- */
function renderResTab() {
  const tab = S.resTab || "report";
  $$(".res-pane").forEach(p => p.classList.toggle("hidden", p.dataset.p !== tab));
  if (tab === "report") renderReport();
  else if (tab === "hl") renderHighlights();
  else if (tab === "flow") { renderWorm(); renderFlowStats(); }
  else renderMove();
}
// 경기 흐름 수치: 랠리(서브 ~ 랠리 끝)와 득점 팀, 연속 득점, 리드 변경
function matchStats() {
  const r = S.result, st = r.setup;
  const live = r.events.filter(e => !e.removed && !e.skipped && e.server && e.kind !== "point").sort((a, b) => a.t - b.t);
  const rallies = live.map((e, k) => {
    const nx = live[k + 1];
    const known = e.rally_end > e.t;   // 랠리 끝을 모르면 길이 계산(최장·평균)에서 뺀다 (쉬는 시간이 섞임)
    const t1 = known ? e.rally_end : nx ? (nx.t_still ?? nx.t) - 1 : e.t + LAST_RALLY_S;
    return { t0: e.t, t1, won: nx ? nx.server : e.won || null, known };
  }).filter(x => x.won);
  const sc = { A: +(st.scoreA || 0), B: +(st.scoreB || 0) };
  let lead = 0, leadChanges = 0, ties = 0, maxLead = { team: null, n: 0 }, run = { team: null, n: 0, t0: 0, t1: 0 }, best = { ...run };
  const runs = [];
  for (const x of rallies) {
    sc[x.won]++;
    const d = sc.A - sc.B, l = Math.sign(d);
    if (l !== 0 && lead !== 0 && l !== lead) leadChanges++;
    if (l !== 0) lead = l; else ties++;
    if (Math.abs(d) > maxLead.n) maxLead = { team: d > 0 ? "A" : "B", n: Math.abs(d) };
    if (run.team === x.won) { run.n++; run.t1 = x.t1; } else { if (run.n >= 3) runs.push({ ...run }); run = { team: x.won, n: 1, t0: x.t0, t1: x.t1 }; }
    if (run.n > best.n) best = { ...run };
  }
  if (run.n >= 3) runs.push({ ...run });
  const kr = rallies.filter(x => x.known && x.t1 > x.t0), lens = kr.map(x => x.t1 - x.t0);
  const li = lens.length ? lens.indexOf(Math.max(...lens)) : -1;
  return { rallies, final: sc, leadChanges, ties, maxLead, best, runs,
    longest: li >= 0 ? { len: lens[li], t0: kr[li].t0, won: kr[li].won } : null,
    avg: lens.length ? lens.reduce((a, b) => a + b, 0) / lens.length : 0,
    duration: rallies.length ? rallies[rallies.length - 1].t1 - rallies[0].t0 : 0 };
}
function renderFlowStats() {
  const d = $("#flowStats"); if (!d || !S.result) return;
  const m = matchStats(), st = S.result.setup, nm = t => esc(t === "A" ? st.nameA : st.nameB);
  const chip = (k, v, sub = "") => `<div class="fs-k"><span>${k}</span><b>${v}</b>${sub ? `<i>${sub}</i>` : ""}</div>`;
  d.innerHTML = `<div class="fs-row">
      ${chip("최다 연속 득점", m.best.n ? `<em class="t${m.best.team}">${nm(m.best.team)}</em> ${m.best.n}점` : "–", m.best.n ? `${fmtTime(m.best.t0)} ~ ${fmtTime(m.best.t1)}` : "")}
      ${chip("리드 변경", `${m.leadChanges}회`)}${chip("동점", `${m.ties}번`)}
      ${chip("최대 점수 차", m.maxLead.n ? `<em class="t${m.maxLead.team}">${nm(m.maxLead.team)}</em> +${m.maxLead.n}` : "–")}
      ${chip("최장 랠리", m.longest ? `${m.longest.len.toFixed(0)}초` : "–", m.longest ? `${fmtTime(m.longest.t0)} · ${nm(m.longest.won)} 득점` : "")}</div>
    ${m.runs.length ? `<div class="fs-runs"><span>연속 득점 구간 (3점 이상) · 누르면 그 장면으로</span>${m.runs.map(x => `<button class="run-chip t${x.team}" data-t="${x.t0}">${nm(x.team)} ${x.n}연속 <i>${fmtTime(x.t0)}~${fmtTime(x.t1)}</i></button>`).join("")}</div>` : ""}`;
  $$(".run-chip", d).forEach(b => b.onclick = () => seek(+b.dataset.t - 1, true));
}

/* ---------------- 자동 하이라이트 · 유튜브 챕터 ---------------- */
// 랠리마다 '볼 만한 이유'를 붙여 고른다: 긴 랠리(상위 5) · 역전 · 연속 득점(4점째부터) · 동점 · 매치 포인트 · 마지막 랠리
function highlightCands() {
  const r = S.result, st = r.setup, m = matchStats(), R = m.rallies, nm = t => t === "A" ? st.nameA : st.nameB;
  const target = +st.target || 21, sc = { A: +(st.scoreA || 0), B: +(st.scoreB || 0) };
  const lenOf = x => x.known ? x.t1 - x.t0 : Math.min(x.t1 - x.t0, 12);
  const longTop = R.map((x, i) => [lenOf(x), i]).filter(([l]) => l > 0).sort((a, b) => b[0] - a[0]).slice(0, 5).map(([, i]) => i);
  let lead = 0, run = { team: null, n: 0 };
  const out = R.map((x, i) => {
    const why = [], before = { ...sc }; let w = 0;
    const mp = (before.A >= target - 1 || before.B >= target - 1);
    sc[x.won]++;
    const d = sc.A - sc.B, l = Math.sign(d);
    if (longTop.includes(i)) { why.push(`긴 랠리 ${lenOf(x).toFixed(0)}초`); w += 3 - longTop.indexOf(i) * 0.3; }
    if (l !== 0 && lead !== 0 && l !== lead) { why.push(`${nm(x.won)} 역전`); w += 3; }
    if (l === 0 && sc.A + sc.B >= target) { why.push(`${sc.A}:${sc.B} 동점`); w += 1.5; }
    if (l !== 0) lead = l;
    run = run.team === x.won ? { team: x.won, n: run.n + 1 } : { team: x.won, n: 1 };
    if (run.n >= 4) { why.push(`${nm(x.won)} ${run.n}연속 득점`); w += 1 + run.n * 0.3; }
    if (mp) { why.push("매치 포인트"); w += 2.5; }
    if (i === R.length - 1) { why.push("경기 끝"); w += 3; }
    const pad0 = 1.5, pad1 = 2.5, t1 = x.known ? x.t1 : Math.min(x.t1, x.t0 + 12);
    return { i, t0: Math.max(0, x.t0 - pad0), t1: t1 + pad1, won: x.won, score: { ...sc }, why, w, len: lenOf(x) };
  }).filter(c => c.why.length);
  // 기본 선택: 점수 높은 순으로 2분 안쪽까지
  let tot = 0; const pick = new Set();
  for (const c of [...out].sort((a, b) => b.w - a.w)) { const dl = c.t1 - c.t0; if (tot + dl > 120 && pick.size >= 3) continue; pick.add(c.i); tot += dl; }
  out.forEach(c => c.on = pick.has(c.i));
  return out;
}
function chaptersText(mode) {
  const r = S.result, st = r.setup, m = matchStats(), nm = t => t === "A" ? st.nameA : st.nameB;
  const items = [[0, "경기 시작 전"]];
  if (m.rallies.length) items.push([Math.max(0, m.rallies[0].t0 - 3), "경기 시작"]);
  if (mode === "all") {
    const sc = { A: +(st.scoreA || 0), B: +(st.scoreB || 0) };
    m.rallies.forEach((x, i) => { sc[x.won]++; items.push([Math.max(0, x.t0 - 2), `${i + 1}번째 랠리 → ${nm(x.won)} 득점 (${sc.A}:${sc.B})`]); });
  } else {
    for (const c of S.hl || highlightCands()) items.push([c.t0, `${c.why.join(" · ")} (${c.score.A}:${c.score.B})`]);
  }
  items.sort((a, b) => a[0] - b[0]);
  const keep = [];   // 유튜브 챕터: 0:00 시작 · 챕터끼리 10초 이상
  for (const it of items) if (!keep.length || it[0] - keep[keep.length - 1][0] >= 10) keep.push(it);
  keep[0][0] = 0;
  const fmtC = t => { t = Math.floor(t); const h = Math.floor(t / 3600), mi = Math.floor(t % 3600 / 60), se = t % 60; return h ? `${h}:${String(mi).padStart(2, "0")}:${String(se).padStart(2, "0")}` : `${mi}:${String(se).padStart(2, "0")}`; };
  const title = [st.tournament && st.tournament !== "-" ? st.tournament : "", [st.event, st.division].filter(Boolean).join(" ")].filter(Boolean).join(" ");
  const fin = m.final;
  return `${title ? title + " · " : ""}${st.nameA} ${fin.A} : ${fin.B} ${st.nameB}\n\n` + keep.map(([t, l]) => `${fmtC(t)} ${l}`).join("\n");
}
function renderHighlights() {
  const d = $("#hlDock"); if (!d || !S.result) return;
  if (!S.hl) S.hl = highlightCands();
  const st = S.result.setup, nm = t => esc(t === "A" ? st.nameA : st.nameB);
  const on = S.hl.filter(c => c.on), tot = on.reduce((a, c) => a + c.t1 - c.t0, 0);
  const mode = S.chMode || "key";
  d.innerHTML = `<div class="hl-grid">
    <div class="hl-col">
      <div class="hl-head"><b class="display" style="font-size:18px">자동 하이라이트</b><span>볼 만한 랠리를 골라 놨어요. 체크를 바꾸고 영상으로 만드세요</span></div>
      <ul class="hl-list">${S.hl.map(c => `<li class="${c.on ? "on" : ""}" data-i="${c.i}">
          <label><input type="checkbox" ${c.on ? "checked" : ""}><span class="tm">${fmtTime(c.t0)}</span></label>
          <span class="why">${c.why.map(w => `<em>${esc(w)}</em>`).join("")}</span>
          <span class="sc"><span style="color:var(--teamAtx,var(--teamA))">${c.score.A}</span>:<span style="color:var(--teamBtx,var(--teamB))">${c.score.B}</span></span>
          <span class="ln">${(c.t1 - c.t0).toFixed(0)}초</span>
          <button class="icon-btn sm" data-play>▶ 보기</button></li>`).join("") || `<li class="empty-state">고를 만한 장면이 없어요</li>`}</ul>
      <div class="hl-make"><span><b>${on.length}개</b> · 약 ${fmtTime(tot)}</span>
        <button class="cta" id="hlMake" ${on.length ? "" : "disabled"}>${S.hlJob ? "만드는 중…" : S.meta.has_highlight ? "하이라이트 영상 다시 만들기" : "하이라이트 영상 만들기"}</button>
        <a class="icon-btn ${S.meta.has_highlight ? "" : "hidden"}" id="hlDl" href="/api/videos/${S.vid}/download/highlight.mp4">하이라이트 영상 받기</a></div>
      <p class="desc">구간마다 그때 점수판이 같이 나와요. 점수를 고친 뒤에는 다시 만들어야 반영돼요.</p>
    </div>
    <div class="hl-col">
      <div class="hl-head"><b class="display" style="font-size:18px">유튜브 챕터</b><span>전체 경기 영상을 올릴 때 설명란에 붙여 넣으면 장면별로 넘겨 볼 수 있어요</span></div>
      <div class="seg" id="chMode"><button data-m="key" class="${mode === "key" ? "on" : ""}">주요 장면만</button><button data-m="all" class="${mode === "all" ? "on" : ""}">득점마다</button></div>
      <textarea id="chText" readonly rows="14"></textarea>
      <button class="icon-btn" id="chCopy">복사하기</button>
      <p class="desc">원본 · 점수 영상 · 공개용 영상은 시간이 같아서 어느 것에 붙여도 맞아요. 유튜브 규칙대로 0:00 시작, 챕터 사이 10초 이상으로 맞췄어요.</p>
    </div></div>`;
  $("#chText").value = chaptersText(mode);
  $$(".hl-list li[data-i]", d).forEach(li => {
    const c = S.hl.find(x => x.i === +li.dataset.i);
    li.querySelector("input").onchange = e => { c.on = e.target.checked; renderHighlights(); };
    li.querySelector("[data-play]").onclick = () => playClip(c.t0, c.t1);
  });
  $$("#chMode button", d).forEach(b => b.onclick = () => { S.chMode = b.dataset.m; renderHighlights(); });
  $("#chCopy").onclick = async () => { try { await navigator.clipboard.writeText($("#chText").value); toast("챕터를 복사했어요"); } catch { $("#chText").select(); document.execCommand("copy"); toast("챕터를 복사했어요"); } };
  $("#hlMake").onclick = async () => {
    try { S.hlJob = await api(`/api/videos/${S.vid}/highlight`, { method: "POST", json: { segments: S.hl.filter(c => c.on).map(c => ({ t0: c.t0, t1: c.t1 })) } }); pollHighlight(); }
    catch (e) { toast(e.message, true); }
  };
  if (S.hlJob) pollHighlight();
}
function pollHighlight() {
  const tick = async () => {
    if (!S.hlJob) return;
    try {
      const j = await api(`/api/jobs/${S.hlJob.id}`);
      const b = $("#hlMake"); if (b) { b.disabled = true; b.textContent = `만드는 중 ${Math.round(j.progress * 100)}%`; }
      if (j.state === "done") { S.hlJob = null; S.meta.has_highlight = true; toast("하이라이트 영상을 만들었어요"); renderHighlights(); return; }
      if (["error", "cancelled"].includes(j.state)) { S.hlJob = null; toast("하이라이트 만들기 실패: " + j.error, true); renderHighlights(); return; }
    } catch (e) { S.hlJob = null; toast(e.message, true); return; }
    setTimeout(tick, 1000);
  };
  tick();
}

/* ---------------- 경기 리포트 카드 (캔버스 1080×1350 · 화면 = 받는 PNG) ---------------- */
async function renderReport() {
  const d = $("#reportDock"); if (!d || !S.result) return;
  d.innerHTML = `<div class="rp-wrap"><canvas id="rpCanvas" width="1080" height="1350"></canvas>
    <div class="rp-side"><b class="display" style="font-size:20px">경기 리포트</b>
      <p class="desc">이 경기를 한 장으로 정리했어요. 카톡·인스타에 바로 올릴 수 있는 세로 이미지(1080×1350)예요.</p>
      <button class="cta" id="rpDl">이미지로 받기</button>
      <div class="rp-scene"><b>배경 장면</b><span id="rpSceneTxt"></span>
        <div class="btn-row"><button class="icon-btn sm" id="rpSceneSet" title="영상을 원하는 장면에 멈춘 뒤 누르세요">지금 영상 장면으로</button><button class="icon-btn sm" id="rpSceneSee">이 장면 보기</button><button class="icon-btn sm" id="rpSceneAuto">자동으로</button></div></div>
      <p class="desc">대회명·선수 이름을 바꾸면 카드에도 반영돼요 (오른쪽 대회 정보 · 움직임 분석의 이름 바꾸기).</p></div></div>`;
  if (!S.move) { try { S.move = await api(`/api/videos/${S.vid}/movement`); } catch { S.move = null; } }
  await drawReport($("#rpCanvas"));
  const setScene = async t => {
    try { await api(`/api/videos/${S.vid}/meta`, { method: "PATCH", json: { report_t: t } }); S.meta.report_t = t; await drawReport($("#rpCanvas")); toast(t == null ? "배경을 자동(가장 긴 랠리)으로 되돌렸어요" : `배경 장면을 ${fmtTime(t)}로 바꿨어요`); }
    catch (e) { toast(e.message, true); }
  };
  $("#rpSceneSet").onclick = () => { if (video) setScene(Math.round(video.currentTime * 10) / 10); };
  $("#rpSceneAuto").onclick = () => setScene(null);
  $("#rpSceneSee").onclick = () => { if (video && S._rpT != null) { seek(S._rpT); video.pause(); } };
  $("#rpDl").onclick = () => $("#rpCanvas").toBlob(b => {
    const a = document.createElement("a"); a.href = URL.createObjectURL(b); a.download = `${saveName(S.result.setup)}_리포트.png`; a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 2000);
  }, "image/png");
}
function loadImg(src) { return new Promise(res => { const im = new Image(); im.onload = () => res(im); im.onerror = () => res(null); im.src = src; }); }
async function drawReport(cv) {
  if (!cv) return;
  const r = S.result, st = r.setup, m = matchStats(), M = S.move;
  const css = getComputedStyle(document.documentElement);
  const cA = css.getPropertyValue("--teamA").trim() || "#4f8bff", cB = css.getPropertyValue("--teamB").trim() || "#ff6a55", ACC = "#c8f03c";
  const KR = '"Noto Sans KR", sans-serif', NUM = '"Barlow Condensed", "Noto Sans KR", sans-serif';
  // 웹 글꼴은 쓰는 글자 묶음만 받아 오므로, 카드에 그릴 글자를 미리 받아 둔다 (안 하면 일부 한글이 네모로 나옴)
  const txt = ["SMASH SCORE · 경기 리포트 점수 흐름 랠리 최장 평균 최다 연속 득점 리드 변경 경기 시간 가장 많이 뛴 선수 최고 속도 초 회 점 WIN AI 자동 판정 · 이동 거리는 추정치 배드민턴 0123456789.:m/s",
    st.nameA, st.nameB, st.tournament, st.event, st.division, ...Object.values(M?.names || {})].filter(Boolean).join(" ");
  try { await Promise.all(["800 100px " + NUM, "700 40px " + KR, "500 24px " + KR, "400 20px " + KR].map(f => document.fonts.load(f, txt))); } catch { }
  const g = cv.getContext("2d"), W = 1080, H = 1350;
  const fit = (txt, font, max) => { let s = parseInt(font.match(/(\d+)px/)[1]); g.font = font; while (g.measureText(txt).width > max && s > 12) { s -= 2; g.font = font.replace(/\d+px/, s + "px"); } };
  const bg = g.createLinearGradient(0, 0, 0, H); bg.addColorStop(0, "#0d1512"); bg.addColorStop(1, "#11241a");
  g.fillStyle = bg; g.fillRect(0, 0, W, H);
  // 장면 사진 (가장 긴 랠리 가운데)
  const auto = m.longest ? m.longest.t0 + m.longest.len / 2 : (S.meta.duration || 60) / 2;
  const fps = S.meta.fps || 30, tf = S.meta.report_t != null ? S.meta.report_t : auto;
  S._rpT = tf;
  const st_ = $("#rpSceneTxt"); if (st_) st_.textContent = S.meta.report_t != null ? `직접 고름 · ${fmtTime(tf)}` : `자동 · 가장 긴 랠리 ${fmtTime(tf)}`;
  const im = await loadImg(`/api/videos/${S.vid}/frames/${Math.round(tf * fps)}?w=1080`);
  const IH = 390;
  if (im) { const s = Math.max(W / im.width, IH / im.height); g.drawImage(im, (W - im.width * s) / 2, (IH - im.height * s) / 2, im.width * s, im.height * s); }
  const sh = g.createLinearGradient(0, 0, 0, IH); sh.addColorStop(0, "rgba(10,16,13,.55)"); sh.addColorStop(.55, "rgba(10,16,13,.35)"); sh.addColorStop(1, "rgba(13,21,18,1)");
  g.fillStyle = sh; g.fillRect(0, 0, W, IH);
  // 머리말
  g.fillStyle = ACC; g.font = `800 30px ${NUM}`; g.textAlign = "left"; g.textBaseline = "top"; g.fillText("SMASH SCORE · 경기 리포트", 56, 48);
  const dm = (S.meta.name || "").match(/^(\d{4})(\d{2})(\d{2})/);
  if (dm) { g.fillStyle = "rgba(255,255,255,.75)"; g.font = `500 26px ${KR}`; g.fillText(`${dm[1]}.${dm[2]}.${dm[3]}`, 56, 116); }
  // 점수
  const fin = m.final, win = fin.A > fin.B ? "A" : fin.B > fin.A ? "B" : null;
  const names = t => [0, 1].map(j => M?.names?.[`${t}${j}`]).filter(n => n && !/^[AB]팀-선수[AB]$/.test(n)).join(" · ");
  const title = [st.tournament && st.tournament !== "-" ? st.tournament : "", [st.event, st.division].filter(Boolean).join(" ")].filter(Boolean).join(" · ");
  const cardY = 420, cardOffset = cardY - 212;
  g.fillStyle = "rgba(8,14,11,.94)"; g.strokeStyle = "rgba(255,255,255,.14)"; g.lineWidth = 2;
  g.beginPath(); g.roundRect(56, cardY, W - 112, 280, 24); g.fill(); g.stroke();
  g.fillStyle = ACC; g.fillRect(82, cardY + 25, 7, 34);
  g.fillStyle = "#fff"; fit(title || "경기 결과", `700 34px ${KR}`, W - 190); g.textAlign = "left"; g.fillText(title || "경기 결과", 108, cardY + 24);
  const side = (t, x, align) => {
    const tn = t === "A" ? st.nameA : st.nameB, col = t === "A" ? cA : cB;
    g.textAlign = align; g.fillStyle = col; g.fillRect(align === "left" ? x : x - 8, 300 + cardOffset, 8, 150);
    const tx = align === "left" ? x + 26 : x - 26;
    g.fillStyle = "#fff"; fit(tn, `800 40px ${KR}`, 330); g.fillText(tn, tx, 300 + cardOffset);
    const pn = names(t); if (pn) { g.fillStyle = "rgba(255,255,255,.7)"; fit(pn, `500 24px ${KR}`, 330); g.fillText(pn, tx, 350 + cardOffset); }
    if (win === t) { g.font = `800 26px ${NUM}`; const w = g.measureText("WIN").width + 24; const bx = align === "left" ? tx : tx - w; g.fillStyle = ACC; g.fillRect(bx, 392 + cardOffset, w, 38); g.fillStyle = "#152000"; g.textAlign = "left"; g.fillText("WIN", bx + 12, 397 + cardOffset); }
  };
  side("A", 56, "left"); side("B", W - 56, "right");
  g.textAlign = "center"; g.font = `800 200px ${NUM}`; g.textBaseline = "alphabetic";
  g.fillStyle = cA; g.fillText(String(fin.A), W / 2 - 120, 470 + cardOffset); g.fillStyle = "rgba(255,255,255,.5)"; g.font = `800 120px ${NUM}`; g.fillText(":", W / 2, 455 + cardOffset);
  g.fillStyle = cB; g.font = `800 200px ${NUM}`; g.fillText(String(fin.B), W / 2 + 120, 470 + cardOffset);
  // 점수 흐름
  const gx = 56, gy = 770, gw = W - 112, gh = 170;
  g.textBaseline = "top"; g.textAlign = "left"; g.fillStyle = "rgba(255,255,255,.85)"; g.font = `700 26px ${KR}`; g.fillText("점수 흐름", gx, gy - 46);
  let lx = gx + gw;
  for (const t of ["B", "A"]) {
    const label = t === "A" ? st.nameA : st.nameB, col = t === "A" ? cA : cB;
    fit(label, `500 20px ${KR}`, 190);
    const tw = g.measureText(label).width;
    lx -= tw; g.fillStyle = "rgba(255,255,255,.8)"; g.textAlign = "left"; g.fillText(label, lx, gy - 43);
    lx -= 18; g.fillStyle = col; g.fillRect(lx, gy - 36, 10, 10); lx -= 12;
  }
  g.fillStyle = "rgba(255,255,255,.05)"; g.fillRect(gx, gy, gw, gh);
  const n = m.rallies.length, top = Math.max(fin.A, fin.B, 1);
  const plotL = gx + 44, plotR = gx + gw - 44, plotT = gy + 12, plotB = gy + gh - 12;
  const X = i => plotL + (plotR - plotL) * (n ? i / n : 0), Y = v => plotB - (plotB - plotT) * v / top;
  const step = Math.max(1, Math.ceil(top / 4)), grid = new Set([0, top]);
  for (let v = step; v < top; v += step) grid.add(v);
  for (const v of grid) {
    g.strokeStyle = "rgba(255,255,255,.1)"; g.lineWidth = 1; g.beginPath(); g.moveTo(plotL, Y(v)); g.lineTo(plotR, Y(v)); g.stroke();
    g.fillStyle = "rgba(255,255,255,.45)"; g.font = `500 16px ${NUM}`; g.textAlign = "right"; g.textBaseline = "middle"; g.fillText(String(v), plotL - 10, Y(v));
  }
  g.textBaseline = "top";
  for (const [t, col] of [["A", cA], ["B", cB]]) {
    let v = +(st["score" + t] || 0); g.strokeStyle = col; g.lineWidth = 5; g.beginPath(); g.moveTo(X(0), Y(v));
    m.rallies.forEach((x, i) => { if (x.won === t) { g.lineTo(X(i + 1), Y(v)); v++; g.lineTo(X(i + 1), Y(v)); } });
    g.lineTo(X(n), Y(v)); g.stroke();
    g.fillStyle = col; g.font = `800 20px ${NUM}`; g.textAlign = "left"; g.fillText(String(fin[t]), plotR + 9, Y(fin[t]) - 10);
  }
  // 수치
  const nm = t => t === "A" ? st.nameA : st.nameB;
  const cells = [["랠리", `${m.rallies.length}`], ["최장 랠리", m.longest ? `${m.longest.len.toFixed(0)}초` : "–"], ["평균 랠리", `${m.avg.toFixed(1)}초`],
    ["최다 연속 득점", m.best.n ? `${m.best.n}점` : "–", m.best.n ? nm(m.best.team) : ""], ["리드 변경", `${m.leadChanges}회`], ["경기 시간", fmtTime(m.duration)]];
  const cw = (W - 112 - 40) / 3, ch = 120, cy = 950;
  cells.forEach(([k, v, sub], i) => {
    const x = 56 + (i % 3) * (cw + 20), y = cy + Math.floor(i / 3) * (ch + 20);
    g.fillStyle = "rgba(255,255,255,.06)"; g.fillRect(x, y, cw, ch);
    g.fillStyle = "rgba(255,255,255,.65)"; g.font = `500 24px ${KR}`; g.textAlign = "left"; g.fillText(k, x + 22, y + 18);
    g.fillStyle = "#fff"; g.font = `800 56px ${NUM}`; g.fillText(v, x + 22, y + 52);
    if (sub) { g.fillStyle = m.best.team === "A" ? cA : cB; fit(sub, `700 22px ${KR}`, cw - 40); g.textAlign = "right"; g.fillText(sub, x + cw - 20, y + 20); }
  });
  // 움직임 (있으면)
  const ry = cy + 2 * (ch + 20) + 6;
  if (M?.players) {
    const ps = Object.entries(M.players).filter(([, p]) => p.dist);
    const top1 = ps.sort((a, b) => b[1].dist - a[1].dist)[0], fast = [...ps].sort((a, b) => (b[1].max || 0) - (a[1].max || 0))[0];
    g.textAlign = "left"; g.fillStyle = "rgba(255,255,255,.65)"; g.font = `500 24px ${KR}`;
    if (top1) { g.fillText("가장 많이 뛴 선수", 56, ry); g.fillStyle = "#fff"; fit(`${M.names[top1[0]]} · ${top1[1].dist}m`, `700 30px ${KR}`, 460); g.fillText(`${M.names[top1[0]]} · ${top1[1].dist}m`, 56, ry + 32); }
    if (fast?.[1].max) { g.fillStyle = "rgba(255,255,255,.65)"; g.font = `500 24px ${KR}`; g.fillText("최고 속도", 560, ry); g.fillStyle = "#fff"; fit(`${M.names[fast[0]]} · ${fast[1].max.toFixed(1)}m/s`, `700 30px ${KR}`, 460); g.fillText(`${M.names[fast[0]]} · ${fast[1].max.toFixed(1)}m/s`, 560, ry + 32); }
  }
  g.fillStyle = "rgba(255,255,255,.35)"; g.font = `500 20px ${KR}`; g.textAlign = "right"; g.fillText("AI 자동 판정 · 이동 거리는 추정치", W - 56, H - 44);
}

/* 점수 흐름 차트 */
function renderWorm() {
  const box = $("#worm"); const r = S.result; const evs = activeEvents();
  const dur = S.meta.duration || 1;
  const setup = r.setup;
  box.innerHTML = `<div class="worm-top"><b class="display" style="font-size:18px">점수 흐름</b>
    <span class="leg"><i style="background:var(--teamA)"></i>${esc(setup.nameA)}</span><span class="leg"><i style="background:var(--teamB)"></i>${esc(setup.nameB)}</span>
    <span class="leg"><i style="background:var(--warn);height:8px;width:8px;border-radius:50%"></i>확인 필요</span><span class="spacer"></span>
    <span class="leg">점을 누르면 그 서브 장면으로 이동해요</span></div><svg id="wormSvg" preserveAspectRatio="none"></svg>`;
  const svgW = $("#wormSvg"); const Wd = svgW.clientWidth || 800, Ht = 150, pl = 26, pr = 8, pt = 8, pb = 20;
  svgW.setAttribute("viewBox", `0 0 ${Wd} ${Ht}`); svgW.setAttribute("preserveAspectRatio", "none");
  const lastEv = evs[evs.length - 1], fin = lastEv?.won && lastEv.score_after ? lastEv.score_after : null;
  const top = Math.max(0, ...evs.map(e => Math.max(e.score.A, e.score.B)), +setup.scoreA || 0, +setup.scoreB || 0, fin ? Math.max(fin.A, fin.B) : 0);
  let maxS = Math.max(5, Math.ceil((top + 1) / 5) * 5);
  const x = t => pl + (Wd - pl - pr) * clamp(t / dur, 0, 1), y = s => Ht - pb - (Ht - pb - pt) * s / maxS;
  S._worm = { x };
  for (let s = 0; s <= maxS; s += 5) { el("line", { x1: pl, x2: Wd - pr, y1: y(s), y2: y(s), class: "grid" }, svgW); const tx = el("text", { x: pl - 6, y: y(s) + 4, class: "axis", "text-anchor": "end" }, svgW); tx.textContent = s; }
  const ticks = Math.min(10, Math.ceil(dur / 60)); for (let i = 0; i <= ticks; i++) { const t = dur * i / ticks; const tx = el("text", { x: x(t), y: Ht - 4, class: "axis", "text-anchor": "middle" }, svgW); tx.textContent = fmtTime(t); }
  // 게임별 선
  const seg = { A: [], B: [] }; let game = +setup.game || 1; let cur = { A: [[0, +setup.scoreA || 0]], B: [[0, +setup.scoreB || 0]] };
  const flush = () => { for (const k of ["A", "B"]) seg[k].push(cur[k]); };
  let prev = { A: +setup.scoreA || 0, B: +setup.scoreB || 0 };
  for (const [ki, e] of evs.entries()) {
    const te = scoreAt(evs, ki);
    if (e.game !== game) {
      // 이전 게임 마지막 점수 (games 기록)
      const g = e.games?.[e.games.length - 1]; if (g) for (const k of ["A", "B"]) { cur[k].push([e.t_still, prev[k]], [e.t_still, g[k]]); }
      flush(); el("line", { x1: x(e.t_still), x2: x(e.t_still), y1: pt, y2: Ht - pb, class: "gamebar" }, svgW);
      const gt = el("text", { x: x(e.t_still) + 4, y: pt + 10, class: "axis" }, svgW); gt.textContent = `GAME ${e.game}`;
      game = e.game; cur = { A: [[e.t_still, 0]], B: [[e.t_still, 0]] }; prev = { A: 0, B: 0 };
    }
    for (const k of ["A", "B"]) { cur[k].push([te, prev[k]], [te, e.score[k]]); }
    prev = e.score;
  }
  const tFin = fin ? lastRallyEnd(lastEv) : null;
  if (fin) { for (const k of ["A", "B"]) cur[k].push([tFin, prev[k]], [tFin, fin[k]]); prev = fin; }
  for (const k of ["A", "B"]) { cur[k].push([dur, prev[k]]); }
  flush();
  for (const k of ["A", "B"]) for (const s of seg[k]) el("path", { d: "M" + s.map(([t, v]) => `${x(t).toFixed(1)},${y(v).toFixed(1)}`).join("L"), class: "path" + k }, svgW);
  // 이벤트 점 (경기가 끝난 뒤 서브는 점수에 안 들어가므로 점을 찍지 않음 · 목록과 같게)
  for (const [k, e] of evs.entries()) {
    if (e.flags?.includes("경기 종료 후")) continue;
    const pv = k ? evs[k - 1] : null;   // 이 점 = pv 서브로 시작해 e 서브에서 끝난 랠리의 득점 (목록 줄 '시작 → 끝'과 같게)
    const g = el("g", { class: "ev" + (e.flags?.length ? " flag" : ""), tabindex: 0, role: "button", "aria-label": `${fmtTime(e.t)} ${e.server} 서브` }, svgW);
    el("circle", { cx: x(scoreAt(evs, k)), cy: y(e.score[e.server]), r: 4.5, fill: `var(--team${e.server})` }, g);
    const ti = el("title", {}, g); ti.textContent = pv
      ? `${fmtTime(pv.t)} → ${fmtTime(e.t)} 랠리 · ${e.server === "A" ? setup.nameA : setup.nameB} 득점 · ${e.score.A}:${e.score.B}`
      : `${fmtTime(e.t)} 경기 시작 · ${e.server === "A" ? setup.nameA : setup.nameB} 서브`;
    g.addEventListener("click", () => selectEvent(e.id, true));
  }
  if (fin) {   // 마지막 랠리 득점 점
    const g = el("g", { class: "ev", tabindex: 0, role: "button", "aria-label": `마지막 랠리 ${lastEv.won} 득점` }, svgW);
    el("circle", { cx: x(tFin), cy: y(fin[lastEv.won]), r: 4.5, fill: `var(--team${lastEv.won})` }, g);
    const ti = el("title", {}, g); ti.textContent = `마지막 랠리 · ${lastEv.won === "A" ? setup.nameA : setup.nameB} 득점 · ${fin.A}:${fin.B}`;
    g.addEventListener("click", () => selectEvent(lastEv.id, true, "last"));
  }
  el("line", { id: "wormHead", x1: pl, x2: pl, y1: pt, y2: Ht - pb, class: "head" }, svgW);
  svgW.addEventListener("click", ev => { if (ev.target.closest(".ev")) return; const rc = svgW.getBoundingClientRect(); const t = (ev.clientX - rc.left) / rc.width * Wd; seek((t - pl) / (Wd - pl - pr) * dur); });
}

function renderRPanel() {
  const P = $("#rpanel"); const r = S.result, st = r.setup, sm = r.summary;
  const all = r.events;
  const nm = t => esc(t === "A" ? st.nameA : st.nameB);
  const flagged = all.filter(e => !e.removed && e.flags?.length).length;
  const gw = t => (sm.games || []).filter(g => g.winner === t).length;
  const winner = sm.over ? (gw("A") > gw("B") ? "A" : "B") : null;
  P.innerHTML = `<h2>점수</h2>
    <div class="final">
      <div class="side A ${winner === "A" ? "win" : ""}"><div class="nm">${nm("A")}</div><div class="sc">${sm.score.A}</div><div class="gw">게임 ${gw("A")}승${(sm.games || []).map(g => ` · ${g.A}`).join("")}</div></div>
      <span class="vs">VS</span>
      <div class="side B ${winner === "B" ? "win" : ""}"><div class="nm">${nm("B")}</div><div class="sc">${sm.score.B}</div><div class="gw">게임 ${gw("B")}승${(sm.games || []).map(g => ` · ${g.B}`).join("")}</div></div>
    </div>
    ${S.step === 6 ? `
    ${sm.switch ? `<p class="desc sw-note">${sm.switch.mode === "manual" ? `코트 교대 후 첫 서브 <b>${sm.switch.times.map(t => fmtTime(Math.round(t + SW_PAD))).join(", ")}</b> · 설정에서 지정` : sm.switch.mode === "auto" ? `코트 교대 <b>${fmtTime(sm.switch.times[0])}</b> · 선수 옷 색으로 자동 감지. 틀렸으면 경기 설정에서 시각을 적어 다시 분석하세요` : "코트 교대 · 점수 규칙으로 (옷 색으로는 확실하지 않았어요)"}</p>` : ""}
    <p class="desc" style="margin-bottom:10px">서브 ${all.filter(e => !e.removed).length}개${flagged ? ` · <b style="color:var(--warn)">확인 필요 ${flagged}개</b>` : ""}. 서브를 누르면 고칠 수 있어요. 하나를 고치면 뒤쪽 점수가 다시 계산돼요.</p>
    <div class="fin-fit">
      <label>실제 최종 점수 <small>알면 넣으세요. 그 점수에 맞게 서브를 다시 맞춰요</small></label>
      <div class="fin-row"><span class="nm" style="color:var(--teamAtx,var(--teamA))">${nm("A")}</span><input type="number" id="finA" min="0" max="40" value="${st.final?.A ?? ""}" aria-label="${nm("A")} 최종 점수">
        <span>:</span><input type="number" id="finB" min="0" max="40" value="${st.final?.B ?? ""}" aria-label="${nm("B")} 최종 점수"><span class="nm" style="color:var(--teamBtx,var(--teamB))">${nm("B")}</span>
        <button class="icon-btn sm" id="finFit">맞추기</button>${st.final ? `<button class="icon-btn sm" id="finClear">해제</button>` : ""}</div>
      ${sm.unfrozen && !sm.final_failed ? `<p class="desc warn-t">최종 점수에 맞추려고, 직접 고치지 않은 줄을 다시 골랐어요. 고치지 않은 줄의 득점 팀이나 쓴 서브가 바뀌었을 수 있으니 확인해 주세요</p>` : ""}
      ${st.final && sm.final_failed ? `<p class="desc warn-t">넣은 최종 점수에 맞는 흐름을 못 찾았어요 (서브가 너무 적거나 점수가 다른 경기 것). 최종 점수 없이 계산한 결과예요</p>` : ""}
    </div>
    <div class="fin-fit">
      <label>첫 서브 시각 <small>경기 시작 서브. 그 전 장면(준비 중)은 서브에서 빼요</small></label>
      <div class="fin-row"><input class="sw-in st-in" id="stIn" value="${st.start_t != null ? fmtTime(st.start_t) + (st.start_t % 1 ? "." + Math.round(st.start_t % 1 * 10) : "") : ""}" placeholder="0:14" aria-label="첫 서브 시각 (분:초)">
        <button class="icon-btn sm" id="stNow">지금 시각</button><button class="icon-btn sm" id="stSet">적용</button>${st.start_t != null ? `<button class="icon-btn sm" id="stClear">해제</button>` : ""}</div>
    </div>
    <p class="desc">득점 목록 · 놓친 득점 추가 · 후보 검토는 <b>영상 바로 아래</b>에 있어요.</p>
    <button class="icon-btn admin-only" id="toLabel" style="width:100%;margin-top:10px" title="지금 남은 서브와 서브 팀, 최종 점수를 영상 정답 라벨로 보내요">영상 정답 라벨로 보내기</button>
    <button class="cta" id="toSave" style="margin-top:10px">수정 끝 · 결과 보기</button>` : `
    ${(() => { const n = suspects().length; return `<button class="icon-btn edit-go" id="toEdit">점수 수정하기${n ? ` · <b class="warn-t">확인 필요 ${n}개</b>` : ""}</button>`; })()}
    <p class="desc">점수가 틀렸으면 위 버튼으로 수정 페이지에서 고치세요. 고친 점수는 여기 영상·스코어보드에 바로 반영돼요.</p>
    <h3>대회 정보</h3>
    ${titleFields(st)}
    <p class="desc fname">받을 파일 이름 <b id="fnPrev">${esc(saveName(st))}.mp4</b></p>
    <h3>스코어보드</h3>
    <div class="field"><label>우리 팀</label><div class="seg" id="bOurs">${["A", "B"].map(t => `<button data-v="${t}" class="${(st.ours || "A") === t ? "on" : ""}">${nm(t)}</button>`).join("")}</div></div>
    <div class="field"><label>팀 색</label>${["A", "B"].map(t => `<div class="cpick-row"><span class="nm" style="color:var(--team${t}tx,var(--team${t}))">${nm(t)}</span>${colorPick(t, st)}</div>`).join("")}</div>
    <div class="field"><label>스코어보드 팀 위치 변경</label><div class="seg" id="bRow">${[["top", "우리 팀 위"], ["bottom", "우리 팀 아래"]].map(([v, l]) => `<button data-v="${v}" class="${(st.ours_row || "bottom") === v ? "on" : ""}">${l}</button>`).join("")}</div></div>
    ${boardScaleField(st, "resultBoardScale")}
    <p class="desc" style="margin:-4px 0 12px">바꾸면 영상 위 스코어보드에 바로 보여요. 점수 영상·공개용 영상은 다시 만들어야 반영돼요.</p>
    <h3>내보내기</h3>
    <div class="exports">
      <button class="icon-btn" id="renderBtn">${S.meta.has_overlay ? "점수 영상 다시 만들기" : "점수 영상 만들기"}</button>
      <a class="icon-btn ${S.meta.has_overlay ? "" : "hidden"}" id="dlOverlay" href="/api/videos/${S.vid}/download/overlay.mp4">점수 영상 받기</a>
      <a class="icon-btn" href="/api/videos/${S.vid}/download/events.csv">서브 기록 CSV</a>
      <a class="icon-btn" href="/api/videos/${S.vid}/download/result.json">결과 JSON</a>
      <a class="icon-btn" href="/api/videos/${S.vid}/download/players.csv">선수 추적 CSV</a>
      <a class="icon-btn" href="/api/videos/${S.vid}/download/match.json">설정 match.json</a>
    </div>
    <section class="pub">
      <h3>유튜브 공개용</h3>
      <p class="desc pub-desc">관중·심판처럼 화면에 잡힌 사람의 머리를 모자이크로 가려요. <b>공개</b>로 바꾼 선수만 얼굴이 그대로 나가요. 영상은 <b>첫 서브 5초 전</b>부터 저장돼요.</p>
      <div class="pub-players" id="pubPlayers"><div class="pp skel"></div><div class="pp skel"></div><div class="pp skel"></div><div class="pp skel"></div></div>
      <div class="toggle-row">스코어보드 같이 넣기<button class="switch ${S.pub.scoreboard ? "on" : ""}" id="pubBoard" role="switch" aria-checked="${S.pub.scoreboard}" aria-label="공개용 영상에 스코어보드 넣기"></button></div>
      ${S.meta.has_public   // 만든 뒤: 큰 버튼 = 받기, 아래 작은 버튼 = 다시 만들기
        ? `<a class="cta" id="dlPublic" href="/api/videos/${S.vid}/download/public.mp4"><span>공개용 영상 받기</span>${S.meta.public ? `<small>머리 ${S.meta.public.masked_heads.toLocaleString()}개 가림${S.meta.public.start_t ? ` · ${fmtTime(S.meta.public.start_t)}부터` : ""}</small>` : ""}</a>
           <button class="icon-btn pub-dl" id="pubBtn">공개용 영상 다시 만들기</button>`
        : `<button class="cta" id="pubBtn">공개용 영상 만들기</button>`}
    </section>`}`;
  $$("#evFilter button").forEach(b => b.onclick = () => { S.evFilter = b.dataset.f; renderRPanel(); });
  $("#toSave")?.addEventListener("click", () => { S.review = null; go(7); });
  $("#toLabel")?.addEventListener("click", async () => {
    const send = overwrite => api(`/api/lab/${S.vid}/truth/from-op`, { method: "POST", json: { overwrite } });
    let r;
    try { r = await send(false); }
    catch (e) {
      if (!/이미 정답/.test(e.message)) { toast(e.message, true); return; }
      if (!confirm(`${e.message}. 지금 편집한 결과로 덮어쓸까요? (원래 정답은 따로 보관돼요)`)) return;
      try { r = await send(true); } catch (e2) { toast(e2.message, true); return; }
    }
    toast(`정답 ${r.marks}개를 보냈어요${r.final ? ` · 최종 ${r.final.A}:${r.final.B}` : ""}${r.tracking ? " · 추적을 시작했어요" : ""}`);
    window.open(r.url, "_blank");
  });
  $("#toEdit")?.addEventListener("click", ev => { ev.preventDefault(); S.review = null; go(6); });
  if (S.step === 6) renderEditDock();
  const setFinal = async (A, B) => {
    try { S.result = await api(`/api/videos/${S.vid}/final`, { method: "PATCH", json: { A, B } }); lastStateKey = ""; renderWorm(); renderRPanel(); toast(A == null ? "최종 점수를 해제했어요" : `${A}:${B}에 맞춰 다시 계산했어요`); }
    catch (e) { toast(e.message, true); }
  };
  if ($("#finFit")) $("#finFit").onclick = () => { const a = $("#finA").value, b = $("#finB").value; if (a === "" || b === "") { toast("두 팀 점수를 모두 넣어 주세요", true); return; } setFinal(+a, +b); };
  $("#finClear")?.addEventListener("click", () => setFinal(null, null));
  $$("#judgeSeg button").forEach(b => b.onclick = async () => {
    if (b.classList.contains("on")) return;
    const names = { algorithm: "알고리즘", model: "모델", both: "알고리즘 + 모델" };
    toast(`${names[b.dataset.v]}으로 다시 계산 중…`);
    try { S.result = await api(`/api/videos/${S.vid}/judge`, { method: "PATCH", json: { judge: b.dataset.v } }); lastStateKey = ""; renderWorm(); renderRPanel(); toast(`서브 팀을 ${names[b.dataset.v]}으로 판단해 다시 계산했어요`); }
    catch (e) { toast(e.message, true); }
  });
  const setStart = async t => {
    try { S.result = await api(`/api/videos/${S.vid}/start`, { method: "PATCH", json: { t } }); lastStateKey = ""; renderWorm(); renderRPanel(); toast(t == null ? "첫 서브 시각을 해제했어요" : `첫 서브 ${fmtTime(t)}부터로 다시 계산했어요`); }
    catch (e) { toast(e.message, true); }
  };
  $("#stNow")?.addEventListener("click", () => { $("#stIn").value = fmtTime(video?.currentTime || 0) + "." + Math.floor((video?.currentTime || 0) % 1 * 10); });
  $("#stSet")?.addEventListener("click", () => { const t = parseMSS($("#stIn").value); if (t == null) { toast("0:14 처럼 분:초로 적어 주세요", true); return; } setStart(t); });
  $("#stClear")?.addEventListener("click", () => setStart(null));
  if ($("#addServe")) $("#addServe").onclick = async () => {
    const t = video.currentTime; const team = prompt(`${fmtTime(t)}에 서브한 팀은? A(${st.nameA}) 또는 B(${st.nameB})`, "A");
    if (!team) return; const T = team.trim().toUpperCase(); if (!["A", "B"].includes(T)) { toast("A 또는 B로 입력해 주세요", true); return; }
    await patch([{ action: "add_serve", t, team: T }]); toast("서브를 추가했어요");
  };
  if ($("#addPoint")) $("#addPoint").onclick = async () => {
    const team = prompt(`영상 마지막 랠리를 이긴 팀은? A(${st.nameA}) 또는 B(${st.nameB})`, "A");
    if (!team) return; const T = team.trim().toUpperCase(); if (!["A", "B"].includes(T)) { toast("A 또는 B로 입력해 주세요", true); return; }
    await patch([{ action: "add_point", t: Math.max(video.currentTime, (all.at(-1)?.t || 0) + 1), team: T }]); toast("마지막 랠리 점수를 추가했어요");
  };
  const setBoard = async upd => {
    Object.assign(S.result.setup, upd); Object.assign(S.fmt, upd); S._resultDraftTs = Date.now() / 1000; saveLocal(); lastStateKey = "";
    const savedDraftTs = S._resultDraftTs;
    try {
      const saved = await api(`/api/videos/${S.vid}/board`, { method: "PATCH", json: upd });
      if (S._resultDraftTs === savedDraftTs) {
        S.result.setup = saved; S._resultDraftTs = 0; saveLocal();
      }
      renderRPanel(); lastStateKey = "";
    }
    catch (e) { toast(e.message, true); }
  };
  if (S.step === 7) bindTitleFields(st, (upd, quiet) => quiet
    ? (() => {
      const savedDraftTs = S._resultDraftTs;
      return api(`/api/videos/${S.vid}/board`, { method: "PATCH", json: upd }).then(r => {
        if (S._resultDraftTs === savedDraftTs) {
          Object.assign(S.result.setup, r); Object.assign(S.fmt, upd);
          S._resultDraftTs = 0; saveLocal();
        }
      }).catch(e => toast(e.message, true));
    })()
    : setBoard(upd));
  $$("#bOurs button").forEach(b => b.onclick = () => setBoard({ ours: b.dataset.v }));
  $$("#bRow button").forEach(b => b.onclick = () => setBoard({ ours_row: b.dataset.v }));
  bindBoardScale($("#rpanel") || document, "resultBoardScale", scale => {
    st.scoreboard_scale = scale; S.result.setup.scoreboard_scale = scale; S._resultDraftTs = Date.now() / 1000; saveLocal(); lastStateKey = "";
  }, scale => setBoard({ scoreboard_scale: scale }));
  bindColorPick($("#rpanel") || document, st, upd => setBoard(upd).then(() => { applyTeamColors(S.result?.setup); if (S.move) renderMove?.(); }));
  if (S.step !== 7) return;
  $("#renderBtn").onclick = startRender;
  $("#pubBoard").onclick = () => { S.pub.scoreboard = !S.pub.scoreboard; const b = $("#pubBoard"); b.classList.toggle("on", S.pub.scoreboard); b.setAttribute("aria-checked", S.pub.scoreboard); };
  $("#pubBtn").onclick = startPublic;
  renderPubPlayers();
  if (S.publicJob) pollPublic();
}

/* 공개용(마스킹) 영상 */
async function renderPubPlayers() {
  const box = $("#pubPlayers"); if (!box) return;
  if (!S.players) { try { S.players = await api(`/api/videos/${S.vid}/players`); } catch (e) { box.innerHTML = `<div class="empty">${esc(e.message)}</div>`; return; } }
  box.innerHTML = S.players.map(p => {
    const open = S.pub.exclude.includes(p.no);
    return `<button class="pp ${p.team} ${open ? "open" : ""}" data-no="${p.no}" aria-pressed="${open}" title="${open ? "얼굴 공개 · 누르면 모자이크" : "모자이크 · 누르면 얼굴 공개"}">
      <span class="ph">${p.has_thumb ? `<img src="/api/videos/${S.vid}/players/${p.no}/thumb" alt="">` : ""}<i class="mosaic" aria-hidden="true"></i></span>
      <span class="pn"><b title="${esc(p.player || "")}">${esc((p.player || "선수 " + p.no).replace(`${p.team}팀-`, ""))}</b><small>${esc(p.name)}</small></span>
      <span class="state">${open ? "공개" : "가림"}</span></button>`;
  }).join("") + `<div class="pp-quick">${["A", "B"].map(t => `<button class="icon-btn sm" data-q="${t}">${esc(S.players.find(p => p.team === t)?.name || "팀 " + t)} 공개</button>`).join("")}<button class="icon-btn sm" data-q="none">모두 가림</button></div>`;
  $$(".pp[data-no]", box).forEach(b => b.onclick = () => {
    const no = +b.dataset.no; const i = S.pub.exclude.indexOf(no);
    if (i >= 0) S.pub.exclude.splice(i, 1); else S.pub.exclude.push(no);
    renderPubPlayers();
  });
  $$("[data-q]", box).forEach(b => b.onclick = () => {
    const q = b.dataset.q; S.pub.exclude = q === "none" ? [] : S.players.filter(p => p.team === q).map(p => p.no); renderPubPlayers();
  });
}
async function startPublic() {
  try {
    S.publicJob = await api(`/api/videos/${S.vid}/render`, { method: "POST", json: { mask: true, exclude: S.pub.exclude, scoreboard: S.pub.scoreboard } });
    pollPublic();
  } catch (e) { toast(e.message, true); }
}
function pollPublic() {
  const btn = $("#pubBtn"); if (!S.publicJob) return;
  if (btn) btn.disabled = true;
  if (pollPublic.on === S.publicJob.id) return;   // 이미 도는 중 (화면을 다시 그려도 한 번만)
  pollPublic.on = S.publicJob.id;
  const tick = async () => {
    if (!S.publicJob || !(S.step === 7 || (S.step === 8 && S.mstep === 4))) { pollPublic.on = null; return; }
    try {
      const j = await api(`/api/jobs/${S.publicJob.id}`);
      const b = $("#pubBtn"); if (b) b.textContent = `얼굴 가리는 중 ${Math.round(j.progress * 100)}%`;
      const ob = $("#mPubOpen b"); if (ob) ob.textContent = `공개용 영상 만드는 중 ${Math.round(j.progress * 100)}%`;
      if (j.state === "done") {
        S.publicJob = null; S.pubVer = Date.now(); S.meta = { ...S.meta, ...(await api(`/api/videos/${S.vid}`)) };
        if (S.step === 8) {
          S.mPubOpen = false; renderMSave($("#view"));
          if (S.mDl === "public") { S.mDl = null; mDownload("public"); toast(`공개용 영상을 만들었어요. 내려받기를 시작해요 · ${j.stages[0].msg}`); } else toast(`공개용 영상을 만들었어요 · ${j.stages[0].msg}`);
        } else { toast(`공개용 영상을 만들었어요 · ${j.stages[0].msg}`); renderResult($("#view")); }
        pollPublic.on = null; return;
      }
      if (["error", "cancelled"].includes(j.state)) {
        S.publicJob = null; pollPublic.on = null; toast("공개용 영상 만들기 실패: " + j.error, true);
        if (S.step === 8) { renderMSave($("#view")); return; }
        if (b) { b.disabled = false; b.textContent = S.meta.has_public ? "공개용 영상 다시 만들기" : "공개용 영상 만들기"; } return;
      }
    } catch (e) { S.publicJob = null; pollPublic.on = null; toast(e.message, true); return; }
    setTimeout(tick, 1000);
  };
  tick();
}
/* 편집 목록: 득점 기준.
   서브 하나 = 직전 랠리를 그 팀이 이겨서 얻은 1점 (랠리 포인트). 첫 서브는 경기 시작, 마지막 랠리는 다음 서브가 없어 따로.
   탭: A팀 득점 · B팀 득점 · 후보(안 센 장면: 놓쳤을 수 있는 서브 · 최종 점수에 맞추려고 뺀 것 · 지운 것) · 전체 */
function pointItems() {
  const r = S.result, live = r.events.filter(e => !e.removed && !e.skipped && e.server);
  const items = live.map((e, k) => ({ e, sv: k ? live[k - 1] : e, kind: k === 0 ? "start" : "point", team: e.server, rs: k ? live[k - 1].t : null, re: e.t, score: e.score }));
  const last = live[live.length - 1];
  if (last && last.won) items.push({ e: last, sv: last, kind: "last", team: last.won, rs: last.t, re: null, score: last.score_after });
  // 첫 줄(경기 시작)은 첫 서브 경고를 다음 줄이 보여 주므로 비움
  if (items[0]?.kind === "start") items[0].sv = null;
  const cands = r.events.filter(e => e.kind !== "point" && (e.removed || e.skipped))
    .map(e => ({ e, kind: "cand", team: null, rs: (e.t_still ?? e.t) - 2, re: e.t + 3 }));
  return { items, cands };
}
function playClip(a, b) {
  if (!video) return;
  if (!video._clipHook) {
    video.addEventListener("timeupdate", () => { if (S.clipEnd != null && video.currentTime >= S.clipEnd) { video.pause(); S.clipEnd = null; } });
    video.addEventListener("seeking", () => { if (S.clipSeek) S.clipSeek = false; else S.clipEnd = null; });
    video._clipHook = true;
  }
  S.clipSeek = true; S.clipEnd = b; seek(Math.max(0, a), true);
}
function renderEvList() {
  const r = S.result, st = r.setup, ul = $("#evlist"); if (!ul) return;
  const nm = t => esc(t === "A" ? st.nameA : st.nameB);
  const { items, cands } = pointItems();
  const f = ["A", "B", "cand"].includes(S.evFilter) ? S.evFilter : "A";
  const list = f === "cand" ? cands : f === "all" ? [...items, ...cands].sort((x, y) => x.e.t - y.e.t || (x.kind === "last") - (y.kind === "last"))
    : items.filter(it => it.team === f);   // 한 랠리는 득점한 팀 탭에만 (A·B 에 같은 시각이 겹치지 않게)
  // 탭 숫자
  const cnt = { A: items.filter(i => i.team === "A" && i.kind !== "start").length, B: items.filter(i => i.team === "B" && i.kind !== "start").length,
    cand: cands.length + suspects().filter(e => !e.skipped).length };
  $$("#evFilter button").forEach(b => { const c = cnt[b.dataset.f]; const sp = b.querySelector("i"); if (sp) sp.textContent = c ?? ""; });
  if (!list.length) { ul.innerHTML = `<li class="empty-state">${f === "cand" ? "안 센 후보 장면이 없어요" : "득점이 없어요"}</li>`; return; }
  ul.innerHTML = list.map(it => {
    const e = it.e, other = it.team === "A" ? "B" : "A";
    // 같은 서브로 두 줄(그 서브까지의 랠리 · 그 서브로 시작한 마지막 랠리)이 생기므로 줄마다 자기 고침만 표시:
    // 마지막 랠리 줄은 last_won(마지막 랠리 득점 팀)만, 나머지 줄은 서브 팀 고침·확인·추가·삭제만
    const fix = it.kind === "last" ? (e.last_won ? "팀 고침" : "")
      : e.removed ? "삭제" : e.override ? "팀 고침" : e.confirmed ? "확인" : e.manual ? "추가" : "";
    const sc = it.score ? `<span class="sc"><span style="color:var(--teamAtx,var(--teamA))">${it.score.A}</span>:<span style="color:var(--teamBtx,var(--teamB))">${it.score.B}</span></span>` : `<span class="sc"></span>`;
    let what, btns;
    if (it.kind === "start") {
      what = `<span class="sw" style="background:var(--team${it.team})"></span><span class="nm">경기 시작 · ${nm(it.team)} 서브</span>`;
      btns = `<button class="icon-btn sm" data-a="set" data-team="${other}">${nm(other)} 첫 서브로</button>`;
    } else if (it.kind === "point" || it.kind === "last") {
      what = `<span class="sw" style="background:var(--team${it.team})"></span><span class="nm">${nm(it.team)} 득점${it.kind === "last" ? " · 마지막 랠리" : ""}</span>`;
      btns = `<button class="icon-btn sm" data-a="${it.kind === "last" ? "last" : "set"}" data-team="${other}">${nm(other)} 득점으로 바꾸기</button>`
        + (it.kind === "point" ? (e.manual ? `<button class="icon-btn sm undo" data-a="remove" title="직접 추가한 득점을 취소">추가 취소</button>`
          : `<button class="icon-btn sm" data-a="remove" title="이 랠리가 없었던 것으로 (서브 아님)">득점 아님</button>`) : "");
    } else {
      const why = e.removed ? "지운 장면" : e.no_rally ? "서브 시도 · 뒤에 랠리 없음 (서브 실수?)" : e.rescued ? "놓쳤을 수 있는 서브" : "최종 점수에 맞추려고 뺀 장면";
      what = `<span class="nm cand-why">${why}</span>`;
      btns = `<button class="icon-btn sm" data-a="add" data-team="A">${nm("A")} 득점으로 넣기</button><button class="icon-btn sm" data-a="add" data-team="B">${nm("B")} 득점으로 넣기</button>`
        + (!e.removed ? `<button class="icon-btn sm" data-a="remove">아님</button>` : "");
    }
    const sv = it.sv, flags = sv?.flags?.length && !sv.removed && it.kind !== "cand" ? `<span class="ev-flag">${fmtTime(sv.t)} 서브: ${esc(sv.flags.join(" · "))}</span>` : "";
    return `<li class="ev-item ${e.id === S.selEvent && S.selKind === it.kind ? "cur" : ""} ${fix ? "fixed" : ""} ${it.kind === "cand" ? "cand" : ""}" data-id="${e.id}" data-kind="${it.kind}" data-rs="${it.rs ?? ""}" data-re="${it.re ?? ""}">
      <span class="tm">${it.kind === "point" ? `${fmtTime(it.rs)}<small class="to">→ ${fmtTime(it.re)}</small>` : it.kind === "last" ? `${fmtTime(it.rs)}<small class="to">→ 끝</small>` : fmtTime(e.t)}${fix ? `<span class="fix-tag">✎ ${fix}</span>` : ""}</span>
      <span class="who">${what}${flags}</span>${sc}
      <div class="acts"><button class="icon-btn sm" data-a="watch">▶ ${it.kind === "cand" ? "장면 보기" : it.kind === "start" ? "첫 서브 보기" : "이 랠리 보기"}</button>${btns}</div></li>`;
  }).join("");
  $$(".ev-item", ul).forEach(li => {
    const id = li.dataset.id, kind = li.dataset.kind, rs = +li.dataset.rs, re = li.dataset.re === "" ? null : +li.dataset.re;
    const ev = S.result.events.find(x => x.id === id);
    const watch = () => {
      S.selEvent = id; S.selKind = kind; $$(".ev-item", ul).forEach(x => x.classList.toggle("cur", x === li));
      if (kind === "start") playClip((ev.t_still ?? ev.t) - 2, ev.t + 3);
      else if (kind === "last") playClip(ev.t - 1, ev.t + 25);   // 마지막 랠리: 끝까지 (멈추면 다시 누르기)
      else if (kind === "cand") playClip(rs, re);
      else playClip(rs - 1, re + 1);   // 이전 서브부터 이번 서브까지 = 이 득점이 난 랠리
    };
    li.onclick = e => { if (e.target.closest("button")) return; watch(); };
    $$("button[data-a]", li).forEach(b => b.onclick = async () => {
      const a = b.dataset.a, team = b.dataset.team;
      S.selEvent = id; S.selKind = kind;
      if (a === "watch") { watch(); return; }
      if (a === "set") await patch([{ id, action: "set_server", team }]);
      else if (a === "last") await patch([{ id, action: "set_last_won", team }]);
      else if (a === "remove") await patch([{ id, action: "remove" }]);
      else if (a === "add") await patch([...(ev.removed ? [{ id, action: "restore" }] : []), { id, action: "set_server", team }]);
      // 득점 팀을 바꾸면 그 팀 탭으로 따라가 방금 바꾼 줄을 가운데에 (한 랠리는 한 팀 탭에만 있으므로)
      const ne = S.result?.events.find(x => x.id === id);
      if ((a === "set" || a === "add" || a === "last") && ["A", "B"].includes(S.evFilter)) {
        const to = a === "last" ? ne?.won : ne?.server;
        if (to && to !== S.evFilter) { S.evFilter = to; keepScroll(renderRPanel); }
        S.selEvent = id; S.selKind = a === "last" ? "last" : "point";
        const li = rowOf(id, S.selKind);
        if (li) { $$(".ev-item").forEach(x => x.classList.toggle("cur", x === li)); li.scrollIntoView({ block: "center", behavior: "smooth" }); }
      }
      // 바뀐 결과를 바로 알림: 그 랠리 득점 팀과 랠리 뒤 점수
      if (ne && (a === "set" || a === "add") && ne.server && ne.score) toast(`${fmtTime(ne.t)}에 끝난 랠리 → ${nm(ne.server)} 득점 · 점수 ${ne.score.A}:${ne.score.B}`);
      else if (ne && a === "last" && ne.score_after) toast(`마지막 랠리 → ${nm(ne.won)} 득점 · 최종 ${ne.score_after.A}:${ne.score_after.B}`);
    });
  });
}
/* ---------------- 점수 수정 페이지: 영상 아래 (놓친 득점 추가 · 팀별 득점 · 후보 검토) ---------------- */
function missGaps() {   // 서브 사이가 길게 빈 구간 (놓친 랠리가 있을 만한 곳). 서버가 준 빈 구간 + 25초 넘게 빈 곳
  const r = S.result, live = r.events.filter(e => !e.removed && !e.skipped && e.server).sort((a, b) => a.t - b.t);
  const out = (r.summary.count?.gaps || []).map(([a, b]) => [a, b]);
  for (let i = 1; i < live.length; i++) {
    const a = live[i - 1].rally_end ?? live[i - 1].t, b = live[i].t_still ?? live[i].t;
    if (b - a > 25 && !out.some(([x, y]) => Math.abs(x - a) < 5)) out.push([a, b]);
  }
  out.sort((x, y) => x[0] - y[0]);
  const merged = [];   // 겹치는 구간은 하나로
  for (const [a, b] of out) { const m = merged[merged.length - 1]; if (m && a <= m[1]) m[1] = Math.max(m[1], b); else merged.push([a, b]); }
  return merged.slice(0, 8);
}
function renderEditDock() {
  const d = $("#editDock"); if (!d || !S.result) return;
  const st = S.result.setup, nm = t => esc(t === "A" ? st.nameA : st.nameB);
  const f = ["A", "B", "cand"].includes(S.evFilter) ? S.evFilter : "A";
  if (S.review && f !== "cand") S.evFilter = "cand";
  const g = missGaps();
  d.innerHTML = `<div class="miss-bar">
      <div class="mb-l"><b>놓친 득점 추가</b><span>영상에서 랠리가 끝난 순간 멈추고, 이긴 팀을 누르세요</span></div>
      <span class="mb-now" id="mbNow"></span>
      <button class="miss-btn A" data-add="A" title="키보드 1"><kbd>1</kbd>＋ ${nm("A")} 득점</button>
      <button class="miss-btn B" data-add="B" title="키보드 2"><kbd>2</kbd>＋ ${nm("B")} 득점</button>
    </div>
    ${g.length ? `<div class="mb-gaps"><span>서브 없이 길게 빈 구간 · 놓친 랠리가 있을 수 있어요</span>${g.map(([a, b]) => `<button class="gap-chip" data-t="${a}">${fmtTime(a)} ~ ${fmtTime(b)} <i>${Math.round(b - a)}초</i></button>`).join("")}</div>` : ""}
    <div class="seg ev-tabs big" id="evFilter">${[["A", nm("A") + " 득점"], ["B", nm("B") + " 득점"], ["cand", "후보 · 검토"]].map(([k, l]) => `<button data-f="${k}" class="${(S.review ? "cand" : f) === k ? "on" : ""}">${l} <i></i></button>`).join("")}</div>
    ${(S.review || f === "cand") ? `<div id="rvBox">${reviewHtml()}</div>` : `<p class="desc ev-hint">시간은 랠리 시작 → 끝(다음 서브). 줄을 누르면 그 랠리를 재생해요. 득점 팀이 틀렸으면 바꾸고, 없던 랠리면 '득점 아님'</p>`}
    <ul class="evlist big ${S.review ? "hidden" : ""}" id="evlist"></ul>`;
  $$("#evFilter button", d).forEach(b => b.onclick = () => { S.review = null; S.evFilter = b.dataset.f; keepScroll(renderEditDock); });
  $$("[data-add]", d).forEach(b => b.onclick = () => addMissed(b.dataset.add));
  $$(".gap-chip", d).forEach(b => b.onclick = () => seek(+b.dataset.t, true));
  renderEvList();
  if (S.review || f === "cand") bindReview();
}
async function addMissed(team) {
  if (!video || !S.result) return;
  const r = S.result, st = r.setup, t = video.currentTime;
  const live = r.events.filter(e => !e.removed && !e.skipped && e.server).sort((a, b) => a.t - b.t);
  const last = live[live.length - 1];
  const nm = x => x === "A" ? st.nameA : st.nameB;
  // 서브 팀 = 직전 랠리 승자 → '이 순간 끝난 랠리를 team 이 이김' = 지금 시각에 team 서브 추가.
  // 마지막 서브 뒤이고 마지막 랠리 승자가 아직 없으면 = 영상 마지막 랠리 승자
  const near = r.events.find(e => !e.removed && !e.skipped && e.server && Math.abs(e.t - t) < 3);
  if (near) { toast(`${fmtTime(near.t)}에 이미 센 서브가 있어요. 그 줄에서 득점 팀을 바꾸세요`, true); S.evFilter = near.server; selectEvent(near.id, false); renderEditDock(); return; }
  const lastRally = last && t > last.t && !last.won;
  await patch([lastRally ? { action: "add_point", t, team } : { action: "add_serve", t, team }]);
  const ne = S.result.events.filter(e => e.manual && !e.removed).sort((a, b) => Math.abs(a.t - t) - Math.abs(b.t - t))[0];
  S.evFilter = team; S.review = null; keepScroll(renderEditDock);
  if (ne) { S.selEvent = ne.id; S.selKind = lastRally ? "last" : "point"; const li = rowOf(ne.id, S.selKind); if (li) { $$(".ev-item").forEach(x => x.classList.toggle("cur", x === li)); li.scrollIntoView({ block: "center", behavior: "smooth" }); } }
  const sc = ne?.score_after || ne?.score;
  toast(`${fmtTime(t)}에 끝난 랠리 → ${nm(team)} 득점 추가${sc ? ` · 점수 ${sc.A}:${sc.B}` : ""} · 잘못 넣었으면 그 줄의 '추가 취소'`);
}

/* ---------------- 대회 정보 (스코어보드 · 저장 파일 이름) ---------------- */
const EVENTS = ["남복", "여복", "혼복", "남단", "여단"];
function titleFields(st) {
  return `<div class="field"><label>대회명</label><input class="sw-in" id="tTour" value="${esc(st.tournament || "")}" maxlength="40" placeholder="예: 한국건강관리협회"></div>
    <div class="field"><label>종목</label><div class="seg" id="tEvent">${EVENTS.map(x => `<button data-v="${x}" class="${st.event === x ? "on" : ""}">${x}</button>`).join("")}</div></div>
    <div class="field"><label>급수 · 조</label><input class="sw-in" id="tDiv" value="${esc(st.division || "")}" maxlength="20" placeholder="예: D조"></div>
    <p class="desc">스코어보드 상단에 <b id="tPrev">${esc(titleText(st) || "대회명 / 종목 급수")}</b>를 함께 표시해요 · 점수 규칙·게임 표시는 빼고 대회 정보로 교체돼요</p>`;
}
let titleT;
// 적는 대로 영상 위에 바로 그리고, 0.7초 뒤 저장 (입력 칸은 다시 그리지 않아 커서가 안 튐)
function bindTitleFields(st, save) {
  const t = $("#tTour"), d = $("#tDiv"); if (!t) return;
  const live = () => {
    const upd = { tournament: t.value.trim(), division: d.value.trim() };
    Object.assign(st, upd);
    if (S.result?.setup === st) { Object.assign(S.fmt, upd); S._resultDraftTs = Date.now() / 1000; }
    if (S.man?.setup === st) S._manualDraftTs = Date.now() / 1000;
    saveLocal();
    const tp = $("#tPrev"); if (tp) tp.textContent = titleText(st) || "대회명 / 종목 급수";
    const fp = $("#fnPrev"); if (fp) fp.textContent = saveName(st) + ".mp4";
    lastStateKey = ""; if (S.step <= 4) drawOverlay();
    clearTimeout(titleT); titleT = setTimeout(() => save(upd, true), 700);
  };
  t.oninput = live; d.oninput = live;
  [t, d].forEach(i => i.addEventListener("keydown", e => { if (e.key === "Enter") i.blur(); }));
  $$("#tEvent button").forEach(b => b.onclick = () => save({ event: st.event === b.dataset.v ? "" : b.dataset.v }));
}
// 받을 파일 이름 미리보기 (서버 save_name 과 같은 규칙)
function saveName(st) {
  const stem = (S.meta?.name || S.vid || "").replace(/\.[^.]+$/, "");
  const m = stem.match(/^(\d{8})[_\-\s]*(.*)$/);
  const d = new Date((S.meta?.created || Date.now() / 1000) * 1000);
  const date = m ? m[1] : `${d.getFullYear()}${String(d.getMonth() + 1).padStart(2, "0")}${String(d.getDate()).padStart(2, "0")}`;
  return [date, st.tournament, st.event, m ? m[2] : stem].map(x => String(x || "").trim().replace(/[\\/:*?"<>|\s]+/g, "")).filter(Boolean).join("_");
}

/* ---------------- 검토: 최종 점수와 개수 비교 · 의심 서브 · 하나씩 고치기 ---------------- */
// 의심 순서 (사람이 확인·수정한 건 빠짐)
function suspects() {
  return (S.result?.events || []).filter(e => !e.removed && e.kind !== "point" && (e.suspect || 0) > 0)
    .sort((a, b) => b.suspect - a.suspect);
}
function reviewHtml() {
  const r = S.result, c = r.summary.count || {}, nm = t => esc(t === "A" ? r.setup.nameA : r.setup.nameB);
  const sus = suspects(), extra = c.extra;
  let head;
  if (c.expected == null) head = `찾은 서브 <b>${c.found ?? "-"}</b>개 · 위에 실제 최종 점수를 넣으면 개수가 맞는지 확인하고 의심 서브를 골라 드려요`;
  else if (extra > 0) head = `최종 ${r.setup.final.A}:${r.setup.final.B} → 랠리 <b>${c.expected}</b>개인데 서브 <b>${c.found}</b>개 · <b class="warn-t">${extra}개 더 셈</b>. 아래 의심 순서대로 보고 가짜는 '서브 아님'`;
  else if (extra < 0) head = `최종 ${r.setup.final.A}:${r.setup.final.B} → 랠리 <b>${c.expected}</b>개인데 서브 <b>${c.found}</b>개 · <b class="warn-t">${-extra}개 덜 셈</b>. 아래 빈 구간에서 빠진 서브를 찾아 '지금 시점에 서브 추가'`;
  else head = `최종 ${r.setup.final.A}:${r.setup.final.B} → 랠리 ${c.expected}개 = 서브 ${c.found}개 · 개수 맞음${sus.length ? ". 서브 팀이 의심스러운 것만 확인해 보세요" : ""}`;
  const show = sus.slice(0, Math.max(5, (extra > 0 ? extra : 0) + 3));
  const list = show.map((e, k) => `<li data-id="${e.id}"><span class="rk">${k + 1}</span><span class="tm">${fmtTime(e.t)}</span>
      <span class="wy">${e.skipped ? '<b class="warn-t">뺀 서브</b> · ' : e.server ? `${nm(e.server)} 서브 · ` : ""}${esc((e.why || []).join(" · "))}</span><span class="sv">${e.suspect.toFixed(1)}</span></li>`).join("");
  const gaps = extra != null && extra < 0 && c.gaps?.length ? `<p class="desc">서브가 빠졌을 만한 긴 빈 구간: ${c.gaps.map(([a, b]) => `<a href="#" class="gap" data-t="${a}">${fmtTime(a)}~${fmtTime(b)}</a>`).join(" · ")}</p>` : "";
  if (S.review) return reviewCard();
  // 예비 서브: 서브 사이가 길게 빈 곳에서 '1명 흔들림 허용'으로 다시 찾은 후보. 확인하면 정식 서브가 된다
  // 서브 시도: 서브 대형은 맞는데 뒤에 랠리가 없음 (서브 실수 · 다시 서브). 서브 실수였으면 서브한 팀을 눌러 넣는다
  const spares = r.events.filter(e => (e.rescued || e.no_rally) && e.skipped && !e.removed);
  const spareHtml = spares.length ? `<div class="spare"><p class="rv-head">놓쳤을 수 있는 서브 <b>${spares.length}</b>개 · 장면을 보고 서브면 넣은 팀을, 아니면 '아님'</p>
    <ol class="sus spare-list">${spares.map(e => `<li data-id="${e.id}"><span class="tm">${fmtTime(e.t)}${e.no_rally ? ` <small title="서브 대형은 맞는데 뒤에 랠리가 없어요. 서브 실수였으면 서브한 팀을 누르세요">서브 실수?${e.retry ? ` · ${e.retry}번 시도` : ""}</small>` : ""}</span>
      <span class="sp-btns"><button class="icon-btn sm" data-sa="watch">보기</button><button class="icon-btn sm" data-sa="A">${nm("A")} 서브</button><button class="icon-btn sm" data-sa="B">${nm("B")} 서브</button><button class="icon-btn sm" data-sa="remove">아님</button></span></li>`).join("")}</ol></div>` : "";
  void spareHtml; void gaps;   // 놓쳤을 수 있는 서브는 아래 후보 목록, 빈 구간은 '놓친 득점 추가' 바에서
  return `<div class="review">
    <p class="rv-head">${head}</p>
    ${show.length ? `<div class="rv-sub">의심 서브 <span>판정이 의심스러운 순서 · 누르면 그 장면부터 검토</span></div><ol class="sus">${list}</ol><button class="cta sm" id="rvStart">검토 시작 · 의심 순서대로 ${show.length}개 보기</button>` : ""}
    <div class="rv-sub" style="margin-top:12px">안 센 장면 <span>놓쳤을 수 있는 서브 · 최종 점수에 맞추려고 뺀 장면 · 지운 장면</span></div></div>`;
}
function reviewCard() {
  const rv = S.review, r = S.result, e = r.events.find(x => x.id === rv.ids[rv.i]);
  const nm = t => esc(t === "A" ? r.setup.nameA : r.setup.nameB);
  if (!e) return `<div class="review on"><p class="rv-head">검토할 서브가 없어요</p><button class="icon-btn sm" id="rvEnd">검토 끝내기</button></div>`;
  const st = e.removed ? "서브 아님으로 바꿈" : e.confirmed ? "맞음으로 확인함" : e.override ? `${nm(e.override)} 서브로 고침` : e.skipped ? "지금은 뺀 상태" : `지금 판정: ${nm(e.server)} 서브`;
  return `<div class="review on">
    <div class="rv-title">검토 중 · 장면 앞뒤 3초 반복</div>
    <div class="rv-top"><span class="ix">${rv.i + 1} / ${rv.ids.length}</span><b>${fmtTime(e.t)}</b><span class="st">${st}</span></div>
    <p class="desc">${esc((e.why || []).join(" · ")) || "의심 이유 없음"}</p>
    <div class="rv-btns">
      <button class="icon-btn" data-r="remove">서브 아님 <kbd>X</kbd></button>
      <button class="icon-btn" data-r="confirm">맞음 <kbd>Enter</kbd></button>
      <button class="icon-btn" data-r="A" style="border-color:var(--teamA)">${nm("A")} 서브 <kbd>A</kbd></button>
      <button class="icon-btn" data-r="B" style="border-color:var(--teamB)">${nm("B")} 서브 <kbd>B</kbd></button>
    </div>
    <div class="rv-nav"><button class="icon-btn sm" data-r="prev">이전</button><button class="icon-btn sm" data-r="next">다음 <kbd>N</kbd></button><button class="icon-btn sm" id="rvEnd">검토 끝내기</button></div>
  </div>`;
}
function reviewGo(i) {
  const rv = S.review; if (!rv) return;
  rv.i = Math.max(0, Math.min(rv.ids.length - 1, i));
  const e = S.result.events.find(x => x.id === rv.ids[rv.i]);
  if (e) { rv.t = e.t; seek(e.t - 3, true); selectEvent(e.id, false); }
  renderRPanel();
}
async function reviewAct(a) {
  const rv = S.review; if (!rv) return;
  const id = rv.ids[rv.i];
  if (a === "next") return reviewGo(rv.i + 1);
  if (a === "prev") return reviewGo(rv.i - 1);
  if (a === "A" || a === "B") await patch([{ id, action: "restore" }, { id, action: "set_server", team: a }, { id, action: "confirm" }]);
  else if (a === "confirm") await patch([{ id, action: "confirm" }]);
  else if (a === "remove") await patch([{ id, action: "remove" }]);
  if (rv.i + 1 < rv.ids.length) reviewGo(rv.i + 1);
  else { toast("검토를 마쳤어요. 개수와 점수를 확인하세요"); S.review = null; renderRPanel(); }
}
function renderReview() {
  const d = $("#rvDock"); if (!d || !S.result) return;
  d.innerHTML = reviewHtml(); bindReview();
}
function bindSpares() {
  $$(".spare-list li").forEach(li => $$("button[data-sa]", li).forEach(b => b.onclick = async ev => {
    ev.stopPropagation();
    const id = li.dataset.id, a = b.dataset.sa, e = S.result.events.find(x => x.id === id);
    if (a === "watch") { seek((e.t_still ?? e.t) - 1.5, true); return; }
    if (a === "remove") await patch([{ id, action: "remove" }]);
    else await patch([{ id, action: "set_server", team: a }]);
  }));
}
function bindReview() {
  bindSpares();
  $("#rvStart")?.addEventListener("click", () => { S.review = { ids: suspects().slice(0, Math.max(5, (S.result.summary.count?.extra > 0 ? S.result.summary.count.extra : 0) + 3)).map(e => e.id), i: 0 }; reviewGo(0); });
  $("#rvEnd")?.addEventListener("click", () => { S.review = null; S.evFilter = "cand"; renderRPanel(); });
  $$(".review [data-r]").forEach(b => b.onclick = () => reviewAct(b.dataset.r));
  $$(".sus li").forEach(li => li.onclick = () => { const ids = $$(".sus li").map(x => x.dataset.id); S.review = { ids, i: ids.indexOf(li.dataset.id) }; reviewGo(S.review.i); });
  $$(".review .gap").forEach(a => a.onclick = ev => { ev.preventDefault(); seek(+a.dataset.t, true); });
}

// 다시 그려도 보던 자리 그대로: 목록·오른쪽 패널·페이지 스크롤을 기억했다가 되돌린다
function keepScroll(fn) {
  const ul = $("#evlist"), rp = $("#rpanel");
  const s = { ul: ul?.scrollTop, rp: rp?.scrollTop, win: window.scrollY };
  fn();
  const ul2 = $("#evlist"), rp2 = $("#rpanel");
  if (ul2 && s.ul != null) { ul2.style.scrollBehavior = "auto"; ul2.scrollTop = s.ul; ul2.style.scrollBehavior = ""; }
  if (rp2 && s.rp != null) rp2.scrollTop = s.rp;
  window.scrollTo(0, s.win);
}
async function patch(body) {
  try {
    S.result = await api(`/api/videos/${S.vid}/events`, { method: "PATCH", json: body });
    if (body[0]?.id) S.selEvent = body[0].id;   // 방금 고친 서브를 표시해 둔다
    lastStateKey = null; renderWorm(); keepScroll(renderRPanel);
  } catch (e) { toast(e.message, true); }
}
function rowOf(id, kind) {
  return (kind && $(`.ev-item[data-id="${id}"][data-kind="${kind}"]`)) || $(`.ev-item[data-id="${id}"]:not([data-kind="last"])`) || $(`.ev-item[data-id="${id}"]`);
}
function selectEvent(id, doSeek, kind) {
  S.selEvent = id; if (kind) S.selKind = kind; const e = S.result.events.find(x => x.id === id);
  const li = rowOf(id, kind);
  $$(".ev-item").forEach(x => x.classList.toggle("cur", x === li));
  li?.scrollIntoView({ block: "nearest" });
  if (doSeek && e) seek(kind === "last" ? e.t - 1.0 : e.t_still - 1.0);
}
function markCurrent(t) {
  const rows = $$(".ev-item:not(.cand)");
  const hit = rows.find(li => li.dataset.kind === "point" && +li.dataset.rs <= t && t < +li.dataset.re)
    || rows.find(li => li.dataset.kind === "last" && +li.dataset.rs <= t);
  const key = hit ? hit.dataset.id + hit.dataset.kind : null;
  if (key === S._curEv) return; S._curEv = key;
  rows.forEach(li => li.style.outline = li === hit ? "2px solid color-mix(in srgb,var(--accent) 60%,transparent)" : "");
}

/* 점수 합성 영상 */
async function startRender() {
  try { S.renderJob = await api(`/api/videos/${S.vid}/render`, { method: "POST" }); pollRender(); }
  catch (e) { toast(e.message, true); }
}
function pollRender() {
  const btn = $("#renderBtn"); if (!btn || !S.renderJob) return;
  btn.disabled = true;
  const tick = async () => {
    if (!S.renderJob || S.step !== 7) return;
    try {
      const j = await api(`/api/jobs/${S.renderJob.id}`);
      const b = $("#renderBtn"); if (b) b.textContent = `점수 영상 만드는 중 ${Math.round(j.progress * 100)}%`;
      if (j.state === "done") { S.renderJob = null; S.meta.has_overlay = true; toast("점수 영상을 만들었어요"); renderResult($("#view")); return; }
      if (["error", "cancelled"].includes(j.state)) { S.renderJob = null; toast("점수 영상 만들기 실패: " + j.error, true); if (b) { b.disabled = false; b.textContent = "점수 영상 만들기"; } return; }
    } catch (e) { S.renderJob = null; toast(e.message, true); return; }
    setTimeout(tick, 1000);
  };
  tick();
}

/* =========================================================
   직접 기록 — 코트·선수 지정 없이 득점 시각만 (S.step = 8, S.mstep: 1 방식 · 2 설정 · 3 기록 · 4 저장)
   득점 목록은 서버 manual.json, 점수 영상용 result.json 은 서버가 만든다 (main.manual_play 와 같은 규칙)
   ========================================================= */
const MSTEPS = ["영상 업로드", "방식 고르기", "경기 설정", "점수 기록", "저장"];
const M_RULES = { 21: { deuce: true, cap: 30, gtw: 2 }, 15: { deuce: true, cap: 21, gtw: 2 }, 25: { deuce: false, cap: 25, gtw: 1 } };
const mDefault = () => ({ nameA: "팀 A", nameB: "팀 B", target: 21, games_to_win: 1, first: "A", scoreA: 0, scoreB: 0, game: 1,
  ours: "A", ours_row: "bottom", mode: "doubles", scoreboard: true, scoreboard_scale: 1, tournament: "", event: "", division: "" });
let mSaveT = null, mPlayCache = null, mUndo = [], mBannerT = null, mDrag = null;

function mRules(target) { return M_RULES[target] || { deuce: true, cap: target + 9, gtw: 2 }; }
function mGameOver(a, b, target) {
  const r = mRules(target), hi = Math.max(a, b), lo = Math.min(a, b);
  return r.deuce ? hi >= r.cap || (hi >= target && hi - lo >= 2) : hi >= target;
}
// 득점 목록 → 득점마다 표시 상태 + 요약 (경기 끝난 뒤 득점은 over_extra 로 셈)
function manualPlay(st, points) {
  const target = +st.target > 0 ? +st.target : null, gtw = 1;   // 늘 단판
  let score = { A: +st.scoreA || 0, B: +st.scoreB || 0 }, game = +st.game || 1, server = st.first || "A", over = false, extra = 0, overAt = -1;
  const games = [], out = [];
  [...points].sort((a, b) => a.t - b.t).forEach((p, i) => {
    score = { ...score, [p.team]: score[p.team] + 1 }; server = p.team;
    const shown = { ...p, score: { ...score }, server, game, game_end: false };
    if (over) { extra++; if (overAt < 0) overAt = i; }
    else if (target && mGameOver(score.A, score.B, target)) {
      games.push({ ...score, winner: p.team }); shown.game_end = true;
      if (games.filter(g => g.winner === p.team).length >= gtw) { over = true; shown.match_end = true; }
      else { game++; score = { A: 0, B: 0 }; }
    }
    out.push(shown);
  });
  return { list: out, summ: { score: out.length ? out[out.length - 1].score : score, game, games, over, over_extra: extra, over_at: overAt, rallies: out.length, target, gtw } };
}
function mPlay() { return mPlayCache || (mPlayCache = manualPlay(S.man.setup, S.man.points)); }
function mChanged(now = false, keepConfirm = false) {
  mPlayCache = null; if (!keepConfirm) S.man.confirmed = false;
  S._manualDraftTs = Date.now() / 1000; saveLocal();
  clearTimeout(mSaveT); mSaveT = setTimeout(mSaveNow, now ? 0 : 600);
  const tag = $("#mSaved"); if (tag) { tag.textContent = "저장 중"; tag.classList.remove("ok"); }
}
async function mSaveNow() {
  clearTimeout(mSaveT); mSaveT = null;
  try {
    const savedDraftTs = S._manualDraftTs;
    await api(`/api/videos/${S.vid}/manual`, { method: "PUT", json: S.man });
    if (S._manualDraftTs === savedDraftTs) {
      S._manualDraftTs = 0; saveLocal();
      const tag = $("#mSaved"); if (tag) { tag.textContent = "자동 저장됨"; tag.classList.add("ok"); }
    }
    S.meta.has_result = true;
  } catch (e) { toast("저장하지 못했어요: " + e.message, true); }
}
// 규칙과 맞는지: null = 맞음 · {title, body}
function mCheck() {
  const { summ } = mPlay(), st = S.man.setup;
  if (!summ.target) return null;
  const rule = `${summ.target}점 ${summ.gtw > 1 ? "3게임" : "단판"}`;
  if (summ.over_extra) return { rule, title: "설정 점수와 최종 점수가 맞지 않아요", body: `${rule}이면 ${summ.over_at}번째 득점에서 경기가 끝나요. 그 뒤로 득점이 ${summ.over_extra}개 더 있어요.`, why: ["팀을 잘못 누른 득점이 있거나", "경기가 끝난 뒤 장면에서 눌렀을 수 있어요"] };
  if (!summ.over) return { rule, title: "설정 점수와 최종 점수가 맞지 않아요", body: `${rule}으로 설정했는데, 아직 경기가 끝나지 않았어요.`, why: ["영상이 경기 끝 전에 끝났거나", "누르지 못한 득점이 있을 수 있어요"] };
  return null;
}
const mName = k => S.man.setup["name" + k] || "팀 " + k;
const mRuleText = st => +st.target > 0 ? `${st.target}점 단판` : "자유";

/* ---- 이동 ---- */
async function goM(n) {
  S.step = 8; S.mstep = n;
  if (n >= 2 && !S.man) await mLoad();
  history.replaceState(null, "", `#/v/${S.vid}/m${n}`);
  api(`/api/videos/${S.vid}/meta`, { method: "PATCH", json: { mstep: n, ...(n >= 2 ? { mode: "manual" } : {}) } }).catch(() => { });
  render();
}
async function mLoad() {
  let m = null; try { m = await api(`/api/videos/${S.vid}/manual`); } catch { }
  S.man = { setup: { ...mDefault(), ...(m?.setup || {}) }, points: m?.points || [], highlights: m?.highlights || [], confirmed: !!m?.confirmed };
  const loc = loadLocal(S.vid);
  if (loc?.manual && (loc.manualDraftTs || 0) > (m?.updated || 0)) {
    S.man = loc.manual;
    S._manualDraftTs = loc.manualDraftTs;
    saveLocal();
    await mSaveNow();
  }
  S.mHlStart = null;
  mPlayCache = null; mUndo = [];
}
function renderMStepper() {
  const s = $("#stepper"), cur = S.mstep;
  if (cur === 1 && S.mode !== "manual") {
    s.innerHTML = `<button class="step done" data-i="0"><b>✓</b>영상 업로드</button><button class="step active" data-i="1"><b>2</b>방식 고르기</button>
      <div class="step-ph">다음 단계는 고른 방식에 따라 달라져요</div>`;
  } else {
    const mx = S.man?.setup ? 4 : 2;
    s.innerHTML = MSTEPS.map((n, i) => `<button class="step ${i < cur ? "done" : ""} ${i === cur ? "active" : ""} ${i > mx ? "locked" : ""}" data-i="${i}"><b>${i < cur ? "✓" : i + 1}</b>${n}</button>`).join("");
  }
  $$(".step", s).forEach(d => d.onclick = () => { const i = +d.dataset.i; if (i === 0) { go(0); return; } if (i <= (S.man?.setup ? 4 : 2)) goM(i); });
}
function renderManual(v) {
  stopVideoLoop();
  if (S.mstep === 1 || !S.mode) return renderChoose(v);
  if (S.mstep === 2) return renderMSetup(v);
  if (S.mstep === 3) return renderMRecord(v);
  return renderMSave(v);
}

/* ---- 1 · 방식 고르기 ---- */
function renderChoose(v) {
  const auto = S.mode === "auto" && (S.config || S.result), man = S.mode === "manual";
  v.innerHTML = `<main class="wide"><section class="mode-pick">
    <div class="mp-head"><h1 class="display">점수를 어떻게 셀까요?</h1>
      <p>둘 다 마지막에 점수판이 합성된 영상을 만들어요. 나중에 다른 방식으로 바꿀 수도 있어요.</p></div>
    <div class="mp-grid">
      <article class="card mode-card ai"><svg class="mc-art" viewBox="0 0 140 96" aria-hidden="true"><path d="M34 8h72l22 80H12z" class="ct"/><path d="M23 48h94M70 8v80M30 22h80M18 72h104" class="ln"/><path d="M55 30 Q70 52 86 66" class="tr"/><circle cx="55" cy="28" r="5" class="pA"/><circle cx="84" cy="20" r="5" class="pA"/><circle cx="86" cy="66" r="6" class="pB"/><circle cx="48" cy="76" r="6" class="pB"/></svg>
        <div class="mc-top"><span class="mc-ic ai"><svg width="30" height="30" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="3" y="4" width="18" height="16" rx="2"/><path d="M3 12h18M12 4v16"/><circle cx="7.5" cy="8" r="1.4" fill="currentColor"/><circle cx="16.5" cy="16" r="1.4" fill="currentColor"/></svg></span>
          <div><h2>AI 자동 분석</h2><p>선수 움직임으로 서브를 찾아 점수를 셉니다</p></div></div>
        <ol class="mc-steps"><li><b>1</b>코트 꼭짓점과 선수 4명 지정</li><li><b>2</b>경기 설정</li><li><b>3</b>서버에서 분석 (10분 영상 약 5~8분)</li><li><b>4</b>틀린 서브만 고치고 저장</li></ol>
        <div class="mc-tags"><span>고정 카메라 영상</span><span>긴 경기 · 여러 영상</span></div>
        <button class="mc-go" id="pickAuto">${auto ? "AI 분석 이어서 하기" : "AI로 분석하기"}</button>
      </article>
      <article class="card mode-card man"><div class="mc-art keys" aria-hidden="true"><span class="k A">A</span><span class="k B">B</span></div>
        <span class="mc-badge">설정 없이 바로</span>
        <div class="mc-top"><span class="mc-ic man"><svg width="30" height="30" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M8 13V5.5a1.5 1.5 0 0 1 3 0V12"/><path d="M11 11.5V4a1.5 1.5 0 0 1 3 0v7.5"/><path d="M14 11.5V6a1.5 1.5 0 0 1 3 0v8a6 6 0 0 1-6 6h-.5a6 6 0 0 1-4.6-2.2L3.5 14.6a1.6 1.6 0 0 1 2.4-2.1L8 14.5"/></svg></span>
          <div><h2>직접 기록</h2><p>영상을 보며 득점할 때마다 한 번씩 누르면 끝</p></div></div>
        <ol class="mc-steps"><li><b>1</b>팀 이름 · 점수 규칙 · 첫 서브</li><li><b>2</b>랠리가 끝날 때 득점 팀 버튼 <kbd>A</kbd> <kbd>B</kbd></li><li><b>3</b>누른 시각에 맞춰 점수판이 바뀐 영상 저장</li></ol>
        <div class="mc-tags"><span>코트 · 선수 지정 없음</span><span>카메라가 움직여도 OK</span><span>점수는 내 기록 그대로</span></div>
        <button class="mc-go" id="pickMan">${man && S.man?.points?.length ? `직접 기록 이어서 하기 · 득점 ${S.man.points.length}개` : "직접 기록하기"}</button>
      </article>
    </div>
    <p class="mp-foot">직접 기록한 득점 시각은 AI 학습 정답(랠리 끝 · 득점 팀)으로도 쓸 수 있어요.</p>
  </section></main>`;
  $("#pickAuto").onclick = async () => {
    await api(`/api/videos/${S.vid}/meta`, { method: "PATCH", json: { mode: "auto" } }).catch(() => { });
    openVideo(S.vid);   // 서버가 보관해 둔 AI 결과를 되살린다
  };
  $("#pickMan").onclick = async () => {
    if (S.mode === "auto" && S.result && !confirm("AI 분석 결과가 있어요. 직접 기록으로 바꾸면 점수 영상은 직접 기록한 점수로 만들어져요 (AI 결과는 따로 보관돼서 다시 AI로 바꾸면 돌아와요). 바꿀까요?")) return;
    S.mode = "manual"; await mLoad(); goM(S.man.points.length ? 3 : 2);
  };
}

/* ---- 2 · 경기 설정 ---- */
function mSetupNow() { const st = S.man.setup; return { ...st, target: +st.target > 0 ? +st.target : 0 }; }
function mDrawPreview() {
  const g = $("#ov"); if (!g) return; g.innerHTML = "";
  const st = S.man.setup;
  drawScoreboard(g, { score: { A: +st.scoreA || 0, B: +st.scoreB || 0 }, server: st.first, game: +st.game || 1 }, mSetupNow(), S.meta.width / 1600);
}
function renderMSetup(v) {
  const st = S.man.setup, m = S.meta, free = !(+st.target > 0) || ![21, 25].includes(+st.target);
  const seg = (g, opts, cur) => `<div class="seg" data-g="${g}">${opts.map(([val, l]) => `<button data-v="${val}" class="${String(cur) === String(val) ? "on" : ""}">${l}</button>`).join("")}</div>`;
  const sb = (t, k) => `<div class="box"><span class="nm" style="color:var(--team${t}tx,var(--team${t}))">${esc(mName(t))}</span><b>${+st[k] || 0}</b>
      <span class="pm"><button data-k="${k}" data-d="1" aria-label="${esc(mName(t))} 시작 점수 올리기">+</button><button data-k="${k}" data-d="-1" aria-label="${esc(mName(t))} 시작 점수 내리기">−</button></span></div>`;
  const ruleCur = free ? "free" : String(+st.target);
  v.innerHTML = `<main>
    <section class="card stage-wrap">
      <div class="stage-top"><span class="chip"><span class="dot" style="background:var(--court)"></span>스코어보드 미리보기</span><span class="chip">코트 · 선수 지정 없이 이대로 시작해요</span></div>
      <div class="player-wrap" style="aspect-ratio:${m.width}/${m.height}">
        <img src="/api/videos/${S.vid}/frames/${Math.round(m.frames * 0.1)}?w=1280" alt="경기 영상 첫 장면" style="width:100%;height:100%;object-fit:contain;display:block">
        <svg class="ov" id="ov" viewBox="0 0 ${m.width} ${m.height}"></svg>
      </div>
      <div class="m-tips"><div><b>1 · 설정</b><span>팀 이름과 점수 규칙만</span></div><div><b>2 · 기록</b><span>랠리가 끝나는 순간 득점 팀 버튼</span></div><div><b>3 · 저장</b><span>누른 시각에 점수가 바뀐 영상</span></div></div>
    </section>
    <aside class="card panel m-setup">
      <h2>경기 설정</h2><p class="desc">나머지는 기록하면서 바꿔도 돼요.</p>
      <div class="field"><label>팀 이름</label>
        <div class="m-team A"><i></i><kbd>A</kbd><input id="mNameA" value="${esc(st.nameA)}" maxlength="12" aria-label="팀 A 이름"></div>
        <div class="m-team B"><i></i><kbd>B</kbd><input id="mNameB" value="${esc(st.nameB)}" maxlength="12" aria-label="팀 B 이름"></div>
        <p class="hint-s">화면 위쪽(먼 쪽)에서 시작하는 팀을 A로 하면 헷갈리지 않아요</p></div>
      <div class="field"><label>점수 규칙</label>
        <div class="seg big" id="mRule">${[["21", "<b>21</b>점"], ["25", "<b>25</b>점"], ["free", "자유"]].map(([val, l]) => `<button data-v="${val}" class="${ruleCur === val ? "on" : ""}">${l}</button>`).join("")}</div>
        ${free ? `<div class="m-free"><label for="mTarget">목표 점수</label><input type="number" id="mTarget" min="1" max="99" value="${+st.target > 0 ? +st.target : ""}" placeholder="비우면 제한 없음"><span>점</span></div>` : ""}
        <p class="hint-s">${+st.target === 25 ? "25점이면 바로 끝 (듀스 없음)" : +st.target > 0 ? `${+st.target - 1}:${+st.target - 1}부터는 2점 차${+st.target === 21 ? ", 30점이면 끝" : ""}` : "점수 제한 없이 기록해요"} · 저장할 때 최종 점수가 규칙에 맞는지 확인해 드려요</p></div>
      <div class="field"><label>첫 서브</label>${seg("first", [["A", esc(mName("A"))], ["B", esc(mName("B"))]], st.first)}</div>
      ${titleFields(st)}
      <div class="field"><label>우리 팀</label>${seg("ours", [["A", esc(mName("A"))], ["B", esc(mName("B"))]], st.ours)}</div>
      <div class="field"><label>스코어보드 팀 위치 변경</label>${seg("ours_row", [["top", "우리 팀 위"], ["bottom", "우리 팀 아래"]], st.ours_row)}</div>
      ${boardScaleField(st, "manualBoardScale")}
      <details class="field more"${+st.scoreA || +st.scoreB ? " open" : ""}><summary>경기 중간부터 찍은 영상이면 · 시작 점수</summary>
        <div class="score-in">${sb("A", "scoreA")}<span class="vs">VS</span>${sb("B", "scoreB")}</div>
</details>
      <button class="cta" id="mStart">점수 기록 시작 ▶</button>
      <button class="link-btn" id="toAuto">AI 분석으로 바꾸기</button>
    </aside></main>`;
  mDrawPreview();
  const upd = (o, rerender = true) => { Object.assign(st, o); mChanged(); if (rerender) renderMSetup(v); else mDrawPreview(); };
  ["A", "B"].forEach(k => { const i = $("#mName" + k); i.oninput = () => upd({ ["name" + k]: i.value.trim() || "팀 " + k }, false); i.onchange = () => renderMSetup(v); i.onkeydown = e => { if (e.key === "Enter") i.blur(); }; });
  $$("#mRule button").forEach(b => b.onclick = () => {
    const val = b.dataset.v;
    if (val === "free") upd({ target: [21, 25].includes(+st.target) ? null : st.target });
    else upd({ target: +val });
  });
  const ti = $("#mTarget"); if (ti) { ti.oninput = () => upd({ target: +ti.value > 0 ? +ti.value : null }, false); ti.onchange = () => renderMSetup(v); }
  $$(".seg[data-g]", v).forEach(s => $$("button", s).forEach(b => b.onclick = () => {
    const g = s.dataset.g, val = ["games_to_win", "game"].includes(g) ? +b.dataset.v : b.dataset.v; upd({ [g]: val });
  }));
  bindBoardScale(v, "manualBoardScale", scale => upd({ scoreboard_scale: scale }, false));
  $$(".pm button", v).forEach(b => b.onclick = () => upd({ [b.dataset.k]: clamp((+st[b.dataset.k] || 0) + +b.dataset.d, 0, 40) }));
  bindTitleFields(st, (o, quiet) => upd(o, !quiet));
  $("#mStart").onclick = async () => { await mSaveNow(); goM(3); };
  $("#toAuto").onclick = () => goM(1);
}

/* ---- 3 · 점수 기록 ---- */
function mStateAt(t) {
  const st = S.man.setup;
  let s = { score: { A: +st.scoreA || 0, B: +st.scoreB || 0 }, server: st.first || "A", game: +st.game || 1, i: -1, prev: null };
  mPlay().list.forEach((e, i) => { if (e.t <= t + 1e-3) s = { score: e.score, server: e.server, game: e.game, i, prev: s, e }; });
  return s;
}
function mAddPoint(team) {
  if (!video) return;
  const t = Math.round(video.currentTime * 100) / 100, pts = S.man.points;
  if (pts.some(p => Math.abs(p.t - t) < 0.4)) { toast("방금 같은 자리에 기록했어요", true); return; }
  if (mPlay().summ.over && !confirm(`이미 경기가 끝났어요 (${mPlay().summ.score.A}:${mPlay().summ.score.B}). 그래도 득점을 기록할까요?`)) return;
  const p = { t, team }; pts.push(p); pts.sort((a, b) => a.t - b.t); mUndo.push(p);
  mChanged(); const pl = mPlay(), i = pl.list.findIndex(e => e.t === t && e.team === team), e = pl.list[i];
  S.mSel = i;
  mBanner(`${i + 1}번 랠리 · ${esc(mName(team))} 득점 · ${e.score.A}:${e.score.B}${e.match_end ? " · 경기 끝" : e.game_end ? ` · ${e.game}게임 끝` : ""}`, team, true);
  if (e.match_end) toast(`경기 끝 ${e.score.A}:${e.score.B} · 다 봤으면 '기록 끝내고 저장하기'를 누르세요`);
  mRefresh();
}
function mUndoLast() {
  const pts = S.man.points;
  let p = mUndo.pop();
  while (p && !pts.includes(p)) p = mUndo.pop();
  if (!p) { const t = video?.currentTime ?? 0; p = [...pts].reverse().find(q => q.t <= t + .05); }
  if (!p) { toast("되돌릴 기록이 없어요"); return; }
  pts.splice(pts.indexOf(p), 1); S.mSel = -1; mChanged();
  mBanner(`${fmtTime(p.t)} ${esc(mName(p.team))} 득점을 지웠어요`, null, false); mRefresh();
}
/* 하이라이트: S = 시작 · E = 끝 */
const fmtT1 = t => `${fmtTime(t)}.${Math.floor((t % 1) * 10)}`;
function mHlStart() {
  if (!video) return;
  S.mHlStart = Math.round(video.currentTime * 100) / 100; S.mTab = "hl";
  mBanner(`하이라이트 시작 ${fmtT1(S.mHlStart)} · 끝나는 곳에서 <b>E</b>`, null, false); mRefresh();
}
function mHlEnd() {
  if (!video) return;
  const t = Math.round(video.currentTime * 100) / 100;
  if (S.mHlStart == null) { toast("먼저 하이라이트가 시작하는 곳에서 S를 누르세요", true); return; }
  if (t - S.mHlStart < 0.5) { toast("끝은 시작보다 0.5초 넘게 뒤여야 해요", true); return; }
  const hl = S.man.highlights; hl.push({ t0: S.mHlStart, t1: t }); hl.sort((a, b) => a.t0 - b.t0);
  S.mHlStart = null; S.mTab = "hl"; mChanged(false, true);
  mBanner(`하이라이트 ${hl.length}개째 · ${(t - hl.find(h => h.t1 === t).t0).toFixed(1)}초`, null, false); mRefresh();
}
function mBanner(html, team, undo) {
  const b = $("#mBanner"); if (!b) return;
  b.innerHTML = `${team ? `<i style="background:var(--team${team})"></i>` : ""}${html}${undo ? `<span class="u">되돌리기 Z</span>` : ""}`;
  b.classList.add("show"); clearTimeout(mBannerT); mBannerT = setTimeout(() => b.classList.remove("show"), 2600);
}
function mRefresh() { mRenderSide(); mDrawTl(); mRenderBtns(); lastStateKey = ""; }
function mRenderBtns() {
  const s = mStateAt(video?.currentTime ?? 0), sc = s.score;
  for (const k of ["A", "B"]) {
    const n = { ...sc, [k]: sc[k] + 1 }, el2 = $(`#mBtn${k} .nx`);
    if (el2) el2.textContent = `→ ${n.A} : ${n.B}`;
  }
}
function renderMRecord(v) {
  const m = S.meta;
  v.innerHTML = `<main>
    <section class="card stage-wrap m-rec">
      <div class="player-wrap" style="aspect-ratio:${m.width}/${m.height}">
        <video id="vid" src="/api/videos/${S.vid}/stream?kind=auto" playsinline preload="auto"></video>
        <svg class="ov" id="ov" viewBox="0 0 ${m.width} ${m.height}"></svg>
        <div class="m-banner" id="mBanner" role="status" aria-live="polite"></div>
        <div class="m-bar">
          <button class="m-play" id="mPlay" aria-label="재생"><svg width="14" height="14" viewBox="0 0 24 24" aria-hidden="true"><path id="mPlayIc" d="M6 4l14 8-14 8z"/></svg></button>
          <button class="m-sk" data-sk="-5">−5초</button><button class="m-sk" data-sk="5">+5초</button>
          <span class="m-time" id="mTime">0:00.0</span><span class="spacer"></span>
          <div class="m-speed" role="group" aria-label="재생 속도">${[1, 1.5, 2].map(r => `<button data-r="${r}" class="${(S.mRate || 1) === r ? "on" : ""}">${r}×</button>`).join("")}</div>
        </div>
      </div>
      <div class="m-pts">
        <button class="m-pt A" id="mBtnA"><kbd>A</kbd><span><b>${esc(mName("A"))} 득점</b><span class="nx"></span></span></button>
        <button class="m-undo" id="mUndo"><svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M9 14 4 9l5-5"/><path d="M4 9h11a5 5 0 0 1 0 10h-3"/></svg><span>되돌리기 <kbd>Z</kbd></span></button>
        <button class="m-pt B" id="mBtnB"><kbd>B</kbd><span><b>${esc(mName("B"))} 득점</b><span class="nx"></span></span></button>
      </div>
      <div class="m-tlw"><div class="m-tlh"><span>득점 기록 · 점을 끌어서 시각 조정, 빈 곳을 눌러 이동</span><span>0:00 ─ ${fmtTime(m.duration)}</span></div>
        <div class="m-tl" id="mTl"></div></div>
    </section>
    <aside class="card panel m-side" id="mSide"></aside></main>`;
  video = $("#vid"); video.playbackRate = S.mRate || 1;
  const t0 = S.man.points.length ? Math.max(0, S.man.points[S.man.points.length - 1].t - 3) : 0;
  video.addEventListener("loadedmetadata", () => { if (!video.currentTime) video.currentTime = t0; }, { once: true });
  video.onclick = () => video.paused ? video.play() : video.pause();
  video.onplay = video.onpause = () => $("#mPlayIc")?.setAttribute("d", video.paused ? "M6 4l14 8-14 8z" : "M5 4h5v16H5zM14 4h5v16h-5z");
  $("#mPlay").onclick = () => video.paused ? video.play() : video.pause();
  $$(".m-sk").forEach(b => b.onclick = () => { video.currentTime = Math.max(0, video.currentTime + +b.dataset.sk); });
  $$(".m-speed button").forEach(b => b.onclick = () => { S.mRate = +b.dataset.r; video.playbackRate = S.mRate; $$(".m-speed button").forEach(x => x.classList.toggle("on", x === b)); });
  $("#mBtnA").onclick = () => mAddPoint("A"); $("#mBtnB").onclick = () => mAddPoint("B"); $("#mUndo").onclick = mUndoLast;
  mBindTl(); mRefresh(); mLoop();
}
function mLoop() {
  const t = video?.currentTime || 0, st = mStateAt(t);
  const key = `${st.score.A}-${st.score.B}-${st.server}-${st.game}-${S.man.setup.nameA}-${S.man.setup.nameB}`;
  if (key !== lastStateKey) {
    const g = $("#ov"); if (g) {
      g.innerHTML = "";
      let pop = null; if (st.prev && lastStateKey) for (const k of ["A", "B"]) if (st.score[k] !== st.prev.score[k]) pop = k;
      drawScoreboard(g, st, mSetupNow(), S.meta.width / 1600, pop);
    }
    lastStateKey = key; mRenderBtns();
    $$("#mList li[data-i]").forEach(li => li.classList.toggle("now", +li.dataset.i === st.i));
  }
  const tm = $("#mTime"); if (tm) tm.innerHTML = `${fmtTime(t)}.${Math.floor((t % 1) * 10)} <span>/ ${fmtTime(S.meta.duration)}</span>`;
  const ph = $("#mHead"); if (ph) ph.style.left = (t / S.meta.duration * 100) + "%";
  rafId = requestAnimationFrame(mLoop);
}
function mRenderSide() {
  const box = $("#mSide"); if (!box) return;
  const { list, summ } = mPlay(), st = S.man.setup, now = mStateAt(video?.currentTime ?? 0), sc = summ.score;
  const last = list[list.length - 1], srv = last ? last.server : st.first;
  const chk = mCheck();
  box.innerHTML = `<div class="m-big"><div><span style="color:var(--teamAtx,var(--teamA))">${esc(mName("A"))}${srv === "A" ? " · 서브" : ""}</span><b>${sc.A}</b></div><i>:</i><div><span style="color:var(--teamBtx,var(--teamB))">${esc(mName("B"))}${srv === "B" ? " · 서브" : ""}</span><b>${sc.B}</b></div></div>
    <div class="m-chips"><span>${mRuleText(st)}</span>${summ.gtw > 1 ? `<span>${summ.game}게임</span>` : ""}<span>랠리 ${summ.rallies}개</span>${summ.over ? `<span class="${chk ? "bad" : "ok"}">${chk ? "경기 끝 뒤 득점 있음" : "경기 끝"}</span>` : ""}</div>
    ${summ.games.length && summ.gtw > 1 ? `<div class="m-chips">${summ.games.map((g, i) => `<span>${i + 1}G ${g.A}:${g.B}</span>`).join("")}</div>` : ""}
    <div class="m-lh"><div class="seg m-tabs"><button data-tab="pts" class="${S.mTab !== "hl" ? "on" : ""}">득점 기록 ${list.length}</button><button data-tab="hl" class="${S.mTab === "hl" ? "on" : ""}">하이라이트 ${S.man.highlights.length}${S.mHlStart != null ? " ●" : ""}</button></div><span id="mSaved" class="m-saved ok">${mSaveT ? "저장 중" : "자동 저장됨"}</span></div>
    ${S.mTab === "hl" ? mHlListHtml() : `<ol class="m-list" id="mList">${[...list].map((e, i) => ({ e, i })).reverse().map(({ e, i }) => `
      <li data-i="${i}" class="${i === S.mSel ? "sel" : ""} ${i === now.i ? "now" : ""} ${e.team}${summ.over_at >= 0 && i >= summ.over_at ? " extra" : ""}">
        <span class="no">${i + 1}</span><button class="tt" data-go="${i}" title="이 장면으로">${fmtTime(e.t)}.${Math.floor((e.t % 1) * 10)}</button>
        <button class="tm" data-tg="${i}" title="득점 팀 바꾸기"><i></i>${esc(mName(e.team))}</button>
        <b class="sc">${e.score.A}:${e.score.B}${e.game_end ? "<small>끝</small>" : ""}</b>
        <button class="del" data-del="${i}" aria-label="${i + 1}번 지우기">×</button></li>`).join("") || `<li class="empty">영상을 보다가 랠리가 끝나는 순간<br><kbd>A</kbd> 또는 <kbd>B</kbd>를 누르세요</li>`}</ol>
    <p class="hint-s">줄을 누르면 그 장면으로 · 팀을 누르면 득점 팀 바꾸기 · 고른 줄은 <kbd>-</kbd><kbd>=</kbd>로 0.1초씩</p>`}
    <div class="m-keys"><span><kbd>Space</kbd> 재생/정지 · <kbd>←</kbd><kbd>→</kbd> 5초 (Shift 1초)</span><span><kbd>A</kbd><kbd>B</kbd> 득점 · <kbd>Z</kbd> 마지막 기록 취소</span><span><kbd>S</kbd> 하이라이트 시작 · <kbd>E</kbd> 끝</span></div>
    <button class="cta" id="mDone">기록 끝내고 저장하기</button>`;
  const pts = () => S.man.points, byI = i => { const e = mPlay().list[i]; return pts().find(p => p.t === e.t && p.team === e.team); };
  $$("#mList li[data-i]", box).forEach(li => li.onclick = e => { if (e.target.closest("button")) return; S.mSel = +li.dataset.i; mRenderSide(); });
  $$("[data-go]", box).forEach(b => b.onclick = () => { const i = +b.dataset.go; S.mSel = i; video.currentTime = Math.max(0, mPlay().list[i].t - 3); mRenderSide(); });
  $$("[data-tg]", box).forEach(b => b.onclick = () => { const p = byI(+b.dataset.tg); p.team = p.team === "A" ? "B" : "A"; S.mSel = +b.dataset.tg; mChanged(); mRefresh(); });
  $$("[data-del]", box).forEach(b => b.onclick = () => { const p = byI(+b.dataset.del); pts().splice(pts().indexOf(p), 1); S.mSel = -1; mChanged(); mRefresh(); });
  $("#mDone").onclick = async () => { await mSaveNow(); goM(4); };
  $$(".m-tabs button", box).forEach(b => b.onclick = () => { S.mTab = b.dataset.tab; mRenderSide(); });
  $$("[data-hgo]", box).forEach(b => b.onclick = () => { video.currentTime = S.man.highlights[+b.dataset.hgo].t0; video.play(); });
  $$("[data-hdel]", box).forEach(b => b.onclick = () => { S.man.highlights.splice(+b.dataset.hdel, 1); mChanged(false, true); mRefresh(); });
  const hc = $("#mHlCancel", box); if (hc) hc.onclick = () => { S.mHlStart = null; mRefresh(); };
  const sel = $("#mList li.sel", box); if (sel) sel.scrollIntoView({ block: "nearest" });
}
function mDrawTl() {
  const tl = $("#mTl"); if (!tl) return;
  const dur = S.meta.duration, { list } = mPlay();
  tl.innerHTML = `<div class="done" style="width:${(list.length ? list[list.length - 1].t / dur * 100 : 0)}%"></div>`
    + list.map((e, i) => `<span class="mk ${e.team} ${i === S.mSel ? "sel" : ""}" data-i="${i}" style="left:${e.t / dur * 100}%" title="${i + 1}번 · ${fmtTime(e.t)} · ${esc(mName(e.team))} ${e.score.A}:${e.score.B}"></span>`).join("")
    + S.man.highlights.map((h, i) => `<span class="hl" style="left:${h.t0 / dur * 100}%;width:${Math.max(.3, (h.t1 - h.t0) / dur * 100)}%" title="하이라이트 ${i + 1} · ${fmtT1(h.t0)}–${fmtT1(h.t1)}"></span>`).join("")
    + (S.mHlStart != null ? `<span class="hl-s" style="left:${S.mHlStart / dur * 100}%" title="하이라이트 시작"></span>` : "")
    + `<span class="head" id="mHead"></span>`;
}
function mBindTl() {
  const tl = $("#mTl"), dur = S.meta.duration, tAt = x => { const r = tl.getBoundingClientRect(); return clamp((x - r.left) / r.width, 0, 1) * dur; };
  tl.onpointerdown = e => {
    const mk = e.target.closest(".mk");
    if (!mk) { video.currentTime = tAt(e.clientX); return; }
    const i = +mk.dataset.i, ev = mPlay().list[i], p = S.man.points.find(q => q.t === ev.t && q.team === ev.team);
    mDrag = { p, moved: false }; S.mSel = i; $$("#mTl .mk").forEach(x => x.classList.toggle("sel", x === mk)); tl.setPointerCapture(e.pointerId);
  };
  tl.onpointermove = e => {
    if (!mDrag) return; mDrag.moved = true;
    mDrag.p.t = Math.round(tAt(e.clientX) * 100) / 100; mPlayCache = null;
    const mk = $(`#mTl .mk.sel`); if (mk) mk.style.left = (mDrag.p.t / dur * 100) + "%";
    video.currentTime = mDrag.p.t;
  };
  tl.onpointerup = () => {
    if (!mDrag) return;
    const { p, moved } = mDrag; mDrag = null;
    S.man.points.sort((a, b) => a.t - b.t);
    if (moved) mChanged(); else video.currentTime = Math.max(0, p.t - 3);
    mPlayCache = null; S.mSel = mPlay().list.findIndex(e => e.t === p.t && e.team === p.team); mRefresh();
  };
}
function mNudge(d) {
  const i = S.mSel; if (i == null || i < 0) return false;
  const ev = mPlay().list[i]; if (!ev) return false;
  const p = S.man.points.find(q => q.t === ev.t && q.team === ev.team);
  p.t = Math.max(0, Math.round((p.t + d) * 100) / 100); S.man.points.sort((a, b) => a.t - b.t);
  mChanged(); S.mSel = mPlay().list.findIndex(e => e.t === p.t && e.team === p.team); video.currentTime = p.t; mRefresh(); return true;
}
function mKey(e) {
  if (!(S.step === 8 && S.mstep === 3 && video)) return false;
  const k = e.key.length === 1 ? e.key.toLowerCase() : e.key;
  if (e.ctrlKey || e.metaKey || e.altKey) return false;
  if (k === "a" || k === "ㅁ") { mAddPoint("A"); return true; }
  if (k === "b" || k === "ㅠ") { mAddPoint("B"); return true; }
  if (k === "z" || k === "ㅋ") { mUndoLast(); return true; }
  if (k === "s" || k === "ㄴ") { mHlStart(); return true; }
  if (k === "e" || k === "ㄷ") { mHlEnd(); return true; }
  if (k === " ") { video.paused ? video.play() : video.pause(); return true; }
  if (k === "ArrowLeft" || k === "ArrowRight") { video.currentTime = Math.max(0, video.currentTime + (k === "ArrowLeft" ? -1 : 1) * (e.shiftKey ? 1 : 5)); return true; }
  if (k === "-" || k === "=") return mNudge(k === "-" ? -0.1 : 0.1);
  if ((k === "Delete" || k === "Backspace") && S.mSel >= 0) { const ev = mPlay().list[S.mSel]; const p = S.man.points.find(q => q.t === ev.t && q.team === ev.team); S.man.points.splice(S.man.points.indexOf(p), 1); S.mSel = -1; mChanged(); mRefresh(); return true; }
  return false;
}

/* ---- 4 · 저장 ---- */
function renderMSave(v) {
  const { list, summ } = mPlay(), st = S.man.setup, chk = mCheck();
  // 점수 차 흐름 (A − B)
  const W = 600, H = 120, n = Math.max(1, list.length), diffs = [0, ...list.map(e => e.score.A - e.score.B)], mx = Math.max(3, ...diffs.map(Math.abs));
  const pts = diffs.map((d, i) => `${(i / n * W).toFixed(1)},${(H / 2 - d / mx * (H / 2 - 8)).toFixed(1)}`).join(" ");
  v.innerHTML = `<main class="m-save">
    <section class="card panel">
      <h2>기록 요약</h2>
      <div class="m-big lg"><div><span style="color:var(--teamAtx,var(--teamA))">${esc(mName("A"))}</span><b>${summ.score.A}</b></div><i>:</i><div><span style="color:var(--teamBtx,var(--teamB))">${esc(mName("B"))}</span><b>${summ.score.B}</b></div>
        <p>랠리 ${summ.rallies}개<br>${mRuleText(st)}${summ.games.length > 1 ? `<br>${summ.games.map(g => `${g.A}:${g.B}`).join(" · ")}` : ""}</p></div>
      <div class="m-worm"><span>점수 차 흐름 (위 ${esc(mName("A"))} · 아래 ${esc(mName("B"))})</span>
        <svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="none" aria-hidden="true"><line x1="0" y1="${H / 2}" x2="${W}" y2="${H / 2}" class="mid"/><polyline points="${pts}"/></svg></div>
      ${chk && S.man.confirmed ? `<p class="m-warn">⚠ ${esc(chk.body)} · 확인하고 이대로 저장했어요</p>` : ""}
      <button class="link-btn" id="mBack">‹ 기록 다시 보기</button>
    </section>
    <aside class="card panel">
      ${mSaveHtml()}
      <div class="m-hlbox">
        <h3>하이라이트 영상 <small>${S.man.highlights.length ? `${S.man.highlights.length}개 · ${fmtTime(S.man.highlights.reduce((a, h) => a + h.t1 - h.t0, 0))}` : ""}</small></h3>
        ${S.man.highlights.length ? `
          <div id="mHlOut">${S.meta.has_highlight && !S.hlJob ? `<video src="/api/videos/${S.vid}/stream?kind=highlight&v=${S.hlVer || 0}" controls playsinline preload="metadata" class="m-outv"></video>` : ""}</div>
          <button class="mc-go hl" id="mHl">${S.meta.has_highlight ? "하이라이트 다시 만들기" : "하이라이트 영상 만들기"}</button>
          ${S.meta.has_highlight ? `<a class="mc-go ghost m-dl" href="/api/videos/${S.vid}/download/highlight.mp4">하이라이트 받기</a>` : ""}`
        : `<p class="hint-s">점수 기록 화면에서 하이라이트가 시작하는 곳에 <kbd>S</kbd>, 끝나는 곳에 <kbd>E</kbd>를 누르면 여기서 모아 만들 수 있어요.</p>`}
      </div>
      <a class="link-btn" href="/api/videos/${S.vid}/download/events.csv">득점 기록 받기 (CSV)</a>
    </aside></main>
    ${chk && !S.man.confirmed ? `<div class="m-modal" id="mModal"><div class="m-dlg card" role="dialog" aria-modal="true" aria-labelledby="mmT">
      <div class="m-dh"><span class="m-wic"><svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 3 2 20h20z"/><path d="M12 10v4M12 17h.01"/></svg></span>
        <div><h3 id="mmT">${chk.title}</h3><p>${esc(chk.body)}</p></div></div>
      <div class="m-cmp"><div><span>설정</span><b>${chk.rule}</b></div><div class="w"><span>기록한 최종 점수</span><b><em style="color:var(--teamAtx,var(--teamA))">${summ.score.A}</em> : <em style="color:var(--teamBtx,var(--teamB))">${summ.score.B}</em></b></div></div>
      <ul>${chk.why.map(x => `<li>${x}</li>`).join("")}</ul>
      <div class="m-da"><button class="mc-go ghost" id="mmBack">기록 다시 보기</button><button class="mc-go" id="mmOk">이대로 저장</button></div></div></div>` : ""}`;
  $("#mBack").onclick = () => goM(3);
  $("#mRender").onclick = mStartRender;
  $("#mPubOpen").onclick = () => { S.mPubOpen = !S.mPubOpen; renderMSave(v); };
  const hb = $("#mHl"); if (hb) hb.onclick = mStartHl;
  if (S.hlJob) mPollHl();
  if ($("#mModal")) {
    $("#mmBack").onclick = () => goM(3);
    $("#mmOk").onclick = async () => { S.man.confirmed = true; await mSaveNow(); renderMSave(v); toast("이대로 저장했어요"); };
    $("#mmOk").focus();
  }
  if (S.renderJob) mPollRender();
  mPubBind();
}
/* 직접 기록 · 영상 저장: 원본(얼굴 그대로) 또는 공개용(모자이크) 중 하나를 골라 만들고, 다 되면 바로 받는다.
   하나를 만드는 동안에는 두 버튼 모두 잠근다 */
const mBusy = () => !!(S.renderJob || S.publicJob);
function mSaveHtml() {
  const busy = mBusy(), ic = d => `<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${d}</svg>`;
  return `<h2>영상 저장</h2><p class="desc">저장할 영상을 하나 고르세요. 둘 다 점수판이 들어가고, 다 만들어지면 바로 내려받아요.</p>
    <div class="m-saves">
      <button class="m-save-opt" id="mRender" ${busy ? "disabled" : ""}>
        <span class="ic">${ic('<rect x="3" y="5" width="18" height="14" rx="2"/><path d="m10 9 5 3-5 3z"/>')}</span>
        <span class="tx"><b>${S.renderJob ? "원본 영상 만드는 중…" : "원본 영상 저장하기"}</b><small>얼굴 그대로 · 전체 영상</small></span></button>
      <button class="m-save-opt pub ${S.mPubOpen || S.publicJob || S.trackJob ? "open" : ""}" id="mPubOpen" ${busy ? "disabled" : ""} aria-expanded="${!!(S.mPubOpen || S.publicJob || S.trackJob)}">
        <span class="ic">${ic('<circle cx="12" cy="8" r="4"/><path d="M4 21a8 8 0 0 1 16 0"/><path d="M9 7h6M9 9.5h6" stroke-dasharray="1.5 1.5"/>')}</span>
        <span class="tx"><b>${S.publicJob ? "공개용 영상 만드는 중…" : "공개용 저장하기"}</b><small>얼굴 모자이크 · 공개할 선수만 보이게</small></span></button>
    </div>
    ${S.mPubOpen || S.publicJob || S.trackJob ? mPubHtml() : ""}
    ${S.meta.has_overlay || S.meta.has_public ? `<div class="m-made"><span>이미 만든 영상</span>
      ${S.meta.has_overlay && !S.renderJob ? `<a href="/api/videos/${S.vid}/download/overlay.mp4">원본 받기</a>` : ""}
      ${S.meta.has_public && !S.publicJob ? `<a href="/api/videos/${S.vid}/download/public.mp4">공개용 받기</a>` : ""}</div>` : ""}`;
}
function mDownload(kind) {   // 다 만든 영상 바로 받기
  const a = document.createElement("a"); a.href = `/api/videos/${S.vid}/download/${kind}.mp4`; a.download = ""; document.body.appendChild(a); a.click(); a.remove();
}
/* 직접 기록 · 유튜브 공개용: 기본은 모두 가림. 선수 얼굴을 보이려면 코트·선수 지정 → 추적 → 선수 고르기 (AI 분석과 같은 카드) */
function mPubHtml() {
  const ready = S.meta.config && S.meta.has_tracks && !S.trackJob;
  return `<section class="pub m-pub">
      <h3>공개할 선수 고르기</h3>
      <p class="desc pub-desc">화면에 잡힌 사람의 머리를 모자이크로 가려요.${ready ? " <b>공개</b>로 바꾼 선수만 얼굴이 그대로 나가요." : ""} 영상은 <b>첫 서브 5초 전</b>부터 저장돼요.</p>
      ${S.trackJob ? `<p class="desc trk" id="mTrk">선수 추적 중…</p>`
        : ready ? `<div class="pub-players" id="pubPlayers"><div class="pp skel"></div><div class="pp skel"></div><div class="pp skel"></div><div class="pp skel"></div></div>
          <button class="link-btn" id="mPubPick">선수 다시 지정</button>`
        : `<p class="desc pub-all">지금은 <b>선수까지 모두</b> 가려요.</p><button class="icon-btn sm" id="mPubPick">선수 얼굴은 보이게 하기 · 코트·선수 지정</button>`}
      <div class="toggle-row">스코어보드 같이 넣기<button class="switch ${S.pub.scoreboard ? "on" : ""}" id="pubBoard" role="switch" aria-checked="${S.pub.scoreboard}" aria-label="공개용 영상에 스코어보드 넣기"></button></div>
      <button class="cta" id="pubBtn" ${S.trackJob || mBusy() ? "disabled" : ""}>${S.publicJob ? "얼굴 가리는 중…" : ready ? "이대로 공개용 저장하기" : "모두 가려서 공개용 저장하기"}</button>
    </section>`;
}
function mPubBind() {
  $("#mPubPick")?.addEventListener("click", () => {
    if (S.meta.config && !confirm("코트와 선수를 다시 지정하고 추적을 다시 돌릴까요? (점수 기록은 그대로예요)")) return;
    S.pubPick = true; S.detFrame = -1; go(S.cpts.length || S.clines.length ? 2 : 1);
  });
  const b = $("#pubBoard"); if (b) b.onclick = () => { S.pub.scoreboard = !S.pub.scoreboard; b.classList.toggle("on", S.pub.scoreboard); b.setAttribute("aria-checked", S.pub.scoreboard); };
  const pb = $("#pubBtn"); if (pb) pb.onclick = async () => {
    if (mBusy()) return;
    pb.disabled = true; $("#mRender").disabled = true; $("#mPubOpen").disabled = true;
    try { await mSaveNow(); } catch (e) { toast(e.message, true); renderMSave($("#view")); return; }
    S.mDl = "public"; await startPublic(); renderMSave($("#view"));
  };
  if ($("#pubPlayers")) renderPubPlayers();
  if (S.publicJob) pollPublic();
  if (S.trackJob) mPollTrack();
}
function mPollTrack() {
  const tick = async () => {
    if (!S.trackJob || S.step !== 8 || S.mstep !== 4) return;
    try {
      const j = await api(`/api/jobs/${S.trackJob.id}`);
      const t = $("#mTrk"); if (t) t.textContent = `선수 추적 중 ${Math.round(j.progress * 100)}% · ${j.stages[0].msg || ""}`;
      if (j.state === "done") { S.trackJob = null; S.meta = { ...S.meta, ...(await api(`/api/videos/${S.vid}`)) }; S.players = null; toast("선수 추적이 끝났어요. 얼굴을 보일 선수를 골라 주세요"); renderMSave($("#view")); return; }
      if (["error", "cancelled"].includes(j.state)) { S.trackJob = null; toast("선수 추적 실패: " + j.error, true); renderMSave($("#view")); return; }
    } catch (e) { S.trackJob = null; toast(e.message, true); return; }
    setTimeout(tick, 1500);
  };
  tick();
}
async function mStartHl() {
  try { await mSaveNow(); S.hlJob = await api(`/api/videos/${S.vid}/highlight`, { method: "POST" }); mPollHl(); }
  catch (e) { toast(e.message, true); }
}
function mPollHl() {
  const tick = async () => {
    if (!S.hlJob || S.step !== 8 || S.mstep !== 4) return;
    const b = $("#mHl");
    try {
      const j = await api(`/api/jobs/${S.hlJob.id}`);
      if (b) { b.disabled = true; b.textContent = `하이라이트 만드는 중 ${Math.round(j.progress * 100)}%`; }
      if (j.state === "done") { S.hlJob = null; S.meta.has_highlight = true; S.hlVer = Date.now(); toast("하이라이트 영상을 만들었어요"); renderMSave($("#view")); return; }
      if (["error", "cancelled"].includes(j.state)) { S.hlJob = null; toast("하이라이트 만들기 실패: " + j.error, true); renderMSave($("#view")); return; }
    } catch (e) { S.hlJob = null; toast(e.message, true); return; }
    setTimeout(tick, 1000);
  };
  tick();
}
function mHlListHtml() {
  const hl = S.man.highlights, tot = hl.reduce((a, h) => a + h.t1 - h.t0, 0);
  return `${S.mHlStart != null ? `<div class="m-hlp"><i></i>시작 ${fmtT1(S.mHlStart)} 찍음 · 끝나는 곳에서 <kbd>E</kbd> <button class="link-btn" id="mHlCancel">취소</button></div>` : ""}
    <ol class="m-list hl" id="mHlList">${hl.map((h, i) => `<li><span class="no">${i + 1}</span><button class="tt" data-hgo="${i}" title="재생">▶ ${fmtT1(h.t0)}</button>
      <span class="tm">– ${fmtT1(h.t1)}</span><b class="sc">${(h.t1 - h.t0).toFixed(1)}초</b><button class="del" data-hdel="${i}" aria-label="${i + 1}번 하이라이트 지우기">×</button></li>`).join("")
      || `<li class="empty">하이라이트가 시작하는 곳에서 <kbd>S</kbd>,<br>끝나는 곳에서 <kbd>E</kbd>를 누르세요</li>`}</ol>
    <p class="hint-s">${hl.length ? `모두 ${hl.length}개 · ${fmtTime(tot)} · 저장 화면에서 이어 붙인 영상으로 받아요` : "점수판도 그 시점 점수로 함께 들어가요"}</p>`;
}
async function mStartRender() {
  if (mBusy()) return;
  $("#mRender").disabled = true; $("#mPubOpen").disabled = true;
  try { await mSaveNow(); S.renderJob = await api(`/api/videos/${S.vid}/render`, { method: "POST" }); S.mDl = "overlay"; S.mPubOpen = false; renderMSave($("#view")); }
  catch (e) { toast(e.message, true); renderMSave($("#view")); }
}
function mPollRender() {
  if (!S.renderJob || mPollRender.on === S.renderJob.id) return;
  mPollRender.on = S.renderJob.id;
  const tick = async () => {
    if (!S.renderJob || S.step !== 8 || S.mstep !== 4) { mPollRender.on = null; return; }
    const b = $("#mRender");
    try {
      const j = await api(`/api/jobs/${S.renderJob.id}`);
      if (b) { b.disabled = true; const t = b.querySelector("b"); if (t) t.textContent = `원본 영상 만드는 중 ${Math.round(j.progress * 100)}%`; }
      if (j.state === "done") {
        S.renderJob = null; mPollRender.on = null; S.meta.has_overlay = true; renderMSave($("#view"));
        if (S.mDl === "overlay") { S.mDl = null; mDownload("overlay"); toast("원본 영상을 만들었어요. 내려받기를 시작해요"); } else toast("원본 영상을 만들었어요");
        return;
      }
      if (["error", "cancelled"].includes(j.state)) { S.renderJob = null; mPollRender.on = null; toast("원본 영상 만들기 실패: " + j.error, true); renderMSave($("#view")); return; }
    } catch (e) { S.renderJob = null; mPollRender.on = null; toast(e.message, true); return; }
    setTimeout(tick, 1000);
  };
  tick();
}

/* ---------------- 키보드 ---------------- */
document.addEventListener("keydown", e => {
  if (e.target.matches("input:not([type=range]), textarea") || e.target.closest(".handle")) return;
  if (mKey(e)) { e.preventDefault(); return; }   // 직접 기록 · 점수 기록 화면
  if (S.step === 6 && !S.review && (e.key === "1" || e.key === "2") && !e.ctrlKey && !e.metaKey && !e.altKey) {
    e.preventDefault(); addMissed(e.key === "1" ? "A" : "B"); return;
  }
  if (S.step === 6 && S.review) {
    const k = e.key.length === 1 ? e.key.toLowerCase() : e.key;
    const a = { x: "remove", ㅌ: "remove", Enter: "confirm", a: "A", ㅁ: "A", b: "B", ㅠ: "B", n: "next", ㅜ: "next" }[k];
    if (a) { e.preventDefault(); reviewAct(a); return; }
    if (e.key === "Escape") { S.review = null; renderRPanel(); return; }
  }
  if (S.step === 2) {
    const typing = /INPUT|TEXTAREA|SELECT/.test(e.target.tagName);
    if ((e.ctrlKey || e.metaKey) && !e.shiftKey && (e.key === "z" || e.key === "Z" || e.key === "ㅋ") && !typing) { e.preventDefault(); undo(); return; }
    if (S.cmode === "half" && !typing && !e.ctrlKey && !e.metaKey && !e.altKey && (e.key === "s" || e.key === "S" || e.key === "ㄴ")) { e.preventDefault(); halfSkip(); return; }
    if (e.key === "Escape" && (S.pick || S.sel)) {
      if (S.guide != null && S.pick?.kind === "l") { skipGuide(); return; }   // 안내 중 라인: Esc = 이 라인 끝내고 다음
      S.guide = null; S.pick = null; S.sel = null; $("#loupe")?.classList.add("hidden"); drawOverlay(); renderPanel(); return; }
    const ref = selRef();
    if (ref && (e.key === "Delete" || e.key === "Backspace")) { e.preventDefault(); delSel(); return; }
    const d = e.shiftKey ? 10 : 1, k = { ArrowLeft: [-d, 0], ArrowRight: [d, 0], ArrowUp: [0, -d], ArrowDown: [0, d] }[e.key];
    if (ref && k && e.target.type !== "range") {
      e.preventDefault(); ref[0] += k[0]; ref[1] += k[1]; showLoupe(ref); drawOverlay(); refit();
      const sp = S.sel?.kind === "p" ? S.cpts[S.sel.i] : null;
      if (S.cmode === "half" && sp) { if (sp.role === "auto") sp.role = "adj"; if (!sp.role) { clearTimeout(snapT); snapT = setTimeout(requestSnap, 450); } }
      return;
    }
  }
  if (S.step >= 1 && S.step <= 3 && $("#frameRange")) {
    const d = e.shiftKey ? Math.round(S.meta.fps) : 1;
    if (e.key === "ArrowLeft") { e.preventDefault(); loadFrame(S.frame - d); frameChanged(); }
    if (e.key === "ArrowRight") { e.preventDefault(); loadFrame(S.frame + d); frameChanged(); }
  }
  if (S.step >= 6 && video) {
    if (e.key === " " && e.target.tagName !== "BUTTON") { e.preventDefault(); video.paused ? video.play() : video.pause(); }
    if (e.key === "ArrowLeft" && e.target !== video) { e.preventDefault(); seek(video.currentTime - 2); }
    if (e.key === "ArrowRight" && e.target !== video) { e.preventDefault(); seek(video.currentTime + 2); }
    if (e.key === "[" || e.key === "]") {
      const evs = activeEvents(), t = video.currentTime;
      const target = e.key === "]" ? evs.find(x => x.t_still - 1.0 > t + .3) : [...evs].reverse().find(x => x.t_still - 1.0 < t - .3);
      if (target) selectEvent(target.id, true);
    }
  }
});
window.addEventListener("resize", () => { if (S.step >= 6 && S.result) renderWorm(); });

/* ---------------- 시작 ---------------- */
bindAccount();
checkHealth();
const mh = decodeURIComponent(location.hash).match(/^#\/v\/([A-Za-z0-9가-힣_-]+)(?:\/(m?\d|edit))?/);
if (mh) openVideo(mh[1], mh[2] == null ? undefined : mh[2] === "edit" ? 6 : mh[2].startsWith("m") ? mh[2] : +mh[2]); else go(0);
