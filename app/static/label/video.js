/* Smash Label · 영상 라벨
   하는 일: 서브하는 순간 A/B (서브 넣은 팀 = 직전 랠리 득점 팀), 랠리가 끝나는 순간 E, 최종 점수,
   경기가 멈춘 중단 구간 C 콕 교체 · P 항의 · L 콕 넘어옴 · R 휴식 (시작에 한 번, 끝에 한 번). 키와 버튼 둘 다.
   저장은 /api/lab/{vid}/truth (예전 정답 입력과 같은 파일). 추적이 없어도 된다. */
"use strict";
const $ = s => document.querySelector(s), $$ = s => [...document.querySelectorAll(s)];
const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
const r2 = t => Math.round(t * 100) / 100;
const fmt = t => { t = Math.max(0, t || 0); const m = Math.floor(t / 60), s = t - m * 60; return `${m}:${s < 10 ? "0" : ""}${s.toFixed(1)}`; };
const fmt0 = t => { t = Math.max(0, t || 0); const m = Math.floor(t / 60), s = Math.floor(t - m * 60); return `${m}:${s < 10 ? "0" : ""}${s}`; };
const V = () => $("#vid");

const S = { vid: null, meta: null, names: { A: "팀 A", B: "팀 B" }, marks: [], final: null, finalized: false,
  saved: null, stale: false, sel: -1, undo: [], loaded: false, stops: [], selStop: -1 };
// doing = 시작을 누른 뒤(구간이 열린 동안) 버튼 · 스코어보드에 보이는 말
const STOP = { shuttle: { name: "콕 교체", key: "C", doing: "콕 교체 중..." }, protest: { name: "항의", key: "P", doing: "항의 중..." },
  let: { name: "콕 넘어옴", key: "L", doing: "콕 넘어옴..." }, rest: { name: "휴식", key: "R", doing: "휴식(물 마시는 중)..." } };
const STOP_ORDER = ["shuttle", "protest", "let", "rest"];
const stopAt = t => S.stops.find(x => t >= x.t0 && (x.t1 == null ? true : t <= x.t1));

async function api(url, opt = {}) {
  const o = { method: opt.method || "GET", headers: {} };
  if (opt.json !== undefined) { o.body = JSON.stringify(opt.json); o.headers["Content-Type"] = "application/json"; }
  const r = await fetch(url, o);
  if (!r.ok) { let m = r.statusText; try { m = (await r.json()).detail || m; } catch { } throw new Error(m); }
  return r.json();
}
let toastT;
function toast(msg, bad = false) {
  const t = $("#toast"); t.textContent = msg; t.className = "toast show" + (bad ? " bad" : "");
  clearTimeout(toastT); toastT = setTimeout(() => t.className = "toast", 2400);
}
let flashT;
function flash(kind, text) {
  const f = $("#flash"); f.textContent = text; f.className = `vl-flash show ${kind}`;
  clearTimeout(flashT); flashT = setTimeout(() => f.className = `vl-flash ${kind}`, 450);
}
const nm = k => S.names[k] || `팀 ${k}`;
const pending = m => m.src === "auto" && !m.ok;

/* ---------------- 열기 ---------------- */
async function boot() {
  const list = await api("/api/videos");
  const sel = $("#vidSel");
  sel.innerHTML = list.map(m => `<option value="${esc(m.id)}">${esc(m.name)} · ${fmt0(m.duration)}</option>`).join("") || `<option value="">영상 없음 · 운영 화면에서 올려 주세요</option>`;
  // 주소: #영상 · #영상@시각 · (예전) #영상/truth@시각
  const [main, at] = decodeURIComponent(location.hash.slice(1)).split("@");
  const want = main.split("/")[0];
  const vid = list.find(m => m.id === want)?.id || list[0]?.id;
  sel.onchange = () => { sel.blur(); openVideo(sel.value); };   // 고른 뒤 선택 상자에 초점이 남으면 A/B/E 키가 안 먹음
  bindUi();
  if (vid) { sel.value = vid; await openVideo(vid, at && !isNaN(+at) ? +at : null); }
  requestAnimationFrame(loop);
}

async function openVideo(vid, at = null) {
  if (S.vid && S.loaded) await flushSave();
  S.loaded = false;
  const [info, truth] = await Promise.all([api(`/api/lab/${vid}`), api(`/api/lab/${vid}/truth`)]);
  S.vid = vid; S.meta = info.meta; S.sel = -1; S.selStop = -1; S.undo = []; S.stale = false;
  const t = info.config?.teams;
  S.names = { A: t?.["1"]?.name || "팀 A", B: t?.["2"]?.name || "팀 B" };
  S.marks = (truth.marks || []).map(m => ({ ...m }));
  S.stops = (truth.stops || []).filter(x => STOP[x.kind]).map(x => ({ ...x }));
  S.final = truth.final || null; S.finalized = !!truth.finalized; S.saved = truth.from_name ? null : (truth.saved ?? null);
  ["A", "B"].forEach(k => { $(`#nm${k}`).textContent = nm(k); $(`#k${k}`).textContent = nm(k); $(`#a${k}`).textContent = nm(k); });
  $("#finA").value = S.final?.A ?? ""; $("#finB").value = S.final?.B ?? "";
  $("#saveTag").textContent = truth.from_name ? "같은 이름의 예전 라벨을 불러왔어요" : S.saved ? `저장됨 ${new Date(S.saved * 1000).toLocaleTimeString("ko-KR")}` : "";
  $("#saveTag").className = "save";
  const v = V();
  v.src = `/api/videos/${vid}/stream`;
  v.playbackRate = +($("#speed .on")?.dataset.r || 1);
  const go = () => { if (at != null) v.currentTime = at; else if (S.marks.length) v.currentTime = Math.max(0, S.marks[S.marks.length - 1].t - 2); };
  v.readyState >= 1 ? go() : v.addEventListener("loadedmetadata", go, { once: true });
  history.replaceState(null, "", `#${vid}`);
  document.title = `Smash Label · ${S.meta.name || vid}`;
  S.loaded = true;
  S.src = "source"; showSrc(); checkTruthVideo(vid);
  render();
}

/* ---------------- 원본 / 스코어보드 영상 (정답 라벨 기준, data/videos/<영상>/<영상>.mp4) ---------------- */
async function checkTruthVideo(vid) {
  let ok = false;
  try { const r = await fetch(`/api/videos/${vid}/stream?kind=truth_overlay`, { headers: { Range: "bytes=0-0" } }); ok = r.ok; } catch (e) { ok = false; }
  if (S.vid !== vid) return;
  $("#srcSeg").hidden = !ok; $("#truthDl").hidden = !ok;
  if (ok) { const a = $("#truthDl"); a.href = `/api/videos/${vid}/stream?kind=truth_overlay`; a.download = `${S.meta.name ? S.meta.name.replace(/\.[^.]+$/, "") : vid}_스코어보드.mp4`; }
}
function showSrc() {
  document.querySelectorAll("#srcSeg .segb").forEach(b => b.classList.toggle("on", b.dataset.src === S.src));
  $(".vl-stage").classList.toggle("truth", S.src === "truth_overlay");
}
function setSrc(kind) {
  if (!S.vid || kind === S.src) return;
  const v = V(), t = v.currentTime, paused = v.paused, rate = v.playbackRate;
  S.src = kind; showSrc();
  v.src = `/api/videos/${S.vid}/stream${kind === "truth_overlay" ? "?kind=truth_overlay" : ""}`;
  v.addEventListener("loadedmetadata", () => { v.playbackRate = rate; v.currentTime = t; if (!paused) v.play().catch(() => { }); }, { once: true });
}
document.querySelectorAll("#srcSeg .segb").forEach(b => b.addEventListener("click", e => { setSrc(b.dataset.src); e.currentTarget.blur(); }));

/* ---------------- 저장 ---------------- */
let saveT = null;
async function putTruth() {
  if (!S.vid || S.stale) return;
  const tag = $("#saveTag");
  try {
    const r = await api(`/api/lab/${S.vid}/truth`, { method: "PUT", json: { marks: S.marks, final: S.final, stops: S.stops, finalized: S.finalized, base: S.saved } });
    S.saved = r.saved;
    tag.textContent = `저장됨 ${new Date(r.saved * 1000).toLocaleTimeString("ko-KR")}`; tag.className = "save";
  } catch (e) {
    if (/다른 탭/.test(e.message)) { S.stale = true; tag.textContent = "저장 안 됨 · 새로고침 필요"; alert(e.message); }
    else { tag.textContent = "저장 실패"; toast(e.message, true); }
    tag.className = "save bad";
    throw e;
  }
}
function saveSoon(ms = 500) {
  clearTimeout(saveT); $("#saveTag").textContent = "저장 중…"; $("#saveTag").className = "save";
  saveT = setTimeout(() => { saveT = null; putTruth().catch(() => { }); }, ms);
}
async function flushSave() { if (saveT) { clearTimeout(saveT); saveT = null; try { await putTruth(); } catch { } } }
window.addEventListener("beforeunload", e => { if (saveT) { e.preventDefault(); e.returnValue = ""; } });

// 고치기 전 상태를 되돌리기 목록에 넣고, 고친 뒤 저장·그리기. 서브 시각·개수가 바뀌면 완료 표시를 푼다
function edit(fn, keepFinal = false) {
  S.undo.push(JSON.stringify({ marks: S.marks, final: S.final, finalized: S.finalized, sel: S.sel, stops: S.stops, selStop: S.selStop }));
  if (S.undo.length > 200) S.undo.shift();
  fn();
  if (!keepFinal) S.finalized = false;
  S.marks.sort((a, b) => a.t - b.t);
  const ss = S.stops[S.selStop]; S.stops.sort((a, b) => a.t0 - b.t0); S.selStop = ss ? S.stops.indexOf(ss) : -1;
  saveSoon(); render();
}
function undo() {
  const s = S.undo.pop(); if (!s) { toast("되돌릴 게 없어요"); return; }
  const o = JSON.parse(s); S.marks = o.marks; S.final = o.final; S.finalized = o.finalized; S.sel = o.sel;
  S.stops = o.stops || []; S.selStop = o.selStop ?? -1;
  $("#finA").value = S.final?.A ?? ""; $("#finB").value = S.final?.B ?? "";
  flash("X", "되돌림"); saveSoon(); render();
}

/* ---------------- 기록 ---------------- */
// A/B: 지금 시각 1.5초 안에 서브가 있으면 그 서브의 팀을 고치고(자동값이면 확인), 없으면 새 서브
function teamKey(w) {
  const now = V().currentTime;
  let j = -1, best = 1.5;
  S.marks.forEach((m, k) => { const d = Math.abs(m.t - now); if (d <= best) { best = d; j = k; } });
  if (j >= 0) {
    const m = S.marks[j];
    if (m.server === w && !m.win_auto && !pending(m)) { S.sel = j; render(); toast(`${j + 1}번 서브는 이미 ${nm(w)} 서브예요 (지우려면 Del)`); return; }
    edit(() => { m.server = w; delete m.win_auto; if (pending(m)) m.ok = true; S.sel = j; }, true);
    flash(w, `${w} · ${j + 1}번 고침`); return;
  }
  const t = r2(clamp(now, 0, S.meta.duration || now));
  const m = { t, server: w };
  edit(() => { S.marks.push(m); });
  S.sel = S.marks.indexOf(m); render();
  flash(w, `${w} 서브`);
}
// E: 지금 시각 바로 앞 서브의 랠리가 끝난 시각. 같은 자리에서 다시 누르면 지움
function endKey() {
  const now = r2(V().currentTime);
  let j = -1; S.marks.forEach((m, k) => { if (m.t < now - 0.2) j = k; });
  if (j < 0) { toast("앞에 서브가 없어요. 서브하는 순간 A/B 를 먼저 누르세요", true); return; }
  const m = S.marks[j];
  if (m.end != null && Math.abs(m.end - now) < 0.3) { edit(() => { delete m.end; S.sel = j; }, true); flash("X", "끝 지움"); return; }
  edit(() => { m.end = now; S.sel = j; }, true);
  flash("E", `${j + 1}번 랠리 끝 · ${(now - m.t).toFixed(1)}초`);
}
// R/C/P: 중단 구간. 열린 구간이 없으면 지금부터 시작, 같은 종류가 열려 있으면 지금에서 끝
function stopKey(kind) {
  const now = r2(clamp(V().currentTime, 0, S.meta.duration || 1e9)), K = STOP[kind];
  const oi = S.stops.findIndex(x => x.t1 == null);
  if (oi >= 0) {
    const o = S.stops[oi];
    if (o.kind !== kind) { toast(`열린 ${STOP[o.kind].name} 구간을 먼저 끝내 주세요 (${STOP[o.kind].key})`, true); return; }
    if (now <= o.t0 + 0.2) { toast(`${K.name} 시작(${fmt(o.t0)})보다 뒤에서 끝을 눌러 주세요`, true); return; }
    edit(() => { o.t1 = now; S.selStop = oi; S.sel = -1; }, true);
    flash(kind, `${K.name} 끝 · ${(now - o.t0).toFixed(1)}초`); return;
  }
  const inside = S.stops.find(x => now >= x.t0 && now <= x.t1);
  if (inside) { toast(`이미 ${STOP[inside.kind].name} 구간 안이에요 · 오른쪽 목록에서 고치세요`, true); return; }
  const x = { t0: now, t1: null, kind };
  edit(() => { S.stops.push(x); S.selStop = S.stops.length - 1; S.sel = -1; }, true);
  flash(kind, K.doing);
}
function setStop(i, fn) { const x = S.stops[i]; if (!x) return; edit(() => { fn(x); S.selStop = i; S.sel = -1; }, true); }
function delStop(i) {
  const x = S.stops[i]; if (!x) return;
  edit(() => { S.stops.splice(i, 1); S.selStop = -1; }, true);
  flash("X", `${STOP[x.kind].name} ${fmt(x.t0)} 지움`);
}
function setTeam(i, w) {
  const m = S.marks[i];
  edit(() => { if (m.server === w && !m.win_auto) delete m.server; else m.server = w; delete m.win_auto; S.sel = i; }, true);
}
function nudge(i, d) {
  const m = S.marks[i]; if (!m) return;
  edit(() => { m.t = r2(clamp(m.t + d, 0, S.meta.duration)); if (m.end != null && m.end <= m.t) delete m.end; });
  S.sel = S.marks.indexOf(m); V().currentTime = m.t; render();
}
function del(i) {
  if (!S.marks[i]) return;
  const t = S.marks[i].t;
  edit(() => { S.marks.splice(i, 1); S.sel = Math.min(i, S.marks.length - 1); });
  flash("X", `${fmt(t)} 지움`);
}
function jump(i, lead = 1.5) {
  const m = S.marks[i]; if (!m) return;
  S.sel = i; S.selStop = -1; V().currentTime = Math.max(0, m.t - lead); render();
}
function readFinal() {
  const a = $("#finA").value.trim(), b = $("#finB").value.trim();
  const f = /^\d+$/.test(a) && /^\d+$/.test(b) ? { A: +a, B: +b } : null;
  if (JSON.stringify(f) === JSON.stringify(S.final)) return;
  edit(() => { S.final = f; });
}
async function markDone() {
  const n = S.marks.length, f = S.final, goal = f ? f.A + f.B : null, np = S.marks.filter(pending).length;
  if (np) { toast(`확인 안 한 자동 후보가 ${np}개 있어요. 맞으면 A/B, 아니면 Del`, true); return; }
  if (!f && !confirm("최종 점수를 안 넣었어요. 그래도 완료로 저장할까요?")) return;
  if (goal != null && n !== goal && !confirm(`서브는 ${n}개인데 최종 점수로는 ${goal}개예요. 그래도 완료로 저장할까요?`)) return;
  const noTeam = S.marks.filter(m => !m.server || m.win_auto).length;
  if (noTeam && !confirm(`서브 팀이 비었거나 확인 안 된 서브가 ${noTeam}개 있어요. 그래도 완료로 저장할까요?`)) return;
  clearTimeout(saveT); saveT = null;
  S.finalized = true;
  try { await putTruth(); toast("완료로 저장했어요"); } catch { S.finalized = false; }
  render();
}

/* ---------------- 점수 ---------------- */
// 서브 i 순간 점수: 2번 서브부터 넣은 팀이 직전 랠리 득점 (첫 서브는 0:0)
function scoreAt(i) {
  let a = 0, b = 0, unk = 0;
  for (let k = 1; k <= i; k++) { const w = S.marks[k].server; if (w === "A") a++; else if (w === "B") b++; else unk++; }
  return { a, b, unk };
}
function curIdx(t) { let c = -1; S.marks.forEach((m, i) => { if (m.t <= t + .05) c = i; }); return c; }

/* ---------------- 그리기 ---------------- */
function render() {
  if (!S.meta) return;
  const ms = S.marks, n = ms.length, f = S.final, goal = f ? f.A + f.B : null;
  $("#cnt").textContent = n;
  // 진행
  const last = scoreAt(n - 1), allTeam = ms.every(m => m.server && !m.win_auto);
  const lastOk = f && n && allTeam && ((last.a === f.A - 1 && last.b === f.B) || (last.a === f.A && last.b === f.B - 1));
  const pf = $("#pFill"); pf.style.width = goal ? `${Math.min(100, n / goal * 100)}%` : "0"; pf.classList.toggle("ok", goal != null && n === goal);
  const np = ms.filter(pending).length, noTeam = ms.filter(m => !m.server).length;
  let msg;
  if (!n) msg = "영상을 보다가 서브하는 순간 A 또는 B";
  else if (goal == null) msg = `서브 ${n}개 · 경기가 끝나면 최종 점수를 넣어 주세요`;
  else if (n !== goal) msg = `서브 ${n} / ${goal}개 <span class="ng">· ${n < goal ? `${goal - n}개 더 필요` : `${n - goal}개 많음`}</span>`;
  else if (!allTeam) msg = `서브 ${n} / ${goal}개 <span class="ng">· 팀이 빈 서브 ${noTeam || ms.filter(m => m.win_auto).length}개</span>`;
  else msg = lastOk ? `서브 ${n} / ${goal}개 <span class="ok">· 점수가 맞아요</span>` : `서브 ${n} / ${goal}개 <span class="ng">· 서브 팀으로 센 점수가 최종 점수와 달라요</span>`;
  if (np) msg += ` <span class="ng">· 자동 후보 ${np}개 확인 전</span>`;
  $("#pMsg").innerHTML = msg;
  const db = $("#doneBtn"); db.textContent = S.finalized ? "✓ 완료됨 · 고치면 다시 저장" : "완료로 저장"; db.classList.toggle("saved", S.finalized);
  // 목록
  const now = V().currentTime, cur = curIdx(now);
  let a = 0, b = 0, unknown = false;
  $("#marks").innerHTML = ms.map((m, i) => {
    if (i) { const w = m.server; if (w === "A") a++; else if (w === "B") b++; else unknown = true; }
    const gap = i ? m.t - ms[i - 1].t : null;
    const tcls = m.win_auto ? "auto" : !m.server ? "none" : "";
    return `<li class="${i === S.sel ? "sel" : ""} ${i === cur ? "now" : ""} ${pending(m) ? "pend" : ""}" data-i="${i}">
      <span class="no">${i + 1}</span>
      <span class="tt">${fmt(m.t)}${gap != null ? `<small>+${gap.toFixed(1)}s</small>` : ""}<span class="nud"><button data-n="-0.1" title="0.1초 앞당기기 (-)">−.1</button><button data-n="0.1" title="0.1초 늦추기 (=)">+.1</button></span></span>
      <span class="team ${tcls}" title="${m.win_auto ? "자동으로 채운 팀 · 맞으면 같은 팀을 눌러 확인" : "서브 넣은 팀"}"><button class="A ${m.server === "A" ? "on" : ""}" data-w="A">A</button><button class="B ${m.server === "B" ? "on" : ""}" data-w="B">B</button></span>
      <span class="sc">${unknown ? "?" : `${a}:${b}`}</span>
      <span class="end ${m.end != null ? "on" : ""}">${m.end != null ? `${fmt(m.end)}<small>${(m.end - m.t).toFixed(1)}s</small>` : "—"}</span>
      <button class="del" title="지우기 (Del)" aria-label="${i + 1}번 지우기">×</button>
      ${pending(m) ? `<span class="cand">자동 후보 · 서브가 맞으면 팀 키 <button data-ok>서브 맞음</button></span>` : ""}</li>`;
  }).join("") || `<li class="empty">서브하는 순간 <kbd>A</kbd> / <kbd>B</kbd><br>(서브 넣은 팀 = 직전 랠리를 딴 팀)<br>랠리가 끝나는 순간 <kbd>E</kbd></li>`;
  $$("#marks li[data-i]").forEach(li => {
    const i = +li.dataset.i;
    li.onclick = () => jump(i);
    li.querySelectorAll("[data-w]").forEach(x => x.onclick = e => { e.stopPropagation(); setTeam(i, x.dataset.w); });
    li.querySelectorAll("[data-n]").forEach(x => x.onclick = e => { e.stopPropagation(); nudge(i, +x.dataset.n); });
    li.querySelector(".del").onclick = e => { e.stopPropagation(); del(i); };
    const ok = li.querySelector("[data-ok]"); if (ok) ok.onclick = e => { e.stopPropagation(); edit(() => { S.marks[i].ok = true; S.sel = i; }); };
  });
  $("#marks li.sel")?.scrollIntoView({ block: "nearest" });
  renderStops(now);
  lastBoard = ""; lastCur = cur;
}

function renderStops(now) {
  const st = S.stops, open = st.find(x => x.t1 == null);
  $("#stCnt").textContent = st.length;
  $$("#acts [data-stop]").forEach(b => {
    const k = b.dataset.stop, on = open?.kind === k;
    b.classList.toggle("open", on); b.disabled = !!open && !on;
    b.querySelector(".lb").textContent = on ? STOP[k].doing : STOP[k].name;
    b.querySelector("small").textContent = on ? `${fmt(open.t0)}부터 · 다시 누르면 저장` : "";
  });
  $("#stops").innerHTML = st.map((x, i) => `<li class="${i === S.selStop ? "sel" : ""} ${now >= x.t0 && (x.t1 == null || now <= x.t1) ? "now" : ""}" data-i="${i}">
      <button class="kind ${x.kind}" title="눌러서 종류 바꾸기">${STOP[x.kind].name}</button>
      <span class="tt">${fmt(x.t0)} → ${x.t1 != null ? `${fmt(x.t1)}<small>${(x.t1 - x.t0).toFixed(1)}s</small>` : `<span class="open">끝 안 찍음 (${STOP[x.kind].key})</span>`}</span>
      <span class="fix"><button data-f="t0" title="시작을 지금 시각으로">시작=지금</button><button data-f="t1" title="끝을 지금 시각으로">끝=지금</button></span>
      <button class="del" title="지우기 (Del)" aria-label="${i + 1}번 중단 구간 지우기">×</button></li>`).join("")
    || `<li class="empty">경기가 멈추면 시작에 <kbd>C</kbd> 콕 교체 · <kbd>P</kbd> 항의 · <kbd>L</kbd> 콕 넘어옴 · <kbd>R</kbd> 휴식<br>다시 시작하기 전에 같은 키(버튼)로 끝 · 저장</li>`;
  $$("#stops li[data-i]").forEach(li => {
    const i = +li.dataset.i;
    li.onclick = () => { S.selStop = i; S.sel = -1; V().currentTime = Math.max(0, S.stops[i].t0 - 1); render(); };
    li.querySelector(".kind").onclick = e => { e.stopPropagation(); setStop(i, x => { x.kind = STOP_ORDER[(STOP_ORDER.indexOf(x.kind) + 1) % STOP_ORDER.length]; }); };
    li.querySelectorAll("[data-f]").forEach(b => b.onclick = e => {
      e.stopPropagation(); const now = r2(V().currentTime), x = S.stops[i];
      if (b.dataset.f === "t0") { if (x.t1 != null && now >= x.t1 - 0.2) { toast("시작은 끝보다 앞이어야 해요", true); return; } setStop(i, x => { x.t0 = now; }); }
      else { if (now <= x.t0 + 0.2) { toast("끝은 시작보다 뒤여야 해요", true); return; } setStop(i, x => { x.t1 = now; }); }
    });
    li.querySelector(".del").onclick = e => { e.stopPropagation(); delStop(i); };
  });
  $("#stops li.sel")?.scrollIntoView({ block: "nearest" });
}

let lastBoard = "", lastCur = -2;
function drawBoard(t) {
  const ms = S.marks, cur = curIdx(t);
  const { a, b, unk } = cur >= 0 ? scoreAt(cur) : { a: 0, b: 0, unk: 0 };
  const m = cur >= 0 ? ms[cur] : null, srv = m?.server || null;
  const inRally = m && (m.end == null || t <= m.end);
  const sx = stopAt(t);
  const key = [cur, a, b, unk, srv, m?.win_auto, inRally, S.names.A, S.names.B, sx?.kind].join("|");
  if (key === lastBoard) return; lastBoard = key;
  const row = k => `<div class="r ${k}"><i></i><span class="nm">${esc(nm(k))}</span>${srv === k ? '<span class="sv">● 서브</span>' : ""}<b>${k === "A" ? a : b}</b></div>`;
  const ft = cur < 0 ? "첫 서브 전"
    : `${cur + 1}번 서브${m.end != null ? (inRally ? " · 랠리 중" : " · 랠리 끝남") : ""}` + (!srv ? ' · <span class="q">팀 없음</span>' : m.win_auto ? ' · <span class="q">자동·확인 전</span>' : "") + (unk ? ` · <span class="q">앞에 팀 없는 서브 ${unk}개</span>` : "");
  const sft = sx ? ` · <span class="st" style="color:var(--s${sx.kind[0].toUpperCase() + sx.kind.slice(1)})">${sx.t1 == null ? STOP[sx.kind].doing : STOP[sx.kind].name + " 구간"}</span>` : "";
  $("#board").innerHTML = `${row("A")}${row("B")}<div class="ft">${ft}${sft}</div>`;
}

/* ---- 타임라인: 위 = 전체, 아래 = 지금 근처 20초 ---- */
const ZOOM = 20;
function fitCanvas(c) {
  const w = c.clientWidth, h = +c.getAttribute("height"), dpr = devicePixelRatio || 1;
  if (c.width !== Math.round(w * dpr)) { c.width = Math.round(w * dpr); c.height = Math.round(h * dpr); }
  const g = c.getContext("2d"); g.setTransform(dpr, 0, 0, dpr, 0, 0); return [g, w, h];
}
function zoomRange(t) { const d = S.meta.duration || 1, t0 = clamp(t - ZOOM * 0.4, 0, Math.max(0, d - ZOOM)); return [t0, Math.min(d, t0 + ZOOM)]; }
function css(v) { return getComputedStyle(document.body).getPropertyValue(v).trim(); }
let COL = null;
function drawTimeline(t) {
  if (!COL) COL = { A: css("--tA"), B: css("--tB"), end: css("--end"), mute: css("--muted"), line: css("--line"), wood: css("--wood"),
    rest: css("--sRest"), shuttle: css("--sShuttle"), protest: css("--sProtest"), let: css("--sLet") };
  const d = S.meta.duration || 1, ms = S.marks;
  const sEnd = x => x.t1 ?? Math.max(x.t0, t);   // 아직 끝을 안 찍었으면 지금까지
  // 전체
  { const [g, w, h] = fitCanvas($("#tlAll")); g.clearRect(0, 0, w, h); const x = s => s / d * w;
    S.stops.forEach(s_ => {   // 서브·랠리와 같은 모양: 시작 눈금 + 아래 띠
      g.fillStyle = COL[s_.kind] + "55"; g.fillRect(x(s_.t0), h - 9, Math.max(1, x(sEnd(s_)) - x(s_.t0)), 6);
      g.fillStyle = COL[s_.kind]; g.fillRect(x(s_.t0) - 1, 5, 2, h - 14);
    });
    ms.forEach((m, i) => {
      const c = m.server ? COL[m.server] : COL.mute;
      if (m.end != null) { g.fillStyle = c + "55"; g.fillRect(x(m.t), h - 9, Math.max(1, x(m.end) - x(m.t)), 6); }
      g.fillStyle = c; g.fillRect(x(m.t) - 1, 5, 2, h - 14);
      if (i === S.sel) { g.strokeStyle = COL.wood; g.lineWidth = 2; g.strokeRect(x(m.t) - 3, 2, 6, h - 8); }
    });
    const [z0, z1] = zoomRange(t); g.strokeStyle = "#ffffff55"; g.lineWidth = 1; g.strokeRect(x(z0) + .5, .5, x(z1) - x(z0) - 1, h - 1);
    g.fillStyle = "#fff"; g.fillRect(x(t) - 1, 0, 2, h); }
  // 근처 20초
  { const [g, w, h] = fitCanvas($("#tlZoom")); g.clearRect(0, 0, w, h);
    const [z0, z1] = zoomRange(t), x = s => (s - z0) / (z1 - z0) * w;
    g.fillStyle = COL.mute; g.font = "10px ui-monospace,monospace"; g.textBaseline = "top";
    for (let s = Math.ceil(z0); s <= z1; s++) { const X = x(s); g.fillStyle = s % 5 ? "#ffffff14" : "#ffffff33"; g.fillRect(X, h - (s % 5 ? 6 : 10), 1, s % 5 ? 6 : 10); if (s % 5 === 0) { g.fillStyle = COL.mute; g.fillText(fmt0(s), X + 3, h - 12); } }
    S.stops.forEach((s_, i) => {   // 서브·랠리와 같은 모양: 시작 막대 + 이름, 구간 띠, 끝 선
      if (sEnd(s_) < z0 || s_.t0 > z1) return;
      const c = COL[s_.kind];
      g.fillStyle = c + "33"; g.fillRect(x(s_.t0), 8, x(sEnd(s_)) - x(s_.t0), 26);
      if (s_.t1 != null) { g.fillStyle = c; g.fillRect(x(s_.t1) - 1, 6, 2, 30); }
      g.fillStyle = c; g.fillRect(x(s_.t0) - 1.5, 4, 3, 34);
      g.font = "bold 12px 'Noto Sans KR',sans-serif"; g.fillStyle = i === S.selStop ? COL.wood : "#fff";
      g.fillText(STOP[s_.kind].name + (s_.t1 == null ? " …" : ""), x(s_.t0) + 5, 16); g.font = "10px ui-monospace,monospace";
    });
    ms.forEach((m, i) => {
      if ((m.end ?? m.t) < z0 || m.t > z1) return;
      const c = m.server ? COL[m.server] : COL.mute;
      if (m.end != null) { g.fillStyle = c + "33"; g.fillRect(x(m.t), 8, x(m.end) - x(m.t), 26); g.fillStyle = COL.end; g.fillRect(x(m.end) - 1, 6, 2, 30); g.fillText("끝", x(m.end) + 3, 8); }
      g.fillStyle = c; g.fillRect(x(m.t) - 1.5, 4, 3, 34);
      g.font = "bold 12px 'Noto Sans KR',sans-serif"; g.fillStyle = i === S.sel ? COL.wood : "#fff";
      g.fillText(`${i + 1}${m.server ? " " + m.server : ""}`, x(m.t) + 5, 16); g.font = "10px ui-monospace,monospace";
    });
    g.fillStyle = "#fff"; g.fillRect(x(t) - 1, 0, 2, h); }
}
function bindTimeline() {
  const seekFrom = (c, e, zoom) => {
    const r = c.getBoundingClientRect(), p = clamp((e.clientX - r.left) / r.width, 0, 1), d = S.meta?.duration || 0;
    if (!d) return;
    if (zoom) { const [z0, z1] = zoomRange(V().currentTime); V().currentTime = z0 + p * (z1 - z0); }
    else V().currentTime = p * d;
  };
  [["#tlAll", false], ["#tlZoom", true]].forEach(([id, zoom]) => {
    const c = $(id); let drag = false;
    c.onpointerdown = e => { drag = true; c.setPointerCapture(e.pointerId); seekFrom(c, e, zoom); };
    c.onpointermove = e => { if (drag && !zoom) seekFrom(c, e, zoom); };
    c.onpointerup = () => drag = false;
  });
}

let lastT = -1;
function loop() {
  const v = V();
  if (S.meta) {
    const t = v.currentTime;
    if (t !== lastT || !lastBoard) {
      lastT = t;
      $("#clock").textContent = `${fmt(t)} / ${fmt0(S.meta.duration)}`;
      drawBoard(t); drawTimeline(t);
      const c = curIdx(t); if (c !== lastCur) { lastCur = c; $$("#marks li").forEach((li, i) => li.classList.toggle("now", i === c)); }
    }
    $("#playBtn").textContent = v.paused ? "▶" : "❚❚";
  }
  requestAnimationFrame(loop);
}

/* ---------------- 조작 ---------------- */
function step(d) { const v = V(); v.currentTime = clamp(v.currentTime + d, 0, S.meta?.duration || 0); }
function frame(n) { const v = V(); v.pause(); step(n / (S.meta?.fps || 30)); }
function toggle() { const v = V(); v.paused ? v.play() : v.pause(); }
function setRate(r) { V().playbackRate = r; $$("#speed button").forEach(b => b.classList.toggle("on", +b.dataset.r === r)); }

function bindUi() {
  $("#playBtn").onclick = toggle;
  V().onclick = toggle;
  $$(".vl-ctrl [data-d]").forEach(b => b.onclick = () => step(+b.dataset.d));
  $$(".vl-ctrl [data-f]").forEach(b => b.onclick = () => frame(+b.dataset.f));
  $$("#speed button").forEach(b => b.onclick = () => setRate(+b.dataset.r));
  ["finA", "finB"].forEach(id => {
    const el = $("#" + id);
    el.oninput = () => { el.value = el.value.replace(/\D/g, ""); readFinal(); };
    el.onkeydown = e => { if (e.key === "Enter" || e.key === "Escape") el.blur(); };
  });
  $("#doneBtn").onclick = markDone;
  // 기록 버튼: 키와 같은 일. 누른 뒤 초점을 빼서 Space(재생)가 버튼을 다시 누르지 않게
  $$("#acts [data-act]").forEach(b => b.onclick = () => { b.blur(); if (!S.meta) return; const k = b.dataset.act; k === "E" ? endKey() : teamKey(k); });
  $$("#acts [data-stop]").forEach(b => b.onclick = () => { b.blur(); if (S.meta) stopKey(b.dataset.stop); });
  // 기록 버튼 보이기 · 숨기기 (이 브라우저에 기억)
  const showActs = on => {
    $("#acts").hidden = !on; const tg = $("#actsTg");
    tg.textContent = on ? "기록 버튼 숨기기" : "기록 버튼 보이기"; tg.setAttribute("aria-expanded", on); tg.classList.toggle("on", on);
    try { localStorage.setItem("label.acts", on ? "1" : "0"); } catch { }
    lastBoard = "";
  };
  let actsOn = true; try { actsOn = localStorage.getItem("label.acts") !== "0"; } catch { }
  showActs(actsOn);
  $("#actsTg").onclick = e => { e.currentTarget.blur(); showActs($("#acts").hidden); };
  bindTimeline();
  document.addEventListener("keydown", onKey);
  window.addEventListener("resize", () => { lastBoard = ""; });
}
const KO = { "ㅁ": "a", "ㅠ": "b", "ㄷ": "e", "ㅋ": "z", "ㄱ": "r", "ㅊ": "c", "ㅔ": "p", "ㅣ": "l" };
function onKey(e) {
  if (e.target.matches("input, select, textarea") || !S.meta) return;
  if (e.ctrlKey || e.metaKey || e.altKey) { if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z") { e.preventDefault(); undo(); } return; }
  const k = KO[e.key] || (e.key.length === 1 ? e.key.toLowerCase() : e.key);
  const ms = S.marks, t = V().currentTime;
  let done = true;
  switch (k) {
    case "a": teamKey("A"); break;
    case "b": teamKey("B"); break;
    case "e": endKey(); break;
    case "r": stopKey("rest"); break;
    case "c": stopKey("shuttle"); break;
    case "p": stopKey("protest"); break;
    case "l": stopKey("let"); break;
    case "z": undo(); break;
    case " ": toggle(); break;
    case "ArrowLeft": step(e.shiftKey ? -5 : -1); break;
    case "ArrowRight": step(e.shiftKey ? 5 : 1); break;
    case ",": frame(-1); break;
    case ".": frame(1); break;
    case "[": { const i = ms.map(m => m.t < t - 1.6).lastIndexOf(true); if (i >= 0) jump(i); break; }
    case "]": { const i = ms.findIndex(m => m.t > t + 1.6); if (i >= 0) jump(i); break; }
    case "-": if (S.sel >= 0) nudge(S.sel, -0.1); break;
    case "=": if (S.sel >= 0) nudge(S.sel, 0.1); break;
    case "Delete": case "Backspace": if (S.selStop >= 0) delStop(S.selStop); else if (S.sel >= 0) del(S.sel); break;
    case "Enter": if (S.sel >= 0 && pending(ms[S.sel])) edit(() => { ms[S.sel].ok = true; }); break;
    case "Escape": S.sel = -1; S.selStop = -1; render(); break;
    default: done = false;
  }
  if (done) e.preventDefault();
}

boot().catch(e => toast(e.message, true));
