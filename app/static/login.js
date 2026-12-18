const $ = selector => document.querySelector(selector);
const message = $("#notice");
const googleBtn = $("#googleLogin");
const errorText = {
  setup: "서버 로그인 설정이 비어 있어요. data/auth.env에 HTTPS 주소와 Google 키를 넣고 서버를 다시 시작해 주세요.",
  admin_setup: "첫 관리자 이메일이 서버에 설정되지 않았어요.",
  provider: "Google 로그인이 서버에 설정되지 않았어요.",
  callback: "Google 로그인을 끝내지 못했어요. 다시 시도해 주세요.",
  state: "로그인 확인 시간이 지났어요. 다시 로그인해 주세요.",
  cancelled: "로그인을 취소했어요.",
};

function setNotice(text, tone = "") {
  message.textContent = text;
  message.dataset.tone = tone;
}

function disableGoogle(reason) {
  googleBtn.setAttribute("aria-disabled", "true");
  googleBtn.title = reason;
  googleBtn.addEventListener("click", event => event.preventDefault());
}

async function loadLogin() {
  const params = new URLSearchParams(location.search);
  if (params.has("error")) {
    setNotice(errorText[params.get("error")] || errorText.callback, "bad");
    history.replaceState(null, "", "/login");
  }
  try {
    const [providers, session] = await Promise.all([
      fetch("/api/auth/providers").then(response => response.json()),
      fetch("/api/auth/me").then(response => response.json()),
    ]);
    if (!providers.google) disableGoogle(errorText.provider);
    else if (!providers.admin_ready) disableGoogle(errorText.admin_setup);
    if (!providers.google || !providers.admin_ready) setNotice(!providers.google ? errorText.provider : errorText.admin_setup, "bad");

    const user = session.user;
    if (!user) {
      if (!params.has("error") && providers.google && providers.admin_ready) message.hidden = true;
      return;
    }
    googleBtn.hidden = true;
    $("#fineprint").hidden = true;
    $("#signed").hidden = false;
    message.hidden = false;
    if (user.status === "active") {
      if (user.role !== "admin") { location.replace("/"); return; }
      setNotice(`${user.display_name}님, 관리자로 로그인했어요.`, "good");
      $("#appLink").hidden = false;
      $("#adminLink").hidden = false;
    } else if (user.status === "pending") {
      setNotice(`${user.display_name}님, 가입 신청을 받았어요. 관리자가 승인하면 이 화면에서 바로 시작할 수 있어요.`, "wait");
    } else if (user.status === "rejected") {
      setNotice("가입 신청이 승인되지 않았어요. 관리자에게 문의해 주세요.", "bad");
    } else {
      setNotice("이 계정은 이용이 정지됐어요. 관리자에게 문의해 주세요.", "bad");
    }
  } catch {
    message.hidden = false;
    setNotice("서버에 연결하지 못했어요. PC에서 서버가 켜져 있는지 확인해 주세요.", "bad");
  }
}

$("#logout").onclick = async () => {
  try {
    await fetch("/auth/logout", { method: "POST" });
    location.replace("/login");
  } catch {
    setNotice("로그아웃하지 못했어요. 페이지를 새로고침해 주세요.", "bad");
  }
};

loadLogin();

/* ---------------- 코트 위 랠리 연출: 셔틀이 오가다 떨어지면 이긴 팀 점수가 오른다 ---------------- */
(function rallyDemo() {
  const NS = "http://www.w3.org/2000/svg";
  const shuttle = $("#shuttle"), shadow = $("#shadow"), marks = $("#marks"), playersG = $("#players");
  const scoreEl = { A: $("#scoreA"), B: $("#scoreB") }, rallyText = $("#rallyText"), serveDot = $("#serveDot");
  const reduce = matchMedia("(prefers-reduced-motion: reduce)").matches;

  // 코트 단위 = 0.1 m. A팀 왼쪽(x < 67), B팀 오른쪽
  const players = [
    { team: "A", x: 38, y: 18 }, { team: "A", x: 24, y: 44 },
    { team: "B", x: 96, y: 43 }, { team: "B", x: 110, y: 17 },
  ];
  for (const p of players) {
    p.el = document.createElementNS(NS, "g");
    p.el.setAttribute("class", `player ${p.team.toLowerCase()}`);
    p.el.innerHTML = `<circle class="ring" r="4.2"/><circle r="2.6"/>`;
    playersG.appendChild(p.el);
    p.tx = p.x; p.ty = p.y;
  }
  const score = { A: 0, B: 0 };
  let server = "A";

  const place = (el, x, y) => el.setAttribute("transform", `translate(${x.toFixed(2)} ${y.toFixed(2)})`);
  const draw = () => players.forEach(p => place(p.el, p.x, p.y));
  draw();

  if (reduce) {
    scoreEl.A.textContent = "21"; scoreEl.B.textContent = "19";
    rallyText.textContent = "경기 종료";
    place(shuttle, 70, 30); shadow.setAttribute("cx", 70); shadow.setAttribute("cy", 30);
    return;
  }

  const rand = (a, b) => a + Math.random() * (b - a);
  const spot = team => team === "A" ? { x: rand(6, 58), y: rand(4, 57) } : { x: rand(76, 128), y: rand(4, 57) };
  const nearest = (team, pt) => players.filter(p => p.team === team)
    .reduce((best, p) => Math.hypot(p.x - pt.x, p.y - pt.y) < Math.hypot(best.x - pt.x, best.y - pt.y) ? p : best);

  function flip(team) {
    const el = scoreEl[team];
    el.classList.remove("bump"); void el.offsetWidth;
    el.textContent = score[team];
    el.classList.add("bump");
  }

  function ripple(x, y, team) {
    const c = document.createElementNS(NS, "circle");
    c.setAttribute("class", `land ${team.toLowerCase()}`);
    c.setAttribute("cx", x); c.setAttribute("cy", y); c.setAttribute("r", 1.5);
    marks.appendChild(c);
    setTimeout(() => c.remove(), 1400);
  }

  function flight(from, to, ms, peak) {
    return new Promise(resolve => {
      const t0 = performance.now();
      const ang = Math.atan2(to.y - from.y, to.x - from.x) * 180 / Math.PI;
      const step = now => {
        const t = Math.min(1, (now - t0) / ms);
        const e = t < .5 ? 2 * t * t : 1 - (-2 * t + 2) ** 2 / 2;   // 날아가며 빨랐다 느려짐
        const x = from.x + (to.x - from.x) * e, y = from.y + (to.y - from.y) * e;
        const h = 4 * peak * e * (1 - e);
        shuttle.setAttribute("transform", `translate(${x.toFixed(2)} ${(y - h).toFixed(2)}) rotate(${ang.toFixed(1)}) scale(${(1 + h / 30).toFixed(3)})`);
        shadow.setAttribute("cx", x.toFixed(2)); shadow.setAttribute("cy", y.toFixed(2));
        shadow.setAttribute("opacity", (0.55 - h / 60).toFixed(2));
        players.forEach(p => { p.x += (p.tx - p.x) * 0.06; p.y += (p.ty - p.y) * 0.06; });
        draw();
        if (t < 1) requestAnimationFrame(step); else resolve();
      };
      requestAnimationFrame(step);
    });
  }

  const wait = ms => new Promise(r => setTimeout(r, ms));

  async function rally() {
    // 서브 대형: 서버는 서비스 코트 앞쪽, 리시버는 대각선
    const sTeam = server, rTeam = server === "A" ? "B" : "A";
    const even = score[sTeam] % 2 === 0;
    const sp = players.filter(p => p.team === sTeam), rp = players.filter(p => p.team === rTeam);
    const srvY = (sTeam === "A") === even ? 44 : 17;
    const srvX = sTeam === "A" ? 52 : 82, rcvX = rTeam === "A" ? 50 : 84;
    sp[0].tx = srvX; sp[0].ty = srvY; sp[1].tx = sTeam === "A" ? 30 : 104; sp[1].ty = 30.5;
    rp[0].tx = rcvX; rp[0].ty = 61 - srvY; rp[1].tx = rTeam === "A" ? 26 : 108; rp[1].ty = 30.5;
    rallyText.textContent = "서브 준비";
    serveDot.dataset.team = sTeam;
    let from = { x: srvX, y: srvY };
    await flight(from, from, 900, 0);
    rallyText.textContent = "랠리 중";

    let team = sTeam;
    const hits = 2 + Math.floor(Math.random() * 5);
    for (let i = 0; i < hits; i++) {
      const other = team === "A" ? "B" : "A";
      const to = spot(other);
      const hitter = nearest(other, to);
      hitter.tx = to.x; hitter.ty = to.y;
      const dist = Math.hypot(to.x - from.x, to.y - from.y);
      const smash = Math.random() < 0.3;
      await flight(from, to, smash ? 380 + dist * 3 : 650 + dist * 5, smash ? 6 : 14 + Math.random() * 12);
      from = to; team = other;
    }
    // 마지막 샷: 받지 못하고 바닥에 떨어짐 → 친 팀 득점
    const winner = team, loser = team === "A" ? "B" : "A";
    const to = spot(loser);
    await flight(from, to, 700 + Math.hypot(to.x - from.x, to.y - from.y) * 4, 10);
    ripple(to.x, to.y, winner);
    score[winner] += 1;
    server = winner;
    flip(winner);
    rallyText.textContent = `${winner}팀 득점`;
    await wait(900);
    if (score[winner] >= 21) {
      rallyText.textContent = `${winner}팀 게임`;
      await wait(1800);
      score.A = 0; score.B = 0; flip("A"); flip("B");
    }
  }

  (async function loop() {
    for (;;) {
      if (document.hidden) { await wait(500); continue; }
      await rally();
    }
  })();
})();
