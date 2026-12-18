const $ = selector => document.querySelector(selector);
const esc = value => String(value ?? "").replace(/[&<>"']/g, char => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[char]));
const labels = { pending: "승인 대기", active: "사용 중", rejected: "거절", suspended: "정지" };

async function loadUsers() {
  const response = await fetch("/api/auth/admin/users");
  if (!response.ok) throw new Error("회원 목록을 불러오지 못했어요.");
  const users = await response.json();
  $("#users").innerHTML = users.map(user => {
    const actions = user.role === "admin" ? `<span class="role">관리자</span>` : user.status === "pending"
      ? `<button data-user="${user.id}" data-status="active">승인</button><button class="danger" data-user="${user.id}" data-status="rejected">거절</button>`
      : user.status === "active"
        ? `<button class="danger" data-user="${user.id}" data-status="suspended">정지</button>`
        : `<button data-user="${user.id}" data-status="active">승인</button>`;
    return `<tr class="${user.status === "pending" ? "is-pending" : ""}"><td><span class="status ${esc(user.status)}">${labels[user.status] || esc(user.status)}</span></td>
      <td>${esc(user.display_name)}</td><td>${esc(user.email || "이메일 미제공")}</td>
      <td>${new Date(user.created_at * 1000).toLocaleDateString("ko-KR")}</td><td class="actions">${actions}</td></tr>`;
  }).join("") || `<tr><td colspan="5" class="empty">가입 신청이 없어요.</td></tr>`;
  $("#notice").textContent = (() => { const n = users.filter(user => user.status === "pending").length; return n ? `승인을 기다리는 신청이 ${n}개 있어요. 전체 계정 ${users.length}개.` : `전체 계정 ${users.length}개. 기다리는 신청은 없어요.`; })();
}

$("#users").addEventListener("click", async event => {
  const button = event.target.closest("button[data-user]");
  if (!button) return;
  const action = labels[button.dataset.status];
  if (!confirm(`${button.closest("tr").children[1].textContent} 계정을 ‘${action}’ 상태로 바꿀까요?`)) return;
  button.disabled = true;
  try {
    const response = await fetch(`/api/auth/admin/users/${button.dataset.user}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ status: button.dataset.status }),
    });
    if (!response.ok) throw new Error((await response.json()).detail || "상태를 변경하지 못했어요.");
    await loadUsers();
  } catch (error) {
    $("#notice").textContent = error.message;
    button.disabled = false;
  }
});

$("#logout").onclick = async () => {
  try {
    await fetch("/auth/logout", { method: "POST" });
    location.replace("/login");
  } catch (error) {
    $("#notice").textContent = "로그아웃하지 못했어요: " + error.message;
  }
};

loadUsers().catch(error => { $("#notice").textContent = error.message; });
