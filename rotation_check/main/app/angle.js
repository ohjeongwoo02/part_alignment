"use strict";
// 각도 확인 화면. 한 회 = 홈에서 촬영 → 원하는 각도로 놓기 → 바로 위에서 촬영 → 각도 오차. 서버는 rotation_check_app.py의 /api/angle.

const $ = (selector) => document.querySelector(selector);
let rows = [], real = false, busy = false, asked = false; // asked: 이 화면에서 첫 경로를 사람이 확인했는가

async function api(path, body) {
  const options = body === undefined ? {} : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
  try {
    return await (await fetch(path, options)).json();
  } catch {
    return { ok: false, reason: "앱 서버의 답을 받지 못했습니다. python rotation_check_app.py real이 켜져 있는지 확인하세요. 로봇이 움직이는 중일 수 있으니 먼저 로봇을 보세요." };
  }
}

function notice(kind, title, body = "") {
  const box = $("#notice"), text = document.createElement("div");
  for (const [tag, cls, value] of [["p", "notice-title", title], ["p", "notice-body", body]]) {
    const p = document.createElement(tag);
    p.className = cls;
    p.textContent = value;
    text.append(p);
  }
  box.className = `notice ${kind}`;
  box.replaceChildren(text);
  box.hidden = false;
}

const wanted = () => ($("#want").value === "" ? NaN : Number($("#want").value));
const valid = () => wanted() >= -90 && wanted() <= 90;

function refresh() {
  const done = rows.length, goal = Number($("#goal").value) || 30;
  $("#run").textContent = busy ? "실행 중" : `${done + 1}회째 실행 (목표 ${goal}회)`;
  $("#run").disabled = busy || !real || !valid() || !$("#estop").checked;
  $("#home").disabled = busy || !$("#estop").checked;
  for (const id of ["#want", "#goal", "#reset"]) $(id).disabled = busy;
  if (valid()) $("#eraser").setAttribute("transform", `rotate(${-wanted()} 120 120)`);
}

function show(data) {
  rows = data.rows;
  real = data.real;
  $("#mode").textContent = real ? "실제 장비 모드 · 실제 로봇이 움직입니다" : "연습 모드에서는 쓸 수 없습니다";
  $("#mode").classList.toggle("real", real);
  $("#rule").textContent = `오차 ${data.ok_deg}° 안이고 놓을 자리와 ${data.ok_mm} mm 안이면 통과입니다. 모든 기록은 main/angle_log.csv에 있습니다.`;
  const errors = rows.filter((r) => r["오차_deg"] !== "").map((r) => Number(r["오차_deg"]));
  const mean = (list) => list.reduce((a, b) => a + b, 0) / list.length;
  const signed = (v) => `${v > 0 ? "+" : ""}${v.toFixed(1)}°`;
  const m = mean(errors), sizes = errors.map(Math.abs);
  const stats = [
    ["한 횟수", `${rows.length}회`], ["통과", `${rows.filter((r) => r["결과"] === "통과").length}회`],
    ["오차 크기 평균", errors.length ? `${mean(sizes).toFixed(1)}°` : "—"], ["가장 큰 오차", errors.length ? `${Math.max(...sizes).toFixed(1)}°` : "—"],
    ["한쪽 쏠림(평균)", errors.length ? signed(m) : "—"],
    ["흩어짐(표준편차)", errors.length > 1 ? `${Math.sqrt(errors.reduce((a, e) => a + (e - m) ** 2, 0) / (errors.length - 1)).toFixed(1)}°` : "—"],
  ];
  $("#stats").replaceChildren(...stats.map(([k, v]) => {
    const div = document.createElement("div"), dt = document.createElement("dt"), dd = document.createElement("dd");
    dt.textContent = k;
    dd.textContent = v;
    div.append(dt, dd);
    return div;
  }));
  const unit = (v, u) => (v === "" ? "—" : `${Number(v).toFixed(1)}${u}`);
  $("#rows").replaceChildren(...[...rows].reverse().map((r) => {
    const tr = document.createElement("tr");
    const cells = [r["회"], unit(r["놓기 전 각도_deg"], "°"), unit(r["원하는 각도_deg"], "°"), unit(r["놓은 각도_deg"], "°"), r["오차_deg"] === "" ? "—" : signed(Number(r["오차_deg"])), unit(r["자리 차이_mm"], " mm"), r["결과"] + (r["이유"] ? `: ${r["이유"]}` : "")];
    tr.append(...cells.map((value, i) => {
      const td = document.createElement("td");
      td.textContent = value;
      if (i && i < 6) td.className = "num";
      if (i === 6 && r["결과"] !== "통과") td.className = "bad";
      return td;
    }));
    return tr;
  }));
  refresh();
}

async function run() {
  const want = wanted();
  notice("info", "지우개를 찍고 경로를 계산하는 중입니다", "작업대에 손을 넣지 마세요. 곧 로봇이 움직입니다.");
  const plan = await api("/api/angle/prepare", { want_deg: want });
  $("#home").hidden = !plan.need_home;
  if (!plan.ok) return notice("fail", "움직이지 않았습니다", plan.reason);
  const steps = plan.path.map((r) => `${r.n}. ${r.name}  X ${r.x_mm.toFixed(0)}, Y ${r.y_mm.toFixed(0)}, Z ${r.z_mm.toFixed(0)} mm, ${r.speed_mm_s.toFixed(0)} mm/s`).join("\n");
  if (!asked && !confirm(`첫 회라 경로를 한 번 확인합니다. 확인을 누르면 로봇이 바로 움직입니다.\n\n지금 ${plan.before_deg.toFixed(1)}° → 원하는 각도 ${want}° (손목을 ${plan.turn_deg}° 돌림)\n\n${steps}`)) return notice("info", "취소했습니다", "로봇은 움직이지 않았습니다.");
  asked = true;
  if (!$("#estop").checked) return notice("info", "멈췄습니다", "확인란이 풀려 있어 로봇을 움직이지 않았습니다.");
  $("#moving").hidden = false;
  notice("info", "옮기는 중입니다", `${plan.before_deg.toFixed(1)}° → ${want}°. 놓은 뒤 바로 위에서 찍고 홈으로 돌아옵니다.`);
  const out = await api("/api/execute", { token: plan.token, confirm: true, estop_ok: true });
  $("#moving").hidden = true;
  if (out.row) {
    const r = out.row;
    $("#photo").src = `/api/image/look?t=${Date.now()}`;
    show(await api("/api/angle"));
    notice(r["결과"] === "통과" ? "ok" : "warn", r["오차_deg"] === "" ? `${r["회"]}회: 각도를 재지 못했습니다` : `${r["회"]}회: 오차 ${r["오차_deg"]}°`, r["이유"] || `원하는 각도 ${want}°, 놓은 각도 ${r["놓은 각도_deg"]}°. 지우개를 집을 자리로 옮겨 놓고 다음 회를 누르세요.`);
  }
  if (!out.ok) {
    $("#estop").checked = false;
    notice("fail", "동작이 멈췄습니다", out.reason);
  }
}

async function guarded(work) {
  busy = true;
  refresh();
  try {
    await work();
  } finally {
    busy = false;
    refresh();
  }
}

$("#photo").onload = () => { $("#photo").hidden = false; };
$("#photo").onerror = () => { $("#photo").hidden = true; };
$("#run").addEventListener("click", () => guarded(run));
$("#home").addEventListener("click", () => guarded(async () => {
  if (!confirm("로봇이 위로 곧게 올라간 뒤 촬영 대기 자세로 갑니다. 움직일까요?")) return;
  const data = await api("/api/home/go", { confirm: true, estop_ok: $("#estop").checked });
  $("#home").hidden = data.ok;
  notice(data.ok ? "ok" : "fail", data.ok ? "촬영 대기 자세에 도착했습니다" : "보내지 못했습니다", data.reason);
}));
$("#reset").addEventListener("click", async () => {
  if (confirm("1회부터 새로 셉니다. 지금까지의 기록은 angle_log.csv에 남습니다.")) show(await api("/api/angle/reset", {}));
});
for (const id of ["#want", "#goal", "#estop"]) $(id).addEventListener("input", refresh);
api("/api/angle").then((data) => (data.ok ? show(data) : notice("fail", "앱에 연결하지 못했습니다", data.reason)));
