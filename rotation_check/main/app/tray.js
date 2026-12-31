// 여러 부품 정렬 화면. 서버는 rotation_check_app.py의 /api/tray(tray_run.py). 누른 자리는 사진 픽셀(u, v)로 보낸다.
import * as THREE from "three";
import { OrbitControls } from "./vendor/OrbitControls.js";

const $ = (selector) => document.querySelector(selector);
let data = null, busy = false, shotAt = 0; // shotAt: 사진이 바뀔 때만 배경 그림을 다시 읽는다
let page = "work", screen = "cells", registering = false; // 고른 화면, 카메라 칸에 보이는 것, 새 부품 등록 중인지

async function api(path, body) {
  const options = body === undefined ? {} : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
  try {
    return await (await fetch(path, options)).json();
  } catch {
    return { ok: false, reason: "앱 서버의 답을 받지 못했습니다. python rotation_check_app.py가 켜져 있는지 확인하세요. 로봇이 움직이는 중일 수 있으니 먼저 로봇을 보세요." };
  }
}

function notice(kind, title, body = "") {
  const box = $("#notice"), text = document.createElement("div");
  for (const [cls, value] of [["notice-title", title], ["notice-body", body]]) {
    const p = document.createElement("p");
    p.className = cls;
    p.textContent = value;
    text.append(p);
  }
  box.className = `notice ${kind}`;
  box.replaceChildren(text);
  box.hidden = false;
  if (kind !== "info") box.scrollIntoView({ block: "nearest" });
}

// ---------- 3D 점 ----------

THREE.Object3D.DEFAULT_UP.set(0, 0, 1);
const view = $("#cloud"), renderer = new THREE.WebGLRenderer({ antialias: true }), scene = new THREE.Scene(), eye = new THREE.PerspectiveCamera(40, 1.25, 1, 5000);
renderer.setPixelRatio(window.devicePixelRatio);
renderer.setClearColor("#16222b");
view.append(renderer.domElement);
const controls = new OrbitControls(eye, renderer.domElement), render = () => renderer.render(scene, eye);
controls.addEventListener("change", render);
let points = null, uv = null;

function resize() {
  if (!view.clientWidth) return;
  renderer.setSize(view.clientWidth, view.clientHeight);
  eye.aspect = view.clientWidth / view.clientHeight;
  eye.updateProjectionMatrix();
  render();
}
new ResizeObserver(resize).observe(view);

const unpack = (text, Kind) => new Kind(Uint8Array.from(atob(text), (c) => c.charCodeAt(0)).buffer);

async function drawCloud() {
  const got = await api("/api/tray/cloud");
  if (!got.ok) return;
  const shape = new THREE.BufferGeometry();
  shape.setAttribute("position", new THREE.BufferAttribute(unpack(got.xyz, Float32Array), 3));
  shape.setAttribute("color", new THREE.BufferAttribute(unpack(got.rgb, Uint8Array), 3, true));
  uv = unpack(got.uv, Uint16Array);
  if (points) {
    scene.remove(points);
    points.geometry.dispose();
    points.material.dispose();
  }
  points = new THREE.Points(shape, new THREE.PointsMaterial({ size: 0.9, vertexColors: true }));
  scene.add(points);
  shape.computeBoundingBox();
  const mid = shape.boundingBox.getCenter(new THREE.Vector3());
  controls.target.set(mid.x, mid.y, 10);
  eye.position.set(mid.x - 130, mid.y, 290); // 사진과 같은 쪽(로봇)에서 내려다본다
  controls.update();
  resize();
}

let down = null;
view.addEventListener("pointerdown", (e) => { down = [e.clientX, e.clientY]; });
view.addEventListener("pointerup", (e) => {
  if (!down || !points || Math.hypot(e.clientX - down[0], e.clientY - down[1]) > 5) return; // 끌어서 돌린 것
  const box = renderer.domElement.getBoundingClientRect(), ray = new THREE.Raycaster();
  ray.params.Points.threshold = 1.5;
  ray.setFromCamera(new THREE.Vector2(((e.clientX - box.left) / box.width) * 2 - 1, 1 - ((e.clientY - box.top) / box.height) * 2), eye);
  const hits = ray.intersectObject(points), front = hits.filter((h) => h.distance < hits[0].distance + 8); // 뒤에 비치는 점은 뺀다
  const hit = front.sort((a, b) => a.distanceToRay - b.distanceToRay)[0];
  if (hit && registering) pick(uv[2 * hit.index], uv[2 * hit.index + 1]);
});

// ---------- 공통 ----------

// 서버의 각도는 로봇 X+가 0°다. 보일 때만 각도기 용지처럼 사진 오른쪽을 0°로 바꾼다
const wrap = (v, turn = 360) => ((((v + turn / 2) % turn) + turn) % turn) - turn / 2;
const degNum = (v) => wrap(v + data.show_deg), deg = (v) => (v === null || v === undefined ? "—" : `${degNum(v).toFixed(1)}°`);
const turnText = (v) => (Math.abs(v) < 0.5 ? "그대로" : `${v > 0 ? "반시계" : "시계"} ${Math.abs(v).toFixed(0)}°`);
const safe = (text) => String(text).replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);
const moved = (r) => !!(r.slot || r.other); // 놓을 자리나 보관할 곳으로 옮긴 것
const press = (box, on) => { for (const b of box.children) b.setAttribute("aria-pressed", on(b)); };
const stamp = (path) => `${path}?t=${shotAt}`;

function showPage(name) {
  page = name;
  document.body.dataset.page = name;
  for (const id of ["work", "manage", "db", "setup"]) $(`#${id}`).hidden = id !== name;
  press($("#pages"), (b) => b.dataset.page === name);
  if (name !== "setup") {
    register(false);
    if (live) liveEnd();
  }
  if (name === "manage" || name === "setup") loadHistory();
  if (name === "db") loadDb();
  if (name === "setup") loadParts();
  if (data) show(data);
}
$("#pages").addEventListener("click", (e) => data && e.target.dataset.page && showPage(e.target.dataset.page));
$("#to-setup").addEventListener("click", () => data && showPage("setup"));

function refresh() {
  for (const el of document.querySelectorAll("button:not([data-free]), input, select")) el.disabled = busy;
  if (!data) return;
  $("#stop").disabled = !data.running || data.halt;
  if (busy) return;
  $("#save").disabled = !data.reg || !$("#name").value.trim();
  for (const el of document.querySelectorAll("#quick button, #goal")) el.disabled = !data.reg;
  const why = [
    [!data.reg, "먼저 「설정」에서 부품을 고르세요."], [data.used.length >= data.place.count, "놓을 자리에 부품이 있습니다. 치우고 「칸을 비웠음」을 누르세요."],
    [unsaved(), "「설정」에서 바꾼 값을 저장하세요."], [!$("#estop").checked || !$("#clear-ok").checked, "위의 두 가지를 확인하고 체크하세요."],
  ].find(([bad]) => bad);
  $("#why").textContent = why?.[1] ?? "";
  $("#run").disabled = $("#center").disabled = !!why;
  $("#home").disabled = !$("#home-ok").checked;
  $("#live-on").disabled = false;
  for (const el of document.querySelectorAll("[data-teach], #corner")) el.disabled = !live;
}

async function guarded(work) {
  if (busy) return;
  busy = true;
  refresh();
  try {
    await work();
  } finally {
    busy = false;
    refresh();
  }
}

// ---------- 작업 ----------

const CAPTION = {
  cells: () => (data.photo ? "사진에서 보이는 칸 순서 그대로입니다." : "「시작」을 누르면 먼저 사진을 찍어 각도를 읽습니다."),
  photo: () => (registering ? "부품의 앞쪽(커넥터, 홈)을 누르세요. 휠을 돌리면 더 커집니다." : "노란 선 안의 부품만 잽니다. 빨간 번호는 각도를 못 잰 부품입니다."),
  cloud: () => `끌면 돌아가고 휠로 확대합니다.${registering ? " 여기서도 면을 누를 수 있습니다." : ""}`,
  after: () => "놓은 뒤 다시 찍은 사진입니다. 노란 화살표가 놓인 방향입니다.",
};
function setScreen(name) {
  const has = { cells: !registering, photo: data.photo, cloud: data.photo, after: data.after && !registering };
  screen = has[name] ? name : registering ? "photo" : "cells";
  for (const b of $("#tabs").children) {
    b.disabled = !has[b.dataset.view];
    b.setAttribute("aria-pressed", b.dataset.view === screen);
  }
  for (const id of Object.keys(has)) $(`#${id}`).toggleAttribute("hidden", id !== screen || (id !== "cells" && !has[id]));
  $("#screen").className = `screen${registering ? " pick" : ""}`;
  $("#cap").textContent = data.photo || !registering ? CAPTION[screen]() : "";
}
$("#tabs").addEventListener("click", (e) => data && e.target.dataset.view && setScreen(e.target.dataset.view));

const offText = (c) => (!c ? "확인하는 중" : c.deg === null ? `각도를 못 잼${c.why ? `: ${safe(c.why)}` : ""}` : `${Math.abs(c.off) <= data.place.tol ? "방향 맞음" : "방향 불량"}, 오차 ${Math.abs(c.off).toFixed(1)}°${c.redo ? `, ${c.redo}번 다시 맞춤` : ""}`);
const nearest = (r) => data.cells.reduce((best, c, i) => (Math.hypot(c.x - r.x_mm, c.y - r.y_mm) < Math.hypot(data.cells[best].x - r.x_mm, data.cells[best].y - r.y_mm) ? i : best), 0);

// 트레이 네 칸, 놓는 자리, 보관할 곳. 칸 그림은 찍은 사진을 칸 크기로 자른 것이다
function drawCells() {
  const list = data.results, name = safe(data.name || (data.real ? "부품" : $("#fake").value)), at = Array.from({ length: 4 }, () => []);
  const doing = Number(/^(\d+)번:/.exec(data.running)?.[1]) - 1;
  list.forEach((r, i) => at[nearest(r)].push([r, i]));
  $("#tray-cells").innerHTML = data.cells.map((c, n) => {
    const [r, i] = at[n][0] ?? [], more = at[n].length > 1 ? `<small>이 칸에 ${at[n].length}개가 있습니다</small>` : "";
    if (!data.photo) return '<article class="cell blank"><p>아직 찍지 않음</p></article>';
    if (!r) return `<article class="cell blank"><p>비어 있음</p></article>`;
    if (r.reject) return `<article class="cell blank"><p>${r.check?.deg == null ? "각도를 못 잼" : "방향 불량"}<small>보관할 곳으로 뺌</small></p></article>`;
    if (moved(r)) return `<article class="cell blank"><p>${r.other ? r.unsure ? "따로 뺌<small>각도를 못 잼</small>" : "따로 뺌<small>등록한 부품이 아님</small>" : `정렬 끝<small>${turnText(wrap(data.reg.goal - r.deg, data.reg.period))} 돌림</small><small>${offText(r.check)}</small>`}</p></article>`;
    const [kind, text] = !data.reg ? ["found", "각도를 재려면 부품을 고르세요"] : r.deg !== null ? ["found", `${name} ${deg(r.deg)}`] : r.is_other ? ["miss", r.seems ? `다른 부품: ${safe(r.seems)}` : "모르는 물건"] : r.over ? ["miss", "각도를 못 잼"] : ["found", "위에서 다시 찍어 확인"];
    const fit = !data.reg || r.score === null || r.score === undefined ? "" : `<small>${r.seems && r.like ? `${safe(r.seems)} ${Math.round(r.like * 100)}% 일치, ` : ""}${name} ${Math.round(r.score * 100)}% 일치</small>`;
    const wait = r.deg === null && !r.is_other && r.why ? `<small>${safe(r.why)}</small>` : "";
    return `<article class="cell ${doing === i ? "now" : kind}" title="${safe(r.why || r.left || "")}"><svg viewBox="${c.box.join(" ")}" preserveAspectRatio="xMidYMid slice"><image href="${stamp("/api/image/tray")}" width="1280" height="1024"/></svg><p>${text}${fit}${wait}${more}</p></article>`;
  }).join("");
  const put = list.findLast((r) => r.slot), full = data.used.length > 0, look = put && data.slot_seen, gone = look && !look.full, stored = list.find((r) => r.other), bin = $("#other-cell"), spot = $("#put-cell");
  spot.className = `cell put${!gone && put?.check && (put.check.deg === null || Math.abs(put.check.off) > data.place.tol) ? " bad" : ""}${put && data.after ? "" : " blank"}`;
  spot.innerHTML = `${put && data.after ? `<img src="${stamp(look ? "/api/image/tray_slot" : "/api/image/tray_after")}" alt="놓는 자리 사진">` : ""}<p>놓는 자리<small>${gone ? `비었음. 방금 놓은 것: ${offText(put.check)}` : put ? offText(put.check) : full ? "부품이 있음" : "비어 있음"}</small></p>`;
  bin.className = "cell bin blank";
  bin.innerHTML = `<p>따로 빼는 통<small>${!data.place.other ? "쓰지 않음" : stored ? "방금 넣었음" : "계속 넣음"}</small></p>`;
}

// 사람이 손을 넣어야 할 때와 넣으면 안 될 때를 한 문장에 섞지 않는다
function bannerText() {
  const text = data.running;
  if (data.halt) return `이번 부품까지 하고 멈춥니다. ${text}`;
  if (text.includes("놓은 부품을 치우면")) return `${text.split("놓은 부품을 치우면")[0]}로봇이 멈춰 기다리고 있어요. 놓은 부품을 치워 주세요. 손을 빼면 2초 뒤 이어서 움직입니다`;
  if (/손을 (빼면|넣지)/.test(text)) return text;
  return `정렬하는 중이에요. 작업 범위에 손을 넣지 마세요. ${text}`;
}

// 로봇이 하는 일의 이름으로 다섯 단계 가운데 어디인지 정한다
const stepOf = (text) => (/복귀/.test(text) ? 5 : /놓은/.test(text) ? 4 : /놓을 자리|보관할 곳|놓는 높이|그리퍼 열기|위로 올라가기/.test(text) ? 3 : /부품 위로|집는 높이|그리퍼 닫기|들어 올리기/.test(text) ? 2 : text ? 1 : 0);
function drawWork() {
  const list = data.results, g = data.reg, now = stepOf(data.running), all = list.length > 0 && list.every(moved) && !data.running;
  $("#line").textContent = data.running ? "가동 중" : "대기";
  $("#line").className = `pill${data.running ? " on" : ""}`;
  $("#k-left").textContent = data.photo ? list.filter((r) => !moved(r)).length : "—";
  $("#today").textContent = g ? data.name || (data.real ? "저장 안 한 부품" : $("#fake").value) : "고르지 않음";
  $("#goal-now").textContent = g ? deg(g.goal) : "—";
  const r = list.findLast((q) => q.slot) ?? list.find((q) => q.deg !== null), turn = r && r.deg !== null && g ? wrap(g.goal - r.deg, g.period) : null;
  $("#a-first").textContent = turn === null ? "—" : deg(r.deg);
  $("#a-turn-name").textContent = turn === null || Math.abs(turn) < 0.05 ? "돌림" : `${turn > 0 ? "반시계로" : "시계로"} 돌림`;
  $("#a-turn").textContent = turn === null ? "—" : `${Math.abs(turn).toFixed(1)}°`;
  $("#a-last").textContent = r?.check && r.check.deg !== null ? deg(g.goal + r.check.off) : "—";
  [...$("#five").children].forEach((li, i) => { li.className = i + 1 === now ? "now" : all || (now && i + 1 < now) ? "done" : ""; });
  $("#banner").className = `banner${data.running ? " on" : ""}`;
  $("#banner").textContent = data.running ? bannerText() : "로봇이 멈춰 있습니다. 급하게 멈출 때는 항상 펜던트 비상정지를 누르세요.";
  drawCells();
}

// 무엇을 할지 보여 주고 승낙을 받는다. Esc와 취소는 모두 움직이지 않는다
function ask(plan) {
  const items = (list, lines) => list.replaceChildren(...lines.map((text) => Object.assign(document.createElement("li"), { textContent: text })));
  items($("#ask-lines"), plan.lines);
  items($("#ask-path"), plan.first);
  $("#ask-more").hidden = !plan.first.length;
  const box = $("#ask");
  box.returnValue = "";
  box.showModal();
  return new Promise((done) => box.addEventListener("close", () => done(box.returnValue === "yes"), { once: true }));
}

async function shoot() {
  notice("info", "찍는 중입니다", "작업대에 손을 넣지 마세요. 로봇은 움직이지 않습니다.");
  const got = await api("/api/tray/shoot", { fake: $("#fake").value });
  $("#recover").hidden = !got.need_home;
  shotAt = Date.now();
  if (!got.ok) {
    const now = await api("/api/tray");
    if (now.ok) show(now);
    notice("fail", "재지 못했습니다", got.reason);
    return false;
  }
  $("#notice").hidden = true;
  show(got);
  setScreen(registering ? "photo" : "cells");
  zoomTray();
  drawCloud();
  return true;
}
$("#shoot").addEventListener("click", () => guarded(shoot));

// 다시 맞추는 횟수는 이 브라우저에 기억해 둔다
const redoCount = (v) => (v === "" || v === null || !Number.isFinite(Number(v)) ? 1 : Math.min(10, Math.max(0, Math.round(Number(v)))));
try { $("#redo").value = redoCount(localStorage.getItem("redo")); } catch { /* 기억하지 못해도 그대로 쓴다 */ }
$("#redo").addEventListener("change", () => { $("#redo").value = redoCount($("#redo").value); try { localStorage.setItem("redo", $("#redo").value); } catch { /* 위와 같다 */ } });

// 로봇 속도도 이 브라우저에 기억해 둔다. 비었거나 범위를 벗어나면 가까운 값으로 바꾼다
const speedOf = (v) => { const [low, top] = data?.speed_range ?? [20, 60]; return v === "" || v === null || !Number.isFinite(Number(v)) ? Math.min(60, top) : Math.min(top, Math.max(low, Math.round(Number(v)))); };
function loadSpeed() { // 상한은 서버(robot.json)에서 오므로 받은 뒤에 채운다. 먼저 채우면 상한을 올려도 60으로 깎인다
  try { $("#speed").value = speedOf(localStorage.getItem("speed")); } catch { $("#speed").value = speedOf(null); }
}
$("#speed").addEventListener("change", () => {
  const asked = Number($("#speed").value), top = data?.speed_range[1] ?? 60;
  if (asked > top) notice("warn", `로봇 속도는 ${top} mm/s까지만 됩니다`, `${asked}을 넣어서 ${top}으로 바꿨습니다. 상한은 robot 폴더의 robot.json에 있는 speed_max_mm_s입니다.`);
  $("#speed").value = speedOf($("#speed").value); try { localStorage.setItem("speed", $("#speed").value); } catch { /* 위와 같다 */ } });

// 시작: 찍기 → 할 일 보여 주기 → 승낙을 받으면 로봇이 움직인다
$("#run").addEventListener("click", () => work(false));
$("#center").addEventListener("click", () => work(true)); // 부품을 옮기지 않고 그 자리에서 한 번씩 잡았다 놓은 뒤 다시 찍어, 그리퍼 가운데를 맞춘다
$("#to-tray").addEventListener("click", () => guarded(async () => {
  if (!confirm("비상정지 버튼 옆에 사람이 있고, 로봇 주변에 아무도 없나요?\n로봇이 위로 곧게 올라간 뒤 트레이 위(사진 찍는 자세)로 갑니다.")) return;
  notice("info", "트레이 위로 가는 중입니다", "로봇 주변에 손을 넣지 마세요.");
  const got = await api("/api/home/go", { confirm: true, estop_ok: true });
  if (got.ok) $("#recover").hidden = true;
  notice(got.ok ? "ok" : "fail", got.ok ? "트레이 위에 도착했습니다" : "보내지 못했습니다", got.ok ? "" : got.reason);
}));
const work = (center) => guarded(async () => {
  if (!(await shoot())) return;
  const auto = !center && $("#auto").checked, plan = await api("/api/tray/plan", {});
  if (!plan.ok) return notice("fail", "움직이지 않았습니다", plan.reason);
  if (center) [plan.lines, plan.first] = [["부품을 그 자리에서 한 번씩 잡았다 놓고, 트레이를 다시 찍어 집는 중심을 맞춥니다", "부품을 옮기지는 않습니다. 끝날 때까지 트레이에 손을 넣지 마세요"], []];
  if (auto) plan.lines.push("이 확인은 처음 한 번만 합니다. 놓은 부품을 치우고 손을 빼면 2초 뒤 혼자 다음 부품을 옮기고, 트레이가 비면 멈춥니다");
  if (!(await ask(plan))) return notice("info", "취소했습니다", "로봇은 움직이지 않았습니다.");
  // 몇 분 걸리므로 진행 상황은 따로 읽는다. 답이 끊겨도 서버가 끝났다고 할 때까지 기다린다
  let got = null;
  api("/api/tray/run", { token: plan.token, confirm: true, auto, center, redo: redoCount($("#redo").value), speed: speedOf($("#speed").value), estop_ok: $("#estop").checked, clear_ok: $("#clear-ok").checked }).then((answer) => { got = answer; });
  for (let missed = 0, quiet = 0, seen = ""; ;) {
    await new Promise((done) => setTimeout(done, 700));
    const now = await api("/api/tray");
    if (now.ok) {
      missed = 0;
      const mark = JSON.stringify([now.done, now.after, now.slot_seen, now.results.map((r) => [r.x_mm, r.deg, r.slot, r.other, r.check])]); // 사진이 새로 생겼을 때만 그림을 다시 읽는다
      if (mark !== seen) shotAt = Date.now();
      seen = mark;
      show(now);
      quiet = now.running ? 0 : quiet + 1;
      if ((quiet && got) || quiet > 5) break;
    } else if (++missed > 10) break;
  }
  for (const id of ["#estop", "#clear-ok"]) $(id).checked = false;
  got ??= { ok: false, reason: "서버의 답을 받지 못했습니다. 로봇이 멈췄는지 눈으로 보고, 「관리」의 기록을 확인하세요." };
  $("#recover").hidden = !got.need_home;
  shotAt = Date.now();
  if (got.results) show(got);
  if (center) return notice(got.ok ? "ok" : "fail", got.ok ? "집는 중심을 맞췄습니다" : "중심을 맞추지 못했습니다", got.ok ? got.center : got.reason);
  await loadHistory();
  const put = data.results.filter((r) => r.slot), stored = data.results.filter((r) => r.other).length, left = data.results.filter((r) => !moved(r));
  const wrong = put.filter((r) => !r.check || r.check.deg === null || Math.abs(r.check.off) > data.place.tol);
  const text = [...wrong.map((r) => (r.check?.deg == null ? `놓은 각도를 확인하지 못했습니다. ${r.check?.why ?? ""}` : `목표와 ${r.check.off.toFixed(1)}° 차이로 놓였습니다.`)), ...left.map((r) => r.left || r.why).filter(Boolean).slice(0, 2)].join("\n");
  notice(!got.ok ? "fail" : wrong.length || !(put.length + stored) ? "warn" : "ok", got.ok ? `${got.done?.put ?? put.length}개를 돌려 놓았습니다${(got.done?.other ?? stored) ? `. 모르는 물건 ${got.done?.other ?? stored}개는 따로 뺐습니다` : ""}` : "동작이 멈췄습니다", got.reason || text);
});
$("#stop").addEventListener("click", async () => {
  $("#stop").disabled = true;
  const got = await api("/api/tray/stop", {});
  if (!got.ok) notice("fail", "정지를 전하지 못했습니다", "펜던트 비상정지를 누르세요.");
});

$("#clear").addEventListener("click", () => guarded(async () => {
  if (!confirm("놓는 자리의 부품을 실제로 치웠습니까? 남아 있으면 그 위에 또 놓습니다.")) return;
  const got = await api("/api/tray/clear", {});
  if (got.ok) show(got);
  else notice("fail", "비우지 못했습니다", got.reason);
}));
$("#go-home").addEventListener("click", async () => {
  if (live) await liveEnd();
  $("#recover").hidden = false;
  $("#recover").scrollIntoView({ block: "center" });
});
$("#home").addEventListener("click", () => guarded(async () => {
  if (!confirm("로봇이 위로 곧게 올라간 뒤 촬영 대기 자세(잡을 자세)로 갑니다. 움직일까요?")) return;
  const got = await api("/api/home/go", { confirm: true, estop_ok: $("#home-ok").checked });
  $("#home-ok").checked = false;
  $("#recover").hidden = got.ok;
  notice(got.ok ? "ok" : "fail", got.ok ? "촬영 대기 자세에 도착했습니다" : "보내지 못했습니다", got.ok ? "" : got.reason);
}));

// ---------- 관리 ----------

let past = { rows: [], tol: 2, steps: {} }, day = "today", who = "", kind = "";
const KIND = { ok: "양품", bad: "방향 불량", other: "모르는 물건", unseen: "각도 확인 못 함", fail: "옮기지 못함" }, COLOR = { bad: "var(--red)", other: "var(--purple)", unseen: "#b57a10", fail: "#5b6975" };
const localDay = () => { const d = new Date(); return [d.getFullYear(), d.getMonth() + 1, d.getDate()].map((v) => String(v).padStart(2, "0")).join("-"); };
const mean = (list) => (list.length ? list.reduce((a, b) => a + b, 0) / list.length : null);
const count = (rows, k) => rows.filter((r) => r.result === k).length;

async function loadHistory() {
  const got = await api("/api/history");
  if (!got.ok) return;
  past = got;
  const today = past.rows.filter((r) => r.time.startsWith(localDay())), done = today.filter((r) => r.result !== "fail");
  $("#k-all").textContent = done.length;
  for (const k of ["ok", "bad", "other"]) $(`#k-${k}`).textContent = count(today, k);
  $("#k-time").textContent = mean(done.map((r) => r.s))?.toFixed(0) ?? "—";
  drawLog();
}

function drawLog() {
  const span = past.rows.filter((r) => day === "all" || r.time.startsWith(localDay())), names = [...new Set(span.map((r) => r.name))];
  if (who && !names.includes(who)) who = "";
  $("#names").innerHTML = [["", "전체", span.length], ...names.map((n) => [n, n, span.filter((r) => r.name === n).length])].map(([v, text, n]) => `<button type="button" data-free data-name="${safe(v)}" aria-pressed="${v === who}">${safe(text)} ${n}개</button>`).join("");
  const mine = span.filter((r) => !who || r.name === who), done = mine.filter((r) => r.result !== "fail"), sure = count(mine, "ok") + count(mine, "bad");
  $("#m-all").textContent = done.length;
  $("#m-time").textContent = mean(done.map((r) => r.s))?.toFixed(0) ?? "—";
  $("#m-rate").textContent = sure ? Math.round((100 * count(mine, "ok")) / sure) : "—";
  $("#m-bad").textContent = count(mine, "bad");
  $("#kinds").innerHTML = ["", ...Object.keys(KIND)].filter((k) => !k || count(mine, k)).map((k) => `<button type="button" data-free data-kind="${k}" aria-pressed="${k === kind}">${k ? KIND[k] : "전체"} ${k ? count(mine, k) : mine.length}</button>`).join("");
  const rows = mine.map((r, i) => [r, mine.length - i]).filter(([r]) => !kind || r.result === kind);
  $("#log").innerHTML = rows.map(([r, n]) => `<tr class="${r.result}"><td>${n}</td><td>${safe(r.time.slice(5).replace("-", "/"))}</td><td>${r.result === "other" ? "모름" : safe(r.name)}</td><td>${plain(r.first)} → ${plain(r.last)}</td><td>${r.turn === null ? "—" : turnText(r.turn)}</td><td>${r.dist === null ? "—" : `${r.dist.toFixed(1)} mm`}</td><td>${r.redo ? `${r.redo}번` : "—"}</td><td>${r.s.toFixed(0)}초</td><td class="res">${KIND[r.result]}${r.off === null ? "" : ` ${Math.abs(r.off).toFixed(1)}°`}</td><td><button type="button" data-free data-n="${past.rows.indexOf(r)}">자세히</button></td></tr>`).join("") || '<tr><td colspan="10" class="empty">아직 기록이 없습니다. 「작업」에서 정렬하면 여기에 남습니다.</td></tr>';
  const bad = Object.keys(COLOR).map((k) => [k, count(mine, k)]).filter(([, n]) => n), top = Math.max(1, ...bad.map(([, n]) => n));
  $("#reasons").innerHTML = bad.map(([k, n]) => `<div><span>${KIND[k]}</span><i style="--w:${(100 * n) / top}%;--c:${COLOR[k]}"></i>${n}개</div>`).join("") || '<p class="hint">실패한 것이 없습니다.</p>';
  const errors = names.map((n) => [n, mean(mine.filter((r) => r.name === n && r.off !== null).map((r) => Math.abs(r.off)))]).filter(([, v]) => v !== null), far = Math.max(past.tol * 1.25, ...errors.map(([, v]) => v));
  $("#errors").innerHTML = errors.map(([n, v]) => `<div><span>${safe(n)}</span><i class="limit" style="--w:${(100 * v) / far}%;--c:var(--blue);--limit:${(100 * past.tol) / far}%"></i>${v.toFixed(1)}°</div>`).join("") || '<p class="hint">각도를 확인한 기록이 없습니다.</p>';
  $("#tol-now").textContent = past.tol;
  const took = {};
  for (const run of new Set(mine.map((r) => r.run))) for (const [name, s] of past.steps?.[run] ?? []) if (!/다시 맞추기|이어서|멈춤/.test(name)) (took[name.replace(/^\d+번: /, "")] ??= []).push(s);
  const slow = Object.entries(took).map(([n, list]) => [n, mean(list)]).filter(([, v]) => v >= 0.1).sort((a, b) => b[1] - a[1]).slice(0, 10);
  $("#slow").innerHTML = slow.map(([n, v]) => `<div><span>${safe(n)}</span><i style="--w:${(100 * v) / slow[0][1]}%;--c:var(--blue)"></i>${v.toFixed(1)}초</div>`).join("") || '<p class="hint">아직 기록이 없습니다.</p>';
}
const plain = (v) => (v === null ? "—" : `${v.toFixed(1)}°`); // 기록의 각도는 이미 각도기 눈금이다
// 이 부품을 옮긴 단계만 고른다. 번호가 없는 단계(촬영, 확인)는 바로 앞 번호의 것이다. 첫 번호가 나오기 전과 마지막 복귀는 함께 한 준비라 같이 보여 준다
function stepsOf(r) {
  let now = "";
  return (past.steps?.[r.run] ?? []).filter(([name]) => {
    now = name.startsWith("촬영 대기 자세로") ? "" : name.match(/^(\d+)번: /)?.[1] ?? now;
    return !now || now === r.n;
  });
}
$("#days").addEventListener("click", (e) => { if (e.target.dataset.day) { day = e.target.dataset.day; press($("#days"), (b) => b.dataset.day === day); drawLog(); } });
$("#names").addEventListener("click", (e) => { if ("name" in e.target.dataset) { who = e.target.dataset.name; drawLog(); } });
$("#kinds").addEventListener("click", (e) => { if ("kind" in e.target.dataset) { kind = e.target.dataset.kind; drawLog(); } });
$("#log").addEventListener("click", (e) => {
  const r = past.rows[e.target.dataset.n];
  if (!r) return;
  $("#shot-title").textContent = `${r.time} ${r.name}: ${KIND[r.result]}`;
  $("#shot-img").hidden = !r.photo;
  if (r.photo) $("#shot-img").src = `/api/image/work_${r.photo}`;
  $("#shot-why").textContent = [`처음 ${plain(r.first)}, 놓은 뒤 ${plain(r.last)}`, r.off === null ? "" : `목표와 ${plain(r.off)}, ${r.dist?.toFixed(1)} mm 차이`, r.why, r.photo ? "" : "이 작업은 사진을 남기기 전의 기록입니다."].filter(Boolean).join(". ");
  const mm = (v) => (v === null ? "—" : `${v.toFixed(1)} mm`);
  const info = [["찾은 자리", `X ${mm(r.x)}, Y ${mm(r.y)}`], ["처음 각도", plain(r.first)], ["목표 각도", plain(r.goal)], ["돌린 각도", r.turn === null ? "—" : turnText(r.turn)], ["놓은 각도", plain(r.last)], ["각도 오차", plain(r.off)], ["위치 오차", mm(r.dist)], ["모양 일치", r.score === null ? "—" : `${Math.round(100 * r.score)}%`], ["다시 맞춤", r.redo ? `${r.redo}번` : "없음"], ["각도를 잰 자리", r.where || "—"], ["놓은 곳", r.slot ? (/^\d+$/.test(r.slot) ? `${r.slot}번 칸` : r.slot) : "옮기지 않음"], ["이유", r.why || "—"]];
  $("#shot-info").innerHTML = info.map(([k, v]) => `<tr><th>${k}</th><td>${safe(v)}</td></tr>`).join("");
  $("#shot-steps").innerHTML = stepsOf(r).map(([name, s], i) => `<tr><td>${i + 1}</td><td>${safe(name)}</td><td>${s.toFixed(1)}초</td></tr>`).join("") || '<tr><td colspan="3">단계 기록이 없습니다.</td></tr>';
  $("#shot").showModal();
});
$("#export").addEventListener("click", () => {
  const cell = (v) => `"${String(v ?? "").replace(/"/g, '""').replace(/^[=+@]/, "'$&")}"`;
  const lines = [["시각", "부품", "결과", "처음 각도(°)", "돌린 각도(°, 반시계 +)", "놓은 각도(°)", "각도 오차(°)", "위치 오차(mm)", "시간(초)", "다시 맞춘 횟수", "찾은 X(mm)", "찾은 Y(mm)", "모양 일치", "이유"], ...past.rows.map((r) => [r.time, r.name, KIND[r.result], r.first, r.turn?.toFixed(1), r.last, r.off, r.dist, r.s.toFixed(1), r.redo, r.x, r.y, r.score, r.why])];
  const a = Object.assign(document.createElement("a"), { href: URL.createObjectURL(new Blob([`\ufeff${lines.map((l) => l.map(cell).join(",")).join("\r\n")}`], { type: "text/csv" })), download: `정렬기록_${localDay()}.csv` });
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
});
$("#wipe").addEventListener("click", () => guarded(async () => {
  if (!confirm("화면의 기록을 모두 비울까요? 지금까지의 기록 파일은 지우지 않고 이름 뒤에 시각을 붙여 남깁니다.")) return;
  const got = await api("/api/history/clear", { confirm: true });
  if (!got.ok) notice("fail", "비우지 못했습니다", got.reason);
  await loadHistory();
}));

// ---------- DB ----------

let table = "align_result";
async function loadDb() {
  const got = await api(`/api/db/${table}`);
  $("#db-say").className = `db-say ${got.ok ? "on" : "off"}`;
  $("#db-say").textContent = got.ok ? `연결됨  ${got.address}${got.new ? `  (방금 작업 ${got.new}건을 새로 넣었습니다)` : ""}` : got.reason ?? "앱을 껐다 켜세요.";
  $("#db-tabs").innerHTML = got.ok ? got.tables.map((t) => `<button type="button" data-free data-table="${t.name}" aria-pressed="${t.name === table}">${safe(t.title)} ${t.rows}</button>`).join("") : "";
  $("#db-head").innerHTML = got.ok ? `<tr>${got.head.map((h) => `<th>${safe(h.replace(/_/g, " "))}</th>`).join("")}</tr>` : "";
  const cell = (v) => (v === null ? "—" : typeof v === "number" && !Number.isInteger(v) ? v.toFixed(2) : safe(String(v)));
  $("#db-rows").innerHTML = got.ok ? got.rows.map((r) => `<tr>${r.map((v) => `<td>${cell(v)}</td>`).join("")}</tr>`).join("") || `<tr><td class="empty" colspan="${got.head.length}">아직 넣은 것이 없습니다.</td></tr>` : "";
}
$("#db-tabs").addEventListener("click", (e) => { if (e.target.dataset.table) { table = e.target.dataset.table; loadDb(); } });
$("#db-again").addEventListener("click", loadDb);

// ---------- 설정: 연결과 값 ----------

// 위쪽 표시와 설정의 목록을 함께 바꾼다. 장비를 쓰는 중이면 서버가 마지막 값을 준다
async function checkLinks() {
  const got = await api("/api/connect"), say = got.ok ? got : { robot: got.reason, camera: got.reason };
  say.grip = say.robot; // 그리퍼는 로봇의 I/O로 여닫으므로 로봇이 이어지면 쓸 수 있는 것으로 본다. 따로 확인할 신호가 없다
  for (const el of document.querySelectorAll("[data-link]")) {
    const why = say[el.dataset.link], unknown = say.note || why === null;
    el.className = unknown ? "" : why ? "off" : "on";
    el.title = say.note || why || "";
    el.querySelector("b").textContent = say.note ? "연습" : why === null ? "확인 중" : why ? "끊김" : "연결됨";
  }
  $("#c-why").textContent = say.note || [...new Set([say.robot, say.camera])].filter(Boolean).join(" ");
}
$("#connect").addEventListener("click", () => guarded(checkLinks));
(async () => {
  for (;;) {
    if (!document.hidden) await checkLinks();
    await new Promise((done) => setTimeout(done, 5000));
  }
})();

const UNIT = { preset: "번", tol: "±°", base: "°" }, BOX = { tip: "#place-common", dz: "#place-common", preset: "#place-common", tol: "#place-tol", base: "#place-tol", x: "#place-xy", y: "#place-xy", other_x: "#place-xy", other_y: "#place-xy", other_dz: "#place-xy" };
const NAME = { tip: "집는 손끝 높이", dz: "놓는 높이", preset: "파지 번호", tol: "허용 오차", base: "0° 기준 보정", x: "놓을 자리 X", y: "놓을 자리 Y" };
const placeBody = () => Object.fromEntries([...document.querySelectorAll("#setup [name]")].map((el) => [el.name, el.value === "" ? null : Number(el.value)]));
const unsaved = () => document.querySelector("#place-tol input") && Object.entries(placeBody()).some(([key, value]) => value !== data.place[key]);
function fillPlace(force) {
  if (!$("#place-tol").children.length) for (const [key, box] of Object.entries(BOX)) {
    const label = document.createElement("label"), input = document.createElement("input"), [low, high] = data.place_ranges[key];
    Object.assign(input, { type: "number", name: key, id: `p-${key}`, min: low, max: high, step: "any" });
    label.append(`${NAME[key] ?? data.place_labels[key]} (${UNIT[key] ?? "mm"})`, input);
    $(box).append(label);
    force = true;
  }
  if (force) for (const el of document.querySelectorAll("#setup [name]")) el.value = data.place[el.name];
}
const edited = () => { $("#unsaved").hidden = !unsaved(); drawMap(); refresh(); };
$("#setup").addEventListener("input", (e) => e.target.name && edited());
$("#save-place").addEventListener("click", () => guarded(async () => {
  const got = await api("/api/tray/place", placeBody());
  if (!got.ok) return notice("warn", "저장하지 않았습니다", got.reason);
  show(got, true);
  if (got.far?.length) return notice("warn", "저장했지만 팔이 닿지 않을 수 있습니다", `${got.far.map((n) => n.replace("1번 칸", "놓을 자리")).join(", ")}은 손목 각도에 따라 팔이 닿지 않습니다. 로봇에 더 가깝게 옮기는 것이 좋습니다.`);
  notice("ok", "설정을 저장했습니다", "앱을 껐다 켜도 이 값을 씁니다.");
}));

// ---------- 설정: 부품 등록과 놓는 방향 ----------

let parts = [];
async function loadParts() {
  if (data?.real) {
    const got = await api("/api/parts");
    if (got.ok) parts = got.parts;
  }
  drawParts();
}
const drawParts = () => {
  if (!data) return;
  $("#parts").innerHTML = parts.map((q) => `<button type="button" data-part="${safe(q.name)}" aria-pressed="${q.name === data.name}"><img src="data:image/jpeg;base64,${q.photo}" alt=""><span>${safe(q.name)}<small>${q.name === data.name ? "사용 중" : "등록됨"}</small></span></button>`).join("") + '<button type="button" class="new" data-new><span>+</span>새 부품 찍기</button>';
  refresh();
};
$("#parts").addEventListener("click", (e) => {
  const b = e.target.closest("button");
  if (!b || busy) return;
  if ("new" in b.dataset) {
    if (live) liveEnd();
    register(true);
    show(data);
    $("#notice").hidden = true;
    return $("#shoot-reg").focus({ preventScroll: true });
  }
  guarded(async () => {
    const got = await api("/api/tray/load", { name: b.dataset.part });
    if (!got.ok) return notice("warn", "불러오지 못했습니다", got.reason);
    register(false);
    show(got, true);
    drawParts();
    notice("ok", `「${got.name}」을 쓰도록 정했습니다`, `파지 번호 ${got.place.preset}번. 「작업」 화면에서 시작하면 됩니다.`);
  });
});

// 등록하는 동안에는 카메라 화면 칸을 설정으로 옮겨 온다
function register(on) {
  registering = on;
  if (!on) setZoom(null);
  $("#newpart").hidden = !on;
  document.body.classList.toggle("enrolling", on); // 등록하는 동안에는 사진이 큰 전용 화면으로 바꾼다
  if (on) $("#stage-here").append($("#stage"));
  else $("#work .side").before($("#stage"));
}
document.addEventListener("keydown", (e) => { if (e.key === "Escape" && registering && !busy) { register(false); show(data); } });
$("#shoot-reg").addEventListener("click", () => { lastPick = null; guarded(shoot); });
$("#reg-end").addEventListener("click", () => { register(false); show(data); });
let lastPick = null; // 고른 뒤 「돌려도 똑같이 생겼나요?」를 바꾸면 같은 자리를 다시 읽는다
$("#period").addEventListener("change", () => lastPick && pick(...lastPick));
const pick = (u, v) => guarded(async () => {
  lastPick = [u, v];
  const got = await api("/api/tray/pick", { u, v, period: Number($("#period").value), face: $("#face").checked, slope: $("#slope").checked, edge: $("#edge").checked });
  if (!got.ok) return notice("warn", "이 자리는 쓸 수 없습니다", got.reason);
  shotAt = Date.now();
  show(got);
  drawParts();
  notice("ok", got.reg.shape ? "부품 모양을 읽었습니다" : got.reg.edge ? "선을 골랐습니다" : "면을 골랐습니다", data.real ? "사진의 화살표가 맞으면 이름을 저장하세요. 틀리면 다시 누르세요." : "「작업」 화면에서 시작하면 됩니다.");
});
for (const mine of ["#face", "#slope", "#edge"]) $(mine).addEventListener("change", (e) => { if (e.target.checked) for (const other of ["#face", "#slope", "#edge"]) if (other !== mine) $(other).checked = false; }); // 셋 중 하나만
// 등록 화면의 사진은 트레이가 꽉 차게 확대해 보여 준다. 휠로 더 키우고 줄인다. 누른 자리는 화면에 보이는 크기에서 계산하므로 확대해도 맞는다
let zoom = null;
function setZoom(next) {
  zoom = next;
  $("#photo").style.transform = next ? `translate(${next.x}px, ${next.y}px) scale(${next.s})` : "";
}
function zoomTray() {
  const box = $("#screen"), w = box.clientWidth, h = box.clientHeight, k = Math.min(w / 1280, h / 1024), all = data.cells.map((c) => c.box);
  if (!registering || !data.photo || !k) return setZoom(null);
  const x0 = Math.max(0, Math.min(...all.map((b) => b[0]))), y0 = Math.max(0, Math.min(...all.map((b) => b[1]))), x1 = Math.min(1280, Math.max(...all.map((b) => b[0] + b[2]))), y1 = Math.min(1024, Math.max(...all.map((b) => b[1] + b[3])));
  const s = Math.min(4, Math.max(1, Math.min(w / ((x1 - x0) * k), h / ((y1 - y0) * k)) * 0.94)), at = (mid, size, full) => size / 2 - ((size - full * k) / 2 + mid * k) * s;
  setZoom({ s, x: at((x0 + x1) / 2, w, 1280), y: at((y0 + y1) / 2, h, 1024) });
}
window.addEventListener("resize", () => data && registering && zoomTray());
$("#screen").addEventListener("wheel", (e) => {
  if (!registering || screen !== "photo" || !zoom) return;
  e.preventDefault();
  const box = $("#screen").getBoundingClientRect(), px = e.clientX - box.left, py = e.clientY - box.top, s = Math.min(8, Math.max(1, zoom.s * (e.deltaY < 0 ? 1.2 : 1 / 1.2))), r = s / zoom.s;
  setZoom(s === 1 ? { s, x: 0, y: 0 } : { s, x: px - (px - zoom.x) * r, y: py - (py - zoom.y) * r });
}, { passive: false });
$("#photo").addEventListener("click", (e) => {
  if (!registering) return;
  // 사진은 비율을 지켜 가운데에 맞춰 그려지므로 둘레의 빈 곳을 뺀다
  const img = e.target, box = img.getBoundingClientRect(), scale = Math.min(box.width / img.naturalWidth, box.height / img.naturalHeight);
  const u = (e.clientX - box.left - (box.width - img.naturalWidth * scale) / 2) / scale, v = (e.clientY - box.top - (box.height - img.naturalHeight * scale) / 2) / scale;
  if (u >= 0 && v >= 0 && u < img.naturalWidth && v < img.naturalHeight) pick(u, v);
});
$("#save").addEventListener("click", () => guarded(async () => {
  const name = $("#name").value.trim();
  let got = await api("/api/tray/save", { name });
  if (got.exists && confirm(`「${name}」이 이미 있습니다. 덮어쓸까요?`)) got = await api("/api/tray/save", { name, overwrite: true });
  if (!got.ok) return notice("warn", "저장하지 않았습니다", got.reason);
  register(false);
  show(got);
  await loadParts();
  notice("ok", `「${name}」을 저장했습니다`, "이제 부품을 다른 각도로 놓고 「작업」 화면에서 시작하세요.");
}));

const setGoal = (value) => guarded(async () => {
  const got = await api("/api/tray/goal", { deg: value });
  if (!got.ok) return notice("warn", "목표 각도를 바꾸지 못했습니다", got.reason);
  show(got);
  notice("ok", `목표 각도를 ${deg(got.reg.goal)}로 정했습니다`, data.name ? "" : "부품을 저장하지 않아서 앱을 끄면 사라집니다.");
});
$("#quick").addEventListener("click", (e) => { if (e.target.id === "goal-reset") setGoal(degNum(data.reg.dir)); else if (e.target.dataset.deg) setGoal(Number(e.target.dataset.deg)); });
$("#goal").addEventListener("change", (e) => setGoal(e.target.value === "" ? null : Number(e.target.value)));

function drawGoal() {
  const g = data.reg, at = (v, r) => [r * Math.cos((v * Math.PI) / 180), -r * Math.sin((v * Math.PI) / 180)].map((n) => n.toFixed(1)).join(" ");
  let out = '<circle r="100" fill="#fff" stroke="#0b7a59" stroke-width="2" stroke-dasharray="4 5"/>';
  for (const [v, text] of [[0, "0°"], [90, "90°"], [180, "180°"], [270, "-90°"]]) out += `<text x="${at(v, 116).replace(" ", '" y="')}">${text}</text>`;
  if (g) {
    const v = degNum(g.goal);
    out += `<path d="M0 0L${at(v, 78)}M${at(v - 11, 62)}L${at(v, 80)}L${at(v + 11, 62)}" stroke="#0b7a59" stroke-width="7" stroke-linecap="round" stroke-linejoin="round" fill="none"/>`;
  }
  $("#dial").innerHTML = `${out}<circle r="6" fill="#17212b"/>`;
  $("#goal-title").textContent = g ? `${data.name || (data.real ? "새 부품" : $("#fake").value)} 놓는 방향` : "놓는 방향";
  $("#reg-photo").hidden = !g;
  if (g) $("#reg-photo").src = `data:image/jpeg;base64,${g.photo}`;
  $("#reg").textContent = !g ? "부품을 고르면 놓을 방향이 나옵니다." : g.shape ? `등록한 각도 ${deg(g.dir)}. 부품 모양 전체로 알아봅니다.` : `등록한 각도 ${deg(g.dir)}. ${g.edge ? `길이 ${g.edge.toFixed(0)} mm인 옆선` : g.tilt ? `${g.tilt.toFixed(0)}° 기울어진 면` : `높이 ${g.face_z.toFixed(0)} mm인 면`}을 방향 기준으로 씁니다.${g.photo_old ? " 사진 없이 등록한 것이라 높이로 그린 그림입니다." : ""}`;
  if (document.activeElement !== $("#goal")) $("#goal").value = g ? degNum(g.goal).toFixed(1) : "";
  $("#half").hidden = !g || g.period === 360;
  if (g) $("#half").textContent = `이 부품은 ${g.period.toFixed(0)}° 돌아간 것을 구분하지 못해, 목표와 ${g.period.toFixed(0)}° 다르게 놓일 수도 있습니다.`;
  press($("#quick"), (b) => !!g && (b.id ? Math.abs(wrap(g.goal - g.dir)) < 0.05 : Math.abs(wrap(degNum(g.goal) - Number(b.dataset.deg))) < 0.05));
}

// ---------- 설정: 카메라 보며 위치 정하기 (teach_live.py). 로봇은 움직이지 않는다 ----------

let live = false, liveNow = {}, corners = null; // corners: 모서리를 누르는 중이면 지금까지 누른 픽셀
const liveSay = (text) => { $("#live-say").textContent = text; };

// 작업대 위 사진 좌표를 카메라 화면에 그린다. 십자는 손끝이 내려갈 자리다
function liveDraw() {
  if (liveNow.jpg) $("#live-photo").setAttribute("href", `data:image/jpeg;base64,${liveNow.jpg}`);
  let out = "";
  if (liveNow.h) {
    const at = (x, y) => {
      const [a, b, c] = liveNow.h.map((r) => r[0] * x + r[1] * y + r[2]);
      return c > 0 ? [a / c, b / c].map((v) => v.toFixed(1)) : [-999, -999];
    };
    const shape = (points, color) => `<polygon points="${points.map(([x, y]) => at(x, y).join(",")).join(" ")}" fill="none" stroke="${color}" stroke-width="5" stroke-dasharray="14 9"/>`;
    const box = (name, x, y, color) => { const [u, v] = at(x + 32, y); return `${shape([[1, 1], [1, -1], [-1, -1], [-1, 1]].map(([i, j]) => [x + i * 46, y + j * 46]), color)}<text x="${u}" y="${v}">${name}</text>`; };
    const p = data.place, t = data.tray, mid = (a, b) => [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
    if (!corners) out += shape(t, "#ffe600") + shape([mid(t[0], t[1]), mid(t[2], t[3])], "#ffe600") + shape([mid(t[1], t[2]), mid(t[3], t[0])], "#ffe600");
    out += box("놓을 자리", p.x, p.y, "#3fd6a4") + (p.other ? box("보관할 곳", p.other_x, p.other_y, "#c8a2ff") : "");
    const [u, v] = at(liveNow.x, liveNow.y);
    if (!corners) out += ["#000", "#ff3b30"].map((c, i) => `<path d="M${u - 45} ${v}h90M${u} ${v - 45}v90" stroke="${c}" stroke-width="${i ? 5 : 11}"/><circle cx="${u}" cy="${v}" r="24" fill="none" stroke="${c}" stroke-width="${i ? 5 : 11}"/>`).join("");
  }
  for (const [i, [u, v]] of (corners ?? []).entries()) out += `<circle cx="${u}" cy="${v}" r="14" fill="#ffe600" stroke="#000" stroke-width="4"/><text x="${u}" y="${v - 24}">${i + 1}</text>`;
  $("#live-marks").innerHTML = out;
}
$("#live-on").addEventListener("click", async () => {
  if (live || busy) return;
  const got = await api("/api/teach/open", {});
  if (!got.ok) return notice("fail", "카메라를 켜지 못했습니다", got.reason);
  live = true;
  liveNow = {};
  liveSay("");
  $("#live-off").hidden = true;
  $("#live-end").hidden = false;
  refresh();
  let told = "";
  while (live) {
    const now = await api("/api/teach");
    if (!live) break;
    if (now.ok && !now.open) await api("/api/teach/open", {}); // 오래 숨어 있던 탭이면 서버가 카메라를 놓았다
    liveNow = now;
    $("#live-at").textContent = now.x === undefined ? "" : `손끝 X ${now.x}, Y ${now.y} mm, 작업대 위 ${now.up} mm`;
    liveDraw();
    const error = now.ok ? now.error : now.reason;
    if (error !== told && !corners) liveSay(told = error);
    await new Promise((done) => setTimeout(done, 150));
  }
});
async function liveEnd() {
  live = false;
  corners = null;
  $("#live-view").classList.remove("mark");
  $("#live-off").hidden = false;
  $("#live-end").hidden = true;
  $("#live-at").textContent = "";
  $("#live-marks").replaceChildren();
  $("#live-photo").removeAttribute("href");
  $("#corner").textContent = "모서리 누르기";
  liveSay("");
  refresh();
  await api("/api/teach/close", {});
}
$("#live-end").addEventListener("click", liveEnd);
for (const b of document.querySelectorAll("[data-teach]")) b.addEventListener("click", () => guarded(async () => {
  const which = b.dataset.teach, name = { pick: "잡을 자세", put: "놓을 자리", other: "보관할 곳" }[which];
  if (!confirm(`지금 로봇 자세를 「${name}」로 저장할까요? 전에 저장한 것은 바뀝니다.`)) return;
  liveSay("저장하는 중입니다. 로봇을 움직이지 마세요.");
  const got = await api("/api/teach/save", { which });
  liveSay("");
  if (!got.ok) return notice("warn", `「${name}」를 저장하지 않았습니다`, got.reason);
  show(got, true);
  notice("ok", `「${name}」를 저장했습니다`, `X ${got.x}, Y ${got.y} mm, 작업대 위 ${got.up} mm.${got.lean > 0.3 ? ` 그리퍼가 ${got.lean}° 기울어 있어 수직으로 세운 자세로 저장했습니다.` : ""}${which === "pick" ? " 「촬영 대기 자세로 보내기」로 보낸 뒤 카메라를 켜서 네 칸이 다 보이는지 확인하고, 노란 선이 트레이와 다르면 모서리를 다시 누르세요." : ""}`);
}));
$("#corner").addEventListener("click", () => {
  corners = corners ? null : [];
  $("#live-view").classList.toggle("mark", !!corners);
  $("#corner").textContent = corners ? "그만하기" : "모서리 누르기";
  liveSay(corners ? "화면에서 트레이 바깥 모서리 네 곳을 차례로 누르세요. 로봇은 움직이지 마세요." : "");
});
$("#live-view").addEventListener("click", (e) => {
  if (!corners || corners.length > 3 || busy) return;
  const at = new DOMPoint(e.clientX, e.clientY).matrixTransform($("#live-view").getScreenCTM().inverse());
  corners.push([Math.round(at.x), Math.round(at.y)]);
  liveDraw();
  if (corners.length < 4) return liveSay(`${corners.length}곳 눌렀습니다. ${4 - corners.length}곳 남았습니다.`);
  guarded(async () => {
    const got = await api("/api/teach/corners", { uv: corners });
    $("#corner").click();
    if (!got.ok) return notice("warn", "트레이 자리를 저장하지 않았습니다", got.reason);
    show(got);
    notice("ok", "트레이 자리를 저장했습니다", `네 변은 ${got.sides.join(", ")} mm입니다. 노란 선이 트레이와 맞는지 보세요.`);
  });
});

// 위에서 본 그림. 화면 위쪽이 X+, 왼쪽이 Y+다. 작업 영역은 세 자리를 모두 감싸는 직사각형으로 저절로 정해진다
function drawMap() {
  const p = placeBody(), spots = [["놓을 자리", p.x, p.y, "#3fd6a4"], ...(p.other ? [["보관", p.other_x, p.other_y, "#c8a2ff"]] : [])];
  const [wx, wy] = [0, 1].map((n) => [Math.min(...data.tray.map((q) => q[n]), ...spots.map((q) => q[n + 1] - 50)), Math.max(...data.tray.map((q) => q[n]), ...spots.map((q) => q[n + 1] + 50))]);
  const x0 = Math.min(-90, wx[0] - 15), y0 = Math.min(-90, wy[0] - 15), x1 = Math.max(90, wx[1] + 15), y1 = Math.max(90, wy[1] + 15), [a, b, c, d] = data.tray.map(([x, y]) => `${-y} ${-x}`), mid = (i, j) => `${-(data.tray[i][1] + data.tray[j][1]) / 2} ${-(data.tray[i][0] + data.tray[j][0]) / 2}`;
  $("#map").setAttribute("viewBox", `${-y1} ${-x1} ${y1 - y0} ${x1 - x0}`);
  $("#map").innerHTML = `<circle r="75" fill="#5b6975"/><text>로봇</text><rect x="${-wy[1]}" y="${-wx[1]}" width="${wy[1] - wy[0]}" height="${wx[1] - wx[0]}" fill="none" stroke="#fff" stroke-width="3" stroke-dasharray="9 6"/><path d="M${a}L${b}L${c}L${d}ZM${mid(0, 1)}L${mid(2, 3)}M${mid(1, 2)}L${mid(3, 0)}" fill="#ffe600" fill-opacity="0.15" stroke="#ffe600" stroke-width="3"/>`
    + spots.map(([name, x, y, color]) => `<g transform="translate(${-y} ${-x})"><rect x="-46" y="-46" width="92" height="92" rx="8" fill="${color}" fill-opacity="0.3" stroke="${color}" stroke-width="3"/><text>${name}</text></g>`).join("");
  $("#area").textContent = `흰 점선이 작업 영역입니다. X ${wx.map(Math.round).join("~")}, Y ${wy.map(Math.round).join("~")} mm. 세 자리에 맞춰 저절로 정해집니다.`;
}

function drawTaught() {
  for (const el of document.querySelectorAll("[data-pose]")) {
    const tray = el.dataset.pose === "트레이", t = data.taught[tray ? "잡을 자세" : el.dataset.pose];
    el.querySelector("small").textContent = !t || (tray && !t.tray) ? "아직 정하지 않음" : tray ? "정해져 있음" : `X ${t.xy[0]}, Y ${t.xy[1]} mm${el.dataset.pose === "놓을 자세" ? "" : `, 작업대 위 ${t.up} mm`} (${t.time.slice(5, 16).replace("T", " ").replace("-", "/")})`;
  }
}

// ---------- 모두 다시 그리기 ----------

function show(next, refill) {
  data = next;
  $("#fake-row").hidden = data.real;
  $("#files").hidden = $("#save-todo").hidden = !data.real;
  if (!$("#fake").options.length) $("#fake").replaceChildren(...data.fakes.map((n) => new Option(n)));
  fillPlace(refill);
  if ($("#speed").max !== String(data.speed_range[1]) || !$("#speed").dataset.ready) {
    [$("#speed").min, $("#speed").max] = data.speed_range;
    $("#speed").dataset.ready = "1";
    loadSpeed();
  }
  $("#speed-hint").textContent = `로봇 속도는 ${data.speed_range.join("~")} mm/s까지 넣을 수 있습니다.`;
  $("#full").hidden = !data.used.length || !!data.running || page !== "work";
  $("#slots").textContent = "놓을 자리에 부품이 있습니다";
  if (data.photo) $("#photo").src = stamp("/api/image/tray");
  if (data.after) $("#after").src = stamp("/api/image/tray_after");
  drawWork();
  setScreen(screen);
  if (page === "setup") {
    drawGoal();
    drawTaught();
    edited();
  }
  refresh();
}
for (const id of ["#name", "#estop", "#clear-ok", "#home-ok"]) $(id).addEventListener("input", refresh);
window.addEventListener("pagehide", () => live && navigator.sendBeacon("/api/teach/close", new Blob(["{}"], { type: "application/json" })));
api("/api/tray").then((got) => {
  if (!got.ok) return notice("fail", "앱에 연결하지 못했습니다", got.reason);
  if (!got.cells) return notice("fail", "앱을 다시 켜야 합니다", "화면은 새것인데 서버가 예전 것입니다. 앱을 켠 터미널에서 Ctrl+C로 끄고 python rotation_check_app.py real로 다시 켠 뒤 새로고침하세요.");
  shotAt = Date.now();
  show(got);
  loadHistory();
  if (got.photo) drawCloud();
});
