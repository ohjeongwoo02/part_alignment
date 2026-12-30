// 여러 부품 정렬 화면. 서버는 rotation_check_app.py의 /api/tray(tray_run.py). 누른 자리는 사진 픽셀(u, v)로 보낸다.
import * as THREE from "three";
import { OrbitControls } from "./vendor/OrbitControls.js";

const $ = (selector) => document.querySelector(selector);
let data = null, busy = false, shotAt = 0; // shotAt: 사진이 바뀔 때만 배경 그림을 다시 읽는다
let step = 1, screen = "map", registering = false, fresh = false; // 펼친 단계, 왼쪽 화면, 새 부품 등록 중인지, 등록한 뒤에 찍은 사진인지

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

// ---------- 화면 ----------

// 서버의 각도는 로봇 X+가 0°다. 보일 때만 각도기 용지처럼 사진 오른쪽을 0°로 바꾼다
const deg = (v) => (v === null || v === undefined ? "—" : `${((((v + data.show_deg + 180) % 360) + 360) % 360 - 180).toFixed(1)}°`);

const moved = (r) => !!(r.slot || r.other); // 놓을 칸이나 보관할 곳으로 옮긴 것
const checkText = ({ check: c, other }) => (!c ? "—" : other ? c.why || "처음 자리에서 옮겨졌음" : c.deg === null ? `확인 못 함. ${c.why}` : `${deg(c.deg)}, 각도 차이 ${c.off >= 0 ? "+" : ""}${c.off.toFixed(1)}°, 위치 차이 ${c.dist.toFixed(1)} mm${c.where ? ` (${c.where}에서 촬영)` : ""}`);

// ---------- 단계와 왼쪽 화면 ----------

const TEACH = { pick: "잡을 자리", put: "놓을 자리", other: "보관할 자리" }, teaching = () => $("#place [name=teach]:checked").value;
const CAPTION = {
  map: () => ($("#setup").open ? `그림을 누른 곳이 ${TEACH[teaching()]}가 됩니다. 바꾼 뒤 「설정 저장」을 누르세요.` : `네모 칸이 로봇이 부품을 놓을 자리입니다.${data.reg ? " 화살표가 놓일 방향입니다." : ""} 노란 직사각형 안에 부품을 두세요.`),
  photo: () => (registering ? "방향을 알려 주는 면의 가운데를 누르세요." : "노란 직사각형 안의 부품만 잽니다. 화살표와 숫자가 잰 방향입니다. 번호가 빨간색이면 각도를 못 잰 부품입니다."),
  cloud: () => `끌면 돌아가고 휠로 확대합니다.${registering ? " 여기서도 면을 누를 수 있습니다." : ""}`,
  after: () => "놓은 뒤 다시 찍은 사진입니다. 노란 화살표가 놓인 방향입니다.",
};

function setScreen(name) {
  const has = { map: true, photo: data.photo, cloud: data.photo, after: data.after };
  screen = has[name] ? name : "map";
  for (const b of $("#tabs").children) {
    b.disabled = !has[b.dataset.view];
    b.setAttribute("aria-pressed", b.dataset.view === screen);
  }
  for (const id of Object.keys(has)) $(`#${id}`).toggleAttribute("hidden", id !== screen);
  $("#screen").className = `screen${registering ? " pick" : ""}${$("#setup").open ? " edit" : ""}`;
  $("#cap").textContent = CAPTION[screen]();
}

function go(n) {
  step = n;
  for (const el of document.querySelectorAll(".step")) {
    const k = Number(el.dataset.step), done = { 1: !!data.reg, 2: fresh && data.results.length > 0, 3: fresh && data.results.some(moved), 4: false }[k];
    el.classList.toggle("open", k === n);
    el.classList.toggle("done", done);
    el.querySelector(".step-head").setAttribute("aria-expanded", k === n);
    el.querySelector(".step-body").hidden = k !== n;
  }
  $("#full").hidden = !(data.used.length || data.other_used) || !!data.running || n === 1 || n === 4;
  setScreen(n === 1 ? (registering ? "photo" : "map") : n === 2 ? (fresh ? "photo" : "map") : n === 3 ? "map" : "after");
}

// 지금 할 단계
const current = () => (!data.reg || registering ? 1 : data.results.some(moved) ? 4 : fresh && data.results.length ? 3 : 2);

function register(on) {
  registering = on;
  $("#newpart").hidden = !on;
  $("#known .field").hidden = !data.real || !data.names.length; // 연습에서는 저장한 부품을 쓸 수 없다
  $("#new").hidden = on;
}

// 작업대에 붙인 각도기 용지와 같은 방향으로 그린다: 오른쪽이 0°, 반시계가 +
function dial(svg, arrows) {
  const at = (v, r) => [r * Math.cos((v * Math.PI) / 180), -r * Math.sin((v * Math.PI) / 180)].map((n) => n.toFixed(1)).join(" ");
  let out = '<circle r="100" fill="#fff" stroke="#8b99a3" stroke-width="2"/>';
  for (let v = 0; v < 360; v += 10) out += `<path d="M${at(v, 100)}L${at(v, v % 30 ? 93 : 86)}" stroke="#8b99a3" stroke-width="2"/>`;
  for (const [v, text] of [[0, "0°"], [90, "90°"], [180, "180°"], [270, "-90°"]]) out += `<text x="${at(v, 116).replace(" ", '" y="')}">${text}</text>`;
  for (const [base, color] of arrows) {
    const v = base + data.show_deg;
    out += `<path d="M0 0L${at(v, 78)}M${at(v - 11, 62)}L${at(v, 80)}L${at(v + 11, 62)}" stroke="${color}" stroke-width="7" stroke-linecap="round" stroke-linejoin="round" fill="none"/>`;
  }
  svg.innerHTML = `${out}<circle r="6" fill="var(--ink)"/>`;
}

const FROM = "#7a8791", TO = "#0f6c80", END = "#d08a00";
const facts = (list, rows) => list.replaceChildren(...rows.flatMap(([name, value, color]) => {
  const dt = document.createElement("dt"), dd = document.createElement("dd");
  dt.textContent = name;
  dd.textContent = value;
  if (color) dt.style.setProperty("--key", color);
  else dt.className = "no-key";
  return [dt, dd];
}));
const signed = (v) => `${v >= 0 ? "+" : ""}${v.toFixed(1)}°`;

function refresh() {
  for (const el of document.querySelectorAll("button:not([data-free]), input, select")) el.disabled = busy;
  if (busy || !data) return;
  $("#save").disabled = !data.reg || !$("#name").value.trim();
  $("#load").disabled = !data.names.length;
  const why = [
    [!data.reg, "1단계에서 부품을 정하세요."], [data.reg && !data.results.length, "2단계에서 사진을 찍으세요."], [data.results.some(moved), "이미 옮긴 사진입니다. 2단계에서 다시 찍으세요."],
    [data.used.length >= data.place.count, "놓을 칸이 찼습니다. 부품을 치우고 「칸을 비웠음」을 누르세요."], [unsaved(), "바꾼 설정을 저장하세요."], [!$("#estop").checked || !$("#clear-ok").checked, "위의 두 가지를 확인하고 체크하세요."],
  ].filter(([bad]) => bad).map(([, text]) => text);
  $("#why").textContent = why[0] ?? "";
  $("#run").disabled = why.length > 0;
  $("#home").disabled = !$("#home-ok").checked;
}

function show(next) {
  data = next;
  $("#mode").textContent = data.real ? "실제 장비. 로봇이 움직입니다" : "연습. 가상 부품입니다";
  $("#mode").classList.toggle("real", data.real);
  $("#fake-row").hidden = data.real;
  $("#files").hidden = $("#save-todo").hidden = !data.real;
  $("#cam-hint").hidden = !data.real;
  if (!$("#fake").options.length) $("#fake").replaceChildren(...data.fakes.map((n) => new Option(n)));
  $("#saved").replaceChildren(...data.names.map((n) => new Option(n, n, false, n === data.name)));
  if (!$("#place-main").children.length) {
    $("#count").value = data.place.count;
    $("#other").value = data.place.other;
    for (const [key, value] of Object.entries(data.place)) {
      if (key === "count" || key === "other") continue;
      const label = document.createElement("label"), input = document.createElement("input"), [low, high] = data.place_ranges[key];
      Object.assign(input, { type: "number", name: key, min: low, max: high, step: "any", value });
      label.append(`${data.place_labels[key]} (${{ preset: "번" }[key] || "mm"})`, input);
      $(["x", "y", "step", "dz"].includes(key) ? "#place-main" : key.startsWith("pick_") ? "#place-pick" : key.startsWith("other_") ? "#place-other" : "#place-grip").append(label);
    }
  }
  drawMap();
  $("#slots").textContent = `${[...data.used.map((n) => `${n + 1}번 칸`), ...(data.other_used ? ["보관할 곳"] : [])].join(", ")}에 부품이 놓인 것으로 기록되어 있습니다`;
  const g = data.reg;
  $("#reg").textContent = !g ? ""
    : `${data.name ? `「${data.name}」 ` : ""}${g.edge ? `길이 ${g.edge.toFixed(0)} mm인 옆선. 이 선과 직각인 바깥쪽 방향으로 잽니다. ` : g.tilt ? `${g.tilt.toFixed(0)}° 기울어진 면, 넓이 ${g.area.toFixed(0)} mm². 이 면의 수직 벡터(법선) 방향으로 잽니다. ` : `높이 ${g.face_z.toFixed(1)} mm인 면, 넓이 ${g.area.toFixed(0)} mm², 주변과 높이 차이 ${g.gap.toFixed(1)} mm. `}${g.period === 360 ? "한 바퀴 전체에서 방향을 구분합니다." : `${g.period.toFixed(0)}° 돌아간 것은 구분하지 못합니다.`}`;
  $("#reg-box").hidden = !g;
  if (g) {
    $("#reg-photo").src = `data:image/jpeg;base64,${g.photo}`;
    $("#reg-note").textContent = g.photo_old ? "사진 없이 등록한 것이라 저장된 높이로 그린 그림입니다. 밝을수록 높습니다. 다시 등록하면 사진이 나옵니다." : "등록할 때 찍은 사진입니다. 노란 곳이 고른 면이나 선, 화살표가 놓을 방향입니다.";
  }
  if (data.photo) $("#photo").src = `/api/image/tray?t=${Date.now()}`;
  // 이미 놓은 칸에 있는 부품이면 놓을 각도와의 차이를 보여 준다
  const placed = (r) => {
    const p = data.place, n = data.used.find((k) => Math.hypot(r.x_mm - p.x - Math.floor(k / 3) * p.step, r.y_mm - p.y - (k % 3) * p.step) < 30);
    if (n === undefined || r.deg === null) return "";
    const turn = data.reg.period, off = (((r.deg - data.reg.dir + turn / 2) % turn) + turn) % turn - turn / 2;
    return `${n + 1}번 칸에 놓인 부품. 놓을 각도와 ${off >= 0 ? "+" : ""}${off.toFixed(1)}° 차이`;
  };
  const list = data.results, good = list.filter((r) => r.deg !== null), fake = list.some((r) => "true" in r);
  $("#out").hidden = !list.length;
  $("#sum").textContent = `${list.length}개 중 ${good.length}개를 쟀습니다`;
  const cells = (tag, values, kind = () => "") => values.map((v, i) => {
    const el = document.createElement(tag);
    el.textContent = v;
    el.className = kind(i);
    return el;
  });
  $("#head").replaceChildren(...cells("th", ["번호", "특이점 각도", ...(fake ? ["실제", "오차"] : []), "X", "Y", "일치 점수", "찍은 자리", "놓은 뒤 확인", "결과"]));
  $("#rows").replaceChildren(...list.map((r, i) => {
    const tr = document.createElement("tr"), row = [i + 1, deg(r.deg), ...(fake ? [deg(r.true), r.err == null ? "—" : `${r.err.toFixed(2)}°`] : []), `${r.x_mm.toFixed(1)} mm`, `${r.y_mm.toFixed(1)} mm`, r.score === null ? "—" : r.score.toFixed(2), r.over ? "수직 위" : "촬영 대기 자세", checkText(r), r.slot ? `${r.slot}번 칸에 놓음` : r.other ? "등록한 부품이 아니라서 보관할 곳에 놓음" : r.left ? `못 옮김. ${r.left}` : r.why ? `못 잼. ${r.why}` : placed(r) || "쟀음"];
    tr.append(...cells("td", row, (n) => (n < row.length - 2 ? "" : n === row.length - 1 && (r.why || r.left) && !moved(r) ? "why-cell bad" : "why-cell")));
    return tr;
  }));
  if (data.after) $("#after").src = `/api/image/tray_after?t=${shotAt}`;
  const sec = (v) => `${v.toFixed(v < 1 ? 2 : 1)}초`, sum = (run) => data.steps.filter((s) => s.run === run).reduce((all, s) => all + s.s, 0);
  $("#time-box").hidden = !data.steps.length;
  $("#times").replaceChildren(...[...data.steps.map((s) => [s.name, sec(s.s)]), ...(data.running ? [[data.running, "진행 중"]] : [])].map((row) => {
    const tr = document.createElement("tr");
    tr.append(...cells("td", row));
    return tr;
  }));
  $("#total").textContent = `합계 ${sec(sum(false) + sum(true))} (처음 촬영과 계산 ${sec(sum(false))}, 정렬 시작부터 확인까지 ${sec(sum(true))})`;

  // 단계 제목 옆의 요약과 3, 4단계의 각도기
  const first = list.find((r) => r.deg !== null && !r.slot), lost = list.filter((r) => r.deg === null && !moved(r)).length, done = list.filter((r) => r.slot), stored = list.filter((r) => r.other), seen = done.find((r) => r.check && r.check.deg !== null), off = done[0]?.check?.off;
  $("#note1").textContent = g ? data.name || (data.real ? "저장 안 한 부품" : $("#fake").value) : "";
  $("#note2").textContent = fresh && list.length ? `${list.length}개 중 ${good.length}개 쟀음` : "";
  $("#note3").textContent = fresh && done.length + stored.length ? [...(done.length ? [`${done.length}개 놓음`] : []), ...(stored.length ? [`${stored.length}개 보관`] : [])].join(", ") : "";
  $("#note4").textContent = fresh && seen ? `각도 차이 ${signed(off ?? seen.check.off)}` : "";
  if (g) {
    // 180° 돌려도 같은 모양이면 놓을 각도와 가까운 쪽으로 보인다. 그러지 않으면 맞게 놓고도 반대로 놓인 것처럼 보인다
    const turn = first && (((g.dir - first.deg + g.period / 2) % g.period) + g.period) % g.period - g.period / 2;
    dial($("#dial"), [...(first ? [[g.dir - turn, FROM]] : []), [g.dir, TO]]);
    facts($("#turn"), [...(first ? [[good.length > 1 ? `${list.indexOf(first) + 1}번 부품의 지금 각도` : "지금 각도", deg(g.dir - turn), FROM]] : []), ["놓을 각도", deg(g.dir), TO], ...(first ? [["차이", `${Math.abs(turn).toFixed(1)}°`]] : [])]);
    dial($("#dial-end"), [[g.dir, TO], ...(seen ? [[g.dir + seen.check.off, END]] : [])]);
    facts($("#end"), [["놓을 각도", deg(g.dir), TO], ["놓인 각도", seen ? deg(g.dir + seen.check.off) : "확인 못 함", END], ...(seen ? [["각도 차이", signed(seen.check.off)], ["위치 차이", `${seen.check.dist.toFixed(1)} mm`]] : [])]);
  }
  $("#lost").hidden = !lost;
  $("#lost").textContent = `각도를 못 잰 부품이 ${lost}개 있습니다. 로봇이 카메라를 그 위로 옮겨 다시 찍습니다.${data.place.other ? " 그래도 등록한 부품과 다르면 보관할 곳에 놓습니다." : ""}`;
  const known = { 5: "고정자용", 6: "올덤용", 7: "스텝모터용" }[data.place.preset];
  $("#grip").textContent = `그리퍼 설정은 파지 번호 ${data.place.preset}번${known ? `(${known})` : ""}, 손끝 높이는 ${data.place.tip ? `작업대 위 ${data.place.tip} mm` : "자동(몸통 높이의 절반)"}입니다. 부품과 다르면 아래 「자리 티칭과 집는 설정 바꾸기」에서 고치세요.`;
  $("#result").hidden = !(done.length + stored.length);
  $("#no-result").hidden = done.length + stored.length > 0;
  $("#dial-end").closest(".angle").hidden = !done.length;
  $("#keep").hidden = data.used.length >= data.place.count;
  $("#placed").hidden = !stored.length && done.length < 2 && done.every((r) => r.check && r.check.deg !== null);
  $("#placed").replaceChildren(...[...done, ...stored].map((r) => {
    const li = document.createElement("li");
    li.textContent = r.other ? `보관할 곳: 등록한 부품이 아님. ${checkText(r)}` : `${r.slot}번 칸: ${checkText(r)}`;
    li.className = r.check && (r.other ? !r.check.why : r.check.deg !== null) ? "" : "bad";
    return li;
  }));
  if (!data.reg && (!data.real || !data.names.length)) registering = true;
  register(registering);
  $("#skip").hidden = !(data.reg && registering);
  go(data.running ? 3 : current());
  refresh();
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

const pick = (u, v) => guarded(async () => {
  const got = await api("/api/tray/pick", { u, v, slope: $("#slope").checked, edge: $("#edge").checked });
  if (!got.ok) return notice("warn", "이 자리는 쓸 수 없습니다", got.reason);
  fresh = false; // 등록한 자세 그대로인 사진이라 돌릴 것이 없다. 부품을 돌려 놓고 다시 찍게 한다
  registering = data.real; // 실제 장비에서는 이름을 저장할 때까지 이 단계에 둔다
  show(got);
  notice("ok", got.reg.edge ? "선을 골랐습니다" : "면을 골랐습니다", data.real ? "등록 사진의 화살표가 맞으면 이름을 저장하세요. 틀리면 사진에서 다시 누르세요." : "이제 부품을 다른 각도로 놓고 찍습니다.");
});

for (const [mine, other] of [["#slope", "#edge"], ["#edge", "#slope"]]) $(mine).addEventListener("change", (e) => { if (e.target.checked) $(other).checked = false; }); // 둘 중 하나만

$("#photo").addEventListener("click", (e) => {
  if (!registering) return;
  // 사진은 비율을 지켜 가운데에 맞춰 그려지므로 둘레의 빈 곳을 뺀다
  const img = e.target, box = img.getBoundingClientRect(), scale = Math.min(box.width / img.naturalWidth, box.height / img.naturalHeight);
  const u = (e.clientX - box.left - (box.width - img.naturalWidth * scale) / 2) / scale, v = (e.clientY - box.top - (box.height - img.naturalHeight * scale) / 2) / scale;
  if (u >= 0 && v >= 0 && u < img.naturalWidth && v < img.naturalHeight) pick(u, v);
});
const shoot = () => guarded(async () => {
  notice("info", "찍는 중입니다", "작업대에 손을 넣지 마세요. 로봇은 움직이지 않습니다.");
  const got = await api("/api/tray/shoot", { fake: $("#fake").value });
  $("#recover").hidden = !got.need_home;
  if (!got.ok) {
    fresh = false;
    const now = await api("/api/tray");
    if (now.ok) show(now);
    return notice("fail", "재지 못했습니다", got.reason);
  }
  $("#notice").hidden = true;
  shotAt = Date.now();
  fresh = !registering;
  show(got);
  await drawCloud();
});
$("#shoot").addEventListener("click", shoot);
$("#shoot-reg").addEventListener("click", shoot);
for (const el of document.querySelectorAll(".step")) el.querySelector(".step-head").addEventListener("click", () => data && go(Number(el.dataset.step)));
$("#tabs").addEventListener("click", (e) => data && e.target.dataset.view && setScreen(e.target.dataset.view));
$("#setup").addEventListener("toggle", () => data && setScreen($("#setup").open ? "map" : screen));
$("#new").addEventListener("click", () => {
  register(true);
  go(1);
});
$("#skip").addEventListener("click", () => {
  registering = false;
  show(data);
});
$("#save").addEventListener("click", () => guarded(async () => {
  const name = $("#name").value.trim();
  let got = await api("/api/tray/save", { name });
  if (got.exists && confirm(`「${name}」이 이미 있습니다. 덮어쓸까요?`)) got = await api("/api/tray/save", { name, overwrite: true });
  if (got.ok) {
    registering = false;
    show(got);
  }
  notice(got.ok ? "ok" : "warn", got.ok ? "저장했습니다" : "저장하지 않았습니다", got.ok ? `다음부터 1단계에서 「${name}」을 고르면 됩니다. 이제 부품을 돌려 놓고 찍으세요.` : got.reason);
}));
$("#load").addEventListener("click", () => guarded(async () => {
  const got = await api("/api/tray/load", { name: $("#saved").value });
  if (!got.ok) return notice("warn", "불러오지 못했습니다", got.reason);
  $("#notice").hidden = true;
  registering = fresh = false;
  show(got);
}));
const placeBody = () => Object.fromEntries([...document.querySelectorAll("#place [name]:not([type=radio])")].map((el) => [el.name, el.value === "" ? null : Number(el.value)]));
const unsaved = () => Object.entries(placeBody()).some(([key, value]) => value !== data.place[key]);
const setPlace = (values) => {
  for (const [key, value] of Object.entries(values)) $(`#place [name=${key}]`).value = value;
  drawMap();
};

// 로봇 좌표를 사진과 같은 방향으로 그린다: 화면 위쪽이 X+, 왼쪽이 Y+
function drawMap() {
  const p = placeBody(), parts = data.results.filter((r) => !moved(r));
  $("#want").textContent = data.reg ? `놓을 각도: ${deg(data.reg.dir)} (등록할 때 특이점이 향한 각도)` : "놓을 각도: 특이점을 등록하면 정해집니다.";
  $("#place [name=step]").closest("label").hidden = p.count === 1;
  $("#unsaved").hidden = !unsaved();
  $("#half").hidden = !data.reg || data.reg.period === 360;
  if (data.reg) $("#half").textContent = `이 특이점은 ${data.reg.period.toFixed(0)}° 돌아간 것을 구분하지 못해서, 화살표와 ${data.reg.period.toFixed(0)}° 다르게 놓일 수도 있습니다.`;
  // 부품을 찾는 직사각형. 정해 두지 않았으면 서버가 놓을 칸과 보관할 곳을 빼고 정한다
  const pick = p.pick_size ? [p.pick_x, p.pick_y].map((at, n) => [Math.max(data.seen[n][0], at - p.pick_size / 2), Math.min(data.seen[n][1], at + p.pick_size / 2)]) : data.pick_area;
  // 작업 영역은 따로 정하지 않는다. 잡을 자리, 놓을 칸, 보관할 곳을 모두 감싸는 직사각형이다
  const spots = Array.from({ length: p.count }, (_, n) => [p.x + Math.floor(n / 3) * p.step, p.y + (n % 3) * p.step]);
  if (p.other) spots.push([p.other_x, p.other_y]);
  const [wx, wy] = [0, 1].map((n) => [Math.min(...pick[n], ...spots.map((q) => q[n] - 50)), Math.max(...pick[n], ...spots.map((q) => q[n] + 50))]);
  $("#area").textContent = `작업 영역: X ${wx.map(Math.round).join("~")}, Y ${wy.map(Math.round).join("~")} mm (세 자리에 맞춰 자동으로 정해집니다)`;
  // 사진에 나오는 곳을 기본으로 보여 주고, 작업 영역이 그 밖이면 거기까지 넓힌다
  const near = [Math.min(126, wx[0] - 8), Math.max(430, wx[1] + 8)], side = [Math.min(-290, wy[0] - 8), Math.max(90, wy[1] + 8)];
  $("#map").setAttribute("viewBox", `${-side[1]} ${-near[1]} ${side[1] - side[0]} ${near[1] - near[0]}`);
  let svg = near[0] < 60 && side[0] < 60 && side[1] > -60 ? '<circle r="75" fill="#8b99a3"/><text y="4">로봇</text>' : "";
  if (data.flat) {
    const [x0, x1, y0, y1] = data.flat;
    svg += `<image href="/api/image/tray_map?t=${shotAt}" x="${-y1}" y="${-x1}" width="${y1 - y0}" height="${x1 - x0}"/>`;
  }
  svg += `<rect x="${-wy[1]}" y="${-wx[1]}" width="${wy[1] - wy[0]}" height="${wx[1] - wx[0]}" fill="none" stroke="#fff" stroke-width="3" stroke-dasharray="9 6"/>`;
  svg += '<text class="on-dark" x="100" y="-138">아래쪽이 로봇입니다</text>';
  const [[px0, px1], [py0, py1]] = pick;
  svg += `<rect x="${-py1}" y="${-px1}" width="${Math.max(0, py1 - py0)}" height="${Math.max(0, px1 - px0)}" fill="#ffe600" fill-opacity="${data.flat ? 0 : 0.12}" stroke="#ffe600" stroke-width="3"/><text class="on-dark" x="${-(py0 + py1) / 2}" y="${-px0 + 16}">${p.pick_size ? "잡을 자리" : "부품 놓는 곳"}</text>`;
  if (p.other) {
    const bad = parts.some((r) => Math.hypot(r.x_mm - p.other_x, r.y_mm - p.other_y) < 100);
    svg += `<g transform="translate(${-p.other_y} ${-p.other_x})"><rect x="-46" y="-46" width="92" height="92" rx="8" fill="${data.other_used ? "#f3cf9a" : "#fff"}" fill-opacity="0.75" stroke="${bad ? "#a32020" : "#b86a00"}" stroke-width="3" stroke-dasharray="8 5"/><text>보관</text></g>`;
  }
  for (const r of parts) svg += `<circle cx="${-r.y_mm}" cy="${-r.x_mm}" r="23" fill="none" stroke="#ffe600" stroke-width="3"/>`;
  for (let n = 0; n < p.count; n++) {
    const x = p.x + Math.floor(n / 3) * p.step, y = p.y + (n % 3) * p.step;
    const near = parts.some((r) => Math.hypot(r.x_mm - x, r.y_mm - y) < 100), full = data.used.includes(n), color = near ? "#a32020" : "#0f6c80";
    svg += `<g transform="translate(${-y} ${-x})"><rect x="-46" y="-46" width="92" height="92" rx="8" fill="${full ? "#bfe3ea" : "#fff"}" fill-opacity="0.75" stroke="${color}" stroke-width="3"/>`
      + (data.reg ? `<g transform="rotate(${-data.reg.dir})" stroke="${color}" stroke-width="5" fill="none"><path d="M0 -17V-41M-8 -33L0 -41L8 -33"/></g>` : "") + `<text>${n + 1}</text></g>`;
  }
  $("#map").innerHTML = svg;
}
$("#place").addEventListener("input", () => {
  drawMap();
  refresh();
});
// 고른 자리에 X, Y를 넣는다. 꺼져 있던 자리는 함께 켠다
function teach(x, y, which = teaching()) {
  const now = placeBody();
  setPlace({ pick: { pick_x: x, pick_y: y, pick_size: now.pick_size || 120 }, put: { x, y }, other: { other_x: x, other_y: y, other: 1 } }[which]);
}

// ---------- 카메라 화면 보며 키보드로 옮기기 (teach_jog.py) ----------

let jogging = false, stepping = false, jogAt = null;
const jogSay = (text) => { $("#jog-say").textContent = text; };
const KEYS = { ArrowUp: { dx: 1 }, ArrowDown: { dx: -1 }, ArrowLeft: { dy: 1 }, ArrowRight: { dy: -1 }, KeyW: { dz: 1 }, KeyS: { dz: -1 } };

function jogMode(live) {
  jogging = live;
  $("#jog-start").hidden = live;
  $("#jog-live").hidden = !live;
  $("#jog-go").textContent = live ? "촬영 대기 자세로 보내고 끝내기" : "로봇 연결하고 시작";
  $("#jog-stay").textContent = live ? "이 자리에 두고 끝내기" : "취소";
  $("#jog-go").disabled = !live && !$("#jog-ok").checked;
}

// 작업대 위 사진 좌표를 카메라 화면에 그린다. 십자는 손끝이 내려갈 자리, 네모는 정해 둔 자리다
function jogDraw(got) {
  if (got.jpg) $("#jog-photo").setAttribute("href", `data:image/jpeg;base64,${got.jpg}`);
  if (!got.h) return $("#jog-marks").replaceChildren();
  const at = (x, y) => {
    const [a, b, c] = got.h.map((r) => r[0] * x + r[1] * y + r[2]);
    return c > 0 ? [a / c, b / c].map((v) => v.toFixed(1)) : [-999, -999];
  };
  const p = placeBody(), box = (name, x, y, half, color) => {
    const [u, v] = at(x + half * 0.7, y); // 가운데는 십자가 가린다
    return `<polygon points="${[[1, 1], [1, -1], [-1, -1], [-1, 1]].map(([i, j]) => at(x + i * half, y + j * half).join(",")).join(" ")}" fill="none" stroke="${color}" stroke-width="5" stroke-dasharray="14 9"/><text x="${u}" y="${v}">${name}</text>`;
  };
  let out = box("놓을 자리", p.x, p.y, 46, "#35c4e0");
  if (p.pick_size) out += box("잡을 자리", p.pick_x, p.pick_y, p.pick_size / 2, "#ffe600");
  if (p.other) out += box("보관할 곳", p.other_x, p.other_y, 46, "#ffa033");
  const [u, v] = at(got.x, got.y);
  out += ["#000", "#ff3b30"].map((c, i) => `<path d="M${u - 45} ${v}h90M${u} ${v - 45}v90" stroke="${c}" stroke-width="${i ? 5 : 11}"/><circle cx="${u}" cy="${v}" r="24" fill="none" stroke="${c}" stroke-width="${i ? 5 : 11}"/>`).join("");
  $("#jog-marks").innerHTML = out;
}

async function jogWatch() {
  let told = "";
  while (jogging) {
    const got = await api("/api/teach");
    if (!jogging) break;
    if (!got.ok || !got.open) {
      jogAt = null;
      jogMode(false);
      jogSay(got.reason || "티칭이 끝났습니다. 로봇은 그 자리에 서 있습니다. 다시 시작하거나 창을 닫으세요.");
      break;
    }
    if (got.x !== undefined) {
      jogAt = got;
      $("#jog-at").textContent = `X ${got.x}, Y ${got.y} mm, 작업대 위 ${got.up} mm`;
      jogDraw(got);
    }
    if (got.error !== told) jogSay(told = got.error);
    await new Promise((done) => setTimeout(done, 150));
  }
}

$("#jog-open").addEventListener("click", () => {
  $("#jog-ok").checked = false;
  jogSay("");
  jogMode(false);
  $("#jog").showModal();
});
$("#jog-ok").addEventListener("change", () => jogMode(false));
async function jogEnd(home) {
  if (stepping) return;
  if (jogging) {
    stepping = true;
    jogging = false;
    $("#jog-go").disabled = $("#jog-stay").disabled = true;
    jogSay(home ? "촬영 대기 자세로 가는 중입니다." : "끝내는 중입니다.");
    const got = await api("/api/teach/close", { home });
    stepping = $("#jog-stay").disabled = false;
    $("#recover").hidden = home && got.ok;
    if (!got.ok) notice("fail", "끝내는 중 문제가 있었습니다", got.reason);
    else notice("info", unsaved() ? "정한 자리를 아직 저장하지 않았습니다" : "자리 정하기를 끝냈습니다", unsaved() ? "그림을 확인하고 「설정 저장」을 누르세요." : "");
  }
  jogMode(false);
  $("#jog").close();
  refresh();
}
$("#jog-stay").addEventListener("click", () => jogEnd(false));
$("#jog").addEventListener("cancel", (e) => {
  e.preventDefault(); // Esc로 닫아도 카메라와 로봇을 놓는다
  jogEnd(false);
});
$("#jog-go").addEventListener("click", async () => {
  if (jogging) return jogEnd(true);
  if (stepping) return;
  stepping = true;
  $("#jog-go").disabled = $("#jog-stay").disabled = true;
  jogSay("로봇에 연결하고 손끝을 내리는 중입니다. 1분까지 걸릴 수 있습니다.");
  const got = await api("/api/teach/open", { confirm: true, estop_ok: $("#jog-ok").checked });
  stepping = $("#jog-stay").disabled = false;
  jogMode(got.ok);
  jogSay(got.ok ? "" : got.reason);
  document.activeElement?.blur();
  if (got.ok) jogWatch();
});
for (const b of document.querySelectorAll("[data-teach]")) b.addEventListener("click", () => {
  b.blur();
  if (!jogAt) return;
  teach(jogAt.x, jogAt.y, b.dataset.teach);
  refresh();
  jogSay(`${TEACH[b.dataset.teach]}를 X ${jogAt.x}, Y ${jogAt.y} mm로 정했습니다. 끝낸 뒤 「설정 저장」을 눌러야 남습니다.`);
});
// 누르고 있어도 한 걸음이 끝나야 다음 걸음을 보낸다. 밀린 키를 모아 두지 않으므로 손을 떼면 그 걸음에서 멈춘다
document.addEventListener("keydown", async (e) => {
  const way = jogging && KEYS[e.code];
  if (!way || e.ctrlKey || e.altKey || e.metaKey) return;
  e.preventDefault();
  if (stepping) return;
  stepping = true;
  const got = await api("/api/teach/move", { ...way, step: Number($("#jog-step").value) });
  stepping = false;
  if (jogging) jogSay(got.ok ? "" : got.reason);
}, true);
$("#place").addEventListener("change", (e) => e.target.name === "teach" && setScreen("map"));
$("#map").addEventListener("click", (e) => {
  if (busy || !data || !$("#setup").open) return; // 설정을 열지 않았으면 잘못 눌러도 자리가 바뀌지 않는다
  const at = new DOMPoint(e.clientX, e.clientY).matrixTransform($("#map").getScreenCTM().inverse());
  if (!data.photo) return notice("info", "먼저 사진을 찍으세요", "사진을 보고 놓는 위치를 정합니다.");
  $("#notice").hidden = true;
  const { step, count } = placeBody(), half = teaching() === "put" && count > 1 ? step : 0; // 여섯 칸이면 누른 곳이 칸들의 가운데가 된다
  teach(Math.round(-at.y - half / 2), Math.round(-at.x - half));
  refresh();
});
$("#here").addEventListener("click", () => guarded(async () => {
  const got = await api("/api/tray/here", {});
  if (!got.ok) return notice("fail", "로봇 자리를 읽지 못했습니다", got.reason);
  teach(got.x, got.y);
  notice("info", `${TEACH[teaching()]}를 읽었습니다`, `X ${got.x}, Y ${got.y} mm${data.real ? "" : " (연습 로봇의 자리)"}. 그림을 확인하고 「설정 저장」을 누르세요.`);
}));
$("#save-place").addEventListener("click", () => guarded(async () => {
  const got = await api("/api/tray/place", placeBody());
  if (got.ok) {
    show(got);
    setScreen("map");
  }
  if (got.ok && got.far?.length) return notice("warn", "저장했지만 팔이 닿지 않을 수 있습니다", `${got.far.join(", ")}은 손목 각도에 따라 팔이 닿지 않습니다. 로봇에 더 가깝게 옮기는 것이 좋습니다.`);
  notice(got.ok ? "ok" : "warn", got.ok ? "설정을 저장했습니다" : "저장하지 않았습니다", got.reason || "앱을 껐다 켜도 이 자리를 씁니다. 잡을 자리를 바꿨으면 사진을 다시 찍으세요.");
}));
const clear = async () => {
  if (!confirm("놓는 칸과 보관할 곳의 부품을 실제로 모두 치웠습니까? 남아 있으면 그 위에 또 놓습니다.")) return false;
  const got = await api("/api/tray/clear", {});
  if (got.ok) show(got);
  else notice("fail", "칸을 비우지 못했습니다", got.reason);
  return got.ok;
};
$("#clear").addEventListener("click", () => guarded(clear));
const again = () => {
  fresh = false;
  $("#notice").hidden = true;
  show(data);
  go(2);
};
$("#next").addEventListener("click", () => guarded(async () => {
  if (await clear()) again();
}));
$("#keep").addEventListener("click", again);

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
$("#run").addEventListener("click", () => guarded(async () => {
  if (unsaved()) return notice("warn", "저장하지 않은 설정이 있습니다", "「설정 저장」을 먼저 누르세요.");
  const plan = await api("/api/tray/plan", {});
  if (!plan.ok) return notice("fail", "움직이지 않았습니다", plan.reason);
  if (!(await ask(plan))) return notice("info", "취소했습니다", "로봇은 움직이지 않았습니다.");
  if (!$("#estop").checked || !$("#clear-ok").checked) return notice("info", "멈췄습니다", "확인란이 풀려 있어 로봇을 움직이지 않았습니다.");
  $("#notice").hidden = true;
  $("#now").textContent = "";
  $("#moving").hidden = false;
  // 몇 분 걸리므로 진행 상황은 따로 읽는다. 답이 끊겨도 서버가 끝났다고 할 때까지 기다린다
  let got = null;
  api("/api/tray/run", { token: plan.token, confirm: true, estop_ok: true, clear_ok: true }).then((answer) => { got = answer; });
  for (let missed = 0, quiet = 0; ;) {
    await new Promise((done) => setTimeout(done, 1000));
    const now = await api("/api/tray");
    if (now.ok) {
      missed = 0;
      show(now);
      if (now.running) $("#now").textContent = `지금 하는 일: ${now.running}`;
      quiet = now.running ? 0 : quiet + 1;
      if (quiet && got) break;
      if (quiet > 5) break;
    } else if (++missed > 10) break;
  }
  $("#moving").hidden = true;
  for (const id of ["#estop", "#clear-ok"]) $(id).checked = false;
  got ??= { ok: false, reason: "서버의 답을 받지 못했습니다. 로봇이 멈췄는지 눈으로 보고, 아래 표를 확인하세요." };
  $("#recover").hidden = !got.need_home;
  shotAt = Date.now();
  if (!got.ok) fresh = false; // 멈춘 뒤에는 부품 자리가 달라졌을 수 있다. 다시 찍게 한다
  if (got.results) show(got);
  const put = data.results.filter((r) => r.slot).length, stored = data.results.filter((r) => r.other).length;
  const missed = data.results.some((r) => r.check?.why.startsWith("집지 못했습니다"));
  notice(!got.ok ? "fail" : missed || put < Math.min(data.results.length - stored, data.place.count) ? "warn" : "ok", got.ok ? missed ? "부품을 집지 못했습니다" : `${data.results.length}개 중 ${put}개를 돌려 놓았습니다${stored ? `. 등록한 부품이 아닌 ${stored}개는 보관할 곳에 놓았습니다` : ""}` : "동작이 멈췄습니다", got.reason || data.results.filter((r) => r.slot && r.check && (r.check.deg === null || data.place.count > 1)).map((r) => `${r.slot}번 칸: ${checkText(r)}`).join(" / "));
}));
$("#home").addEventListener("click", () => guarded(async () => {
  if (!confirm("로봇이 위로 곧게 올라간 뒤 촬영 대기 자세로 갑니다. 움직일까요?")) return;
  const got = await api("/api/home/go", { confirm: true, estop_ok: $("#home-ok").checked });
  $("#home-ok").checked = false;
  $("#recover").hidden = got.ok;
  notice(got.ok ? "ok" : "fail", got.ok ? "촬영 대기 자세에 도착했습니다" : "보내지 못했습니다", got.reason);
}));
for (const id of ["#name", "#estop", "#clear-ok", "#home-ok"]) $(id).addEventListener("input", refresh);
api("/api/tray").then((got) => {
  if (!got.ok) return notice("fail", "앱에 연결하지 못했습니다", got.reason);
  fresh = got.results.length > 0;
  shotAt = Date.now();
  show(got);
  if (got.photo) drawCloud();
});
