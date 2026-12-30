// 여러 부품 정렬 화면. 서버는 rotation_check_app.py의 /api/tray(tray_run.py). 누른 자리는 사진 픽셀(u, v)로 보낸다.
import * as THREE from "three";
import { OrbitControls } from "./vendor/OrbitControls.js";

const $ = (selector) => document.querySelector(selector);
let data = null, busy = false, shotAt = 0; // shotAt: 사진이 바뀔 때만 배경 그림을 다시 읽는다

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
  eye.position.set(mid.x - 260, mid.y, 330); // 사진과 같은 쪽(로봇)에서 내려다본다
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
  if (hit) pick(uv[2 * hit.index], uv[2 * hit.index + 1]);
});

// ---------- 화면 ----------

// 서버의 각도는 로봇 X+가 0°다. 보일 때만 각도기 용지처럼 사진 오른쪽을 0°로 바꾼다
const deg = (v) => (v === null || v === undefined ? "—" : `${((((v + data.show_deg + 180) % 360) + 360) % 360 - 180).toFixed(1)}°`);

const checkText = ({ check: c }) => (!c ? "—" : c.deg === null ? `확인 못 함. ${c.why}` : `${deg(c.deg)}, 각도 차이 ${c.off >= 0 ? "+" : ""}${c.off.toFixed(1)}°, 위치 차이 ${c.dist.toFixed(1)} mm${c.where ? ` (${c.where}에서 촬영)` : ""}`);

function refresh() {
  for (const el of document.querySelectorAll("button, input, select")) el.disabled = busy;
  if (busy || !data) return;
  $("#save").disabled = !data.reg || !$("#name").value.trim();
  $("#load").disabled = !data.names.length;
  $("#run").disabled = !data.results.length || data.results.some((r) => r.slot) || !$("#estop").checked || !$("#clear-ok").checked;
  $("#home").disabled = !$("#estop").checked;
  $("#save-place").disabled = $("#here").disabled = !data.photo;
}

function show(next) {
  data = next;
  $("#mode").textContent = data.real ? "실제 장비 모드 · 실제 로봇이 움직입니다" : "연습 모드 · 가상 부품입니다";
  $("#mode").classList.toggle("real", data.real);
  $("#fake-row").hidden = data.real;
  $("#files").hidden = !data.real;
  if (!$("#fake").options.length) $("#fake").replaceChildren(...data.fakes.map((n) => new Option(n)));
  $("#saved").replaceChildren(...data.names.map((n) => new Option(n, n, false, n === data.name)));
  if (!$("#place-main").children.length) {
    $("#count").value = data.place.count;
    for (const [key, value] of Object.entries(data.place)) {
      if (key === "count") continue;
      const label = document.createElement("label"), input = document.createElement("input"), [low, high] = data.place_ranges[key];
      Object.assign(input, { type: "number", name: key, min: low, max: high, step: "any", value });
      label.append(`${data.place_labels[key]} (${{ jaw: "°", preset: "번" }[key] || "mm"})`, input);
      $(["x", "y", "step"].includes(key) ? "#place-main" : "#place-grip").append(label);
    }
  }
  drawMap();
  $("#slots").textContent = data.used.length ? `부품이 놓인 칸: ${data.used.map((n) => n + 1).join(", ")}번` : "놓을 칸이 모두 비어 있습니다.";
  const g = data.reg;
  $("#reg").textContent = !g ? "아직 고르지 않았습니다. 사진을 찍고 아래 사진이나 3D 점에서 누르세요."
    : `${data.name ? `「${data.name}」 ` : ""}높이 ${g.face_z.toFixed(1)} mm인 면, 넓이 ${g.area.toFixed(0)} mm², 주변과 높이 차이 ${g.gap.toFixed(1)} mm. ${g.period === 360 ? "한 바퀴 전체에서 방향을 구분합니다." : `${g.period.toFixed(0)}° 돌아간 것은 구분하지 못합니다.`}`;
  $("#reg-box").hidden = !g;
  if (g) {
    $("#reg-photo").src = `data:image/jpeg;base64,${g.photo}`;
    $("#reg-note").textContent = g.photo_old ? "사진 없이 등록한 것이라 저장된 높이로 그린 그림입니다. 밝을수록 높습니다. 다시 등록하면 사진이 나옵니다." : "등록할 때 찍은 사진입니다. 노란 면이 고른 면, 화살표가 놓을 방향입니다.";
  }
  $("#views").hidden = !data.photo;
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
    const tr = document.createElement("tr"), row = [i + 1, deg(r.deg), ...(fake ? [deg(r.true), r.err == null ? "—" : `${r.err.toFixed(2)}°`] : []), `${r.x_mm.toFixed(1)} mm`, `${r.y_mm.toFixed(1)} mm`, r.score === null ? "—" : r.score.toFixed(2), r.over ? "수직 위" : "촬영 대기 자세", checkText(r), r.slot ? `${r.slot}번 칸에 놓음` : r.why ? `못 잼. ${r.why}` : r.left ? `못 옮김. ${r.left}` : placed(r) || "쟀음"];
    tr.append(...cells("td", row, (n) => (n === row.length - 1 && (r.why || r.left) && !r.slot ? "bad" : "")));
    return tr;
  }));
  $("#after-box").hidden = !data.after;
  if (data.after) $("#after").src = `/api/image/tray_after?t=${shotAt}`;
  const sec = (v) => `${v.toFixed(v < 1 ? 2 : 1)}초`, sum = (run) => data.steps.filter((s) => s.run === run).reduce((all, s) => all + s.s, 0);
  $("#time-box").hidden = !data.steps.length;
  $("#times").replaceChildren(...[...data.steps.map((s) => [s.name, sec(s.s)]), ...(data.running ? [[data.running, "진행 중"]] : [])].map((row) => {
    const tr = document.createElement("tr");
    tr.append(...cells("td", row));
    return tr;
  }));
  $("#total").textContent = `합계 ${sec(sum(false) + sum(true))} (처음 촬영과 계산 ${sec(sum(false))}, 정렬 시작부터 확인까지 ${sec(sum(true))})`;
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
  if (data.reg && !confirm("기준 특이점을 새로 고를까요? 놓을 각도가 지금 사진에서 고른 면의 각도로 바뀝니다.")) return;
  const got = await api("/api/tray/pick", { u, v });
  if (!got.ok) return notice("warn", "이 자리는 쓸 수 없습니다", got.reason);
  $("#notice").hidden = true;
  show(got);
});

$("#photo").addEventListener("click", (e) => {
  const box = e.target.getBoundingClientRect();
  pick(((e.clientX - box.left) / box.width) * e.target.naturalWidth, ((e.clientY - box.top) / box.height) * e.target.naturalHeight);
});
$("#shoot").addEventListener("click", () => guarded(async () => {
  notice("info", "찍는 중입니다", "작업대에 손을 넣지 마세요. 로봇은 움직이지 않습니다.");
  const got = await api("/api/tray/shoot", { fake: $("#fake").value });
  $("#home").hidden = !got.need_home;
  if (!got.ok) {
    show(await api("/api/tray"));
    return notice("fail", "재지 못했습니다", got.reason);
  }
  $("#notice").hidden = true;
  shotAt = Date.now();
  show(got);
  await drawCloud();
}));
$("#save").addEventListener("click", () => guarded(async () => {
  const name = $("#name").value.trim();
  let got = await api("/api/tray/save", { name });
  if (got.exists && confirm(`「${name}」이 이미 있습니다. 덮어쓸까요?`)) got = await api("/api/tray/save", { name, overwrite: true });
  if (got.ok) show(got);
  notice(got.ok ? "ok" : "warn", got.ok ? "저장했습니다" : "저장하지 않았습니다", got.ok ? `다음부터 「${name}」을 불러오면 바로 잽니다.` : got.reason);
}));
$("#load").addEventListener("click", () => guarded(async () => {
  const got = await api("/api/tray/load", { name: $("#saved").value });
  if (!got.ok) return notice("warn", "불러오지 못했습니다", got.reason);
  $("#notice").hidden = true;
  show(got);
}));
const placeBody = () => Object.fromEntries([...document.querySelectorAll("#place [name]")].map((el) => [el.name, el.value === "" ? null : Number(el.value)]));
const unsaved = () => Object.entries(placeBody()).some(([key, value]) => value !== data.place[key]);
const setPlace = (values) => {
  for (const [key, value] of Object.entries(values)) $(`#place [name=${key}]`).value = value;
  drawMap();
};

// 찍은 사진에서 깊이가 보이는 범위 안인지. 마지막 판단은 서버가 다시 한다
function inView(x, y) {
  const area = data.area ?? [];
  let inside = false;
  for (let i = 0, j = area.length - 1; i < area.length; j = i++) {
    const [ax, ay] = area[i], [bx, by] = area[j];
    if (ay > y !== by > y && x < ((bx - ax) * (y - ay)) / (by - ay) + ax) inside = !inside;
  }
  return inside;
}

// 로봇 좌표를 사진과 같은 방향으로 그린다: 화면 위쪽이 X+, 왼쪽이 Y+
function drawMap() {
  const p = placeBody(), parts = data.results.filter((r) => !r.slot);
  $("#want").textContent = data.reg ? `놓을 각도: ${deg(data.reg.dir)} (등록할 때 특이점이 향한 각도)` : "놓을 각도: 특이점을 등록하면 정해집니다.";
  $("#place [name=step]").closest("label").hidden = p.count === 1;
  $("#unsaved").hidden = !unsaved();
  $("#half").hidden = !data.reg || data.reg.period === 360;
  if (data.reg) $("#half").textContent = `이 특이점은 ${data.reg.period.toFixed(0)}° 돌아간 것을 구분하지 못해서, 화살표와 ${data.reg.period.toFixed(0)}° 다르게 놓일 수도 있습니다.`;
  let svg = `<polygon points="${(data.area ?? []).map(([x, y]) => `${-y},${-x}`).join(" ")}" fill="none" stroke="#fff" stroke-width="3" stroke-dasharray="9 6"/>`;
  if (data.flat) {
    const [x0, x1, y0, y1] = data.flat;
    svg = `<image href="/api/image/tray_map?t=${shotAt}" x="${-y1}" y="${-x1}" width="${y1 - y0}" height="${x1 - x0}"/>${svg}`;
  }
  svg += '<circle r="38" fill="#3c4a55"/><text y="0" style="fill:#fff">로봇</text>';
  for (const r of parts) svg += `<circle cx="${-r.y_mm}" cy="${-r.x_mm}" r="23" fill="none" stroke="#ffe600" stroke-width="3"/>`;
  for (let n = 0; n < p.count; n++) {
    const x = p.x + Math.floor(n / 3) * p.step, y = p.y + (n % 3) * p.step;
    const near = parts.some((r) => Math.hypot(r.x_mm - x, r.y_mm - y) < 100), full = data.used.includes(n), color = near || !inView(x, y) ? "#a32020" : "#0f6c80";
    svg += `<g transform="translate(${-y} ${-x})"><rect x="-46" y="-46" width="92" height="92" rx="8" fill="${full ? "#bfe3ea" : "#fff"}" fill-opacity="0.75" stroke="${color}" stroke-width="3"/>`
      + (data.reg ? `<g transform="rotate(${-data.reg.dir})" stroke="${color}" stroke-width="5" fill="none"><path d="M0 -17V-41M-8 -33L0 -41L8 -33"/></g>` : "") + `<text>${n + 1}</text></g>`;
  }
  $("#map").innerHTML = svg;
}
$("#place").addEventListener("input", drawMap);
$("#map").addEventListener("click", (e) => {
  if (busy || !data) return;
  const at = new DOMPoint(e.clientX, e.clientY).matrixTransform($("#map").getScreenCTM().inverse()), { step, count } = placeBody(), half = count > 1 ? step : 0;
  if (!data.photo) return notice("info", "먼저 사진을 찍으세요", "놓는 위치는 찍은 사진 안에서만 정할 수 있습니다.");
  if (!inView(-at.y, -at.x)) return notice("warn", "사진 범위 밖입니다", "그림의 흰 점선 안을 누르세요.");
  $("#notice").hidden = true;
  const fit = (key, v) => Math.min(data.place_ranges[key][1], Math.max(data.place_ranges[key][0], Math.round(v)));
  setPlace({ x: fit("x", -at.y - half / 2), y: fit("y", -at.x - half) });
});
$("#here").addEventListener("click", () => guarded(async () => {
  const got = await api("/api/tray/here", {});
  if (!got.ok) return notice("fail", "로봇 자리를 읽지 못했습니다", got.reason);
  setPlace({ x: got.x, y: got.y });
  notice("info", "1번 칸 자리를 읽었습니다", `X ${got.x}, Y ${got.y} mm${data.real ? "" : " (연습 로봇의 자리)"}. 그림을 확인하고 「설정 저장」을 누르세요.`);
}));
$("#save-place").addEventListener("click", () => guarded(async () => {
  const got = await api("/api/tray/place", placeBody());
  if (got.ok) show(got);
  if (got.ok && got.far?.length) return notice("warn", "저장했지만 팔이 닿지 않을 수 있습니다", `${got.far.join(", ")}번 칸은 손목 각도에 따라 팔이 닿지 않습니다. 로봇 쪽으로 옮기는 것이 좋습니다.`);
  notice(got.ok ? "ok" : "warn", got.ok ? "설정을 저장했습니다" : "저장하지 않았습니다", got.reason || "");
}));
$("#clear").addEventListener("click", () => guarded(async () => {
  if (confirm("놓는 위치의 부품을 실제로 모두 치웠습니까? 남아 있으면 그 위에 또 놓습니다.")) show(await api("/api/tray/clear", {}));
}));
$("#run").addEventListener("click", () => guarded(async () => {
  if (unsaved()) return notice("warn", "저장하지 않은 설정이 있습니다", "「설정 저장」을 먼저 누르세요.");
  const plan = await api("/api/tray/plan", {});
  if (!plan.ok) return notice("fail", "움직이지 않았습니다", plan.reason);
  if (!confirm(`확인을 누르면 로봇이 바로 움직입니다.\n\n${plan.lines.join("\n")}${plan.first.length ? `\n\n첫 부품 경로\n${plan.first.join("\n")}` : ""}`)) return notice("info", "취소했습니다", "로봇은 움직이지 않았습니다.");
  if (!$("#estop").checked || !$("#clear-ok").checked) return notice("info", "멈췄습니다", "확인란이 풀려 있어 로봇을 움직이지 않았습니다.");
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
      if (now.running) notice("info", "로봇이 움직입니다", now.running);
      quiet = now.running ? 0 : quiet + 1;
      if (quiet && got) break;
      if (quiet > 5) break;
    } else if (++missed > 10) break;
  }
  $("#moving").hidden = true;
  for (const id of ["#estop", "#clear-ok"]) $(id).checked = false;
  got ??= { ok: false, reason: "서버의 답을 받지 못했습니다. 로봇이 멈췄는지 눈으로 보고, 아래 표를 확인하세요." };
  $("#home").hidden = !got.need_home;
  shotAt = Date.now();
  if (got.results) show(got);
  const put = data.results.filter((r) => r.slot).length;
  const missed = data.results.some((r) => r.check?.why.startsWith("집지 못했습니다"));
  notice(!got.ok ? "fail" : missed || put < Math.min(data.results.length, data.place.count) ? "warn" : "ok", got.ok ? missed ? "부품을 집지 못했습니다" : `${data.results.length}개 중 ${put}개를 돌려 놓았습니다` : "동작이 멈췄습니다", got.reason || data.results.filter((r) => r.check).map((r) => `${r.slot}번 칸: ${checkText(r)}`).join(" / "));
}));
$("#home").addEventListener("click", () => guarded(async () => {
  if (!confirm("로봇이 위로 곧게 올라간 뒤 촬영 대기 자세로 갑니다. 움직일까요?")) return;
  const got = await api("/api/home/go", { confirm: true, estop_ok: $("#estop").checked });
  $("#home").hidden = got.ok;
  notice(got.ok ? "ok" : "fail", got.ok ? "촬영 대기 자세에 도착했습니다" : "보내지 못했습니다", got.reason);
}));
for (const id of ["#name", "#estop", "#clear-ok"]) $(id).addEventListener("input", refresh);
api("/api/tray").then((got) => {
  if (!got.ok) return notice("fail", "앱에 연결하지 못했습니다", got.reason);
  show(got);
  if (got.photo) drawCloud();
});
