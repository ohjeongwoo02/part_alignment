// 커플링 각도 비교 화면. 서버는 rotation_check_app.py의 /api/compare(compare_run.py).
const $ = (selector) => document.querySelector(selector);

async function api(path, body) {
  const options = body === undefined ? {} : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
  try {
    return await (await fetch(path, options)).json();
  } catch {
    return { ok: false, reason: "앱 서버의 답을 받지 못했습니다. python rotation_check_app.py가 켜져 있는지 확인하세요." };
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

const sign = (v) => `${v >= 0 ? "+" : "−"}${Math.abs(v).toFixed(1)}°`;
const turn = (v) => (Math.abs(v) < 0.05 ? "0.0°" : `${v > 0 ? "반시계" : "시계"} ${Math.abs(v).toFixed(1)}°`);
const time = (ms) => (ms < 10 ? `${ms.toFixed(2)} ms` : `${ms.toFixed(0)} ms`);

const fill = (box, rows, mine = () => false) => box.replaceChildren(...rows.map((row, n) => {
  const tr = document.createElement("tr");
  if (mine(n)) tr.className = "mine";
  tr.append(...row.map((text, i) => {
    const td = document.createElement("td");
    td.textContent = text;
    td.className = i ? "num" : "";
    return td;
  }));
  return tr;
}));

function showMany(data) {
  const shots = data.shots ?? [], known = shots.filter((s) => s.true !== null).length, off = (v) => (v === null ? "—" : `${v.toFixed(2)}°`);
  $("#many").hidden = !shots.length;
  if (!shots.length) return;
  $("#many-note").textContent = `지금 기준으로 ${shots.length}번 찍었습니다. ${known < shots.length ? `오차는 각도기 값을 넣은 ${known}번으로 냅니다.` : ""}`;
  fill($("#stats"), data.stats.map((s) => [s.name, off(s.mean), off(s.max), `${s.miss}/${s.n}`, time(s.ms)]), (n) => data.stats[n].name === data.mine);
  const err = (s, name) => { const r = s.rows.find((q) => q.name === name); return !r || r.now === null ? "못 잼" : r.err === null ? "—" : `${r.err >= 0 ? "+" : "−"}${Math.abs(r.err).toFixed(2)}°`; };
  fill($("#spots"), shots.map((s, i) => [i + 1, `${s.x.toFixed(0)} mm`, `${s.y.toFixed(0)} mm`, s.true === null ? "—" : `${s.true.toFixed(1)}°`, err(s, data.mine), err(s, "원둘레 높이 비교")]));
}

function show(data) {
  showMany(data);
  $("#mode").textContent = data.real ? "실제 장비" : "연습 모드";
  $("#true-row").hidden = !data.real; // 연습은 실제 각도를 서버가 안다
  $("#ref").textContent = data.ref ? `${data.ref.at}에 찍은 기준을 씁니다. 사진에서 잰 홈 방향 ${data.ref.now.toFixed(1)}°` : "아직 찍지 않았습니다.";
  $("#shoot").disabled = !data.ref;
  const last = data.last;
  $("#result").hidden = $("#photo-box").hidden = !last;
  if (!last) return;
  $("#summary").textContent = `목표 ${data.target.toFixed(0)}° | ${last.true === null ? "각도기 값 없음" : `${data.real ? "각도기로 읽은" : "실제"} 각도 ${last.true.toFixed(1)}°`} | 촬영 ${last.shot_s.toFixed(2)}초, 부품 찾기 ${last.find_s.toFixed(2)}초`;
  $("#rows").replaceChildren(...last.rows.map((r) => {
    const tr = document.createElement("tr"), all = last.shot_s + last.find_s + r.ms / 1000;
    if (r.name === data.mine) tr.className = "mine";
    const cells = r.now === null ? [r.name, "못 잼", "—", time(r.ms), "—", r.why] : [r.name, `${r.now.toFixed(1)}°`, turn(r.turn), time(r.ms), `${all.toFixed(2)}초`, r.err === null ? "—" : sign(r.err)];
    tr.append(...cells.map((text, i) => {
      const td = document.createElement("td");
      td.textContent = text;
      td.className = i === 0 ? "" : i === 2 ? "num turn" : "num";
      return td;
    }));
    return tr;
  }));
  $("#photo").src = `/api/image/compare_now?t=${encodeURIComponent(last.at)}`;
}

async function run(path, body, doing, done) {
  document.querySelectorAll("button").forEach((b) => { b.disabled = true; });
  notice("info", doing);
  const got = await api(path, body), now = got.ok ? got : await api("/api/compare");
  document.querySelectorAll("button").forEach((b) => { b.disabled = false; });
  if (now.ok) show(now);
  notice(got.ok ? "ok" : "fail", got.ok ? done : "재지 못했습니다", got.ok ? "" : got.reason);
}

$("#shoot-ref").addEventListener("click", () => run("/api/compare/ref", {}, "기준을 찍는 중입니다", "기준을 정했습니다. 커플링을 돌려 놓고 「찍고 모두 비교」를 누르세요"));
$("#shoot").addEventListener("click", () => {
  const text = $("#true").value.trim(), value = text === "" ? null : Number(text);
  if (Number.isNaN(value)) return notice("fail", "각도기로 읽은 각도는 숫자로 넣으세요");
  run("/api/compare/shoot", { true: value }, "찍고 재는 중입니다", "모든 방법으로 쟀습니다");
});

const first = await api("/api/compare");
if (first.ok) show(first);
if (!first.ok || first.note) notice("fail", "확인하세요", first.reason ?? first.note);
