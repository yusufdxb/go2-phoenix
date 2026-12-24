// Phoenix Playground client. It draws what the simulator sends and sends back what you press.
// No motion is computed here: every pose on screen comes from a MuJoCo step.
import * as THREE from "three";
import { OrbitControls } from "./vendor/OrbitControls.js";

const $ = (s) => document.querySelector(s);
const NAMES = { idle: "On the ground", stand_up: "Standing up", walk: "Walking", mark: "MARK", sit: "Sitting down", hold: "Fault hold", limp: "Limp" };
const STAGES = { check: "stance check", shift: "shifting weight", raise: "lifting the leg", hold: "holding on three legs", lower: "lowering the leg", recover: "recovering the stance", post: "standing", pre: "stance check", stopping: "coming to a stop", rise: "", settle: "settling", limp: "limp" };
let info, frame, held = new Set();

const post = async (msg) => {
  const r = await fetch("/api", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(msg) });
  const j = await r.json();
  if (j.error) notice(j.error);
  return j;
};

// ------------------------------------------------------------------ view
const canvas = $("#view");
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, preserveDrawingBuffer: new URLSearchParams(location.search).has("still") });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
const FLOOR = 0xf3f4f5;
const scene = new THREE.Scene();
scene.background = new THREE.Color(FLOOR);
scene.fog = new THREE.Fog(FLOOR, 5, 13);
const camera = new THREE.PerspectiveCamera(32, 1, 0.05, 60);
camera.up.set(0, 0, 1);
camera.position.set(1.45, -1.75, 0.85);
const orbit = new OrbitControls(camera, canvas);
orbit.target.set(0, 0, 0.2);
orbit.enableDamping = true;
orbit.maxPolarAngle = 1.52;
orbit.minDistance = 0.8;
orbit.maxDistance = 7;
orbit.enablePan = false;
scene.add(new THREE.HemisphereLight(0xffffff, 0xd5d8dc, 2.1));
const sun = new THREE.DirectionalLight(0xffffff, 2.6);
sun.castShadow = true;
sun.shadow.mapSize.set(2048, 2048);
Object.assign(sun.shadow.camera, { left: -1.2, right: 1.2, top: 1.2, bottom: -1.2, near: 0.5, far: 8 });
sun.shadow.radius = 5;
sun.shadow.bias = -0.0004;
scene.add(sun, sun.target);
const rim = new THREE.DirectionalLight(0xffffff, 1.2);
rim.position.set(-3, 2, 1.5);
scene.add(rim);

// Floor: plain, with a one metre grid so that distance can be read off it.
const plain = new THREE.Mesh(new THREE.PlaneGeometry(60, 60), new THREE.MeshBasicMaterial({ color: FLOOR, toneMapped: false }));
const shade = new THREE.Mesh(new THREE.PlaneGeometry(60, 60), new THREE.ShadowMaterial({ opacity: 0.2 }));
shade.receiveShadow = true;
shade.position.z = 0.002;
plain.position.z = -0.003;
const lines = (step, color) => { const g = new THREE.GridHelper(40, 40 / step, color, color); g.rotation.x = Math.PI / 2; g.material.toneMapped = false; return g; };
const fine = lines(0.25, 0xe8eaec), coarse = lines(1, 0xd2d5d9);
fine.position.z = -0.001;
const ground = new THREE.Group();
ground.add(plain, fine, coarse, shade);
scene.add(ground);
const arrow = (color, z) => {
  const g = new THREE.Group(), m = new THREE.MeshBasicMaterial({ color, toneMapped: false });
  const shaft = new THREE.Mesh(new THREE.PlaneGeometry(1, 0.022), m), head = new THREE.Mesh(new THREE.CircleGeometry(0.036, 3), m);
  shaft.position.x = 0.5;
  g.add(shaft, head);
  g.position.z = z;
  g.set = (vx, vy, yaw) => { const l = Math.hypot(vx, vy); g.visible = l > 0.04; shaft.scale.x = l; shaft.position.x = l / 2; head.position.x = l; g.rotation.z = yaw + Math.atan2(vy, vx); };
  scene.add(g);
  return g;
};
const want = arrow(0xb4b8bd, 0.004), have = arrow(0x17181a, 0.006);
const trail = new THREE.Line(new THREE.BufferGeometry(), new THREE.LineBasicMaterial({ color: 0x8b9096 }));
trail.frustumCulled = false;
scene.add(trail);
let path = [];

// Smooth shading within 35 degrees, hard edges beyond, from the raw triangle mesh.
function creased(v, f) {
  const n = f.length / 3, fn = new Float32Array(f.length), at = Array.from({ length: v.length / 3 }, () => []);
  const a = new THREE.Vector3(), b = new THREE.Vector3(), c = new THREE.Vector3();
  for (let i = 0; i < n; i++) {
    const [p, q, r] = [f[3 * i] * 3, f[3 * i + 1] * 3, f[3 * i + 2] * 3];
    a.set(v[q] - v[p], v[q + 1] - v[p + 1], v[q + 2] - v[p + 2]);
    b.set(v[r] - v[p], v[r + 1] - v[p + 1], v[r + 2] - v[p + 2]);
    c.crossVectors(a, b).normalize();
    fn.set([c.x, c.y, c.z], 3 * i);
    for (let k = 0; k < 3; k++) at[f[3 * i + k]].push(i);
  }
  const pos = new Float32Array(9 * n), nor = new Float32Array(9 * n), limit = Math.cos(0.61);
  for (let i = 0; i < n; i++) for (let k = 0; k < 3; k++) {
    const vi = f[3 * i + k];
    let x = 0, y = 0, z = 0;
    for (const j of at[vi]) if (fn[3 * i] * fn[3 * j] + fn[3 * i + 1] * fn[3 * j + 1] + fn[3 * i + 2] * fn[3 * j + 2] > limit) { x += fn[3 * j]; y += fn[3 * j + 1]; z += fn[3 * j + 2]; }
    const l = Math.hypot(x, y, z) || 1, o = 9 * i + 3 * k;
    pos.set([v[3 * vi], v[3 * vi + 1], v[3 * vi + 2]], o);
    nor.set([x / l, y / l, z / l], o);
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.BufferAttribute(pos, 3));
  g.setAttribute("normal", new THREE.BufferAttribute(nor, 3));
  return g;
}

const bodies = [];
async function loadScene() {
  const buf = await (await fetch("/scene")).arrayBuffer();
  const n = new DataView(buf).getUint32(0, true), base = 4 + n;
  const head = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 4, n)));
  for (let i = 0; i < head.bodies; i++) { const g = new THREE.Group(); bodies.push(g); scene.add(g); }
  for (const m of head.meshes) {
    const v = new Float32Array(buf, base + m.vertices[0], m.vertices[1]), f = new Uint32Array(buf, base + m.faces[0], m.faces[1]);
    const light = (m.rgba[0] + m.rgba[1] + m.rgba[2]) / 3;
    const color = new THREE.Color().setScalar(light > 0.5 ? 0.42 : 0.02 + light * 0.12);
    const mesh = new THREE.Mesh(creased(v, f), new THREE.MeshStandardMaterial({ color, roughness: light > 0.5 ? 0.42 : 0.55, metalness: 0.12 }));
    mesh.castShadow = mesh.receiveShadow = true;
    bodies[m.body].add(mesh);
  }
}

function resize() {
  const { clientWidth: w, clientHeight: h } = canvas;
  if (canvas.width !== Math.floor(w * renderer.getPixelRatio()) || canvas.height !== Math.floor(h * renderer.getPixelRatio())) {
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
  }
}

const focus = new THREE.Vector3(0, 0, 0.2), move = new THREE.Vector3(), quat = new THREE.Quaternion(), euler = new THREE.Euler();
function draw() {
  requestAnimationFrame(draw);
  resize();
  if (frame) {
    const p = frame.poses;
    for (let i = 1; i < bodies.length; i++) {
      const k = 7 * i, q = k + 3;  // x y z, then w x y z
      bodies[i].position.set(p[k], p[k + 1], p[k + 2]);
      bodies[i].quaternion.set(p[q + 1], p[q + 2], p[q + 3], p[q]);
    }
    const b = bodies[1].position, next = new THREE.Vector3(b.x, b.y, 0.2);
    if (next.distanceTo(focus) > 1.5) { move.subVectors(next, focus); path = []; } else move.subVectors(next, focus).multiplyScalar(0.12);
    focus.add(move);
    camera.position.add(move);
    orbit.target.copy(focus);
    sun.position.set(b.x + 1.1, b.y - 1.3, 3.2);
    sun.target.position.set(b.x, b.y, 0);
    ground.position.set(Math.round(b.x), Math.round(b.y), 0);
    euler.setFromQuaternion(quat.copy(bodies[1].quaternion), "ZYX");
    for (const [a, v] of [[want, frame.command], [have, frame.vel]]) { a.position.x = b.x; a.position.y = b.y; a.set(v[0], v[1], euler.z); a.visible &&= frame.owner === "walk" && Math.hypot(frame.command[0], frame.command[1]) > 0.01; }
  }
  orbit.update();
  renderer.render(scene, camera);
}

// ------------------------------------------------------------------ plots
const SPAN = 400;  // 8 s
const hist = { cmd: [], v: [], wcmd: [], w: [], h: [], tilt: [], feet: [] };
const put = (a, x) => { a.push(x); if (a.length > SPAN) a.shift(); };
function ctx2d(id) {
  const c = $(id), r = Math.min(devicePixelRatio, 2), w = c.clientWidth, h = c.clientHeight;
  if (c.width !== Math.round(w * r)) { c.width = Math.round(w * r); c.height = Math.round(h * r); }
  const g = c.getContext("2d");
  g.setTransform(r, 0, 0, r, 0, 0);
  g.clearRect(0, 0, w, h);
  return [g, w, h];
}
function plot(id, series, lo, hi, marks) {
  const [g, w, h] = ctx2d(id), all = series.flatMap((s) => s[0]);
  lo = Math.min(lo, ...all); hi = Math.max(hi, ...all);
  const left = 30, y = (v) => h - 4 - (v - lo) / (hi - lo) * (h - 8);
  g.font = "10px system-ui, sans-serif"; g.fillStyle = "#6d7177"; g.textBaseline = "middle"; g.textAlign = "right"; g.strokeStyle = "#e6e8ea"; g.lineWidth = 1;
  for (const m of marks) { g.beginPath(); g.moveTo(left, Math.round(y(m)) + .5); g.lineTo(w, Math.round(y(m)) + .5); g.stroke(); g.fillText(m, left - 6, y(m)); }
  for (const [d, color, width] of series) {
    g.strokeStyle = color; g.lineWidth = width; g.beginPath();
    d.forEach((v, i) => g.lineTo(w - (d.length - 1 - i) * (w - left) / (SPAN - 1), y(v)));
    g.stroke();
  }
}
function feetPlot() {
  const [g, w] = ctx2d("#p-feet"), left = 30, d = hist.feet, dx = (w - left) / (SPAN - 1);
  g.font = "10px system-ui, sans-serif"; g.textBaseline = "middle"; g.textAlign = "right";
  ["FL", "FR", "RL", "RR"].forEach((n, k) => {
    const y = 4 + k * 14;
    g.fillStyle = "#6d7177"; g.fillText(n, left - 6, y + 5);
    g.fillStyle = "#f3f4f5"; g.fillRect(left, y, w - left, 10);
    g.fillStyle = "#17181a";
    for (let i = 0; i < d.length;) { let j = i; while (j < d.length && d[j][k] === d[i][k]) j++; if (d[i][k]) g.fillRect(w - (d.length - i) * dx, y, (j - i) * dx + .3, 10); i = j; }
  });
}

// ------------------------------------------------------------------ page
let noticeTimer;
function notice(text, sticky = false) {
  const n = $("#notice");
  n.hidden = !text;
  n.querySelector("span").textContent = text || "";
  $("#ack").hidden = !sticky;
  clearTimeout(noticeTimer);
  if (text && !sticky) noticeTimer = setTimeout(() => { n.hidden = true; }, 3500);
}
let slow = 0, wasSticky = false, wasRecording = false;
function onFrame(f) {
  if (frame && f.t < frame.t) { for (const k in hist) hist[k] = []; path = []; }
  frame = f;
  put(hist.cmd, f.command[0]); put(hist.v, f.vel[0]); put(hist.wcmd, f.command[2]); put(hist.w, f.vel[2]);
  put(hist.h, f.height); put(hist.tilt, f.tilt); put(hist.feet, f.contacts);
  if (path.length === 0 || Math.hypot(f.poses[7] - path.at(-1).x, f.poses[8] - path.at(-1).y) > 0.01) {
    path.push(new THREE.Vector3(f.poses[7], f.poses[8], 0.003));
    if (path.length > 1500) path.shift();
    trail.geometry.dispose(); trail.geometry = new THREE.BufferGeometry().setFromPoints(path);
  }
  if (slow++ % 3) return;
  const still = f.owner === "walk" && !f.command.some((c) => c) ;
  $("#skill").textContent = still ? "Standing" : NAMES[f.owner] || f.owner;
  const kind = $("#kind"); kind.className = f.kind; kind.textContent = { learned: "Learned policy", scripted: "Scripted motion", none: "No controller" }[f.kind];
  $("#detail").textContent = [STAGES[f.stage] ?? "", f.pending ? `next: ${NAMES[f.pending]}` : "", f.blending ? "blending" : ""].filter(Boolean).join(", ");
  $("#clock").textContent = `${f.t.toFixed(1)} s`;
  $("#rate").textContent = `${f.rate.toFixed(1)}x`;
  $("#v-now").textContent = `${f.vel[0].toFixed(2)} m/s`; $("#w-now").textContent = `${f.vel[2].toFixed(2)} rad/s`;
  $("#h-now").textContent = `${(f.height * 100).toFixed(1)} cm`; $("#t-now").textContent = `${f.tilt.toFixed(1)}\u00b0`;
  $("#pw-now").textContent = `${Math.round(f.power)} W`;
  plot("#p-vel", [[hist.cmd, "#a3a7ac", 1.5], [hist.v, "#17181a", 1.5]], -0.1, 0.5, [0, 0.4]);
  plot("#p-yaw", [[hist.wcmd, "#a3a7ac", 1.5], [hist.w, "#17181a", 1.5]], -0.6, 0.6, [-0.5, 0, 0.5]);
  plot("#p-height", [[hist.h.map((x) => 100 * x), "#17181a", 1.5]], 5, 36, [10, 30]);
  plot("#p-tilt", [[hist.tilt, "#17181a", 1.5]], 0, 12, [0, 10]);
  feetPlot();
  f.torque.forEach((x, i) => { const r = Math.min(Math.abs(x) / info.torque_limit[i], 1), b = $(`#tq${i}`); b.firstChild.style.width = `${100 * r}%`; b.classList.toggle("high", r > 0.9); b.title = `${info.joints[i]}: ${x} N m`; });
  for (const b of document.querySelectorAll("#skills button")) {
    const n = b.dataset.skill;
    b.classList.toggle("on", f.owner === n); b.classList.toggle("wait", f.pending === n); b.disabled = !f.allowed.includes(n) && f.owner !== n;
    if (n === "walk") b.textContent = f.owner === "mark" ? "Stop" : "Walk";
  }
  $("#events").replaceChildren(...f.events.filter((e) => e.event !== "request").slice(-4).reverse().map((e) => {
    const li = document.createElement("li"), t = document.createElement("span");
    t.className = "num"; t.textContent = e.t.toFixed(1);
    li.append(t, { owner: `${NAMES[e.skill] || e.skill} takes the joints`, done: `${NAMES[e.skill]} finished`, refused: `${NAMES[e.skill]} refused: ${e.reason}`, aborted: `${NAMES[e.skill]} aborted: ${e.reason}`, fault: `Fault: ${e.reason}`, stopped: `${NAMES[e.skill]} stopped` }[e.event] || e.event);
    return li;
  }));
  const sticky = !!(f.fault || f.locked);
  if (sticky) { notice(f.fault ? `Fault, ${f.fault}. The policy is cut off until you reset.` : `Stopped: ${f.locked}.`, true); $("#ack").textContent = f.fault ? "Reset" : "Acknowledge"; }
  else if (wasSticky) notice("");
  wasSticky = sticky;
  const rec = $("#record"); rec.classList.toggle("on", f.recording > 0); rec.textContent = f.recording ? `Stop, ${(f.recording / 50).toFixed(1)} s` : "Record";
  wasRecording = f.recording > 0;
  for (const b of document.querySelectorAll("#sets button")) b.classList.toggle("on", b.dataset.set === f.combo);
  if ($("#policies").dataset.set !== f.combo) showPolicies(f.combo);
}

function showPolicies(set) {
  const box = $("#policies"); box.dataset.set = set;
  box.replaceChildren(...Object.values(info.sets[set]).map((p) => {
    const e = document.createElement("p"), b = document.createElement("b"), c = document.createElement("code");
    b.textContent = p.title; c.textContent = p.sha256.slice(0, 12);
    const seen = p.evidence.tier === "hardware" ? "Robot trial, development code: " : "Simulation only: ";
    e.append(b, seen + p.evidence.shown.at(-1).replace(/^[\d-]+: /, "") + ". Not shown: " + p.evidence.not_shown[0].replace(/^./, (x) => x.toLowerCase()) + ".", document.createElement("br"), c);
    return e;
  }));
}

const SLIDERS = [
  ["foot_friction", "Floor friction", 0.05, (v) => v.toFixed(2)],
  ["joint_friction", "Joint friction", 0.1, (v) => v === 0 ? "none" : `${v.toFixed(1)}x measured fit`],
  ["payload_kg", "Payload", 0.5, (v) => `${v.toFixed(1)} kg`],
  ["motor_strength", "Motor strength", 0.05, (v) => `${Math.round(100 * v)} %`],
  ["latency_steps", "Delay", 1, (v) => `${5 * v} ms`],
];
function buildPage() {
  const labels = { short: "Original", "short-friction": "Friction-trained", tall: "Tall stance" };
  $("#sets").replaceChildren(...Object.keys(info.sets).map((k) => { const b = document.createElement("button"); b.textContent = labels[k] || k; b.dataset.set = k; b.onclick = () => post({ op: "reset", combo: k }); return b; }));
  $("#sliders").replaceChildren(...SLIDERS.map(([k, name, step, fmt]) => {
    const l = document.createElement("label"), o = document.createElement("output"), i = document.createElement("input");
    const [lo, hi] = info.limits[k];
    Object.assign(i, { type: "range", min: lo, max: hi, step, value: info.defaults[k], id: `s-${k}` });
    const show = () => { o.textContent = fmt(+i.value); };
    i.oninput = () => { show(); post({ op: "plant", set: { [k]: +i.value } }); };
    i.ondblclick = () => { i.value = info.defaults[k]; i.oninput(); };
    show(); l.append(name, o, i); return l;
  }));
  $("#skills").replaceChildren(...[["stand_up", "Stand up", "1"], ["walk", "Walk", "2"], ["mark", "MARK", "3"], ["sit", "Sit", "4"]].map(([n, t, key]) => {
    const b = document.createElement("button"); b.textContent = t; b.dataset.skill = n; b.title = `Key ${key}`; b.onclick = () => { if (frame.owner !== n) post({ op: "skill", name: n }); }; return b;
  }));
  const tq = $("#torque");
  tq.append(...["", "hip", "thigh", "calf"].map((x) => Object.assign(document.createElement("span"), { textContent: x })));
  ["FL", "FR", "RL", "RR"].forEach((leg) => {
    tq.append(Object.assign(document.createElement("span"), { textContent: leg }));
    for (const part of ["hip", "thigh", "calf"]) { const d = document.createElement("div"); d.className = "bar"; d.id = `tq${info.joints.indexOf(`${leg}_${part}_joint`)}`; d.append(document.createElement("i")); tq.append(d); }
  });
  // The slider values are the page's; send them once so both sides agree after a reload.
  post({ op: "plant", set: Object.fromEntries(SLIDERS.map(([k]) => [k, +$(`#s-${k}`).value])) });
}

// ------------------------------------------------------------------ driving
const speed = $("#speed"), showSpeed = () => { $("#speedv").textContent = `${(+speed.value).toFixed(2)} m/s`; };
speed.oninput = showSpeed; showSpeed();
let moving = false;
function command() {
  const on = (k) => (held.has(k) ? 1 : 0), v = +speed.value;
  let c = [v * (on("w") - on("s")), 0.8 * v * (on("a") - on("d")), 0.8 * (on("q") - on("e"))];
  const pad = [...(navigator.getGamepads?.() || [])].find((g) => g?.connected);
  if (pad && !held.size) {
    const dead = (x) => (Math.abs(x) < 0.12 ? 0 : x);
    c = [-dead(pad.axes[1]) * v, -dead(pad.axes[0]) * 0.8 * v, -dead(pad.axes[2]) * 0.8].map((x) => +x.toFixed(3) || 0);
    pad.buttons.forEach((b, i) => { if (b.pressed && !padWas[i] && PAD[i]) post({ op: "skill", name: PAD[i] }); padWas[i] = b.pressed; });
  }
  return c;
}
const PAD = { 0: "stand_up", 2: "mark", 1: "sit" }, padWas = {};
// Ten times a second for as long as a key is down. If this page dies, the command runs out in 0.5 s.
setInterval(() => {
  const c = command(), any = c.some((x) => x);
  if (any || moving) post({ op: "command", v: c });
  moving = any;
}, 100);
const press = (k, on) => { on ? held.add(k) : held.delete(k); document.querySelector(`kbd[data-k="${k}"]`)?.classList.toggle("on", on); };
const letGo = () => [...held].forEach((k) => press(k, false));
addEventListener("keydown", (e) => {
  if (e.metaKey || e.ctrlKey || e.altKey || e.repeat) return;
  const k = e.key.toLowerCase();
  if ("wasdqe".includes(k) && k.length === 1) { press(k, true); e.preventDefault(); }
  else if (k === "1" || k === "2" || k === "3" || k === "4") post({ op: "skill", name: ["stand_up", "walk", "mark", "sit"][+k - 1] });
  else if (k === "r") post({ op: "reset" });
});
addEventListener("keyup", (e) => press(e.key.toLowerCase(), false));
addEventListener("blur", letGo);
document.addEventListener("visibilitychange", letGo);
for (const k of document.querySelectorAll("kbd")) {
  k.onpointerdown = (e) => { k.setPointerCapture(e.pointerId); press(k.dataset.k, true); };
  k.onpointerup = k.onpointercancel = () => press(k.dataset.k, false);
}
$("#push").oninput = () => { $("#pushv").textContent = `${(+$("#push").value).toFixed(1)} m/s`; };
for (const b of document.querySelectorAll("[data-push]")) b.onclick = () => {
  const [f, l] = b.dataset.push.split(",").map(Number), v = +$("#push").value, y = euler.z;
  post({ op: "push", v: [v * (f * Math.cos(y) - l * Math.sin(y)), v * (f * Math.sin(y) + l * Math.cos(y))] });
};
$("#pause").onclick = (e) => { const on = e.target.classList.toggle("on"); e.target.textContent = on ? "Resume" : "Pause"; post({ op: "pause", on }); };
$("#reset").onclick = () => post({ op: "reset" });
$("#ack").onclick = () => post({ op: frame?.fault ? "reset" : "acknowledge" });
$("#record").onclick = async () => {
  const r = await post({ op: "record", on: !wasRecording });
  if (r.file) for (const ext of ["csv", "json"]) { const a = Object.assign(document.createElement("a"), { href: `/records/${r.file}.${ext}`, download: "" }); a.click(); await new Promise((d) => setTimeout(d, 200)); }
};

info = await (await fetch("/info")).json();
buildPage();
await loadScene();
const stream = new EventSource("/events");
stream.onmessage = (e) => onFrame(JSON.parse(e.data));
stream.onerror = () => { letGo(); notice("The simulator has stopped. Start it again with: phoenix play"); };
window.phoenix = { camera, orbit, get frame() { return frame; }, press };
draw();
