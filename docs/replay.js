// draws the robot as a stick figure from replay.json and the speed chart under it
const BONES = [
  ["pelvis", "chest"], ["chest", "head"],
  ["chest", "left_upper_arm"], ["left_upper_arm", "left_forearm"], ["left_forearm", "left_hand"],
  ["chest", "right_upper_arm"], ["right_upper_arm", "right_forearm"], ["right_forearm", "right_hand"],
  ["pelvis", "left_upper_leg"], ["left_upper_leg", "left_lower_leg"], ["left_lower_leg", "left_foot"],
  ["pelvis", "right_upper_leg"], ["right_upper_leg", "right_lower_leg"], ["right_lower_leg", "right_foot"],
];
const COLOR = { left: "#1565c0", right: "#c62828", mid: "#777" };

let data, frameIndex = 0, playing = true, yaw = -0.9, pitch = 0.35, dragging = null;
const robot = document.getElementById("robot"), chart = document.getElementById("chart");
const rc = robot.getContext("2d"), cc = chart.getContext("2d");

fetch("replay.json").then(r => r.json()).then(d => {
  data = d;
  d.index = Object.fromEntries(d.parts.map((p, i) => [p, i]));
  requestAnimationFrame(tick);
});

function point(frame, name) {
  if (name === "chest") {
    const a = point(frame, "left_upper_arm"), b = point(frame, "right_upper_arm");
    return [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2];
  }
  return frame[data.index[name]];
}

// a simple camera: rotate around the vertical axis, tilt, then draw x and z
function project(p, center) {
  const x = p[0] - center[0], y = p[1] - center[1], z = p[2] - center[2];
  const rx = x * Math.cos(yaw) - y * Math.sin(yaw), ry = x * Math.sin(yaw) + y * Math.cos(yaw);
  const rz = z * Math.cos(pitch) - ry * Math.sin(pitch);
  const scale = 200;
  return [robot.width / 2 + rx * scale, robot.height * 0.58 - rz * scale];
}

function drawRobot(frame) {
  rc.clearRect(0, 0, robot.width, robot.height);
  const center = [frame[0][0], frame[0][1], frame[0][2] - 0.1];
  // the floor: the path the pelvis walked so far, seen through the same camera
  rc.strokeStyle = "#aaa"; rc.lineWidth = 1; rc.beginPath();
  for (let i = 0; i <= frameIndex; i += 2) {
    const q = project([data.frames[i][0][0], data.frames[i][0][1], frame[0][2] - 0.75], center);
    i === 0 ? rc.moveTo(q[0], q[1]) : rc.lineTo(q[0], q[1]);
  }
  rc.stroke();
  rc.lineWidth = 4; rc.lineCap = "round";
  for (const [a, b] of BONES) {
    const p = project(point(frame, a), center), q = project(point(frame, b), center);
    rc.strokeStyle = (a + b).includes("left") ? COLOR.left : (a + b).includes("right") ? COLOR.right : COLOR.mid;
    rc.beginPath(); rc.moveTo(p[0], p[1]); rc.lineTo(q[0], q[1]); rc.stroke();
  }
  const head = project(point(frame, "head"), center);
  rc.fillStyle = COLOR.mid; rc.beginPath(); rc.arc(head[0], head[1], 7, 0, 2 * Math.PI); rc.fill();
}

function drawChart(t) {
  const w = chart.width, h = chart.height, pad = 30, maxT = data.windows[data.windows.length - 1].t;
  cc.clearRect(0, 0, w, h);
  cc.fillStyle = "#888"; cc.font = "12px sans-serif";
  cc.fillText("forward speed, m/s: model (blue) and LiDAR (grey)", pad, 14);
  const x = tt => pad + (tt / maxT) * (w - 2 * pad), y = v => h - pad - ((v + 0.5) / 2.1) * (h - 2 * pad);
  cc.strokeStyle = "#ddd"; cc.lineWidth = 1; cc.beginPath(); cc.moveTo(pad, y(0)); cc.lineTo(w - pad, y(0)); cc.stroke();
  for (const [key, color, width] of [["true", "#999", 3], ["pred", "#1565c0", 1.5]]) {
    cc.strokeStyle = color; cc.lineWidth = width; cc.beginPath();
    data.windows.forEach((wv, i) => i === 0 ? cc.moveTo(x(wv.t), y(wv[key][0])) : cc.lineTo(x(wv.t), y(wv[key][0])));
    cc.stroke();
  }
  cc.strokeStyle = "#c62828"; cc.lineWidth = 1; cc.beginPath(); cc.moveTo(x(t), pad); cc.lineTo(x(t), h - pad); cc.stroke();
}

function tick() {
  const frame = data.frames[frameIndex], t = frameIndex / data.fps;
  drawRobot(frame);
  drawChart(t);
  const current = data.windows.filter(wv => wv.t <= t).pop();
  document.getElementById("time").textContent = t.toFixed(1);
  if (current) {
    document.getElementById("pred").textContent = current.pred[0].toFixed(2);
    document.getElementById("true").textContent = current.true[0].toFixed(2);
  }
  if (playing) frameIndex = (frameIndex + 1) % data.frames.length;
  setTimeout(() => requestAnimationFrame(tick), 1000 / data.fps);
}

document.getElementById("play").onclick = e => { playing = !playing; e.target.textContent = playing ? "Pause" : "Play"; };
robot.onmousedown = e => { dragging = [e.clientX, e.clientY]; };
window.onmouseup = () => { dragging = null; };
window.onmousemove = e => {
  if (!dragging) return;
  yaw += (e.clientX - dragging[0]) * 0.01;
  pitch = Math.max(-1.2, Math.min(1.2, pitch + (e.clientY - dragging[1]) * 0.01));
  dragging = [e.clientX, e.clientY];
};
