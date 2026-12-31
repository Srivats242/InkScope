const $ = (id) => document.getElementById(id),
  pad = $("pad"),
  ctx = pad.getContext("2d");
let down = false,
  data,
  example = null,
  index = 0,
  version = 0;
function reset() {
  version++;
  $("prediction").textContent = "—";
  $("message").textContent = "Ready for a digit.";
  $("neighbors").replaceChildren();
  $("votes").textContent = "";
}
function clear() {
  example = null;
  ctx.clearRect(0, 0, 320, 320);
  $("label").textContent = "Freehand";
  reset();
}
$("clear").onclick = clear;
function draw(e, start) {
  const r = pad.getBoundingClientRect(),
    x = ((e.clientX - r.left) * 320) / r.width,
    y = ((e.clientY - r.top) * 320) / r.height;
  if (start) {
    ctx.beginPath();
    ctx.moveTo(x, y);
  }
  ctx.lineWidth = 34;
  ctx.lineJoin = ctx.lineCap = "round";
  ctx.strokeStyle = "white";
  ctx.lineTo(x + 0.01, y);
  ctx.stroke();
}
pad.onpointerdown = (e) => {
  if (example) clear();
  reset();
  down = true;
  pad.setPointerCapture(e.pointerId);
  draw(e, true);
};
pad.onpointermove = (e) => {
  if (down) draw(e, false);
};
pad.onpointerup =
  pad.onpointercancel =
  pad.onlostpointercapture =
    () => (down = false);
function pixels() {
  if (example) return example.pixels;
  const img = ctx.getImageData(0, 0, 320, 320).data;
  const array = Array(64).fill(0);
  for (let y = 0; y < 320; y++)
    for (let x = 0; x < 320; x++)
      array[Math.floor(y / 40) * 8 + Math.floor(x / 40)] +=
        img[(y * 320 + x) * 4 + 3];
  return array.map((v) => Math.round(v / 255 / 100));
}
function paint(canvas, row) {
  const c = canvas.getContext("2d"),
    unit = canvas.width / 8;
  row.forEach((v, i) => {
    c.fillStyle = "rgba(255,255,255," + v / 16 + ")";
    c.fillRect((i % 8) * unit, Math.floor(i / 8) * unit, unit, unit);
  });
}
function local(p) {
  const neighbors = data.train
    .map((r, i) => [i, r.reduce((s, x, j) => s + (x - p[j]) ** 2, 0)])
    .sort((a, b) => a[1] - b[1])
    .slice(0, 5)
    .map((a) => a[0]);
  const votes = {};
  neighbors.forEach((i) => {
    const d = data.labels[i];
    votes[d] = (votes[d] || 0) + 1;
  });
  return {
    neighbors,
    votes,
    digit: Number(Object.keys(votes).sort((a, b) => votes[b] - votes[a])[0]),
  };
}
async function predict() {
  const p = pixels(),
    v = version;
  if (!p.some(Boolean)) {
    $("message").textContent = "Draw a digit first.";
    return;
  }
  let result;
  try {
    if (location.hostname.endsWith("github.io")) result = local(p);
    else {
      const r = await fetch("api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ pixels: p }),
      });
      if (!r.ok) throw Error();
      result = await r.json();
    }
  } catch {
    if (v === version)
      $("message").textContent = "Prediction service unavailable. Try again.";
    return;
  }
  if (v !== version) return;
  $("prediction").textContent = result.digit;
  $("message").textContent =
    result.votes[result.digit] +
    " of 5 neighbors voted for " +
    result.digit +
    "." +
    (example ? " True label: " + example.label + "." : "");
  $("neighbors").replaceChildren();
  for (const i of result.neighbors) {
    const c = document.createElement("canvas");
    c.width = c.height = 8;
    paint(c, data.train[i]);
    c.title = "Digit " + data.labels[i];
    $("neighbors").append(c);
  }
  $("votes").textContent = Object.entries(result.votes)
    .map(([k, v]) => "Digit " + k + " · " + v + "/5")
    .join("   /   ");
}
$("run").onclick = predict;
$("sample").onclick = () => {
  clear();
  example = data.samples[index++ % data.samples.length];
  paint(pad, example.pixels);
  $("label").textContent = "Test image " + index;
  predict();
};
fetch("model.json")
  .then((r) => r.json())
  .then((d) => {
    data = d;
    clear();
    for (const m of d.scores) {
      const r = $("scores").insertRow();
      for (const x of [m.model, m.accuracy, m.precision, m.recall])
        r.insertCell().textContent =
          typeof x === "number" ? (100 * x).toFixed(2) + "%" : x;
    }
    $("engine").textContent = location.hostname.endsWith("github.io")
      ? "Browser inference"
      : "FastAPI inference";
    $("sample").disabled = $("run").disabled = false;
  })
  .catch(
    () =>
      ($("message").textContent = "Model failed to load. Refresh the page."),
  );
