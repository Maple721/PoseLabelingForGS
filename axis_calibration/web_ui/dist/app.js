import {imageToScreen, screenToImage, zoomAt, clampPixel} from "/geometry.mjs";

const $ = (id) => document.getElementById(id);
const clone = (value) => JSON.parse(JSON.stringify(value));
const colors = {origin: "#e7edf5", x: "#ff666b", y: "#6cdb96", z: "#76adff"};
const keys = ["origin", "x", "y", "z"];
const state = {document: null, revision: 0, index: 0, tool: "origin", image: null,
  viewport: {x: 0, y: 0, scale: 1}, fitScale: 1, width: 0, height: 0,
  pending: null, cursor: null, drag: null, space: false, history: [], loadId: 0,
  edit: 0, saved: 0, savePromise: null, saveTimer: null, lastResult: null,
  renderedResult: null, job: {status: "idle"}, pollBusy: false};
const canvas = $("image-canvas");
const context = canvas.getContext("2d");
const view = () => state.document.views[state.index];
const isSegment = (value) => value && !Array.isArray(value);
const formatPoint = (point) => point.map((v) => Number(v).toFixed(1)).join(", ");
const message = (text) => { $("message").textContent = text || ""; $("message").hidden = !text; };

async function api(path, payload) {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 15000);
  try {
    const options = {signal: controller.signal, cache: "no-store"};
    if (payload !== undefined) {
      options.method = "POST";
      options.headers = {"Content-Type": "application/json"};
      options.body = JSON.stringify(payload);
    }
    const response = await fetch(path, options);
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "服务器返回错误 " + response.status);
    return data;
  } catch (error) {
    if (error.name === "AbortError") throw new Error("连接服务器超时，请检查 SSH 端口转发。标注仍保留在当前页面，可先导出。");
    throw error;
  } finally {
    clearTimeout(timeout);
  }
}

function saveBadge(text, unsaved) {
  $("save-status").textContent = text;
  $("save-status").classList.toggle("unsaved", !!unsaved);
}

function changed() {
  state.edit += 1;
  saveBadge("正在保存…", true);
  updateTools();
  updateViewMarkers();
  draw();
  if (state.lastResult) $("stale-warning").hidden = false;
  clearTimeout(state.saveTimer);
  state.saveTimer = setTimeout(() => flushSave().catch((error) => message(error.message)), 350);
}

async function flushSave() {
  clearTimeout(state.saveTimer);
  if (state.savePromise) {
    await state.savePromise;
    if (state.saved < state.edit) return flushSave();
    return;
  }
  if (state.saved === state.edit) return;
  state.savePromise = (async () => {
    while (state.saved < state.edit) {
      const version = state.edit;
      const saved = await api("/api/annotations", {revision: state.revision,
        mode: state.document.mode || "directions", views: clone(state.document.views)});
      state.revision = saved.revision;
      state.saved = version;
    }
    saveBadge("已保存到服务器", false);
  })();
  try {
    await state.savePromise;
  } catch (error) {
    saveBadge("保存失败 · 可导出备份", true);
    throw error;
  } finally {
    state.savePromise = null;
  }
}

function remember(snapshot) {
  state.history.push({index: state.index, view: snapshot || clone(view())});
  if (state.history.length > 100) state.history.shift();
}

function undo() {
  if (!state.history.length) return;
  const previous = state.history.pop();
  state.document.views[previous.index] = previous.view;
  if (previous.index !== state.index) selectView(previous.index);
  state.pending = null;
  changed();
}

function selectedPoint() {
  const value = view()[state.tool];
  return isSegment(value) ? value.end : value;
}

function updateTools() {
  if (!state.document) return;
  document.querySelectorAll("[data-tool]").forEach((button) => {
    button.classList.toggle("selected", button.dataset.tool === state.tool);
    const value = view()[button.dataset.tool];
    const label = button.querySelector("[data-coordinates]");
    label.textContent = value ? (isSegment(value) ? formatPoint(value.start) + " → " + formatPoint(value.end) : formatPoint(value)) : "未标记";
  });
  const selected = selectedPoint();
  $("coordinate-u").value = selected ? selected[0] : "";
  $("coordinate-v").value = selected ? selected[1] : "";
  $("clear-button").disabled = !view()[state.tool] && !state.pending;
  $("undo-button").disabled = !state.history.length;
  const endpoint = state.document.mode === "endpoints";
  $("input-kind").disabled = endpoint || state.tool === "origin";
  $("kind-help").textContent = endpoint ? "端点对应：各图需标同一个物理端点。" :
    ($("input-kind").value === "segment" ? "沿轴的正方向，依次点平行边的起点和终点。" :
      "方向点表示轴的正方向；各图可选择不同距离的点。");
  $("canvas-hint").textContent = state.pending ? "再点击平行边的终点，箭头方向为正方向" :
    (state.tool === "origin" ? "点击同一个物理原点 O" :
      ($("input-kind").value === "segment" && !endpoint ? "点击平行边起点，再点击正方向终点" : "点击 +" + state.tool.toUpperCase() + (endpoint ? " 的同一物理端点" : " 方向上的一点")));
}

function setTool(tool) {
  state.tool = tool;
  state.pending = null;
  if (state.document) {
    const value = view()[tool];
    if (value && tool !== "origin") $("input-kind").value = isSegment(value) ? "segment" : "point";
    if (state.document.mode === "endpoints") $("input-kind").value = "point";
  }
  updateTools();
  draw();
}

function advanceTool() {
  if (!$("auto-next").checked) return;
  const next = keys.indexOf(state.tool) + 1;
  if (next < keys.length) setTool(keys[next]);
  else $("canvas-hint").textContent = "本图已标记，可选择下一张照片继续";
}

function buildViews() {
  const list = $("view-list");
  list.replaceChildren();
  state.document.views.forEach((entry, index) => {
    const button = document.createElement("button");
    button.type = "button"; button.className = "view-card"; button.dataset.index = index;
    const image = document.createElement("img");
    image.src = "/api/image/" + index; image.alt = entry.image; image.loading = "lazy";
    const meta = document.createElement("div"); meta.className = "view-meta";
    const name = document.createElement("span"); name.textContent = entry.image;
    const marks = document.createElement("span"); marks.className = "view-marks";
    keys.forEach((key) => {
      const dot = document.createElement("span"); dot.className = "mini-mark " + key; dot.dataset.mark = key;
      dot.title = key === "origin" ? "原点" : key.toUpperCase();
      marks.appendChild(dot);
    });
    meta.append(name, marks); button.append(image, meta);
    button.addEventListener("click", () => selectView(index));
    list.appendChild(button);
  });
  $("view-count").textContent = state.document.views.length + " 张";
  updateViewMarkers();
}

function updateViewMarkers() {
  if (!state.document) return;
  document.querySelectorAll(".view-card").forEach((button) => {
    const index = Number(button.dataset.index);
    button.classList.toggle("active", index === state.index);
    button.querySelectorAll("[data-mark]").forEach((dot) => dot.classList.toggle("marked", !!state.document.views[index][dot.dataset.mark]));
  });
  $("previous-view").disabled = state.index === 0;
  $("next-view").disabled = state.index === state.document.views.length-1;
}

function selectView(index) {
  if (!state.document || index < 0 || index >= state.document.views.length) return;
  state.index = index; state.pending = null; state.drag = null; state.cursor = null; state.image = null;
  state.loadId += 1;
  const loadId = state.loadId;
  $("current-name").textContent = view().image;
  $("image-size").textContent = view().image_size.join(" × ") + " 像素";
  $("canvas-empty").hidden = false;
  $("canvas-empty").textContent = "正在加载 RGB 图像…";
  updateViewMarkers(); updateTools(); draw();
  const image = new Image();
  image.onload = () => {
    if (loadId !== state.loadId) return;
    state.image = image;
    $("canvas-empty").hidden = true;
    sizeCanvas(true);
  };
  image.onerror = () => {
    if (loadId === state.loadId) $("canvas-empty").textContent = "图像加载失败，请检查连接后刷新页面。";
  };
  image.src = "/api/image/" + index;
}

function sizeCanvas(fit) {
  const rect = canvas.getBoundingClientRect();
  if (!rect.width || !rect.height) return;
  const ratio = window.devicePixelRatio || 1;
  state.width = rect.width; state.height = rect.height;
  canvas.width = Math.round(rect.width * ratio);
  canvas.height = Math.round(rect.height * ratio);
  context.setTransform(ratio, 0, 0, ratio, 0, 0);
  if (state.image) {
    state.fitScale = Math.min((rect.width-44)/state.image.width, (rect.height-44)/state.image.height);
    if (fit) state.viewport = {scale: state.fitScale,
      x: (rect.width-state.image.width*state.fitScale)/2,
      y: (rect.height-state.image.height*state.fitScale)/2};
  }
  draw();
}

function arrow(start, end, color) {
  const a = imageToScreen(start, state.viewport), b = imageToScreen(end, state.viewport);
  const angle = Math.atan2(b[1]-a[1], b[0]-a[0]);
  context.beginPath(); context.moveTo(a[0], a[1]); context.lineTo(b[0], b[1]);
  context.strokeStyle = "#000b"; context.lineWidth = 5; context.stroke();
  context.strokeStyle = color; context.lineWidth = 2.1; context.stroke();
  const length = Math.min(11, Math.hypot(b[0]-a[0], b[1]-a[1])*.3);
  context.beginPath(); context.moveTo(b[0], b[1]);
  context.lineTo(b[0]-length*Math.cos(angle-.42), b[1]-length*Math.sin(angle-.42));
  context.lineTo(b[0]-length*Math.cos(angle+.42), b[1]-length*Math.sin(angle+.42));
  context.closePath(); context.fillStyle = color; context.fill();
}

function handle(point, key, label) {
  const [x, y] = imageToScreen(point, state.viewport);
  context.beginPath(); context.arc(x, y, state.tool === key ? 6 : 4.5, 0, Math.PI*2);
  context.fillStyle = key === "origin" ? colors.origin : "#0a0e14";
  context.fill(); context.lineWidth = 2; context.strokeStyle = colors[key]; context.stroke();
  if (label) {
    context.font = "600 12px system-ui"; context.lineWidth = 3;
    context.strokeStyle = "#000d"; context.strokeText(label, x+10, y-10);
    context.fillStyle = colors[key]; context.fillText(label, x+10, y-10);
  }
}

function draw() {
  if (!state.width) return;
  context.clearRect(0, 0, state.width, state.height);
  if (!state.image || !state.document) return;
  const viewport = state.viewport, entry = view();
  context.drawImage(state.image, viewport.x, viewport.y, state.image.width*viewport.scale, state.image.height*viewport.scale);
  context.lineCap = "round";
  ["x", "y", "z"].forEach((key) => {
    const value = entry[key];
    if (!value) return;
    if (isSegment(value)) {
      arrow(value.start, value.end, colors[key]);
      handle(value.start, key, null); handle(value.end, key, "+" + key.toUpperCase());
    } else {
      if (entry.origin) arrow(entry.origin, value, colors[key]);
      handle(value, key, "+" + key.toUpperCase());
    }
  });
  if (entry.origin) handle(entry.origin, "origin", "O");
  if (state.pending) {
    handle(state.pending, state.tool, "起点");
    if (state.cursor) {
      context.setLineDash([5, 5]);
      arrow(state.pending, state.cursor, colors[state.tool]);
      context.setLineDash([]);
    }
  }
  $("zoom-value").textContent = Math.round(viewport.scale*100) + "%";
}

function screenPoint(event) {
  const rect = canvas.getBoundingClientRect();
  return [event.clientX-rect.left, event.clientY-rect.top];
}

function imagePoint(event) {
  return screenToImage(screenPoint(event), state.viewport);
}

function withinImage(point) {
  return point[0] >= -.5 && point[1] >= -.5 && point[0] <= view().image_size[0]-.5 && point[1] <= view().image_size[1]-.5;
}

function place(point) {
  if (!withinImage(point)) return;
  point = clampPixel(point, ...view().image_size);
  const key = state.tool, endpoint = state.document.mode === "endpoints";
  if (key !== "origin" && $("input-kind").value === "segment" && !endpoint) {
    if (!state.pending) {state.pending = point; updateTools(); draw(); return;}
    if (Math.hypot(point[0]-state.pending[0], point[1]-state.pending[1]) < 1) {
      message("平行边太短，请选择距离更远的终点。"); return;
    }
    remember();
    view()[key] = {start: state.pending, end: point};
    state.pending = null;
  } else {
    if (key !== "origin" && !view().origin && !endpoint) {
      message("请先标记原点 O，或选择“在平行边上点起点、终点”。"); return;
    }
    remember(); view()[key] = point;
  }
  message(""); changed(); advanceTool();
}

function nearestHandle(point) {
  let found = null, distance = 10;
  keys.forEach((key) => {
    const value = view()[key]; if (!value) return;
    const entries = isSegment(value) ? [["start", value.start], ["end", value.end]] : [[null, value]];
    entries.forEach(([part, pixel]) => {
      const position = imageToScreen(pixel, state.viewport);
      const separation = Math.hypot(position[0]-point[0], position[1]-point[1]);
      if (separation < distance) {distance = separation; found = {key, part};}
    });
  });
  return found;
}

canvas.addEventListener("pointerdown", (event) => {
  if (!state.image || event.button === 2) return;
  canvas.focus(); event.preventDefault();
  const point = screenPoint(event);
  if (state.space || event.button === 1) state.drag = {kind: "pan", start: point, viewport: {...state.viewport}};
  else {
    const nearby = nearestHandle(point);
    if (nearby) {
      setTool(nearby.key);
      state.drag = {kind: "mark", ...nearby, start: point, before: clone(view()), moved: false};
    } else state.drag = {kind: "new", start: point};
  }
  canvas.setPointerCapture(event.pointerId);
});

canvas.addEventListener("pointermove", (event) => {
  if (!state.image) return;
  const point = screenPoint(event), pixel = imagePoint(event);
  state.cursor = pixel;
  $("cursor-coordinate").textContent = withinImage(pixel) ? "u " + pixel[0].toFixed(1) + " · v " + pixel[1].toFixed(1) : "照片范围之外";
  if (state.drag) {
    const drag = state.drag;
    if (drag.kind === "pan") state.viewport = {...drag.viewport, x: drag.viewport.x+point[0]-drag.start[0], y: drag.viewport.y+point[1]-drag.start[1]};
    if (drag.kind === "mark" && (drag.moved || Math.hypot(point[0]-drag.start[0], point[1]-drag.start[1]) > 2)) {
      const next = clampPixel(pixel, ...view().image_size);
      if (drag.part) view()[drag.key][drag.part] = next; else view()[drag.key] = next;
      drag.moved = true; updateTools();
    }
  }
  draw();
});

canvas.addEventListener("pointerup", (event) => {
  if (!state.drag) return;
  const drag = state.drag; state.drag = null;
  if (canvas.hasPointerCapture(event.pointerId)) canvas.releasePointerCapture(event.pointerId);
  if (drag.kind === "mark" && drag.moved) {remember(drag.before); changed();}
  if (drag.kind === "new") {
    const point = screenPoint(event);
    if (Math.hypot(point[0]-drag.start[0], point[1]-drag.start[1]) < 5) place(imagePoint(event));
  }
});

canvas.addEventListener("pointercancel", () => {
  if (state.drag && state.drag.kind === "mark") state.document.views[state.index] = state.drag.before;
  state.drag = null; updateTools(); draw();
});
canvas.addEventListener("contextmenu", (event) => event.preventDefault());
canvas.addEventListener("wheel", (event) => {
  if (!state.image) return;
  event.preventDefault();
  state.viewport = zoomAt(state.viewport, screenPoint(event),
    Math.exp(-event.deltaY*(event.deltaMode === 1 ? .035 : .002)),
    state.fitScale*.35, state.fitScale*24);
  draw();
}, {passive: false});

function zoom(factor) {
  state.viewport = zoomAt(state.viewport, [state.width/2, state.height/2], factor, state.fitScale*.35, state.fitScale*24);
  draw();
}

function clearSelected() {
  if (state.pending) {state.pending = null; updateTools(); draw(); return;}
  if (!view()[state.tool]) return;
  remember(); view()[state.tool] = null; changed();
}

function exportDocument() {
  if (!state.document) return;
  const url = URL.createObjectURL(new Blob([JSON.stringify(state.document, null, 2)+"\n"], {type: "application/json"}));
  const link = document.createElement("a");
  link.href = url; link.download = "annotations.json"; document.body.appendChild(link); link.click(); link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function showPanel(results) {
  $("annotation-panel").hidden = results; $("results-panel").hidden = !results;
  $("annotation-tab").classList.toggle("active", !results);
  $("results-tab").classList.toggle("active", results);
  if (!results) requestAnimationFrame(() => sizeCanvas(false));
}

function renderJob(job) {
  state.job = job;
  $("job-card").className = "job-card " + job.status;
  $("job-message").textContent = job.message;
  const labels = {idle: "完成照片标注后，点击右上角求解。",
    running: "求解和渲染都在服务器执行，页面会自动更新进度。",
    complete: "结果已保存在服务器，可下载矩阵或继续修改标注。",
    partial: "坐标系已导出，可先检查标注视角回投影。",
    error: "请按提示检查对应点、视角差和轴的正方向。"};
  $("job-detail").textContent = labels[job.status] || "";
  $("job-progress").hidden = job.status !== "running";
  if (job.total) {$("job-progress").max = job.total; $("job-progress").value = job.completed || 0;}
  else $("job-progress").removeAttribute("value");
  $("solve-button").disabled = job.status === "running";
  $("solve-button").textContent = job.status === "running" ? "正在生成验证结果…" : "求解并生成验证图 ↗";
}

function renderResult(result) {
  state.lastResult = result;
  $("result-dot").hidden = !result;
  $("result-content").hidden = !result;
  $("stale-warning").hidden = !result || !result.stale;
  if (!result) return;
  const renderedKey = result.run + ":" + result.views.length;
  if (state.renderedResult === renderedKey) return;
  state.renderedResult = renderedKey;
  const data = result.data, values = $("axis-values"); values.replaceChildren();
  [["O", data.origin_model, colors.origin], ["X", data.axes_model.x, colors.x],
    ["Y", data.axes_model.y, colors.y], ["Z", data.axes_model.z, colors.z]].forEach(([label, point, color]) => {
    const row = document.createElement("div"), name = document.createElement("span"), code = document.createElement("code");
    name.className = "axis-label"; name.textContent = label; name.style.color = color;
    code.textContent = "[ " + point.map((v) => (Math.abs(v) < .0000005 ? 0 : v).toFixed(6)).join(", ") + " ]";
    row.append(name, code); values.appendChild(row);
  });
  $("reprojection").textContent = data.diagnostics.origin.rmse_px === null ?
    "原点与方向直接来自模型三维坐标" :
    "原点重投影 RMSE · " + data.diagnostics.origin.rmse_px.toFixed(3) + " 原图像素";
  $("transform-value").textContent = data.T_model_from_axis.map((row) => row.map((v) => v.toFixed(6).padStart(11)).join(" ")).join("\n");
  const warnings = $("result-warnings"); warnings.replaceChildren();
  data.diagnostics.warnings.forEach((text) => {const p = document.createElement("p"); p.textContent = text; warnings.appendChild(p);});
  const links = $("download-links"); links.replaceChildren();
  [["result.json", "完整结果 JSON"], ["transforms.npz", "双向变换 NPZ"], ["axes.ply", "三维坐标轴 PLY"], ["report.txt", "诊断报告"]].forEach(([file, label]) => {
    if (!result.files[file]) return;
    const link = document.createElement("a"); link.className = "button secondary";
    link.href = result.files[file]; link.download = file; link.textContent = label; links.appendChild(link);
  });
  const grid = $("verification-grid"); grid.replaceChildren();
  result.views.forEach((entry) => {
    const url = entry.files.gs_axes || entry.files.rgb_axes; if (!url) return;
    const card = document.createElement("article"); card.className = "verification-card";
    const link = document.createElement("a"); link.href = url; link.target = "_blank"; link.rel = "noopener";
    const image = document.createElement("img"); image.src = url; image.loading = "lazy"; image.alt = entry.image + " 坐标轴验证";
    link.appendChild(image);
    const meta = document.createElement("div"); meta.className = "verification-meta";
    const title = document.createElement("span"); title.textContent = entry.image + (entry.kind === "novel_orbit_pose" ? " · 新相机视角" : " · 采集视角");
    meta.appendChild(title);
    if (entry.files.comparison) {
      const compare = document.createElement("a"); compare.href = entry.files.comparison;
      compare.target = "_blank"; compare.rel = "noopener"; compare.textContent = "RGB / GS 对比 ↗"; meta.appendChild(compare);
    }
    card.append(link, meta); grid.appendChild(card);
  });
  $("verification-count").textContent = result.views.length ? result.views.length + " 个视角" : "本次仅求解坐标系";
  const check = result.files["input_checks/contact_sheet.jpg"];
  $("input-checks-link").href = check || "#";
  if (check) $("input-checks-image").src = check;
  $("input-checks-link").hidden = !check;
  $("input-checks-link").closest("section").hidden = !check;
}

async function poll() {
  if (state.pollBusy || !state.document) return;
  state.pollBusy = true;
  try {
    const remote = await api("/api/state");
    renderJob(remote.job); renderResult(remote.result);
  } catch (error) {
    message("与服务器的连接暂时中断。请检查 SSH 转发；当前页面的标注可先导出。");
  } finally {state.pollBusy = false;}
}

document.querySelectorAll("[data-tool]").forEach((button) => button.addEventListener("click", () => setTool(button.dataset.tool)));
$("input-kind").addEventListener("change", () => {state.pending = null; updateTools(); draw();});
$("fit-button").addEventListener("click", () => sizeCanvas(true));
$("zoom-in").addEventListener("click", () => zoom(1.3));
$("zoom-out").addEventListener("click", () => zoom(1/1.3));
$("undo-button").addEventListener("click", undo);
$("clear-button").addEventListener("click", clearSelected);
$("previous-view").addEventListener("click", () => selectView(state.index-1));
$("next-view").addEventListener("click", () => selectView(state.index+1));
$("export-button").addEventListener("click", exportDocument);
$("annotation-tab").addEventListener("click", () => showPanel(false));
$("back-to-annotation").addEventListener("click", () => showPanel(false));
$("results-tab").addEventListener("click", () => showPanel(true));
$("apply-coordinate").addEventListener("click", () => {
  const raw = [$("coordinate-u").value, $("coordinate-v").value], point = raw.map(Number);
  if (raw.some((s) => !s.trim()) || !point.every(Number.isFinite)) {message("请输入有效的 u、v 坐标。"); return;}
  const value = view()[state.tool];
  if (state.tool !== "origin" && !value && !view().origin && state.document.mode !== "endpoints") {message("请先标记原点 O。"); return;}
  const next = clampPixel(point, ...view().image_size);
  remember();
  if (isSegment(value)) value.end = next; else view()[state.tool] = next;
  changed();
});
$("calibration-mode").addEventListener("change", () => {
  const mode = $("calibration-mode").value;
  if (mode === "endpoints" && state.document.views.some((entry) => ["x", "y", "z"].some((key) => isSegment(entry[key])))) {
    message("当前已有平行边标注。端点模式需要同一物理端点，请先清除平行边标注。");
    $("calibration-mode").value = state.document.mode; return;
  }
  state.document.mode = mode; state.pending = null; updateTools(); changed();
});
$("solve-button").addEventListener("click", async () => {
  if (!state.document) return;
  $("solve-button").disabled = true;
  try {
    await flushSave();
    const job = await api("/api/solve", {revision: state.revision, render: $("render-enabled").checked});
    message(""); renderJob(job); showPanel(true);
  } catch (error) {message(error.message); $("solve-button").disabled = false;}
});
$("add-view-button").addEventListener("click", async () => {
  $("add-view-button").disabled = true;
  try {
    await flushSave();
    const remote = await api("/api/add-view", {revision: state.revision, image: $("camera-select").value});
    state.document = remote.document; state.revision = remote.revision;
    buildViews(); selectView(remote.index); saveBadge("已保存到服务器", false); message("");
  } catch (error) {message(error.message);}
  finally {$("add-view-button").disabled = false;}
});

document.addEventListener("keydown", (event) => {
  if (!state.document || /INPUT|SELECT|TEXTAREA/.test(event.target.tagName)) return;
  const key = event.key.toLowerCase();
  if ((event.metaKey || event.ctrlKey) && key === "s") {event.preventDefault(); flushSave().catch((error) => message(error.message)); return;}
  if ($("annotation-panel").hidden) return;
  if ((event.metaKey || event.ctrlKey) && key === "z") {event.preventDefault(); undo(); return;}
  if (event.code === "Space") {state.space = true; canvas.style.cursor = "grab"; event.preventDefault(); return;}
  if (["o", "x", "y", "z"].includes(key)) {setTool(key === "o" ? "origin" : key); return;}
  if (["delete", "backspace"].includes(key)) {event.preventDefault(); clearSelected(); return;}
  const steps = {ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1]};
  if (steps[event.key] && selectedPoint()) {
    event.preventDefault(); remember();
    const point = selectedPoint(), step = steps[event.key], distance = event.shiftKey ? 10 : 1;
    const next = clampPixel([point[0]+step[0]*distance, point[1]+step[1]*distance], ...view().image_size);
    if (isSegment(view()[state.tool])) view()[state.tool].end = next; else view()[state.tool] = next;
    changed();
  }
});
document.addEventListener("keyup", (event) => {if (event.code === "Space") {state.space = false; canvas.style.cursor = "crosshair";}});
window.addEventListener("blur", () => {state.space = false; canvas.style.cursor = "crosshair";});
window.addEventListener("beforeunload", (event) => {
  if (state.saved < state.edit) {event.preventDefault(); event.returnValue = "";}
});
if (window.ResizeObserver) new ResizeObserver(() => sizeCanvas(true)).observe($("canvas-wrap"));
else window.addEventListener("resize", () => sizeCanvas(true));

async function initialize() {
  $("solve-button").disabled = true;
  try {
    const remote = await api("/api/state");
    state.document = remote.document; state.revision = remote.revision;
    $("scene-name").textContent = remote.scene + " · 多视图标定";
    $("calibration-mode").value = state.document.mode || "directions";
    remote.cameras.forEach((camera) => {const option = document.createElement("option"); option.value = camera.image; option.textContent = camera.image; $("camera-select").appendChild(option);});
    buildViews(); selectView(0); renderJob(remote.job); renderResult(remote.result);
    saveBadge("已连接 · 自动保存", false);
    setInterval(poll, 1500);
  } catch (error) {
    message("连接失败：" + error.message + " 请检查端口转发后刷新页面。");
    $("canvas-empty").textContent = "等待连接服务器";
  }
}

initialize();
