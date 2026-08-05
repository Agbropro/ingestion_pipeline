"""In-browser bounding-box editor."""

# ruff: noqa: E501

import html
import json

from ...domain.models import DataItem, Detection


def render_editor(
    item: DataItem,
    labels: tuple[Detection, ...],
    class_names: dict[int, str],
    return_to: str = "/",
) -> str:
    """Render a self-contained correction editor."""

    if item.id is None:
        raise ValueError("Editor item must have a persistent identifier")
    payload = {
        "itemId": item.id,
        "width": item.width,
        "height": item.height,
        "labels": [
            {
                "class_id": label.class_id,
                "class_name": label.class_name,
                "confidence": label.confidence,
                "x1": label.x1,
                "y1": label.y1,
                "x2": label.x2,
                "y2": label.y2,
            }
            for label in labels
        ],
        "classNames": class_names,
        "returnTo": return_to,
    }
    data = json.dumps(payload, separators=(",", ":")).replace("<", "\\u003c")
    return _EDITOR_PAGE.format(
        item_id=item.id,
        source=html.escape(item.relative_path.as_posix()),
        return_to=html.escape(return_to, quote=True),
        data=data,
    )


_EDITOR_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Correct labels · CV Data Pipeline</title>
<style>
:root {{ color-scheme:dark; --bg:#0b1020; --panel:#151c30; --line:#2e3a58;
--text:#e8edf7; --muted:#96a2bb; --accent:#1adea3; --warn:#ffd166;
--danger:#ff6b79; }}
* {{ box-sizing:border-box; }}
body {{ margin:0; background:var(--bg); color:var(--text);
font:14px/1.45 system-ui,sans-serif; }}
header {{ padding:16px 22px; border-bottom:1px solid var(--line);
display:flex; align-items:center; justify-content:space-between; gap:16px; }}
h1 {{ margin:0; font-size:21px; }} .muted {{ color:var(--muted); }}
main {{ display:grid; grid-template-columns:minmax(0,1fr) 330px; gap:18px;
padding:18px; min-height:calc(100vh - 78px); }}
.stage {{ display:flex; align-items:flex-start; justify-content:center;
background:#050912; border:1px solid var(--line); border-radius:12px;
overflow:auto; padding:12px; }}
canvas {{ max-width:100%; max-height:calc(100vh - 125px); width:auto; height:auto;
touch-action:none; cursor:crosshair; }}
aside {{ background:var(--panel); border:1px solid var(--line); border-radius:12px;
padding:16px; overflow:auto; max-height:calc(100vh - 115px); }}
h2 {{ margin:0 0 10px; font-size:17px; }}
.help {{ color:var(--muted); margin:0 0 14px; }}
button,.button,input {{ border:1px solid var(--line); border-radius:8px;
background:#1c2640; color:var(--text); padding:9px 11px; }}
button,.button {{ cursor:pointer; text-decoration:none; }}
button.primary {{ background:var(--accent); border-color:var(--accent);
color:#05251c; font-weight:750; }}
button.warn {{ color:var(--warn); }} button.danger {{ color:var(--danger); }}
.toolbar,.save-row {{ display:flex; flex-wrap:wrap; gap:8px; margin:12px 0; }}
.save-row button {{ flex:1; }}
.fields {{ display:grid; grid-template-columns:90px 1fr; gap:8px; margin:12px 0; }}
.fields input {{ width:100%; }}
.fields label {{ color:var(--muted); align-self:center; }}
#label-list {{ display:grid; gap:7px; margin-top:10px; }}
.label-row {{ display:grid; grid-template-columns:1fr auto; gap:8px;
align-items:center; width:100%; text-align:left; }}
.label-row.selected {{ border-color:var(--accent); color:var(--accent); }}
.label-row small {{ color:var(--muted); }}
#status {{ min-height:22px; color:var(--warn); }}
@media (max-width:900px) {{
  main {{ grid-template-columns:1fr; }}
  aside {{ max-height:none; }}
  canvas {{ max-height:none; }}
}}
</style>
</head>
<body>
<header>
  <div><h1>Correct bounding boxes</h1>
  <div class="muted">Item {item_id} · {source}</div></div>
  <a class="button" href="{return_to}">Cancel and return</a>
</header>
<main>
  <section class="stage"><canvas id="canvas"></canvas></section>
  <aside>
    <h2>Editing controls</h2>
    <p class="help">Click a box to select it. Drag inside to move it. Drag the square
    handle to resize it. Choose <b>Draw new box</b>, then drag over a missing object.</p>
    <div class="toolbar">
      <button id="draw-box" class="warn">Draw new box</button>
      <button id="delete-box" class="danger">Delete selected</button>
      <button id="reset-boxes">Reset labels</button>
    </div>
    <div class="fields">
      <label for="class-id">Class ID</label>
      <input id="class-id" type="number" min="0" step="1">
      <label for="class-name">Class name</label>
      <input id="class-name" list="known-classes">
      <datalist id="known-classes"></datalist>
    </div>
    <div id="status">Select a box or draw a new one.</div>
    <h2>Labels (<span id="label-count">0</span>)</h2>
    <div id="label-list"></div>
    <div class="save-row">
      <button id="save-review">Save for review</button>
      <button id="save-approve" class="primary">Save &amp; approve</button>
    </div>
    <p class="help">Saving stores a separate human ground-truth record. Original model
    predictions remain unchanged. Saving zero boxes and approving confirms a negative.</p>
  </aside>
</main>
<script>
const data = {data};
const canvas = document.getElementById("canvas");
const context = canvas.getContext("2d");
const image = new Image();
const initialLabels = structuredClone(data.labels);
let labels = structuredClone(data.labels);
let selected = labels.length ? 0 : -1;
let action = null;
let drawMode = false;
let start = null;

const classId = document.getElementById("class-id");
const className = document.getElementById("class-name");
const status = document.getElementById("status");
const knownClasses = document.getElementById("known-classes");

Object.entries(data.classNames).forEach(([id, name]) => {{
  const option = document.createElement("option");
  option.value = name;
  option.label = `${{id}} · ${{name}}`;
  knownClasses.appendChild(option);
}});

function clamp(value, low, high) {{
  return Math.min(Math.max(value, low), high);
}}

function pointer(event) {{
  const bounds = canvas.getBoundingClientRect();
  return {{
    x: clamp((event.clientX - bounds.left) * canvas.width / bounds.width, 0, canvas.width),
    y: clamp((event.clientY - bounds.top) * canvas.height / bounds.height, 0, canvas.height),
  }};
}}

function contains(label, point) {{
  return point.x >= label.x1 && point.x <= label.x2 &&
    point.y >= label.y1 && point.y <= label.y2;
}}

function handleHit(label, point) {{
  const bounds = canvas.getBoundingClientRect();
  const tolerance = 14 * canvas.width / bounds.width;
  return Math.abs(point.x - label.x2) <= tolerance &&
    Math.abs(point.y - label.y2) <= tolerance;
}}

function findBox(point) {{
  for (let index = labels.length - 1; index >= 0; index -= 1) {{
    if (contains(labels[index], point)) return index;
  }}
  return -1;
}}

function defaultClass() {{
  const entries = Object.entries(data.classNames);
  if (entries.length) return {{id:Number(entries[0][0]), name:String(entries[0][1])}};
  if (labels.length) return {{
    id:Number(labels[0].class_id),
    name:String(labels[0].class_name),
  }};
  return {{id:0, name:"class_0"}};
}}

function updateFields() {{
  const label = labels[selected];
  const fallback = defaultClass();
  classId.value = String(label ? label.class_id : fallback.id);
  className.value = label ? label.class_name : fallback.name;
  document.getElementById("delete-box").disabled = !label;
}}

function draw() {{
  context.clearRect(0, 0, canvas.width, canvas.height);
  context.drawImage(image, 0, 0, canvas.width, canvas.height);
  const scale = canvas.width / Math.max(canvas.getBoundingClientRect().width, 1);
  labels.forEach((label, index) => {{
    const active = index === selected;
    context.strokeStyle = active ? "#ffd166" : "#1adea3";
    context.lineWidth = (active ? 4 : 3) * scale;
    context.strokeRect(label.x1, label.y1, label.x2 - label.x1, label.y2 - label.y1);
    context.font = `${{14 * scale}}px system-ui`;
    const caption = `${{label.class_name}} · ${{label.class_id}}`;
    const textWidth = context.measureText(caption).width + 10 * scale;
    const textY = Math.max(label.y1 - 24 * scale, 0);
    context.fillStyle = active ? "#ffd166" : "#1adea3";
    context.fillRect(label.x1, textY, textWidth, 23 * scale);
    context.fillStyle = "#071019";
    context.fillText(caption, label.x1 + 5 * scale, textY + 17 * scale);
    if (active) {{
      const size = 12 * scale;
      context.fillStyle = "#ffd166";
      context.fillRect(label.x2 - size / 2, label.y2 - size / 2, size, size);
    }}
  }});
  renderList();
}}

function renderList() {{
  const list = document.getElementById("label-list");
  list.replaceChildren();
  labels.forEach((label, index) => {{
    const button = document.createElement("button");
    button.className = `label-row${{index === selected ? " selected" : ""}}`;
    const width = Math.round(label.x2 - label.x1);
    const height = Math.round(label.y2 - label.y1);
    button.innerHTML = `<span>${{index + 1}}. ${{label.class_name}} <small>${{width}}×${{height}}</small></span><span>#${{label.class_id}}</span>`;
    button.addEventListener("click", () => {{
      selected = index;
      drawMode = false;
      updateFields();
      draw();
    }});
    list.appendChild(button);
  }});
  document.getElementById("label-count").textContent = String(labels.length);
}}

canvas.addEventListener("pointerdown", event => {{
  const point = pointer(event);
  canvas.setPointerCapture(event.pointerId);
  if (drawMode) {{
    const current = defaultClass();
    labels.push({{
      class_id:Number(classId.value || current.id),
      class_name:String(className.value || current.name),
      confidence:1,
      x1:point.x, y1:point.y, x2:point.x, y2:point.y,
    }});
    selected = labels.length - 1;
    start = point;
    action = "new";
    status.textContent = "Drag to size the new box.";
    draw();
    return;
  }}
  const hit = findBox(point);
  if (hit < 0) {{
    selected = -1;
    action = null;
    updateFields();
    draw();
    return;
  }}
  selected = hit;
  const label = labels[selected];
  action = handleHit(label, point) ? "resize" : "move";
  start = {{
    x:point.x, y:point.y,
    x1:label.x1, y1:label.y1, x2:label.x2, y2:label.y2,
  }};
  updateFields();
  draw();
}});

canvas.addEventListener("pointermove", event => {{
  if (!action || selected < 0 || !start) return;
  const point = pointer(event);
  const label = labels[selected];
  if (action === "new") {{
    label.x1 = Math.min(start.x, point.x);
    label.y1 = Math.min(start.y, point.y);
    label.x2 = Math.max(start.x, point.x);
    label.y2 = Math.max(start.y, point.y);
  }} else if (action === "resize") {{
    label.x2 = clamp(point.x, label.x1 + 2, canvas.width);
    label.y2 = clamp(point.y, label.y1 + 2, canvas.height);
  }} else {{
    const width = start.x2 - start.x1;
    const height = start.y2 - start.y1;
    label.x1 = clamp(start.x1 + point.x - start.x, 0, canvas.width - width);
    label.y1 = clamp(start.y1 + point.y - start.y, 0, canvas.height - height);
    label.x2 = label.x1 + width;
    label.y2 = label.y1 + height;
  }}
  draw();
}});

canvas.addEventListener("pointerup", () => {{
  if (action === "new" && selected >= 0) {{
    const label = labels[selected];
    if (label.x2 - label.x1 < 2 || label.y2 - label.y1 < 2) {{
      labels.splice(selected, 1);
      selected = -1;
    }}
  }}
  action = null;
  start = null;
  drawMode = false;
  status.textContent = selected >= 0 ? "Box selected." : "Select or draw a box.";
  updateFields();
  draw();
}});

classId.addEventListener("change", () => {{
  const id = Math.max(0, Number.parseInt(classId.value || "0", 10));
  classId.value = String(id);
  if (selected >= 0) {{
    labels[selected].class_id = id;
    const mapped = data.classNames[String(id)];
    if (mapped) {{
      labels[selected].class_name = mapped;
      className.value = mapped;
    }}
    draw();
  }}
}});

className.addEventListener("change", () => {{
  if (selected >= 0) {{
    labels[selected].class_name = className.value.trim() || `class_${{labels[selected].class_id}}`;
    className.value = labels[selected].class_name;
    draw();
  }}
}});

document.getElementById("draw-box").addEventListener("click", () => {{
  drawMode = true;
  selected = -1;
  updateFields();
  status.textContent = "Drag on the image to create a box.";
  draw();
}});

document.getElementById("delete-box").addEventListener("click", () => {{
  if (selected < 0) return;
  labels.splice(selected, 1);
  selected = Math.min(selected, labels.length - 1);
  status.textContent = "Box deleted. Save to keep this change.";
  updateFields();
  draw();
}});

document.getElementById("reset-boxes").addEventListener("click", () => {{
  labels = structuredClone(initialLabels);
  selected = labels.length ? 0 : -1;
  status.textContent = "Labels reset to their editor starting state.";
  updateFields();
  draw();
}});

async function save(approve) {{
  if (!labels.length && approve && !confirm("Approve this image with zero boxes as a confirmed negative?")) return;
  status.textContent = "Saving corrected ground truth…";
  const response = await fetch(`/api/items/${{data.itemId}}/labels`, {{
    method:"POST",
    headers:{{"Content-Type":"application/json"}},
    body:JSON.stringify({{labels, approve}}),
  }});
  const result = await response.json();
  if (!response.ok) {{
    status.textContent = result.error || "Unable to save corrections.";
    return;
  }}
  const target = new URL(data.returnTo, window.location.origin);
  target.searchParams.set("message", result.message);
  target.hash = `item-${{data.itemId}}`;
  window.location.href = `${{target.pathname}}${{target.search}}${{target.hash}}`;
}}

document.getElementById("save-review").addEventListener("click", () => save(false));
document.getElementById("save-approve").addEventListener("click", () => save(true));
document.addEventListener("keydown", event => {{
  if ((event.key === "Delete" || event.key === "Backspace") &&
      document.activeElement === document.body && selected >= 0) {{
    event.preventDefault();
    document.getElementById("delete-box").click();
  }}
}});

image.addEventListener("load", () => {{
  canvas.width = data.width;
  canvas.height = data.height;
  updateFields();
  draw();
}});
image.addEventListener("error", () => {{
  status.textContent = "The source image could not be loaded.";
}});
image.src = `/media/${{data.itemId}}`;
</script>
</body>
</html>"""
