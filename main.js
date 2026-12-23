import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { predictInBrowser } from "./browser.js";

const $ = (id) => document.getElementById(id);

const MODELS = [
  { key: "model_a", id: "A", name: "ResNet-18", type: "Whole-cell classifier, from paper 1",
    about: "An 18-layer network with residual shortcuts. We fine-tuned its last layers to answer two questions: is there a crack, and is there a contact defect." },
  { key: "model_b", id: "B", name: "DeepLabv3 ResNet-50", type: "Pixel segmentation, from paper 2",
    about: "Labels every pixel with a defect class using dilated convolutions at several scales, so it also shows where the defect is. Weights are the authors' own." },
  { key: "model_c", id: "C", name: "MobileNetV3", type: "Light classifier, added by us",
    about: "Uses depthwise separable convolutions to cut computation. It is trained the same way as Model A on the same images." },
  { key: "model_d", id: "D", name: "EfficientNet-B0", type: "Scaled classifier, added by us",
    about: "Balances depth, width and resolution with compound scaling. It is trained the same way as Model A on the same images." },
];

const SAMPLES = [
  ["cracked_1.jpg", "crack"],
  ["contact_defect_2.jpg", "contact defect"],
  ["crack_and_contact_2.jpg", "crack and contact defect"],
  ["no_crack_or_contact_1.jpg", "no crack or contact defect"],
];

const card = (model, body) => `<article class="card"><h3>${model.id} · ${model.name}</h3>
  <small>${model.type}</small>${body}</article>`;

// 3D scene: one panel per model
const holder = $("scene");
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(40, 1, 0.1, 200);
camera.position.set(0, 3, 22);
const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
holder.prepend(renderer.domElement);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
scene.add(new THREE.AmbientLight(0xffffff, 1.4), new THREE.DirectionalLight(0xffffff, 2));

function label(message) {
  const canvas = Object.assign(document.createElement("canvas"), { width: 512, height: 80 });
  const ctx = canvas.getContext("2d");
  ctx.fillStyle = "#eaf0fa";
  ctx.font = "600 38px Segoe UI, system-ui";
  ctx.textAlign = "center";
  ctx.fillText(message, 256, 52);
  const map = new THREE.CanvasTexture(canvas);
  map.colorSpace = THREE.SRGBColorSpace;
  const sprite = new THREE.Sprite(new THREE.SpriteMaterial({ map }));
  sprite.scale.set(4.6, 0.72, 1);
  return sprite;
}

const panels = MODELS.map((model, i) => {
  const group = new THREE.Group();
  group.position.x = (i - 1.5) * 4.8;
  group.rotation.y = (1.5 - i) * 0.12;
  const frame = new THREE.Mesh(new THREE.BoxGeometry(4.25, 4.25, 0.25),
    new THREE.MeshStandardMaterial({ color: 0x8290ad, metalness: 0.6, roughness: 0.35 }));
  const cell = new THREE.Mesh(new THREE.PlaneGeometry(4, 4), new THREE.MeshBasicMaterial({ color: 0x1b2540 }));
  cell.position.z = 0.13;
  cell.userData.tip = `${model.name}: ${model.type}`;
  const title = label(`${model.id}: ${model.name}`);
  title.position.y = 2.75;
  group.add(frame, cell, title);
  scene.add(group);
  return { ...model, group, cell };
});

const overlay = new THREE.Mesh(new THREE.PlaneGeometry(4, 4), new THREE.MeshBasicMaterial({ transparent: true }));
overlay.position.z = 0.15;
overlay.visible = false;
panels[1].group.add(overlay);

async function texture(url) {
  const map = await new THREE.TextureLoader().loadAsync(url);
  map.colorSpace = THREE.SRGBColorSpace;
  return map;
}

function setMap(mesh, map) {
  mesh.material.map = map;
  mesh.material.color.set(0xffffff);
  mesh.material.needsUpdate = true;
}

// Results
function row(name, found, value, fraction) {
  const state = found ? "yes" : "no";
  return `<div class="row"><span>${name}</span><div class="track ${state}"><i style="width:${fraction * 100}%"></i></div>
    <span class="${state}">${value}</span></div>`;
}

function resultCard(model, r) {
  const rows = [["Crack", r.cracked, r.crack_probability, r.crack_pixels],
    ["Contact", r.contact_defect, r.contact_probability, r.contact_pixels]].map(([name, found, p, pixels]) =>
    p === undefined
      ? row(name, found, found ? "Found" : "None", Math.min(pixels / 2000, 1))
      : row(name, found, `${found ? "Yes" : "No"} ${(p * 100).toFixed(0)}%`, p));
  return card(model, `${rows.join("")}<div class="row"><span>Time</span><span></span>
    <span>${r.inference_ms.toFixed(0)} ms</span></div>`);
}

async function predictOnServer(file) {
  const { Client, handle_file } = await import("https://cdn.jsdelivr.net/npm/@gradio/client@1.10.0/dist/index.min.js");
  const client = await Client.connect($("api").value.trim());
  return (await client.predict("/predict", { image: handle_file(file) })).data[0];
}

function status(message, error = false) {
  $("status").textContent = message;
  $("status").className = error ? "error" : "";
}

let busy = false;

async function analyse(file, truth) {
  if (busy) return;
  busy = true;
  $("loading").hidden = false;
  overlay.visible = false;
  $("cards").innerHTML = "";
  $("truth").textContent = truth ? `Expert annotation for this sample: ${truth}.` : "";
  status("Analysing...");
  const url = URL.createObjectURL(file);
  try {
    const map = await texture(url);
    panels.forEach((panel) => setMap(panel.cell, map));
    let result;
    try {
      result = await predictOnServer(file);
    } catch {
      status("No server, so running in your browser. The first image downloads 39 MB...");
      result = await predictInBrowser(file);
    }
    $("cards").innerHTML = panels.map((panel) => result[panel.key]
      ? resultCard(panel, result[panel.key])
      : card(panel, "<p>Not available here: this model is too large for the browser and needs the server.</p>")).join("");
    if (result.model_b) {
      setMap(overlay, await texture(result.model_b.overlay));
      overlay.visible = true;
    }
    status(result.model_b ? "Done. Drag to rotate, scroll to zoom, hover for details."
      : "Done. Models A, C and D ran in your browser; model B needs the server.");
  } catch (error) {
    status(`Could not get a result: ${error.message ?? error}`, true);
  } finally {
    URL.revokeObjectURL(url);
    $("loading").hidden = true;
    busy = false;
  }
}

$("file").addEventListener("change", (event) => {
  const [file] = event.target.files;
  if (file) analyse(file);
  event.target.value = "";
});

for (const [name, truth] of SAMPLES) {
  const button = Object.assign(document.createElement("button"), {
    title: truth, innerHTML: `<img src="samples/${name}" alt="Sample cell with ${truth}">`,
  });
  button.addEventListener("click", async () => {
    document.querySelectorAll("#samples button").forEach((b) => b.classList.toggle("active", b === button));
    const blob = await (await fetch(`samples/${name}`)).blob();
    analyse(new File([blob], name, { type: blob.type }), truth);
  });
  $("samples").append(button);
}

const ray = new THREE.Raycaster();
renderer.domElement.addEventListener("pointermove", (event) => {
  const { offsetX: x, offsetY: y } = event;
  const { clientWidth: width, clientHeight: height } = holder;
  ray.setFromCamera(new THREE.Vector2((x / width) * 2 - 1, 1 - (y / height) * 2), camera);
  const hit = ray.intersectObjects(panels.map((panel) => panel.cell))[0]?.object;
  $("tip").hidden = !hit;
  $("tip").textContent = hit?.userData.tip ?? "";
  Object.assign($("tip").style, { left: `${x + 12}px`, top: `${y + 12}px` });
});

function resize() {
  const { clientWidth: width, clientHeight: height } = holder;
  renderer.setSize(width, height);
  camera.aspect = width / height;
  camera.position.setLength(Math.max(12, 29 / camera.aspect));
  camera.updateProjectionMatrix();
}
addEventListener("resize", resize);
resize();

renderer.setAnimationLoop(() => {
  controls.update();
  renderer.render(scene, camera);
});

// Comparison
const percent = (v) => `${(v * 100).toFixed(1)}%`;
const METRICS = [
  ["Crack F1", (m) => m.cracked.f1, percent, Math.max],
  ["Crack balanced accuracy", (m) => m.cracked.balanced_accuracy, percent, Math.max],
  ["Contact defect F1", (m) => m.contact_defect.f1, percent, Math.max],
  ["Contact balanced accuracy", (m) => m.contact_defect.balanced_accuracy, percent, Math.max],
  ["Inference time (CPU)", (m) => m.inference_ms, (v) => `${v} ms`, Math.min],
  ["Model size", (m) => m.size_mb, (v) => `${v} MB`, Math.min],
  ["Parameters", (m) => m.parameters_millions, (v) => `${v} M`, Math.min],
];

async function compare() {
  const metrics = await (await fetch("metrics.json")).json();
  const models = MODELS.filter((model) => metrics[model.key]);
  $("summary").textContent = `${metrics.test_images} test images that no model was trained on. Best values are highlighted.`;
  $("charts").innerHTML = [METRICS[1], METRICS[3], METRICS[4]].map(([name, get, format]) => {
    const top = Math.max(...models.map((model) => get(metrics[model.key])));
    const bars = models.map((model) => {
      const value = get(metrics[model.key]);
      return `<div class="row"><span>${model.id}</span><div class="track"><i style="width:${(value / top) * 100}%"></i></div>
        <span>${format(value)}</span></div>`;
    });
    return `<article class="card"><h3>${name}</h3>${bars.join("")}</article>`;
  }).join("");
  const body = METRICS.map(([name, get, format, pick]) => {
    const best = pick(...models.map((model) => get(metrics[model.key])));
    const cells = models.map((model) => {
      const value = get(metrics[model.key]);
      return `<td class="${value === best ? "best" : ""}">${format(value)}</td>`;
    });
    return `<tr><td>${name}</td>${cells.join("")}</tr>`;
  });
  $("table").innerHTML = `<table><tr><th>Metric</th>${models.map((m) => `<th>${m.id} · ${m.name}</th>`).join("")}</tr>
    ${body.join("")}</table>`;
}

$("about").innerHTML = MODELS.map((model) => card(model, `<p>${model.about}</p>`)).join("");
compare().catch(() => status("metrics.json not found. Run evaluate.py first.", true));
