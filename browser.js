// Runs models A, C and D inside the browser, used when the API server cannot be reached.
import * as ort from "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/ort.wasm.min.mjs";

const KEYS = ["model_a", "model_c", "model_d"];
let sessions; // loaded once, on the first image

async function load() {
  const list = [];
  for (const key of KEYS) list.push(await ort.InferenceSession.create(`models/${key}.onnx`));
  return list;
}

async function pixels(file) {
  const image = await createImageBitmap(file);
  const { width, height } = image;
  const ctx = new OffscreenCanvas(width, height).getContext("2d");
  ctx.drawImage(image, 0, 0);
  const { data } = ctx.getImageData(0, 0, width, height);
  const values = new Float32Array(3 * width * height);
  for (let i = 0; i < width * height; i++) {
    for (let c = 0; c < 3; c++) values[c * width * height + i] = data[4 * i + c];
  }
  return new ort.Tensor("float32", values, [1, 3, height, width]);
}

export async function predictInBrowser(file) {
  sessions ??= load().catch((error) => { sessions = undefined; throw error; });
  const list = await sessions;
  const input = await pixels(file);
  const results = {};
  for (const [i, key] of KEYS.entries()) {
    const start = performance.now();
    const [crack, contact] = (await list[i].run({ pixels: input })).probabilities.data;
    results[key] = {
      cracked: crack > 0.5, contact_defect: contact > 0.5,
      crack_probability: crack, contact_probability: contact,
      inference_ms: performance.now() - start,
    };
  }
  return results;
}
