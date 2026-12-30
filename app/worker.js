// Runs both networks in the browser. Photos never leave the visitor's device.
const V = "1.31.1", CDN = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${V}/dist/`;
importScripts(CDN + "ort.webgpu.min.js", "logic.js");
ort.env.wasm.wasmPaths = CDN;
ort.env.logLevel = "error";
const W = 640, H = 480, C = 224;
let det, spe, names, sure, ready;

async function bytes(url, tick) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(url + " " + r.status);
  const parts = [], rd = r.body.getReader();
  for (;;) {
    const { done, value } = await rd.read();
    if (done) break;
    parts.push(value); tick(value.length);
  }
  return new Uint8Array(await new Blob(parts).arrayBuffer());
}
async function start() {
  const info = await (await fetch("models/info.json")).json();
  ({ names, sure } = info);
  let got = 0;
  const tick = n => { got += n; postMessage({ type: "load", part: Math.min(1, got / info.bytes) }); };
  const [a, b] = await Promise.all([bytes("models/detector.onnx", tick), bytes("models/species.onnx", tick)]);
  const wasm = { executionProviders: ["wasm"] };
  det = await ort.InferenceSession.create(a, wasm);
  spe = await ort.InferenceSession.create(b, wasm);
}
function canvas(w, h, fill) {
  const c = new OffscreenCanvas(w, h), x = c.getContext("2d", { willReadFrequently: true });
  x.fillStyle = fill; x.fillRect(0, 0, w, h); x.imageSmoothingQuality = "high";
  return x;
}
function planes(x, w, h, out, at, mean, std) {
  const d = x.getImageData(0, 0, w, h).data, n = w * h;
  for (let i = 0; i < n; i++) for (let c = 0; c < 3; c++) out[at + c * n + i] = (d[i * 4 + c] / 255 - mean[c]) / std[c];
}
async function look(bmp) {
  const s = Math.min(W / bmp.width, H / bmp.height), w = Math.round(bmp.width * s), h = Math.round(bmp.height * s);
  const px = (W - w) >> 1, py = (H - h) >> 1, x = canvas(W, H, "rgb(114,114,114)");
  x.drawImage(bmp, px, py, w, h);
  const t = new Float32Array(3 * W * H);
  planes(x, W, H, t, 0, [0, 0, 0], [1, 1, 1]);
  const r = (await det.run({ [det.inputNames[0]]: new ort.Tensor("float32", t, [1, 3, H, W]) }))[det.outputNames[0]];
  const boxes = WWL.decode(r.data, r.dims[2]).map(b => ({ ...b, box: WWL.unpad(b.box, px, py, w, h) }));
  const animals = boxes.filter(b => b.kind === 0), probs = [];
  if (animals.length) {
    const q = new Float32Array(animals.length * 3 * C * C);
    animals.forEach((b, i) => {
      const [cx, cy, half] = WWL.square(b.box, bmp.width, bmp.height), y = canvas(C, C, "#000"), k = C / (2 * half);
      y.drawImage(bmp, (half - cx) * k, (half - cy) * k, bmp.width * k, bmp.height * k);
      planes(y, C, C, q, i * 3 * C * C, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]);
    });
    const p = (await spe.run({ crops: new ort.Tensor("float32", q, [animals.length, 3, C, C]) })).p;
    for (let i = 0; i < animals.length; i++) probs.push([...p.data.slice(i * names.length, (i + 1) * names.length)]);
  }
  return WWL.answer(boxes, probs, names, sure);
}
let line = Promise.resolve();
onmessage = ({ data }) => {
  line = line.then(async () => {
    try { await (ready ||= start()); } catch (e) { ready = null; return postMessage({ type: "broken", id: data.id, why: String(e) }); }
    if (!data.file) return postMessage({ type: "ready" });
    let bmp;
    try { bmp = await createImageBitmap(data.file); } catch { return postMessage({ type: "unreadable", id: data.id }); }
    try { postMessage({ type: "result", id: data.id, result: await look(bmp) }); }
    catch (e) { postMessage({ type: "broken", id: data.id, why: String(e) }); }
    bmp.close();
  });
};
