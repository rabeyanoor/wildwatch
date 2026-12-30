"""Export both networks to ONNX for the browser, and check they still agree."""
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxconverter_common import float16

OUT = Path("app/models")
OUT.mkdir(parents=True, exist_ok=True)


def half(src: Path, dst: Path) -> None:
    onnx.save(float16.convert_float_to_float16(onnx.load(src), keep_io_types=True), dst)


def compare(path: Path, x: np.ndarray, want: np.ndarray) -> None:
    s = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    got = s.run(None, {s.get_inputs()[0].name: x})[0]
    print(path.name, f"{path.stat().st_size / 1e6:.1f} MB", got.shape, f"largest difference {np.abs(got - want).max():.4f}")


def detector() -> None:
    from ultralytics import YOLO

    net = YOLO("models/md_sorrel.pt")
    f = Path(net.export(format="onnx", imgsz=(480, 640), opset=17, simplify=True, device="cpu"))
    x = np.random.default_rng(0).random((1, 3, 480, 640), np.float32)
    want = ort.InferenceSession(str(f), providers=["CPUExecutionProvider"]).run(None, {"images": x})[0]
    half(f, OUT / "detector.onnx")
    compare(OUT / "detector.onnx", x, want)


def species() -> None:
    """8-bit weights: a quarter of the size, checked on real crops, not on noise."""
    import json

    from onnxruntime.quantization import QuantType, quantize_dynamic
    from PIL import Image

    from wildwatch.species import PLAIN, restore

    net, names = restore()
    net = torch.nn.Sequential(net.cpu(), torch.nn.Softmax(1)).eval()
    f = Path("models/species_fp32.onnx")
    torch.onnx.export(net, torch.randn(2, 3, 224, 224), f, input_names=["crops"], output_names=["p"], opset_version=17,
                      dynamic_axes={"crops": {0: "n"}, "p": {0: "n"}}, dynamo=False)
    quantize_dynamic(f, OUT / "species.onnx", weight_type=QuantType.QUInt8, per_channel=True, op_types_to_quantize=["MatMul", "Gemm"])
    files = np.random.default_rng(0).choice(sorted(Path("data/crops").glob("*.jpg")), 256, replace=False)
    x = np.stack([PLAIN(Image.open(c).convert("RGB")).numpy() for c in files])
    run = [ort.InferenceSession(str(m), providers=["CPUExecutionProvider"]) for m in (f, OUT / "species.onnx")]
    a, b = (np.concatenate([s.run(None, {"crops": x[i:i + 32]})[0] for i in range(0, 256, 32)]) for s in run)
    print(f"species {(OUT / 'species.onnx').stat().st_size / 1e6:.1f} MB, same answer on {(a.argmax(1) == b.argmax(1)).mean():.3f} of 256 crops, mean difference {np.abs(a - b).mean():.4f}")
    sure = json.loads(Path("models/threshold.json").read_text())["threshold"]
    size = sum((OUT / n).stat().st_size for n in ("detector.onnx", "species.onnx"))
    (OUT / "info.json").write_text(json.dumps(dict(names=names, sure=sure, bytes=size)))


{"detector": detector, "species": species}[sys.argv[1]]()
