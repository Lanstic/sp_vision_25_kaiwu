"""Export the validation-selected checkpoint for the existing OpenVINO parser."""

import argparse
from pathlib import Path

import openvino as ov
import torch
from armor_paths import DATA_ROOT, MODEL_PATH
from model import Deploy, Detector


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DATA_ROOT)
    parser.add_argument("--output", type=Path, default=MODEL_PATH)
    args = parser.parse_args()
    net = Detector()
    ckpt = torch.load(args.root / "best.pt", map_location="cpu", weights_only=True)
    net.load_state_dict(ckpt["model"])
    model = Deploy(net).eval()
    image = torch.zeros(1, 3, 640, 640)
    onnx = args.root / "armor_2027.onnx"
    torch.set_num_threads(4)
    torch.onnx.export(
        model,
        image,
        onnx,
        opset_version=13,
        dynamo=False,
        input_names=["rgb"],
        output_names=["detections"],
    )
    ir = ov.Core().read_model(str(onnx))
    if list(ir.output().shape) != [1, 25600, 22]:
        raise ValueError(f"Unexpected output {ir.output().shape}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    ov.save_model(ir, str(args.output), compress_to_fp16=True)
    print("epoch", ckpt["epoch"], "saved", args.output)


if __name__ == "__main__":
    main()
