"""Export PyTorch temporal models to ONNX and verify output parity with ONNX Runtime."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch


def export_to_onnx(
    model: torch.nn.Module,
    dest_onnx_path: Path,
    seq_len: int,
    feature_dim: int,
    manifest_metadata: Dict[str, Any],
) -> Path:
    dest_onnx_path = Path(dest_onnx_path)
    dest_onnx_path.parent.mkdir(parents=True, exist_ok=True)

    model_cpu = model.to("cpu").eval()
    dummy = torch.randn(1, seq_len, feature_dim, dtype=torch.float32)

    with torch.no_grad():
        torch_out = model_cpu(dummy).numpy()

    torch.onnx.export(
        model_cpu,
        dummy,
        str(dest_onnx_path),
        export_params=True,
        opset_version=14,
        do_constant_folding=True,
        input_names=["landmark_sequence"],
        output_names=["logits"],
        dynamic_axes={
            "landmark_sequence": {0: "batch_size"},
            "logits": {0: "batch_size"},
        },
        dynamo=False,
    )

    # Verify ONNX Runtime parity
    import onnxruntime as ort

    sess = ort.InferenceSession(str(dest_onnx_path), providers=["CPUExecutionProvider"])
    ort_out = sess.run(None, {"landmark_sequence": dummy.numpy()})[0]
    max_diff = float(np.max(np.abs(torch_out - ort_out)))
    if max_diff > 1e-3:
        raise RuntimeError(f"ONNX numerical parity check failed (max_diff={max_diff:.6f})")

    manifest_path = dest_onnx_path.with_suffix(".manifest.json")
    manifest = dict(manifest_metadata)
    manifest["onnx_max_diff"] = max_diff
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return dest_onnx_path
