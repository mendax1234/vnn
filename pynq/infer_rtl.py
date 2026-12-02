import argparse
from pathlib import Path
import time

import numpy as np
from pynq import Overlay, allocate


# Default paths on the KV260; override with command-line arguments.
OVERLAY_PATH = "/home/ubuntu/hdl/cnn_dataflow.xsa"
PARAM_BIN = "/home/ubuntu/weights_q6_10.bin"
CIFAR_BIN = "/home/ubuntu/test_batch.bin"

# Match cnn_dataflow.NUM_IMAGES in the Vivado build.
# Testing one image requires an overlay built with NUM_IMAGES=1.
NUM_IMAGES = 1

IMG_PIXELS = 3 * 32 * 32
NUM_PARAM_WORDS = 288_298

MEAN = np.array([0.4914, 0.4822, 0.4465], dtype=np.float32)
STD = np.array([0.2470, 0.2435, 0.2616], dtype=np.float32)

CLASS_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]


def float_to_q6_10_int16(values: np.ndarray) -> np.ndarray:
    values = np.clip(values, -32.0, 31.9990234375)
    return np.round(values * 1024.0).astype(np.int16)


def find_ip(overlay: Overlay, preferred_name: str, type_fragment: str):
    if hasattr(overlay, preferred_name):
        return getattr(overlay, preferred_name)

    matches = [
        name for name, description in overlay.ip_dict.items()
        if type_fragment.lower() in description.get("type", "").lower()
    ]
    if len(matches) != 1:
        raise RuntimeError(
            f"Could not uniquely find {type_fragment!r}. "
            f"Available IP: {list(overlay.ip_dict)}"
        )
    return getattr(overlay, matches[0])


def print_results(predictions, labels, elapsed_ms):
    num_images = labels.size
    correct = int(np.sum(predictions == labels))
    print(f"\nTop-1 accuracy: {correct}/{num_images} = {100.0 * correct / num_images:.2f}%")
    print(f"Total time:     {elapsed_ms:.1f} ms")
    print(f"Per image:      {elapsed_ms / num_images * 1000:.1f} us")
    print(f"Throughput:     {num_images * 1000 / elapsed_ms:.1f} images/s")
    print(f"\n{'Class':<12}  {'Correct':>7}  {'Total':>7}  {'Accuracy':>8}")
    print("-" * 42)
    for class_id, name in enumerate(CLASS_NAMES):
        mask = labels == class_id
        total = int(mask.sum())
        hits = int((predictions[mask] == class_id).sum())
        accuracy = f"{100.0 * hits / total:.2f}%" if total else "N/A"
        print(f"{name:<12}  {hits:>7}  {total:>7}  {accuracy:>8}")
    invalid = int(np.sum((predictions < 0) | (predictions >= len(CLASS_NAMES))))
    if invalid:
        print(f"\nWARNING: {invalid} predictions out of range 0-9")
    print(f"First 10 predictions: {predictions[:10].tolist()}")
    print(f"First 10 labels:      {labels[:10].tolist()}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the streaming RTL CNN overlay")
    parser.add_argument("--num-images", type=int, default=NUM_IMAGES,
                        help="Must match NUM_IMAGES compiled into the RTL overlay")
    parser.add_argument("--overlay", default=OVERLAY_PATH)
    parser.add_argument("--params", default=PARAM_BIN)
    parser.add_argument("--dataset", default=CIFAR_BIN)
    args = parser.parse_args()
    if not 1 <= args.num_images <= 10000:
        parser.error("--num-images must be between 1 and 10000")
    num_images = args.num_images
    for path in (args.overlay, args.params, args.dataset):
        if not Path(path).is_file():
            raise FileNotFoundError(path)

    print(f"Loading overlay: {args.overlay}", flush=True)
    overlay = Overlay(args.overlay)
    dma = find_ip(overlay, "axi_dma_0", "axi_dma")

    print(f"Loading {NUM_PARAM_WORDS:,} V2 parameter words from {args.params}", flush=True)
    params = np.fromfile(args.params, dtype="<i2")
    if params.size != NUM_PARAM_WORDS:
        raise RuntimeError(
            f"V2 parameter count mismatch: got {params.size}, "
            f"expected {NUM_PARAM_WORDS}"
        )

    raw = np.fromfile(args.dataset, dtype=np.uint8, count=num_images * 3073)
    if raw.size != num_images * 3073:
        raise RuntimeError(
            f"CIFAR file contains only {raw.size // 3073} complete requested records"
        )
    raw = raw.reshape(num_images, 3073)

    labels = raw[:, 0].astype(np.int32)
    pixels = raw[:, 1:].reshape(num_images, 3, 32, 32).astype(np.float32)
    pixels /= 255.0
    pixels = (pixels - MEAN[None, :, None, None]) / STD[None, :, None, None]
    image_words = float_to_q6_10_int16(pixels).reshape(-1)

    full_input = np.concatenate((params, image_words)).astype(np.int16, copy=False)

    in_buf = None
    out_buf = None
    try:
        in_buf = allocate(shape=full_input.shape, dtype=np.int16)
        out_buf = allocate(shape=(num_images,), dtype=np.int16)
        in_buf[:] = full_input
        out_buf[:] = 0
        in_buf.flush()
        out_buf.flush()

        print(f"Prepared {full_input.size:,} input words and {num_images:,} predictions")
        print(f"DMA payloads: MM2S={in_buf.nbytes:,} bytes, "
              f"S2MM={out_buf.nbytes:,} bytes (16-bit prediction words)")
        print("IMPORTANT: --num-images must match the cnn_dataflow NUM_IMAGES "
              "parameter compiled into this overlay.", flush=True)
        start_ns = time.perf_counter_ns()

        # Start the receive DMA before sending input.
        dma.recvchannel.transfer(out_buf)
        # Input starts cnn_dataflow; there is no AXI-Lite start register.
        dma.sendchannel.transfer(in_buf)

        dma.sendchannel.wait()
        dma.recvchannel.wait()
        elapsed_ms = (time.perf_counter_ns() - start_ns) / 1e6

        out_buf.invalidate()
        predictions = np.asarray(out_buf, dtype=np.int16).astype(np.int32)
    finally:
        if in_buf is not None:
            in_buf.freebuffer()
        if out_buf is not None:
            out_buf.freebuffer()

    print_results(predictions, labels, elapsed_ms)


if __name__ == "__main__":
    main()
