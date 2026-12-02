from pynq import Overlay, allocate
import numpy as np
import time
import argparse
from pathlib import Path

# Default paths on the KV260; override with command-line arguments.
OVERLAY_PATH = "/home/ubuntu/hls/cnn_accelerator.xsa"
CIFAR_BIN = "/home/ubuntu/test_batch.bin"
PARAM_BIN = "/home/ubuntu/weights_q6_10.bin"
DEFAULT_NUM_IMAGES = 10000
IMG_PIXELS = 3 * 32 * 32

parser = argparse.ArgumentParser(description="Run the HLS CNN overlay")
parser.add_argument("num_images", nargs="?", type=int, default=None,
                    help="Image count (legacy positional argument)")
parser.add_argument("--num-images", dest="image_count", type=int)
parser.add_argument("--overlay", default=OVERLAY_PATH)
parser.add_argument("--params", default=PARAM_BIN)
parser.add_argument("--dataset", default=CIFAR_BIN)
args = parser.parse_args()
if args.num_images is not None and args.image_count is not None:
    parser.error("Specify image count either positionally or with --num-images")
NUM_IMAGES = (args.image_count if args.image_count is not None else
              args.num_images if args.num_images is not None else DEFAULT_NUM_IMAGES)
if not 1 <= NUM_IMAGES <= 10000:
    parser.error("Image count must be between 1 and 10000")
PARAM_BIN, CIFAR_BIN = args.params, args.dataset
for path in (args.overlay, PARAM_BIN, CIFAR_BIN):
    if not Path(path).is_file():
        raise FileNotFoundError(path)
print(f"Loading overlay: {args.overlay}", flush=True)
overlay = Overlay(args.overlay)
dma = overlay.axi_dma_0
ip = overlay.cnn_accelerator_0

N_W_CONV1 = 32 * 3  * 3 * 3
N_W_CONV2 = 32 * 32 * 3 * 3
N_W_CONV3 = 64 * 32 * 3 * 3
N_W_CONV4 = 64 * 64 * 3 * 3
N_W_CONV5 = 128 * 64 * 3 * 3
N_W_CONV6 = 128 * 128 * 3 * 3
N_W_FC    = 10 * 128

N_B_CONV1 = 32
N_B_CONV2 = 32
N_B_CONV3 = 64
N_B_CONV4 = 64
N_B_CONV5 = 128
N_B_CONV6 = 128
N_B_FC    = 10

NUM_PARAM_WORDS = (
    N_W_CONV1 + N_W_CONV2 + N_W_CONV3 + N_W_CONV4 + N_W_CONV5 + N_W_CONV6 + N_W_FC +
    N_B_CONV1 + N_B_CONV2 + N_B_CONV3 + N_B_CONV4 + N_B_CONV5 + N_B_CONV6 + N_B_FC
)

MEAN = np.array([0.4914, 0.4822, 0.4465], dtype=np.float32)
STD  = np.array([0.2470, 0.2435, 0.2616], dtype=np.float32)

CLASS_NAMES = ["airplane","automobile","bird","cat","deer",
               "dog","frog","horse","ship","truck"]

def float_to_q6_10_int16(arr_f32: np.ndarray) -> np.ndarray:
    """
    Convert float array to signed int16 carrying q6.10 fixed-point bit pattern.
    Clipping range for ap_fixed<16,6> is [-32.0, 31.9990234375].
    """
    clipped = np.clip(arr_f32, -32.0, 31.9990234375)
    scaled  = np.round(clipped * 1024.0).astype(np.int16)
    return scaled

# Read signed Q6.10 weights and biases in hardware load order.
print(f"Loading {NUM_PARAM_WORDS:,} V2 parameter words from {PARAM_BIN}", flush=True)
params = np.fromfile(PARAM_BIN, dtype="<i2")

if params.size != NUM_PARAM_WORDS:
    raise RuntimeError(
        f"Parameter blob size mismatch: got {params.size} words, "
        f"expected {NUM_PARAM_WORDS}"
    )


# CIFAR-10 records contain one label byte followed by 3,072 CHW pixel bytes.
raw = np.fromfile(CIFAR_BIN, dtype=np.uint8, count=NUM_IMAGES * 3073)
if raw.size != NUM_IMAGES * 3073:
    raise RuntimeError(f"CIFAR file contains only {raw.size // 3073} complete requested records")
raw = raw.reshape(NUM_IMAGES, 3073)

labels = raw[:, 0].astype(np.int32)
pixels = raw[:, 1:].reshape(NUM_IMAGES, 3, 32, 32).astype(np.float32) / 255.0

# Use the same per-channel normalization as training.
for c in range(3):
    pixels[:, c, :, :] = (pixels[:, c, :, :] - MEAN[c]) / STD[c]

pixels_q = float_to_q6_10_int16(pixels)

# Keep CHW order to match the HLS input loops.
flat_input = pixels_q.reshape(-1)

expected_img_words = NUM_IMAGES * IMG_PIXELS
if flat_input.size != expected_img_words:
    raise RuntimeError(
        f"Flattened image size mismatch: got {flat_input.size}, "
        f"expected {expected_img_words}"
    )


# The accelerator expects all parameters before the first image.
full_input = np.concatenate([params, flat_input]).astype(np.int16, copy=False)
expected_total_words = NUM_PARAM_WORDS + expected_img_words

if full_input.size != expected_total_words:
    raise RuntimeError(
        f"Total input size mismatch: got {full_input.size}, "
        f"expected {expected_total_words}"
    )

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


in_buf = out_buf = None

try:
    in_buf  = allocate(shape=(full_input.size,), dtype=np.int16)
    out_buf = allocate(shape=(NUM_IMAGES,),      dtype=np.int16)

    in_buf[:]  = full_input
    out_buf[:] = 0

    in_buf.flush()
    out_buf.flush()

    # Set the batch size through AXI-Lite before starting the accelerator.
    ip.write(ip.register_map.num_images.address, NUM_IMAGES)

    dma.recvchannel.stop()
    dma.sendchannel.stop()
    dma.recvchannel.start()
    dma.sendchannel.start()


    print(f"Prepared {full_input.size:,} input words and {NUM_IMAGES:,} predictions")
    print(f"DMA payloads: MM2S={in_buf.nbytes:,} bytes, "
          f"S2MM={out_buf.nbytes:,} bytes (16-bit prediction words)", flush=True)
    start = time.perf_counter_ns()

    # Start the receive DMA before the accelerator can produce output.
    dma.recvchannel.transfer(out_buf)
    ip.register_map.CTRL.AP_START = 1
    dma.sendchannel.transfer(in_buf)

    dma.sendchannel.wait()
    dma.recvchannel.wait()

    end = time.perf_counter_ns()
    elapsed_ms = (end - start) / 1e6

    # Read the DMA results from memory rather than the CPU cache.
    out_buf.invalidate()
    dma.sendchannel.stop()
    dma.recvchannel.stop()

    predictions = out_buf[:].astype(np.int32)

finally:
    if in_buf is not None:
        in_buf.freebuffer()
    if out_buf is not None:
        out_buf.freebuffer()


print_results(predictions, labels, elapsed_ms)
