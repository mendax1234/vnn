# PYNQ inference

Run on the FPGA board with NumPy and PYNQ installed. Build and copy your overlay
to the board; Vivado block designs, constraints, and overlays are not included.
Run the commands below from the repository root.

## Board paths

| File | Default board path |
| --- | --- |
| RTL overlay | `/home/ubuntu/hdl/cnn_dataflow.xsa` |
| HLS overlay | `/home/ubuntu/hls/cnn_accelerator.xsa` |
| `model/weights_q6_10.bin` | `/home/ubuntu/weights_q6_10.bin` |
| `model/test_batch.bin` | `/home/ubuntu/test_batch.bin` |

Override paths with `--overlay`, `--params`, and `--dataset`. The weights file
must contain 288,298 little-endian int16 words (576,596 bytes).
Both scripts accept `--num-images` from 1 to 10,000.

## HLS inference

```sh
python3 pynq/infer_hls.py --num-images 100
```

The default is 10,000 images. The overlay must expose `num_images` and
`CTRL.AP_START`, with 16-bit AXI-stream input words and output class indices.

Change the `dma` and `ip` assignments in `infer_hls.py` to match your Vivado
instance names. The defaults are `axi_dma_0` and `cnn_accelerator_0`.
For an accelerator named `cnn_v2_accelerator_0`, use:

```python
ip = overlay.cnn_v2_accelerator_0
```

## RTL inference

```sh
python3 pynq/infer_rtl.py --num-images 100
```

`--num-images` must match `cnn_dataflow.NUM_IMAGES` in the Vivado build.
The RTL source defaults to 100; the Python script defaults to 1.
Testing one image requires an overlay built with `NUM_IMAGES=1`.
