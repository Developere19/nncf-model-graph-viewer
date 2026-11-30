# nncf-model-graph-viewer
An extensible Python tool for visualising OpenVINO neural network graphs using configurable transformation passes and Graphviz.

## Benchmarks

Measured on Windows 11 (build 26300), Intel Core Ultra 9 185H (22 logical CPUs),
31.5 GiB RAM, Python 3.12.10, OpenVINO 2026.4.1, Graphviz Python 0.21, and
Graphviz `dot` 16.1.2. Each row is one wall-clock run with local model files.
Times exclude downloading the model and starting Python. The transformed runs
applied Constant hiding followed by name highlighting.

| Model and passes | Input nodes / edges | SVG nodes / edges | Load and extract (s) | Passes (s) | Render and export (s) | SVG (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| Detector FP16, baseline | 495 / 517 | 495 / 517 | 0.066 | <0.001 | 1.471 | 1.02 |
| Detector FP16, transformed | 495 / 517 | 337 / 359 | 0.061 | 0.001 | 1.178 | 0.74 |
| TinyLlama FP16, baseline | 3,216 / 3,789 | 3,216 / 3,789 | 0.255 | <0.001 | 15.276 | 6.50 |
| TinyLlama FP16, transformed | 3,216 / 3,789 | 1,957 / 2,477 | 0.265 | 0.006 | 9.749 | 4.41 |
| Synthetic layered graph, baseline | 5,000 / 5,704 | 5,000 / 5,704 | 0.011 | <0.001 | 1.575 | 8.08 |

Graphviz dominated the TinyLlama runtime. Its long skip connections span many
ranks, while the larger synthetic graph has mostly short connections between
adjacent layers. That difference explains why node count alone is a poor
predictor of layout time. The synthetic timing in the first stage measures
graph construction from scratch.

```powershell
New-Item -ItemType Directory -Force .cache/benchmarks
$llama = '.cache/models/tinyllama/openvino_model.xml'
$projection = '__module.model.layers.0.self_attn.q_proj/ov_ext::linear/MatMul'
$detector = '.cache/models/person-detection-0202/person-detection-0202.xml'

python -m examples.benchmark --model $llama --output .cache/benchmarks/tinyllama-before.svg
python -m examples.benchmark --model $llama --output .cache/benchmarks/tinyllama-after.svg --hide-constants --highlight-name $projection
python -m examples.benchmark --model $detector --output .cache/benchmarks/detector-before.svg
python -m examples.benchmark --model $detector --output .cache/benchmarks/detector-after.svg --hide-constants --highlight-name Multiply_8742
python -m examples.benchmark --synthetic-nodes 5000 --output .cache/benchmarks/synthetic.svg
```
