# OpenVINO Model Graph Viewer

Turn an OpenVINO IR model into a port-aware SVG. Use the original graph to
inspect operations and tensor connections, or apply visualization passes
to highlight nodes, inline Constant metadata, and focus on a local neighborhood.

## Getting started

Install Python 3.12 or newer and [Graphviz](https://graphviz.org/download/).
The Graphviz installer provides the `dot` executable. Make sure its
installation directory is on `PATH`.

From the repository root in PowerShell, create a virtual environment if you
do not have one and confirm that Graphviz is available.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[test]"
dot -V
python -m pytest
```

Generate and visualize a small model.

```powershell
New-Item -ItemType Directory -Force .cache/svg
python -m examples.generate_split_model --output .cache/models/split/split.xml
python -m model_graph_viewer --model .cache/models/split/split.xml --output .cache/svg/split-before.svg
python -m model_graph_viewer --model .cache/models/split/split.xml --output .cache/svg/split-after.svg --pass hide-constants --pass highlight --highlight-name combine_branches
```

Open the two SVGs in a browser. The Split operation sends output 1 to input 0
of `combine_branches` and output 0 to input 1. In the transformed graph, two
consumers display the same shared-bias ID at input 1.

## CLI

`python -m model_graph_viewer --help` shows the available options. An editable
installation also provides the `model-graph-viewer` command.

| Option | Behavior |
|---|---|
| `--model` | Path to an OpenVINO IR XML file. The loader looks for a BIN with the same base name. |
| `--weights` | Optional path to a differently named or located BIN file. |
| `--output` | Destination SVG path. Its parent directory must exist. |
| `--routing` | `routed` (default) avoids unrelated node boxes in large layered graphs. `compact` draws straight edges. `polyline` always uses Graphviz's native routing. |
| `--timeout SECONDS` | Positive time budget for layout, routing, and SVG export (default 120 seconds). |
| `--pass highlight` | Red border on all exact matches. Supply one or more `--highlight-name` values. |
| `--pass hide-constants` | Display Constant dtype and shape at the original consumer input. Add the Constant ID if distinct operations share it. |
| `--pass focus` | Keep nearby operations around one or more exact `--focus-node` values. Set `--focus-hops` to change the default of 2. |

Omit `--pass` for the full graph. Repeat `--pass` to specify the order. Repeated
uses of the same pass on the CLI share that pass's options. The Python API
accepts independently configured pass instances. Argument errors return exit
code 2. Loading, transformation, and rendering errors return exit code 1.
An expired rendering budget leaves any existing destination SVG intact.

## Python API

```python
from model_graph_viewer.api import apply_passes, load_graph, render_svg
from model_graph_viewer.passes import HideConstants, HighlightNodes

graph = load_graph(".cache/models/split/split.xml")
render_svg(graph, ".cache/svg/api-before.svg")
apply_passes(graph, [HideConstants(), HighlightNodes(["combine_branches"])])
render_svg(graph, ".cache/svg/api-after.svg")
```

`visualize(model, output, weights=..., passes=..., routing="routed", timeout=120)`
runs all three stages and returns the output path. The pass pipeline edits
the loaded visualization graph in place. To retain a baseline, render it
first or load another graph.
The source IR and the OpenVINO model remain unchanged.

## Examples

| OpenVINO model | SVGs | What to inspect |
|---|---|---|
| Generated Split with shared bias | [Baseline](examples/svg/split-before.svg) · [Required passes](examples/svg/split-after.svg) | Parallel ports, dynamic dimensions, shared Constants, and red highlighting. |
| Intel person-detection-0202 FP16 | [Baseline](examples/svg/detector-before.svg) · [Required passes](examples/svg/detector-after.svg) | Convolution branches and Constant metadata, with `Multiply_8742` highlighted. |
| TinyLlama-1.1B-Chat-v1.0 FP16 | [Baseline](examples/svg/tinyllama-before.svg) · [Required passes](examples/svg/tinyllama-after.svg) · [Focused view](examples/svg/tinyllama-focus.svg) | The full decoder graph and the neighborhood of its first query projection. |

### Download and reproduce the pretrained examples

The detector uses the FP16 IR from the [OpenVINO Open Model Zoo 2023.0
release](https://docs.openvino.ai/2024/notebooks/person-tracking-with-output.html#load-model).
TinyLlama uses [OpenVINO's published FP16 IR at revision
`88a9e6b`](https://huggingface.co/OpenVINO/TinyLlama-1.1B-Chat-v1.0-fp16-ov/tree/88a9e6b).
Its BIN download is about 2.2 GB.

```powershell
New-Item -ItemType Directory -Force -Path .cache/models/person-detection-0202, .cache/models/tinyllama, .cache/svg
$detectorSource = 'https://storage.openvinotoolkit.org/repositories/open_model_zoo/2023.0/models_bin/1/person-detection-0202/FP16'
$llamaSource = 'https://huggingface.co/OpenVINO/TinyLlama-1.1B-Chat-v1.0-fp16-ov/resolve/88a9e6b'

curl.exe --fail --location --retry 2 "$detectorSource/person-detection-0202.xml" --output .cache/models/person-detection-0202/person-detection-0202.xml
curl.exe --fail --location --retry 2 "$detectorSource/person-detection-0202.bin" --output .cache/models/person-detection-0202/person-detection-0202.bin
curl.exe --fail --location --retry 2 "$llamaSource/openvino_model.xml" --output .cache/models/tinyllama/openvino_model.xml
curl.exe --fail --location --retry 2 "$llamaSource/openvino_model.bin" --output .cache/models/tinyllama/openvino_model.bin

$detector = '.cache/models/person-detection-0202/person-detection-0202.xml'
$llama = '.cache/models/tinyllama/openvino_model.xml'
$projection = '__module.model.layers.0.self_attn.q_proj/ov_ext::linear/MatMul'

python -m model_graph_viewer --model $detector --output .cache/svg/detector-before.svg
python -m model_graph_viewer --model $detector --output .cache/svg/detector-after.svg --pass hide-constants --pass highlight --highlight-name Multiply_8742
python -m model_graph_viewer --model $llama --output .cache/svg/tinyllama-before.svg
python -m model_graph_viewer --model $llama --output .cache/svg/tinyllama-after.svg --pass hide-constants --pass highlight --highlight-name $projection
python -m model_graph_viewer --model $llama --output .cache/svg/tinyllama-focus.svg --pass hide-constants --pass highlight --highlight-name $projection --pass focus --focus-node $projection
```

Compare these SHA-256 values with `Get-FileHash -Algorithm SHA256 <path>`.

| File | SHA-256 |
|---|---|
| Detector XML | `50fff87826a372356b33010a4b8a0676019118ca06d7f78317156bb044426aac` |
| Detector BIN | `11599bdd44bf863d7d1783ed99b2bc406e7d6588ecd5b5ce8381e366cc634914` |
| TinyLlama XML | `86e594d53e12ebe7ea85335828e363e8f550dadb661b99f7b3c2e59b6b604a10` |
| TinyLlama BIN | `f2e830359ae60f25f3aaeea3a5207c5f5dedee0661dad32b9d679a00d6f3068f` |

You can also export the original model with
`optimum-cli export openvino --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 --weight-format fp16 OUTPUT_DIR`.
Exporter versions can change topology and operation names. The checked-in
SVGs and benchmark counts use the published IR revision above.
[Optimum Intel export documentation](https://huggingface.co/docs/optimum-intel/openvino/export)

### TinyLlama in Netron

Netron 9.3.8 showed its large-graph layout notice for this IR. Its OpenVINO
parser exposed 1,964 display operations, including 22 similarly named query
projections across 22 decoder layers. The first projection takes one input from
input-layer normalization and another from a weight `Convert` node.

The [before view](examples/svg/tinyllama-after.svg) contains 1,957 operations
and 2,477 connections after the two required passes. The
[focused view](examples/svg/tinyllama-focus.svg) keeps 10 operations and 9
connections within two hops of the first query projection. That small view
makes it possible to trace the normalization and weight-conversion inputs
while retaining the original port numbers.

## Architecture and extension points

| Location | Responsibility |
|---|---|
| `model_graph_viewer/graph.py` | Portable node, port, tensor metadata, and graph validity rules. |
| `model_graph_viewer/openvino_loader.py` | Read IR and translate OpenVINO operations and output tensors into the graph. |
| `model_graph_viewer/passes.py` | Run graph transformations in user-specified order and validate the graph after each one. |
| `model_graph_viewer/renderer.py` | Map graph data and display metadata to Graphviz and write an SVG. |
| `model_graph_viewer/svg_routing.py` | Detour obstructed forward edges through the gutters between node ranks. |
| `model_graph_viewer/api.py` and `cli.py` | Compose the library stages and turn command-line arguments into pass instances. |
| `tests/` and `examples/` | Offline tests, model generation, benchmark runner, and submission SVGs. |

Names are display and selection data. Nodes have graph-local integer IDs so
operations with duplicate names remain distinct. The loader follows each
operation's input to its producer and records both port indices. Two
connections between the same operations can therefore reach different
inputs and remain separate in the SVG.
Each input can contain one value, represented by either a visible edge
or an inline Constant annotation. Unknown rank (`[...]`), unknown
dimensions (`?`), bounded dimensions, and scalars (`[]`) are distinct.

Constant hiding counts distinct consumers in one edge scan, then filters
edges and adds port-specific annotations in a second scan. It runs in
linear time in the size of the graph. Tensor metadata comes from output
descriptors and Constant payloads are never copied. The focus pass builds
adjacency once and uses multi-source breadth-first search. It preserves
every original edge between retained operations, including parallel edges.
The passes share the mutable graph, which avoids copying the complete graph
between stages.

To extend the pipeline, implement `apply(graph: Graph) -> None` and pass an
instance to `apply_passes` or `visualize`. To add a format, write an adapter
that produces the existing `Graph` from that format's operations, ports, and
metadata, then wire it into the API's model selection. The passes and
renderer can consume the new graph directly.

## Testing

Run `python -m pytest` from the repository root. Tests build small OpenVINO
models locally and require `dot` on `PATH`. Coverage includes malformed IR,
dynamic shape metadata, parallel connections, pass ordering, shared
Constants, output errors, and end-to-end SVG from the Python API and CLI.
SVG tests verify structure, ports, and styles without pixel snapshots.
Regression tests cover an intervening node on a skip connection, literal
Graphviz escape sequences, invalid input assignments, and preservation of an
existing destination after a timeout.

## Benchmarks

### Reference environment

Use the [Windows x64 Python 3.12.10 release](https://www.python.org/downloads/release/python-31210/)
and [Graphviz 16.1.2](https://gitlab.com/graphviz/graphviz/-/releases/16.1.2).
The renderer requests Arial, which is available on the reference Windows
system. Install the pinned Python dependencies in a dedicated environment
from the repository root.

```powershell
py -3.12 -m venv .cache/benchmark-env
.\.cache\benchmark-env\Scripts\Activate.ps1
python -m pip install pip==26.3
python -m pip install -c examples/benchmark-constraints.txt -e ".[test]"
python -V
dot -V
python -m pip check
```

Verify that `python -V` reports `3.12.10` and that `dot -V` reports
`16.1.2 (20261121.0218)`. Use the checksummed IR files from the examples
section. The versions and inputs reproduce the benchmark configuration.
Elapsed times depend on the machine, file cache, and concurrent load.

### Measurements

Measured on Windows 11 (build 26300), Intel Core Ultra 9 185H (22 logical CPUs),
31.5 GiB RAM, Python 3.12.10, OpenVINO 2026.4.1, Graphviz Python 0.21, and
Graphviz `dot` 16.1.2. Each row is one wall-clock run with local model files.
Times exclude downloading the model and starting Python. The transformed runs
applied Constant hiding followed by name highlighting.

| Model and passes | Input nodes / edges | SVG nodes / edges | Load and extract (s) | Passes (s) | Render and export (s) | SVG (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| Detector FP16, baseline | 495 / 517 | 495 / 517 | 0.041 | <0.001 | 0.784 | 1.02 |
| Detector FP16, transformed | 495 / 517 | 337 / 359 | 0.040 | 0.001 | 0.691 | 0.74 |
| TinyLlama FP16, baseline | 3,216 / 3,789 | 3,216 / 3,789 | 0.234 | <0.001 | 10.653 | 10.00 |
| TinyLlama FP16, transformed | 3,216 / 3,789 | 1,957 / 2,477 | 0.250 | 0.006 | 7.237 | 7.39 |
| Synthetic layered graph, routed | 5,000 / 5,704 | 5,000 / 5,704 | 0.013 | <0.001 | 2.116 | 7.82 |
| Deep residual graph, routed | 900 / 1,348 | 900 / 1,348 | 0.003 | <0.001 | 5.018 | 8.80 |
| Deep residual graph, compact | 900 / 1,348 | 900 / 1,348 | 0.003 | <0.001 | 4.689 | 1.68 |

Graphviz dominated the TinyLlama runtime. Its long skip connections span many
ranks, while the larger synthetic graph has mostly short connections between
adjacent layers. That difference explains why node count alone is a poor
predictor of layout time. The synthetic timing in the first stage measures
graph construction from scratch. The deep residual graph has a chain of
900 operations with long skip connections from the first output. Its routed
SVG is larger because detours add path segments.

### Routing verification

| SVG | Edges | Edges passing behind an unrelated node before the fix | After the fix |
|---|---:|---:|---:|
| TinyLlama baseline | 3,789 | 1,553 | 0 |
| TinyLlama transformed | 2,477 | 884 | 0 |
| Deep residual benchmark | 1,348 | 449 (compact mode) | 0 (routed mode) |

These counts use SVG path segments and node rectangles, excluding the source
and destination of each connection. A path counts once if it intersects at
least one unrelated rectangle inset by 2 points, which excludes touches at
the border. The TinyLlama comparison uses the previous straight-line SVGs from
commit `92a0fb9`. The updated SVGs preserve every directed port connection.

### Benchmark commands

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
python -m examples.benchmark --residual-nodes 900 --routing routed --output .cache/benchmarks/residual-routed.svg
python -m examples.benchmark --residual-nodes 900 --routing compact --output .cache/benchmarks/residual-compact.svg
```

## Known limitations

- The loader visualizes top-level OpenVINO IR operations. A control-flow
  operation appears as one node with its exposed ports. Nested bodies are
  outside the current view.
- For graphs with at least 512 nodes or 1,500 visible edges, the default
  renderer uses bounded Graphviz layout and detours obstructed forward
  edges. Tensor metadata appears in hover tooltips. Dense graphs can still
  contain edge-to-edge overlap, and routed SVGs are larger than compact
  ones. Use the focus pass for local inspection.
- The gutter router is designed for forward edges in layered layouts.
  Graphs with feedback edges or overlapping ranks can use `--routing polyline`
  to request complete native Graphviz routing within the configured timeout.
- Graphviz versions and fonts can change node placement. Check graph counts,
  edges, and attributes when reproducing SVGs on another machine.
