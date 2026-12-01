# OpenVINO Model Graph Viewer

Inspect the data flow in an OpenVINO IR model before and after a visual transformation. The viewer reads the model's XML and weights, builds a graph of operations and tensor connections, and exports an SVG through a command-line tool or Python API. Edges retain their exact producer and consumer ports, so two operations can share several distinct connections.

Highlight an operation, fold Constant metadata into its consumers, or narrow a large model to the neighbourhood you want to inspect. The transforms act on the graph used for display and leave the source model intact.

## Contents

[Before and after](#before-and-after) · [Quick start](#quick-start) · [Transformation passes](#transformation-passes) · [TinyLlama focus](#tinyllama-focus) · [Architecture](#architecture) · [Edge routing](#edge-routing)

[Extend the viewer](#extend-the-viewer) · [Testing](#testing) · [Benchmarks](#benchmarks) · [Reproduce the model examples](#reproduce-the-model-examples) · [Limitations](#limitations)

## Before and after

A small Split/Add model shows what changes when Constant hiding runs before highlighting.

<table>
  <thead>
    <tr>
      <th scope="col">Original graph</th>
      <th scope="col">After the passes</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center"><a href="examples/svg/split-before.svg"><img src="examples/svg/split-before.svg" alt="Split graph with two Constant nodes and two parallel edges between Split and Add" height="440"></a></td>
      <td align="center"><a href="examples/svg/split-after.svg"><img src="examples/svg/split-after.svg" alt="Split graph with Constants inlined at consumer ports and combine_branches outlined in red" height="440"></a></td>
    </tr>
    <tr>
      <td>The split axis and shared bias are separate Constant nodes. Split outputs 1 and 0 feed inputs 0 and 1 of <code>combine_branches</code>.</td>
      <td>The Constant edges are replaced by dtype and shape annotations at their original inputs. Both bias consumers show ID 3, and <code>combine_branches</code> has a red border.</td>
    </tr>
  </tbody>
</table>

## Quick start

Install Python 3.12 or newer and make sure `dot` is on `PATH`. The native executable comes with [Graphviz](https://graphviz.org/download/).

From the repository root in PowerShell, create a virtual environment and install the project with its test dependencies.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[test]"
dot -V
```

Generate the example IR and render both views.

```powershell
New-Item -ItemType Directory -Force .cache/svg
python -m examples.generate_split_model --output .cache/models/split/split.xml
python -m model_graph_viewer --model .cache/models/split/split.xml --output .cache/svg/split-before.svg
python -m model_graph_viewer --model .cache/models/split/split.xml --output .cache/svg/split-after.svg --pass hide-constants --pass highlight --highlight-name combine_branches
```

Use `--model` for the IR XML and `--output` for the SVG. The output directory must exist. The loader looks for a sibling BIN with the same base name. Use `--weights` for a different file. Run `python -m model_graph_viewer --help` for all options. The installed `model-graph-viewer` command exposes the same interface.

## Transformation passes

Omit `--pass` to see the loaded graph. Repeat it to run passes in the order given. Repeated uses of the same CLI pass share its option values. In Python, each pass instance can have its own configuration.

| Pass | Behaviour |
|---|---|
| `highlight` | Adds a red border to every node whose name exactly matches a `--highlight-name` value. Matching is case-sensitive and includes duplicate names. |
| `hide-constants` | Replaces outgoing Constant edges with dtype and shape annotations on the consumer's original input ports. It fills missing metadata from other edges on the same output, then from the Constant's attributes. When distinct operations share a Constant, each annotation carries the same node ID. A Constant node is removed once it has no visible connections. |
| `focus` | Uses every exact `--focus-node` match as a seed for multi-source breadth-first search. It follows connections in both directions up to `--focus-hops` (default 2), then keeps the original directed edges whose endpoints are both in the retained neighbourhood. |

## TinyLlama focus

Netron 9.3.8 showed a large-graph layout notice for the TinyLlama FP16 IR, and its OpenVINO parser identified 22 query projections across 22 decoder layers. The two-hop view around the first query projection reduces the graph from **1,957 operations and 2,477 connections** after Constant hiding and highlighting to **10 operations and 9 connections**. It shows the normalization and weight-conversion inputs to the projection at their original ports.

[![Two-hop neighbourhood around TinyLlama's first query projection](examples/svg/tinyllama-focus.svg)](examples/svg/tinyllama-focus.svg)

[Full baseline SVG](examples/svg/tinyllama-before.svg) · [Full SVG after Constant hiding and highlighting](examples/svg/tinyllama-after.svg)

## Architecture

```mermaid
flowchart TD
    CLI["CLI (cli.py)"] --> API["Python API (api.py)"]
    Client["Python caller"] --> API
    API -->|"load_graph"| Loader["OpenVINO adapter (openvino_loader.py)"]
    Loader -.->|"reads XML and BIN"| Runtime["OpenVINO Core"]
    Loader -->|"builds"| Graph["Portable graph (graph.py)"]
    Graph --> Passes["Ordered passes (passes.py)"]
    Passes --> Renderer["SVG renderer (renderer.py)"]
    Renderer -->|"lays out DOT"| Dot["Graphviz dot"]
    Dot -->|"large routed graphs"| Router["Edge detours (svg_routing.py)"]
    Dot -->|"other rendering paths"| Outline["Round node corners (renderer.py)"]
    Router --> Outline
    Outline --> Output["SVG file"]
```

The loader assigns graph-local integer IDs independently of operation names. Each edge stores both port indices and available tensor metadata. A consumer input holds one value, expressed as a visible edge or an inline Constant annotation. Unknown rank (`[...]`), unknown dimensions (`?`), bounded dimensions such as `1..8`, and scalars (`[]`) are represented distinctly. The pass runner validates the graph after each in-place transformation.

## Edge routing

The default `--routing routed` mode uses native Graphviz splines on smaller graphs. With at least **512 nodes or 1,500 visible edges**, it uses a bounded Graphviz layout and adjusts obstructed forward edges in the resulting SVG.

1. **Group node boxes into ranks.** Read the SVG bounding boxes and merge overlapping vertical spans into bands. The gaps between bands provide space for horizontal segments.
2. **Detect obstructions.** Clip the straight edge to a candidate box's vertical span and check whether the resulting horizontal interval intersects the box. The endpoints' own boxes are excluded.
3. **Choose lanes greedily.** In each intervening rank, pick the nearest clear vertical lane to the straight path at mid-rank, with two points of clearance from node boxes. Connect lanes in the gaps, rounding bends within those gaps while retaining the source attachment and arrow tip.

| SVG | Directed edges | Edges crossing an unrelated node box, straight | Routed |
|---|---:|---:|---:|
| TinyLlama baseline | 3,789 | 1,553 | 0 |
| TinyLlama transformed | 2,477 | 884 | 0 |
| Deep residual benchmark | 1,348 | 449 | 0 |

Each edge counts once if any segment intersects an unrelated node rectangle inset by two points to exclude border contact. Rounded bends were checked to stay within the gaps between ranks. The `compact` and `routed` outputs preserve the same directed port connections.

Use `--routing compact` for straight edges, or `--routing polyline` to delegate routing to Graphviz at any size. `--timeout SECONDS` sets the positive rendering budget, which defaults to 120 seconds. On timeout, any existing destination SVG stays intact. The CLI returns 2 for invalid arguments and 1 for an execution failure.

## Extend the viewer

A pass needs an `apply(graph: Graph) -> None` method. This example marks nodes with more than one visible consumer after Constant hiding. Run it from the repository root after the quick start.

```python
from collections import defaultdict

from model_graph_viewer.api import apply_passes, load_graph, render_svg
from model_graph_viewer.graph import Graph
from model_graph_viewer.passes import HideConstants


class MarkFanOut:
    def apply(self, graph: Graph) -> None:
        consumers: dict[int, set[int]] = defaultdict(set)
        for edge in graph.edges:
            consumers[edge.from_node].add(edge.to_node)
        for node_id, targets in consumers.items():
            if len(targets) > 1:
                graph.nodes[node_id].visualization.border_color = "darkorange"


graph = load_graph(".cache/models/split/split.xml")
apply_passes(graph, [HideConstants(), MarkFanOut()])
render_svg(graph, ".cache/svg/split-fanout.svg")
```

The Split node is outlined in orange because it feeds two distinct operations. For a single call, `visualize()` combines loading, pass execution, and rendering.

An adapter for a format such as ONNX would convert its operations and tensors into the same `Graph`, assigning unique IDs and resolving each connection to both port indices. It could then use the existing passes and renderer. Exposing it through `load_graph()` and the CLI would require adding format dispatch.

## Testing

**73 automated tests passed** with the tool versions listed below. Run them with `dot` on `PATH`.

```powershell
python -m pytest
```

Unit tests exercise graph invariants and passes on small in-memory graphs. Integration tests serialize small OpenVINO models and run the Python API and CLI through SVG export. Regressions cover reversed parallel ports, dynamic shapes, missing weights, shared Constant metadata, literal Graphviz escapes, rounded node borders, curved detours that preserve port attachments, and preserving an existing output after a timeout. SVG checks inspect structure and coordinates without relying on screenshot matching.

## Benchmarks

Measured on Windows 11 build 26300, Intel Core Ultra 9 185H (22 logical CPUs), and 31.5 GiB RAM, using Python 3.12.10, OpenVINO 2026.4.1, the Graphviz Python package 0.21, and native `dot` 16.1.2. Each time is the median of three sequential wall-clock runs per configuration with local inputs. Timings exclude downloads and Python startup. Transformed runs hide Constants before highlighting.

| Model and passes | Input nodes / edges | SVG nodes / edges | Load and extract (s) | Passes (s) | Render and export (s) | SVG (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| Detector FP16, baseline | 495 / 517 | 495 / 517 | 0.060 | <0.001 | 0.937 | 0.98 |
| Detector FP16, transformed | 495 / 517 | 337 / 359 | 0.049 | 0.001 | 0.895 | 0.72 |
| TinyLlama FP16, baseline | 3,216 / 3,789 | 3,216 / 3,789 | 0.327 | <0.001 | 13.407 | 17.12 |
| TinyLlama FP16, transformed | 3,216 / 3,789 | 1,957 / 2,477 | 0.288 | 0.008 | 8.418 | 13.39 |
| Synthetic layered graph, routed | 5,000 / 5,704 | 5,000 / 5,704 | 0.020 | <0.001 | 3.063 | 7.70 |
| Deep residual graph, routed | 900 / 1,348 | 900 / 1,348 | 0.004 | <0.001 | 8.028 | 22.77 |
| Deep residual graph, compact | 900 / 1,348 | 900 / 1,348 | 0.004 | <0.001 | 6.091 | 1.58 |

Layout and export dominate the TinyLlama run. The 5,000-node synthetic graph has mostly short edges between adjacent layers. The 900-node residual chain has long skips from its first output, so its smaller graph takes longer to lay out. Rounded detours add SVG path commands at each bend. The residual SVG grows from 1.58 MiB in compact mode to 22.77 MiB in routed mode. For synthetic models, the load column measures graph construction.

<details>
<summary>Reproduce the benchmark environment and runs</summary>

Use [Python 3.12.10 for Windows x64](https://www.python.org/downloads/release/python-31210/) and [Graphviz 16.1.2](https://gitlab.com/graphviz/graphviz/-/releases/16.1.2). The renderer requests Arial, as on the reference system.

```powershell
py -3.12 -m venv .cache/benchmark-env
.\.cache\benchmark-env\Scripts\Activate.ps1
python -m pip install pip==26.3
python -m pip install -c examples/benchmark-constraints.txt -e ".[test]"
python -V
dot -V
python -m pip check
```

Check that `dot -V` reports `16.1.2 (20261121.0218)`. Use the checksummed IR files from [the model examples](#reproduce-the-model-examples). Run each benchmark command three times in sequence to compute the medians. Elapsed times vary with machine, file cache, and concurrent load.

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

For the straight-edge TinyLlama comparison, repeat both TinyLlama commands with `--routing compact` and separate output paths.

</details>

## Reproduce the model examples

The detector uses FP16 IR from the [OpenVINO Open Model Zoo 2023.0 release](https://docs.openvino.ai/2024/notebooks/person-tracking-with-output.html#load-model). [Detector baseline SVG](examples/svg/detector-before.svg) · [Detector transformed SVG](examples/svg/detector-after.svg)

TinyLlama uses the published FP16 IR at revision `88a9e6b`. Its BIN is about 2.2 GB. [Pinned TinyLlama files](https://huggingface.co/OpenVINO/TinyLlama-1.1B-Chat-v1.0-fp16-ov/tree/88a9e6b)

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

Compare each download with `Get-FileHash -Algorithm SHA256 <path>`.

| File | SHA-256 |
|---|---|
| Detector XML | `50fff87826a372356b33010a4b8a0676019118ca06d7f78317156bb044426aac` |
| Detector BIN | `11599bdd44bf863d7d1783ed99b2bc406e7d6588ecd5b5ce8381e366cc634914` |
| TinyLlama XML | `86e594d53e12ebe7ea85335828e363e8f550dadb661b99f7b3c2e59b6b604a10` |
| TinyLlama BIN | `f2e830359ae60f25f3aaeea3a5207c5f5dedee0661dad32b9d679a00d6f3068f` |

An alternative export is `optimum-cli export openvino --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 --weight-format fp16 OUTPUT_DIR`. Exporter versions can change topology and names. The checked-in SVGs and benchmark counts use the pinned IR. [Optimum Intel export documentation](https://huggingface.co/docs/optimum-intel/openvino/export)

## Limitations

- The loader represents control-flow operations by their outer ports. A future adapter could expose nested bodies as separate views.
- Large routed graphs put tensor metadata in hover tooltips. Dense paths can still overlap one another, and the detours increase SVG size. Grouping repeated decoder blocks could make the full view easier to navigate.
- The custom router targets forward edges in layered layouts. For feedback edges or overlapping ranks, use native `polyline` within the timeout. Font and Graphviz changes can shift node placement, so compare graph counts, port connections and metadata across environments.
