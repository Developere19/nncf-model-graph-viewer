# OpenVINO Model Graph Viewer

Inspect an OpenVINO IR model as an SVG from the command line or Python. Each connection retains its producer and consumer ports. You can highlight operations, show Constant metadata at the inputs that use it, or focus on a local neighbourhood. These passes edit the display graph and leave the source model intact.

## Getting Started

Clone the repository and navigate to the project directory:

```powershell
git clone https://github.com/Developere19/nncf-model-graph-viewer.git
cd nncf-model-graph-viewer
```

Install Python 3.12 or newer and put the native [Graphviz](https://graphviz.org/download/) executable `dot` on `PATH`. From the repository root in PowerShell, create a virtual environment and install the project with its test dependencies.

The reference environment uses native Graphviz 16.1.2. Older Graphviz versions may produce different SVG structures and cause some rendering tests to fail.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[test]"
dot -V
python -m model_graph_viewer --help
```

The installed `model-graph-viewer` command exposes the same interface as `python -m model_graph_viewer`.

## Usage Examples

### CLI and Split example

Generate a small Split/Add OpenVINO model and render it before and after applying the two required transformation passes.

#### Step 1: Create the directories

```powershell
New-Item -ItemType Directory -Force .cache/svg, .cache/models/split
```

#### Step 2: Define the model path

```powershell
$split = '.cache/models/split/split.xml'
```

#### Step 3: Generate the Split/Add model

Generate the OpenVINO XML and BIN files using the included model generation script.

```powershell
python -m examples.generate_split_model --output $split
```

#### Step 4: Render the original graph

Generate an SVG without applying any transformation passes.

```powershell
python -m model_graph_viewer --model $split --output .cache/svg/split-before.svg
```

#### Step 5: Render the transformed graph

Apply Constant hiding followed by node highlighting.

```powershell
python -m model_graph_viewer --model $split --output .cache/svg/split-after.svg --pass hide-constants --pass highlight --highlight-name combine_branches
```

#### Step 6: View the generated visualizations

Open both SVG files in your default browser to compare the results.

```powershell
Start-Process .cache/svg/split-before.svg
Start-Process .cache/svg/split-after.svg
```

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
      <td>Constant dtype and shape appear at the original inputs. Both bias consumers show ID 3, and <code>combine_branches</code> has a red border.</td>
    </tr>
  </tbody>
</table>

Pass the IR XML with `--model` and an SVG path in an existing directory with `--output`. The loader looks for a sibling BIN with the same base name. Use `--weights` to specify a different file.

Omit `--pass` for the original graph. Repeat it to set the order. Repeated uses of the same CLI pass share their options.

| Pass | Behaviour |
|---|---|
| `highlight` | Outlines every exact, case-sensitive `--highlight-name` match in red. Repeat the option to select more names. |
| `hide-constants` | Replaces outgoing Constant edges with dtype and shape at the original consumer ports. Missing metadata can come from other edges on the same output or the Constant's attributes. Distinct consumers of a shared Constant display its node ID. A Constant is removed once it has no visible connections. |
| `focus` | Uses all exact `--focus-node` matches as seeds. Keeps nodes within `--focus-hops` (default 2) in either direction and retains directed edges between those nodes. |

The default routing mode is `routed`. Use `--routing compact` for straight edges or `--routing polyline` for native Graphviz polylines at any size. `--timeout SECONDS` sets a positive render budget (default 120 seconds). A timeout preserves any existing destination SVG. The CLI exits with 2 for invalid arguments and 1 for an execution failure.

### Python API

Use the model and output directory from the Split example. Pass instances run in the supplied order and can be configured independently.

```python
from model_graph_viewer.api import visualize
from model_graph_viewer.passes import HideConstants, HighlightNodes

visualize(
    ".cache/models/split/split.xml",
    ".cache/svg/split-python.svg",
    passes=[HideConstants(), HighlightNodes(["combine_branches"])],
)
```

Omit `passes` to export the original graph. Use `load_graph()`, `apply_passes()` and `render_svg()` when you need to inspect or edit the graph between stages.

### Reproduce the pretrained examples

The `person-detection-0202` detector uses FP16 IR from Open Model Zoo 2023.0. TinyLlama-1.1B-Chat-v1.0 uses the published FP16 IR at revision `88a9e6b`. Its BIN is about 2.2 GB. [Detector source](https://docs.openvino.ai/2024/notebooks/person-tracking-with-output.html#load-model) · [Pinned TinyLlama files](https://huggingface.co/OpenVINO/TinyLlama-1.1B-Chat-v1.0-fp16-ov/tree/88a9e6b)

Run the download and rendering commands in the same PowerShell session.

```powershell
New-Item -ItemType Directory -Force -Path .cache/models/person-detection-0202, .cache/models/tinyllama, .cache/svg
$detectorSource = 'https://storage.openvinotoolkit.org/repositories/open_model_zoo/2023.0/models_bin/1/person-detection-0202/FP16'
$llamaSource = 'https://huggingface.co/OpenVINO/TinyLlama-1.1B-Chat-v1.0-fp16-ov/resolve/88a9e6b'
$detector = '.cache/models/person-detection-0202/person-detection-0202.xml'
$llama = '.cache/models/tinyllama/openvino_model.xml'

curl.exe --fail --location --retry 2 "$detectorSource/person-detection-0202.xml" --output $detector
curl.exe --fail --location --retry 2 "$detectorSource/person-detection-0202.bin" --output .cache/models/person-detection-0202/person-detection-0202.bin
curl.exe --fail --location --retry 2 "$llamaSource/openvino_model.xml" --output $llama
curl.exe --fail --location --retry 2 "$llamaSource/openvino_model.bin" --output .cache/models/tinyllama/openvino_model.bin
```

Verify the downloads with `Get-FileHash -Algorithm SHA256 <path>`.

| File | SHA-256 |
|---|---|
| Detector XML | `50fff87826a372356b33010a4b8a0676019118ca06d7f78317156bb044426aac` |
| Detector BIN | `11599bdd44bf863d7d1783ed99b2bc406e7d6588ecd5b5ce8381e366cc634914` |
| TinyLlama XML | `86e594d53e12ebe7ea85335828e363e8f550dadb661b99f7b3c2e59b6b604a10` |
| TinyLlama BIN | `f2e830359ae60f25f3aaeea3a5207c5f5dedee0661dad32b9d679a00d6f3068f` |

```powershell
$projection = '__module.model.layers.0.self_attn.q_proj/ov_ext::linear/MatMul'

python -m model_graph_viewer --model $detector --output .cache/svg/detector-before.svg
python -m model_graph_viewer --model $detector --output .cache/svg/detector-after.svg --pass hide-constants --pass highlight --highlight-name Multiply_8742
python -m model_graph_viewer --model $llama --output .cache/svg/tinyllama-before.svg
python -m model_graph_viewer --model $llama --output .cache/svg/tinyllama-after.svg --pass hide-constants --pass highlight --highlight-name $projection
```

[Detector before](examples/svg/detector-before.svg) · [Detector after](examples/svg/detector-after.svg) · [TinyLlama before](examples/svg/tinyllama-before.svg) · [TinyLlama after](examples/svg/tinyllama-after.svg)

To export TinyLlama yourself, run `optimum-cli export openvino --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 --weight-format fp16 OUTPUT_DIR`. Exporter versions can change topology and names. The checked-in SVGs and benchmark counts use the pinned IR. [Optimum Intel export documentation](https://huggingface.co/docs/optimum-intel/openvino/export)

### Optional TinyLlama focus pass

Netron 9.3.8 showed a large-graph layout notice for this IR. Adding a two-hop focus around the first query projection reduces the transformed graph from **1,957 operations and 2,477 connections** to **10 operations and 9 connections**. The focused view shows the projection's normalization and weight-conversion inputs at their original ports.

```powershell
python -m model_graph_viewer --model $llama --output .cache/svg/tinyllama-focus.svg --pass hide-constants --pass highlight --highlight-name $projection --pass focus --focus-node $projection
```

[![Two-hop neighbourhood around TinyLlama's first query projection](examples/svg/tinyllama-focus.svg)](examples/svg/tinyllama-focus.svg)

## Architecture

```mermaid
flowchart TD
    CLI["CLI (cli.py)"] --> API["Python API (api.py)"]
    Client["Python caller"] --> API
    API --> Loader["OpenVINO adapter (openvino_loader.py)"]
    Loader -.->|"reads XML and BIN"| Runtime["OpenVINO Core"]
    Loader --> Graph["Portable graph (graph.py)"]
    Graph --> Passes["Ordered passes (passes.py)"]
    Passes --> Renderer["SVG renderer (renderer.py)"]
    Renderer --> Dot["Graphviz dot"]
    Dot -->|"large routed graphs"| Router["Edge detours (svg_routing.py)"]
    Dot -->|"other rendering paths"| Outline["Round node corners (renderer.py)"]
    Router --> Outline
    Outline --> Output["SVG file"]
```

Graph-local integer IDs distinguish operations with identical names. Each edge stores both port indices and available tensor metadata. A consumer input holds one value, represented by an edge or an inline Constant annotation. Unknown rank (`[...]`), unknown dimensions (`?`), bounded dimensions (`1..8`) and scalars (`[]`) are distinct. Passes edit the graph in place and the runner validates it after each pass. The focus pass uses multi-source breadth-first search.

For smaller graphs, `routed` uses Graphviz splines. At **512 nodes or 1,500 visible edges**, it uses a bounded Graphviz layout and adjusts obstructed forward edges. The router groups overlapping node bounds into ranks and tests straight edges against unrelated boxes. For each intervening rank, it chooses the clear lane nearest the straight path at mid-rank, with two points of clearance. Bends are rounded in the gaps between ranks, preserving the source attachment and arrow tip.

## Extensibility

Implement `apply(graph: Graph) -> None` and pass an instance to `apply_passes()` or `visualize()`. This example marks nodes with more than one visible consumer after Constant hiding. Run it after the Split example.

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

To support a format such as ONNX, write an adapter that maps operations and tensors to the same `Graph`. Assign unique IDs and resolve both port indices for each connection. The passes and renderer can then be reused. Add format dispatch to `load_graph()` to expose the adapter through the public API and CLI.

## Testing

**73 automated tests passed** with pytest 9.2.0 in the reference Windows environment listed under [Performance](#performance). Run them with `dot` on `PATH`.

```powershell
python -m pytest
```

Unit tests cover graph invariants, parallel port connections, dynamic shapes, shared Constant metadata and pass order on small graphs. Integration tests serialize OpenVINO models and run the Python API and CLI through SVG export. SVG checks cover labels, highlighting, curved detours and port attachments. Error cases include missing weights and preserving an existing output after a timeout.

## Performance

Measured on Windows 11 build 26300, Intel Core Ultra 9 185H (22 logical CPUs), and 31.5 GiB RAM, with Python 3.12.10, OpenVINO 2026.4.1, Graphviz's Python package 0.21, and native `dot` 16.1.2. Each time is the median of three sequential wall-clock runs with local inputs. Times exclude downloads and Python startup. Transformed runs hide Constants before highlighting.

| Model and passes | Input nodes / edges | SVG nodes / edges | Load and extract (s) | Passes (s) | Render and export (s) | SVG (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| Detector FP16, baseline | 495 / 517 | 495 / 517 | 0.060 | <0.001 | 0.937 | 0.98 |
| Detector FP16, transformed | 495 / 517 | 337 / 359 | 0.049 | 0.001 | 0.895 | 0.72 |
| TinyLlama FP16, baseline | 3,216 / 3,789 | 3,216 / 3,789 | 0.327 | <0.001 | 13.407 | 17.12 |
| TinyLlama FP16, transformed | 3,216 / 3,789 | 1,957 / 2,477 | 0.288 | 0.008 | 8.418 | 13.39 |
| Synthetic layered graph, routed | 5,000 / 5,704 | 5,000 / 5,704 | 0.020 | <0.001 | 3.063 | 7.70 |
| Deep residual graph, routed | 900 / 1,348 | 900 / 1,348 | 0.004 | <0.001 | 8.028 | 22.77 |
| Deep residual graph, compact | 900 / 1,348 | 900 / 1,348 | 0.004 | <0.001 | 6.091 | 1.58 |

Layout and export dominate the TinyLlama runs. The 900-node residual graph renders more slowly than the 5,000-node layered graph because of its long skip connections. Rounded detours also add SVG path commands. For generated graphs, the load column measures graph construction.

| SVG | Directed edges | Edges crossing unrelated nodes, compact | Routed |
|---|---:|---:|---:|
| TinyLlama baseline | 3,789 | 1,553 | 0 |
| TinyLlama transformed | 2,477 | 884 | 0 |
| Deep residual benchmark | 1,348 | 449 | 0 |

An edge counts once when it crosses an unrelated node's bounding box inset by two points. Rounded bends stayed in the rank gaps, and both routing modes preserved the same named port connections.

<details>
<summary>Reproduce the benchmark environment and runs</summary>

Use [Python 3.12.10 for Windows x64](https://www.python.org/downloads/release/python-31210/) and [Graphviz 16.1.2](https://gitlab.com/graphviz/graphviz/-/releases/16.1.2). The reference system used Arial.

```powershell
py -3.12 -m venv .cache/benchmark-env
.\.cache\benchmark-env\Scripts\Activate.ps1
python -m pip install pip==26.3
python -m pip install -c examples/benchmark-constraints.txt -e ".[test]"
python -V
dot -V
python -m pip check
```

Check that `dot -V` reports `16.1.2 (20261121.0218)`. Use the [checksummed IR files](#reproduce-the-pretrained-examples) and run each command three times. Elapsed times vary with machine, file cache and concurrent load.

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

## Known Limitations

- Control-flow operations expose only their outer ports. A future adapter could show nested bodies as separate views.
- Large routed graphs show tensor metadata in hover tooltips. Dense edges can overlap and detours increase file size. Grouping repeated decoder blocks could improve navigation.
- The custom router targets forward edges in layered layouts. For feedback edges or overlapping ranks, try `--routing polyline`. Fonts and Graphviz versions can shift placement, so compare graph counts, port connections and metadata across environments.
- Deep graphs with long skip connections may experience slow rendering in native Graphviz spline mode, even when their node and edge counts are below the routing thresholds. Users can select `--routing compact` to reduce layout complexity. A future improvement would be to select the routing strategy based on graph depth and edge span, rather than relying solely on node and edge counts.
