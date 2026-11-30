"""Generate the small multi-port and shared-Constant OpenVINO example."""

import argparse
from pathlib import Path

import openvino as ov
from openvino import opset13 as ops


def build_split_model() -> ov.Model:
    """Create a two-output model with parallel edges and shared bias."""
    data = ops.parameter([ov.Dimension(1, 8), 4], ov.Type.f32, name="features")
    axis = ops.constant(1, dtype=ov.Type.i64, name="split_axis")
    split = ops.split(data, axis, 2, name="split_features")
    combined = ops.add(split.output(1), split.output(0), name="combine_branches")
    bias = ops.constant([0.25, -0.25], dtype=ov.Type.f32, name="shared_bias")
    left = ops.add(combined, bias, name="biased_combined")
    right = ops.add(split.output(1), bias, name="biased_branch")
    return ov.Model([left, right], [data], "split_and_shared_bias")


def main() -> None:
    """Serialize the example as adjacent XML and BIN files."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Destination XML")
    options = parser.parse_args()
    if options.output.suffix.lower() != ".xml":
        parser.error("--output must end in .xml.")
    options.output.parent.mkdir(exist_ok=True, parents=True)
    ov.serialize(build_split_model(), options.output)


if __name__ == "__main__":
    main()
