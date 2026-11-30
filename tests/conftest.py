import openvino as ov
import pytest
from openvino import opset13 as ops


@pytest.fixture
def split_ir(tmp_path):
    data = ops.parameter([ov.Dimension(1, 8), 4], ov.Type.f32, name="data")
    axis = ops.constant(1, dtype=ov.Type.i64, name="axis")
    split = ops.split(data, axis, 2, name="split")
    add = ops.add(split.output(1), split.output(0), name="sum")
    model = ov.Model([add.output(0), split.output(1)], [data], "test_split")
    xml = tmp_path / "test_split.xml"
    ov.serialize(model, xml)
    return xml
