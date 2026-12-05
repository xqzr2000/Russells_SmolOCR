import pytest

torch = pytest.importorskip("torch")

from smolocr.model.connector import MergeMLPConnector  # noqa: E402


@pytest.mark.parametrize("lm_hidden", [2048, 960])
def test_connector_shapes(lm_hidden):
    out = MergeMLPConnector(lm_hidden=lm_hidden)(torch.randn(2, 1024, 1152))
    assert out.shape == (2, 256, lm_hidden)
