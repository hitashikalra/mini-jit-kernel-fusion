import operator
import pytest
import torch
import torch.nn as nn
from mini_jit_fusion import FusionError

class Pointwise(nn.Module):
    def forward(self, x, y):
        return torch.relu((x + y) * 0.5)

def test_fx_graph_traces_supported_ops():
    gm = torch.fx.symbolic_trace(Pointwise())
    assert any(n.op == "call_function" and n.target in (operator.add, torch.add) for n in gm.graph.nodes)

def test_rejects_unsupported_graph():
    class Bad(nn.Module):
        def forward(self, x):
            return torch.sum(x)
    from mini_jit_fusion.compiler import _emit
    with pytest.raises(FusionError, match="unsupported FX function"):
        _emit(torch.fx.symbolic_trace(Bad()))

@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_fused_matches_eager():
    from mini_jit_fusion import compile_fx
    module = Pointwise().cuda()
    x = torch.randn(4096, device="cuda")
    y = torch.randn_like(x)
    actual = compile_fx(module)(x, y)
    torch.testing.assert_close(actual, module(x, y), rtol=1e-4, atol=1e-4)
