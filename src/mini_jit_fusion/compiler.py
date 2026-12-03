"""Compile a restricted PyTorch FX pointwise graph into one Triton kernel."""
from __future__ import annotations
import operator
from dataclasses import dataclass
from typing import Any
import torch

class FusionError(ValueError):
    """Raised when an FX graph is outside the supported fusion subset."""

_BINARY = {operator.add: "+", torch.add: "+", operator.sub: "-", torch.sub: "-",
           operator.mul: "*", torch.mul: "*", operator.truediv: "/", torch.div: "/"}
_UNARY = {torch.relu: "relu", torch.sigmoid: "sigmoid"}
try:
    import torch.nn.functional as F
    _UNARY[F.gelu] = "gelu"
except Exception:
    pass

@dataclass
class CompiledFusion:
    graph_module: torch.fx.GraphModule
    kernel: Any
    input_count: int
    output_name: str

    def __call__(self, *inputs: torch.Tensor) -> torch.Tensor:
        if len(inputs) != self.input_count:
            raise FusionError(f"expected {self.input_count} inputs, got {len(inputs)}")
        if not inputs:
            raise FusionError("fusion requires at least one tensor input")
        first = inputs[0]
        if not isinstance(first, torch.Tensor) or not first.is_cuda or not first.is_contiguous():
            raise FusionError("inputs must be contiguous CUDA tensors")
        for x in inputs:
            if (not isinstance(x, torch.Tensor) or not x.is_cuda or not x.is_contiguous()
                or x.shape != first.shape or x.dtype != first.dtype):
                raise FusionError("all inputs must have identical shape, dtype, and contiguous layout")
        out = torch.empty_like(first)
        n, block = first.numel(), 256
        self.kernel[(triton_cdiv(n, block),)](*inputs, out, n, BLOCK=block)
        return out

def triton_cdiv(x: int, y: int) -> int:
    return (x + y - 1) // y

def _emit(graph_module: torch.fx.GraphModule):
    placeholders, lines, values = [], [], {}
    for node in graph_module.graph.nodes:
        if node.op == "placeholder":
            name = f"X{len(placeholders)}"
            placeholders.append(name)
            values[node] = name
        elif node.op == "call_function":
            args = [values.get(a) if isinstance(a, torch.fx.Node) else a for a in node.args]
            name, target = f"v{len(values)}", node.target
            if target in _BINARY:
                if len(args) != 2 or not all(isinstance(a, (str, int, float)) for a in args):
                    raise FusionError("binary operators require tensor values or scalar constants")
                lines.append(f"    {name} = {args[0]} {_BINARY[target]} {args[1]}")
            elif target in _UNARY:
                if len(args) != 1 or not isinstance(args[0], str):
                    raise FusionError("unary operators must take one tensor value")
                x, op = args[0], _UNARY[target]
                if op == "relu":
                    expr = f"tl.maximum({x}, 0.0)"
                elif op == "sigmoid":
                    expr = f"1.0 / (1.0 + tl.exp(-{x}))"
                else:
                    expr = f"0.5 * {x} * (1.0 + tl.extra.cuda.libdevice.tanh(0.7978845608 * ({x} + 0.044715 * {x} * {x} * {x})))"
                lines.append(f"    {name} = {expr}")
            else:
                raise FusionError(f"unsupported FX function: {target}")
            values[node] = name
        elif node.op == "output":
            result = node.args[0]
            if not isinstance(result, torch.fx.Node) or result not in values:
                raise FusionError("graph output must be one supported tensor value")
            output = values[result]
        else:
            raise FusionError(f"unsupported FX node type: {node.op}")
    params = ", ".join(placeholders + ["Y", "N", "BLOCK: tl.constexpr"])
    loads = [f"    {p} = tl.load({p} + idx, mask, other=0)" for p in placeholders]
    source = ("import triton\nimport triton.language as tl\n@triton.jit\n"
              f"def fused_kernel({params}):\n"
              "    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)\n"
              "    mask = idx < N\n" + "\n".join(loads) + "\n"
              + "\n".join(lines) + "\n" + f"    tl.store(Y + idx, {output}, mask)\n")
    # Triton inspects the Python source file when wrapping @triton.jit.
    # exec()/notebook-generated functions have no retrievable source file, so
    # materialize the generated module on disk and import it normally.
    import importlib.util
    import tempfile
    import uuid
    import triton  # noqa: F401
    import triton.language as tl  # noqa: F401
    module_name = f"_mini_jit_fused_{uuid.uuid4().hex}"
    temp_dir = tempfile.mkdtemp(prefix="mini_jit_fusion_")
    module_path = __import__("os").path.join(temp_dir, module_name + ".py")
    with open(module_path, "w", encoding="utf-8") as generated:
        generated.write(source)
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise FusionError("could not load generated Triton module")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.fused_kernel, len(placeholders), output

def compile_fx(module: torch.nn.Module) -> CompiledFusion:
    """Trace and compile a supported pointwise module; requires Triton."""
    try:
        import triton  # noqa: F401
    except ImportError as exc:
        raise FusionError("Install the GPU extra: pip install -e '.[gpu]'") from exc
    gm = torch.fx.symbolic_trace(module)
    kernel, count, output = _emit(gm)
    return CompiledFusion(gm, kernel, count, output)

def fused_call(module: torch.nn.Module, *inputs: torch.Tensor) -> torch.Tensor:
    """Compile and execute a supported pointwise module."""
    return compile_fx(module)(*inputs)
