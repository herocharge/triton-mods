import os
import torch
import triton.compiler
from triton.compiler import CompiledKernel
from torch._subclasses.fake_tensor import FakeTensorMode
from torch._inductor.compile_fx import compile_fx



# ----------------------------
# Configuration
# ----------------------------
OUT_DIR = "ptx_out"
os.makedirs(OUT_DIR, exist_ok=True)

torch.manual_seed(0)
device = "cuda"


# Disable autotuning noise
os.environ["TORCHINDUCTOR_MAX_AUTOTUNE"] = "0"
os.environ["TORCHINDUCTOR_DISABLE_CUBLAS"] = "1"
os.environ["TORCHINDUCTOR_DISABLE_CUDNN"] = "1"
os.environ["TORCHDYNAMO_VERBOSE"] = "1"

# ----------------------------
# PTX capture hook
# ----------------------------
seen = set()
kernel_idx = 0

orig_compile = triton.compiler.compile

def compile_hook(*args, **kwargs):
    print("[hook] called")
    global kernel_idx
    kernel = orig_compile(*args, **kwargs)

    if not isinstance(kernel, CompiledKernel):
        return kernel

    ptx = kernel.asm.get("ptx")
    if ptx is None:
        return kernel

    # Deduplicate identical PTX
    h = hash(ptx)
    if h in seen:
        return kernel
    seen.add(h)

    fname = f"kernel_{kernel_idx:03d}_{kernel.name}.ptx"
    path = os.path.join(OUT_DIR, fname)

    with open(path, "w") as f:
        f.write(ptx)

    print(f"[PTX] wrote {path}")
    kernel_idx += 1

    return kernel

triton.compiler.compile = compile_hook

# ----------------------------
# Test kernels (Inductor-driven)
# ----------------------------

# @torch.compile(fullgraph=True)
# def elementwise_add(x, y):
#     return x + y

@torch.compile(fullgraph=True)
def elementwise_mul_relu(x, y):
    return torch.relu(x * y)

@torch.compile(fullgraph=True)
def reduce_sum(x):
    return x.sum(dim=-1)

@torch.compile(fullgraph=True)
def softmax_fn(x):
    return torch.softmax(x, dim=-1)

@torch.compile(fullgraph=True)
def layernorm_fn(x, w, b):
    return torch.nn.functional.layer_norm(x, x.shape[-1:], w, b)

@torch.compile(fullgraph=True)
def matmul_fn(a, b):
    return a @ b

# ----------------------------
# Run tests (fixed shapes)
# ----------------------------

def run_all():
    with FakeTensorMode():
        # Elementwise (aligned)
        @torch.compile(fullgraph=True)
        def elementwise_add(x, y):
            return x + y
        print(dir(elementwise_add))
        f_compiled = torch._dynamo.optimize(compile_fx)(elementwise_add)
        print(dir(f_compiled))

        x = torch.randn(1024, device=device)
        y = torch.randn(1024, device=device)
        f_compiled(x, y)

        # # Elementwise (masked / odd)
        # x = torch.randn(1003, device=device)
        # y = torch.randn(1003, device=device)
        # elementwise_mul_relu(x, y)

        # # Reduction
        # x = torch.randn(128, 513, device=device)
        # reduce_sum(x)

        # # Softmax (non power-of-2)
        # x = torch.randn(64, 777, device=device)
        # softmax_fn(x)

        # # LayerNorm
        # x = torch.randn(32, 1024, device=device)
        # w = torch.randn(1024, device=device)
        # b = torch.randn(1024, device=device)
        # layernorm_fn(x, w, b)

        # # Matmul (forces Triton)
        # a = torch.randn(256, 384, device=device)
        # b = torch.randn(384, 128, device=device)
        # matmul_fn(a, b)

if __name__ == "__main__":
    run_all()
    print(f"\nDone. PTX files written to: {OUT_DIR}")
