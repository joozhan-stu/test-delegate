
import os
os.environ['TORCH_DEVICE_BACKEND_AUTOLOAD'] = '0'
os.environ['TORCH_COMPILE_DEBUG'] = '1'
os.environ['TORCH_COMPILE_DEBUG_DIR'] = '/home/zhanjun/File/TorchDelegate/torch-delegate/examples/torch_compile_hybrid_model/generated'
os.environ['TORCHINDUCTOR_FORCE_DISABLE_CACHES'] = '1'
os.environ['TORCHINDUCTOR_CACHE_DIR'] = '/tmp/torchinductor_zhanjun/tmpoxqw7um2'
os.environ['TRITON_CACHE_DIR'] = '/tmp/torchinductor_zhanjun/tmpoxqw7um2/triton'

import torch
from torch import tensor, device
import torch.fx as fx
from torch._dynamo.testing import rand_strided
from math import inf
import torch._inductor.inductor_prims

import torch._dynamo.config
import torch._inductor.config
import torch._functorch.config
import torch.fx.experimental._config
torch._dynamo.config.specialize_int = False
torch._dynamo.config.specialize_float = False
torch._dynamo.config.assume_static_by_default = True
torch._dynamo.config.automatic_dynamic_shapes = True
torch._dynamo.config.capture_scalar_outputs = False
torch._dynamo.config.capture_dynamic_output_shape_ops = False
torch._dynamo.config.prefer_deferred_runtime_asserts_over_guards = False
torch._dynamo.config.do_not_emit_runtime_asserts = False
torch._dynamo.config.allow_rnn = False
torch._inductor.config.force_disable_caches = True
torch._inductor.config.cpp_wrapper = True
torch._inductor.config.triton.cudagraphs = False
torch._inductor.config.triton.autotune_cublasLt = False
torch._inductor.config.triton.autotune_at_compile_time = True
torch._inductor.config.triton.unique_kernel_names = True
torch._inductor.config.triton.store_cubin = True
torch._inductor.config.aot_inductor.output_path = 'c4e4bvvv52oi5xgobjfd32rpzmbnrd6srzlca3t6hpezrib3nvqr'
torch._inductor.config.aot_inductor.serialized_in_spec = '[1, {"type": "builtins.tuple", "context": "null", "children_spec": [{"type": "builtins.tuple", "context": "null", "children_spec": [{"type": null, "context": null, "children_spec": []}, {"type": null, "context": null, "children_spec": []}]}, {"type": "builtins.dict", "context": "[]", "children_spec": []}]}]'
torch._inductor.config.aot_inductor.serialized_out_spec = '[1, {"type": null, "context": null, "children_spec": []}]'
torch._inductor.config.aot_inductor.package = True
torch._inductor.config.aot_inductor.package_cpp_only = True
torch._inductor.config.trace.enabled = False
torch._inductor.config.trace.save_real_tensors = False
torch._functorch.config.functionalize_rng_ops = False
torch._functorch.config.fake_tensor_allow_unsafe_data_ptr_access = True
torch._functorch.config.unlift_effect_tokens = False



isolate_fails_code_str = None




# torch version: 2.8.0a0+gitba56102
# torch cuda version: 12.0
# torch git version: ba56102387ef21a3b04b357e5b183d48f0afefc7


# CUDA Info: 
# nvcc: NVIDIA (R) Cuda compiler driver 
# Copyright (c) 2005-2023 NVIDIA Corporation 
# Built on Fri_Jan__6_16:45:21_PST_2023 
# Cuda compilation tools, release 12.0, V12.0.140 
# Build cuda_12.0.r12.0/compiler.32267302_0 

# GPU Hardware Info: 
# NVIDIA RTX A1000 6GB Laptop GPU : 1 


from torch.nn import *
class Repro(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.scale = torch.nn.Parameter(torch.randn([], dtype=torch.float32, device="cuda"))

    
    
    def forward(self):
        arg1_1, arg2_1, = fx_pytree.tree_flatten_spec([], self._in_spec)
        scale = self.scale
        sin = torch.ops.aten.sin.default(arg1_1);  arg1_1 = None
        mul = torch.ops.aten.mul.Tensor(sin, 0.5)
        mul_1 = torch.ops.aten.mul.Tensor(sin, 0.7071067811865476);  sin = None
        erf = torch.ops.aten.erf.default(mul_1);  mul_1 = None
        add = torch.ops.aten.add.Tensor(erf, 1);  erf = None
        mul_2 = torch.ops.aten.mul.Tensor(mul, add);  mul = add = None
        add_1 = torch.ops.aten.add.Tensor(mul_2, scale);  mul_2 = scale = None
        mm = torch.ops.aten.mm.default(add_1, arg2_1);  arg2_1 = None
        view = torch.ops.aten.view.default(add_1, [-1])
        view_1 = torch.ops.aten.view.default(mm, [-1]);  mm = None
        empty = torch.ops.aten.empty.memory_format([128], dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        permute = torch.ops.aten.permute.default(empty, [0]);  empty = None
        triton_kernel_wrapper_functional_proxy = torch.ops.higher_order.triton_kernel_wrapper_functional(kernel_idx = 0, constant_args_idx = 2, grid = [(1, 1, 1)], tma_descriptor_metadata = {}, kwargs = {'x_ptr': view, 'y_ptr': view_1, 'out_ptr': permute, 'n_elements': 128, 'BLOCK_SIZE': 1024}, tensors_to_clone = ['out_ptr']);  view = view_1 = permute = None
        getitem = triton_kernel_wrapper_functional_proxy['out_ptr'];  triton_kernel_wrapper_functional_proxy = None
        view_3 = torch.ops.aten.view.default(getitem, [8, 16]);  getitem = None
        tilelang_add = torch.ops.demo_kernels.tilelang_add.default(view_3, add_1);  view_3 = None
        tanh = torch.ops.aten.tanh.default(tilelang_add);  tilelang_add = None
        mul_3 = torch.ops.aten.mul.Tensor(add_1, 0.125);  add_1 = None
        add_2 = torch.ops.aten.add.Tensor(tanh, mul_3);  tanh = mul_3 = None
        return (add_2,)
        
def load_args(reader):
    buf0 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf0, (8, 16), is_leaf=True)  # arg1_1
    buf1 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf1, (16, 16), is_leaf=True)  # arg2_1
load_args._version = 0
mod = Repro()
if __name__ == '__main__':
    from torch._dynamo.repro.after_aot import run_repro
    with torch.no_grad():
        run_repro(mod, load_args, accuracy=False, command='run', save_dir=None, tracing_mode='real', check_str=None)
        # To run it separately, do 
        # mod, args = run_repro(mod, load_args, accuracy=False, command='get_args', save_dir=None, tracing_mode='real', check_str=None)
        # mod(*args)