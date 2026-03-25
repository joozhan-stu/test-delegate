class <lambda>(torch.nn.Module):
    def forward(self):
        arg1_1: "f32[8, 16]"; arg2_1: "f32[16, 16]"; 
    
        arg1_1, arg2_1, = fx_pytree.tree_flatten_spec([], self._in_spec)
        # No stacktrace found for following nodes
        scale: "f32[]" = self.scale
        
         # File: /home/zhanjun/File/TorchDelegate/torch-delegate/examples/torch_compile_hybrid_model/compile_custom_triton.py:33 in forward, code: y = torch.sin(x)
        sin: "f32[8, 16]" = torch.ops.aten.sin.default(arg1_1);  arg1_1 = None
        
         # File: /home/zhanjun/File/TorchDelegate/torch-delegate/examples/torch_compile_hybrid_model/compile_custom_triton.py:34 in forward, code: y = F.gelu(y)
        mul: "f32[8, 16]" = torch.ops.aten.mul.Tensor(sin, 0.5)
        mul_1: "f32[8, 16]" = torch.ops.aten.mul.Tensor(sin, 0.7071067811865476);  sin = None
        erf: "f32[8, 16]" = torch.ops.aten.erf.default(mul_1);  mul_1 = None
        add: "f32[8, 16]" = torch.ops.aten.add.Tensor(erf, 1);  erf = None
        mul_2: "f32[8, 16]" = torch.ops.aten.mul.Tensor(mul, add);  mul = add = None
        
         # File: /home/zhanjun/File/TorchDelegate/torch-delegate/examples/torch_compile_hybrid_model/compile_custom_triton.py:35 in forward, code: y = y + self.scale
        add_1: "f32[8, 16]" = torch.ops.aten.add.Tensor(mul_2, scale);  mul_2 = scale = None
        
         # File: /home/zhanjun/File/TorchDelegate/torch-delegate/examples/torch_compile_hybrid_model/compile_custom_triton.py:41 in forward, code: z = triton_add(y, mm)
        view: "f32[128]" = torch.ops.aten.reshape.default(add_1, [-1])
        
         # File: /home/zhanjun/File/TorchDelegate/torch-delegate/examples/torch_compile_hybrid_model/compile_custom_triton.py:38 in forward, code: mm = torch.mm(y, w)
        mm: "f32[8, 16]" = torch.ops.aten.mm.default(add_1, arg2_1);  arg2_1 = None
        
         # File: /home/zhanjun/File/TorchDelegate/torch-delegate/examples/torch_compile_hybrid_model/compile_custom_triton.py:41 in forward, code: z = triton_add(y, mm)
        view_1: "f32[128]" = torch.ops.aten.reshape.default(mm, [-1]);  mm = None
        empty: "f32[128]" = torch.ops.aten.empty.memory_format([128], dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        permute: "f32[128]" = torch.ops.aten.permute.default(empty, [0]);  empty = None
        
        # No stacktrace found for following nodes
        triton_kernel_wrapper_mutation = torch.ops.higher_order.triton_kernel_wrapper_mutation(kernel_idx = 0, constant_args_idx = 2, grid = [(1, 1, 1)], tma_descriptor_metadata = {}, kwargs = {'x_ptr': view, 'y_ptr': view_1, 'out_ptr': permute, 'n_elements': 128, 'BLOCK_SIZE': 1024});  view = view_1 = triton_kernel_wrapper_mutation = None
        
         # File: /home/zhanjun/File/TorchDelegate/torch-delegate/examples/torch_compile_hybrid_model/compile_custom_triton.py:45 in forward, code: out = tilelang_add(z, y)
        view_3: "f32[8, 16]" = torch.ops.aten.reshape.default(permute, [8, 16]);  permute = None
        tilelang_add: "f32[8, 16]" = torch.ops.demo_kernels.tilelang_add.default(view_3, add_1);  view_3 = None
        
         # File: /home/zhanjun/File/TorchDelegate/torch-delegate/examples/torch_compile_hybrid_model/compile_custom_triton.py:46 in forward, code: out = torch.tanh(out)
        tanh: "f32[8, 16]" = torch.ops.aten.tanh.default(tilelang_add);  tilelang_add = None
        
         # File: /home/zhanjun/File/TorchDelegate/torch-delegate/examples/torch_compile_hybrid_model/compile_custom_triton.py:47 in forward, code: return out + 0.125 * y
        mul_3: "f32[8, 16]" = torch.ops.aten.mul.Tensor(add_1, 0.125);  add_1 = None
        add_2: "f32[8, 16]" = torch.ops.aten.add.Tensor(tanh, mul_3);  tanh = mul_3 = None
        return (add_2,)
        