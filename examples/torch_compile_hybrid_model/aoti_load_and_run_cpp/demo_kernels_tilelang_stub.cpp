#include <cstdlib>
#include <mutex>
#include <optional>

#include <dlpack/dlpack.h>

#include <ATen/ATen.h>
#include <ATen/DLConvertor.h>
#include <torch/library.h>

#include <tvm/ffi/extra/module.h>
#include <tvm/ffi/function.h>

namespace {

constexpr const char* kTilelangRuntimeEnv = "DEMO_KERNELS_TILELANG_RUNTIME_SO";

class TilelangRuntimeHandle {
 public:
  bool available() {
    std::call_once(init_once_, &TilelangRuntimeHandle::init, this);
    return available_;
  }

  const tvm::ffi::Function& main() {
    std::call_once(init_once_, &TilelangRuntimeHandle::init, this);
    TORCH_CHECK(
        available_,
        "TileLang runtime is not available. Set ",
        kTilelangRuntimeEnv,
        " to the exported sibling runtime library path.");
    return *main_;
  }

 private:
  void init() {
    const char* runtime_path = std::getenv(kTilelangRuntimeEnv);
    if (runtime_path == nullptr || runtime_path[0] == '\0') {
      available_ = false;
      return;
    }

    module_ = tvm::ffi::Module::LoadFromFile(runtime_path);
    auto maybe_main = (*module_)->GetFunction("main", /*query_imports=*/true);
    if (!maybe_main.has_value()) {
      maybe_main = (*module_)->GetFunction(tvm::ffi::symbol::tvm_ffi_main, /*query_imports=*/true);
    }
    TORCH_CHECK(
        maybe_main.has_value(),
        "Loaded TileLang runtime does not export a callable main entry: ",
        runtime_path);
    main_ = *maybe_main;
    available_ = true;
  }

  std::once_flag init_once_;
  bool available_ = false;
  std::optional<tvm::ffi::Module> module_;
  std::optional<tvm::ffi::Function> main_;
};

TilelangRuntimeHandle& tilelang_runtime() {
  static TilelangRuntimeHandle runtime;
  return runtime;
}

class DLPackHandle {
 public:
  explicit DLPackHandle(const at::Tensor& tensor) : handle_(at::toDLPack(tensor)) {}
  ~DLPackHandle() {
    if (handle_ != nullptr && handle_->deleter != nullptr) {
      handle_->deleter(handle_);
    }
  }

  DLTensor* tensor() const {
    TORCH_CHECK(handle_ != nullptr, "Expected a valid DLPack handle");
    return &handle_->dl_tensor;
  }

 private:
  DLManagedTensor* handle_;
};

at::Tensor tilelang_add_impl(const at::Tensor& x, const at::Tensor& y) {
  TORCH_CHECK(x.sizes() == y.sizes(), "tilelang_add expects identical shapes");
  TORCH_CHECK(x.scalar_type() == y.scalar_type(), "tilelang_add expects identical dtypes");
  TORCH_CHECK(x.device() == y.device(), "tilelang_add expects tensors on the same device");

  if (!x.is_cuda() || x.scalar_type() != at::kFloat) {
    return at::add(x, y);
  }

  if (!tilelang_runtime().available()) {
    return at::add(x, y);
  }

  at::Tensor x_flat = x.contiguous().view({-1});
  at::Tensor y_flat = y.contiguous().view({-1});
  at::Tensor out_flat = at::empty_like(x_flat);

  DLPackHandle x_dl(x_flat);
  DLPackHandle y_dl(y_flat);
  DLPackHandle out_dl(out_flat);
  tilelang_runtime().main()(x_dl.tensor(), y_dl.tensor(), out_dl.tensor());

  return out_flat.view_as(x);
}

} // namespace

TORCH_LIBRARY(demo_kernels, m) {
  m.def("tilelang_add(Tensor x, Tensor y) -> Tensor");
}

TORCH_LIBRARY_IMPL(demo_kernels, CPU, m) {
  m.impl("tilelang_add", tilelang_add_impl);
}

TORCH_LIBRARY_IMPL(demo_kernels, CUDA, m) {
  m.impl("tilelang_add", tilelang_add_impl);
}
