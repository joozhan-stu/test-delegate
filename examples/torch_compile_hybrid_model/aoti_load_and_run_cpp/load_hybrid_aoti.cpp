#include <dlfcn.h>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

#include <c10/core/Device.h>
#include <torch/torch.h>
#include <torch/csrc/inductor/aoti_package/model_package_loader.h>

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "usage: " << argv[0]
              << " <model.pt2> [custom_op_library.so] [batch_size] [hidden_dim] [device_index]\n";
    return 1;
  }

  const std::string package_path = argv[1];
  const std::string custom_op_library =
      argc > 2 ? argv[2]
               : (std::filesystem::path(argv[0]).parent_path() /
                  "libdemo_kernels_tilelang_stub.so")
                     .string();
  const int64_t batch_size = argc > 3 ? std::stoll(argv[3]) : 32;
  const int64_t hidden_dim = argc > 4 ? std::stoll(argv[4]) : 64;
  const c10::DeviceIndex device_index =
      argc > 5 ? static_cast<c10::DeviceIndex>(std::stoi(argv[5])) : 0;

  const auto tilelang_runtime =
      std::filesystem::path(package_path).replace_extension(".tilelang_add.so");
  if (std::getenv("DEMO_KERNELS_TILELANG_RUNTIME_SO") == nullptr &&
      std::filesystem::exists(tilelang_runtime)) {
    setenv(
        "DEMO_KERNELS_TILELANG_RUNTIME_SO",
        tilelang_runtime.c_str(),
        /*overwrite=*/0);
    std::cout << "tilelang runtime: " << tilelang_runtime << "\n";
  }

  void* handle = dlopen(custom_op_library.c_str(), RTLD_NOW | RTLD_GLOBAL);
  if (handle == nullptr) {
    std::cerr << "failed to load custom op library: " << custom_op_library
              << "\n" << dlerror() << "\n";
    return 2;
  }

  torch::manual_seed(0);
  const auto device = torch::Device(torch::kCUDA, device_index);
  const auto options = torch::TensorOptions().device(device).dtype(torch::kFloat32);

  torch::inductor::AOTIModelPackageLoader loader(
      package_path,
      "model",
      false,
      1,
      device_index);

  auto x = torch::randn({batch_size, hidden_dim}, options);
  auto w = torch::randn({hidden_dim, hidden_dim}, options);

  std::vector<at::Tensor> outputs = loader.run({x, w});
  if (outputs.size() != 1) {
    std::cerr << "expected 1 output, got " << outputs.size() << "\n";
    return 3;
  }

  const auto& out = outputs[0];
  std::cout << "output sizes: " << out.sizes() << "\n";
  std::cout << "output dtype: " << out.dtype() << "\n";
  std::cout << "output device: " << out.device() << "\n";
  return 0;
}
