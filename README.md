# TorchDelegate

**TorchDelegate** 是一个基于 `torch.export` 的模型部署框架，用于将 `ExportedProgram` 中的不同部分分别交由 **libtorch runtime** 和 **可插拔的 NPU backend** 执行，并生成可在 Python 或 C++ 中加载执行的部署产物。

TorchDelegate 延续了 **AOTI 的 libtorch fallback 机制**：
当某些算子不由设备后端处理时，可直接回退到 libtorch 运行时执行。
在此基础上，TorchDelegate 将设备侧执行从 **Inductor 绑定** 中解耦，使 NPU 子图可以委派给任意 backend（如 GE）。

TorchDelegate 支持两种落盘模式：

* **AOT Package**：在 Python/Torch 上下文中完成切图与最终编译，生成完整部署产物；运行时由 C++ 加载执行，并通过 libtorch runtime 处理 CPU 或 fallback 算子。
* **IR Archive**：先将 `ExportedProgram` 中可由 NPU backend 处理的部分转换为后端 IR（如 AIR），落盘为中间产物（如 `epair`）；目标环境加载后再进行切图、编译和执行，其余部分继续通过 libtorch 调度。

---

## 定位

TorchDelegate 提供了一条与 AOTInductor/AOTI 类似的部署路径，但不再将设备侧编译绑定到 Inductor。
在保留 AOTI 特性和使用方式的前提下，使 NPU 子图可以交由任意 backend（如 GE）处理。

---

## 非目标

TorchDelegate 不负责定义新的通用前端 IR，也不试图替代具体后端编译器。
它关注的是：**基于 `torch.export` 的切分、委派、落盘和执行。**
