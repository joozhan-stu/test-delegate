#include <dlfcn.h>
#include <fstream>
#include <gtest/gtest.h>
#include <ATen/ATen.h>
#include "partitioner/epair_partitioner.h"
#include "hetero_codegen/hetero_codegen.h"
#include "common/epair_archive_reader.h"
#include "cann_stub_control.h"

using RunFn = void(*)(const at::Tensor*, int64_t, at::Tensor*, int64_t);

TEST(HeteroCodegen, EndToEndAllNpu) {
    cann_stub::Reset();

    // Step 1: Partition
    PartitionedGraph graph = EpairPartitioner::Partition(
        std::string(FIXTURES_DIR) + "/all_npu.epair");
    ASSERT_EQ(graph.execution_units.size(), 1u);

    // Step 2: Codegen + Compile + Package
    std::string output_path = std::string(FIXTURES_DIR) + "/output.epair";
    ASSERT_NO_THROW(HeteroCodegen::EmitAndCompileAndPackage(graph, output_path));

    // Step 3: Extract runner.so from output archive
    EpairArchiveReader reader(output_path);
    ASSERT_TRUE(reader.HasRecord("runner.so"));
    std::string so_bytes = reader.ReadRecord("runner.so");
    std::string so_path = std::string(FIXTURES_DIR) + "/runner.so";
    {
        std::ofstream f(so_path, std::ios::binary);
        f.write(so_bytes.data(), static_cast<std::streamsize>(so_bytes.size()));
    }

    // Step 4: dlopen + dlsym
    void* handle = dlopen(so_path.c_str(), RTLD_NOW);
    ASSERT_NE(handle, nullptr) << "dlopen failed: " << dlerror();
    auto* run_fn = reinterpret_cast<RunFn>(dlsym(handle, "run"));
    ASSERT_NE(run_fn, nullptr) << "dlsym failed: " << dlerror();

    // Step 5: Call run()
    at::Tensor inputs[2] = {at::ones({4, 4}), at::ones({4, 4})};
    at::Tensor output;
    run_fn(inputs, 2, &output, 1);

    // Step 6: Verify output (NPU stub produces zeros_like(x))
    ASSERT_TRUE(output.defined());
    EXPECT_EQ(output.sizes(), inputs[0].sizes());

    // Step 7: Verify CANN stub call accounting
    EXPECT_FALSE(cann_stub::IsInitialized());   // aclFinalize called after run()
    EXPECT_EQ(cann_stub::LiveAllocCount(), 0u); // all aclrtFree paired
    EXPECT_EQ(cann_stub::LiveStreamCount(), 0u);// aclrtDestroyStream paired

    dlclose(handle);
}
