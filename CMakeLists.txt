cmake_minimum_required(VERSION 3.18)
project(torch_delegate CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# ---------------------------------------------------------------------------
# Find libtorch
#
# Torch_DIR must be specified explicitly (-DTorch_DIR=/path/to/libtorch/share/cmake/Torch).
# Using the Python wheel's libtorch is NOT supported because the wheel's libtorch.so
# exports STL symbols (e.g., std::filesystem::remove_all) which conflict with system
# libstdc++ and cause SIGSEGV at runtime.
# ---------------------------------------------------------------------------
set(Torch_DIR "" CACHE PATH "libtorch CMake config directory (TorchConfig.cmake)")
if(Torch_DIR STREQUAL "")
    message(FATAL_ERROR
        "Torch_DIR must be specified. For example:\n"
        "  cmake -B build -DTorch_DIR=/path/to/libtorch/share/cmake/Torch ...\n\n"
        "Do NOT use the Python wheel's libtorch (from venv/site-packages/torch/lib) —\n"
        "it exports STL symbols that conflict with system libstdc++ and cause crashes."
    )
endif()
find_package(Torch REQUIRED)

# ---------------------------------------------------------------------------
# CANN_ROOT — required; must point to CANN installation with include/ and lib64/
# ---------------------------------------------------------------------------
set(CANN_ROOT "" CACHE PATH "CANN 安装根路径（含 include/ 和 lib64/ 符号链接）")

if(CANN_ROOT STREQUAL "")
    message(FATAL_ERROR
        "CANN_ROOT 未指定。请通过 -DCANN_ROOT=<path> 指定 CANN 安装路径，例如：\n"
        "  cmake -DCANN_ROOT=/path/to/cann/cann ..."
    )
endif()

if(NOT EXISTS "${CANN_ROOT}/include/acl/acl_rt.h")
    message(FATAL_ERROR
        "CANN 头文件未找到：${CANN_ROOT}/include/acl/acl_rt.h\n"
        "请检查 CANN_ROOT 是否正确（应包含 include/acl/ 子目录），"
        "当前值：CANN_ROOT=${CANN_ROOT}"
    )
endif()

# ---------------------------------------------------------------------------
# FetchContent: nlohmann/json
# ---------------------------------------------------------------------------
include(FetchContent)

set(JSON_BuildTests OFF CACHE BOOL "" FORCE)
set(JSON_Install    OFF CACHE BOOL "" FORCE)

FetchContent_Declare(
    nlohmann_json
    GIT_REPOSITORY https://github.com/nlohmann/json.git
    GIT_TAG        v3.11.3
    GIT_SHALLOW    TRUE
)
FetchContent_MakeAvailable(nlohmann_json)

# ---------------------------------------------------------------------------
# FetchContent: GoogleTest
# ---------------------------------------------------------------------------
set(BUILD_GMOCK   OFF CACHE BOOL "" FORCE)
set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)

FetchContent_Declare(
    googletest
    GIT_REPOSITORY https://github.com/google/googletest.git
    GIT_TAG        v1.14.0
    GIT_SHALLOW    TRUE
)
FetchContent_MakeAvailable(googletest)

# ---------------------------------------------------------------------------
# Common compile/link flags (required for ALL targets)
# ---------------------------------------------------------------------------
option(ENABLE_ASAN "Build with AddressSanitizer" OFF)

set(DELEGATE_COMMON_FLAGS
    -Wall
    -Wextra
    -Werror
)

if(ENABLE_ASAN)
    list(APPEND DELEGATE_COMMON_FLAGS
        -fsanitize=address
        -fno-omit-frame-pointer
    )
endif()

# ---------------------------------------------------------------------------
# Shared library: cann_stub  (libascendcl.so — stub for CI without NPU hardware)
# ---------------------------------------------------------------------------
add_library(cann_stub SHARED
    tests/cpp/cann_stub/ascendcl.cc
)

set_target_properties(cann_stub PROPERTIES
    OUTPUT_NAME "ascendcl"
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/tests/cpp/cann_stub/lib64"
)

target_include_directories(cann_stub PRIVATE
    ${CANN_ROOT}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/cpp/cann_stub
)

target_compile_options(cann_stub PRIVATE ${DELEGATE_COMMON_FLAGS})
target_link_options(cann_stub PRIVATE ${DELEGATE_COMMON_FLAGS})

# ---------------------------------------------------------------------------
# Static library: torch_delegate_partitioner
# ---------------------------------------------------------------------------
add_library(torch_delegate_partitioner STATIC
    csrc/common/epair_archive_reader.cc
    csrc/partitioner/epair_json_parser.cc
    csrc/partitioner/graph_partitioner.cc
    csrc/partitioner/epair_partitioner.cc
)

target_include_directories(torch_delegate_partitioner PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc
)

target_link_libraries(torch_delegate_partitioner PUBLIC
    "${TORCH_LIBRARIES}"
    nlohmann_json::nlohmann_json
)

# Treat warnings as errors; drop -Wpedantic since libtorch headers are not pedantic-clean
target_compile_options(torch_delegate_partitioner PRIVATE
    ${DELEGATE_COMMON_FLAGS}
)
target_link_options(torch_delegate_partitioner PUBLIC
    ${DELEGATE_COMMON_FLAGS}
)
target_link_options(torch_delegate_partitioner PUBLIC
    ${DELEGATE_COMMON_FLAGS}
)

# ---------------------------------------------------------------------------
# Static library: torch_delegate_codegen
# ---------------------------------------------------------------------------
add_library(torch_delegate_codegen STATIC
    csrc/hetero_codegen/hetero_codegen.cc
)
target_include_directories(torch_delegate_codegen PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc
)
target_link_libraries(torch_delegate_codegen PUBLIC
    torch_delegate_partitioner
)
target_compile_options(torch_delegate_codegen PRIVATE ${DELEGATE_COMMON_FLAGS})
target_link_options(torch_delegate_codegen PUBLIC  ${DELEGATE_COMMON_FLAGS})

# ---------------------------------------------------------------------------
# Test executable: torch_delegate_tests
# ---------------------------------------------------------------------------
enable_testing()

# Path to test fixtures directory (generated by gen_fixtures.py)
set(FIXTURES_DIR "${CMAKE_BINARY_DIR}/tests/cpp/fixtures")

add_custom_command(
    OUTPUT
        "${FIXTURES_DIR}/all_npu.epair"
        "${FIXTURES_DIR}/mixed.epair"
        "${FIXTURES_DIR}/all_cpu.epair"
        "${FIXTURES_DIR}/empty_compute.epair"
        "${FIXTURES_DIR}/npu_cpu_npu.epair"
        "${FIXTURES_DIR}/shared_input.epair"
        "${FIXTURES_DIR}/non_adjacent.epair"
        "${FIXTURES_DIR}/no_model_json.epair"
        "${FIXTURES_DIR}/missing_op_type.epair"
    COMMAND python3
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/cpp/gen_fixtures.py"
            "--output-dir" "${FIXTURES_DIR}"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/cpp/gen_fixtures.py"
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    COMMENT "Generating .epair test fixtures -> ${FIXTURES_DIR}"
)

add_custom_target(generate_fixtures ALL
    DEPENDS
        "${FIXTURES_DIR}/all_npu.epair"
        "${FIXTURES_DIR}/mixed.epair"
        "${FIXTURES_DIR}/all_cpu.epair"
        "${FIXTURES_DIR}/empty_compute.epair"
        "${FIXTURES_DIR}/npu_cpu_npu.epair"
        "${FIXTURES_DIR}/shared_input.epair"
        "${FIXTURES_DIR}/non_adjacent.epair"
        "${FIXTURES_DIR}/no_model_json.epair"
        "${FIXTURES_DIR}/missing_op_type.epair"
)

add_executable(torch_delegate_tests
    tests/cpp/test_epair_archive_reader.cc
    tests/cpp/test_epair_json_parser.cc
    tests/cpp/test_graph_partitioner.cc
    tests/cpp/test_epair_partitioner.cc
    tests/cpp/test_cann_stub.cc
    tests/cpp/test_hetero_codegen.cc
)

add_dependencies(torch_delegate_tests generate_fixtures)

target_include_directories(torch_delegate_tests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc
    ${CANN_ROOT}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/cpp/cann_stub
)

get_filename_component(TORCH_LIB_DIR "${TORCH_LIBRARY}" DIRECTORY)
set(CANN_STUB_LIB_DIR "${CMAKE_BINARY_DIR}/tests/cpp/cann_stub/lib64")
# TORCH_INCLUDE_DIRS is a semicolon-separated CMake list; take only the base
# include dir (the first entry) — the torch/csrc/api/include sub-path is
# derived from it in the generated compile command.
list(GET TORCH_INCLUDE_DIRS 0 TORCH_INCLUDE_DIR_FIRST)

target_compile_definitions(torch_delegate_codegen PRIVATE
    TORCH_INCLUDE_DIR="${TORCH_INCLUDE_DIR_FIRST}"
    TORCH_LIB_DIR="${TORCH_LIB_DIR}"
    CANN_ROOT="${CANN_ROOT}"
    CANN_STUB_LIB_DIR="${CANN_STUB_LIB_DIR}"
    ENABLE_ASAN=${ENABLE_ASAN}
)

target_compile_definitions(torch_delegate_tests PRIVATE
    FIXTURES_DIR="${FIXTURES_DIR}"
    TORCH_INCLUDE_DIR="${TORCH_INCLUDE_DIR_FIRST}"
    TORCH_LIB_DIR="${TORCH_LIB_DIR}"
    CANN_ROOT="${CANN_ROOT}"
    CANN_STUB_LIB_DIR="${CANN_STUB_LIB_DIR}"
)

target_link_libraries(torch_delegate_tests PRIVATE
    torch_delegate_partitioner
    torch_delegate_codegen
    cann_stub
    GTest::gtest_main
    dl
)

target_compile_options(torch_delegate_tests PRIVATE
    ${DELEGATE_COMMON_FLAGS}
)
target_link_options(torch_delegate_tests PRIVATE
    ${DELEGATE_COMMON_FLAGS}
)

include(GoogleTest)
gtest_discover_tests(torch_delegate_tests)

add_test(NAME torch_delegate_tests COMMAND torch_delegate_tests)

# Inject LD_LIBRARY_PATH so the stub libascendcl.so is found at runtime
# without requiring manual environment setup before running ctest.
set_tests_properties(torch_delegate_tests PROPERTIES
    ENVIRONMENT "LD_LIBRARY_PATH=${CMAKE_BINARY_DIR}/tests/cpp/cann_stub/lib64:$ENV{LD_LIBRARY_PATH}"
)
