cmake_minimum_required(VERSION 3.20 FATAL_ERROR)
project(hybrid_aoti_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Python3 REQUIRED COMPONENTS Interpreter)
find_package(Torch REQUIRED)

set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${TORCH_CXX_FLAGS}")

execute_process(
  COMMAND
    ${Python3_EXECUTABLE}
    -c
    "import pathlib, tilelang, tvm_ffi; print(pathlib.Path(tilelang.__file__).resolve().parent); print(pathlib.Path(tvm_ffi.__file__).resolve().parent)"
  OUTPUT_VARIABLE TILELANG_PY_ROOTS
  OUTPUT_STRIP_TRAILING_WHITESPACE
)
string(REPLACE "\n" ";" TILELANG_PY_ROOTS "${TILELANG_PY_ROOTS}")
list(GET TILELANG_PY_ROOTS 0 TILELANG_PY_ROOT)
list(GET TILELANG_PY_ROOTS 1 TVM_FFI_PY_ROOT)

set(TILELANG_INCLUDE_DIRS
  ${TILELANG_PY_ROOT}/3rdparty/tvm/include
  ${TVM_FFI_PY_ROOT}/include
)
set(TILELANG_LIBRARY_DIRS
  ${TILELANG_PY_ROOT}/lib
  ${TVM_FFI_PY_ROOT}/lib
)

add_library(demo_kernels_tilelang_stub SHARED demo_kernels_tilelang_stub.cpp)
target_include_directories(demo_kernels_tilelang_stub BEFORE PRIVATE ${TILELANG_INCLUDE_DIRS})
target_link_directories(demo_kernels_tilelang_stub PRIVATE ${TILELANG_LIBRARY_DIRS})
target_link_libraries(demo_kernels_tilelang_stub PRIVATE ${TORCH_LIBRARIES} tilelang tvm tvm_ffi dl)
set_target_properties(
  demo_kernels_tilelang_stub
  PROPERTIES
    BUILD_RPATH "${TILELANG_LIBRARY_DIRS}"
)

add_executable(load_hybrid_aoti load_hybrid_aoti.cpp)
target_link_libraries(load_hybrid_aoti PRIVATE ${TORCH_LIBRARIES} dl)
