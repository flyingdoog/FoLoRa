# Builds npu-gemm-server against a llama.cpp tree; only its ggml/ and vendor/nlohmann/ are used, so a tree with just
# those two directories is enough (the 5090 build uploads a git archive of them).
#   cmake -S . -B build -DLLAMA_DIR=/path/to/llama.cpp [ggml options, e.g. -DGGML_CUDA=ON]
#   cmake --build build -j --target npu-gemm-server
# The Android server is built in the build VM against a packaged ggml (build_android.sh), not with this file.
cmake_minimum_required(VERSION 3.14)
project(npu-gemm CXX C)

set(LLAMA_DIR "" CACHE PATH "llama.cpp source tree (ggml/ and vendor/nlohmann/ are used)")
if (NOT LLAMA_DIR)
    message(FATAL_ERROR "set -DLLAMA_DIR=<llama.cpp source tree>")
endif()

set(GGML_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
add_subdirectory(${LLAMA_DIR}/ggml ggml)

find_package(Threads REQUIRED)
add_executable(npu-gemm-server npu-gemm-server.cpp)
target_include_directories(npu-gemm-server PRIVATE ${LLAMA_DIR}/vendor)
target_link_libraries(npu-gemm-server PRIVATE ggml Threads::Threads)
target_compile_features(npu-gemm-server PRIVATE cxx_std_17)
