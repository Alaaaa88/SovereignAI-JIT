cmake_minimum_required(VERSION 3.20)
project(SovereignAI_JIT LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux" OR
   NOT CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
    message(FATAL_ERROR
        "SovereignAI-JIT emits x86-64 machine code and uses POSIX mmap/mprotect; "
        "it requires Linux on x86-64.")
endif()

option(SOVEREIGN_JIT_SANITIZE "Build with AddressSanitizer + UBSan" OFF)

add_library(sovereign_jit_core
    src/KernelEmitter.cpp
    src/CpuFeatures.cpp
    src/JITMemoryManager.cpp
    src/WeightObfuscation.cpp
    src/ReluMultiplyEngine.cpp
)
target_include_directories(sovereign_jit_core PUBLIC include)

# No -mavx* flags: AVX2 appears only in the hand-emitted kernel bytes,
# dispatched at runtime via CPUID, so the host code itself runs on any
# x86-64 CPU.
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(sovereign_jit_core PRIVATE -Wall -Wextra -Wpedantic)
endif()

if(SOVEREIGN_JIT_SANITIZE)
    target_compile_options(sovereign_jit_core PUBLIC
        -fsanitize=address,undefined -fno-omit-frame-pointer)
    target_link_options(sovereign_jit_core PUBLIC
        -fsanitize=address,undefined)
endif()

add_executable(sovereignai-jit src/main.cpp)
target_link_libraries(sovereignai-jit PRIVATE sovereign_jit_core)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(sovereignai-jit PRIVATE -Wall -Wextra -Wpedantic)
endif()

include(CTest)
if(BUILD_TESTING)
    add_executable(test_jit_kernel tests/test_jit_kernel.cpp)
    target_link_libraries(test_jit_kernel PRIVATE sovereign_jit_core)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(test_jit_kernel PRIVATE -Wall -Wextra -Wpedantic)
    endif()
    add_test(NAME jit_kernel COMMAND test_jit_kernel)
endif()
