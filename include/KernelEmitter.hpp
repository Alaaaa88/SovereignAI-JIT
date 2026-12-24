#ifndef SOVEREIGN_JIT_KERNEL_EMITTER_HPP
#define SOVEREIGN_JIT_KERNEL_EMITTER_HPP

#include <cstdint>
#include <vector>

// Hand-emits x86-64 machine code for one small kernel, in two variants:
//
//     void kernel(const float* input, const float* weights,
//                 float* output, std::int64_t size)
//     {
//         for (std::int64_t i = 0; i < size; ++i)
//             output[i] = max(0.0f, input[i] * weights[i]);
//     }
//
// emit_relu_multiply_kernel() is scalar SSE (movss/mulss/maxss), one
// float per iteration, and runs on any x86-64 CPU.
//
// emit_relu_multiply_kernel_avx2() processes eight floats per iteration
// with 256-bit AVX instructions (vmovups/vmulps/vmaxps) and finishes
// the remaining 0-7 elements with a scalar SSE tail. It must only be
// executed when cpu_supports_avx2() is true (see CpuFeatures.hpp); on
// a CPU or OS without AVX2/YMM support it would fault with #UD. No
// AVX-512 instructions are emitted by either variant. Arguments follow
// the System V AMD64 calling convention: rdi=input, rsi=weights,
// rdx=output, rcx=size.
class KernelEmitter {
public:
    static std::vector<std::uint8_t> emit_relu_multiply_kernel();
    static std::vector<std::uint8_t> emit_relu_multiply_kernel_avx2();
};

#endif
