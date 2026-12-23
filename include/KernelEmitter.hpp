#ifndef SOVEREIGN_JIT_KERNEL_EMITTER_HPP
#define SOVEREIGN_JIT_KERNEL_EMITTER_HPP

#include <cstdint>
#include <vector>

// Hand-emits x86-64 machine code for one small kernel:
//
//     void kernel(const float* input, const float* weights,
//                 float* output, std::int64_t size)
//     {
//         for (std::int64_t i = 0; i < size; ++i)
//             output[i] = max(0.0f, input[i] * weights[i]);
//     }
//
// The emitted code is scalar SSE (movss/mulss/maxss), one float per
// iteration. No AVX or AVX-512 instructions are emitted. Arguments follow
// the System V AMD64 calling convention: rdi=input, rsi=weights,
// rdx=output, rcx=size.
class KernelEmitter {
public:
    static std::vector<std::uint8_t> emit_relu_multiply_kernel();
};

#endif
