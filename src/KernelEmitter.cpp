#include "KernelEmitter.hpp"

#include <cstdint>
#include <stdexcept>

namespace {

// Appends bytes to the code buffer.
void emit(std::vector<std::uint8_t>& code, std::initializer_list<std::uint8_t> bytes) {
    code.insert(code.end(), bytes);
}

// Patches a previously emitted rel8 jump operand so it targets `target`.
// rel8 is relative to the address of the instruction *after* the jump,
// i.e. operand_position + 1. Computing this instead of hardcoding the
// offset is what keeps the loop correct when instructions change.
void patch_rel8(std::vector<std::uint8_t>& code, std::size_t operand_position,
                std::size_t target) {
    const auto offset = static_cast<std::ptrdiff_t>(target) -
                        static_cast<std::ptrdiff_t>(operand_position + 1);
    if (offset < -128 || offset > 127) {
        throw std::runtime_error("KernelEmitter: rel8 jump target out of range");
    }
    code[operand_position] = static_cast<std::uint8_t>(offset);
}

// Same idea for rel32 jumps (used by the AVX2 kernel, whose loops are
// longer). operand_position is the position of the first operand byte;
// the displacement is relative to operand_position + 4.
void patch_rel32(std::vector<std::uint8_t>& code, std::size_t operand_position,
                 std::size_t target) {
    const auto offset = static_cast<std::ptrdiff_t>(target) -
                        static_cast<std::ptrdiff_t>(operand_position + 4);
    if (offset < INT32_MIN || offset > INT32_MAX) {
        throw std::runtime_error("KernelEmitter: rel32 jump target out of range");
    }
    const auto value = static_cast<std::uint32_t>(static_cast<std::int32_t>(offset));
    for (int i = 0; i < 4; ++i) {
        code[operand_position + static_cast<std::size_t>(i)] =
            static_cast<std::uint8_t>((value >> (8 * i)) & 0xFFu);
    }
}

}  // namespace

std::vector<std::uint8_t> KernelEmitter::emit_relu_multiply_kernel() {
    std::vector<std::uint8_t> code;
    code.reserve(64);

    // Prologue
    emit(code, {0x55});              // push rbp
    emit(code, {0x48, 0x89, 0xE5});  // mov rbp, rsp

    // rax = index = 0
    emit(code, {0x48, 0x31, 0xC0});  // xor rax, rax

    const std::size_t loop_start = code.size();
    // cmp rax, rcx (index vs size). ModRM 0xC8: reg=rcx, r/m=rax.
    // (0xC1 would encode cmp rcx, rax — operands reversed, loop never runs.)
    emit(code, {0x48, 0x39, 0xC8});
    emit(code, {0x7D, 0x00});        // jge done            (patched below)
    const std::size_t jge_operand = code.size() - 1;

    emit(code, {0xF3, 0x0F, 0x10, 0x04, 0x87});  // movss xmm0, [rdi + rax*4]
    emit(code, {0xF3, 0x0F, 0x59, 0x04, 0x86});  // mulss xmm0, [rsi + rax*4]
    emit(code, {0x0F, 0x57, 0xC9});              // xorps xmm1, xmm1    (0.0f)
    emit(code, {0xF3, 0x0F, 0x5F, 0xC1});        // maxss xmm0, xmm1    (ReLU)
    emit(code, {0xF3, 0x0F, 0x11, 0x04, 0x82});  // movss [rdx + rax*4], xmm0
    emit(code, {0x48, 0xFF, 0xC0});              // inc rax
    emit(code, {0xEB, 0x00});                    // jmp loop_start      (patched below)
    const std::size_t jmp_operand = code.size() - 1;

    const std::size_t done = code.size();
    emit(code, {0x5D});  // pop rbp
    emit(code, {0xC3});  // ret

    patch_rel8(code, jge_operand, done);
    patch_rel8(code, jmp_operand, loop_start);
    return code;
}

std::vector<std::uint8_t> KernelEmitter::emit_relu_multiply_kernel_avx2() {
    std::vector<std::uint8_t> code;
    code.reserve(128);

    // Prologue, rax = index = 0, ymm2 = 0.0f in all eight lanes.
    emit(code, {0x55});              // push rbp
    emit(code, {0x48, 0x89, 0xE5});  // mov rbp, rsp
    emit(code, {0x48, 0x31, 0xC0});  // xor rax, rax
    // vxorps ymm2, ymm2, ymm2. 2-byte VEX: C5, then R=1, vvvv holds
    // the one's complement of the source register (~0010 = 1101),
    // L=1 (256-bit), pp=00 -> 1 1101 1 00 = 0xEC; opcode 0x57;
    // ModRM 11 010 010. (0xF4 would name ymm1 as the source and leave
    // ymm2 holding whatever the caller left in it.)
    emit(code, {0xC5, 0xEC, 0x57, 0xD2});

    // Vector loop: while at least 8 elements remain. Comparing the
    // remaining count (size - index) against 8, instead of index + 8
    // against size, cannot overflow and handles size < 8 (and even a
    // non-positive size) by falling straight into the scalar tail.
    const std::size_t vector_loop = code.size();
    emit(code, {0x49, 0x89, 0xC8});        // mov r8, rcx
    emit(code, {0x49, 0x29, 0xC0});        // sub r8, rax   (remaining)
    emit(code, {0x49, 0x83, 0xF8, 0x08});  // cmp r8, 8
    emit(code, {0x0F, 0x8C, 0, 0, 0, 0});  // jl scalar_tail (patched)
    const std::size_t jl_operand = code.size() - 4;

    // Unaligned loads/stores (vmovups): the vectors handed to the
    // kernel carry no 32-byte alignment guarantee, so vmovaps would
    // fault on some inputs. VEX byte 0xFC: R=1, vvvv=~ymm0, L=1, pp=00.
    emit(code, {0xC5, 0xFC, 0x10, 0x04, 0x87});  // vmovups ymm0, [rdi+rax*4]
    emit(code, {0xC5, 0xFC, 0x59, 0x04, 0x86});  // vmulps ymm0, ymm0, [rsi+rax*4]
    emit(code, {0xC5, 0xFC, 0x5F, 0xC2});        // vmaxps ymm0, ymm0, ymm2 (ReLU)
    emit(code, {0xC5, 0xFC, 0x11, 0x04, 0x82});  // vmovups [rdx+rax*4], ymm0
    emit(code, {0x48, 0x83, 0xC0, 0x08});        // add rax, 8
    emit(code, {0xE9, 0, 0, 0, 0});              // jmp vector_loop (patched)
    const std::size_t vector_jmp_operand = code.size() - 4;

    // Scalar tail: the same SSE loop as the scalar kernel, reusing the
    // low lane of ymm2 as 0.0f. Runs 0-7 iterations.
    const std::size_t scalar_tail = code.size();
    emit(code, {0x48, 0x39, 0xC8});              // cmp rax, rcx
    emit(code, {0x0F, 0x8D, 0, 0, 0, 0});        // jge done (patched)
    const std::size_t jge_operand = code.size() - 4;
    emit(code, {0xF3, 0x0F, 0x10, 0x04, 0x87});  // movss xmm0, [rdi+rax*4]
    emit(code, {0xF3, 0x0F, 0x59, 0x04, 0x86});  // mulss xmm0, [rsi+rax*4]
    emit(code, {0xF3, 0x0F, 0x5F, 0xC2});        // maxss xmm0, xmm2 (ReLU)
    emit(code, {0xF3, 0x0F, 0x11, 0x04, 0x82});  // movss [rdx+rax*4], xmm0
    emit(code, {0x48, 0xFF, 0xC0});              // inc rax
    emit(code, {0xE9, 0, 0, 0, 0});              // jmp scalar_tail (patched)
    const std::size_t tail_jmp_operand = code.size() - 4;

    const std::size_t done = code.size();
    // vzeroupper: clear the upper YMM state before returning so the
    // caller does not pay AVX/SSE transition penalties (and so no
    // dirty upper register state leaks across the call).
    emit(code, {0xC5, 0xF8, 0x77});  // vzeroupper
    emit(code, {0x5D});              // pop rbp
    emit(code, {0xC3});              // ret

    patch_rel32(code, jl_operand, scalar_tail);
    patch_rel32(code, vector_jmp_operand, vector_loop);
    patch_rel32(code, jge_operand, done);
    patch_rel32(code, tail_jmp_operand, scalar_tail);
    return code;
}
