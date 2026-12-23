#include "KernelEmitter.hpp"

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
