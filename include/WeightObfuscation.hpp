#ifndef SOVEREIGN_JIT_WEIGHT_OBFUSCATION_HPP
#define SOVEREIGN_JIT_WEIGHT_OBFUSCATION_HPP

#include <cstdint>
#include <vector>

// Single-byte XOR obfuscation for weight arrays held in memory.
//
// Threat model, stated plainly: this is NOT encryption and provides no
// confidentiality against any real attacker. The key is a fixed byte in
// the binary, and the engine keeps a plaintext copy while it runs. All
// this does is keep the stored bytes from being recognizable as floats
// in a casual memory dump. If weights ever need real protection, that
// requires actual cryptography and key management, which this project
// does not claim to provide.
class WeightObfuscation {
public:
    static constexpr std::uint8_t kKeyByte = 0x5A;

    // XORs every byte of the array with kKeyByte, in place. Applying it
    // twice restores the original values.
    static void xor_in_place(std::vector<float>& values);
};

#endif
