#include "WeightObfuscation.hpp"

#include <cstddef>

void WeightObfuscation::xor_in_place(std::vector<float>& values) {
    auto* bytes = reinterpret_cast<std::uint8_t*>(values.data());
    const std::size_t total_bytes = values.size() * sizeof(float);
    for (std::size_t i = 0; i < total_bytes; ++i) {
        bytes[i] ^= kKeyByte;
    }
}
