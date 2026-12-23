#ifndef SOVEREIGN_JIT_RELU_MULTIPLY_ENGINE_HPP
#define SOVEREIGN_JIT_RELU_MULTIPLY_ENGINE_HPP

#include <cstddef>
#include <vector>

#include "JITMemoryManager.hpp"

// Runs one JIT-emitted kernel: output[i] = max(0, input[i] * weights[i]).
//
// This is a single element-wise multiply + ReLU pass. It is one building
// block of a neural-network layer, not a neural network: there is no
// matrix multiplication, no bias, no stacking of layers, and no trained
// model. The value of the project is the machinery around the kernel —
// hand-emitted x86-64 code, W^X page management, and tests that compare
// the emitted code against a plain C++ reference.
//
// Lifecycle: construct with a dimension, load_weights() once (this emits
// the kernel and flips its page to RX), then run() any number of times.
class ReluMultiplyEngine {
public:
    // Upper bound on the dimension, so size arithmetic and the int64
    // kernel argument stay obviously safe.
    static constexpr std::size_t kMaxDimension = std::size_t{1} << 26;

    explicit ReluMultiplyEngine(std::size_t dimension);

    ReluMultiplyEngine(const ReluMultiplyEngine&) = delete;
    ReluMultiplyEngine& operator=(const ReluMultiplyEngine&) = delete;
    ReluMultiplyEngine(ReluMultiplyEngine&&) = delete;
    ReluMultiplyEngine& operator=(ReluMultiplyEngine&&) = delete;

    // Stores an XOR-obfuscated copy of the weights (obfuscation only,
    // see WeightObfuscation) and emits + seals the JIT kernel.
    // weights.size() must equal the dimension. May be called once.
    void load_weights(const std::vector<float>& weights);

    // input.size() must equal the dimension. Returns a new vector.
    std::vector<float> run(const std::vector<float>& input) const;

    std::size_t dimension() const { return dimension_; }
    bool loaded() const { return loaded_; }

private:
    std::size_t dimension_;
    JITMemoryManager code_page_;
    std::vector<float> obfuscated_weights_;
    bool loaded_ = false;
};

// Plain C++ reference implementation. The tests require the JIT kernel
// to match this exactly.
std::vector<float> relu_multiply_reference(const std::vector<float>& input,
                                           const std::vector<float>& weights);

#endif
