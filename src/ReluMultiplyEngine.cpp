#include "ReluMultiplyEngine.hpp"

#include <algorithm>
#include <cstdint>
#include <stdexcept>

#include "CpuFeatures.hpp"
#include "KernelEmitter.hpp"
#include "WeightObfuscation.hpp"

namespace {
using KernelFn = void (*)(const float* input, const float* weights,
                          float* output, std::int64_t size);
}  // namespace

ReluMultiplyEngine::ReluMultiplyEngine(std::size_t dimension,
                                       KernelSelection selection)
    : dimension_(dimension),
      selection_(selection),
      kernel_path_(selection == KernelSelection::Avx2 ||
                           (selection == KernelSelection::Auto &&
                            cpu_supports_avx2())
                       ? KernelPath::Avx2
                       : KernelPath::ScalarSse),
      code_page_(4096) {
    if (dimension_ == 0 || dimension_ > kMaxDimension) {
        throw std::invalid_argument(
            "ReluMultiplyEngine: dimension must be in [1, 2^26]");
    }
}

void ReluMultiplyEngine::load_weights(const std::vector<float>& weights) {
    if (loaded_) {
        throw std::logic_error(
            "ReluMultiplyEngine: weights already loaded; the code page is "
            "sealed (RX) and cannot be rewritten");
    }
    if (weights.size() != dimension_) {
        throw std::invalid_argument(
            "ReluMultiplyEngine: weights size must equal the dimension");
    }
    if (selection_ == KernelSelection::Avx2 && !cpu_supports_avx2()) {
        throw std::runtime_error(
            "ReluMultiplyEngine: AVX2 kernel forced, but this CPU/OS "
            "does not support AVX2 with YMM state enabled");
    }
    obfuscated_weights_ = weights;
    WeightObfuscation::xor_in_place(obfuscated_weights_);

    code_page_.write(kernel_path_ == KernelPath::Avx2
                         ? KernelEmitter::emit_relu_multiply_kernel_avx2()
                         : KernelEmitter::emit_relu_multiply_kernel());
    code_page_.make_executable();
    loaded_ = true;
}

std::vector<float> ReluMultiplyEngine::run(const std::vector<float>& input) const {
    if (!loaded_) {
        throw std::logic_error(
            "ReluMultiplyEngine: load_weights() must be called before run()");
    }
    if (input.size() != dimension_) {
        throw std::invalid_argument(
            "ReluMultiplyEngine: input size must equal the dimension");
    }
    // Plaintext copy for the duration of the call. This is exactly why
    // the XOR step is obfuscation, not protection.
    std::vector<float> weights = obfuscated_weights_;
    WeightObfuscation::xor_in_place(weights);

    std::vector<float> output(dimension_, 0.0f);
    const auto kernel = code_page_.function_pointer<KernelFn>();
    kernel(input.data(), weights.data(), output.data(),
           static_cast<std::int64_t>(dimension_));
    return output;
}

std::vector<float> relu_multiply_reference(const std::vector<float>& input,
                                           const std::vector<float>& weights) {
    if (input.size() != weights.size()) {
        throw std::invalid_argument(
            "relu_multiply_reference: input and weights sizes differ");
    }
    std::vector<float> output(input.size(), 0.0f);
    for (std::size_t i = 0; i < input.size(); ++i) {
        output[i] = std::max(0.0f, input[i] * weights[i]);
    }
    return output;
}
