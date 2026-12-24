#include <cmath>
#include <iomanip>
#include <iostream>
#include <vector>

#include "ReluMultiplyEngine.hpp"

// Demo: emits a ReLU-multiply kernel at runtime into a W^X page (AVX2
// where the CPU/OS supports it, scalar SSE otherwise) and checks its
// output against the plain C++ reference.
int main() {
    std::cout << "SovereignAI-JIT — experimental x86-64 JIT kernel emitter\n";
    std::cout << "Kernel: output[i] = max(0, input[i] * weights[i]) "
                 "(W^X code page)\n";

    try {
        const std::vector<float> input = {2.0f, -0.5f, 4.0f, 1.5f, 0.0f, 8.2f,
                                          -1.1f, 3.0f, 0.5f, 1.2f, 6.0f, -2.0f,
                                          1.1f, 0.0f, 10.5f, 5.0f};
        const std::vector<float> weights(input.size(), 0.5f);

        ReluMultiplyEngine engine(input.size());
        engine.load_weights(weights);
        std::cout << "Kernel path selected by CPUID dispatch: "
                  << (engine.kernel_path() == KernelPath::Avx2
                          ? "AVX2 (8 floats/iteration + scalar tail)"
                          : "scalar SSE (1 float/iteration)")
                  << "\n\n";
        const std::vector<float> output = engine.run(input);
        const std::vector<float> expected =
            relu_multiply_reference(input, weights);

        std::cout << std::fixed << std::setprecision(4);
        std::cout << "input    weights  output\n";
        bool match = true;
        for (std::size_t i = 0; i < input.size(); ++i) {
            std::cout << std::setw(7) << input[i] << "  " << std::setw(7)
                      << weights[i] << "  " << std::setw(7) << output[i]
                      << "\n";
            if (output[i] != expected[i]) {
                match = false;
            }
        }
        std::cout << "\nJIT output matches C++ reference: "
                  << (match ? "yes" : "NO") << "\n";
        return match ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << "\n";
        return 1;
    }
}
