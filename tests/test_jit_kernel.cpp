// Tests for the JIT-emitted ReLU-multiply kernel and its supporting
// machinery. No test framework: each check prints and counts failures,
// and the process exit code is non-zero if anything failed.

#include <cmath>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <vector>

#include "CpuFeatures.hpp"
#include "JITMemoryManager.hpp"
#include "KernelEmitter.hpp"
#include "ReluMultiplyEngine.hpp"
#include "WeightObfuscation.hpp"

namespace {

int failures = 0;

void check(bool condition, const char* name) {
    std::printf("[%s] %s\n", condition ? "PASS" : "FAIL", name);
    if (!condition) {
        ++failures;
    }
}

template <typename Exception, typename Fn>
bool throws(Fn&& fn) {
    try {
        fn();
    } catch (const Exception&) {
        return true;
    } catch (...) {
        return false;
    }
    return false;
}

// Runs the JIT kernel and the C++ reference on the same data and
// requires exact equality (mulss and float multiplication are both
// IEEE-754 single precision, so results must match bit for bit on
// non-NaN inputs; -0.0 == 0.0 compares equal).
bool matches_reference(const std::vector<float>& input,
                       const std::vector<float>& weights,
                       KernelSelection selection = KernelSelection::Auto) {
    ReluMultiplyEngine engine(input.size(), selection);
    engine.load_weights(weights);
    const std::vector<float> got = engine.run(input);
    const std::vector<float> want = relu_multiply_reference(input, weights);
    if (got.size() != want.size()) {
        return false;
    }
    for (std::size_t i = 0; i < got.size(); ++i) {
        if (got[i] != want[i]) {
            std::printf("  mismatch at %zu: got %f want %f\n", i, got[i],
                        want[i]);
            return false;
        }
    }
    return true;
}

}  // namespace

int main() {
    // --- Kernel correctness vs reference ---
    check(matches_reference({2.0f}, {0.5f}), "size 1, positive");
    check(matches_reference({-2.0f}, {0.5f}), "size 1, negative -> ReLU 0");
    check(matches_reference({0.0f, -0.0f}, {3.0f, 3.0f}), "zeros");
    check(matches_reference({2.0f, -0.5f, 4.0f, 1.5f, 0.0f, 8.2f, -1.1f,
                             3.0f, 0.5f, 1.2f, 6.0f, -2.0f, 1.1f, 0.0f,
                             10.5f, 5.0f},
                            std::vector<float>(16, 0.5f)),
          "size 16 demo vector");
    check(matches_reference({1.0f, -1.0f, 2.0f, -2.0f},
                            {-1.0f, -1.0f, 0.25f, -0.25f}),
          "negative weights");
    check(matches_reference({1e18f, -1e18f, 1e-18f}, {1e18f, 1e18f, 1e18f}),
          "large/small magnitudes (overflow to inf matches reference)");

    {
        std::mt19937 rng(42);
        std::uniform_real_distribution<float> dist(-10.0f, 10.0f);
        for (const std::size_t size : {3u, 17u, 1000u, 100000u}) {
            std::vector<float> input(size), weights(size);
            for (auto& v : input) v = dist(rng);
            for (auto& v : weights) v = dist(rng);
            char name[64];
            std::snprintf(name, sizeof(name), "random size %zu", size);
            check(matches_reference(input, weights), name);
        }
    }

    // Repeated runs on one engine (page stays RX, weights re-derived).
    {
        ReluMultiplyEngine engine(4);
        engine.load_weights({1.0f, 2.0f, 3.0f, 4.0f});
        const auto a = engine.run({1.0f, -1.0f, 1.0f, -1.0f});
        const auto b = engine.run({2.0f, 2.0f, -2.0f, -2.0f});
        check(a == std::vector<float>({1.0f, 0.0f, 3.0f, 0.0f}) &&
                  b == std::vector<float>({2.0f, 4.0f, 0.0f, 0.0f}),
              "repeated runs");
    }  // engine destroyed here: RX page teardown must not segfault
    check(true, "engine destruction after RX flip (no crash)");

    // --- Emitted bytes sanity ---
    {
        const auto code = KernelEmitter::emit_relu_multiply_kernel();
        check(code.size() == 41, "kernel is 41 bytes");
        check(code.front() == 0x55 && code.back() == 0xC3,
              "kernel starts push rbp, ends ret");
        // cmp rax, rcx at offset 7: 48 39 C8 (not C1, which reverses operands)
        check(code[7] == 0x48 && code[8] == 0x39 && code[9] == 0xC8,
              "cmp operand order");
        // jge at offset 10, operand 11 -> target 39 (pop rbp): rel8 = 27
        check(code[10] == 0x7D && code[11] == 0x1B, "forward jump offset");
        // jmp at offset 37, operand 38 -> target 7 (loop start): rel8 = -32
        check(code[37] == 0xEB && code[38] == 0xE0, "backward jump offset");
    }


    // --- AVX2 kernel path (guarded: skipped where unsupported) ---
    // Exact equality is required, same as the scalar path: vmulps and
    // vmaxps are IEEE-754 single precision per lane, so every lane must
    // match the C++ reference bit for bit on non-NaN inputs.
    if (cpu_supports_avx2()) {
        std::printf("[INFO] CPU/OS reports AVX2 support; running AVX2 tests\n");
        // Sizes around the 8-wide boundary exercise the vector loop,
        // the scalar tail, and the transition between them.
        std::mt19937 rng(1234);
        std::uniform_real_distribution<float> dist(-10.0f, 10.0f);
        for (const std::size_t size :
             {1u, 7u, 8u, 9u, 15u, 16u, 17u, 24u, 31u, 1000u, 100003u}) {
            std::vector<float> input(size), weights(size);
            for (auto& v : input) v = dist(rng);
            for (auto& v : weights) v = dist(rng);
            char name[80];
            std::snprintf(name, sizeof(name),
                          "AVX2 random size %zu matches reference exactly",
                          size);
            check(matches_reference(input, weights, KernelSelection::Avx2),
                  name);
        }
        check(matches_reference({1e18f, -1e18f, 1e-18f, -0.0f, 0.0f, 2.0f,
                                 -2.0f, 3.0f, -3.0f},
                                {1e18f, 1e18f, 1e18f, 3.0f, 3.0f, -1.0f,
                                 -1.0f, 0.25f, -0.25f},
                                KernelSelection::Avx2),
              "AVX2 extremes/zeros/negative weights (vector + tail)");
        {
            ReluMultiplyEngine engine(16, KernelSelection::Avx2);
            engine.load_weights(std::vector<float>(16, 0.5f));
            check(engine.kernel_path() == KernelPath::Avx2,
                  "forced AVX2 selection reports AVX2 path");
            ReluMultiplyEngine automatic(16);
            automatic.load_weights(std::vector<float>(16, 0.5f));
            check(automatic.kernel_path() == KernelPath::Avx2,
                  "Auto dispatch picks AVX2 where supported");
        }
        // Emitted-byte sanity: VEX prefixes present, vzeroupper before
        // the epilogue, and the kernel is larger than the scalar one.
        const auto avx2 = KernelEmitter::emit_relu_multiply_kernel_avx2();
        const auto scalar = KernelEmitter::emit_relu_multiply_kernel();
        check(avx2.size() > scalar.size(), "AVX2 kernel larger than scalar");
        check(avx2[7] == 0xC5 && avx2[8] == 0xEC,
              "AVX2 kernel starts vector setup with vxorps VEX prefix");
        const std::size_t n = avx2.size();
        check(avx2[n - 5] == 0xC5 && avx2[n - 4] == 0xF8 &&
                  avx2[n - 3] == 0x77 && avx2[n - 2] == 0x5D &&
                  avx2[n - 1] == 0xC3,
              "AVX2 kernel ends vzeroupper, pop rbp, ret");
    } else {
        std::printf("[SKIP] CPU/OS does not report AVX2 support; "
                    "AVX2 execution tests skipped\n");
        ReluMultiplyEngine automatic(16);
        automatic.load_weights(std::vector<float>(16, 0.5f));
        check(automatic.kernel_path() == KernelPath::ScalarSse,
              "Auto dispatch falls back to scalar without AVX2");
        check(throws<std::runtime_error>([] {
                  ReluMultiplyEngine forced(4, KernelSelection::Avx2);
                  forced.load_weights({1.0f, 1.0f, 1.0f, 1.0f});
              }),
              "forcing AVX2 without support throws");
    }

    // The scalar path must keep working when forced, on any machine.
    check(matches_reference({2.0f, -1.0f, 3.0f, -4.0f, 5.0f, -6.0f, 7.0f,
                             -8.0f, 9.0f},
                            std::vector<float>(9, 0.5f),
                            KernelSelection::ScalarSse),
          "forced scalar SSE path matches reference");
    {
        ReluMultiplyEngine engine(4, KernelSelection::ScalarSse);
        engine.load_weights({1.0f, 1.0f, 1.0f, 1.0f});
        check(engine.kernel_path() == KernelPath::ScalarSse,
              "forced scalar selection reports scalar path");
    }

    // --- W^X state machine ---
    {
        JITMemoryManager page(4096);
        check(throws<std::logic_error>([&] { page.make_executable(); }),
              "make_executable before write throws");
        check(throws<std::logic_error>(
                  [&] { (void)page.function_pointer<void (*)()>(); }),
              "function_pointer before executable throws");
        check(throws<std::out_of_range>(
                  [&] { page.write(std::vector<std::uint8_t>(8192, 0x90)); }),
              "oversized code throws");
        page.write(KernelEmitter::emit_relu_multiply_kernel());
        page.make_executable();
        check(page.is_executable(), "page executable after flip");
        check(throws<std::logic_error>(
                  [&] { page.write({0xC3}); }),
              "write after executable throws (W^X)");
    }
    check(throws<std::invalid_argument>([] { JITMemoryManager page(0); }),
          "zero-size page throws");

    // --- Engine validation ---
    check(throws<std::invalid_argument>([] { ReluMultiplyEngine e(0); }),
          "dimension 0 throws");
    check(throws<std::invalid_argument>(
              [] { ReluMultiplyEngine e(ReluMultiplyEngine::kMaxDimension + 1); }),
          "oversized dimension throws");
    {
        ReluMultiplyEngine engine(4);
        check(throws<std::logic_error>(
                  [&] { (void)engine.run({1.0f, 2.0f, 3.0f, 4.0f}); }),
              "run before load_weights throws");
        check(throws<std::invalid_argument>(
                  [&] { engine.load_weights({1.0f, 2.0f}); }),
              "wrong weights size throws");
        engine.load_weights({1.0f, 1.0f, 1.0f, 1.0f});
        check(throws<std::logic_error>(
                  [&] { engine.load_weights({1.0f, 1.0f, 1.0f, 1.0f}); }),
              "second load_weights throws");
        check(throws<std::invalid_argument>(
                  [&] { (void)engine.run({1.0f, 2.0f}); }),
              "wrong input size throws");
    }

    // --- Obfuscation round-trip (and it is only obfuscation) ---
    {
        std::vector<float> values = {1.5f, -2.5f, 0.0f, 123.25f};
        const std::vector<float> original = values;
        WeightObfuscation::xor_in_place(values);
        check(values != original, "obfuscated bytes differ from plaintext");
        WeightObfuscation::xor_in_place(values);
        check(values == original, "obfuscation round-trip restores values");
    }

    std::printf(failures == 0 ? "\nALL TESTS PASSED\n" : "\n%d FAILURES\n",
                failures);
    return failures == 0 ? 0 : 1;
}
