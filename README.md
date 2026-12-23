# SovereignAI-JIT

**Experimental x86-64 JIT kernel emitter with W^X memory management — emits a scalar SSE ReLU-multiply kernel at runtime.**

I study Business Systems and work on application security, so I keep coming back to one question from both sides: how is a system actually built, and where can it break? This project is my hands-on study of one small piece of that — how a JIT compiler turns an operation into raw machine code at runtime, and how to do it without ever having a memory page that is both writable and executable.

It emits exactly one kernel, hand-encoded byte by byte:

```cpp
void kernel(const float* input, const float* weights,
            float* output, std::int64_t size)
{
    for (std::int64_t i = 0; i < size; ++i)
        output[i] = max(0.0f, input[i] * weights[i]);
}
```

That is one building block of a neural-network layer (element-wise multiply + ReLU), not a neural network: no matrix multiplication, no bias, no trained model, no classification. The point is the machinery around it — the emitter, the W^X page lifecycle, and tests that prove the emitted bytes compute the same thing as plain C++.

## How it works

```mermaid
flowchart LR
    A[KernelEmitter<br/>hand-encoded x86-64 bytes] --> B[JITMemoryManager<br/>mmap RW page]
    B -->|write code| C[mprotect to RX<br/>page sealed]
    C --> D[ReluMultiplyEngine<br/>calls kernel as function]
    E[Weights<br/>XOR-obfuscated at rest] --> D
    D --> F[output vector]
```

1. **KernelEmitter** builds the 41-byte kernel (walkthrough below). Jump offsets are computed and patched from label positions, not hardcoded.
2. **JITMemoryManager** owns an anonymous `mmap` page with an explicit state machine: `Empty → Written → Executable`. The page starts read/write, flips to read/execute via `mprotect`, and can never be written through the manager again. This is the user-space half of the same W^X idea my [aegis-sentinel-wx](https://github.com/Alaaaa88/aegis-sentinel-wx) project enforces from the kernel with eBPF LSM: one project writes JIT code responsibly, the other denies processes that try to make pages writable+executable.
3. **ReluMultiplyEngine** validates dimensions, stores weights XOR-obfuscated (see Limitations — obfuscation, not encryption), seals the code page once, and runs the kernel.
4. **Tests** compare the JIT output against a plain C++ reference exactly, across sizes 1 to 100,000, negative/zero/extreme values, plus W^X state-machine and validation checks.

## The emitted kernel, byte by byte

Arguments follow the System V AMD64 convention: `rdi`=input, `rsi`=weights, `rdx`=output, `rcx`=size, `rax`=index.

| Offset | Bytes | Instruction | Meaning |
|---|---|---|---|
| 0 | `55` | `push rbp` | prologue |
| 1 | `48 89 E5` | `mov rbp, rsp` | |
| 4 | `48 31 C0` | `xor rax, rax` | index = 0 |
| 7 | `48 39 C8` | `cmp rax, rcx` | index vs size |
| 10 | `7D 1B` | `jge done` | exit loop when index ≥ size |
| 12 | `F3 0F 10 04 87` | `movss xmm0, [rdi+rax*4]` | load input[i] |
| 17 | `F3 0F 59 04 86` | `mulss xmm0, [rsi+rax*4]` | × weights[i] |
| 22 | `0F 57 C9` | `xorps xmm1, xmm1` | xmm1 = 0.0f |
| 25 | `F3 0F 5F C1` | `maxss xmm0, xmm1` | ReLU |
| 29 | `F3 0F 11 04 82` | `movss [rdx+rax*4], xmm0` | store output[i] |
| 34 | `48 FF C0` | `inc rax` | |
| 37 | `EB E0` | `jmp loop` | |
| 39 | `5D` | `pop rbp` | epilogue |
| 40 | `C3` | `ret` | |

Scalar SSE only — one float per iteration, no AVX/AVX-512. A compiler would vectorize this loop better than my hand-written version; writing it by hand is how I learned what the compiler is doing.

## Build and run

Requires Linux on x86-64, CMake ≥ 3.20, and a C++20 compiler.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
./build/sovereignai-jit
```

Real output:

```text
SovereignAI-JIT — experimental x86-64 JIT kernel emitter
Kernel: output[i] = max(0, input[i] * weights[i]) (scalar SSE, W^X code page)

input    weights  output
 2.0000   0.5000   1.0000
-0.5000   0.5000   0.0000
 4.0000   0.5000   2.0000
 1.5000   0.5000   0.7500
 0.0000   0.5000   0.0000
 8.2000   0.5000   4.1000
-1.1000   0.5000   0.0000
 3.0000   0.5000   1.5000
 0.5000   0.5000   0.2500
 1.2000   0.5000   0.6000
 6.0000   0.5000   3.0000
-2.0000   0.5000   0.0000
 1.1000   0.5000   0.5500
 0.0000   0.5000   0.0000
10.5000   0.5000   5.2500
 5.0000   0.5000   2.5000

JIT output matches C++ reference: yes
```

Sanitizer build (also run in CI):

```bash
cmake -S . -B build-san -DCMAKE_BUILD_TYPE=Debug -DSOVEREIGN_JIT_SANITIZE=ON
cmake --build build-san -j
ctest --test-dir build-san --output-on-failure
```

## Limitations — stated plainly

- **Linux x86-64 only.** The emitted bytes and the `mmap`/`mprotect` code assume both; CMake refuses other platforms.
- **Scalar SSE.** One float per iteration. No SIMD width, no unrolling — this will not beat a compiler-vectorized loop, and I make no performance claims for it.
- **Weight "protection" is XOR obfuscation, not encryption.** The key is a fixed byte in the binary and a plaintext copy exists while the kernel runs. It only keeps stored bytes from looking like floats in a casual dump. Real confidentiality would need real cryptography and key management.
- **One kernel, loaded once.** The code page is sealed after the first load by design (W^X), so weights/dimension are fixed per engine instance.
- **NaN behavior** follows `maxss` semantics and is not tested against the reference.
- Research/learning prototype, not audited, not for production use.

## Roadmap

- AVX2 kernel (8 floats/iteration) with CPUID dispatch and a scalar tail, tested against the same reference
- A real small MLP forward pass (matvec + bias + ReLU) built from emitted kernels
- Honest benchmarks vs compiler-auto-vectorized C++ with published methodology
- Dual-mapping W^X (separate RW and RX views) as used by production JITs

## Project layout

```text
include/   KernelEmitter, JITMemoryManager, WeightObfuscation, ReluMultiplyEngine
src/       implementations + main.cpp demo
tests/     reference-comparison and state-machine tests (CTest)
```

## License

MIT — see [LICENSE](LICENSE).
