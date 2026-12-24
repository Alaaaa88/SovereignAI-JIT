# SovereignAI-JIT

**Experimental x86-64 JIT kernel emitter with W^X memory management — emits a ReLU-multiply kernel at runtime, AVX2 (8 floats/iteration) where the CPU and OS support it, scalar SSE otherwise.**

I study Business Systems and work on application security, so I keep coming back to one question from both sides: how is a system actually built, and where can it break? This project is my hands-on study of one small piece of that — how a JIT compiler turns an operation into raw machine code at runtime, and how to do it without ever having a memory page that is both writable and executable.

It emits one kernel in two hand-encoded variants (AVX2 and scalar SSE), selected at runtime by CPUID dispatch:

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

1. **KernelEmitter** builds the kernel bytes: a 96-byte AVX2 variant (8 floats/iteration plus a scalar tail) and the 41-byte scalar SSE variant (walkthrough below). Jump offsets are computed and patched from label positions, not hardcoded.
2. **JITMemoryManager** owns an anonymous `mmap` page with an explicit state machine: `Empty → Written → Executable`. The page starts read/write, flips to read/execute via `mprotect`, and can never be written through the manager again. This is the user-space half of the same W^X idea my [aegis-sentinel-wx](https://github.com/Alaaaa88/aegis-sentinel-wx) project enforces from the kernel with eBPF LSM: one project writes JIT code responsibly, the other denies processes that try to make pages writable+executable.
3. **ReluMultiplyEngine** validates dimensions, stores weights XOR-obfuscated (see Limitations — obfuscation, not encryption), seals the code page once, and runs the kernel. Dispatch happens in `load_weights()`: the AVX2 kernel is emitted only when `cpu_supports_avx2()` confirms CPUID AVX + OSXSAVE, XCR0 XMM/YMM state enabled by the OS, and the CPUID leaf-7 AVX2 bit — checking the AVX2 bit alone would fault on a machine whose OS has not enabled YMM state. Otherwise the scalar kernel is emitted. Tests can force either path; forcing AVX2 without support throws instead of emitting code that would fault.
4. **Tests** compare the JIT output against a plain C++ reference exactly (bit for bit on non-NaN inputs), across sizes 1 to 100,003 — including the sizes around the 8-wide vector boundary (7, 8, 9, 15, 16, 17) that exercise the scalar tail — plus negative/zero/extreme values, W^X state-machine and validation checks. That is 50 checks on an AVX2 machine; the AVX2 execution checks are skipped, not faked, where AVX2 is unsupported.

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

That table is the scalar variant. The AVX2 variant keeps the same structure and adds a vector loop in front of the same scalar tail:

| Instruction | Meaning |
|---|---|
| `vxorps ymm2, ymm2, ymm2` | ymm2 = 0.0f in all eight lanes |
| `mov r8, rcx` / `sub r8, rax` / `cmp r8, 8` / `jl tail` | vector loop runs only while ≥ 8 elements remain (remaining-count comparison, so it cannot overflow and size < 8 falls straight to the tail) |
| `vmovups ymm0, [rdi+rax*4]` | load 8 inputs — unaligned, because the caller's vectors carry no 32-byte alignment guarantee (`vmovaps` would fault) |
| `vmulps ymm0, ymm0, [rsi+rax*4]` | × 8 weights |
| `vmaxps ymm0, ymm0, ymm2` | ReLU, 8 lanes |
| `vmovups [rdx+rax*4], ymm0` | store 8 outputs |
| `add rax, 8` / `jmp vector_loop` | |
| scalar tail (`movss`/`mulss`/`maxss` against xmm2) | the remaining 0–7 elements |
| `vzeroupper` / `pop rbp` / `ret` | clear upper YMM state before returning, avoiding AVX/SSE transition penalties for the caller |

No AVX-512 is emitted by either variant. A compiler would still likely vectorize this loop better than my hand-written version (unrolling, FMA where applicable, scheduling); writing it by hand is how I learned what the compiler is doing, and I make no performance claims for either variant — there is no benchmark in this repo.

## Build and run

Requires Linux on x86-64, CMake ≥ 3.20, and a C++20 compiler.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
./build/sovereignai-jit
```

Real output (on an AVX2 machine; on a machine without AVX2 the dispatch line reports the scalar SSE path and the numbers are the same):

```text
SovereignAI-JIT — experimental x86-64 JIT kernel emitter
Kernel: output[i] = max(0, input[i] * weights[i]) (W^X code page)
Kernel path selected by CPUID dispatch: AVX2 (8 floats/iteration + scalar tail)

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
- **AVX2 where supported, scalar SSE otherwise.** The AVX2 path is 8 floats/iteration with a scalar tail, no unrolling and no FMA; the fallback is 1 float/iteration. Neither is claimed to beat a compiler-vectorized loop, and there is no benchmark here to suggest otherwise.
- **Weight "protection" is XOR obfuscation, not encryption.** The key is a fixed byte in the binary and a plaintext copy exists while the kernel runs. It only keeps stored bytes from looking like floats in a casual dump. Real confidentiality would need real cryptography and key management.
- **One kernel, loaded once.** The code page is sealed after the first load by design (W^X), so weights/dimension are fixed per engine instance.
- **NaN behavior** follows `maxss`/`vmaxps` semantics and is not tested against the reference.
- Research/learning prototype, not audited, not for production use.

## Roadmap

- A real small MLP forward pass (matvec + bias + ReLU) built from emitted kernels
- Honest benchmarks vs compiler-auto-vectorized C++ with published methodology
- Dual-mapping W^X (separate RW and RX views) as used by production JITs

## Project layout

```text
include/   KernelEmitter, CpuFeatures, JITMemoryManager, WeightObfuscation, ReluMultiplyEngine
src/       implementations + main.cpp demo
tests/     reference-comparison and state-machine tests (CTest)
```

## License

MIT — see [LICENSE](LICENSE).
