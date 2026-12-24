#ifndef SOVEREIGN_JIT_CPU_FEATURES_HPP
#define SOVEREIGN_JIT_CPU_FEATURES_HPP

// Runtime CPU feature detection for kernel dispatch.
//
// Returns true only when the AVX2 kernel can actually run:
//   * CPUID leaf 1: AVX (ECX bit 28) and OSXSAVE (ECX bit 27) set,
//   * XCR0 bits 1 and 2 set, meaning the OS saves/restores both XMM and
//     YMM register state (a CPU can support AVX while the OS does not
//     enable YMM state, and executing a 256-bit instruction then faults),
//   * CPUID leaf 7, sub-leaf 0: AVX2 (EBX bit 5) set.
//
// Checking all three is what makes the dispatch safe; checking the AVX2
// bit alone is a common bug. No AVX-512 detection is done because no
// AVX-512 code is emitted.
bool cpu_supports_avx2();

#endif
