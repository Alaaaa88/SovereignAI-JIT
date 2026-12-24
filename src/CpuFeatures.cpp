#include "CpuFeatures.hpp"

#include <cpuid.h>

#include <cstdint>

bool cpu_supports_avx2() {
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;

    if (!__get_cpuid(1, &eax, &ebx, &ecx, &edx)) {
        return false;
    }
    const bool osxsave = (ecx & bit_OSXSAVE) != 0;
    const bool avx = (ecx & bit_AVX) != 0;
    if (!osxsave || !avx) {
        return false;
    }

    // XCR0[2:1] must be 11b: the OS has enabled XMM and YMM state.
    // xgetbv is only safe to execute after the OSXSAVE check above.
    std::uint32_t xcr0_low = 0, xcr0_high = 0;
    __asm__ volatile("xgetbv" : "=a"(xcr0_low), "=d"(xcr0_high) : "c"(0));
    if ((xcr0_low & 0x6u) != 0x6u) {
        return false;
    }

    if (__get_cpuid_max(0, nullptr) < 7) {
        return false;
    }
    __cpuid_count(7, 0, eax, ebx, ecx, edx);
    return (ebx & bit_AVX2) != 0;
}
