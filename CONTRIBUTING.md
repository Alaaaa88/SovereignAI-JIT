# Contributing

Thanks for your interest. This is a small, focused learning project, so
contributions that keep it honest and verifiable are the most welcome.

Ground rules:

- **Claims must match the code.** If a change adds a capability (e.g. an
  AVX2 kernel), update the README limitations in the same change. No
  performance numbers without a reproducible benchmark and methodology.
- **Every kernel change needs a reference test.** Emitted code must match
  the plain C++ reference exactly in `tests/test_jit_kernel.cpp`.
- **W^X is non-negotiable.** Nothing may make the code page writable and
  executable at the same time.
- Build warning-free with `-Wall -Wextra -Wpedantic` and pass both the
  normal and sanitizer test runs:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

Requires Linux on x86-64.
