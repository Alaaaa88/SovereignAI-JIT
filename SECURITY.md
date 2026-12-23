# Security Policy

SovereignAI-JIT is an experimental learning project: it emits x86-64
machine code at runtime and executes it from a W^X memory page. It is
not audited and should not be used in production or with untrusted input.

Design points relevant to security review:

- The code page is never writable and executable at the same time
  (RW → RX via `mprotect`, enforced by a state machine).
- The emitted kernel is fixed; no user input influences the emitted bytes.
- Weight storage uses single-byte XOR **obfuscation only** — it is not
  encryption and must not be relied on for confidentiality.

If you find a memory-safety or W^X bypass issue, please open a GitHub
issue with a minimal reproduction. There is no supported-version matrix;
fixes land on the default branch.
