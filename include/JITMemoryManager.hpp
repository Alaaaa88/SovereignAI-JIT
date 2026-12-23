#ifndef SOVEREIGN_JIT_MEMORY_MANAGER_HPP
#define SOVEREIGN_JIT_MEMORY_MANAGER_HPP

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

// Owns one anonymous memory mapping used to hold JIT-emitted code and
// enforces a W^X lifecycle:
//
//     Empty --write()--> Written --make_executable()--> Executable
//
// The mapping starts read/write (never executable), and make_executable()
// flips it to read/execute with mprotect(). After that flip the page can
// never be written through this object again. This is the user-space half
// of the same idea aegis-sentinel-wx enforces from the kernel: a page is
// writable or executable, never both.
//
// Non-copyable and non-movable: exactly one owner munmaps the page.
class JITMemoryManager {
public:
    explicit JITMemoryManager(std::size_t size);
    ~JITMemoryManager();

    JITMemoryManager(const JITMemoryManager&) = delete;
    JITMemoryManager& operator=(const JITMemoryManager&) = delete;
    JITMemoryManager(JITMemoryManager&&) = delete;
    JITMemoryManager& operator=(JITMemoryManager&&) = delete;

    // Copies machine code into the page. Only valid before
    // make_executable(); throws std::logic_error otherwise, and
    // std::out_of_range if the code does not fit.
    void write(const std::vector<std::uint8_t>& machine_code);

    // Flips the page from RW to RX. Only valid after write().
    void make_executable();

    bool is_executable() const { return state_ == State::Executable; }
    std::size_t page_size() const { return page_size_; }

    // Returns the page as a callable function pointer. Only valid in the
    // Executable state; throws std::logic_error otherwise.
    template <typename FunctionSignature>
    FunctionSignature function_pointer() const {
        if (state_ != State::Executable) {
            throw std::logic_error(
                "JITMemoryManager: page is not executable yet");
        }
        return reinterpret_cast<FunctionSignature>(page_);
    }

private:
    enum class State { Empty, Written, Executable };

    void* page_ = nullptr;
    std::size_t page_size_ = 0;
    State state_ = State::Empty;
};

#endif
