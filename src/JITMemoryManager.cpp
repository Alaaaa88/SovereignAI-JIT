#include "JITMemoryManager.hpp"

#include <sys/mman.h>
#include <unistd.h>

#include <cstring>
#include <system_error>

JITMemoryManager::JITMemoryManager(std::size_t size) {
    if (size == 0) {
        throw std::invalid_argument("JITMemoryManager: size must be > 0");
    }
    const long sys_page = sysconf(_SC_PAGESIZE);
    if (sys_page <= 0) {
        throw std::runtime_error("JITMemoryManager: sysconf(_SC_PAGESIZE) failed");
    }
    const auto page = static_cast<std::size_t>(sys_page);
    page_size_ = ((size + page - 1) / page) * page;

    // Read/write only: the page is never writable and executable at once.
    page_ = mmap(nullptr, page_size_, PROT_READ | PROT_WRITE,
                 MAP_ANONYMOUS | MAP_PRIVATE, -1, 0);
    if (page_ == MAP_FAILED) {
        page_ = nullptr;
        throw std::system_error(errno, std::generic_category(),
                                "JITMemoryManager: mmap failed");
    }
    std::memset(page_, 0, page_size_);
}

void JITMemoryManager::write(const std::vector<std::uint8_t>& machine_code) {
    if (state_ == State::Executable) {
        throw std::logic_error(
            "JITMemoryManager: cannot write to an executable page (W^X)");
    }
    if (machine_code.empty()) {
        throw std::invalid_argument("JITMemoryManager: empty machine code");
    }
    if (machine_code.size() > page_size_) {
        throw std::out_of_range("JITMemoryManager: machine code exceeds page size");
    }
    std::memcpy(page_, machine_code.data(), machine_code.size());
    state_ = State::Written;
}

void JITMemoryManager::make_executable() {
    if (state_ == State::Empty) {
        throw std::logic_error(
            "JITMemoryManager: write() must be called before make_executable()");
    }
    if (state_ == State::Executable) {
        return;
    }
    if (mprotect(page_, page_size_, PROT_READ | PROT_EXEC) != 0) {
        throw std::system_error(errno, std::generic_category(),
                                "JITMemoryManager: mprotect(RX) failed");
    }
    state_ = State::Executable;
}

JITMemoryManager::~JITMemoryManager() {
    if (page_ == nullptr) {
        return;
    }
    // The page may be RX here; writing to it would segfault. Flip it back
    // to RW before wiping, and if even that fails, just unmap it.
    if (state_ == State::Executable &&
        mprotect(page_, page_size_, PROT_READ | PROT_WRITE) == 0) {
        std::memset(page_, 0, page_size_);
    } else if (state_ != State::Executable) {
        std::memset(page_, 0, page_size_);
    }
    munmap(page_, page_size_);
}
