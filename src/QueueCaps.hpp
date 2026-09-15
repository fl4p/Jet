// QueueCaps.hpp -- JET_QUEUE_CAPS: Scene's five per-frame render queues asked for BY CAPABILITY
// (heap_caps_malloc with MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT) instead of by plain malloc, whose
// placement is the allocator's choice.
//
// WHY (measured on an ESP32-S3 with PSRAM, esp32-perf recipe open-ble-iram-general, 2026-09-15):
// reserveQueues makes five allocations, and the render queue lands in PSRAM (0x3c1ef2a4) even with
// heap_caps_malloc_extmem_enable(128 * 1024) set immediately before the call. A render queue in
// PSRAM is documented in that project at 6-9 fps on mesh-bound builds and ~1 fps when column-bound,
// so where it lands is worth an explicit request.
//
// The mechanism, read out of IDF 5.5.4 rather than guessed (an earlier draft of this header said
// "the implicit path ignores the threshold", which is FALSE -- heap_caps_malloc_default honours it
// exactly). It is a CAPABILITY gap, not a threshold one:
//
//   * CONFIG_SPIRAM_MALLOC_RESERVE_INTERNAL (32768 in every esp32-perf sdkconfig but .ble, which
//     uses 49152) makes esp_psram_extram_reserve_dma_pool() take the largest free internal DMA
//     block and re-register it as
//         uint32_t caps[] = {0, MALLOC_CAP_DMA|MALLOC_CAP_INTERNAL, MALLOC_CAP_8BIT|MALLOC_CAP_32BIT};
//     -- note the absence of MALLOC_CAP_DEFAULT.
//   * heap_caps_match() tests (get_all_caps(heap) & caps) == caps, and get_all_caps ORs all three
//     priority tiers, so that pool's caps are DMA|INTERNAL|8BIT|32BIT.
//   * Therefore heap_caps_malloc(n, INTERNAL|8BIT) MATCHES it, while malloc() -- which routes to
//     heap_caps_malloc_default -> DEFAULT|INTERNAL -- can never match it.
//
// So ~32 KB of internal RAM is invisible to ordinary malloc by construction, and reachable only by
// naming the capability. That is the whole of what this header buys.
//
// WHY NOT ONE BLOCK. This started as a single arena sliced into five spans. That cannot work here:
// the pool above is capped at 32,768 B and IDF documents it as possibly several non-contiguous
// chunks (consistent with the 30,720 B largest-free-block the device probe measured), while one
// block for 400 triangles with 5 band lists needs 400 * 85 = 34,000 B. The single block would fail
// every time and fall back, buying nothing. Five separate capped allocations need no contiguity,
// get the same placement, and delete the slicing, the inter-span padding and the re-slice-on-growth
// path along with their bugs.
//
// The trade: a silent PSRAM landing becomes a VISIBLE one. If a queue cannot be placed internally
// the size asked for goes to stderr and the queue falls back to the general heap, which is exactly
// today's behaviour -- but on the record. Nothing is ever half-built and no triangle is dropped.
#ifndef JET_QUEUE_CAPS_HPP
#define JET_QUEUE_CAPS_HPP

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <type_traits>
#include <vector>

#include "FastMath.hpp"   // JET_QUEUE_CAPS's default lives beside JET_TEXTURED_IRAM / JET_SCENE_HOT_IRAM

#if JET_QUEUE_CAPS && (defined(ESP_PLATFORM) || defined(ESP32))
#include "esp_heap_caps.h"
#endif

namespace Renderer {

#if !JET_QUEUE_CAPS

// Default build: the queues are plain vectors, exactly as before this header existed. Nothing
// below this point is compiled, and Scene gains no member -- see the static_assert in Scene.cpp.
template <class T> using QueueVec = std::vector<T>;

#else

/// @brief Test seam. While > 0 the next capability allocation fails as though the heap had refused
///        it, and is decremented. A guard nobody has watched fail is a guard nobody has tested:
///        this is how the loud-fallback path gets exercised on a host, where these allocations
///        never legitimately fail. Set it to 5 to fail a whole reserveQueues. Zero in every normal
///        build; one predictable branch per allocation.
inline int jetQueueCapsForceFail = 0;

/// @brief Allocate `bytes` of INTERNAL, byte-addressable RAM by capability, or nullptr.
/// @note  Off-device there is no esp_heap_caps.h and no PSRAM to lose the queue to, so the ordinary
///        allocator IS the internal one and the host exercises the same success path.
inline void* jetCapsAlloc(size_t bytes, size_t align) {
    if (bytes == 0) return nullptr;
    if (jetQueueCapsForceFail > 0) { --jetQueueCapsForceFail; return nullptr; }
#if defined(ESP_PLATFORM) || defined(ESP32)
    // No hand-alignment and no over-allocation: every T here has alignof <= 8 (asserted in CapsVec)
    // and heap_caps_malloc already meets that on the S3. That is what removed this header's
    // padding accounting, and the class of bug that came with it.
    (void)align;
    return heap_caps_malloc(bytes, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
#else
    return ::operator new(bytes, std::align_val_t(align), std::nothrow);
#endif
}

inline void jetCapsFree(void* p, size_t align) {
    if (!p) return;
#if defined(ESP_PLATFORM) || defined(ESP32)
    (void)align;
    heap_caps_free(p);
#else
    ::operator delete(p, std::align_val_t(align), std::nothrow);
#endif
}

/// @brief A vector-shaped container that asks for INTERNAL memory by name, and says so loudly when
///        it cannot have it. It never drops an element: a failed capability request costs a warning
///        and a general-heap block, never a triangle. Only the operations Scene actually uses are
///        provided, on purpose -- anything else (insert, erase, swap) would have to reason about
///        which allocator owns the storage.
///
/// resize() value-initialises the elements it exposes, exactly as std::vector::resize does, so a
/// freshly reserved queue reads the same zeros the vector version did.
template <class T>
class CapsVec {
    static_assert(std::is_trivially_destructible<T>::value, "CapsVec never runs destructors");
    static_assert(std::is_trivially_copyable<T>::value,     "CapsVec relocates with memcpy");
    static_assert(alignof(T) <= 8, "CapsVec relies on heap_caps_malloc's own alignment");
public:
    typedef T*       iterator;
    typedef const T* const_iterator;

    CapsVec() = default;
    ~CapsVec() { release(); }
    CapsVec(const CapsVec&)            = delete;
    CapsVec& operator=(const CapsVec&) = delete;

    /// @brief Name used in the warnings, so a fallback says WHICH queue could not be placed.
    void setName(const char* n) { name_ = n; }

    /// @brief Size for `k` elements, reporting a failure to place them internally. This is the
    ///        primary path: Scene calls it once per queue from sizeQueues.
    void reserveCaps(size_t k) { if (k > cap_) grow(k, /*quiet=*/false); }

    /// @brief Drop the storage, whichever allocator owns it, and go back to empty. Used for band
    ///        lists the caller did not size, and by the destructor.
    void release() {
        if (p_) jetCapsFree((void*)p_, alignof(T));
        p_ = nullptr; cap_ = 0; n_ = 0; internal_ = false;
    }

    size_t   size() const     { return n_; }
    size_t   capacity() const { return cap_; }
    bool     empty() const    { return n_ == 0; }
    T*       data()           { return p_; }
    const T* data() const     { return p_; }
    T&       operator[](size_t i)       { return p_[i]; }
    const T& operator[](size_t i) const { return p_[i]; }
    T*       begin()       { return p_; }
    T*       end()         { return p_ + n_; }
    const T* begin() const { return p_; }
    const T* end() const   { return p_ + n_; }

    void clear() { n_ = 0; }
    void reserve(size_t k) { if (k > cap_) grow(k, false); }
    void resize(size_t k) {
        if (k > cap_) grow(k, false);
        for (size_t i = n_; i < k; ++i) new (p_ + i) T();   // value-init: std::vector::resize, verbatim
        n_ = k;
    }
    void push_back(const T& v) {
        if (n_ == cap_) grow(cap_ + cap_ / 2 + 8, false);
        new (p_ + n_) T(v);
        ++n_;
    }

    /// @brief Bytes currently held, wherever they live.
    size_t bytes() const { return cap_ * sizeof(T); }
    /// @brief True only while the storage came from the capability path. FALSE for an empty queue:
    ///        there is nothing placed, so claiming a placement would be a lie -- callers summing
    ///        placement must count `internal() || empty()`, or better, count bytes.
    bool internal() const { return p_ != nullptr && internal_; }
    /// @brief Times this queue had to take general-heap storage because the capability request was
    ///        refused. Nonzero means its placement is the allocator's choice again.
    uint32_t fallbacks() const { return fallbacks_; }
    /// @brief Times the storage was reallocated at all (a re-size counts). Growth mid-run is the
    ///        thing to avoid: it is an allocation in the middle of a frame.
    uint32_t growths() const { return growths_; }

private:
    void grow(size_t k, bool quiet) {
        const size_t bytes = k * sizeof(T);
        bool internal = true;
        T* np = (T*)jetCapsAlloc(bytes, alignof(T));
        if (!np) {
            // Refused by capability. This is the outcome the header exists to make visible: say so,
            // then take the block anyway from the general heap rather than lose the frame.
            internal = false;
            np = (T*)::operator new(bytes, std::align_val_t(alignof(T)), std::nothrow);
            if (!np) {
                // Returning here would leave the caller writing past cap_. There is no half-built
                // queue on offer: say what could not be had and stop.
                std::fprintf(stderr, "[jet] JET_QUEUE_CAPS: out of memory sizing %s to %zu B\n",
                             name_, bytes);
                std::fflush(stderr);
                std::abort();
            }
            ++fallbacks_;
            if (!quiet) {
                std::fprintf(stderr, "[jet] JET_QUEUE_CAPS: could not place %s (%zu B) in internal "
                                     "RAM; taken from the general heap, so placement is the "
                                     "allocator's choice again\n", name_, bytes);
                std::fflush(stderr);
            }
        }
        if (n_ && p_) std::memcpy((void*)np, (const void*)p_, n_ * sizeof(T));
        if (p_) {
            // Free with the allocator that owns it -- NOT with whichever one just succeeded.
            if (internal_) jetCapsFree((void*)p_, alignof(T));
            else           ::operator delete((void*)p_, std::align_val_t(alignof(T)), std::nothrow);
        }
        p_ = np; cap_ = k; internal_ = internal;
        ++growths_;
    }

    T*          p_         = nullptr;
    size_t      n_         = 0;
    size_t      cap_       = 0;
    bool        internal_  = false;   // p_ came from jetCapsAlloc, not from the general heap
    uint32_t    fallbacks_ = 0;
    uint32_t    growths_   = 0;
    const char* name_      = "queue";
};

template <class T> using QueueVec = CapsVec<T>;

#endif   // JET_QUEUE_CAPS

}   // namespace Renderer

#endif   // JET_QUEUE_CAPS_HPP
