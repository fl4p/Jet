// QueueArena.hpp -- JET_QUEUE_ARENA: one explicitly-placed block behind Scene's five per-frame
// render queues, instead of five implicit malloc()s whose placement is the allocator's choice.
//
// Why this exists (measured on an ESP32-S3 with PSRAM, esp32-perf recipe open-ble-iram-general,
// 2026-09-15): reserveQueues makes five std::vector allocations. The caller raises the
// internal-first threshold with heap_caps_malloc_extmem_enable(128 * 1024) immediately before the
// call and the render queue STILL lands in PSRAM (0x3c1ef2a4). It is not a shortage -- an
// instrumented probe at that exact point asked for all five sizes with an explicit
// MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT and every one succeeded (largest free block 30,720 ->
// 16,384, released cleanly). The implicit path simply does not honour the threshold. A render
// queue in PSRAM is documented in that project at 6-9 fps on mesh-bound builds, ~1 fps when
// column-bound, so the placement is worth an explicit allocation.
//
// The trade this header makes: a silent PSRAM fallback becomes a VISIBLE outcome. If the arena
// cannot be had, the size asked for goes to stderr and Scene falls back to exactly the per-vector
// path it uses today. Nothing is ever half-built and no triangle is ever dropped.
#ifndef JET_QUEUE_ARENA_HPP
#define JET_QUEUE_ARENA_HPP

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <type_traits>
#include <vector>

#include "FastMath.hpp"   // JET_QUEUE_ARENA's default lives beside JET_TEXTURED_IRAM / JET_SCENE_HOT_IRAM

#if JET_QUEUE_ARENA && (defined(ESP_PLATFORM) || defined(ESP32))
#include "esp_heap_caps.h"
#endif

namespace Renderer {

#if !JET_QUEUE_ARENA

// Default build: the queues are plain vectors, exactly as before this header existed.
template <class T> using QueueVec = std::vector<T>;

#else

/// @brief The one block. `raw` is what must be freed; `base` is `raw` rounded up to the alignment
///        the sub-spans need (heap_caps_malloc only promises the allocator's own alignment).
struct JetArenaBlock {
    void*          raw   = nullptr;
    unsigned char* base  = nullptr;
    size_t         bytes = 0;   // payload, i.e. what the slicing actually uses
    size_t         slack = 0;   // over-allocation spent rounding `raw` up to `base`
};

/// @brief Test seam. While > 0 the next acquisition fails as though the heap had refused it, and is
///        decremented. A guard nobody has watched fail is a guard nobody has tested: this is how the
///        loud-fallback path gets exercised on a host with virtual memory, where a 30 KB block never
///        legitimately fails. Zero in every normal build; one predictable branch per reserveQueues.
inline int jetQueueArenaForceFail = 0;

/// @brief Acquire `bytes` of storage that `align`-aligned sub-spans can be cut from, with EXPLICIT
///        capabilities on the ESP32 (the whole point) and an over-aligned operator new off-device.
/// @return false on failure -- the caller must say so and fall back, never continue silently.
inline bool jetArenaAcquire(JetArenaBlock& b, size_t bytes, size_t align) {
    b.raw = nullptr; b.base = nullptr; b.bytes = 0; b.slack = 0;
    if (bytes == 0) return false;
    if (jetQueueArenaForceFail > 0) { --jetQueueArenaForceFail; return false; }
#if defined(ESP_PLATFORM) || defined(ESP32)
    // Ask for internal RAM BY NAME. heap_caps_malloc_extmem_enable() sets a threshold the implicit
    // path ignores; a capability mask is not a hint. Over-allocate by align-1 and align by hand
    // rather than depend on heap_caps_aligned_alloc: only the mask matters here, and malloc's own
    // alignment on the S3 already covers alignof(RenderTri) == 4 in practice.
    void* raw = heap_caps_malloc(bytes + align - 1, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
#else
    // Off-device there is no esp_heap_caps.h. C++17 over-aligned new, nothrow: an exact-size block
    // already aligned for the widest sub-span, so no slack is needed.
    void* raw = ::operator new(bytes, std::align_val_t(align), std::nothrow);
#endif
    if (!raw) return false;
    const uintptr_t a  = (uintptr_t)align;
    const uintptr_t up = ((uintptr_t)raw + a - 1) & ~(a - 1);
    b.raw   = raw;
    b.base  = (unsigned char*)up;
    b.bytes = bytes;
    b.slack = (size_t)(up - (uintptr_t)raw);
    return true;
}

inline void jetArenaRelease(JetArenaBlock& b, size_t align) {
    if (!b.raw) return;
#if defined(ESP_PLATFORM) || defined(ESP32)
    heap_caps_free(b.raw);
    (void)align;
#else
    ::operator delete(b.raw, std::align_val_t(align), std::nothrow);
#endif
    b.raw = nullptr; b.base = nullptr; b.bytes = 0; b.slack = 0;
}

/// @brief A vector-shaped view over storage somebody else placed (a slice of the arena), with a
///        loud, counted fallback to the general heap if it is ever asked for more than the slice
///        holds. It never drops an element: an overflow costs an allocation and a warning, never a
///        triangle. Only the operations Scene actually uses are provided, on purpose -- anything
///        else (insert, erase, swap) would have to reason about which storage it owns.
///
/// resize() value-initialises the elements it exposes, exactly as std::vector::resize does, so a
/// freshly reserved queue reads the same zeros the vector version did.
template <class T>
class ArenaVec {
    static_assert(std::is_trivially_destructible<T>::value, "ArenaVec never runs destructors");
    static_assert(std::is_trivially_copyable<T>::value,     "ArenaVec relocates with memcpy");
public:
    typedef T*       iterator;
    typedef const T* const_iterator;

    ArenaVec() = default;
    ~ArenaVec() { dropOwned(); }
    ArenaVec(const ArenaVec&)            = delete;
    ArenaVec& operator=(const ArenaVec&) = delete;

    /// @brief Name used in the overflow warning, so a spill says WHICH queue spilled.
    void setName(const char* n) { name_ = n; }

    /// @brief Point at `cap` elements of arena storage, carrying the current contents over (the
    ///        prefix a resize() would have preserved). The old storage must still be alive here;
    ///        the arena block is freed by the caller after every span has been re-adopted.
    void adoptCopying(T* base, size_t cap) {
        const size_t keep = n_ < cap ? n_ : cap;
        if (keep && p_ && base != p_) std::memcpy((void*)base, (const void*)p_, keep * sizeof(T));
        dropOwned();
        p_ = base; cap_ = cap; n_ = keep;
    }
    /// @brief Give up any slice and any owned block (used for band lists the caller did not size).
    void release() { dropOwned(); p_ = nullptr; cap_ = 0; n_ = 0; }
    /// @brief Arena could not be had: take an ordinary heap block of `k` elements, quietly -- the
    ///        failure has already been reported once, per queue noise would only bury it.
    void reserveOwned(size_t k) { if (k > cap_) regrow(k, true); }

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
    void reserve(size_t k) { if (k > cap_) regrow(k, false); }
    void resize(size_t k) {
        if (k > cap_) regrow(k, false);
        for (size_t i = n_; i < k; ++i) new (p_ + i) T();   // value-init: std::vector::resize, verbatim
        n_ = k;
    }
    void push_back(const T& v) {
        if (n_ == cap_) regrow(cap_ + cap_ / 2 + 8, false);
        new (p_ + n_) T(v);
        ++n_;
    }

    /// @brief Times this span outgrew its arena slice and had to take general-heap storage.
    uint32_t spills() const { return spills_; }
    /// @brief True while the elements live in the arena slice rather than in a spilled block.
    bool inArena() const { return p_ != nullptr && !owned_; }

private:
    void dropOwned() {
        if (owned_ && p_) ::operator delete((void*)p_, std::align_val_t(alignof(T)), std::nothrow);
        owned_ = false;
    }
    void regrow(size_t k, bool quiet) {
        const size_t bytes = k * sizeof(T);
        T* np = (T*)::operator new(bytes, std::align_val_t(alignof(T)), std::nothrow);
        if (!np) {
            // Returning here would leave the caller writing past cap_. There is no half-built
            // queue on offer: say what could not be had and stop.
            std::fprintf(stderr, "[jet] JET_QUEUE_ARENA: out of memory growing %s to %zu B\n",
                         name_, bytes);
            std::fflush(stderr);
            std::abort();
        }
        if (n_ && p_) std::memcpy((void*)np, (const void*)p_, n_ * sizeof(T));
        dropOwned();
        p_ = np; cap_ = k; owned_ = true;
        ++spills_;
        if (!quiet && !warned_) {
            warned_ = true;
            std::fprintf(stderr, "[jet] JET_QUEUE_ARENA: %s outgrew its arena slice; %zu B taken "
                                 "from the general heap (placement is the allocator's again)\n",
                         name_, bytes);
            std::fflush(stderr);
        }
    }

    T*          p_       = nullptr;
    size_t      n_       = 0;
    size_t      cap_     = 0;
    bool        owned_   = false;   // p_ came from operator new here, not from the arena
    bool        warned_  = false;
    uint32_t    spills_  = 0;
    const char* name_    = "queue";
};

template <class T> using QueueVec = ArenaVec<T>;

#endif   // JET_QUEUE_ARENA

}   // namespace Renderer

#endif   // JET_QUEUE_ARENA_HPP
