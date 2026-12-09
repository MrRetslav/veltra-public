// Minimal fork-join thread pool with lock-free hand-off and hybrid spin/sleep workers (decode issues
// ~800 tiny parallel regions per token, so mutex/condition-variable cost per region would dominate).
//
// One shared job word packs {run id:32 | total tasks:16 | next task:16}. Workers claim tasks with a CAS on that
// word, so a worker that wakes late can never execute a task of a different run: its snapshot carries the old id.
#pragma once
#include <cstdlib>
#include <cstdio>
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <new>
#include <thread>
#include <type_traits>
#include <vector>
#include <string>

#include "lb_common.h"
#include "platform.h"
#include "dgprof.h"
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace lb {

inline void cpu_relax() {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#elif defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#else
    std::this_thread::yield();
#endif
}

class ThreadPool {
public:
    explicit ThreadPool(int n_threads)
        : hot_stride_(pool_pad() ? 64 : 8),
          epoch_(*new (hot_.b + 0 * hot_stride_) std::atomic<uint64_t>(0)),
          sleepers_(*new (hot_.b + 1 * hot_stride_) std::atomic<int>(0)),
          word_(*new (hot_.b + 2 * hot_stride_) std::atomic<uint64_t>(0)),
          fn_(*new (hot_.b + 3 * hot_stride_) std::atomic<const FnRef*>(nullptr)),
          done_(*new (hot_.b + 4 * hot_stride_) std::atomic<int>(0)) {
        if (n_threads <= 0) {  // default: physical cores (x86 with SMT: half the logical CPUs), LB_THREADS overrides
            unsigned hw = std::max(1u, std::thread::hardware_concurrency());
#if defined(__x86_64__) || defined(_M_X64)
            if (hw >= 8 && hw % 2 == 0) hw /= 2;
#endif
            n_threads = (int)hw;
            const char* ue = lb::env_get("THREADS");
            const bool user = ue && std::atoi(ue) > 0;
            if (user) n_threads = std::atoi(ue);
            const char* at = lb::env_get("APEX_AUTOTHREADS");   // APEX RC1 (A2, set by --apex): physical P-cores; --threads / LB_THREADS win
            if (!user && at && std::atoi(at) != 0) {
                std::string how;
                n_threads = veltra::plat::physical_perf_cores(&how);
                static std::atomic<bool> said{false};
                if (!said.exchange(true))
                    std::fprintf(stderr, "[apex] threads: %d (%s, %u logical CPUs; --threads N overrides)\n", n_threads, how.c_str(), std::thread::hardware_concurrency());
            }
        }
        n_ = n_threads;
        n_base_ = n_;
        {   // exp_42: LB_PREFILL_THREADS=N (> base): extra workers above n_base_ only take part in set_wide(true) regions (prefill-sized forwards); asleep otherwise
            const char* pe = lb::env_get("PREFILL_THREADS");
            const int pe_n = (pe && std::atoi(pe) > 0) ? std::min(std::atoi(pe), 256) : n_base_;
            n_total_ = std::max(n_base_, pe_n);
        }
        parse_pin();
        pin_self(0);
        for (int i = 1; i < n_total_; i++) workers_.emplace_back([this, i] { pin_self(i); worker(i); });
    }
    ~ThreadPool() {
        stop_.store(true);
        {
            std::lock_guard<std::mutex> lk(mu_);
            epoch_.fetch_add(1);
        }
        cv_.notify_all();
        { std::lock_guard<std::mutex> lk(mux_); }
        cvx_.notify_all();
        for (auto& t : workers_) t.join();
    }
    int size() const { return n_; }
    // exp_42: widen the pool to LB_PREFILL_THREADS workers (call only between parallel regions, from the thread that calls run()); no-op without extra workers.
    void set_wide(bool on) {
        if (n_total_ == n_base_ || on == wide_.load()) return;
        wide_.store(on);
        n_ = on ? n_total_ : n_base_;
        if (on && n_total_ > n_base_) { std::lock_guard<std::mutex> lk(mux_); cvx_.notify_all(); }
    }
    int base_size() const { return n_base_; }
    int wide_size() const { return n_total_; }

    // Runs fn(task) for task in [0, n_tasks) across all threads; returns when all are done.
    // (template + function_ref: no std::function construction / heap allocation per parallel region)
    template <class F>
    void run(int n_tasks, F&& fn) {
        if (n_tasks <= 0) return;
        if (n_ == 1 || n_tasks == 1 || n_tasks > 0xffff) { for (int i = 0; i < n_tasks; i++) fn(i); return; }
        using Fn = std::remove_reference_t<F>;
        FnRef ref{(const void*)&fn, [](const void* o, int i) { (*(const Fn*)o)(i); }};
        run_ref(n_tasks, ref);
    }

private:
    struct FnRef { const void* obj; void (*call)(const void*, int); };
    static bool pool_pad() { const char* e = lb::env_get("APEX_POOLPAD"); return e && std::atoi(e) != 0; }
    struct alignas(64) HotBlock { unsigned char b[5 * 64]; };
    HotBlock hot_;
    const int hot_stride_;
    std::atomic<uint64_t>& epoch_;
    std::atomic<int>& sleepers_;
    std::atomic<uint64_t>& word_;
    std::atomic<const FnRef*>& fn_;
    std::atomic<int>& done_;
    // VELTRA_PIN=c0,c1,c2,... (ranges such as 0-11 are allowed) pins pool thread i to CPU c[i % len] (Linux only; default: no pinning, the scheduler decides)
    std::vector<int> pin_;
    void parse_pin() {
        const char* e = lb::env_get("PIN");
        if (!e) return;
        std::string t(e);
        size_t p = 0;
        while (p < t.size()) {
            size_t q = t.find(',', p);
            if (q == std::string::npos) q = t.size();
            if (q > p) {   // "3" or a range "0-11"
                const std::string tok = t.substr(p, q - p);
                const size_t dash = tok.find('-', 1);
                const int lo = std::atoi(tok.c_str());
                const int hi = dash == std::string::npos ? lo : std::atoi(tok.c_str() + dash + 1);
                for (int c = lo; c <= std::max(lo, std::min(hi, lo + 4095)); c++) pin_.push_back(c);
            }
            p = q + 1;
        }
    }
    void pin_self(int i) {
        if (pin_.empty()) return;
        veltra::plat::pin_current_thread(pin_[i % pin_.size()]);   // pthread_setaffinity_np / SetThreadAffinityMask
    }
    // The thread that calls run() is pool thread 0. With LB_PIN set it is pinned on its first run() of this pool, wherever the pool was
    // built (the server builds it on the thread that loads the model and runs it from another one).
    static uint64_t next_uid() { static std::atomic<uint64_t> n{0}; return ++n; }
    const uint64_t uid_ = next_uid();
    void pin_caller() {
        thread_local uint64_t pinned_for = 0;
        if (pinned_for != uid_) { pinned_for = uid_; pin_self(0); }
    }
    void run_ref(int n_tasks, const FnRef& fn) {
        if (!pin_.empty()) pin_caller();
        const int64_t dg_t0 = dgs().tasks ? dg_now() : 0;
        const uint32_t id = ++run_id_;
        fn_.store(&fn, std::memory_order_relaxed);
        done_.store(0, std::memory_order_relaxed);
        word_.store(((uint64_t)id << 32) | ((uint64_t)n_tasks << 16), std::memory_order_seq_cst);
        {
            // publish the new epoch; sleeping workers are only notified when somebody actually sleeps
            std::lock_guard<std::mutex> lk(mu_);
            epoch_.store(id, std::memory_order_seq_cst);
        }
        if (sleepers_.load(std::memory_order_seq_cst) > 0) cv_.notify_all();
        drain(id);
        int spins = 0;
        while (done_.load(std::memory_order_acquire) < n_tasks) {
            if (++spins < 50000) cpu_relax(); else std::this_thread::yield();
        }
        if (dgs().tasks) { DgState& s = dgs(); s.region_ns[s.cur] += (double)(dg_now() - dg_t0); s.nreg[s.cur]++; s.ntask[s.cur] += n_tasks; s.nthr = n_; }
    }

    // Claim and run tasks of run `id` until none are left (or the word belongs to a different run).
    void drain(uint32_t id) {
        for (;;) {
            uint64_t v = word_.load(std::memory_order_seq_cst);
            if ((uint32_t)(v >> 32) != id) return;
            const uint32_t total = (uint32_t)((v >> 16) & 0xffff), cnt = (uint32_t)(v & 0xffff);
            if (cnt >= total) return;
            if (!word_.compare_exchange_weak(v, v + 1, std::memory_order_seq_cst)) continue;
            { const FnRef* r = fn_.load(std::memory_order_relaxed);
              if (dgs().tasks) { const int64_t t0 = dg_now(); r->call(r->obj, (int)cnt); dgs().busy[dgs().cur].fetch_add(dg_now() - t0, std::memory_order_relaxed); }
              else r->call(r->obj, (int)cnt); }
            done_.fetch_add(1, std::memory_order_release);
        }
    }
    void worker(int idx) {
        uint64_t seen = 0;
        const bool extra = idx >= n_base_;
        while (true) {
            if (extra && !wide_.load(std::memory_order_acquire)) {   // park prefill-only workers until the pool is widened
                std::unique_lock<std::mutex> lk(mux_);
                cvx_.wait(lk, [&] { return wide_.load() || stop_.load(); });
                if (stop_.load()) return;
                seen = epoch_.load(std::memory_order_acquire);   // join at the current epoch (never replay an old region)
                continue;
            }
            int spins = 0;
            while (epoch_.load(std::memory_order_acquire) == seen && !stop_.load(std::memory_order_relaxed)) {
                if (extra && !wide_.load(std::memory_order_relaxed)) break;
                ++spins;
                if (spins < 100000) { cpu_relax(); continue; }  // hot spin for a few tens of microseconds
                if (spins < 102000) { std::this_thread::yield(); continue; }
                std::unique_lock<std::mutex> lk(mu_);
                sleepers_.fetch_add(1, std::memory_order_seq_cst);
                cv_.wait(lk, [&] { return epoch_.load() != seen || stop_.load(); });
                sleepers_.fetch_sub(1, std::memory_order_seq_cst);
            }
            if (stop_.load()) return;
            if (extra && !wide_.load(std::memory_order_acquire)) continue;
            const uint64_t cur = epoch_.load(std::memory_order_acquire);
            if (cur == seen) continue;
            seen = cur;
            drain((uint32_t)cur);
        }
    }

    int n_ = 1, n_base_ = 1, n_total_ = 1;
    std::atomic<bool> wide_{false};
    std::mutex mux_;
    std::condition_variable cvx_;
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::atomic<bool> stop_{false};
    uint32_t run_id_ = 0;  // only touched by the thread calling run()
};

}  // namespace lb
