// SPDX-License-Identifier: Apache-2.0
// expert_disk: routed experts streamed from NVMe into a pool of GPU-visible pinned slots (onebox: DeepSeek-V4.1-Flash on
// ONE DGX Spark, onebox/PLAN.md). Ours (dsv41 recipe); the request path follows engram_disk.cpp's spin mode.
//
// Files: one packed file per MoE layer, its experts' records back to back in expert order, record e of K_e bits being
// K_e * unit_bytes long ([w1 trellis | w3 trellis | w2 trellis], exactly the bytes a bank slot holds; w1 and w3 are
// K_e * proj_bytes each), every record 4 KiB aligned. The experts' sign vectors (suh / svh, ~17 MB a layer) stay
// resident in the ordinary bank tensors.
//
// Pool: one cudaHostAlloc'ed mapped block (GB10: GPU reads it at ~229 GB/s against 236 GB/s for cudaMalloc, and
// O_DIRECT reads land in it directly; measured Dec 27), cut into one slot class per K (class c: n_c slots of
// K_c * unit_bytes). An expert only ever lives in its own K's class, and eviction stays inside a class. Each layer has
// six int64 [E] tables in
// registered mapped memory, read by the kernels at every launch:
//   off1 / off3 / off2: byte offsets of w1 / w3 / w2 from the pool base (exl3_smoe registers the pool as both banks),
//   abs1 / abs3 / abs2: the same as absolute device pointers (TensorFold's prompt tables).
// A table entry of an expert that is not resident points at whatever slot it last had (or slot 0): valid memory that
// no kernel reads, because every routed expert is made resident before the layer's expert kernels run.
//
// Request (decode and prefill alike, CUDA-graph capturable): `enqueue(layer, ids, stream)` puts on the stream
//   1. a copy of the layer's routed ids (int32 / int64, < 0 = unrouted) into the layer's pinned id buffer,
//   2. a write of ((layer + 1) << 20 | n) to the request word, 3. a wait until the done word is 1, 4. done = 0.
// Stream order makes 2 happen after every earlier kernel on the stream finished, so no kernel reads a slot while the
// reader replaces it. The reader thread (one per ExpertDisk) spins on the request word, finds the missing experts,
// evicts the lowest-scored resident experts of the same class that this request does not use, reads the missing records with native
// AIO (O_DIRECT, chunked, all in flight at once) straight into their slots, rewrites the tables and sets done.
//
// Prompt prefetch: after a request of at least prefetch_min_ids routed ids (a prompt chunk, which touches nearly every
// expert of every layer), the reader starts reading the next layer's missing experts on a second AIO context while the
// GPU computes this layer, into slots this layer does not use; the next request waits for those reads, so a chunk's
// reads overlap its compute instead of adding to it.
//
// Decode hint (lookahead): `hint(layer, ids, stream)` puts on the stream a copy of a guess of `layer`'s routed ids
// (ranked, best first, e.g. layer's router applied to the previous layer's MoE input) into the hint buffer and a write
// of the hint word, with no wait. The reader takes the hint before any request, and reads up to hint_max of the guessed
// experts that are not resident on the prefetch AIO context, into slots neither the request just served nor `layer`
// holds, while the GPU computes. The next request (normally `layer`'s) waits for those reads like a prompt prefetch.
// hint_used counts hinted records the following request of that layer actually routed.
//
// Scores: a decayed routing count per (layer, expert), started from a prior (the calibration routing share times
// prior_tokens), +1 per routed token, halving every half_life tokens (one token = one row through every layer). The
// initial fill loads the highest-prior experts into every slot.
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <linux/aio_abi.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstring>
#include <mutex>
#include <numeric>
#include <sched.h>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using MemopFn = CUresult (*)(CUstream, CUdeviceptr, cuuint32_t, unsigned int);
struct Memops {
  MemopFn write = nullptr, wait = nullptr;
  Memops() {
    void* h = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!h) return;
    auto sym = [h](const char* a, const char* b) { void* p = dlsym(h, a); return p ? p : dlsym(h, b); };
    write = reinterpret_cast<MemopFn>(sym("cuStreamWriteValue32_v2", "cuStreamWriteValue32"));
    wait = reinterpret_cast<MemopFn>(sym("cuStreamWaitValue32_v2", "cuStreamWaitValue32"));
  }
};
const Memops& memops() {
  static Memops m;
  return m;
}

inline int64_t now_ns() {
  timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return ts.tv_sec * 1000000000LL + ts.tv_nsec;
}

inline void cpu_relax() {
#if defined(__aarch64__)
  asm volatile("isb" ::: "memory");
#elif defined(__x86_64__)
  __builtin_ia32_pause();
#endif
}

void check_cuda(cudaError_t e, const char* what) {
  if (e != cudaSuccess) throw std::runtime_error(std::string("expert_disk: ") + what + ": " + cudaGetErrorString(e));
}

constexpr int64_t kAlign = 4096;
constexpr int kDone = 32;            // ctl word of the done flag (its own 128 B line)
constexpr int kHint = 64;            // ctl word of the decode hint: (layer + 1) << 20 | n, kHintI64 for int64 ids
constexpr int32_t kHintI64 = 1 << 30;
constexpr int64_t kMaxHint = 4096;   // ids in one hint (the hint buffer follows the 4 KiB control block)
constexpr int kLayerShift = 20;      // request word: (layer + 1) << 20 | n
constexpr int64_t kMaxIds = (1 << kLayerShift) - 1;

}  // namespace

class ExpertDisk {
 public:
  // files: one per layer; kbits: [layers * E] K of every expert; unit_bytes: record bytes per bit of K (w1 + w3 + w2),
  // proj_bytes: w1's (= w3's) bytes per bit of K; class_k / class_n: the pool's slot classes (K, slots); prior:
  // [layers * E] routing shares (any non-negative scale) or empty; host_alloc: pool in cudaHostAlloc memory (else
  // 2 MiB-aligned malloc with THP, registered); chunk_bytes: AIO piece size (multiple of 4 KiB); queue_depth: pieces
  // in flight.
  ExpertDisk(std::vector<std::string> files, int64_t num_experts, std::vector<int64_t> kbits, int64_t unit_bytes,
             int64_t proj_bytes, std::vector<int64_t> class_k, std::vector<int64_t> class_n, int64_t max_ids,
             std::vector<double> prior, double prior_tokens, double half_life, int64_t top_k, int64_t queue_depth,
             int64_t chunk_bytes, bool host_alloc, int64_t spin_ms, int64_t prefetch_min_ids)
      : L_(static_cast<int>(files.size())), E_(num_experts), max_ids_(max_ids), top_k_(std::max<int64_t>(1, top_k)),
        chunk_(chunk_bytes), qd_(static_cast<int>(queue_depth)), host_alloc_(host_alloc),
        spin_ns_(spin_ms * 1000000LL), pf_min_(prefetch_min_ids) {
    if (L_ <= 0 || E_ <= 0 || L_ > 256) throw std::runtime_error("expert_disk: 1..256 layers and at least one expert");
    if (chunk_ % kAlign || chunk_ <= 0) throw std::runtime_error("expert_disk: chunk size must be a 4 KiB multiple");
    if (kbits.size() != static_cast<size_t>(L_) * E_) throw std::runtime_error("expert_disk: kbits size != layers * E");
    if (class_k.empty() || class_k.size() != class_n.size() || class_k.size() > 16)
      throw std::runtime_error("expert_disk: 1..16 slot classes, one count per K");
    if (unit_bytes <= 0 || proj_bytes <= 0 || proj_bytes % 16 || 2 * proj_bytes >= unit_bytes)
      throw std::runtime_error("expert_disk: bad unit / proj bytes");
    if (max_ids_ <= 0 || max_ids_ > kMaxIds) throw std::runtime_error("expert_disk: max_ids out of range");
    if (qd_ < 1 || qd_ > 1024) throw std::runtime_error("expert_disk: queue_depth 1..1024");
    if (!memops().write || !memops().wait) throw std::runtime_error("expert_disk: libcuda has no stream memory operations");
    if (!prior.empty() && prior.size() != static_cast<size_t>(L_) * E_) throw std::runtime_error("expert_disk: prior size");
    check_cuda(cudaGetDevice(&dev_), "cudaGetDevice");

    // classes: K -> record bytes, part offsets; every expert's class; the per-layer need (a request may route every
    // expert of a layer, so a class holds at least its largest per-layer count)
    const int C = static_cast<int>(class_k.size());
    ck_ = class_k;
    for (int c = 0; c < C; c++) {
      const int64_t k = class_k[c];
      if (k < 1 || k > 8) throw std::runtime_error("expert_disk: class K 1..8");
      for (int d = 0; d < c; d++) if (class_k[d] == k) throw std::runtime_error("expert_disk: duplicate class K");
      crec_.push_back(k * unit_bytes);
      if (crec_.back() % kAlign) throw std::runtime_error("expert_disk: K" + std::to_string(k) + " record is not a 4 KiB multiple");
      cpo_.push_back({0, k * proj_bytes, 2 * k * proj_bytes});
    }
    cls_.assign(static_cast<size_t>(L_) * E_, 0);
    foff_.assign(static_cast<size_t>(L_) * E_, 0);
    std::vector<int64_t> total(C, 0), need(C, 0), file_len(L_, 0);
    for (int l = 0; l < L_; l++) {
      std::vector<int64_t> per(C, 0);
      int64_t off = 0;
      for (int64_t e = 0; e < E_; e++) {
        const size_t le = static_cast<size_t>(l) * E_ + e;
        int c = -1;
        for (int d = 0; d < C; d++) if (class_k[d] == kbits[le]) c = d;
        if (c < 0) throw std::runtime_error("expert_disk: an expert's K" + std::to_string(kbits[le]) + " has no slot class");
        cls_[le] = static_cast<int8_t>(c);
        foff_[le] = off;
        off += crec_[c];
        per[c]++;
        total[c]++;
      }
      file_len[l] = off;
      for (int c = 0; c < C; c++) need[c] = std::max(need[c], per[c]);
    }
    int64_t slot0 = 0, byte0 = 0;
    for (int c = 0; c < C; c++) {
      int64_t n = std::min(class_n[c], total[c]);
      if (n < need[c])
        throw std::runtime_error("expert_disk: class K" + std::to_string(class_k[c]) + " has " + std::to_string(n) +
                                 " slots, a layer has " + std::to_string(need[c]) + " experts at that K");
      cbase_.push_back(slot0);
      cn_.push_back(n);
      for (int64_t j = 0; j < n; j++) {
        slot_off_.push_back(byte0 + j * crec_[c]);
        slot_cls_.push_back(static_cast<int8_t>(c));
      }
      slot0 += n;
      byte0 += n * crec_[c];
    }
    slots_ = slot0;
    pool_bytes_ = static_cast<size_t>(byte0);

    for (int l = 0; l < L_; l++) {
      const std::string& f = files[l];
      int fd = ::open(f.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT);
      if (fd < 0) throw std::runtime_error("expert_disk: cannot open (O_DIRECT) " + f + ": " + std::strerror(errno));
      off_t sz = ::lseek(fd, 0, SEEK_END);
      if (sz < file_len[l]) { ::close(fd); throw std::runtime_error("expert_disk: " + f + " is shorter than its records"); }
      fds_.push_back(fd);
    }

    // pool
    const size_t pool_bytes = pool_bytes_;
    if (host_alloc_) {
      check_cuda(cudaHostAlloc(&pool_, pool_bytes, cudaHostAllocMapped | cudaHostAllocPortable), "cudaHostAlloc(pool)");
    } else {
      if (posix_memalign(&pool_, 2 << 20, pool_bytes) != 0) throw std::runtime_error("expert_disk: posix_memalign(pool)");
      madvise(pool_, pool_bytes, MADV_HUGEPAGE);
      std::memset(pool_, 0, pool_bytes);
      check_cuda(cudaHostRegister(pool_, pool_bytes, cudaHostRegisterMapped | cudaHostRegisterPortable), "cudaHostRegister(pool)");
    }
    void* d = nullptr;
    check_cuda(cudaHostGetDevicePointer(&d, pool_, 0), "cudaHostGetDevicePointer(pool)");
    pool_dev_ = reinterpret_cast<uint8_t*>(d);

    // tables + id buffers + control, one registered block
    tab_words_ = static_cast<size_t>(L_) * 6 * E_;
    const size_t ids_bytes = static_cast<size_t>(L_) * max_ids_ * 8;
    meta_bytes_ = ((tab_words_ * 8 + ids_bytes + 4096 + kMaxHint * 8 + kAlign - 1) / kAlign) * kAlign;
    if (posix_memalign(&meta_, kAlign, meta_bytes_) != 0) throw std::runtime_error("expert_disk: posix_memalign(meta)");
    std::memset(meta_, 0, meta_bytes_);
    check_cuda(cudaHostRegister(meta_, meta_bytes_, cudaHostRegisterMapped | cudaHostRegisterPortable), "cudaHostRegister(meta)");
    check_cuda(cudaHostGetDevicePointer(&d, meta_, 0), "cudaHostGetDevicePointer(meta)");
    meta_dev_ = reinterpret_cast<uint8_t*>(d);
    tab_ = static_cast<int64_t*>(meta_);
    ids_ = reinterpret_cast<uint8_t*>(meta_) + tab_words_ * 8;
    ctl_ = reinterpret_cast<int32_t*>(ids_ + ids_bytes);
    ctl_dev_ = reinterpret_cast<CUdeviceptr>(meta_dev_ + (reinterpret_cast<uint8_t*>(ctl_) - reinterpret_cast<uint8_t*>(meta_)));
    hint_ = reinterpret_cast<uint8_t*>(ctl_) + 4096;
    hint_dev_ = meta_dev_ + (hint_ - reinterpret_cast<uint8_t*>(meta_));
    ids_i64_.assign(L_, 1);

    slot_of_.assign(static_cast<size_t>(L_) * E_, -1);
    owner_.assign(slots_, -1);
    score_.assign(static_cast<size_t>(L_) * E_, 0.0);
    in_use_.assign(slots_, 0);
    cnt_.assign(E_, 0);
    need_mark_.assign(E_, 0);
    hseen_.assign(E_, 0);
    growth_ = half_life > 0 ? std::pow(2.0, 1.0 / half_life) : 1.0;
    if (!prior.empty()) for (size_t i = 0; i < score_.size(); i++) score_[i] = std::max(0.0, prior[i]) * prior_tokens;
    for (int l = 0; l < L_; l++) for (int64_t e = 0; e < E_; e++) set_tables(l, e, -1);

    reader_init(sync_);
    reader_init(pf_);
  }

  ~ExpertDisk() {
    stop_.store(true);
    if (thread_.joinable()) thread_.join();
    if (sync_.ctx) syscall(SYS_io_destroy, sync_.ctx);
    if (pf_.ctx) syscall(SYS_io_destroy, pf_.ctx);
    for (int fd : fds_) ::close(fd);
    if (meta_) { cudaHostUnregister(meta_); free(meta_); }
    if (pool_) {
      if (host_alloc_) cudaFreeHost(pool_);
      else { cudaHostUnregister(pool_); free(pool_); }
    }
    cudaGetLastError();
  }

  // Load the highest-scored experts into every slot (call once, before the reader starts). Returns seconds taken.
  double fill() {
    std::lock_guard<std::mutex> g(mu_);
    const int64_t t0 = now_ns();
    std::vector<int64_t> order(static_cast<size_t>(L_) * E_);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int64_t a, int64_t b) { return score_[a] > score_[b]; });
    loads_.clear();
    std::vector<int64_t> used(cn_.size(), 0);
    for (int64_t le : order) {
      const int c = cls_[le];
      if (used[c] == cn_[c]) continue;
      const int64_t s = cbase_[c] + used[c]++;
      if (owner_[s] >= 0) continue;
      assign(le, s);
      loads_.push_back(le);
    }
    read_loads();
    for (int64_t le : loads_) set_tables(static_cast<int>(le / E_), le % E_, slot_of_[le]);
    std::atomic_thread_fence(std::memory_order_seq_cst);
    return (now_ns() - t0) / 1e9;
  }

  // Start the reader thread (after fill); cpu >= 0 pins it to that core.
  void start(int64_t cpu) {
    if (thread_.joinable()) return;
    thread_ = std::thread([this, cpu] {
      if (cpu >= 0) {
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(static_cast<int>(cpu), &set);
        sched_setaffinity(0, sizeof(set), &set);
      }
      loop();
    });
  }

  // Put the layer's residency request on `stream` (see the header). ids: contiguous int32 / int64 CUDA tensor.
  void enqueue(int64_t layer, torch::Tensor ids, int64_t stream) {
    check_layer(layer);
    TORCH_CHECK(ids.is_cuda() && ids.is_contiguous(), "expert_disk: ids must be a contiguous CUDA tensor");
    TORCH_CHECK(ids.scalar_type() == torch::kInt || ids.scalar_type() == torch::kLong, "expert_disk: ids int32 / int64");
    const int64_t n = ids.numel();
    TORCH_CHECK(n <= max_ids_, "expert_disk: ", n, " ids > max_ids ", max_ids_);
    if (n == 0) return;
    const bool i64 = ids.scalar_type() == torch::kLong;
    ids_i64_[layer] = i64 ? 1 : 0;  // fixed per layer for the model's life (vLLM's topk ids keep one dtype)
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    uint8_t* dst = meta_dev_ + tab_words_ * 8 + static_cast<size_t>(layer) * max_ids_ * 8;
    check_cuda(cudaMemcpyAsync(dst, ids.data_ptr(), n * (i64 ? 8 : 4), cudaMemcpyDefault, st), "cudaMemcpyAsync(ids)");
    const Memops& m = memops();
    const cuuint32_t req = static_cast<cuuint32_t>(((layer + 1) << kLayerShift) | n);
    CUresult r = m.write(reinterpret_cast<CUstream>(st), ctl_dev_, req, CU_STREAM_WRITE_VALUE_DEFAULT);
    if (r == CUDA_SUCCESS) r = m.wait(reinterpret_cast<CUstream>(st), ctl_dev_ + kDone * 4, 1, CU_STREAM_WAIT_VALUE_EQ);
    if (r == CUDA_SUCCESS) r = m.write(reinterpret_cast<CUstream>(st), ctl_dev_ + kDone * 4, 0, CU_STREAM_WRITE_VALUE_DEFAULT);
    if (r != CUDA_SUCCESS) throw std::runtime_error("expert_disk: stream memory operation failed: " + std::to_string(r));
  }

  // Put a decode hint for `layer` on `stream` (see the header): ids contiguous int32 / int64 CUDA, ranked best first.
  void hint(int64_t layer, torch::Tensor ids, int64_t stream) {
    check_layer(layer);
    TORCH_CHECK(ids.is_cuda() && ids.is_contiguous(), "expert_disk: hint ids must be a contiguous CUDA tensor");
    TORCH_CHECK(ids.scalar_type() == torch::kInt || ids.scalar_type() == torch::kLong, "expert_disk: hint ids int32 / int64");
    const int64_t n = ids.numel();
    TORCH_CHECK(n <= kMaxHint, "expert_disk: ", n, " hint ids > ", kMaxHint);
    if (n == 0) return;
    const bool i64 = ids.scalar_type() == torch::kLong;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    check_cuda(cudaMemcpyAsync(hint_dev_, ids.data_ptr(), n * (i64 ? 8 : 4), cudaMemcpyDefault, st), "cudaMemcpyAsync(hint)");
    const cuuint32_t w = static_cast<cuuint32_t>(((layer + 1) << kLayerShift) | n | (i64 ? kHintI64 : 0));
    CUresult r = memops().write(reinterpret_cast<CUstream>(st), ctl_dev_ + kHint * 4, w, CU_STREAM_WRITE_VALUE_DEFAULT);
    if (r != CUDA_SUCCESS) throw std::runtime_error("expert_disk: hint stream write failed: " + std::to_string(r));
  }
  // The same in the calling thread (tests, tools): ids on the CPU; the reads start, settle() finishes them.
  void hint_cpu(int64_t layer, torch::Tensor ids) {
    check_layer(layer);
    TORCH_CHECK(!ids.is_cuda() && ids.is_contiguous(), "expert_disk: hint_cpu takes contiguous CPU ids");
    auto l = ids.to(torch::kLong);
    std::lock_guard<std::mutex> g(mu_);
    hint_start(static_cast<int>(layer), l.data_ptr<int64_t>(), true, std::min<int64_t>(l.numel(), kMaxHint));
  }
  // at most this many records read per hint (0 = hints ignored)
  void set_hint_max(int64_t n) { hint_max_ = std::max<int64_t>(0, n); }

  // Serve a request in the calling thread (tests, tools): ids on the CPU. Not concurrent with GPU requests.
  void request_cpu(int64_t layer, torch::Tensor ids) {
    check_layer(layer);
    TORCH_CHECK(!ids.is_cuda() && ids.is_contiguous(), "expert_disk: request_cpu takes contiguous CPU ids");
    auto l = ids.to(torch::kLong);
    std::lock_guard<std::mutex> g(mu_);
    pf_finish();
    serve(static_cast<int>(layer), l.data_ptr<int64_t>(), true, l.numel());
  }

  // Views (CUDA tensors over the pinned memory; valid while this object lives)
  torch::Tensor pool() const {
    return torch::from_blob(pool_dev_, {static_cast<int64_t>(pool_bytes_)},
                            torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCUDA, dev_));
  }
  // kind 0..5: off1, off3, off2, abs1, abs3, abs2
  torch::Tensor table(int64_t layer, int64_t kind) const {
    check_layer(layer);
    TORCH_CHECK(kind >= 0 && kind < 6, "expert_disk: table kind 0..5");
    return torch::from_blob(meta_dev_ + (static_cast<size_t>(layer) * 6 + kind) * E_ * 8, {E_},
                            torch::TensorOptions().dtype(torch::kLong).device(torch::kCUDA, dev_));
  }
  // slot of each expert of a layer (-1 = not resident), a CPU copy
  torch::Tensor slots_of(int64_t layer) {
    check_layer(layer);
    std::lock_guard<std::mutex> g(mu_);
    auto t = torch::empty({E_}, torch::kLong);
    std::memcpy(t.data_ptr<int64_t>(), &slot_of_[static_cast<size_t>(layer) * E_], E_ * 8);
    return t;
  }

  // requests, ids, hits, misses, bytes read (misses + prefetch), serve ns total, serve ns max, read errors, read ns
  // total (the serve path's reads only), prefetched records, ns requests waited for unfinished prefetch reads, bytes
  // of those prefetched records, hints taken, records read for hints, of those the next request routed, hints dropped
  // (a prefetch was still running)
  std::vector<int64_t> stats() const {
    return {requests_.load(), ids_seen_.load(), hits_.load(), misses_.load(), bytes_.load(), serve_ns_.load(),
            serve_max_ns_.load(), errors_.load(), read_ns_.load(), pf_loads_.load(), pf_wait_ns_.load(),
            pf_bytes_.load(), hint_reqs_.load(), hint_loads_.load(), hint_used_.load(), hint_drops_.load()};
  }
  // finish any prefetch in flight (tests, tools)
  void settle() {
    std::lock_guard<std::mutex> g(mu_);
    pf_finish();
  }
  std::vector<int64_t> layer_misses() const {
    std::vector<int64_t> v(L_);
    for (int l = 0; l < L_; l++) v[l] = layer_miss_[l].load();
    return v;
  }
  void reset_stats() {
    requests_ = 0; ids_seen_ = 0; hits_ = 0; misses_ = 0; bytes_ = 0; serve_ns_ = 0; serve_max_ns_ = 0; read_ns_ = 0;
    pf_loads_ = 0; pf_wait_ns_ = 0; pf_bytes_ = 0;
    hint_reqs_ = 0; hint_loads_ = 0; hint_used_ = 0; hint_drops_ = 0;
    for (int l = 0; l < L_; l++) layer_miss_[l] = 0;
  }
  int64_t num_slots() const { return slots_; }
  int64_t pool_bytes() const { return static_cast<int64_t>(pool_bytes_); }
  // slots per class, in class order
  std::vector<int64_t> class_slots() const { return cn_; }
  std::string mode() const {
    std::string cls;
    for (size_t c = 0; c < cn_.size(); c++)
      cls += (c ? " + " : "") + std::to_string(cn_[c]) + " x K" + std::to_string(ck_[c]) + " (" +
             std::to_string(crec_[c]) + " B)";
    return std::string(host_alloc_ ? "cudaHostAlloc" : "registered malloc (THP)") + " pool, " + std::to_string(slots_) +
           " slots: " + cls + ", native AIO O_DIRECT, " + std::to_string(qd_) + " x " +
           std::to_string(chunk_ >> 10) + " KiB in flight" +
           (pf_min_ > 0 ? ", prompt prefetch from " + std::to_string(pf_min_) + " ids" : std::string());
  }

 private:
  void check_layer(int64_t layer) const {
    if (layer < 0 || layer >= L_) throw std::runtime_error("expert_disk: layer out of range");
  }
  int64_t rec_of(int64_t le) const { return crec_[cls_[le]]; }
  // slot < 0: the first slot of the expert's class (valid memory no kernel reads, see the header)
  void set_tables(int l, int64_t e, int64_t slot) {
    int64_t* t = tab_ + static_cast<size_t>(l) * 6 * E_;
    const int c = cls_[static_cast<size_t>(l) * E_ + e];
    const int64_t base = slot_off_[slot >= 0 ? slot : cbase_[c]];
    for (int k = 0; k < 3; k++) {
      __atomic_store_n(&t[k * E_ + e], base + cpo_[c][k], __ATOMIC_RELAXED);
      __atomic_store_n(&t[(3 + k) * E_ + e], reinterpret_cast<int64_t>(pool_dev_) + base + cpo_[c][k], __ATOMIC_RELAXED);
    }
  }
  // the lowest-scored k slots of class c among the candidates (in cand_), moved to its front
  void victims(int c, size_t k) {
    auto sc = [&](int64_t s) { return owner_[s] < 0 ? -1.0 : score_[owner_[s]]; };
    if (cand_.size() < k) throw std::runtime_error("expert_disk: not enough free K" + std::to_string(ck_[c]) + " slots");
    if (k > 0 && k < cand_.size())
      std::nth_element(cand_.begin(), cand_.begin() + (k - 1), cand_.end(), [&](int64_t a, int64_t b) { return sc(a) < sc(b); });
  }
  void assign(int64_t le, int64_t s) {
    const int64_t old = owner_[s];
    if (old >= 0) slot_of_[old] = -1;
    owner_[s] = le;
    slot_of_[le] = s;
  }

  void loop() {
    int64_t last = now_ns();
    while (!stop_.load(std::memory_order_relaxed)) {
      const int32_t hw = __atomic_load_n(&ctl_[kHint], __ATOMIC_ACQUIRE);
      if (hw != 0) {
        __atomic_store_n(&ctl_[kHint], 0, __ATOMIC_RELAXED);
        try {
          std::lock_guard<std::mutex> g(mu_);
          const int hl = ((hw & ~kHintI64) >> kLayerShift) - 1;
          if (hl < 0 || hl >= L_) errors_.fetch_add(1);
          else hint_start(hl, hint_, (hw & kHintI64) != 0, hw & kMaxIds);
        } catch (...) {
          errors_.fetch_add(1);
        }
        last = now_ns();
        continue;
      }
      const int32_t req = __atomic_load_n(&ctl_[0], __ATOMIC_ACQUIRE);
      if (req == 0) {
        if (pf_.active()) {
          std::lock_guard<std::mutex> g(mu_);
          pf_poll(false);
          last = now_ns();
          continue;
        }
        if (now_ns() - last > spin_ns_) std::this_thread::sleep_for(std::chrono::microseconds(50));
        else cpu_relax();
        continue;
      }
      __atomic_store_n(&ctl_[0], 0, __ATOMIC_RELAXED);
      const int layer = (req >> kLayerShift) - 1;
      const int64_t n = req & kMaxIds;
      try {
        std::lock_guard<std::mutex> g(mu_);
        pf_finish();
        if (layer >= 0 && layer < L_)
          serve(layer, ids_ + static_cast<size_t>(layer) * max_ids_ * 8, ids_i64_[layer] != 0, n);
        else
          errors_.fetch_add(1);
      } catch (...) {
        errors_.fetch_add(1);  // the GPU must not hang on a failed serve; errors() tells the caller
      }
      std::atomic_thread_fence(std::memory_order_seq_cst);
      __atomic_store_n(&ctl_[kDone], 1, __ATOMIC_RELEASE);
      last = now_ns();
    }
  }

  // Make every routed expert of `layer` resident and its table entries current.
  void serve(int layer, const void* ids, bool i64, int64_t n) {
    const int64_t t0 = now_ns();
    epoch_++;
    need_.clear();
    int64_t routed = 0;
    for (int64_t i = 0; i < n; i++) {
      const int64_t e = i64 ? static_cast<const int64_t*>(ids)[i] : static_cast<const int32_t*>(ids)[i];
      if (e < 0 || e >= E_) continue;
      routed++;
      if (cnt_[e]++ == 0) { need_.push_back(e); need_mark_[e] = epoch_; }
    }
    if (!hint_last_.empty()) {      // the last hint's records: how many this request of its layer routes
      if (hint_layer_ == layer)
        for (int64_t le : hint_last_) if (need_mark_[le % E_] == epoch_) hint_used_.fetch_add(1);
      hint_last_.clear();
    }
    // age the scores: one token = top_k routed ids through every layer
    inc_ *= std::pow(growth_, static_cast<double>(routed) / (static_cast<double>(top_k_) * L_));
    if (inc_ > 1e200) { for (double& s : score_) s /= inc_; inc_ = 1.0; }
    miss_.clear();
    const size_t lbase = static_cast<size_t>(layer) * E_;
    for (int64_t e : need_) {
      score_[lbase + e] += cnt_[e] * inc_;
      cnt_[e] = 0;
      const int64_t s = slot_of_[lbase + e];
      if (s >= 0) in_use_[s] = epoch_;
      else miss_.push_back(e);
    }
    hits_.fetch_add(static_cast<int64_t>(need_.size() - miss_.size()));
    ids_seen_.fetch_add(routed);
    requests_.fetch_add(1);
    if (!miss_.empty()) {
      // victims, per class: the lowest-scored resident slots of the class this request does not use
      const size_t k = miss_.size();
      loads_.clear();
      for (size_t c = 0; c < cn_.size(); c++) {
        cmiss_.clear();
        for (int64_t e : miss_) if (cls_[lbase + e] == static_cast<int8_t>(c)) cmiss_.push_back(e);
        if (cmiss_.empty()) continue;
        cand_.clear();
        for (int64_t s = cbase_[c]; s < cbase_[c] + cn_[c]; s++) if (in_use_[s] != epoch_) cand_.push_back(s);
        victims(static_cast<int>(c), cmiss_.size());
        for (size_t j = 0; j < cmiss_.size(); j++) {
          const int64_t le = lbase + cmiss_[j];
          assign(le, cand_[j]);
          in_use_[cand_[j]] = epoch_;
          loads_.push_back(le);
        }
      }
      const int64_t r0 = now_ns();
      read_loads();
      read_ns_.fetch_add(now_ns() - r0);
      for (int64_t le : loads_) set_tables(layer, le % E_, slot_of_[le]);
      misses_.fetch_add(static_cast<int64_t>(k));
      layer_miss_[layer].fetch_add(static_cast<int64_t>(k));
    }
    const int64_t dt = now_ns() - t0;
    serve_ns_.fetch_add(dt);
    if (dt > serve_max_ns_.load()) serve_max_ns_.store(dt);
    if (pf_min_ > 0 && routed >= pf_min_ && layer + 1 < L_) pf_start(layer + 1);
  }

  // Prompt prefetch of layer nl's missing experts, highest score first, into slots that neither the request just served
  // (epoch_) nor layer nl itself holds; reads start now and finish in pf_poll / pf_finish.
  void pf_start(int nl) {
    const size_t nb = static_cast<size_t>(nl) * E_;
    pf_loads_v_.clear();
    for (size_t c = 0; c < cn_.size(); c++) {
      pf_list_.clear();
      for (int64_t e = 0; e < E_; e++) if (slot_of_[nb + e] < 0 && cls_[nb + e] == static_cast<int8_t>(c)) pf_list_.push_back(e);
      if (pf_list_.empty()) continue;
      cand_.clear();
      for (int64_t s = cbase_[c]; s < cbase_[c] + cn_[c]; s++) {
        const int64_t o = owner_[s];
        if (in_use_[s] != epoch_ && !(o >= static_cast<int64_t>(nb) && o < static_cast<int64_t>(nb + E_))) cand_.push_back(s);
      }
      const size_t k = std::min(pf_list_.size(), cand_.size());
      if (k == 0) continue;
      std::sort(pf_list_.begin(), pf_list_.end(), [&](int64_t a, int64_t b) { return score_[nb + a] > score_[nb + b]; });
      victims(static_cast<int>(c), k);
      for (size_t j = 0; j < k; j++) {
        const int64_t le = nb + pf_list_[j];
        assign(le, cand_[j]);
        pf_loads_v_.push_back(le);
      }
    }
    if (pf_loads_v_.empty()) return;
    begin(pf_, pf_loads_v_);
    step(pf_, pf_loads_v_, false);
  }
  // Decode hint: up to hint_max_ of the guessed experts of layer nl that are not resident, in the guess's order, into
  // slots neither the request just served (epoch_) nor layer nl holds; reads on the prefetch context (pf_poll /
  // pf_finish), like pf_start.
  void hint_start(int nl, const void* ids, bool i64, int64_t n) {
    hint_reqs_.fetch_add(1);
    if (hint_max_ <= 0) return;
    if (pf_.loads != nullptr) pf_poll(false);           // a finished prefetch is booked; a running one keeps the context
    if (pf_.loads != nullptr) { hint_drops_.fetch_add(1); return; }
    const size_t nb = static_cast<size_t>(nl) * E_;
    hint_epoch_++;
    pf_list_.clear();
    for (int64_t i = 0; i < n && static_cast<int64_t>(pf_list_.size()) < hint_max_; i++) {
      const int64_t e = i64 ? static_cast<const int64_t*>(ids)[i] : static_cast<const int32_t*>(ids)[i];
      if (e < 0 || e >= E_ || hseen_[e] == hint_epoch_) continue;
      hseen_[e] = hint_epoch_;
      if (slot_of_[nb + e] < 0) pf_list_.push_back(e);
    }
    pf_loads_v_.clear();
    for (size_t c = 0; c < cn_.size(); c++) {
      cmiss_.clear();
      for (int64_t e : pf_list_) if (cls_[nb + e] == static_cast<int8_t>(c)) cmiss_.push_back(e);
      if (cmiss_.empty()) continue;
      cand_.clear();
      for (int64_t s = cbase_[c]; s < cbase_[c] + cn_[c]; s++) {
        const int64_t o = owner_[s];
        if (in_use_[s] != epoch_ && !(o >= static_cast<int64_t>(nb) && o < static_cast<int64_t>(nb + E_))) cand_.push_back(s);
      }
      const size_t k = std::min(cmiss_.size(), cand_.size());
      if (k == 0) continue;
      victims(static_cast<int>(c), k);
      for (size_t j = 0; j < k; j++) {
        const int64_t le = nb + cmiss_[j];
        assign(le, cand_[j]);
        pf_loads_v_.push_back(le);
      }
    }
    hint_layer_ = nl;
    hint_last_ = pf_loads_v_;
    if (pf_loads_v_.empty()) return;
    hint_loads_.fetch_add(static_cast<int64_t>(pf_loads_v_.size()));
    begin(pf_, pf_loads_v_);
    step(pf_, pf_loads_v_, false);
  }
  void pf_poll(bool block) {
    if (pf_.loads == nullptr) return;
    while (pf_.active()) {
      step(pf_, pf_loads_v_, block);
      if (!block) break;
    }
    if (!pf_.active()) {
      for (int64_t le : pf_loads_v_) set_tables(static_cast<int>(le / E_), le % E_, slot_of_[le]);
      pf_loads_.fetch_add(static_cast<int64_t>(pf_loads_v_.size()));
      for (int64_t le : pf_loads_v_) { bytes_.fetch_add(rec_of(le)); pf_bytes_.fetch_add(rec_of(le)); }
      pf_.loads = nullptr;
    }
  }
  void pf_finish() {
    if (pf_.loads == nullptr) return;
    const int64_t t0 = now_ns();
    const bool was = pf_.active();
    pf_poll(true);
    if (was) pf_wait_ns_.fetch_add(now_ns() - t0);
  }

  // AIO reader: one context, qd_ pieces in flight, a job = a list of records (layer * E + expert) into their slots,
  // cut into pieces of at most chunk_ bytes (records of different K have different piece counts).
  struct Piece { int64_t le, off, len; };
  struct Reader {
    aio_context_t ctx = 0;
    std::vector<iocb> cbs;
    std::vector<iocb*> ptrs;
    std::vector<int64_t> piece_of;
    std::vector<int> free_q;
    std::vector<Piece> pieces;
    const std::vector<int64_t>* loads = nullptr;
    int64_t total = 0, next = 0, done = 0, inflight = 0;
    bool active() const { return loads != nullptr && done < total; }
  };
  void reader_init(Reader& r) {
    if (syscall(SYS_io_setup, qd_, &r.ctx) != 0) throw std::runtime_error(std::string("expert_disk: io_setup: ") + std::strerror(errno));
    r.cbs.resize(qd_);
    r.ptrs.resize(qd_);
    r.piece_of.resize(qd_);
    r.free_q.resize(qd_);
    std::iota(r.free_q.begin(), r.free_q.end(), 0);
  }
  void begin(Reader& r, const std::vector<int64_t>& loads) {
    r.loads = &loads;
    r.pieces.clear();
    for (int64_t le : loads) {
      const int64_t rec = rec_of(le);
      for (int64_t off = 0; off < rec; off += chunk_) r.pieces.push_back({le, off, std::min(chunk_, rec - off)});
    }
    r.total = static_cast<int64_t>(r.pieces.size());
    r.next = r.done = r.inflight = 0;
  }
  // submit what fits, then reap completions (block: wait for at least one while any is in flight)
  void step(Reader& r, const std::vector<int64_t>& loads, bool block) {
    int k = 0;
    while (r.next < r.total && !r.free_q.empty()) {
      const Piece& pc = r.pieces[r.next];
      const int q = r.free_q.back();
      r.free_q.pop_back();
      iocb& cb = r.cbs[q];
      std::memset(&cb, 0, sizeof(cb));
      cb.aio_lio_opcode = IOCB_CMD_PREAD;
      cb.aio_fildes = static_cast<uint32_t>(fds_[pc.le / E_]);
      cb.aio_buf = reinterpret_cast<uint64_t>(static_cast<uint8_t*>(pool_) + slot_off_[slot_of_[pc.le]] + pc.off);
      cb.aio_nbytes = static_cast<uint64_t>(pc.len);
      cb.aio_offset = foff_[pc.le] + pc.off;
      cb.aio_data = static_cast<uint64_t>(q);
      r.piece_of[q] = r.next++;
      r.ptrs[k++] = &cb;
    }
    if (k) {
      long sub = syscall(SYS_io_submit, r.ctx, k, r.ptrs.data());
      if (sub < 0) sub = 0;
      for (int j = static_cast<int>(sub); j < k; j++) r.free_q.push_back(static_cast<int>(r.ptrs[j]->aio_data));
      r.next -= k - sub;
      r.inflight += sub;
      if (r.inflight == 0) {  // nothing in flight and nothing accepted: the rest with blocking preads
        for (; r.next < r.total; r.next++, r.done++) pread_piece(r.pieces[r.next]);
        return;
      }
    }
    if (r.inflight == 0) return;
    io_event ev[128];
    timespec zero{0, 0};
    const long got = syscall(SYS_io_getevents, r.ctx, block ? 1L : 0L, 128L, ev, block ? nullptr : &zero);
    for (long j = 0; j < got; j++) {
      const int q = static_cast<int>(ev[j].data);
      const Piece& pc = r.pieces[r.piece_of[q]];
      if (ev[j].res != pc.len) { errors_.fetch_add(1); pread_piece(pc); }
      r.free_q.push_back(q);
      r.inflight--;
      r.done++;
    }
  }
  // Read every record in loads_ into its slot (blocking).
  void read_loads() {
    begin(sync_, loads_);
    while (sync_.active()) step(sync_, loads_, true);
    sync_.loads = nullptr;
    for (int64_t le : loads_) bytes_.fetch_add(rec_of(le));
  }
  void pread_piece(const Piece& pc) {
    uint8_t* dst = static_cast<uint8_t*>(pool_) + slot_off_[slot_of_[pc.le]] + pc.off;
    int64_t got = 0;
    while (got < pc.len) {
      ssize_t r = ::pread(fds_[pc.le / E_], dst + got, pc.len - got, foff_[pc.le] + pc.off + got);
      if (r <= 0) { if (r < 0 && errno == EINTR) continue; errors_.fetch_add(1); return; }
      got += r;
    }
  }

  const int L_;
  const int64_t E_;
  int64_t slots_ = 0;
  size_t pool_bytes_ = 0;
  const int64_t max_ids_, top_k_, chunk_;
  const int qd_;
  const bool host_alloc_;
  const int64_t spin_ns_, pf_min_;
  std::vector<int64_t> ck_, crec_, cbase_, cn_, slot_off_, foff_;
  std::vector<std::array<int64_t, 3>> cpo_;
  std::vector<int8_t> cls_, slot_cls_;
  int dev_ = 0;
  std::vector<int> fds_;
  void* pool_ = nullptr;
  uint8_t* pool_dev_ = nullptr;
  void* meta_ = nullptr;
  uint8_t* meta_dev_ = nullptr;
  size_t meta_bytes_ = 0, tab_words_ = 0;
  int64_t* tab_ = nullptr;
  uint8_t* ids_ = nullptr;
  int32_t* ctl_ = nullptr;
  CUdeviceptr ctl_dev_ = 0;
  uint8_t* hint_ = nullptr;
  uint8_t* hint_dev_ = nullptr;
  int64_t hint_max_ = 16, hint_epoch_ = 0;
  int hint_layer_ = -1;
  std::vector<int64_t> need_mark_, hseen_, hint_last_;
  std::vector<int8_t> ids_i64_;
  std::vector<int64_t> slot_of_, owner_, in_use_, cnt_, need_, miss_, cmiss_, cand_, loads_, pf_list_, pf_loads_v_;
  std::vector<double> score_;
  double inc_ = 1.0, growth_ = 1.0;
  int64_t epoch_ = 0;
  Reader sync_, pf_;
  std::mutex mu_;
  std::thread thread_;
  std::atomic<bool> stop_{false};
  std::atomic<int64_t> requests_{0}, ids_seen_{0}, hits_{0}, misses_{0}, bytes_{0}, serve_ns_{0}, serve_max_ns_{0},
      errors_{0}, read_ns_{0}, pf_loads_{0}, pf_wait_ns_{0}, pf_bytes_{0}, hint_reqs_{0}, hint_loads_{0}, hint_used_{0},
      hint_drops_{0};
  std::atomic<int64_t> layer_miss_[256] = {};
};

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  pybind11::class_<ExpertDisk>(m, "ExpertDisk")
      .def(pybind11::init<std::vector<std::string>, int64_t, std::vector<int64_t>, int64_t, int64_t,
                          std::vector<int64_t>, std::vector<int64_t>, int64_t, std::vector<double>, double, double,
                          int64_t, int64_t, int64_t, bool, int64_t, int64_t>())
      .def("fill", &ExpertDisk::fill, pybind11::call_guard<pybind11::gil_scoped_release>())
      .def("start", &ExpertDisk::start, pybind11::arg("cpu") = -1)
      .def("settle", &ExpertDisk::settle, pybind11::call_guard<pybind11::gil_scoped_release>())
      .def("enqueue", &ExpertDisk::enqueue)
      .def("hint", &ExpertDisk::hint)
      .def("hint_cpu", &ExpertDisk::hint_cpu, pybind11::call_guard<pybind11::gil_scoped_release>())
      .def("set_hint_max", &ExpertDisk::set_hint_max)
      .def("request_cpu", &ExpertDisk::request_cpu, pybind11::call_guard<pybind11::gil_scoped_release>())
      .def("pool", &ExpertDisk::pool)
      .def("table", &ExpertDisk::table)
      .def("slots_of", &ExpertDisk::slots_of)
      .def("stats", &ExpertDisk::stats)
      .def("layer_misses", &ExpertDisk::layer_misses)
      .def("reset_stats", &ExpertDisk::reset_stats)
      .def("num_slots", &ExpertDisk::num_slots)
      .def("pool_bytes", &ExpertDisk::pool_bytes)
      .def("class_slots", &ExpertDisk::class_slots)
      .def("mode", &ExpertDisk::mode);
}
