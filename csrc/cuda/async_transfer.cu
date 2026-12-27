#include "async_transfer.h"

#include <ATen/cuda/CUDAContext.h>

#include "../thread_pool.h"

#include <fcntl.h>
#include <unistd.h>
#include <vector>
#include <string>
#include <unordered_map>
#include <cstring>
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h> 
#include <cuda_runtime.h>
#include <cufile.h>
#include <condition_variable>
#include <future>
#include <cstdlib>
#include <mutex>
#include <algorithm>
#include <cstdint>
#include <cerrno>
#include <sys/ioctl.h>
#include <linux/nvme_ioctl.h>
#include <cstdio>
#include <ctime>
#include <atomic>
#include <thread>
#include <functional>
#include <tuple>
#include <sys/syscall.h>

// GDS mode, set from Python by StorageBackend (config.gds, i.e. --gds) through
// set_gds_direct() before any I/O. On, Python uses the cuFile batch functions
// and these two workarounds that the real GDS path needs are applied:
//  - each batch IO gets its own devPtr_base with devPtr_offset = 0, because for
//    unregistered buffers GDS rejects devPtr_offset + size > 1 MiB;
//  - only one cuFile batch runs at a time, because overlapping batches hit an
//    internal libcufile assertion (cufio_batch line 521).
// Off (default), Python uses the NVMe passthrough functions instead.
static std::atomic<bool> g_gds_direct{false};

void set_gds_direct(bool on) { g_gds_direct.store(on); }
bool get_gds_direct() { return g_gds_direct.load(); }

static bool gds_direct_mode() {
    return g_gds_direct.load(std::memory_order_relaxed);
}

// GDS emulation (config.gds_emulate, i.e. --gds 2), used together with GDS
// mode: same functions, I/O lists, batches, batch lock and trace events, but
// gpu_write_run_batches moves the data with NVMe ioctls through a pinned host
// buffer (run_batches_ioctl) instead of cuFile. The "cuFile handle" arguments
// then hold the raw device fd.
static std::atomic<bool> g_gds_emulate{false};

void set_gds_emulate(bool on) { g_gds_emulate.store(on); }
bool get_gds_emulate() { return g_gds_emulate.load(); }

// ---------------------------------------------------------------------------
// Event trace (--trace).
//
// One chronological log for the whole process: Python events (trace_event)
// and the GDS worker threads' events go into the same buffer. Each event gets
// a sequence number and a CLOCK_MONOTONIC timestamp under one mutex, so `seq`
// is the exact order events were recorded in, across all threads. Python
// drains the buffer (trace_drain) and writes it to a file. Off: one atomic
// load per call site.
// ---------------------------------------------------------------------------

struct TraceEvent {
    int64_t seq;
    int64_t t_ns;
    int64_t tid;
    std::string name;
    std::string args;   // JSON object
};

static std::atomic<bool> g_trace_on{false};
static std::mutex g_trace_mutex;
static std::vector<TraceEvent> g_trace;
static int64_t g_trace_seq = 0;

static inline bool trace_on() { return g_trace_on.load(std::memory_order_relaxed); }

static void trace_emit(const char* name, std::string args) {
    if (!trace_on()) return;
    thread_local const int64_t tid = static_cast<int64_t>(::syscall(SYS_gettid));
    std::lock_guard<std::mutex> lock(g_trace_mutex);
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    const int64_t t = static_cast<int64_t>(ts.tv_sec) * 1000000000LL + ts.tv_nsec;
    g_trace.push_back({g_trace_seq++, t, tid, name, std::move(args)});
}

// {"k1":v1,"k2":v2,...} from integer fields.
static std::string trace_args(std::initializer_list<std::pair<const char*, int64_t>> kv) {
    std::string s = "{";
    for (const auto& p : kv) {
        if (s.size() > 1) s += ',';
        s += '"';
        s += p.first;
        s += "\":";
        s += std::to_string(p.second);
    }
    s += '}';
    return s;
}

static int64_t mono_ns() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<int64_t>(ts.tv_sec) * 1000000000LL + ts.tv_nsec;
}

// Background DRAM <-> GPU copies (base mode). They run behind the caller's file
// I/O, so the replay needs their own durations (scripts/replay_trace.py).
//   copy.submit  caller  copy, queue (0 H2D pool, 1 D2H pool), stream, bytes,
//                        holds (1: the pool thread is busy until the copy is done)
//   copy.done    worker or CUDA callback
//   copy.synced  caller  the copy a pool synchronize() waited for
static std::atomic<int64_t> g_copy_next{0};

// Returns the copy's id, -1 with tracing off.
static int64_t trace_copy_submit(int queue, bool holds, int64_t stream, int64_t bytes) {
    if (!trace_on()) return -1;
    const int64_t id = g_copy_next.fetch_add(1);
    trace_emit("copy.submit", trace_args({{"copy", id}, {"queue", queue}, {"holds", holds ? 1 : 0},
                                          {"stream", stream}, {"bytes", bytes}}));
    return id;
}

static void trace_copy_done(int64_t id) {
    if (id >= 0) trace_emit("copy.done", trace_args({{"copy", id}}));
}

static void trace_copy_synced(int64_t id) {
    if (id >= 0) trace_emit("copy.synced", trace_args({{"copy", id}}));
}

// Logs copy.done once the work queued on `stream` so far has finished.
static void trace_copy_done_on(int64_t id, cudaStream_t stream) {
    if (id < 0) return;
    cudaLaunchHostFunc(stream, [](void* p) {
        trace_copy_done(static_cast<int64_t>(reinterpret_cast<intptr_t>(p)));
    }, reinterpret_cast<void*>(static_cast<intptr_t>(id)));
}

void trace_enable(bool on) { g_trace_on.store(on); }
bool trace_enabled() { return trace_on(); }

void trace_event(const std::string& name, const std::string& args_json) {
    trace_emit(name.c_str(), args_json.empty() ? std::string("{}") : args_json);
}

int64_t trace_pending() {
    std::lock_guard<std::mutex> lock(g_trace_mutex);
    return static_cast<int64_t>(g_trace.size());
}

std::vector<std::tuple<int64_t, int64_t, int64_t, std::string, std::string>> trace_drain() {
    std::vector<TraceEvent> evs;
    {
        std::lock_guard<std::mutex> lock(g_trace_mutex);
        evs.swap(g_trace);
    }
    std::vector<std::tuple<int64_t, int64_t, int64_t, std::string, std::string>> out;
    out.reserve(evs.size());
    for (auto& e : evs) {
        out.emplace_back(e.seq, e.t_ns, e.tid, std::move(e.name), std::move(e.args));
    }
    return out;
}

static std::unordered_map<int, CUfileHandle_t> g_cufile_handles;
static std::mutex g_cufile_handles_mutex;

static CUfileHandle_t get_cufile_handle(int fd) {
  std::lock_guard<std::mutex> lock(g_cufile_handles_mutex);
  auto it = g_cufile_handles.find(fd);
  AT_ASSERTM(it != g_cufile_handles.end(), 
             "File descriptor " + std::to_string(fd) + " not registered in g_cufile_handles");
  return it->second;
}

std::vector<int> open_files(const std::vector<std::string>& file_paths) {
  std::vector<int> fds;
  fds.reserve(file_paths.size());

  for (const auto& path : file_paths) {
    int fd = open(path.c_str(), O_RDONLY | O_DIRECT);
    AT_ASSERTM(fd >= 0, "Failed to open file with O_DIRECT: " + path);

    CUfileDescr_t desc;
    memset(&desc, 0, sizeof(CUfileDescr_t));
    desc.handle.fd = fd;
    desc.type = CU_FILE_HANDLE_TYPE_OPAQUE_FD;

    CUfileHandle_t handle;
    CUfileError_t status = cuFileHandleRegister(&handle, &desc);
    AT_ASSERTM(status.err == CU_FILE_SUCCESS, 
               "cuFileHandleRegister failed for file: " + path);

    {
      std::lock_guard<std::mutex> lock(g_cufile_handles_mutex);
      g_cufile_handles[fd] = handle;
    }
    fds.push_back(fd);
  }
  return fds;
}

void close_files(const std::vector<int>& fds) {
  std::lock_guard<std::mutex> lock(g_cufile_handles_mutex);
  for (int fd : fds) {
    auto it = g_cufile_handles.find(fd);
    if (it != g_cufile_handles.end()) {
      cuFileHandleDeregister(it->second);
      g_cufile_handles.erase(it);
    }
    close(fd);
  }
}

int64_t register_fd(int raw_fd) {
    CUfileDescr_t descr;
    std::memset(&descr, 0, sizeof(descr));

    // Handle type for standard Linux POSIX raw block devices / files
    descr.type = CU_FILE_HANDLE_TYPE_OPAQUE_FD;
    descr.handle.fd = raw_fd;

    CUfileHandle_t nvme_handle = nullptr;
    CUfileError_t status = cuFileHandleRegister(&nvme_handle, &descr);

    TORCH_CHECK(
        status.err == CU_FILE_SUCCESS,
        "cuFileHandleRegister failed for fd ", raw_fd,
        " with error code: ", static_cast<int>(status.err)
    );

    // Cast the opaque struct pointer to int64_t for safely passing to Python
    return static_cast<int64_t>(reinterpret_cast<uintptr_t>(nvme_handle));
}


static ThreadPool &getH2DPool() {
  static ThreadPool pool;
  return pool;
}

static ThreadPool &getD2HPool() {
  static ThreadPool pool;
  return pool;
}

void h2d_synchronize() { trace_copy_synced(getH2DPool().synchronize()); }
void d2h_synchronize() { trace_copy_synced(getD2HPool().synchronize()); }

void d2h_copy_async(torch::Tensor src, torch::Tensor dst) {
  AT_ASSERTM(src.is_cuda(), "Source must be a CUDA tensor");
  AT_ASSERTM(!dst.is_cuda(), "Destination must be a CPU tensor");
  AT_ASSERTM(src.is_contiguous(), "Source must be contiguous");
  AT_ASSERTM(dst.is_contiguous(), "Destination must be contiguous");

  auto stream = at::cuda::getCurrentCUDAStream(src.get_device());
  AT_ASSERTM(stream != at::cuda::getDefaultCUDAStream(src.get_device()),
             "Async D2H requires a non-default CUDA stream");

  const int64_t copy = trace_copy_submit(1, false, stream.id(), src.numel() * src.element_size());
  AT_DISPATCH_ALL_TYPES_AND(at::ScalarType::Half,src.scalar_type(), "d2h_copy_async", [&] {
    getD2HPool().run([=] {
      auto src_ptr = src.data_ptr<scalar_t>();
      auto dst_ptr = dst.data_ptr<scalar_t>();
      cudaMemcpyAsync(dst_ptr, src_ptr, src.numel() * sizeof(scalar_t),
                      cudaMemcpyDeviceToHost, stream);
      trace_copy_done_on(copy, stream);
    }, copy);
  });
}

void h2d_copy_async(torch::Tensor src, torch::Tensor dst) {
  AT_ASSERTM(!src.is_cuda(), "Source must be a CPU tensor");
  AT_ASSERTM(dst.is_cuda(), "Destination must be a CUDA tensor");
  AT_ASSERTM(src.is_contiguous(), "Source must be contiguous");
  AT_ASSERTM(dst.is_contiguous(), "Destination must be contiguous");

  auto stream = at::cuda::getCurrentCUDAStream(dst.get_device());
  AT_ASSERTM(stream != at::cuda::getDefaultCUDAStream(dst.get_device()),
             "Async H2D requires a non-default CUDA stream");

  const int64_t copy = trace_copy_submit(0, false, stream.id(), src.numel() * src.element_size());
  AT_DISPATCH_ALL_TYPES_AND(at::ScalarType::Half,src.scalar_type(), "h2d_copy_async", [&] {
    getH2DPool().run([=] {
      auto src_ptr = src.data_ptr<scalar_t>();
      auto dst_ptr = dst.data_ptr<scalar_t>();
      cudaMemcpyAsync(dst_ptr, src_ptr, src.numel() * sizeof(scalar_t),
                      cudaMemcpyHostToDevice, stream);
      trace_copy_done_on(copy, stream);
    }, copy);
  });
}

static void nvme_write(int64_t fd, const void* buf, uint64_t slba, int64_t bytes, int64_t sector_size){
    TORCH_CHECK(bytes > 0 && bytes % sector_size == 0,
                "nvme_write: size ", bytes, " is not a multiple of ", sector_size);

    const int64_t nsec = bytes / sector_size;
    TORCH_CHECK(nsec <= 65536, "nvme_write: ", nsec, " sectors exceeds the 16-bit nblocks limit");

    struct nvme_user_io io;
    std::memset(&io, 0, sizeof(io));
    io.opcode  = 0x01;                                  // nvme_cmd_write
    io.addr    = reinterpret_cast<uint64_t>(buf);
    io.slba    = slba;
    io.nblocks = static_cast<uint16_t>(nsec - 1);       // 0-based

    const int ret = ioctl(static_cast<int>(fd), NVME_IOCTL_SUBMIT_IO, &io);
    TORCH_CHECK(ret == 0,
                "NVMe write failed: slba=", slba, " bytes=", bytes,
                (ret < 0 ? " errno=" : " nvme_status=0x"),
                (ret < 0 ? std::to_string(errno) + " (" + strerror(errno) + ")"
                         : [&]{ char s[8]; snprintf(s, sizeof(s), "%x", ret); return std::string(s); }()));
}

static void nvme_read(int64_t fd, void* buf, uint64_t slba, int64_t bytes, int64_t sector_size){
    TORCH_CHECK(bytes > 0 && bytes % sector_size == 0,
                "nvme_read: size ", bytes, " is not a multiple of ", sector_size);

    const int64_t nsec = bytes / sector_size;
    TORCH_CHECK(nsec <= 65536, "nvme_read: ", nsec, " sectors exceeds the 16-bit nblocks limit");

    struct nvme_user_io io;
    std::memset(&io, 0, sizeof(io));
    io.opcode  = 0x02;                                  // nvme_cmd_read
    io.addr    = reinterpret_cast<uint64_t>(buf);
    io.slba    = slba;
    io.nblocks = static_cast<uint16_t>(nsec - 1);       // 0-based

    const int ret = ioctl(static_cast<int>(fd), NVME_IOCTL_SUBMIT_IO, &io);
    TORCH_CHECK(ret == 0,
                "NVMe read failed: slba=", slba, " bytes=", bytes,
                (ret < 0 ? " errno=" : " nvme_status=0x"),
                (ret < 0 ? std::to_string(errno) + " (" + strerror(errno) + ")"
                         : [&]{ char s[8]; snprintf(s, sizeof(s), "%x", ret); return std::string(s); }()));
}


// Default grinnder
void gather_partitions(int pid, std::vector<torch::Tensor> srcs,
                       torch::Tensor dst,
                       std::vector<torch::Tensor> boundaries) {
  AT_ASSERTM(dst.is_cuda(), "Destination must be a CUDA tensor");
  for (auto &src : srcs) {
    AT_ASSERTM(!src.is_cuda(), "Sources must be CPU tensors");
  }
  AT_ASSERTM(dst.is_contiguous(), "Destination must be contiguous");

  auto stream = at::cuda::getCurrentCUDAStream(dst.get_device());
  AT_ASSERTM(stream != at::cuda::getDefaultCUDAStream(dst.get_device()),
             "Async gather requires a non-default CUDA stream");

  const int64_t copy = trace_copy_submit(0, true, stream.id(), dst.numel() * dst.element_size());
  AT_DISPATCH_ALL_TYPES_AND(at::ScalarType::Half,dst.scalar_type(), "gather_partitions", [&] {
    getH2DPool().run([=] {
      auto dst_data = dst.data_ptr<scalar_t>();
      int64_t feat_dim = dst.numel() / dst.size(0);

      // Keep index_select results alive until CUDA copies complete.
      // Without this, selected tensors would be freed when they go
      // out of scope in the loop, but cudaMemcpyAsync DMA may still
      // be reading from their memory (use-after-free).
      std::vector<torch::Tensor> keep_alive;

      // First: copy intra-partition (contiguous block)
      int64_t offset = srcs[pid].size(0);
      auto src_data = srcs[pid].data_ptr<scalar_t>();
      cudaMemcpyAsync(dst_data, src_data,
                      offset * feat_dim * sizeof(scalar_t),
                      cudaMemcpyHostToDevice, stream);

      // Then: copy boundary nodes from each other partition via index_select
      for (size_t i = 0; i < srcs.size(); i++) {
        if ((int)i == pid)
          continue;
        auto bndry = boundaries[i];
        if (bndry.numel() == 0)
          continue;

        torch::Tensor selected = torch::index_select(srcs[i], 0, bndry);
        AT_ASSERTM(!selected.is_cuda(), "Selected must be CPU");
        keep_alive.push_back(selected);

        auto sel_data = selected.data_ptr<scalar_t>();
        int64_t sel_size = selected.size(0);
        cudaMemcpyAsync(dst_data + (offset * feat_dim), sel_data,
                        sel_size * feat_dim * sizeof(scalar_t),
                        cudaMemcpyHostToDevice, stream);
        offset += sel_size;
      }

      AT_ASSERTM(offset == dst.size(0),
                  "Gather: copied size mismatch with destination");

      // Ensure all DMA transfers complete before selected tensors
      // (in keep_alive) are freed. This runs in the worker thread,
      // so main thread stays async.
      cudaStreamSynchronize(stream);
      trace_copy_done(copy);
    }, copy);
  });
}


#define MAX_BATCH_SIZE 256

// Read tensors directly from partitions
void gather_partitions_direct(
    int pid,
    const std::vector<int>& fds,
    torch::Tensor dst,
    std::vector<torch::Tensor> boundaries) {

  AT_ASSERTM(dst.is_cuda(), "Destination must be a CUDA tensor");
  AT_ASSERTM(dst.is_contiguous(), "Destination must be contiguous");

  auto stream = at::cuda::getCurrentCUDAStream(dst.get_device());
  AT_ASSERTM(stream != at::cuda::getDefaultCUDAStream(dst.get_device()),
             "Async gather requires a non-default CUDA stream");

  getH2DPool().run([=] {
    c10::cuda::CUDAStreamGuard guard(stream);

    int64_t total_rows = dst.size(0);
    int64_t feat_dim = dst.numel() / total_rows;
    int64_t row_bytes = feat_dim * dst.element_size();
    uint8_t* dst_raw = reinterpret_cast<uint8_t*>(dst.data_ptr());

    size_t num_parts = fds.size();
    std::vector<int64_t> part_offsets(num_parts, 0);

    int target_fd = fds[pid];
    CUfileHandle_t target_handle = get_cufile_handle(target_fd);

    off_t target_file_size = lseek(target_fd, 0, SEEK_END);
    int64_t target_nodes = target_file_size / row_bytes;

    int64_t curr_offset = target_nodes;
    size_t total_num_reads = 0;

    for (size_t i = 0; i < num_parts; ++i) {
      if (static_cast<int>(i) != pid && boundaries[i].defined() && boundaries[i].numel() > 0) {
        part_offsets[i] = curr_offset;
        curr_offset += boundaries[i].numel();
        total_num_reads += boundaries[i].numel();
      }
    }

    AT_ASSERTM(curr_offset == total_rows, "Gather offset mismatch with destination size");

    // 1. Direct GDS read for target partition
    // arguments : [ fd, base addr in VRAM, size (to read), file_offset, offset inside VRAM ]
    ssize_t ret = cuFileRead(target_handle, dst_raw, target_file_size, 0, 0);
    AT_ASSERTM(ret == target_file_size, "GDS Read failed for target partition");

    if (total_num_reads == 0) return;

    // -------------------------------------------------------------------
    // 2. Prepare full params list (matching benchmark calloc allocation)
    // -------------------------------------------------------------------
    CUfileIOParams_t *io_params = (CUfileIOParams_t*)calloc(total_num_reads, sizeof(CUfileIOParams_t));
    AT_ASSERTM(io_params != nullptr, "Failed to allocate memory for io_params");

    size_t param_idx = 0;
    for (size_t i = 0; i < num_parts; ++i) {
      if (static_cast<int>(i) == pid || !boundaries[i].defined() || boundaries[i].numel() == 0) {
        continue;
      }

      int fd = fds[i];
      CUfileHandle_t handle = get_cufile_handle(fd);

      auto bndry = boundaries[i].to(at::kCPU).contiguous();
      const int64_t* idx_ptr = bndry.data_ptr<int64_t>();
      int64_t num_boundary_nodes = bndry.numel();
      int64_t start_row_offset = part_offsets[i];

      for (int64_t idx = 0; idx < num_boundary_nodes; ++idx) {
        io_params[param_idx].mode = CUFILE_BATCH;
        io_params[param_idx].opcode = CUFILE_READ;
        io_params[param_idx].fh = handle;
        // See gds_direct_mode() for why the direct path folds the offset into the pointer.
        const int64_t buf_off = (start_row_offset + idx) * row_bytes;
        const bool fold = gds_direct_mode();
        io_params[param_idx].u.batch.devPtr_base = fold ? dst_raw + buf_off : dst_raw;
        io_params[param_idx].u.batch.devPtr_offset = fold ? 0 : buf_off;
        io_params[param_idx].u.batch.file_offset = idx_ptr[idx] * row_bytes;
        io_params[param_idx].u.batch.size = row_bytes;
        param_idx++;
      }
    }

    // -------------------------------------------------------------------
    // 3. Allocate temporary workspace & process in MAX_BATCH_SIZE (4096)
    // -------------------------------------------------------------------
    CUfileBatchHandle_t batch_handle;
    CUfileError_t status = cuFileBatchIOSetUp(&batch_handle, MAX_BATCH_SIZE);
    AT_ASSERTM(status.err == CU_FILE_SUCCESS, "cuFileBatchIOSetUp failed");

    CUfileIOEvents_t events[MAX_BATCH_SIZE];

    for (size_t offset_idx = 0; offset_idx < total_num_reads; offset_idx += MAX_BATCH_SIZE) {
      unsigned int current_batch_size = (total_num_reads - offset_idx > MAX_BATCH_SIZE)
                                        ? MAX_BATCH_SIZE
                                        : (unsigned int)(total_num_reads - offset_idx);

      status = cuFileBatchIOSubmit(batch_handle, current_batch_size, &io_params[offset_idx], 0);
      AT_ASSERTM(status.err == CU_FILE_SUCCESS, "cuFileBatchIOSubmit failed");

      unsigned int completed = current_batch_size;
      status = cuFileBatchIOGetStatus(batch_handle, current_batch_size, &completed, events, NULL);
      AT_ASSERTM(status.err == CU_FILE_SUCCESS, "cuFileBatchIOGetStatus failed");
    }

    // Cleanup batch resources
    cuFileBatchIODestroy(batch_handle);
    free(io_params);
  });
}


#define PAGE_SIZE 16*1024


static inline uint64_t encode_row_request_ppa(
    int rows_per_page,
    uint64_t raw_ppa,
    int64_t row_offset,
    bool feature_type)
{
    constexpr uint64_t PL_SHIFT = 40;
    constexpr uint64_t PL_MASK = 0xFULL;

    constexpr uint64_t TYPE_SHIFT = 62;
    constexpr uint64_t TYPE_BIT = 1ULL << TYPE_SHIFT;


    TORCH_CHECK(
        row_offset >= 0 && row_offset < rows_per_page,
        "Invalid row offset: ", row_offset
    );

    // Mapped PPAs must use plane 0. The request uses
    // the plane field to carry the row index instead.
    TORCH_CHECK(
        ((raw_ppa >> PL_SHIFT) & PL_MASK) == 0,
        "Expected mapped PPA with plane = 0"
    );

    uint64_t request = (raw_ppa & ~(PL_MASK << PL_SHIFT)) | (static_cast<uint64_t>(row_offset) << PL_SHIFT);
    

    // set or clear the custom type bit
    if (feature_type) {
        request |= TYPE_BIT;
    } else {
        request &= ~TYPE_BIT;
    }

    return request;
}

static inline uint64_t encode_host_ftl_bit(uint64_t raw_ppa)
{
    constexpr uint64_t HOST_FTL_BIT = 1ULL << 61;
    return raw_ppa |= HOST_FTL_BIT;
}

// gather_partitions_direct_raw / gather_partitions_direct_raw_async are
// defined below gpu_write: they share its cuFile batch runner.


void gather_activations_direct(
    const std::string& filepath,
    torch::Tensor dst) {

  AT_ASSERTM(dst.is_cuda(), "Destination must be a CUDA tensor");
  AT_ASSERTM(dst.is_contiguous(), "Destination must be contiguous");

  auto stream = at::cuda::getCurrentCUDAStream(dst.get_device());
  AT_ASSERTM(stream != at::cuda::getDefaultCUDAStream(dst.get_device()),
             "Async gather requires a non-default CUDA stream");

  getH2DPool().run([=] {
    c10::cuda::CUDAStreamGuard guard(stream);

    int fd = open(filepath.c_str(), O_RDONLY | O_DIRECT);
    AT_ASSERTM(fd >= 0, "Failed to open file: " + filepath);

    off_t file_size = lseek(fd, 0, SEEK_END);
    AT_ASSERTM(file_size > 0, "Failed to get valid file size via lseek");
    AT_ASSERTM(dst.nbytes() >= static_cast<size_t>(file_size),
               "Destination tensor is smaller than the file size");

    CUfileHandle_t handle;
    CUfileDescr_t descr;
    memset(&descr, 0, sizeof(CUfileDescr_t));
    descr.handle.fd = fd;
    descr.type = CU_FILE_HANDLE_TYPE_OPAQUE_FD;

    CUfileError_t status = cuFileHandleRegister(&handle, &descr);
    if (status.err != CU_FILE_SUCCESS) {
      close(fd);
      AT_ERROR("cuFileHandleRegister failed for file: " + filepath);
    }

    uint8_t* dst_raw = reinterpret_cast<uint8_t*>(dst.data_ptr());

    // 3. Direct GDS read for the full file
    ssize_t ret = cuFileRead(handle, dst_raw, file_size, 0, 0);

    // 4. Clean up GDS handle and file descriptor
    cuFileHandleDeregister(handle);
    close(fd);

    AT_ASSERTM(ret == file_size, "GDS Read failed for full file (activations)");
  });
}


void device_write(
    int64_t fd,
    torch::Tensor src,
    torch::Tensor runs,
    int64_t sector_size,
    int64_t page_size
) {
    TORCH_CHECK(!src.is_cuda() && src.is_contiguous(), "src must be contiguous CPU");
    TORCH_CHECK(runs.dim() == 2 && runs.size(1) == 3 && runs.scalar_type() == at::kLong);

    auto r = runs.contiguous();
    const int64_t* rp = r.data_ptr<int64_t>();
    const uint8_t* src_raw = static_cast<const uint8_t*>(src.data_ptr());
    const int64_t total_bytes = src.numel() * src.element_size();
    const int64_t MAX_IO = 128 * 1024;    
    std::vector<uint8_t> tail(page_size); 

    for(int64_t k = 0; k < r.size(0); ++k){
        const int64_t file_off = rp[3*k], buf_off = rp[3*k+1], size = rp[3*k+2];

        for(int64_t done = 0; done < size; done += MAX_IO){
            const int64_t chunk = std::min(MAX_IO, size - done);
            const int64_t b = buf_off + done;
            const uint8_t* data = src_raw + b;
            int64_t n = chunk;

            if(b + chunk > total_bytes){
                const int64_t full = (total_bytes - b) / page_size * page_size;
                if (full > 0) {                      // write the full pages first
                    nvme_write(fd, data, (file_off + done) / sector_size, full, sector_size);
                }

                std::fill(tail.begin(), tail.end(), 0);
                std::memcpy(tail.data(), data + full, total_bytes - b - full);
                nvme_write(fd, tail.data(), (file_off + done + full) / sector_size,
                           page_size, sector_size);
                continue;
            }
            nvme_write(fd, data, (file_off + done) / sector_size, n, sector_size);
        }
    } 
}



// ---------------------------------------------------------------------------
// GPU -> SSD writes with the cuFile batch API, run asynchronously.
//
// gpu_write_async() returns immediately with a job id. A worker thread waits
// for the kernels that produced `src` (a CUDA event recorded on the caller's
// current stream), then submits the writes in batches of up to
// GPU_WRITE_BATCH entries and waits for each batch to complete.
// gpu_write_wait(id) / gpu_write_wait_all() block until done and rethrow errors.
//
// The job holds a reference to `src`, but the caller must still not free
// (resize_(0)) or overwrite it before waiting.
// ---------------------------------------------------------------------------

// Must not exceed "io_batchsize" in cufile.json (default 128).
static constexpr unsigned GPU_WRITE_BATCH = 128;
static constexpr int64_t GPU_WRITE_MAX_IO = 128 * 1024;

struct GpuWriteIo {
    void* base;        // devPtr_base
    int64_t buf_off;   // devPtr_offset
    int64_t dev_off;   // file_offset (dev_lba * sector_size)
    int64_t size;
    // Reads of rows smaller than a sector (--gds 2 only): bytes [skip, skip + copy)
    // of what was read go to buf_off. copy < 0: all of it.
    int64_t skip = 0;
    int64_t copy = -1;

    int64_t wanted() const { return copy < 0 ? size : copy; }
};

// Splits device bytes [dev_off, dev_off + size), which may start or end inside
// a sector, into reads of whole sectors of at most GPU_WRITE_MAX_IO bytes.
// add(offset in the run, device offset, bytes read, skip, copy) per read.
template <typename Add>
static void split_unaligned(int64_t dev_off, int64_t size, int64_t sector_size, Add add) {
    const int64_t end = dev_off + size;
    const int64_t read_end = (end + sector_size - 1) / sector_size * sector_size;
    for (int64_t a = dev_off / sector_size * sector_size; a < read_end; a += GPU_WRITE_MAX_IO) {
        const int64_t len = std::min(GPU_WRITE_MAX_IO, read_end - a);
        const int64_t lo = std::max(a, dev_off), hi = std::min(a + len, end);
        add(lo - dev_off, a, len, lo - a, hi - lo);
    }
}

static std::mutex g_gpu_write_mutex;
// Serializes cuFile batches when gds_direct_mode() is on.
static std::mutex g_cufile_batch_mutex;
static std::unordered_map<int64_t, std::future<void>> g_gpu_write_jobs;
static int64_t g_gpu_write_next_id = 0;

static int nvme_io_threads();   // defined with the NVMe passthrough transfers below

// --gds 2: the cuFile part of gpu_write_run_batches done with NVMe ioctls.
// Batches of GPU_WRITE_BATCH I/Os, one batch at a time, one NVMe command per
// I/O, and the same trace events from the same (calling) thread. Data goes
// through one pinned host buffer: GPU -> host before a write batch's commands,
// host -> GPU after a read batch's commands. The caller has set the CUDA device.
static void run_batches_ioctl(int64_t fd, const std::vector<GpuWriteIo>& ios,
                              bool is_read, int64_t job) {
    static constexpr int64_t SECTOR = 512;
    const char* what = is_read ? "read" : "write";

    // Staging space for the largest batch, and each I/O's place in it.
    std::vector<int64_t> stage_off(ios.size());
    int64_t stage_bytes = 0;
    for (size_t i = 0, used = 0; i < ios.size(); ++i) {
        if (i % GPU_WRITE_BATCH == 0) used = 0;
        stage_off[i] = static_cast<int64_t>(used);
        used += static_cast<size_t>(ios[i].size);
        stage_bytes = std::max(stage_bytes, static_cast<int64_t>(used));
    }
    torch::Tensor stage = torch::empty(
        {stage_bytes}, torch::TensorOptions().dtype(torch::kUInt8).pinned_memory(true));
    uint8_t* st = stage.data_ptr<uint8_t>();
    auto stream = c10::cuda::getStreamFromPool(false);

    // Copies I/Os [first, end) between the GPU and staging and waits. One copy
    // per span that is back to back in the same GPU tensor.
    auto copy_batch = [&](size_t first, size_t end) {
        // If only parts of the sectors read are wanted, move those parts
        // together first (in place, towards the front), so spans stay long.
        bool pack = false;
        for (size_t i = first; i < end; ++i) pack = pack || ios[i].wanted() != ios[i].size;
        std::vector<int64_t> host_off(stage_off.begin() + first, stage_off.begin() + end);
        if (pack) {
            int64_t off = 0;
            for (size_t i = first; i < end; ++i) {
                std::memmove(st + off, st + stage_off[i] + ios[i].skip, ios[i].wanted());
                host_off[i - first] = off;
                off += ios[i].wanted();
            }
        }
        for (size_t i = first; i < end;) {
            int64_t len = ios[i].wanted();
            size_t j = i + 1;
            while (j < end && ios[j].base == ios[i].base &&
                   ios[j].buf_off == ios[i].buf_off + len) {
                len += ios[j].wanted();
                ++j;
            }
            uint8_t* gpu = static_cast<uint8_t*>(ios[i].base) + ios[i].buf_off;
            uint8_t* host = st + host_off[i - first];
            C10_CUDA_CHECK(cudaMemcpyAsync(is_read ? gpu : host, is_read ? host : gpu, len,
                                           is_read ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToHost,
                                           stream));
            i = j;
        }
        C10_CUDA_CHECK(cudaStreamSynchronize(stream));
    };

    // Threads issue the blocking ioctls and hand completions back to this
    // thread, which logs them in completion order.
    std::mutex m;
    std::condition_variable work_cv, done_cv;
    size_t cursor = 0, limit = 0;   // I/Os [cursor, limit) are waiting for a thread
    bool stop = false;
    std::vector<std::pair<size_t, std::string>> done;   // (I/O index, error or "")
    std::vector<std::thread> threads;
    struct JoinThreads {   // also on exceptions, before the buffers above go away
        std::mutex& m;
        std::condition_variable& cv;
        bool& stop;
        std::vector<std::thread>& threads;
        ~JoinThreads() {
            {
                std::lock_guard<std::mutex> lock(m);
                stop = true;
            }
            cv.notify_all();
            for (auto& t : threads) t.join();
        }
    } join_threads{m, work_cv, stop, threads};

    auto worker = [&] {
        std::unique_lock<std::mutex> lock(m);
        while (true) {
            work_cv.wait(lock, [&] { return stop || cursor < limit; });
            if (stop) return;
            const size_t i = cursor++;
            lock.unlock();
            const GpuWriteIo& io = ios[i];
            std::string err;
            try {
                if (is_read) nvme_read(fd, st + stage_off[i], io.dev_off / SECTOR, io.size, SECTOR);
                else nvme_write(fd, st + stage_off[i], io.dev_off / SECTOR, io.size, SECTOR);
            } catch (const std::exception& e) {
                err = e.what();
                if (err.empty()) err = "unknown error";
            }
            lock.lock();
            done.emplace_back(i, std::move(err));
            done_cv.notify_one();
        }
    };
    const size_t nt = std::min<size_t>({static_cast<size_t>(nvme_io_threads()),
                                        static_cast<size_t>(GPU_WRITE_BATCH), ios.size()});
    for (size_t t = 0; t < nt; ++t) threads.emplace_back(worker);

    std::string error;
    for (size_t first = 0; first < ios.size() && error.empty(); first += GPU_WRITE_BATCH) {
        const size_t n = std::min<size_t>(GPU_WRITE_BATCH, ios.size() - first);
        const int64_t batch_no = static_cast<int64_t>(first / GPU_WRITE_BATCH);
        if (trace_on()) {
            trace_emit("gds.batch_submit",
                       trace_args({{"job", job}, {"batch", batch_no},
                                   {"first_io", static_cast<int64_t>(first)},
                                   {"n", static_cast<int64_t>(n)}}));
        }
        if (!is_read) copy_batch(first, first + n);
        {
            std::lock_guard<std::mutex> lock(m);
            cursor = first;
            limit = first + n;
        }
        work_cv.notify_all();

        size_t completed = 0;
        std::vector<std::pair<size_t, std::string>> got;
        while (completed < n) {
            {
                std::unique_lock<std::mutex> lock(m);
                done_cv.wait(lock, [&] { return !done.empty(); });
                got.swap(done);
            }
            for (const auto& [idx, err] : got) {
                const GpuWriteIo& io = ios[idx];
                if (trace_on()) {
                    trace_emit("gds.io_done",
                               trace_args({{"job", job}, {"batch", batch_no},
                                           {"io", static_cast<int64_t>(idx)},
                                           {"dev_off", io.dev_off}, {"bytes", io.size},
                                           {"ok", err.empty() ? 1 : 0}}));
                }
                if (!err.empty() && error.empty()) {
                    error = std::string("GDS emulation (ioctl) ") + what + " failed: dev_off=" +
                            std::to_string(io.dev_off) + " bytes=" + std::to_string(io.size) +
                            ": " + err;
                }
            }
            completed += got.size();
            got.clear();
        }
        if (is_read && error.empty()) copy_batch(first, first + n);
        if (trace_on()) {
            trace_emit("gds.batch_done",
                       trace_args({{"job", job}, {"batch", batch_no},
                                   {"done", static_cast<int64_t>(completed)}}));
        }
    }
    TORCH_CHECK(error.empty(), error);
}

// Runs every I/O in `ios` (CUFILE_READ or CUFILE_WRITE) through the cuFile
// batch API, GPU_WRITE_BATCH entries at a time. Shared by GPU writes and gathers.
// `job` only labels trace events. With GDS emulation on (--gds 2), `handle` is
// the raw device fd and run_batches_ioctl does the I/O instead.
static void gpu_write_run_batches(CUfileHandle_t handle, const std::vector<GpuWriteIo>& ios,
                                  CUfileOpcode_t opcode, int64_t job = -1) {
    if (ios.empty()) return;
    const char* what = opcode == CUFILE_READ ? "read" : "write";
    std::unique_lock<std::mutex> batch_lock(g_cufile_batch_mutex, std::defer_lock);
    if (gds_direct_mode()) {
        const int64_t t0 = trace_on() ? mono_ns() : 0;
        batch_lock.lock();
        // Time this job waited for other jobs' batches (global batch lock).
        if (trace_on()) trace_emit("gds.lock", trace_args({{"job", job}, {"wait_ns", mono_ns() - t0}}));
    }

    if (g_gds_emulate.load(std::memory_order_relaxed)) {
        run_batches_ioctl(static_cast<int64_t>(reinterpret_cast<uintptr_t>(handle)), ios,
                          opcode == CUFILE_READ, job);
        return;
    }

    CUfileBatchHandle_t batch;
    CUfileError_t st = cuFileBatchIOSetUp(&batch, GPU_WRITE_BATCH);
    TORCH_CHECK(st.err == CU_FILE_SUCCESS, "cuFileBatchIOSetUp failed: err=", static_cast<int>(st.err));

    std::vector<CUfileIOParams_t> params(GPU_WRITE_BATCH);
    std::vector<CUfileIOEvents_t> events(GPU_WRITE_BATCH);
    std::string error;

    for (size_t first = 0; first < ios.size() && error.empty(); first += GPU_WRITE_BATCH) {
        const unsigned n = static_cast<unsigned>(std::min<size_t>(GPU_WRITE_BATCH, ios.size() - first));

        for (unsigned i = 0; i < n; ++i) {
            const GpuWriteIo& io = ios[first + i];
            std::memset(&params[i], 0, sizeof(CUfileIOParams_t));
            params[i].mode = CUFILE_BATCH;
            params[i].fh = handle;
            params[i].opcode = opcode;
            params[i].cookie = reinterpret_cast<void*>(static_cast<uintptr_t>(first + i));
            // See gds_direct_mode() for why the direct path folds the offset into the pointer.
            const bool fold = gds_direct_mode();
            params[i].u.batch.devPtr_base = fold ? static_cast<char*>(io.base) + io.buf_off : io.base;
            params[i].u.batch.devPtr_offset = fold ? 0 : io.buf_off;
            params[i].u.batch.file_offset = io.dev_off;
            params[i].u.batch.size = static_cast<size_t>(io.size);
        }

        const int64_t batch_no = static_cast<int64_t>(first / GPU_WRITE_BATCH);
        st = cuFileBatchIOSubmit(batch, n, params.data(), 0);
        if (st.err != CU_FILE_SUCCESS) {
            error = "cuFileBatchIOSubmit failed: err=" + std::to_string(static_cast<int>(st.err));
            break;
        }
        // I/Os first .. first+n-1 are in flight from here on.
        if (trace_on()) {
            trace_emit("gds.batch_submit",
                       trace_args({{"job", job}, {"batch", batch_no},
                                   {"first_io", static_cast<int64_t>(first)}, {"n", n}}));
        }

        // Wait for every entry of this batch before reusing the batch handle.
        unsigned completed = 0;
        int idle_s = 0;   // seconds without a completion, for the stall message
        while (completed < n) {
            unsigned nr = n - completed;
            struct timespec timeout = {1, 0};
            st = cuFileBatchIOGetStatus(batch, 1, &nr, events.data(), &timeout);
            if (st.err != CU_FILE_SUCCESS) {
                error = "cuFileBatchIOGetStatus failed: err=" + std::to_string(static_cast<int>(st.err));
                break;
            }
            if (nr == 0) {
                if (++idle_s % 10 == 0) {
                    const GpuWriteIo& io0 = ios[first];
                    std::fprintf(stderr,
                                 "[cufile] %s batch stalled %ds: %u/%u done "
                                 "(batch starts at io %zu: dev_off=%lld buf_off=%lld bytes=%lld, "
                                 "gds_direct=%d)\n",
                                 what, idle_s, completed, n, first,
                                 static_cast<long long>(io0.dev_off),
                                 static_cast<long long>(io0.buf_off),
                                 static_cast<long long>(io0.size), gds_direct_mode() ? 1 : 0);
                }
            } else {
                idle_s = 0;
            }
            for (unsigned i = 0; i < nr; ++i) {
                const size_t idx = reinterpret_cast<uintptr_t>(events[i].cookie);
                const GpuWriteIo& io = ios[idx];
                if (trace_on()) {
                    // Completion order as cuFile reports it (events of one
                    // GetStatus call come back together).
                    trace_emit("gds.io_done",
                               trace_args({{"job", job}, {"batch", batch_no},
                                           {"io", static_cast<int64_t>(idx)},
                                           {"dev_off", io.dev_off}, {"bytes", io.size},
                                           {"ok", events[i].status == CUFILE_COMPLETE &&
                                                  events[i].ret == static_cast<size_t>(io.size)}}));
                }
                if ((events[i].status != CUFILE_COMPLETE ||
                     events[i].ret != static_cast<size_t>(io.size)) && error.empty()) {
                    error = std::string("cuFile batch ") + what + " failed: dev_off=" + std::to_string(io.dev_off) +
                            " lba=" + std::to_string(io.dev_off / 512) +
                            " buf_off=" + std::to_string(io.buf_off) +
                            " bytes=" + std::to_string(io.size) +
                            " status=" + std::to_string(static_cast<int>(events[i].status)) +
                            " ret=" + std::to_string(events[i].ret);
                }
            }
            completed += nr;
        }
        if (trace_on()) {
            trace_emit("gds.batch_done",
                       trace_args({{"job", job}, {"batch", batch_no}, {"done", completed}}));
        }
    }

    cuFileBatchIODestroy(batch);
    TORCH_CHECK(error.empty(), error);
}

// Job ids are taken before the job starts, so its trace events (worker
// thread) can never be recorded before its gds.submit (caller thread).
static int64_t new_gpu_job_id() {
    std::lock_guard<std::mutex> lock(g_gpu_write_mutex);
    return g_gpu_write_next_id++;
}

static void start_gpu_job(int64_t id, std::function<void()> body) {
    auto run = [id, body = std::move(body)]() {
        try {
            body();
        } catch (...) {
            if (trace_on()) trace_emit("gds.job_end", trace_args({{"job", id}, {"ok", 0}}));
            throw;
        }
        if (trace_on()) trace_emit("gds.job_end", trace_args({{"job", id}, {"ok", 1}}));
    };
    std::lock_guard<std::mutex> lock(g_gpu_write_mutex);
    g_gpu_write_jobs.emplace(id, std::async(std::launch::async, std::move(run)));
}

// Worker side: wait until the caller's stream reached the job's start point.
static void wait_ready_event(int64_t id, cudaEvent_t ready) {
    const int64_t t0 = trace_on() ? mono_ns() : 0;
    C10_CUDA_CHECK(cudaEventSynchronize(ready));
    C10_CUDA_CHECK(cudaEventDestroy(ready));
    if (trace_on()) {
        trace_emit("gds.job_start", trace_args({{"job", id}, {"ready_wait_ns", mono_ns() - t0}}));
    }
}

int64_t gpu_write_async(
    int64_t dev_handle_ptr,      /* cuFile handle from register_fd */
    torch::Tensor src,           /* contiguous CUDA tensor */
    torch::Tensor runs,          /* [N, 3] int64: (dev_off, buf_off, size), same as device_write */
    int64_t sector_size,
    int64_t page_size
) {
    TORCH_CHECK(src.is_cuda() && src.is_contiguous(), "src must be a contiguous CUDA tensor");
    TORCH_CHECK(runs.dim() == 2 && runs.size(1) == 3 && runs.scalar_type() == at::kLong,
                "runs must be an [N, 3] int64 tensor");
    TORCH_CHECK(page_size > 0 && page_size % sector_size == 0,
                "page_size must be a multiple of sector_size");

    CUfileHandle_t handle =
        reinterpret_cast<CUfileHandle_t>(static_cast<uintptr_t>(dev_handle_ptr));
    const int device = src.get_device();

    // Mark the point on the caller's stream where src is fully produced.
    cudaEvent_t ready;
    C10_CUDA_CHECK(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
    C10_CUDA_CHECK(cudaEventRecord(ready, at::cuda::getCurrentCUDAStream(device)));

    auto r = runs.to(at::kCPU).contiguous();

    const int64_t id = new_gpu_job_id();
    if (trace_on()) {
        trace_emit("gds.submit",
                   "{\"job\":" + std::to_string(id) + ",\"op\":\"write\",\"runs\":" +
                   std::to_string(r.size(0)) + ",\"bytes\":" +
                   std::to_string(src.numel() * src.element_size()) + "}");
    }

    auto job = [id, handle, device, ready, src, r, sector_size, page_size]() {
        c10::cuda::CUDAGuard guard(device);
        wait_ready_event(id, ready);

        const int64_t* rp = r.data_ptr<int64_t>();
        void* src_raw = src.data_ptr();
        const int64_t total_bytes = src.numel() * src.element_size();
        torch::Tensor tail;          // page-sized GPU scratch for the last partial page
        std::vector<GpuWriteIo> ios;

        // Same run/chunk/tail layout as device_write, so reads of this
        // tensor (gather, device_read_and_verify) line up exactly.
        for (int64_t k = 0; k < r.size(0); ++k) {
            const int64_t file_off = rp[3*k], buf_off = rp[3*k+1], size = rp[3*k+2];

            for (int64_t done = 0; done < size; done += GPU_WRITE_MAX_IO) {
                const int64_t chunk = std::min(GPU_WRITE_MAX_IO, size - done);
                const int64_t b = buf_off + done;
                if (b >= total_bytes) break;

                if (b + chunk > total_bytes) {
                    const int64_t full = (total_bytes - b) / page_size * page_size;
                    if (full > 0) {
                        ios.push_back({src_raw, b, file_off + done, full});
                    }
                    // Last partial page: copy into a zeroed page buffer, write the whole page
                    // zero-fill and copy on the same stream so they stay ordered
                    auto stream = c10::cuda::getStreamFromPool(false, device);
                    c10::cuda::CUDAStreamGuard stream_guard(stream);
                    tail = torch::zeros({page_size}, src.options().dtype(at::kByte));
                    C10_CUDA_CHECK(cudaMemcpyAsync(
                        tail.data_ptr(),
                        static_cast<const uint8_t*>(src_raw) + b + full,
                        total_bytes - b - full,
                        cudaMemcpyDeviceToDevice,
                        stream));
                    C10_CUDA_CHECK(cudaStreamSynchronize(stream));
                    ios.push_back({tail.data_ptr(), 0, file_off + done + full, page_size});
                    continue;
                }
                ios.push_back({src_raw, b, file_off + done, chunk});
            }
        }

        for (const GpuWriteIo& io : ios) {
            TORCH_CHECK(io.dev_off % sector_size == 0 && io.size % sector_size == 0,
                        "gpu_write: unaligned I/O dev_off=", io.dev_off, " size=", io.size);
        }

        if (trace_on()) {
            int64_t bytes = 0;
            for (const GpuWriteIo& io : ios) bytes += io.size;
            trace_emit("gds.ios", trace_args({{"job", id}, {"ios", static_cast<int64_t>(ios.size())},
                                              {"bytes", bytes}, {"tail", tail.defined()}}));
        }
        gpu_write_run_batches(handle, ios, CUFILE_WRITE, id);   // `tail` stays alive until this returns
    };

    start_gpu_job(id, std::move(job));
    return id;
}

void gpu_write_wait(int64_t id) {
    std::future<void> fut;
    {
        std::lock_guard<std::mutex> lock(g_gpu_write_mutex);
        auto it = g_gpu_write_jobs.find(id);
        if (it == g_gpu_write_jobs.end()) return;   // already waited
        fut = std::move(it->second);
        g_gpu_write_jobs.erase(it);
    }
    // Caller blocks on job `id` from wait_begin to wait_end.
    if (trace_on()) trace_emit("gds.wait_begin", trace_args({{"job", id}}));
    struct End {
        int64_t id;
        ~End() { if (trace_on()) trace_emit("gds.wait_end", trace_args({{"job", id}})); }
    } end{id};
    fut.get();   // rethrows the worker's error, if any
}

void gpu_write_wait_all() {
    std::vector<int64_t> ids;
    {
        std::lock_guard<std::mutex> lock(g_gpu_write_mutex);
        for (auto& kv : g_gpu_write_jobs) ids.push_back(kv.first);
    }
    std::sort(ids.begin(), ids.end());
    std::string first_error;
    for (int64_t id : ids) {
        try {
            gpu_write_wait(id);
        } catch (const std::exception& e) {
            if (first_error.empty()) first_error = e.what();
        }
    }
    TORCH_CHECK(first_error.empty(), first_error);
}

// Blocking version: submit and wait.
void gpu_write(
    int64_t dev_handle_ptr,
    torch::Tensor src,
    torch::Tensor runs,
    int64_t sector_size,
    int64_t page_size
) {
    gpu_write_wait(gpu_write_async(dev_handle_ptr, src, runs, sector_size, page_size));
}


// ---------------------------------------------------------------------------
// SSD -> GPU gather with the cuFile batch API, run asynchronously.
//
// gather_partitions_direct_raw_async() returns a job id at once. A worker
// thread waits until `dst` is free to overwrite (a CUDA event recorded on the
// caller's current stream), then reads every run into `dst` in batched
// chunks. The data is in `dst` only after gather_wait(id) returns; no CUDA
// stream knows about these reads, so wait before any kernel uses `dst`.
// ---------------------------------------------------------------------------

int64_t gather_partitions_direct_raw_async(
    int64_t dev_handle_ptr,
    torch::Tensor dst,
    torch::Tensor runs,          /* [N, 3] int64: (dev_off, dst_off, size) in bytes */
    int64_t sector_size
) {
    TORCH_CHECK(dst.is_cuda() && dst.is_contiguous(), "dst must be a contiguous CUDA tensor");
    TORCH_CHECK(runs.dim() == 2 && runs.size(1) == 3 && runs.scalar_type() == at::kLong,
                "runs must be an [N, 3] int64 tensor");

    CUfileHandle_t handle =
        reinterpret_cast<CUfileHandle_t>(static_cast<uintptr_t>(dev_handle_ptr));
    const int device = dst.get_device();
    const int64_t dst_bytes = dst.numel() * dst.element_size();

    // Build the chunk list now, so bad runs fail in the caller.
    // A run may extend past the end of dst (the zero-padded last page of a
    // whole-tensor read, see gpu_write_async): the sectors that fit are read
    // straight into dst, the rest of that chunk into a GPU scratch buffer, and
    // only the bytes inside dst are copied over after the reads.
    struct TailCopy {
        torch::Tensor scratch;   // holds the chunk's padded end
        int64_t dst_off;         // where its first byte goes in dst
        int64_t bytes;           // bytes copied to dst (< scratch size)
    };
    auto r = runs.to(at::kCPU).contiguous();
    const int64_t* rp = r.data_ptr<int64_t>();
    void* dst_raw = dst.data_ptr();
    std::vector<GpuWriteIo> ios;
    std::vector<TailCopy> tails;
    for (int64_t k = 0; k < r.size(0); ++k) {
        const int64_t dev_off = rp[3*k], buf_off = rp[3*k+1], size = rp[3*k+2];
        TORCH_CHECK(buf_off >= 0 && buf_off < dst_bytes,
                    "gather run ", k, " starts outside dst: buf_off=", buf_off,
                    " dst_bytes=", dst_bytes);
        if (dev_off % sector_size != 0 || size % sector_size != 0) {
            // Rows smaller than a sector: read whole sectors, keep the rows
            TORCH_CHECK(g_gds_emulate.load(std::memory_order_relaxed),
                        "gather run ", k, " not sector-aligned: dev_off=", dev_off, " size=", size,
                        ". Rows smaller than a sector need --gds 0 or 2");
            TORCH_CHECK(buf_off + size <= dst_bytes, "gather run ", k, " ends outside dst");
            split_unaligned(dev_off, size, sector_size,
                            [&](int64_t at, int64_t dev, int64_t len, int64_t skip, int64_t copy) {
                                ios.push_back({dst_raw, buf_off + at, dev, len, skip, copy});
                            });
            continue;
        }
        for (int64_t done = 0; done < size; done += GPU_WRITE_MAX_IO) {
            const int64_t b = buf_off + done;
            if (b >= dst_bytes) break;   // rest of the run is padding
            const int64_t chunk = std::min(GPU_WRITE_MAX_IO, size - done);
            if (b + chunk <= dst_bytes) {
                ios.push_back({dst_raw, b, dev_off + done, chunk});
                continue;
            }
            const int64_t full = (dst_bytes - b) / sector_size * sector_size;
            if (full > 0) ios.push_back({dst_raw, b, dev_off + done, full});
            const int64_t rest = chunk - full;   // sector multiple, includes padding
            auto scratch = torch::empty({rest}, dst.options().dtype(at::kByte));
            ios.push_back({scratch.data_ptr(), 0, dev_off + done + full, rest});
            tails.push_back({scratch, b + full, dst_bytes - b - full});
        }
    }

    // Kernels still using this memory (e.g. a freed tensor it was reused from)
    // must finish before the reads overwrite it.
    cudaEvent_t ready;
    C10_CUDA_CHECK(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
    C10_CUDA_CHECK(cudaEventRecord(ready, at::cuda::getCurrentCUDAStream(device)));

    const int64_t id = new_gpu_job_id();
    if (trace_on()) {
        int64_t bytes = 0;
        for (const GpuWriteIo& io : ios) bytes += io.size;
        trace_emit("gds.submit",
                   "{\"job\":" + std::to_string(id) + ",\"op\":\"read\",\"runs\":" +
                   std::to_string(r.size(0)) + ",\"ios\":" + std::to_string(ios.size()) +
                   ",\"bytes\":" + std::to_string(bytes) +
                   ",\"tail\":" + std::to_string(tails.size()) + "}");
    }

    auto job = [id, handle, device, ready, dst, ios = std::move(ios), tails = std::move(tails)]() {
        c10::cuda::CUDAGuard guard(device);
        wait_ready_event(id, ready);
        gpu_write_run_batches(handle, ios, CUFILE_READ, id);   // `dst` held alive until done
        if (!tails.empty()) {
            if (trace_on()) {
                trace_emit("gds.tail_copy",
                           trace_args({{"job", id}, {"n", static_cast<int64_t>(tails.size())}}));
            }
            // Valid bytes of the padded last page: scratch -> dst.
            auto stream = c10::cuda::getStreamFromPool(false, device);
            for (const TailCopy& t : tails) {
                C10_CUDA_CHECK(cudaMemcpyAsync(
                    static_cast<uint8_t*>(dst.data_ptr()) + t.dst_off,
                    t.scratch.data_ptr(), t.bytes, cudaMemcpyDeviceToDevice, stream));
            }
            C10_CUDA_CHECK(cudaStreamSynchronize(stream));
        }
    };

    start_gpu_job(id, std::move(job));
    return id;
}

// ---------------------------------------------------------------------------
// GPU <-> SSD transfers without cuFile.
//
// gather_partitions_nvme_async / gpu_write_nvme_async use the same runs,
// chunking and job/wait API as the cuFile versions, but move data with NVMe
// passthrough ioctls (nvme_read / nvme_write) on pinned host memory plus
// cudaMemcpyAsync. I/Os are processed in windows of NVME_WINDOW bytes. Each
// window's ioctls run on GRINNDER_NVME_THREADS threads (default 16), because
// every ioctl blocks until its command completes.
// ---------------------------------------------------------------------------

static constexpr int64_t NVME_WINDOW = 64LL << 20;

static int nvme_io_threads() {
    static const int n = [] {
        const char* v = std::getenv("GRINNDER_NVME_THREADS");
        const int x = v ? std::atoi(v) : 0;
        return x > 0 ? x : 16;
    }();
    return n;
}

// Runs fn(0..n-1) on up to nvme_io_threads() threads. Stops handing out work
// after the first exception and rethrows its message once all threads joined.
static void run_nvme_parallel(size_t n, const std::function<void(size_t)>& fn) {
    std::atomic<size_t> cursor{0};
    std::atomic<bool> failed{false};
    std::string error;
    std::mutex error_mutex;
    auto worker = [&] {
        for (size_t i; !failed && (i = cursor.fetch_add(1)) < n;) {
            try {
                fn(i);
            } catch (const std::exception& e) {
                std::lock_guard<std::mutex> lock(error_mutex);
                if (!failed.exchange(true)) error = e.what();
            }
        }
    };
    std::vector<std::thread> threads;
    const size_t nt = std::min<size_t>(nvme_io_threads(), n);
    for (size_t t = 0; t < nt; ++t) threads.emplace_back(worker);
    for (auto& t : threads) t.join();
    TORCH_CHECK(error.empty(), error);
}

// ---------------------------------------------------------------------------
// Vector reads (FEMU blackbox SSD built with HOST_FTL, opcode 0x92).
//
// One command carries a list of up to N physical 512 B sector addresses and
// returns their data packed in list order. Buffer layout of one command:
//   [ u64 addr[nr] | padding to 4 KiB ][ nr * 512 B data ]
// cdw12[15:0] = nr - 1, cdw13 = 0 (list in the data buffer's first page).
// The buffer must be page aligned, or the kernel bounces it and the device
// would not see the list.
//
// Small I/Os (boundary rows) are packed into vector commands; large ones
// (own-partition runs, whole tensors) keep using nvme_read.
//   GRINNDER_NVME_VECTOR=1          turn it on
//   GRINNDER_NVME_VECTOR_MAX=64     sectors per command (max 512)
//   GRINNDER_NVME_VECTOR_MIN_IO=32768  pack I/Os smaller than this (bytes)
// If the device or kernel refuses the command, vector reads are switched
// off for the rest of the run and the reads are redone one I/O at a time.
// ---------------------------------------------------------------------------

static constexpr int64_t VEC_SECTOR = 512;
static constexpr int64_t VEC_LIST_BYTES = 4096;
static constexpr int VEC_HARD_MAX = 512;            // FEMU BB_MAX_VEC
static constexpr uint8_t NVME_OPC_VECTOR_READ = 0x92;

struct NvmeVecConfig {
    bool on;
    int max_entries;
    int64_t min_io;
};

static const NvmeVecConfig& nvme_vec_config() {
    static const NvmeVecConfig cfg = [] {
        NvmeVecConfig c{false, 64, 32 * 1024};
        if (const char* v = std::getenv("GRINNDER_NVME_VECTOR")) c.on = std::atoi(v) != 0;
        if (const char* v = std::getenv("GRINNDER_NVME_VECTOR_MAX")) {
            const int x = std::atoi(v);
            if (x > 0) c.max_entries = std::min(x, VEC_HARD_MAX);
        }
        if (const char* v = std::getenv("GRINNDER_NVME_VECTOR_MIN_IO")) {
            const long long x = std::atoll(v);
            if (x > 0) c.min_io = x;
        }
        if (c.on) {
            std::fprintf(stderr,
                         "[nvme] vector reads on: up to %d sectors per command, "
                         "packing I/Os smaller than %lld B\n",
                         c.max_entries, static_cast<long long>(c.min_io));
        }
        return c;
    }();
    return cfg;
}

// Read commands sent by gather_partitions_nvme_async, printed at process exit.
struct NvmeReadCounters {
    std::atomic<uint64_t> plain_cmds{0};
    std::atomic<uint64_t> vec_cmds{0};
    std::atomic<uint64_t> vec_sectors{0};
    std::atomic<uint64_t> gather_jobs{0};
    ~NvmeReadCounters() {
        if (gather_jobs.load() == 0) return;
        const uint64_t v = vec_cmds.load();
        std::fprintf(stderr,
                     "[nvme] gather jobs=%llu, plain read cmds=%llu, vector read cmds=%llu "
                     "(%llu sectors, avg %.1f per cmd)\n",
                     static_cast<unsigned long long>(gather_jobs.load()),
                     static_cast<unsigned long long>(plain_cmds.load()),
                     static_cast<unsigned long long>(v),
                     static_cast<unsigned long long>(vec_sectors.load()),
                     v ? static_cast<double>(vec_sectors.load()) / v : 0.0);
    }
};
static NvmeReadCounters g_nvme_counters;

// Set once a vector command is refused; from then on plain reads only.
static std::atomic<bool> g_vec_disabled{false};

static void disable_vector_reads(const std::string& why) {
    if (!g_vec_disabled.exchange(true)) {
        std::fprintf(stderr, "[nvme] vector reads off: %s. Using one read per I/O.\n",
                     why.c_str());
    }
}

// Namespace id of the block device behind fd (cached per fd); 0 if unknown.
static uint32_t nvme_nsid(int64_t fd) {
    static std::mutex m;
    static std::unordered_map<int64_t, uint32_t> cache;
    std::lock_guard<std::mutex> lock(m);
    auto it = cache.find(fd);
    if (it != cache.end()) return it->second;
    const int r = ioctl(static_cast<int>(fd), NVME_IOCTL_ID);
    const uint32_t nsid = r > 0 ? static_cast<uint32_t>(r) : 0;
    cache.emplace(fd, nsid);
    return nsid;
}

// One vector read. region: page-aligned, list already in its first nr*8 bytes,
// data lands at region + VEC_LIST_BYTES. Returns 0, an NVMe status (> 0) or -errno.
static int nvme_vread(int64_t fd, uint32_t nsid, uint8_t* region, int nr) {
    struct nvme_passthru_cmd c;
    std::memset(&c, 0, sizeof(c));
    c.opcode = NVME_OPC_VECTOR_READ;
    c.nsid = nsid;
    c.addr = reinterpret_cast<uint64_t>(region);
    c.data_len = static_cast<uint32_t>(VEC_LIST_BYTES + nr * VEC_SECTOR);
    c.cdw12 = static_cast<uint32_t>(nr - 1);
    c.cdw13 = 0;
    const int ret = ioctl(static_cast<int>(fd), NVME_IOCTL_IO_CMD, &c);
    return ret < 0 ? -errno : ret;
}

static std::string nvme_ret_str(int ret) {
    char s[64];
    if (ret < 0) std::snprintf(s, sizeof(s), "errno=%d (%s)", -ret, strerror(-ret));
    else std::snprintf(s, sizeof(s), "nvme_status=0x%x", ret);
    return s;
}

// Errors that mean "this device/kernel can't do vector reads" (fall back),
// as opposed to a failed read (report it).
//   Invalid Command Opcode: FEMU built without HOST_FTL.
//   Invalid Field: FEMU refused the command itself (list + data > MDTS,
//     LBA format size != FTL sector size, buffer in the CMB, ...).
//   EINVAL/EPERM/EACCES/ENOTTY: the kernel refused it (size above
//     max_hw_sectors, no CAP_SYS_ADMIN, not an NVMe device).
// An LBA Out of Range (0x80) or any other status is a real read error.
static bool vector_unsupported(int ret) {
    if (ret > 0) {
        const int sc = ret & 0x7ff;                   // SCT (10:8) | SC (7:0)
        return sc == 0x001 || sc == 0x002;
    }
    return ret == -EINVAL || ret == -EPERM || ret == -EACCES || ret == -ENOTTY;
}

int64_t gather_partitions_nvme_async(
    int64_t fd,
    torch::Tensor dst,
    torch::Tensor runs,          /* [N, 3] int64: (dev_off, dst_off, size) in bytes */
    int64_t sector_size
) {
    TORCH_CHECK(dst.is_cuda() && dst.is_contiguous(), "dst must be a contiguous CUDA tensor");
    TORCH_CHECK(runs.dim() == 2 && runs.size(1) == 3 && runs.scalar_type() == at::kLong,
                "runs must be an [N, 3] int64 tensor");

    const int device = dst.get_device();
    const int64_t dst_bytes = dst.numel() * dst.element_size();

    // Build the chunk list now, so bad runs fail in the caller.
    // A run may extend past the end of dst (the zero-padded last page of a
    // whole-tensor read): the full sectors are read, but only the bytes that
    // fall inside dst are copied (`copy` below).
    struct ReadIo {
        int64_t buf_off;   // first byte in dst
        int64_t dev_off;   // device byte offset
        int64_t size;      // bytes read from the device (sector multiple)
        int64_t copy;      // bytes copied to dst (<= size)
        int64_t skip = 0;  // bytes read before the first one copied (rows < a sector)
    };
    auto r = runs.to(at::kCPU).contiguous();
    const int64_t* rp = r.data_ptr<int64_t>();
    std::vector<ReadIo> ios;
    for (int64_t k = 0; k < r.size(0); ++k) {
        const int64_t dev_off = rp[3*k], buf_off = rp[3*k+1], size = rp[3*k+2];
        TORCH_CHECK(buf_off >= 0 && buf_off < dst_bytes,
                    "gather run ", k, " starts outside dst: buf_off=", buf_off,
                    " dst_bytes=", dst_bytes);
        if (dev_off % sector_size != 0 || size % sector_size != 0) {
            // Rows smaller than a sector: read whole sectors, keep the rows
            TORCH_CHECK(buf_off + size <= dst_bytes, "gather run ", k, " ends outside dst");
            split_unaligned(dev_off, size, sector_size,
                            [&](int64_t at, int64_t dev, int64_t len, int64_t skip, int64_t copy) {
                                ios.push_back({buf_off + at, dev, len, copy, skip});
                            });
            continue;
        }
        for (int64_t done = 0; done < size; done += GPU_WRITE_MAX_IO) {
            const int64_t b = buf_off + done;
            if (b >= dst_bytes) break;   // rest of the run is padding
            const int64_t chunk = std::min(GPU_WRITE_MAX_IO, size - done);
            ios.push_back({b, dev_off + done, chunk, std::min(chunk, dst_bytes - b)});
        }
    }

    // Kernels still using this memory must finish before the copies overwrite it.
    cudaEvent_t ready;
    C10_CUDA_CHECK(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
    C10_CUDA_CHECK(cudaEventRecord(ready, at::cuda::getCurrentCUDAStream(device)));

    auto job = [fd, device, ready, dst, sector_size, ios = std::move(ios)]() {
        c10::cuda::CUDAGuard guard(device);
        C10_CUDA_CHECK(cudaEventSynchronize(ready));
        C10_CUDA_CHECK(cudaEventDestroy(ready));
        if (ios.empty()) return;
        g_nvme_counters.gather_jobs.fetch_add(1);

        auto stream = c10::cuda::getStreamFromPool(false, device);
        const auto pinned = torch::TensorOptions().dtype(torch::kUInt8).pinned_memory(true);
        torch::Tensor stage[2] = {torch::empty({NVME_WINDOW}, pinned),
                                  torch::empty({NVME_WINDOW}, pinned)};
        cudaEvent_t copied[2];
        bool pending[2] = {false, false};
        for (auto& e : copied) C10_CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));

        uint8_t* dst_raw = static_cast<uint8_t*>(dst.data_ptr());
        std::string error;

        // Vector reads: only for 512 B sectors (the list holds sector addresses).
        const NvmeVecConfig& vcfg = nvme_vec_config();
        const bool vec = vcfg.on && !g_vec_disabled.load() && sector_size == VEC_SECTOR;
        const uint32_t nsid = vec ? nvme_nsid(fd) : 0;
        if (vec && nsid == 0) disable_vector_reads("NVME_IOCTL_ID failed on the device fd");
        const int64_t vec_max_bytes = static_cast<int64_t>(vcfg.max_entries) * VEC_SECTOR;
        auto packable = [&](const ReadIo& io) {
            return io.size < vcfg.min_io && io.size <= vec_max_bytes;
        };

        // One command: a single plain read, or a vector read of `count`
        // consecutive I/Os. `region` is its staging offset (vector: the list
        // page; data follows at region + VEC_LIST_BYTES).
        struct Cmd {
            size_t first;     // index of its first I/O within the window
            size_t count;
            bool vector;
            int64_t region;
        };

        size_t next = 0;
        int buf = 0;
        while (next < ios.size() && error.empty()) {
            // The GPU copy out of this buffer (two windows ago) must be done first.
            if (pending[buf]) {
                C10_CUDA_CHECK(cudaEventSynchronize(copied[buf]));
                pending[buf] = false;
            }
            uint8_t* st = stage[buf].data_ptr<uint8_t>();
            const bool use_vec = vec && !g_vec_disabled.load();
            // Vector regions start on a page boundary of the actual address.
            const int64_t base_pad =
                (-static_cast<int64_t>(reinterpret_cast<uintptr_t>(st))) & (VEC_LIST_BYTES - 1);

            // Next window: as many commands as fit in one staging buffer.
            // Plain I/Os sit back to back; each vector command takes a page
            // aligned [list page | data] region.
            const size_t first = next;
            std::vector<int64_t> stage_off;   // per I/O of the window
            std::vector<Cmd> cmds;
            int64_t used = 0;
            while (next < ios.size()) {
                if (use_vec && packable(ios[next])) {
                    const int64_t start =
                        base_pad + (((used - base_pad) + VEC_LIST_BYTES - 1) & ~(VEC_LIST_BYTES - 1));
                    size_t j = next;
                    int64_t data = 0;
                    while (j < ios.size() && packable(ios[j]) &&
                           data + ios[j].size <= vec_max_bytes) {
                        data += ios[j].size;
                        ++j;
                    }
                    if (start + VEC_LIST_BYTES + data > NVME_WINDOW) break;
                    int64_t off = start + VEC_LIST_BYTES;
                    for (size_t k = next; k < j; ++k) {
                        stage_off.push_back(off);
                        off += ios[k].size;
                    }
                    cmds.push_back({next - first, j - next, true, start});
                    used = off;
                    next = j;
                } else {
                    if (used + ios[next].size > NVME_WINDOW) break;
                    stage_off.push_back(used);
                    cmds.push_back({next - first, 1, false, used});
                    used += ios[next].size;
                    ++next;
                }
            }
            const size_t n = next - first;

            try {
                run_nvme_parallel(cmds.size(), [&](size_t c) {
                    const Cmd& cmd = cmds[c];
                    if (cmd.vector && !g_vec_disabled.load()) {
                        uint8_t* region = st + cmd.region;
                        uint64_t* list = reinterpret_cast<uint64_t*>(region);
                        int e = 0;
                        for (size_t k = cmd.first; k < cmd.first + cmd.count; ++k) {
                            const ReadIo& io = ios[first + k];
                            const uint64_t lba = static_cast<uint64_t>(io.dev_off / VEC_SECTOR);
                            for (int64_t s = 0; s < io.size / VEC_SECTOR; ++s) list[e++] = lba + s;
                        }
                        const int ret = nvme_vread(fd, nsid, region, e);
                        if (ret == 0) {
                            if (g_nvme_counters.vec_cmds.fetch_add(1) == 0) {
                                std::fprintf(stderr,
                                             "[nvme] first vector read ok: %d sectors, "
                                             "first lba=%llu\n",
                                             e, static_cast<unsigned long long>(list[0]));
                            }
                            g_nvme_counters.vec_sectors.fetch_add(e);
                            return;
                        }
                        TORCH_CHECK(vector_unsupported(ret),
                                    "NVMe vector read failed: ", e, " sectors, first lba=",
                                    list[0], " ", nvme_ret_str(ret));
                        std::string hint;
                        if (ret == -EACCES || ret == -EPERM) {
                            hint = "; vendor opcode 0x92 needs root (CAP_SYS_ADMIN)";
                        } else if (ret == -EINVAL) {
                            hint = "; try a smaller GRINNDER_NVME_VECTOR_MAX";
                        }
                        disable_vector_reads("vector read refused (" + nvme_ret_str(ret) + ")" +
                                             hint);
                    }
                    // Plain reads (also the fallback for a refused vector command).
                    for (size_t k = cmd.first; k < cmd.first + cmd.count; ++k) {
                        const ReadIo& io = ios[first + k];
                        nvme_read(fd, st + stage_off[k], io.dev_off / sector_size, io.size,
                                  sector_size);
                    }
                    g_nvme_counters.plain_cmds.fetch_add(cmd.count);
                });
            } catch (const std::exception& e) {
                error = e.what();    // still wait for copies already queued below
                break;
            }

            // If only parts of the sectors read are wanted, move those parts
            // together first (in place, towards the front), so spans stay long.
            bool pack = false;
            for (size_t i = 0; i < n; ++i) pack = pack || ios[first + i].copy != ios[first + i].size;
            if (pack) {
                int64_t off = 0;
                for (size_t i = 0; i < n; ++i) {
                    const ReadIo& io = ios[first + i];
                    std::memmove(st + off, st + stage_off[i] + io.skip, io.copy);
                    stage_off[i] = off;
                    off += io.copy;
                }
            }

            // One copy per span that is contiguous in dst and in staging
            // (usually long runs; vector regions end at their list pages).
            for (size_t i = 0; i < n;) {
                int64_t len = ios[first + i].copy;
                size_t j = i + 1;
                while (j < n && ios[first + j].buf_off == ios[first + i].buf_off + len &&
                       stage_off[j] == stage_off[i] + len) {
                    len += ios[first + j].copy;
                    ++j;
                }
                C10_CUDA_CHECK(cudaMemcpyAsync(dst_raw + ios[first + i].buf_off, st + stage_off[i],
                                               len, cudaMemcpyHostToDevice, stream));
                i = j;
            }
            C10_CUDA_CHECK(cudaEventRecord(copied[buf], stream));
            pending[buf] = true;
            buf ^= 1;
        }

        // `dst` holds the data once gather_wait() returns.
        C10_CUDA_CHECK(cudaStreamSynchronize(stream));
        for (auto& e : copied) cudaEventDestroy(e);
        TORCH_CHECK(error.empty(), error);
    };

    std::lock_guard<std::mutex> lock(g_gpu_write_mutex);
    const int64_t id = g_gpu_write_next_id++;
    g_gpu_write_jobs.emplace(id, std::async(std::launch::async, std::move(job)));
    return id;
}

// GPU -> SSD write without cuFile: copies `src` to pinned host memory one
// window at a time, then writes it with nvme_write. Same runs and tail-page
// layout as device_write / gpu_write_async, so the existing reads line up.
// Finish with gpu_write_wait(id).
int64_t gpu_write_nvme_async(
    int64_t fd,
    torch::Tensor src,           /* contiguous CUDA tensor */
    torch::Tensor runs,          /* [N, 3] int64: (dev_off, buf_off, size), same as device_write */
    int64_t sector_size,
    int64_t page_size
) {
    TORCH_CHECK(src.is_cuda() && src.is_contiguous(), "src must be a contiguous CUDA tensor");
    TORCH_CHECK(runs.dim() == 2 && runs.size(1) == 3 && runs.scalar_type() == at::kLong,
                "runs must be an [N, 3] int64 tensor");
    TORCH_CHECK(page_size > 0 && page_size % sector_size == 0 && page_size <= NVME_WINDOW,
                "page_size must be a multiple of sector_size");

    struct WriteIo {
        int64_t buf_off;   // first byte in src
        int64_t dev_off;   // device byte offset
        int64_t size;      // bytes written to the device
        int64_t valid;     // bytes taken from src; the rest (tail page) is zeros
    };

    const int device = src.get_device();
    const int64_t total_bytes = src.numel() * src.element_size();
    auto r = runs.to(at::kCPU).contiguous();
    const int64_t* rp = r.data_ptr<int64_t>();

    std::vector<WriteIo> ios;
    for (int64_t k = 0; k < r.size(0); ++k) {
        const int64_t file_off = rp[3*k], buf_off = rp[3*k+1], size = rp[3*k+2];
        for (int64_t done = 0; done < size; done += GPU_WRITE_MAX_IO) {
            const int64_t chunk = std::min(GPU_WRITE_MAX_IO, size - done);
            const int64_t b = buf_off + done;
            if (b >= total_bytes) break;
            if (b + chunk > total_bytes) {
                const int64_t full = (total_bytes - b) / page_size * page_size;
                if (full > 0) ios.push_back({b, file_off + done, full, full});
                ios.push_back({b + full, file_off + done + full, page_size, total_bytes - b - full});
                continue;
            }
            ios.push_back({b, file_off + done, chunk, chunk});
        }
    }
    for (const WriteIo& io : ios) {
        TORCH_CHECK(io.dev_off % sector_size == 0 && io.size % sector_size == 0,
                    "gpu_write: unaligned I/O dev_off=", io.dev_off, " size=", io.size);
    }

    // Mark the point on the caller's stream where src is fully produced.
    cudaEvent_t ready;
    C10_CUDA_CHECK(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
    C10_CUDA_CHECK(cudaEventRecord(ready, at::cuda::getCurrentCUDAStream(device)));

    auto job = [fd, device, ready, src, sector_size, ios = std::move(ios)]() {
        c10::cuda::CUDAGuard guard(device);
        C10_CUDA_CHECK(cudaEventSynchronize(ready));
        C10_CUDA_CHECK(cudaEventDestroy(ready));
        if (ios.empty()) return;

        auto stream = c10::cuda::getStreamFromPool(false, device);
        const auto pinned = torch::TensorOptions().dtype(torch::kUInt8).pinned_memory(true);
        torch::Tensor stage = torch::empty({NVME_WINDOW}, pinned);
        uint8_t* st = stage.data_ptr<uint8_t>();
        const uint8_t* src_raw = static_cast<const uint8_t*>(src.data_ptr());

        size_t next = 0;
        while (next < ios.size()) {
            const size_t first = next;
            int64_t used = 0;
            while (next < ios.size() && used + ios[next].size <= NVME_WINDOW) {
                used += ios[next].size;
                ++next;
            }
            const size_t n = next - first;

            std::vector<int64_t> stage_off(n);
            for (size_t i = 0, off = 0; i < n; ++i) {
                stage_off[i] = off;
                off += ios[first + i].size;
            }

            // GPU -> staging. Merge I/Os that are back to back in src (a tail
            // page ends a span, since its zero padding is not in src).
            for (size_t i = 0; i < n;) {
                int64_t len = ios[first + i].valid;
                size_t j = i + 1;
                while (j < n && ios[first + j - 1].valid == ios[first + j - 1].size &&
                       ios[first + j].buf_off == ios[first + i].buf_off + len) {
                    len += ios[first + j].valid;
                    ++j;
                }
                C10_CUDA_CHECK(cudaMemcpyAsync(st + stage_off[i], src_raw + ios[first + i].buf_off,
                                               len, cudaMemcpyDeviceToHost, stream));
                i = j;
            }
            C10_CUDA_CHECK(cudaStreamSynchronize(stream));
            for (size_t i = 0; i < n; ++i) {
                const WriteIo& io = ios[first + i];
                if (io.valid < io.size) std::memset(st + stage_off[i] + io.valid, 0, io.size - io.valid);
            }

            // Staging -> SSD.
            run_nvme_parallel(n, [&](size_t i) {
                const WriteIo& io = ios[first + i];
                nvme_write(fd, st + stage_off[i], io.dev_off / sector_size, io.size, sector_size);
            });
        }
    };

    std::lock_guard<std::mutex> lock(g_gpu_write_mutex);
    const int64_t id = g_gpu_write_next_id++;
    g_gpu_write_jobs.emplace(id, std::async(std::launch::async, std::move(job)));
    return id;
}

// Gathers and GPU writes share one job table, so either wait works for both.
void gather_wait(int64_t id) { gpu_write_wait(id); }

// Blocking version: submit and wait.
void gather_partitions_direct_raw(
    int64_t dev_handle_ptr,
    torch::Tensor dst,
    torch::Tensor runs,
    int64_t sector_size
) {
    gather_wait(gather_partitions_direct_raw_async(dev_handle_ptr, dst, runs, sector_size));
}


bool device_read_and_verify(
    int64_t fd,
    torch::Tensor expected_src,  
    torch::Tensor runs,
    int64_t sector_size,
    int64_t page_size
) {
    TORCH_CHECK(!expected_src.is_cuda() && expected_src.is_contiguous(),
                "expected_src must be contiguous CPU");
    TORCH_CHECK(runs.dim() == 2 && runs.size(1) == 3 && runs.scalar_type() == at::kLong);

    auto r = runs.contiguous();
    const int64_t* rp = r.data_ptr<int64_t>();
    const uint8_t* src_raw = static_cast<const uint8_t*>(expected_src.data_ptr());
    const int64_t total_bytes = expected_src.numel() * expected_src.element_size();
    const int64_t MAX_IO = 128 * 1024;
    std::vector<uint8_t> tail(page_size);

    /* 1. Read-back buffer, zero-filled so unread bytes show up as mismatches */
    torch::Tensor read_cpu = torch::zeros({total_bytes}, torch::kUInt8);
    uint8_t* dst_raw = read_cpu.data_ptr<uint8_t>();

    /* 2. Read back using the exact same run/chunk/tail layout as device_write */
    for(int64_t k = 0; k < r.size(0); ++k){
        const int64_t file_off = rp[3*k], buf_off = rp[3*k+1], size = rp[3*k+2];

        for(int64_t done = 0; done < size; done += MAX_IO){
            const int64_t chunk = std::min(MAX_IO, size - done);
            const int64_t b = buf_off + done;
            if (b >= total_bytes) break;
            uint8_t* data = dst_raw + b;

            if(b + chunk > total_bytes){
                const int64_t full = (total_bytes - b) / page_size * page_size;
                if (full > 0) {                      // read the full pages first
                    nvme_read(fd, data, (file_off + done) / sector_size, full, sector_size);
                }

                // last partial page: read the whole page, keep only the valid bytes
                std::fill(tail.begin(), tail.end(), 0);
                nvme_read(fd, tail.data(), (file_off + done + full) / sector_size,
                          page_size, sector_size);
                std::memcpy(data + full, tail.data(), total_bytes - b - full);
                continue;
            }
            nvme_read(fd, data, (file_off + done) / sector_size, chunk, sector_size);
        }
    }

    /* 3. Byte-for-byte comparison */
    int64_t diff_count = 0;
    int64_t first_diff_byte = -1;

    for (int64_t b = 0; b < total_bytes; ++b) {
        if (src_raw[b] != dst_raw[b]) {
            if (first_diff_byte == -1) {
                first_diff_byte = b;
            }
            diff_count++;
        }
    }

    if (diff_count > 0) {
        // Find which run holds the first bad byte so we can report its device location
        int64_t diff_run = -1, diff_dev_off = -1;
        for (int64_t k = 0; k < r.size(0); ++k) {
            const int64_t file_off = rp[3*k], buf_off = rp[3*k+1], size = rp[3*k+2];
            if (first_diff_byte >= buf_off && first_diff_byte < buf_off + size) {
                diff_run = k;
                diff_dev_off = file_off + (first_diff_byte - buf_off);
                break;
            }
        }

        printf("\n================ [VERIFICATION DIFF DETECTED] ================\n");
        printf(" Total bytes checked    : %ld\n", total_bytes);
        printf(" Total mismatched bytes: %ld / %ld\n", diff_count, total_bytes);
        printf(" First mismatch at byte : %ld\n", first_diff_byte);
        if (diff_run >= 0) {
            printf(" -> Run Index           : %ld\n", diff_run);
            printf(" -> Device byte offset  : %ld\n", diff_dev_off);
            printf(" -> LBA                 : %ld\n", diff_dev_off / sector_size);
            printf(" -> Byte within Page    : %ld\n", diff_dev_off % page_size);
        } else {
            printf(" -> Byte is not covered by any run (never written/read)\n");
        }
        printf("\n Hex Dump around first mismatch (Offset %ld):\n", first_diff_byte);
        
        int64_t start = std::max<int64_t>(0, first_diff_byte - 16);
        int64_t end = std::min<int64_t>(total_bytes, first_diff_byte + 32);

        printf(" Offset | Expected (Ground Truth)   | Read-back (From NVMe)\n");
        printf(" ---------------------------------------------------------\n");
        for (int64_t k = start; k < end; ++k) {
            printf(" %06ld | 0x%02x %s                      | 0x%02x\n", 
                  k, src_raw[k], (src_raw[k] == dst_raw[k]) ? "==" : "!=", dst_raw[k]);
        }
        printf("==============================================================\n\n");
        return false;
    }

    return true;
}



void scatter_partitions(int pid, torch::Tensor src,
                        std::vector<torch::Tensor> dsts,
                        std::vector<torch::Tensor> boundaries) {
  AT_ASSERTM(src.is_cuda(), "Source must be a CUDA tensor");
  for (auto &dst : dsts) {
    AT_ASSERTM(!dst.is_cuda(), "Destinations must be CPU tensors");
  }
  AT_ASSERTM(src.is_contiguous(), "Source must be contiguous");

  auto stream = at::cuda::getCurrentCUDAStream(src.get_device());
  AT_ASSERTM(stream != at::cuda::getDefaultCUDAStream(src.get_device()),
             "Async scatter requires a non-default CUDA stream");

  const int64_t copy = trace_copy_submit(1, true, stream.id(), src.numel() * src.element_size());
  AT_DISPATCH_ALL_TYPES_AND(at::ScalarType::Half,src.scalar_type(), "scatter_partitions", [&] {
    getD2HPool().run([=] {
      auto src_data = src.data_ptr<scalar_t>();
      int64_t feat_dim = src.numel() / src.size(0);
      int64_t total_offset = 0;

      // First: D2H copy intra-partition gradient, then accumulate
      auto self_size = dsts[pid].size(0);

      // Clone previous values BEFORE overwriting (for accumulation)
      auto prev_values = dsts[pid].detach().clone();

      cudaMemcpyAsync(dsts[pid].data_ptr<scalar_t>(), src_data,
                      self_size * feat_dim * sizeof(scalar_t),
                      cudaMemcpyDeviceToHost, stream);

      // Wait for D2H to complete before accumulation.
      cudaStreamSynchronize(stream);

      // Accumulate: new_values += previous_values (write-back pattern)
      dsts[pid].add_(prev_values);
      total_offset += self_size;

      // Then: scatter boundary gradients with index_put_ accumulate
      for (size_t i = 0; i < dsts.size(); i++) {
        if ((int)i == pid)
          continue;
        auto index = boundaries[i];
        if (index.numel() == 0)
          continue;

        // Temporary buffer for D2H of this boundary slice
        auto slice = torch::empty({index.size(0), feat_dim},
                                  dsts[i].options());
        cudaMemcpyAsync(slice.data_ptr<scalar_t>(),
                        src_data + total_offset * feat_dim,
                        index.size(0) * feat_dim * sizeof(scalar_t),
                        cudaMemcpyDeviceToHost, stream);

        // Wait for D2H before accumulation
        cudaStreamSynchronize(stream);

        // Accumulate into destination partition at boundary indices
        dsts[i].index_put_({index}, slice, /*accumulate=*/true);
        total_offset += index.size(0);
      }

      AT_ASSERTM(total_offset == src.size(0),
                  "Scatter: copied size mismatch with source");
      trace_copy_done(copy);
    }, copy);
  });
}


// python3 setup.py build_ext --inplace