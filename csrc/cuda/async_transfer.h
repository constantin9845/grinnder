#pragma once

#include <torch/extension.h>
#include <cufile.h>

// D2H: GPU -> CPU host tensor (on current CUDA stream, via D2H thread pool)
void d2h_copy_async(torch::Tensor src, torch::Tensor dst);

// H2D: CPU host tensor -> GPU (on current CUDA stream, via H2D thread pool)
void h2d_copy_async(torch::Tensor src, torch::Tensor dst);

// Gather: multiple host partitions -> one GPU tensor (via H2D thread pool)
// Layout: [intra(srcs[pid]) | boundary_from_p0 | boundary_from_p1 | ...]
void gather_partitions(int pid, std::vector<torch::Tensor> srcs,
                       torch::Tensor dst,
                       std::vector<torch::Tensor> boundaries);

void gather_partitions_direct(
    int pid,
    const std::vector<int>& fds,
    torch::Tensor dst,
    std::vector<torch::Tensor> boundaries);

void gather_activations_direct(
    const std::string& filepath,
    torch::Tensor dst);



// Scatter: one GPU tensor -> multiple host partitions with accumulation
// Layout matches gather. Accumulates into dst partitions.
// Synchronizes the stream before accumulation.
void scatter_partitions(int pid, torch::Tensor src,
                        std::vector<torch::Tensor> dsts,
                        std::vector<torch::Tensor> boundaries);

std::vector<int> open_files(const std::vector<std::string>& file_paths);
void close_files(const std::vector<int>& fds);

// Thread pool synchronization
void h2d_synchronize();
void d2h_synchronize();

bool device_read_and_verify(
    int64_t fd,
    torch::Tensor expected_src,  /* Ground truth CPU tensor */
    torch::Tensor runs,          /* [N, 3] int64: (file_off, buf_off, size), same as device_write */
    int64_t sector_size,
    int64_t page_size
);


int64_t register_fd(int raw_fd);

/* GDS mode (cuFile batch path + its workarounds). Set by StorageBackend from
   config.gds (--gds) before any I/O; off by default. */
void set_gds_direct(bool on);
bool get_gds_direct();

/* GDS emulation (--gds 2), on top of GDS mode: same batches and trace events, but
   the I/O uses NVMe ioctls + a pinned host buffer instead of cuFile. While on,
   pass the raw device fd as dev_handle_ptr. Set before any I/O; off by default. */
void set_gds_emulate(bool on);
bool get_gds_emulate();

/* Event trace (--trace): one chronological log of Python events and GDS
   worker events. trace_drain returns and clears (seq, t_ns, tid, name, args_json). */
void trace_enable(bool on);
bool trace_enabled();
void trace_event(const std::string& name, const std::string& args_json);
int64_t trace_pending();
std::vector<std::tuple<int64_t, int64_t, int64_t, std::string, std::string>> trace_drain();

static inline uint64_t encode_host_ftl_bit(uint64_t raw_ppa);

void gather_partitions_direct_raw(
  int64_t dev_handle_ptr,
  torch::Tensor dst,
  torch::Tensor runs,       /* [N, 3] int64: (dev_off, dst_off, size) in bytes */
  int64_t sector_size
);

/* Same as gather_partitions_direct_raw, but returns a job id at once; cuFile batch
   reads run on a worker thread. dst holds the data only after gather_wait(id). */
int64_t gather_partitions_direct_raw_async(
  int64_t dev_handle_ptr,
  torch::Tensor dst,
  torch::Tensor runs,
  int64_t sector_size
);
/* Same as gather_partitions_direct_raw_async, but without cuFile: NVMe passthrough
   reads (on the raw device fd) into pinned host memory, then copies to dst.
   Wait with gather_wait(id). */
int64_t gather_partitions_nvme_async(
  int64_t fd,
  torch::Tensor dst,
  torch::Tensor runs,
  int64_t sector_size
);
void gather_wait(int64_t id);

void gpu_write(
  int64_t dev_handle_ptr,
  torch::Tensor src,
  torch::Tensor runs,       /* [N, 3] int64: (dev_off, buf_off, size) in bytes */
  int64_t sector_size,
  int64_t page_size
);

/* Same as gpu_write, but returns a job id at once; cuFile batch writes run on a worker thread. */
int64_t gpu_write_async(
  int64_t dev_handle_ptr,
  torch::Tensor src,
  torch::Tensor runs,
  int64_t sector_size,
  int64_t page_size
);
void gpu_write_wait(int64_t id);
void gpu_write_wait_all();

/* Same as gpu_write_async, but without cuFile: copies src to pinned host memory,
   then NVMe passthrough writes on the raw device fd. Wait with gpu_write_wait(id). */
int64_t gpu_write_nvme_async(
  int64_t fd,
  torch::Tensor src,
  torch::Tensor runs,
  int64_t sector_size,
  int64_t page_size
);

void device_write(int64_t fd, torch::Tensor src, torch::Tensor runs,
                  int64_t sector_size, int64_t page_size);
