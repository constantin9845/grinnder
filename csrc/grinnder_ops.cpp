#include <torch/extension.h>

#include "cpu/subgraph.h"
#include "cpu/io_uring_engine.h"
#include "cuda/async_transfer.h"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  // Async GPU <-> Host transfers
  m.def("h2d_copy_async", &h2d_copy_async, "Async CPU-host to GPU copy");
  m.def("d2h_copy_async", &d2h_copy_async, "Async GPU to CPU-host copy");
  m.def("h2d_synchronize", &h2d_synchronize, "Wait for H2D thread pool");
  m.def("d2h_synchronize", &d2h_synchronize, "Wait for D2H thread pool");

  // Partition gather/scatter
  m.def("gather_partitions", &gather_partitions,
        "Gather features from host partitions to GPU tensor");
  m.def("gather_partitions_direct", &gather_partitions_direct,
        "Gather features from storage files to GPU tensor");
  m.def("gather_activations_direct", &gather_activations_direct,
        "Gather activations from storage files to GPU tensor (full files)");
  m.def("scatter_partitions", &scatter_partitions,
        "Scatter GPU gradient to host partitions with accumulation");

  // Subgraph extraction
  m.def("build_subgraph", &build_subgraph,
        "Extract 1-hop subgraph with contiguous relabeling");

  // io_uring engine for host <-> storage
  py::class_<IoUringEngine>(m, "IoUringEngine")
      .def(py::init<int>(), py::arg("queue_depth") = 64)
      .def("submit_read", &IoUringEngine::submit_read)
      .def("submit_write", &IoUringEngine::submit_write)
      .def("wait", &IoUringEngine::wait)
      .def("wait_all", &IoUringEngine::wait_all)
      .def("poll", &IoUringEngine::poll)
      .def("pending", &IoUringEngine::pending)
      .def("has_io_uring", &IoUringEngine::has_io_uring);

  m.def("open_files", &open_files, "Open and register GDS partition files (CUDA)");
  m.def("close_files", &close_files, "Deregister GDS handles and close file descriptors (CUDA)");
  m.def("device_write", &device_write, "Write CPU tensors to storage");
  m.def("gpu_write", &gpu_write, "Write GPU tensors directly to storage (blocking)",
        py::call_guard<py::gil_scoped_release>());
  m.def("gpu_write_async", &gpu_write_async, "Start a cuFile batch write of a GPU tensor; returns a job id");
  m.def("gpu_write_nvme_async", &gpu_write_nvme_async,
        "Start a GPU tensor write using host copies + NVMe writes (no cuFile); returns a job id");
  m.def("gpu_write_wait", &gpu_write_wait, "Wait for one async GPU write",
        py::call_guard<py::gil_scoped_release>());
  m.def("gpu_write_wait_all", &gpu_write_wait_all, "Wait for all async GPU writes",
        py::call_guard<py::gil_scoped_release>());
  m.def("device_read_and_verify", &device_read_and_verify, "Write CPU tensors to storage and verify no corruption");
  m.def("register_fd", &register_fd, "register fd with CUfile");
  m.def("set_gds_direct", &set_gds_direct, "Turn GDS mode (cuFile batch path) on or off");
  m.def("get_gds_direct", &get_gds_direct, "Whether GDS mode is on");
  m.def("set_gds_emulate", &set_gds_emulate,
        "GDS mode with NVMe ioctls instead of cuFile (same batches and trace events)");
  m.def("get_gds_emulate", &get_gds_emulate, "Whether GDS emulation is on");
  m.def("trace_enable", &trace_enable, "Turn the event trace on or off");
  m.def("trace_enabled", &trace_enabled, "Whether the event trace is on");
  m.def("trace_event", &trace_event, "Record one trace event (name, JSON args)");
  m.def("trace_pending", &trace_pending, "Number of trace events not drained yet");
  m.def("trace_drain", &trace_drain,
        "Return and clear trace events as (seq, t_ns, tid, name, args_json) tuples");
  m.def("gather_partitions_direct_raw", &gather_partitions_direct_raw,
        "Gather rows from raw block device to GPU tensor (blocking)",
        py::call_guard<py::gil_scoped_release>());
  m.def("gather_partitions_direct_raw_async", &gather_partitions_direct_raw_async,
        "Start a cuFile batch gather into a GPU tensor; returns a job id");
  m.def("gather_partitions_nvme_async", &gather_partitions_nvme_async,
        "Start a gather into a GPU tensor using NVMe reads + host copies (no cuFile); returns a job id");
  m.def("gather_wait", &gather_wait, "Wait for one async gather",
        py::call_guard<py::gil_scoped_release>());
}
