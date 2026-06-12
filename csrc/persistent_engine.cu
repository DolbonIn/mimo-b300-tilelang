// Experimental persistent decode engine skeleton for MiMo B300 TileLang Lab.
//
// This is not a production kernel. It defines the queue/task structure and the
// control-flow skeleton needed for Stage M3 experiments.

#include <cuda/std/atomic>
#include <stdint.h>

namespace mimo_b300 {

enum TaskKind : uint16_t {
  TASK_NONE = 0,
  TASK_RMS_QKV_ROPE_KV = 1,
  TASK_SWA_ATTENTION = 2,
  TASK_GLOBAL_ATTENTION = 3,
  TASK_MOE_ROUTE = 4,
  TASK_MOE_GEMM1 = 5,
  TASK_MOE_GEMM2_COMBINE = 6,
  TASK_DFLASH_DRAFT = 7,
  TASK_DFLASH_VERIFY_ACCEPT = 8,
  TASK_TP_EP_COMM = 9,
  TASK_STOP = 65535,
};

struct WorkItem {
  uint32_t request_id;
  uint16_t layer_id;
  uint16_t kind;
  uint32_t token_start;
  uint32_t token_count;
  uint32_t expert_id;
  uint64_t payload_ptr;
};

struct WorkQueue {
  WorkItem* items;
  uint32_t capacity;
  cuda::std::atomic<uint32_t>* head;
  cuda::std::atomic<uint32_t>* tail;
};

__device__ bool queue_pop(WorkQueue q, WorkItem* out) {
  uint32_t h = q.head->load(cuda::std::memory_order_relaxed);
  uint32_t t = q.tail->load(cuda::std::memory_order_acquire);
  if (h == t) return false;
  if (q.head->compare_exchange_strong(h, h + 1, cuda::std::memory_order_acq_rel)) {
    *out = q.items[h % q.capacity];
    return true;
  }
  return false;
}

__device__ void run_task(const WorkItem& item) {
  // TODO: dispatch to TileLang/CUDA device functions or compiled kernels.
  // In Stage M3, this will be replaced with persistent worker calls for:
  // - fused RMS/QKV/RoPE/KV write
  // - SWA attention window=128
  // - MXFP4 MoE GEMM1/GEMM2
  // - DFlash draft/verify/accept scan
  (void)item;
}

extern "C" __global__ void mimo_persistent_engine(WorkQueue queue, uint32_t* stop_flag) {
  const int warp_id = threadIdx.x / 32;
  const int lane = threadIdx.x % 32;

  // Warp-role sketch:
  // warps 0-2: memory/metadata producer
  // warp 3: communication or scale decode
  // warps 4-7: compute consumers
  (void)warp_id;
  (void)lane;

  while (true) {
    if (__ldg(stop_flag) != 0) return;

    WorkItem item;
    bool has_work = false;
    if (threadIdx.x == 0) {
      has_work = queue_pop(queue, &item);
    }
    // TODO: broadcast item and has_work through shared memory or warp primitives.
    __syncthreads();

    if (has_work) {
      if (item.kind == TASK_STOP) return;
      run_task(item);
    }

    // Backoff policy must be measured. Busy spin gives low latency but may waste
    // SMs when the host/request queue is empty.
  }
}

}  // namespace mimo_b300
