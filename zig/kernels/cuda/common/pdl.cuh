// Programmatic dependent launch (PDL) in a kernel: griddepcontrol.wait and launch_dependents, no-ops in a plain launch.
//
// A kernel launched dependent (cuLaunchKernelEx, programmatic stream serialization) may start while the grid before it
// runs. Its every read of a buffer an earlier grid wrote, and its every write, must follow wait(); wait() returns once
// the grids before have completed and their writes are visible. So: wait() first, then launch_dependents(), then the
// body. Inputs another grid writes are read as plain loads (no const __restrict__ and no __ldg): ptxas may move a
// non-coherent load (LDG.E.CONSTANT) it takes as read-only for the whole kernel above the wait. Weights loaded once at
// start-up keep theirs. In SASS: wait is ACQBULK, launch_dependents PREEXIT, prefetch_l2 CCTL.E.PF2.
#pragma once

namespace tf_pdl {

__device__ __forceinline__ void wait() {
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void launch_dependents() {
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
}

// A dependent kernel's first statement: then it reads and writes exactly as a plain launch, and the next dependent
// grid may be scheduled once every block of this one has started.
__device__ __forceinline__ void enter() {
    wait();
    launch_dependents();
}

// A line of a static weight into L2 before wait(): memory no grid writes (never an activation), so it may load early.
__device__ __forceinline__ void prefetch_l2(const void* p) {
    asm volatile("prefetch.global.L2 [%0];\n" ::"l"(p));
}

}  // namespace tf_pdl
