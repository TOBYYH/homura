// The S9v2 kernels and reduction that write scaled products back by vector operations (addmm with
// a bias, say), compiled from csrc/gemm_s9.hip into a code object of their own. Kernels added to
// gemm_s9.hip's code object moved its unscaled TN instances (about 100 KiB each) to other
// addresses, which cost them 10% at 256^3 and 6% at 512^3 with the same instructions (M4-Perf
// step 1).
#define HMR_S9_SCALED_UNIT
#include "gemm_s9.hip"
