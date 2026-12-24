module SparseConnectivityTracerExt

import ContinuousTransitionMessagePassingRules: ct_global_sparsity
using SparseConnectivityTracer: TracerSparsityDetector

ct_global_sparsity(::TracerSparsityDetector) = true

end
