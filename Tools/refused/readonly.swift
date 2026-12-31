// error: cannot pass immutable value as inout argument
import GPU
func f<D: GPUDevice>(_ gpu: D, _ kernel: GPUKernel, _ a: borrowing GPUUniqueArray<UInt32, D>) throws(GPUError) {
    try gpu.performAndWait { work throws(GPUError) in
        try work.run(kernel, count: 1) { $0.writes(&a) }        // changes what it has only borrowed
    }
}
