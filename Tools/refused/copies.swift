// error: 'a' used after consume
import GPU
func f<D: GPUDevice>(_ gpu: D) throws(GPUError) -> Int {
    let a = try GPUUniqueArray<UInt32, D>(count: 1, on: gpu)
    let b = a
    return a.count + b.count    // two owners
}
