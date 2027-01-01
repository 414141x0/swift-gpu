// cannot convert value of type 'GPUArray<Float>' to expected argument type
// A shader is given an array of other values than it reads.
import GPU
import Shaders

@Kernel struct Lengths {
    let from: Reads<SIMD2<Float>>, to: Writes<Float>
    func body(_ thread: KernelInputs) { to[thread.own] = length(from[thread.index]) }
}
func run(_ lengths: Lengths.Kernel, _ a: GPUArray<Float>, _ b: GPUArray<Float>) -> GPUJob { lengths(count: 1, from: a, to: b) }
