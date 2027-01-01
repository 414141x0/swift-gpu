// overlapping accesses to 'a'
// A job would read and write the same memory, each thread while others do.
import GPU
import Shaders

@Kernel struct Shift {
    let from: Reads<Float>, to: Writes<Float>
    func body(_ thread: KernelInputs) { to[thread.own] = from[thread.index + 1] }
}
func run<Device: GPUDevice>(_ shift: Shift.Kernel, _ a: inout GPUUniqueArray<Float, Device>) -> GPUOwnedJob { shift(count: 1, from: a, to: &a) }
