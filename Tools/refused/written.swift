// cannot assign through subscript: subscript is get-only
// A shader writes to what it only reads.
import GPU
import Shaders

@Kernel struct Clear {
    let all: Reads<Float>
    func body(_ thread: KernelInputs) { all[thread.index] = 0 }
}
