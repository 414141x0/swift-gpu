// cannot convert value of type 'GPUTensor<Float, 3>' to expected argument type
// A tensor has as many indices as the shader gives it.
import GPU
import GPUTensors
import ShaderTensors
import Shaders

@Kernel struct Twice {
    let from: Tensor<Float, 2>, to: OwnTensor<Float, 2>
    func body(_ thread: KernelInputs) { to[thread.own] = from[thread.position.y, thread.index] * 2 }
}
func run(_ twice: Twice.Kernel, _ a: GPUTensor<Float, 3>, _ b: GPUTensor<Float, 2>) -> GPUJob { twice(count: b, from: a, to: b) }
