// cannot convert value of type 'GPURayShape' (aka 'GPURayTarget<OneShape>') to expected argument type
// A shader that looks into a scene is given one shape.
import GPU
import GPURays
import ShaderRays
import Shaders

@Kernel struct Look {
    let scene: RayScene, out: Writes<Float>
    func body(_ thread: KernelInputs) { out[thread.own] = scene.nearest(Ray(from: float3(0), along: float3(0, 0, 1))).distance }
}
func run(_ look: Look.Kernel, _ shape: GPURayShape, _ out: GPUArray<Float>) -> GPUJob { look(count: 1, scene: shape, out: out) }
