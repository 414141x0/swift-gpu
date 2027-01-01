// cannot convert value of type 'GPUJobList' (aka 'GPUList<Dispatches>') to expected argument type
// What has been written as jobs can't be drawn.
import GPU
import GPULists
func f<D: GPUListDevice>(_ gpu: D, _ target: GPUTexture, _ jobs: GPUJobList) throws(GPUError) {
    try gpu.submit { c throws(GPUError) in try c.draw(into: target, clearColor: nil) { d throws(GPUError) in try d.draw(jobs) } }
}
