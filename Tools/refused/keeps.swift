// error: missing reinitialization of inout parameter 'work' after consume
import GPU
func f<D: GPUDevice>(_ gpu: D) throws(GPUError) -> Bool {
    var kept: GPUWork<D.Commands>?
    try gpu.performAndWait { work throws(GPUError) in kept = consume work }     // keeps what is only there while work is taken down
    return kept == nil
}
