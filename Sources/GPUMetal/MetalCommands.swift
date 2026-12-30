// GPUMetal/MetalCommands.swift
// Takes down work for the GPU of an Apple device.

#if canImport(Metal)
import CMetalBytes
public import GPU
public import Metal

/// Work that is taken down for a `MetalDevice`. Use it only where `submit` hands it to you.
public struct MetalCommands: GPUCommands {
    let device: MetalDevice
    /// What Metal knows it as, for instance to present a drawable with it.
    public let buffer: any MTLCommandBuffer
    private var encoder: (any MTLComputeCommandEncoder)?
    private var last: UInt32?
    private var isConcurrent = false
    /// How many arrays there were when the encoder was told of them.
    private var shown = 0

    init(device: MetalDevice, buffer: any MTLCommandBuffer) { self.device = device; self.buffer = buffer }

    mutating func end() { encoder?.endEncoding(); encoder = nil; last = nil }

    /// The encoder for jobs, which stays open from one to the next.
    private mutating func open() throws(GPUError) -> any MTLComputeCommandEncoder {
        if let encoder {
            if !device.hasBarriers, shown != device.made { device.show(encoder); shown = device.made }
            return encoder
        }
        guard let e = buffer.makeComputeCommandEncoder(dispatchType: isConcurrent ? .concurrent : .serial) else { throw .failed }
        if device.hasBarriers { e.barrier(afterQueueStages: [.dispatch, .blit, .fragment], beforeStages: .dispatch) }
        device.show(e); shown = device.made
        encoder = e
        return e
    }

    public mutating func run(_ job: borrowing GPUJob) throws(GPUError) {
        let kernel = try device.kernels.find(job.kernel.id)
        if !kernel.wants.fit(job.arguments) { throw .badArguments(kernel.wants.names) }
        if case .exactly(let n) = job.count, n.min() <= 0 { return }
        let e = try open()
        if last != job.kernel.id { e.setComputePipelineState(kernel.state); last = job.kernel.id }
        if !device.hasAddresses { for (i, t) in try device.bound(job.arguments).enumerated() { e.setTexture(t, index: i) } }
        if job.arguments.byteCount > 0 { guard metal_set_job_arguments(e, job.arguments.bytes) else { throw .failed } }
        // As wide as the GPU works at once, and in squares where there are rows.
        let wide = kernel.wide, most = kernel.most
        switch job.count {
        case .exactly(let n) where job.groupSize > 0:
            guard job.groupSize <= most else { throw .badShader("Only \(most) run together, not \(job.groupSize).") }
            e.dispatchThreadgroups(MTLSize(width: (n.x + job.groupSize - 1) / job.groupSize, height: n.y, depth: n.z), threadsPerThreadgroup: MTLSize(width: job.groupSize, height: 1, depth: 1))
        case .exactly(let n):
            e.dispatchThreads(MTLSize(width: n.x, height: n.y, depth: n.z), threadsPerThreadgroup: n.y > 1 ? MTLSize(width: wide, height: max(most / wide, 1), depth: 1) : MTLSize(width: most, height: 1, depth: 1))
        case .found(let a):
            guard a.count >= 3 else { throw .badHandle }
            e.dispatchThreadgroups(indirectBuffer: try device.buffers.find(a.id), indirectBufferOffset: a.byteOffset, threadsPerThreadgroup: MTLSize(width: wide, height: 1, depth: 1))
        }
    }

    public mutating func concurrently(_ body: (inout MetalCommands) throws(GPUError) -> Void) throws(GPUError) {
        if isConcurrent { return try body(&self) }
        // Another encoder waits for all of the one before.
        end(); isConcurrent = true
        defer { end(); isConcurrent = false }
        try body(&self)
    }

    public mutating func copy(_ from: GPUArray<UInt8>, to: GPUArray<UInt8>) throws(GPUError) {
        guard from.count <= to.count else { throw .badHandle }
        if from.count == 0 { return }
        let a = try device.buffers.find(from.id), b = try device.buffers.find(to.id)
        end()
        guard let e = buffer.makeBlitCommandEncoder() else { throw .failed }
        if device.hasBarriers { e.barrier(afterQueueStages: [.dispatch, .blit, .fragment], beforeStages: .blit) }
        e.copy(from: a, sourceOffset: from.byteOffset, to: b, destinationOffset: to.byteOffset, size: from.count)
        e.endEncoding()
    }

    public mutating func draw(into target: GPUTexture, clearColor: SIMD4<Float>?, _ body: (inout MetalDrawing) throws(GPUError) -> Void) throws(GPUError) {
        end()
        let d = MTLRenderPassDescriptor(), texture = try device.textures.find(target.id).texture
        guard let color = d.colorAttachments[0] else { throw .failed }
        color.texture = texture
        color.storeAction = .store
        color.loadAction = clearColor == nil ? .load : .clear
        if let c = clearColor { color.clearColor = MTLClearColor(red: Double(c.x), green: Double(c.y), blue: Double(c.z), alpha: Double(c.w)) }
        guard let encoder = buffer.makeRenderCommandEncoder(descriptor: d) else { throw .failed }
        defer { encoder.endEncoding() }
        // Pixels wait for the pixels before them, but corners don't, so that two passes can overlap.
        if device.hasBarriers {
            encoder.barrier(afterQueueStages: [.dispatch, .blit], beforeStages: [.vertex, .fragment])
            encoder.barrier(afterQueueStages: .fragment, beforeStages: .fragment)
        }
        device.show(encoder)
        var drawing = MetalDrawing(device: device, encoder: encoder, width: texture.width, height: texture.height)
        try body(&drawing)
    }
}

/// What is painted into one texture.
public struct MetalDrawing: GPUDrawing {
    let device: MetalDevice
    /// What Metal knows it as, for what this package can't do.
    public let encoder: any MTLRenderCommandEncoder
    let width: Int, height: Int
    private var last: UInt32?

    init(device: MetalDevice, encoder: any MTLRenderCommandEncoder, width: Int, height: Int) { self.device = device; self.encoder = encoder; self.width = width; self.height = height }

    public mutating func draw(_ draw: borrowing GPUDraw) throws(GPUError) {
        let pipeline = try device.pipelines.find(draw.pipeline.id)
        if !pipeline.wants.fit(draw.arguments) { throw .badArguments(pipeline.wants.names) }
        if case .exactly(let n) = draw.count, min(n.x, n.y) <= 0 { return }
        if last != draw.pipeline.id { encoder.setRenderPipelineState(pipeline.state); last = draw.pipeline.id }
        if !device.hasAddresses {
            for (i, t) in try device.bound(draw.arguments).enumerated() { if let t { encoder.useResource(t, usage: .read, stages: .fragment) }; encoder.setFragmentTexture(t, index: i) }
        }
        if draw.arguments.byteCount > 0 { guard metal_set_arguments(encoder, draw.arguments.bytes) else { throw .failed } }
        let shape: MTLPrimitiveType = draw.shape == .triangles ? .triangle : .triangleStrip
        switch draw.count {
        case .exactly(let n): encoder.drawPrimitives(type: shape, vertexStart: 0, vertexCount: n.x, instanceCount: n.y)
        case .found(let a):
            guard a.count >= 4 else { throw .badHandle }
            encoder.drawPrimitives(type: shape, indirectBuffer: try device.buffers.find(a.id), indirectBufferOffset: a.byteOffset)
        }
    }
    public mutating func clip(x: Int, y: Int, width w: Int, height h: Int) {
        let l = min(max(x, 0), width), t = min(max(y, 0), height), r = min(max(x + w, l), width), b = min(max(y + h, t), height)
        encoder.setScissorRect(MTLScissorRect(x: l, y: t, width: r - l, height: b - t))
    }
}
#endif
