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

    private static var drawing: MTLStages { [.vertex, .object, .mesh, .fragment] }
    private static var all: MTLStages { [.dispatch, .blit, .vertex, .object, .mesh, .fragment] }

    init(device: MetalDevice, buffer: any MTLCommandBuffer) { self.device = device; self.buffer = buffer }

    mutating func end() { encoder?.endEncoding(); encoder = nil; last = nil }

    /// The encoder for jobs, which stays open from one to the next.
    private mutating func open() throws(GPUError) -> any MTLComputeCommandEncoder {
        if let encoder {
            if !device.hasBarriers, shown != device.made { device.show(encoder); shown = device.made }
            return encoder
        }
        guard let e = buffer.makeComputeCommandEncoder(dispatchType: isConcurrent ? .concurrent : .serial) else { throw .failed }
        if device.hasBarriers { e.barrier(afterQueueStages: Self.all, beforeStages: .dispatch) }
        device.show(e); shown = device.made
        encoder = e
        return e
    }

    public mutating func run(_ job: borrowing GPUJob) throws(GPUError) {
        let kernel = try device.kernels.find(job.kernel.id)
        try kernel.wants.check(job.arguments)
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

    public mutating func barrier() throws(GPUError) { encoder?.memoryBarrier(scope: [.buffers, .textures]) }

    /// Copies wait for everything before them.
    private mutating func openCopies() throws(GPUError) -> any MTLBlitCommandEncoder {
        end()
        guard let e = buffer.makeBlitCommandEncoder() else { throw .failed }
        if device.hasBarriers { e.barrier(afterQueueStages: Self.all, beforeStages: .blit) }
        return e
    }
    public mutating func copy(_ from: GPUArray<UInt8>, to: GPUArray<UInt8>) throws(GPUError) {
        guard from.count <= to.count else { throw .badHandle }
        if from.count == 0 { return }
        let a = try device.buffers.find(from.id), b = try device.buffers.find(to.id), e = try openCopies()
        e.copy(from: a, sourceOffset: from.byteOffset, to: b, destinationOffset: to.byteOffset, size: from.count)
        e.endEncoding()
    }
    public mutating func copy(_ from: GPUArray<UInt8>, bytesPerRow: Int, to texture: GPUTexture, level: Int, layer: Int) throws(GPUError) {
        let a = try device.buffers.find(from.id), part = try Part(device.textures.find(texture.id), level, layer, from.count, bytesPerRow), e = try openCopies()
        e.copy(from: a, sourceOffset: from.byteOffset, sourceBytesPerRow: bytesPerRow, sourceBytesPerImage: 0, sourceSize: part.size, to: part.texture, destinationSlice: part.slice, destinationLevel: level, destinationOrigin: part.origin)
        e.endEncoding()
    }
    public mutating func copy(_ texture: GPUTexture, level: Int, layer: Int, to: GPUArray<UInt8>, bytesPerRow: Int) throws(GPUError) {
        let b = try device.buffers.find(to.id), part = try Part(device.textures.find(texture.id), level, layer, to.count, bytesPerRow), e = try openCopies()
        e.copy(from: part.texture, sourceSlice: part.slice, sourceLevel: level, sourceOrigin: part.origin, sourceSize: part.size, to: b, destinationOffset: to.byteOffset, destinationBytesPerRow: bytesPerRow, destinationBytesPerImage: 0)
        e.endEncoding()
    }
    /// One level and layer of a texture, if there is one and all of its rows are among so many bytes.
    private struct Part {
        let texture: any MTLTexture, size: MTLSize, slice: Int, origin: MTLOrigin
        init(_ t: (texture: any MTLTexture, format: GPUPixelFormat), _ level: Int, _ layer: Int, _ byteCount: Int, _ step: Int) throws(GPUError) {
            texture = t.texture
            let isVolume = texture.textureType == .type3D, layers = isVolume ? max(texture.depth >> max(level, 0), 1) : texture.textureType == .typeCube ? 6 : texture.arrayLength
            guard level >= 0, level < texture.mipmapLevelCount, layer >= 0, layer < layers, texture.sampleCount == 1 else { throw .badHandle }
            size = MTLSize(width: max(texture.width >> level, 1), height: max(texture.height >> level, 1), depth: 1)
            let row = size.width * t.format.bytesPerPixel
            guard step >= row, byteCount >= row, size.height - 1 <= (byteCount - row) / step else { throw .badHandle }
            slice = isVolume ? 0 : layer; origin = MTLOrigin(x: 0, y: 0, z: isVolume ? layer : 0)
        }
    }
    public mutating func makeLevels(of texture: GPUTexture) throws(GPUError) {
        let t = try device.textures.find(texture.id).texture
        if t.mipmapLevelCount < 2 { return }
        let e = try openCopies()
        e.generateMipmaps(for: t)
        e.endEncoding()
    }

    public mutating func draw(into targets: GPUTargets, _ body: (inout MetalDrawing) throws(GPUError) -> Void) throws(GPUError) {
        end()
        let d = MTLRenderPassDescriptor()
        var size: SIMD2<Int>?
        for (i, c) in targets.colors.enumerated() {
            guard let color = d.colorAttachments[i] else { throw .failed }
            let texture = try device.textures.find(c.texture.id).texture
            color.texture = texture
            size = size ?? SIMD2(texture.width, texture.height)
            if let r = c.resolve { color.resolveTexture = try device.textures.find(r.id).texture; color.storeAction = .multisampleResolve }
            else { color.storeAction = texture.storageMode == .memoryless ? .dontCare : .store }
            color.loadAction = c.clear == nil ? .load : .clear
            if let c = c.clear { color.clearColor = MTLClearColor(red: Double(c.x), green: Double(c.y), blue: Double(c.z), alpha: Double(c.w)) }
        }
        if let id = targets.depth?.id {
            let (texture, format) = try device.textures.find(id), store: MTLStoreAction = texture.storageMode == .memoryless ? .dontCare : .store
            size = size ?? SIMD2(texture.width, texture.height)
            guard let depth = d.depthAttachment, let stencil = d.stencilAttachment else { throw .failed }
            depth.texture = texture; depth.storeAction = store; depth.loadAction = targets.clearDepth == nil ? .load : .clear; depth.clearDepth = Double(targets.clearDepth ?? 1)
            if format == .depth32FloatStencil8 {
                stencil.texture = texture; stencil.storeAction = store; stencil.loadAction = targets.clearStencil == nil ? .load : .clear; stencil.clearStencil = UInt32(targets.clearStencil ?? 0)
            }
        }
        guard let size, let encoder = buffer.makeRenderCommandEncoder(descriptor: d) else { throw .failed }
        defer { encoder.endEncoding() }
        // Pixels wait for the pixels before them, but corners don't, so that two passes can overlap.
        if device.hasBarriers {
            encoder.barrier(afterQueueStages: [.dispatch, .blit], beforeStages: Self.drawing)
            encoder.barrier(afterQueueStages: .fragment, beforeStages: .fragment)
        }
        device.show(encoder)
        var drawing = MetalDrawing(device: device, encoder: encoder, width: size.x, height: size.y, hasDepth: targets.depth != nil)
        try body(&drawing)
    }
}

/// What is painted into one texture.
public struct MetalDrawing: GPUDrawing {
    let device: MetalDevice
    /// What Metal knows it as, for what this package can't do.
    public let encoder: any MTLRenderCommandEncoder
    let width: Int, height: Int
    private let hasDepth: Bool
    private var last: UInt32?, depth = GPUDepth.ignored, stencil: GPUStencil?, culling = GPUDraw.Culling.none

    init(device: MetalDevice, encoder: any MTLRenderCommandEncoder, width: Int, height: Int, hasDepth: Bool) {
        self.device = device; self.encoder = encoder; self.width = width; self.height = height; self.hasDepth = hasDepth
    }

    public mutating func draw(_ draw: borrowing GPUDraw) throws(GPUError) {
        let pipeline = try device.pipelines.find(draw.pipeline.id)
        try pipeline.wants.check(draw.arguments)
        if case .exactly(let n) = draw.count, min(n.x, n.y) <= 0 { return }
        if last != draw.pipeline.id { encoder.setRenderPipelineState(pipeline.state); last = draw.pipeline.id }
        if !device.hasAddresses {
            for (i, t) in try device.bound(draw.arguments).enumerated() { if let t { encoder.useResource(t, usage: .read, stages: .fragment) }; encoder.setFragmentTexture(t, index: i) }
        }
        if draw.depth != depth || draw.stencil != stencil {
            guard hasDepth else { throw .badArguments("The pass has no texture for depth.") }
            encoder.setDepthStencilState(try device.depthState(draw.depth, draw.stencil))
            if let s = draw.stencil { encoder.setStencilReferenceValue(UInt32(s.reference)) }
            depth = draw.depth; stencil = draw.stencil
        }
        if draw.culling != culling { culling = draw.culling; encoder.setCullMode(culling == .none ? .none : culling == .front ? .front : .back) }
        if let mesh = pipeline.mesh { return try drawMesh(draw, mesh) }

        if draw.arguments.byteCount > 0 { guard metal_set_arguments(encoder, draw.arguments.bytes) else { throw .failed } }
        let shape: MTLPrimitiveType = switch draw.shape { case .triangles: .triangle; case .triangleStrip: .triangleStrip; case .lines: .line; case .points: .point }
        if let indices = draw.indices {
            let (array, type): (GPUArray<UInt8>, MTLIndexType) = switch indices { case .small(let a): (a.bound(to: UInt8.self), .uint16); case .large(let a): (a.bound(to: UInt8.self), .uint32) }
            let buffer = try device.buffers.find(array.id)
            switch draw.count {
            case .exactly(let n):
                guard n.x <= array.count / (type == .uint16 ? 2 : 4) else { throw .badHandle }
                encoder.drawIndexedPrimitives(type: shape, indexCount: n.x, indexType: type, indexBuffer: buffer, indexBufferOffset: array.byteOffset, instanceCount: n.y)
            case .found(let a):
                guard a.count >= 5 else { throw .badHandle }
                encoder.drawIndexedPrimitives(type: shape, indexType: type, indexBuffer: buffer, indexBufferOffset: array.byteOffset, indirectBuffer: try device.buffers.find(a.id), indirectBufferOffset: a.byteOffset)
            }
            return
        }
        switch draw.count {
        case .exactly(let n): encoder.drawPrimitives(type: shape, vertexStart: 0, vertexCount: n.x, instanceCount: n.y)
        case .found(let a):
            guard a.count >= 4 else { throw .badHandle }
            encoder.drawPrimitives(type: shape, indirectBuffer: try device.buffers.find(a.id), indirectBufferOffset: a.byteOffset)
        }
    }
    private func drawMesh(_ draw: borrowing GPUDraw, _ mesh: (threads: MTLSize, object: MTLSize)) throws(GPUError) {
        if draw.arguments.byteCount > 0 { guard metal_set_mesh_arguments(encoder, draw.arguments.bytes) else { throw .failed } }
        switch draw.count {
        case .exactly(let n): encoder.drawMeshThreadgroups(MTLSize(width: n.x, height: n.y, depth: n.z), threadsPerObjectThreadgroup: mesh.object, threadsPerMeshThreadgroup: mesh.threads)
        case .found(let a):
            guard a.count >= 3 else { throw .badHandle }
            encoder.drawMeshThreadgroups(indirectBuffer: try device.buffers.find(a.id), indirectBufferOffset: a.byteOffset, threadsPerObjectThreadgroup: mesh.object, threadsPerMeshThreadgroup: mesh.threads)
        }
    }
    public mutating func viewport(x: Float, y: Float, width: Float, height: Float) {
        encoder.setViewport(MTLViewport(originX: Double(x), originY: Double(y), width: Double(width), height: Double(height), znear: 0, zfar: 1))
    }
    public mutating func clip(x: Int, y: Int, width w: Int, height h: Int) {
        let l = min(max(x, 0), width), t = min(max(y, 0), height), r = min(max(x + w, l), width), b = min(max(y + h, t), height)
        encoder.setScissorRect(MTLScissorRect(x: l, y: t, width: r - l, height: b - t))
    }
}
#endif
