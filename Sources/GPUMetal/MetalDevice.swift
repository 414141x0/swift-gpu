#if canImport(Metal)
public import GPU
public import Metal

/// The GPU of an Apple device.
///
/// Shaders are written in the Metal Shading Language. Both functions of a pipeline get the arguments of a draw as `constant Arguments& [[buffer(0)]]`.
public final class MetalDevice: GPUDevice {
    /// What handles stand for, by their number. Numbers of what was released are given out again.
    private struct Table<Element> {
        private var slots: [Element?] = [], free: [Int] = []
        mutating func insert(_ e: Element) -> UInt32 {
            if let i = free.popLast() { slots[i] = e; return UInt32(i) }
            slots.append(e)
            return UInt32(slots.count - 1)
        }
        mutating func remove(_ id: UInt32) {
            if Int(id) < slots.count, slots[Int(id)] != nil { slots[Int(id)] = nil; free.append(Int(id)) }
        }
        func find(_ id: UInt32) throws(GPUError) -> Element {
            guard Int(id) < slots.count, let e = slots[Int(id)] else { throw .badHandle }
            return e
        }
    }

    public let device: any MTLDevice
    private let queue: any MTLCommandQueue
    private var buffers = Table<any MTLBuffer>()
    private var textures = Table<(texture: any MTLTexture, format: GPUPixelFormat)>()
    private var pipelines = Table<any MTLRenderPipelineState>()
    private var submitted: UInt64 = 0
    private var pending: [(ticket: UInt64, commands: any MTLCommandBuffer)] = []
    public private(set) var lastDuration = 0.0

    /// - Parameter device: The one the system prefers, unless told otherwise.
    public init(_ device: (any MTLDevice)? = nil) throws(GPUError) {
        guard let device = device ?? MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else { throw .unavailable }
        self.device = device
        self.queue = queue
    }

    // MARK: - Memory

    public func makeBuffer(byteCount: Int) throws(GPUError) -> GPUBuffer {
        let count = max(byteCount, 16)
        guard let made = device.makeBuffer(length: count, options: .storageModeShared) else { throw .outOfMemory }
        return GPUBuffer(id: buffers.insert(made), address: GPUAddress(rawValue: made.gpuAddress), byteCount: count)
    }

    public func write(_ bytes: RawSpan, to buffer: GPUBuffer, at offset: Int = 0) throws(GPUError) {
        let to = try buffers.find(buffer.id)
        guard offset >= 0, bytes.byteCount <= to.length, offset <= to.length - bytes.byteCount else { throw .badHandle }
        // Metal gives buffers only as pointers. The range written is inside the buffer: checked above.
        bytes.withUnsafeBytes { from in
            if let start = from.baseAddress { unsafe to.contents().advanced(by: offset).copyMemory(from: start, byteCount: from.count) }
        }
    }

    public func release(_ buffer: GPUBuffer) { buffers.remove(buffer.id) }

    // MARK: - Textures

    public func makeTexture(width: Int, height: Int, format: GPUPixelFormat) throws(GPUError) -> GPUTexture {
        let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: format.metal, width: max(width, 1), height: max(height, 1), mipmapped: false)
        d.usage = [.renderTarget, .shaderRead]
        d.storageMode = .shared
        guard let made = device.makeTexture(descriptor: d) else { throw .outOfMemory }
        return GPUTexture(id: textures.insert((made, format)))
    }

    public func write(_ pixels: Span<UInt8>, bytesPerRow: Int, to texture: GPUTexture, x: Int, y: Int, width: Int, height: Int) throws(GPUError) {
        let (to, format) = try textures.find(texture.id), row = width * format.bytesPerPixel
        guard x >= 0, y >= 0, width > 0, height > 0, x <= to.width - width, y <= to.height - height,
              bytesPerRow >= row, pixels.count >= (height - 1) * bytesPerRow + row else { throw .badHandle }
        // Metal reads `height` rows of `row` bytes, `bytesPerRow` apart: all inside `pixels`, as checked above.
        pixels.withUnsafeBytes { from in
            if let start = from.baseAddress { unsafe to.replace(region: MTLRegionMake2D(x, y, width, height), mipmapLevel: 0, withBytes: start, bytesPerRow: bytesPerRow) }
        }
    }

    public func pixels(of texture: GPUTexture) throws(GPUError) -> [UInt8] {
        let (from, format) = try textures.find(texture.id), row = from.width * format.bytesPerPixel
        var out = [UInt8](repeating: 0, count: row * from.height)
        // `out` has room for exactly all rows of the texture.
        out.withUnsafeMutableBytes { to in
            if let start = to.baseAddress { unsafe from.getBytes(start, bytesPerRow: row, from: MTLRegionMake2D(0, 0, from.width, from.height), mipmapLevel: 0) }
        }
        return out
    }

    public func address(of texture: GPUTexture) throws(GPUError) -> GPUAddress {
        // The address is all there is in an `MTLResourceID`, and the only way to it is through its bytes.
        withUnsafeBytes(of: try textures.find(texture.id).texture.gpuResourceID) { GPUAddress(rawValue: unsafe $0.load(as: UInt64.self)) }
    }

    public func release(_ texture: GPUTexture) { textures.remove(texture.id) }

    // MARK: - Drawing

    public func makePipeline(_ descriptor: GPUPipelineDescriptor) throws(GPUError) -> GPUPipeline {
        guard let library = try? device.makeLibrary(source: descriptor.source, options: nil),
              let vertex = library.makeFunction(name: descriptor.vertex), let fragment = library.makeFunction(name: descriptor.fragment) else { throw .badShader }
        let d = MTLRenderPipelineDescriptor()
        d.vertexFunction = vertex
        d.fragmentFunction = fragment
        guard let color = d.colorAttachments[0] else { throw .failed }
        color.pixelFormat = descriptor.target.metal
        if descriptor.blends {
            color.isBlendingEnabled = true
            color.sourceRGBBlendFactor = .one; color.destinationRGBBlendFactor = .oneMinusSourceAlpha
            color.sourceAlphaBlendFactor = .one; color.destinationAlphaBlendFactor = .oneMinusSourceAlpha
        }
        guard let made = try? device.makeRenderPipelineState(descriptor: d) else { throw .badShader }
        return GPUPipeline(id: pipelines.insert(made))
    }

    /// Adds a draw to an encoder of yours, for instance one that draws to a window.
    public func encode(_ draw: GPUDraw, into encoder: any MTLRenderCommandEncoder) throws(GPUError) {
        let pipeline = try pipelines.find(draw.pipeline.id), bytes = draw.arguments.bytes
        // Metal takes no more than this at once.
        guard bytes.count <= 4096 else { throw .outOfMemory }
        if draw.instanceCount == 0 || draw.vertexCount == 0 { return }
        encoder.setRenderPipelineState(pipeline)
        for b in draw.buffers { encoder.useResource(try buffers.find(b.id), usage: .read, stages: [.vertex, .fragment]) }
        for (i, t) in draw.textures.enumerated() {
            let texture = try textures.find(t.id).texture
            encoder.useResource(texture, usage: .read, stages: .fragment)
            // For devices without addresses of textures, such as the simulators.
            if i < 31 { encoder.setFragmentTexture(texture, index: i) }
        }
        // Metal copies the arguments, `count` bytes of the array.
        bytes.withUnsafeBytes { from in
            guard let start = from.baseAddress else { return }
            unsafe encoder.setVertexBytes(start, length: from.count, index: 0)
            unsafe encoder.setFragmentBytes(start, length: from.count, index: 0)
        }
        encoder.drawPrimitives(type: draw.shape == .triangles ? .triangle : .triangleStrip, vertexStart: 0, vertexCount: draw.vertexCount, instanceCount: draw.instanceCount)
    }

    /// Adds passes to a command buffer of yours, before what you add yourself.
    public func encode(_ passes: [GPUPass], into commands: any MTLCommandBuffer) throws(GPUError) {
        for p in passes {
            let d = MTLRenderPassDescriptor()
            guard let color = d.colorAttachments[0] else { throw .failed }
            color.texture = try textures.find(p.target.id).texture
            color.storeAction = .store
            color.loadAction = p.clearColor == nil ? .load : .clear
            if let c = p.clearColor { color.clearColor = MTLClearColor(red: Double(c.x), green: Double(c.y), blue: Double(c.z), alpha: Double(c.w)) }
            guard let encoder = commands.makeRenderCommandEncoder(descriptor: d) else { throw .failed }
            // An encoder that isn't ended must not go away.
            defer { encoder.endEncoding() }
            for draw in p.draws { try encode(draw, into: encoder) }
        }
    }

    public func submit(_ passes: [GPUPass]) throws(GPUError) -> GPUTicket {
        guard let commands = queue.makeCommandBuffer() else { throw .failed }
        try encode(passes, into: commands)
        commands.commit()
        submitted += 1
        pending.append((submitted, commands))
        return GPUTicket(value: submitted)
    }

    public func wait(for ticket: GPUTicket) throws(GPUError) {
        var isFine = true
        while let (number, commands) = pending.first, number <= ticket.value {
            commands.waitUntilCompleted()
            if commands.status != .completed { isFine = false }
            lastDuration = commands.gpuEndTime - commands.gpuStartTime
            pending.removeFirst()
        }
        if !isFine { throw .failed }
    }
}

extension GPUPixelFormat {
    var metal: MTLPixelFormat {
        switch self { case .rgba8: .rgba8Unorm; case .bgra8: .bgra8Unorm; case .r8: .r8Unorm; case .rgba16Float: .rgba16Float }
    }
}
#endif
