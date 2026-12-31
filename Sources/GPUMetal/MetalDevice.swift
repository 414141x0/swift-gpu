// GPUMetal/MetalDevice.swift
// The GPU of an Apple device.

#if canImport(Metal)
import CMetalBytes
public import GPU
#if canImport(IOSurface)
public import IOSurface
#endif
public import Metal

/// The GPU of an Apple device.
///
/// Shaders are written in the Metal Shading Language. Both functions of a pipeline get the arguments of a draw as `constant Arguments &a [[buffer(0)]]`,
/// and so does a kernel. Which time it runs is its `uint3 [[thread_position_in_grid]]`.
///
/// All that it has made may be read and written by every shader, so nobody has to list what a draw needs.
public final class MetalDevice: GPUDevice {
    public let device: any MTLDevice
    private let queue: any MTLCommandQueue
    /// Everything that shaders may look at. `nil` in simulators: there, Metal wants to be told anew each time, and keeps the order by itself.
    private let resident: (any MTLResidencySet)?
    private var isNew = false
    var buffers = Table<any MTLBuffer>(), textures = Table<(texture: any MTLTexture, format: GPUPixelFormat)>()
    var pipelines = Table<Pipeline>(), kernels = Table<Kernel>()
    /// Whether shaders find textures by their numbers. They don't in simulators.
    let hasAddresses: Bool

    /// Whether passes have to be told what to wait for.
    var hasBarriers: Bool { resident != nil }

    private var submitted: UInt64 = 0
    private let progress = Progress()
    private var pending: [(ticket: UInt64, commands: any MTLCommandBuffer)] = []
    /// What was released while the GPU may have worked with it.
    private var released: [(ticket: UInt64, object: any MTLAllocation)] = []
    /// Arrays that nobody has any more, for the next that need as much. It saves telling Metal of them each time. The oldest come first.
    private var spare: [any MTLBuffer] = [], spareSize = 0
    private static let mostSpare = 64 << 20
    /// How many arrays were made so far, with those that were made before.
    private(set) var made = 0
    private var isRecording = false
    private var libraries: [String: any MTLLibrary] = [:]
    private var samplers: [GPUSamplerDescriptor: any MTLSamplerState] = [:]
    private var depthStates: [DepthState: any MTLDepthStencilState] = [:]
    private struct DepthState: Hashable { var depth: GPUDepth, stencil: GPUStencil? }
    private var temporaries = Temporaries()

    /// - Parameter device: The one the system prefers, unless told otherwise.
    public init(_ device: (any MTLDevice)? = nil) throws(GPUError) {
        guard let device = device ?? MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else { throw .unavailable }
        self.device = device; self.queue = queue
        #if targetEnvironment(simulator)
        resident = nil; hasAddresses = false
        #else
        resident = try? device.makeResidencySet(descriptor: MTLResidencySetDescriptor())
        if let resident { queue.addResidencySet(resident) }
        hasAddresses = true
        #endif
    }
    public var lastDuration: Double { progress.duration }
    /// How many submissions it hasn't finished yet.
    public var behind: Int { Int(submitted - progress.done) }

    // MARK: - Memory

    private func keep(_ object: any MTLAllocation) { resident?.addAllocation(object); isNew = true }
    /// Lets go of something once the GPU is done with everything that was submitted.
    private func drop(_ object: any MTLAllocation) { released.append((isRecording ? submitted + 1 : submitted, object)); clean() }
    private func clean() {
        let done = progress.done
        pending.removeAll { $0.ticket <= done }
        released.removeAll { r in
            if r.ticket > done { return false }
            if let b = r.object as? any MTLBuffer, b.length <= Self.mostSpare / 2 { spare.append(b); spareSize += b.length } else { forget(r.object) }
            return true
        }
        while spareSize > Self.mostSpare { let b = spare.removeFirst(); spareSize -= b.length; forget(b) }
    }
    private func forget(_ object: any MTLAllocation) { resident?.removeAllocation(object); isNew = true }
    private func allocate(_ byteCount: Int) throws(GPUError) -> any MTLBuffer {
        made += 1
        // Up to an eighth more, so that there are fewer sizes.
        let step = max(16, 1 << (Int.bitWidth - 4 - max(byteCount, 16).leadingZeroBitCount)), size = (max(byteCount, 16) + step - 1) & ~(step - 1)
        if let i = spare.lastIndex(where: { $0.length == size }) { spareSize -= size; return spare.remove(at: i) }
        guard let made = device.makeBuffer(length: size, options: [.storageModeShared, hasBarriers ? .hazardTrackingModeUntracked : .hazardTrackingModeTracked]) else { throw .outOfMemory }
        keep(made)
        return made
    }

    public func makeArray<T>(of type: T.Type, count: Int) throws(GPUError) -> GPUArray<T> {
        let (size, isTooLarge) = count.multipliedReportingOverflow(by: MemoryLayout<T>.stride)
        guard count >= 0, !isTooLarge else { throw .outOfMemory }
        let made = try allocate(size)
        return GPUArray(id: buffers.insert(made), pointer: GPUPointer(rawValue: made.gpuAddress), count: count)
    }
    public func write(_ bytes: RawSpan, to array: GPUArray<UInt8>) throws(GPUError) {
        guard bytes.byteCount <= array.count, metal_write(try buffers.find(array.id), array.byteOffset, bytes) else { throw .badHandle }
    }
    public func read(_ array: GPUArray<UInt8>, into bytes: inout MutableRawSpan) throws(GPUError) {
        guard bytes.byteCount <= array.count, metal_get(try buffers.find(array.id), array.byteOffset, &bytes) else { throw .badHandle }
    }
    /// Reads or changes values where they are, without a copy. The GPU must not be working with them.
    public func withContents<T: ConvertibleFromBytes & ConvertibleToBytes, Result>(of array: GPUArray<T>, _ body: (inout MutableSpan<T>) -> Result) throws(GPUError) -> Result {
        let buffer = try buffers.find(array.id)
        guard array.byteOffset + array.byteCount <= buffer.length else { throw .badHandle }
        // The buffer stays until the end, even if `body` releases it.
        return withExtendedLifetime(buffer) {
            let owner: InlineArray<1, UInt8> = [0]
            var bytes = metal_contents(owner.span.bytes, buffer, array.byteOffset, array.byteCount), span = MutableSpan<T>(mutating: &bytes)
            return body(&span)
        }
    }
    public func temporary(_ bytes: RawSpan) throws(GPUError) -> GPUPointer<UInt8> {
        let size = (bytes.byteCount + 15) & ~15
        if !temporaries.fits(size) { let old = temporaries.reuse(size, progress.done), chunk = if let old { old } else { try allocate(max(size, 1 << 18)) }; temporaries.add(chunk) }
        return temporaries.take(bytes, size, submitted + 1)
    }
    public func release<T>(_ array: GPUArray<T>) { if let b = buffers.remove(array.id) { drop(b) } }

    // MARK: - Textures

    public func makeTexture(_ descriptor: GPUTextureDescriptor) throws(GPUError) -> GPUTexture {
        guard let made = device.makeTexture(descriptor: describe(descriptor)) else { throw .outOfMemory }
        return add(made, descriptor.format)
    }
    private func describe(_ t: GPUTextureDescriptor) -> MTLTextureDescriptor {
        let d = MTLTextureDescriptor()
        d.pixelFormat = t.format.metal; d.width = max(t.width, 1); d.height = max(t.height, 1)
        d.mipmapLevelCount = min(max(t.levels, 1), t.allLevels); d.sampleCount = max(t.sampleCount, 1)
        switch t.shape {
        case .flat: d.textureType = t.sampleCount > 1 ? .type2DMultisample : .type2D
        case .layers(let n): d.textureType = t.sampleCount > 1 ? .type2DMultisampleArray : .type2DArray; d.arrayLength = max(n, 1)
        case .cube: d.textureType = .typeCube
        case .volume(let depth): d.textureType = .type3D; d.depth = max(depth, 1)
        }
        let isPassOnly = t.storage == .passOnly
        d.usage = isPassOnly ? .renderTarget : t.isWritable ? [.renderTarget, .shaderRead, .shaderWrite] : [.renderTarget, .shaderRead]
        switch t.storage ?? (t.format.isDepth || t.sampleCount > 1 ? .gpuOnly : .shared) {
        case .shared: d.storageMode = .shared
        case .gpuOnly: d.storageMode = .private
        case .passOnly: d.storageMode = .memoryless
        }
        d.hazardTrackingMode = hasBarriers ? .untracked : .tracked
        return d
    }
    private func add(_ texture: any MTLTexture, _ format: GPUPixelFormat) -> GPUTexture {
        keep(texture)
        return GPUTexture(id: textures.insert((texture, format)), address: hasAddresses ? metal_address(texture) : 0)
    }
    /// Lets shaders and draws use a texture that somebody else has made, such as that of a window. Release it when that frame is submitted.
    public func adopt(_ texture: any MTLTexture) throws(GPUError) -> GPUTexture {
        guard let format = GPUPixelFormat(texture.pixelFormat) else { throw .badHandle }
        return add(texture, format)
    }
    #if canImport(IOSurface) && !targetEnvironment(simulator)
    /// A texture whose pixels are those of a surface, which other programs and the system can see as well. Nothing is copied.
    public func makeTexture(sharing surface: IOSurface, plane: Int = 0, format: GPUPixelFormat, isWritable: Bool = false) throws(GPUError) -> GPUTexture {
        let isPlanar = surface.planeCount > 0
        guard plane >= 0, plane < max(surface.planeCount, 1) else { throw .badHandle }
        let d = describe(GPUTextureDescriptor(width: isPlanar ? surface.widthOfPlane(at: plane) : surface.width, height: isPlanar ? surface.heightOfPlane(at: plane) : surface.height, format: format, isWritable: isWritable))
        guard let made = device.makeTexture(descriptor: d, iosurface: surface, plane: plane) else { throw .badHandle }
        return add(made, format)
    }
    #endif

    public func write(_ pixels: RawSpan, bytesPerRow: Int, to texture: GPUTexture, x: Int, y: Int, width: Int, height: Int) throws(GPUError) {
        let (to, format) = try textures.find(texture.id)
        guard to.storageMode == .shared, metal_replace(to, x, y, width, height, format.bytesPerPixel, bytesPerRow, pixels) else { throw .badHandle }
    }
    public func pixels(of texture: GPUTexture) throws(GPUError) -> [UInt8] {
        let (from, format) = try textures.find(texture.id)
        guard from.storageMode == .shared, from.textureType == .type2D else { throw .badHandle }
        var out = [UInt8](repeating: 0, count: from.width * from.height * format.bytesPerPixel)
        do {
            var span = out.mutableSpan, bytes = span.mutableBytes
            guard metal_read(from, format.bytesPerPixel, &bytes) else { throw GPUError.failed }
        }
        return out
    }
    public func release(_ texture: GPUTexture) { if let t = textures.remove(texture.id) { drop(t.texture) } }

    public func makeSampler(_ s: GPUSamplerDescriptor) throws(GPUError) -> GPUSampler {
        guard hasAddresses else { throw .badShader("Shaders can't find samplers in a simulator. Declare them as constexpr there.") }
        if let known = samplers[s] { return GPUSampler(address: metal_sampler_address(known)) }
        let d = MTLSamplerDescriptor()
        d.minFilter = s.filter == .linear ? .linear : .nearest; d.magFilter = d.minFilter; d.mipFilter = s.levels == .linear ? .linear : .nearest
        let edge: MTLSamplerAddressMode = switch s.edge { case .clamp: .clampToEdge; case .repeat: .repeat; case .mirror: .mirrorRepeat; case .transparent: .clampToZero }
        d.sAddressMode = edge; d.tAddressMode = edge; d.rAddressMode = edge
        d.maxAnisotropy = min(max(s.anisotropy, 1), 16)
        if let c = s.compare { d.compareFunction = c.metal }
        d.supportArgumentBuffers = true
        guard let made = device.makeSamplerState(descriptor: d) else { throw .outOfMemory }
        samplers[s] = made
        return GPUSampler(address: metal_sampler_address(made))
    }
    /// How a draw looks at depth and stencil. There are few, so each is made once.
    func depthState(_ depth: GPUDepth, _ stencil: GPUStencil?) throws(GPUError) -> any MTLDepthStencilState {
        // The number to compare with isn't a part of it.
        var state = DepthState(depth: depth, stencil: stencil)
        state.stencil?.reference = 0
        if let known = depthStates[state] { return known }
        let d = MTLDepthStencilDescriptor()
        d.depthCompareFunction = depth.compare.metal; d.isDepthWriteEnabled = depth.writes
        if let stencil {
            let s = MTLStencilDescriptor()
            s.stencilCompareFunction = stencil.compare.metal; s.readMask = UInt32(stencil.mask); s.writeMask = UInt32(stencil.mask)
            s.depthStencilPassOperation = stencil.pass.metal; s.stencilFailureOperation = stencil.fail.metal; s.depthFailureOperation = stencil.depthFail.metal
            d.frontFaceStencil = s; d.backFaceStencil = s
        }
        guard let made = device.makeDepthStencilState(descriptor: d) else { throw .outOfMemory }
        depthStates[state] = made
        return made
    }

    // MARK: - Shaders

    private func library(_ source: String) throws(GPUError) -> any MTLLibrary {
        if let known = libraries[source] { return known }
        do { let l = try device.makeLibrary(source: source, options: nil); libraries[source] = l; return l } catch { throw .badShader(error.localizedDescription) }
    }
    /// Uses shaders that were compiled when the program was built, for everything whose `source` is this text. It may be any name.
    public func adopt(_ library: any MTLLibrary, as source: String) { libraries[source] = library }
    private func function(_ name: String, in library: any MTLLibrary, _ constants: [GPUConstant]) throws(GPUError) -> any MTLFunction {
        guard library.functionNames.contains(name) else { throw .badShader("There is no function \(name). There are: \(library.functionNames.joined(separator: ", ")).") }
        let values = MTLFunctionConstantValues()
        for (i, c) in constants.enumerated() {
            switch c {
            case .bool(let v): metal_set_constant(values, v ? 1 : 0, .bool, i)
            case .int(let v): metal_set_constant(values, UInt32(bitPattern: v), .int, i)
            case .uint(let v): metal_set_constant(values, v, .uint, i)
            case .float(let v): metal_set_constant(values, v.bitPattern, .float, i)
            }
        }
        do { return try library.makeFunction(name: name, constantValues: values) } catch { throw .badShader(error.localizedDescription) }
    }
    /// What a function has declared. Simulators don't know, so arguments aren't checked there.
    private static func bindings(of name: String, in library: any MTLLibrary) -> [any MTLBinding] {
        #if targetEnvironment(simulator)
        []
        #else
        library.reflection(functionName: name)?.bindings ?? []
        #endif
    }
    public func makePipeline(_ p: GPUPipelineDescriptor) throws(GPUError) -> GPUPipeline {
        let library = try library(p.source), names = (p.mesh.map { [$0.object, $0.mesh] } ?? [p.vertex]) + [p.fragment]
        let wants = Wants(names.compactMap { $0 }.flatMap { Self.bindings(of: $0, in: library) })
        let state: any MTLRenderPipelineState
        if let mesh = p.mesh {
            let d = MTLMeshRenderPipelineDescriptor()
            if let object = mesh.object { d.objectFunction = try function(object, in: library, p.constants); d.maxTotalThreadsPerObjectThreadgroup = max(mesh.objectThreads, 1) }
            d.meshFunction = try function(mesh.mesh, in: library, p.constants)
            if let fragment = p.fragment { d.fragmentFunction = try function(fragment, in: library, p.constants) }
            d.maxTotalThreadsPerMeshThreadgroup = max(mesh.meshThreads, 1)
            describe(d.colorAttachments, p)
            if let depth = p.depth { d.depthAttachmentPixelFormat = depth.metal; if depth == .depth32FloatStencil8 { d.stencilAttachmentPixelFormat = depth.metal } }
            d.rasterSampleCount = max(p.sampleCount, 1)
            do { state = try device.makeRenderPipelineState(descriptor: d, options: []).0 } catch { throw .badShader(error.localizedDescription) }
        } else {
            let d = MTLRenderPipelineDescriptor()
            d.vertexFunction = try function(p.vertex, in: library, p.constants)
            if let fragment = p.fragment { d.fragmentFunction = try function(fragment, in: library, p.constants) }
            describe(d.colorAttachments, p)
            if let depth = p.depth { d.depthAttachmentPixelFormat = depth.metal; if depth == .depth32FloatStencil8 { d.stencilAttachmentPixelFormat = depth.metal } }
            d.rasterSampleCount = max(p.sampleCount, 1)
            do { state = try device.makeRenderPipelineState(descriptor: d) } catch { throw .badShader(error.localizedDescription) }
        }
        return GPUPipeline(id: pipelines.insert(Pipeline(state, wants, p)))
    }
    private func describe(_ all: MTLRenderPipelineColorAttachmentDescriptorArray, _ p: GPUPipelineDescriptor) {
        for (i, format) in p.targets.enumerated() {
            guard let c = all[i] else { continue }
            c.pixelFormat = format.metal
            if p.blending == .replace || format == .r32UInt { continue }
            c.isBlendingEnabled = true
            let (from, to): (MTLBlendFactor, MTLBlendFactor) = switch p.blending { case .add: (.one, .one); case .multiply: (.destinationColor, .zero); default: (.one, .oneMinusSourceAlpha) }
            c.sourceRGBBlendFactor = from; c.sourceAlphaBlendFactor = p.blending == .multiply ? .destinationAlpha : from
            c.destinationRGBBlendFactor = to; c.destinationAlphaBlendFactor = to
        }
    }
    public func makeKernel(source: String, function name: String, constants: [GPUConstant]) throws(GPUError) -> GPUKernel {
        let library = try library(source), f = try function(name, in: library, constants), wants = Wants(Self.bindings(of: name, in: library))
        do { return GPUKernel(id: kernels.insert(Kernel(try device.makeComputePipelineState(function: f), wants))) } catch { throw .badShader(error.localizedDescription) }
    }

    // MARK: - Work

    @discardableResult
    public func submit(_ record: (inout MetalCommands) throws(GPUError) -> Void) throws(GPUError) -> GPUTicket {
        clean()
        guard let buffer = queue.makeCommandBufferWithUnretainedReferences() else { throw .failed }
        var commands = MetalCommands(device: self, buffer: buffer)
        // An encoder that isn't ended must not go away.
        isRecording = true
        defer { isRecording = false }
        do { try record(&commands); commands.end() } catch { commands.end(); throw error }
        if isNew { resident?.commit(); isNew = false }
        submitted += 1
        let ticket = submitted, progress = progress
        buffer.addCompletedHandler { b in progress.arrive(at: ticket, b.status == .completed, b.gpuEndTime - b.gpuStartTime) }
        buffer.commit()
        pending.append((ticket, buffer))
        temporaries.submit()
        return GPUTicket(value: ticket)
    }
    public func wait(for ticket: GPUTicket) throws(GPUError) {
        // It returns when its handler has run.
        pending.last { $0.ticket <= ticket.value }?.commands.waitUntilCompleted()
        if progress.hasFailed(ticket.value) { throw .failed }
        clean()
    }
    public func waitUntilIdle() { pending.last?.commands.waitUntilCompleted(); clean() }
    public func finish(_ ticket: GPUTicket) async throws(GPUError) {
        await progress.wait(until: min(ticket.value, submitted))
        if progress.hasFailed(ticket.value) { throw .failed }
        clean()
    }
    /// Lets Metal know of everything that shaders may look at, where it has to be told anew each time.
    func show(_ to: any MTLComputeCommandEncoder) { if resident == nil { for b in buffers.all { to.useResource(b, usage: [.read, .write]) }; for b in temporaries.all { to.useResource(b, usage: .read) } } }
    func show(_ to: any MTLRenderCommandEncoder) {
        if resident == nil { for b in buffers.all { to.useResource(b, usage: .read, stages: [.vertex, .fragment]) }; for b in temporaries.all { to.useResource(b, usage: .read, stages: [.vertex, .fragment]) } }
    }
}

extension GPUPixelFormat {
    private static let all: [(GPUPixelFormat, MTLPixelFormat)] = [
        (.rgba8, .rgba8Unorm), (.bgra8, .bgra8Unorm), (.r8, .r8Unorm), (.r16, .r16Unorm), (.rg8, .rg8Unorm), (.r32Float, .r32Float), (.rgba16Float, .rgba16Float),
        (.rgba8sRGB, .rgba8Unorm_srgb), (.bgra8sRGB, .bgra8Unorm_srgb), (.rgb10a2, .rgb10a2Unorm), (.r16Float, .r16Float), (.rg16Float, .rg16Float), (.rgba32Float, .rgba32Float),
        (.r32UInt, .r32Uint), (.depth32Float, .depth32Float), (.depth32FloatStencil8, .depth32Float_stencil8),
    ]
    var metal: MTLPixelFormat { Self.all.first { $0.0 == self }?.1 ?? .invalid }
    init?(_ f: MTLPixelFormat) { guard let known = Self.all.first(where: { $0.1 == f }) else { return nil }; self = known.0 }
}
extension GPUCompare {
    var metal: MTLCompareFunction {
        switch self { case .never: .never; case .less: .less; case .equal: .equal; case .lessOrEqual: .lessEqual; case .greater: .greater; case .notEqual: .notEqual; case .greaterOrEqual: .greaterEqual; case .always: .always }
    }
}
extension GPUStencil.Change {
    var metal: MTLStencilOperation {
        switch self {
        case .keep: .keep; case .zero: .zero; case .replace: .replace; case .invert: .invert
        case .increment: .incrementClamp; case .decrement: .decrementClamp; case .incrementWrapping: .incrementWrap; case .decrementWrapping: .decrementWrap
        }
    }
}
#endif
