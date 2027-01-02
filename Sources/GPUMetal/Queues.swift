// GPUMetal/Queues.swift
// How work gets to the GPU. Metal has two ways: Metal 4, which costs less, and the one from before, for simulators and for devices that don't have Metal 4.
// Everything in which they differ is here.

#if canImport(Metal)
import CMetalBytes
import GPU
import Metal
import Sync

/// One submission while it is taken down.
protocol Sheet: AnyObject {
    /// The encoder for a job with this kernel, whose arguments are so far into a page. What was taken down before is seen by what comes now, unless jobs are `concurrent`.
    func job(_ kernel: Kernel, _ offset: Int, in page: Place) throws(GPUError) -> any MetalJobs
    /// Whether jobs needn't wait for each other.
    var isConcurrent: Bool { get set }
    func barrier()
    func dispatch(_ jobs: any MetalJobs, as found: Place, group: MTLSize)
    /// Copies wait for everything before them, and everything after them waits for them.
    func copy(_ body: (any MetalCopies) -> Void) throws(GPUError)
    /// Jobs that the GPU has written into a list.
    func run(_ list: any MTLIndirectCommandBuffer, _ part: Range<Int>) throws(GPUError)

    func draws(_ targets: Targets) throws(GPUError) -> any MetalDraws
    /// Gives the next draws their arguments, and where to tell of mistakes.
    func give(_ pipeline: Pipeline, _ offset: Int, in page: Place)
    func draw(_ shape: MTLPrimitiveType, as found: Place)
    func draw(_ shape: MTLPrimitiveType, _ indices: Place, _ type: MTLIndexType, count: Int, instances: Int)
    func draw(_ shape: MTLPrimitiveType, _ indices: Place, _ type: MTLIndexType, length: Int, as found: Place)
    func drawMesh(as found: Place, object: MTLSize, mesh: MTLSize)

    /// Ends what is open.
    func end()
    /// Shows a picture when it is painted, or hands out how to do that.
    func present(_ d: any MTLDrawable)
    func hold(_ d: any MTLDrawable) -> MetalFrame
    /// Textures by their place, where shaders can't find them by their numbers.
    func bind(_ textures: [(any MTLTexture)?])
    /// Hands the work over. `signal` is for other queues that may wait for it.
    func submit(signal: Signal?, _ done: @escaping @Sendable (Bool, Double) -> Void)
}
struct Signal { let event: any MTLEvent, value: UInt64 }

/// One queue, and how far the GPU is with what is in it.
final class Lane {
    let id: GPUQueue, progress = Progress()
    private(set) var submitted: UInt64 = 0
    private let event: any MTLEvent, old: (any MTLCommandQueue)?
    #if !targetEnvironment(simulator)
    private let new: (any MTL4CommandQueue)?
    private var sheets: [(end: UInt64, sheet: NewSheet)] = []
    #endif

    init?(_ id: GPUQueue, _ device: any MTLDevice, isNew: Bool, _ resident: (any MTLResidencySet)?) {
        guard let event = device.makeEvent() else { return nil }
        self.id = id; self.event = event
        #if !targetEnvironment(simulator)
        new = isNew ? device.makeMTL4CommandQueue() : nil
        if let new { if let resident { new.addResidencySet(resident) }; old = nil; return }
        #endif
        guard let q = device.makeCommandQueue() else { return nil }
        if let resident { q.addResidencySet(resident) }
        old = q
    }

    func begin(after: [Signal], _ device: MetalDevice) throws(GPUError) -> any Sheet {
        #if !targetEnvironment(simulator)
        if let new {
            let done = progress.done
            guard let sheet = if let i = sheets.firstIndex(where: { $0.end <= done }) { sheets.remove(at: i).sheet } else { NewSheet(new) } else { throw .failed }
            sheet.begin(after: after, log: device.log)
            return sheet
        }
        #endif
        let d = MTLCommandBufferDescriptor()
        d.retainedReferences = false; d.logState = device.log
        guard let buffer = old?.makeCommandBuffer(descriptor: d) else { throw .failed }
        return OldSheet(buffer, device, after: after)
    }
    /// Hands a sheet over, or only ends it.
    func finish(_ sheet: any Sheet, isGood: Bool, signals: Bool) {
        sheet.end()
        if isGood {
            submitted += 1
            let ticket = submitted, progress = progress
            sheet.submit(signal: signals ? Signal(event: event, value: ticket) : nil) { progress.arrive(at: ticket, $0, $1) }
        }
        #if !targetEnvironment(simulator)
        if let sheet = sheet as? NewSheet { if !isGood { sheet.giveUp() }; sheets.append((isGood ? submitted : 0, sheet)) }
        #endif
    }
    /// What others can wait for until all that is submitted is done. From the second queue on, every submission says so by itself.
    func signal() {
        #if !targetEnvironment(simulator)
        if let new { return new.signalEvent(event, value: submitted) }
        #endif
        guard let b = old?.makeCommandBuffer() else { return }
        b.encodeSignalEvent(event, value: submitted); b.commit()
    }
    func signal(at value: UInt64) -> Signal { Signal(event: event, value: value) }
}

/// What a pass draws into, for either way.
struct Targets {
    let colors: [(texture: any MTLTexture, resolve: (any MTLTexture)?, clear: SIMD4<Float>?)], depth: (texture: any MTLTexture, hasStencil: Bool)?, clearDepth: Float?, clearStencil: UInt8?, tile: GPUTile?, rates: (any MTLRasterizationRateMap)?

    /// Writes it down for a pass, whichever kind of description that is.
    func describe(_ all: MTLRenderPassColorAttachmentDescriptorArray, _ depth: MTLRenderPassDepthAttachmentDescriptor?, _ stencil: MTLRenderPassStencilAttachmentDescriptor?) {
        for (i, c) in colors.enumerated() {
            guard let a = all[i] else { continue }
            a.texture = c.texture
            if let r = c.resolve { a.resolveTexture = r; a.storeAction = .multisampleResolve } else { a.storeAction = c.texture.storageMode == .memoryless ? .dontCare : .store }
            a.loadAction = c.clear == nil ? .load : .clear
            if let c = c.clear { a.clearColor = MTLClearColor(red: Double(c.x), green: Double(c.y), blue: Double(c.z), alpha: Double(c.w)) }
        }
        guard let d = self.depth, let depth, let stencil else { return }
        let store: MTLStoreAction = d.texture.storageMode == .memoryless ? .dontCare : .store
        depth.texture = d.texture; depth.storeAction = store; depth.loadAction = clearDepth == nil ? .load : .clear; depth.clearDepth = Double(clearDepth ?? 1)
        if d.hasStencil { stencil.texture = d.texture; stencil.storeAction = store; stencil.loadAction = clearStencil == nil ? .load : .clear; stencil.clearStencil = UInt32(clearStencil ?? 0) }
    }
}

/// A painted picture that waits to be shown, for instance together with what the system changes about a window. See ``MetalCommands/hold(_:)``.
public struct MetalFrame {
    let drawable: any MTLDrawable, commands: (any MTLCommandBuffer)?
    /// Shows it. Its work has to be submitted before.
    public func present() { commands?.waitUntilScheduled(); drawable.present() }
}

extension GPUTile {
    /// Gives each room its place in the memory of a tile, where all shaders find it.
    func layOut(for e: any MetalDraws) { var end = 0; for (i, n) in rooms.enumerated() where n > 0 { e.setThreadgroupMemoryLength(n, offset: end, index: i); end += n } }
}
extension MTLStages {
    static var everything: MTLStages { [.dispatch, .blit, .accelerationStructure, .vertex, .object, .mesh, .fragment, .tile] }
    static var drawing: MTLStages { [.vertex, .object, .mesh, .fragment, .tile] }
    static var painting: MTLStages { [.fragment, .tile] }
    static var working: MTLStages { [.dispatch, .blit, .accelerationStructure] }
}

// MARK: - Metal 4

#if !targetEnvironment(simulator)
/// Commands that are taken down in memory of our own, which is used again. Where arguments are is one number, and nobody counts who uses what.
final class NewSheet: Sheet {
    private let queue: any MTL4CommandQueue, buffer: any MTL4CommandBuffer, allocator: any MTL4CommandAllocator, table: any MTL4ArgumentTable
    private var encoder: (any MTL4ComputeCommandEncoder)?, opened: (any MetalJobs)?, drawing: (any MTL4RenderCommandEncoder)?, drawables: [(any MTLDrawable, isHeld: Bool)] = []
    /// Whether anything was done since somebody waited, and whether what comes next has to wait even so.
    private var hasWork = false, mustWait = false, after: [Signal] = []
    private var kernel: Kernel?
    var isConcurrent = false { didSet { mustWait = true } }

    init?(_ queue: any MTL4CommandQueue) {
        let d = MTL4ArgumentTableDescriptor()
        d.maxBufferBindCount = 3
        guard let b = queue.device.makeCommandBuffer(), let a = queue.device.makeCommandAllocator(), let t = try? queue.device.makeArgumentTable(descriptor: d) else { return nil }
        self.queue = queue; buffer = b; allocator = a; table = t
    }
    /// The GPU must be done with what was in it before.
    func begin(after: [Signal], log: (any MTLLogState)?) {
        self.after = after; allocator.reset(); drawables = []
        if let log { let o = MTL4CommandBufferOptions(); o.logState = log; buffer.beginCommandBuffer(allocator: allocator, options: o) } else { buffer.beginCommandBuffer(allocator: allocator) }
       ; isConcurrent = false; hasWork = false; mustWait = false
    }

    private func open() throws(GPUError) -> any MTL4ComputeCommandEncoder {
        if let encoder { return encoder }
        guard let e = buffer.makeComputeCommandEncoder() else { throw .failed }
        e.barrier(afterQueueStages: .everything, beforeStages: .working, visibilityOptions: .device)
        e.setArgumentTable(table)
        encoder = e; hasWork = false; mustWait = false
        return e
    }
    func job(_ k: Kernel, _ offset: Int, in page: Place) throws(GPUError) -> any MetalJobs {
        if hasWork, !isConcurrent || mustWait { barrier() }
        hasWork = true
        table.setAddress(page.address + UInt64(offset), index: 0)
        if kernel === k, let opened { return opened }
        let e = metal4_jobs(try open())
        e.setComputePipelineState(k.state)
        for o in k.program.others { table.setAddress(o.place.address, index: o.number) }
        opened = e; kernel = k; hasWork = true
        return e
    }
    func barrier() { encoder?.barrier(afterEncoderStages: .working, beforeEncoderStages: .working, visibilityOptions: .device); hasWork = false; mustWait = false }
    func dispatch(_ jobs: any MetalJobs, as found: Place, group: MTLSize) { encoder?.dispatchThreadgroups(indirectBuffer: found.address, threadsPerThreadgroup: group) }
    func copy(_ body: (any MetalCopies) -> Void) throws(GPUError) {
        let e = try open()
        if hasWork { barrier() }
        body(metal4_copies(e))
        hasWork = true; mustWait = true
    }

    func run(_ list: any MTLIndirectCommandBuffer, _ part: Range<Int>) throws(GPUError) {
        if hasWork, !isConcurrent || mustWait { barrier() }
        metal4_jobs(try open()).executeCommands(in: list, NSRange(part))
        // The list has set its own kernels.
        hasWork = true; kernel = nil; opened = nil
    }
    /// Builds what rays can hit. Several that are built at the same time don't wait for each other.
    func rays(_ body: (any MTL4ComputeCommandEncoder) -> Void) throws(GPUError) {
        if hasWork, !isConcurrent || mustWait { barrier() }
        body(try open())
        hasWork = true
    }

    func draws(_ targets: Targets) throws(GPUError) -> any MetalDraws {
        end()
        let d = MTL4RenderPassDescriptor()
        targets.describe(d.colorAttachments, d.depthAttachment, d.stencilAttachment)
        if let r = targets.rates { d.rasterizationRateMap = r }
        if let t = targets.tile { d.tileWidth = t.width; d.tileHeight = t.height; d.imageblockSampleLength = t.bytesPerPixel; d.threadgroupMemoryLength = t.rooms.reduce(0, +) }
        guard let e = buffer.makeRenderCommandEncoder(descriptor: d) else { throw .failed }
        // Pixels wait for the pixels before them, but corners don't, so that two passes can overlap.
        e.barrier(afterQueueStages: .working, beforeStages: .drawing, visibilityOptions: .device)
        e.barrier(afterQueueStages: .painting, beforeStages: .painting, visibilityOptions: .device)
        e.setArgumentTable(table, stages: [.vertex, .object, .mesh, .fragment, .tile])
        drawing = e
        targets.tile?.layOut(for: metal4_draws(e))
        return metal4_draws(e)
    }
    func give(_ p: Pipeline, _ offset: Int, in page: Place) { table.setAddress(page.address + UInt64(offset), index: 0); for o in p.program.others { table.setAddress(o.place.address, index: o.number) } }
    func draw(_ shape: MTLPrimitiveType, as found: Place) { drawing?.drawPrimitives(primitiveType: shape, indirectBuffer: found.address) }
    func draw(_ shape: MTLPrimitiveType, _ indices: Place, _ type: MTLIndexType, count: Int, instances: Int) {
        drawing?.drawIndexedPrimitives(primitiveType: shape, indexCount: count, indexType: type, indexBuffer: indices.address, indexBufferLength: count * (type == .uint16 ? 2 : 4), instanceCount: instances)
    }
    func draw(_ shape: MTLPrimitiveType, _ indices: Place, _ type: MTLIndexType, length: Int, as found: Place) {
        drawing?.drawIndexedPrimitives(primitiveType: shape, indexType: type, indexBuffer: indices.address, indexBufferLength: length, indirectBuffer: found.address)
    }
    func drawMesh(as found: Place, object: MTLSize, mesh: MTLSize) { drawing?.drawMeshThreadgroups(indirectBuffer: found.address, threadsPerObjectThreadgroup: object, threadsPerMeshThreadgroup: mesh) }

    func end() { encoder?.endEncoding(); encoder = nil; opened = nil; kernel = nil; drawing?.endEncoding(); drawing = nil }
    /// Forgets everything that was taken down.
    func giveUp() { buffer.endCommandBuffer(); drawables = [] }
    func bind(_ textures: [(any MTLTexture)?]) {}
    func present(_ d: any MTLDrawable) { drawables.append((d, false)) }
    func hold(_ d: any MTLDrawable) -> MetalFrame { drawables.append((d, true)); return MetalFrame(drawable: d, commands: nil) }
    func submit(signal: Signal?, _ done: @escaping @Sendable (Bool, Double) -> Void) {
        buffer.endCommandBuffer()
        for a in after { queue.waitForEvent(a.event, value: a.value) }
        for d in drawables { queue.waitForDrawable(d.0) }
        metal4_commit(queue, buffer, done)
        if let signal { queue.signalEvent(signal.event, value: signal.value) }
        for d in drawables { queue.signalDrawable(d.0); if !d.isHeld { d.0.present() } }
        drawables = []
    }
}
#endif

// MARK: - Metal before 4

/// Commands in a buffer of Metal's.
final class OldSheet: Sheet {
    private let buffer: any MTLCommandBuffer
    private unowned let device: MetalDevice
    private var encoder: (any MTLComputeCommandEncoder)?, drawing: (any MTLRenderCommandEncoder)?, last: (any MTLBuffer)?
    /// How many arrays there were when the encoder was told of them.
    private var shown = 0
    private var kernel: Kernel?
    /// Another encoder waits for all of the one before.
    var isConcurrent = false { willSet { end() } }

    init(_ buffer: any MTLCommandBuffer, _ device: MetalDevice, after: [Signal]) {
        self.buffer = buffer; self.device = device
        for a in after { buffer.encodeWaitForEvent(a.event, value: a.value) }
    }

    func job(_ k: Kernel, _ offset: Int, in page: Place) throws(GPUError) -> any MetalJobs {
        let e = try open()
        if kernel !== k {
            e.setComputePipelineState(k.state)
            for o in k.program.others { e.setBuffer(o.place.buffer, offset: o.place.offset, index: o.number) }
            kernel = k
        }
        if last === page.buffer { e.setBufferOffset(page.offset + offset, index: 0) } else { e.setBuffer(page.buffer, offset: page.offset + offset, index: 0); last = page.buffer }
        return metal_jobs(e)
    }
    private func open() throws(GPUError) -> any MTLComputeCommandEncoder {
        if let encoder {
            if !device.isResident, shown != device.made { show(encoder) }
            return encoder
        }
        guard let e = buffer.makeComputeCommandEncoder(dispatchType: isConcurrent ? .concurrent : .serial) else { throw .failed }
        if device.isResident { e.barrier(afterQueueStages: .everything, beforeStages: .dispatch) } else { show(e) }
        encoder = e
        return e
    }
    func barrier() { encoder?.memoryBarrier(scope: [.buffers, .textures]) }
    func dispatch(_ jobs: any MetalJobs, as found: Place, group: MTLSize) { encoder?.dispatchThreadgroups(indirectBuffer: found.buffer, indirectBufferOffset: found.offset, threadsPerThreadgroup: group) }
    func copy(_ body: (any MetalCopies) -> Void) throws(GPUError) {
        end()
        guard let e = buffer.makeBlitCommandEncoder() else { throw .failed }
        if device.isResident { e.barrier(afterQueueStages: .everything, beforeStages: .blit) }
        body(metal_copies(e))
        e.endEncoding()
    }

    func run(_ list: any MTLIndirectCommandBuffer, _ part: Range<Int>) throws(GPUError) { metal_jobs(try open()).executeCommands(in: list, NSRange(part)); kernel = nil; last = nil }

    func draws(_ targets: Targets) throws(GPUError) -> any MetalDraws {
        end()
        let d = MTLRenderPassDescriptor()
        targets.describe(d.colorAttachments, d.depthAttachment, d.stencilAttachment)
        if let r = targets.rates { d.rasterizationRateMap = r }
        #if !targetEnvironment(simulator)
        if let t = targets.tile { d.tileWidth = t.width; d.tileHeight = t.height; d.imageblockSampleLength = t.bytesPerPixel; d.threadgroupMemoryLength = t.rooms.reduce(0, +) }
        #endif
        guard let e = buffer.makeRenderCommandEncoder(descriptor: d) else { throw .failed }
        if device.isResident {
            e.barrier(afterQueueStages: .working, beforeStages: .drawing)
            e.barrier(afterQueueStages: .painting, beforeStages: .painting)
        } else { for b in device.buffers.all { e.useResource(b.buffer, usage: .read, stages: [.vertex, .fragment]) } }
        drawing = e
        targets.tile?.layOut(for: metal_draws(e))
        return metal_draws(e)
    }
    func give(_ pipeline: Pipeline, _ offset: Int, in page: Place) {
        guard let e = drawing else { return }
        func set(_ b: any MTLBuffer, _ offset: Int, _ i: Int) {
            #if !targetEnvironment(simulator)
            if pipeline.isForTiles { return e.setTileBuffer(b, offset: offset, index: i) }
            #endif
            if pipeline.mesh != nil { e.setObjectBuffer(b, offset: offset, index: i); e.setMeshBuffer(b, offset: offset, index: i) } else { e.setVertexBuffer(b, offset: offset, index: i) }
            e.setFragmentBuffer(b, offset: offset, index: i)
        }
        set(page.buffer, page.offset + offset, 0)
        for o in pipeline.program.others { set(o.place.buffer, o.place.offset, o.number) }
    }
    func draw(_ shape: MTLPrimitiveType, as found: Place) { drawing?.drawPrimitives(type: shape, indirectBuffer: found.buffer, indirectBufferOffset: found.offset) }
    func draw(_ shape: MTLPrimitiveType, _ indices: Place, _ type: MTLIndexType, count: Int, instances: Int) {
        drawing?.drawIndexedPrimitives(type: shape, indexCount: count, indexType: type, indexBuffer: indices.buffer, indexBufferOffset: indices.offset, instanceCount: instances)
    }
    func draw(_ shape: MTLPrimitiveType, _ indices: Place, _ type: MTLIndexType, length: Int, as found: Place) {
        drawing?.drawIndexedPrimitives(type: shape, indexType: type, indexBuffer: indices.buffer, indexBufferOffset: indices.offset, indirectBuffer: found.buffer, indirectBufferOffset: found.offset)
    }
    func drawMesh(as found: Place, object: MTLSize, mesh: MTLSize) {
        drawing?.drawMeshThreadgroups(indirectBuffer: found.buffer, indirectBufferOffset: found.offset, threadsPerObjectThreadgroup: object, threadsPerMeshThreadgroup: mesh)
    }

    func end() { encoder?.endEncoding(); encoder = nil; kernel = nil; last = nil; drawing?.endEncoding(); drawing = nil }
    func present(_ d: any MTLDrawable) { buffer.present(d) }
    func hold(_ d: any MTLDrawable) -> MetalFrame { MetalFrame(drawable: d, commands: buffer) }
    func submit(signal: Signal?, _ done: @escaping @Sendable (Bool, Double) -> Void) {
        if let signal { buffer.encodeSignalEvent(signal.event, value: signal.value) }
        buffer.addCompletedHandler { b in done(b.status == .completed, b.gpuEndTime - b.gpuStartTime) }
        buffer.commit()
    }

    // Simulators want to be told anew what shaders may look at, and shaders can't find textures there: each has its number among the arguments.
    private func show(_ e: any MTLComputeCommandEncoder) { for b in device.buffers.all { e.useResource(b.buffer, usage: [.read, .write]) }; shown = device.made }
    func bind(_ textures: [(any MTLTexture)?]) {
        for (i, t) in textures.enumerated() { encoder?.setTexture(t, index: i); drawing?.setVertexTexture(t, index: i); drawing?.setFragmentTexture(t, index: i) }
    }
}
#endif
