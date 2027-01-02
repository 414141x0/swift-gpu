// GPUMetal/MetalDevice.swift
// The GPU of an Apple device.

#if canImport(Metal)
import AIR
import CMetalBytes
public import GPU
public import GPULists
#if canImport(IOSurface)
public import IOSurface
#endif
public import Metal
public import ShaderCommands
import ShaderIR
public import Shaders
import Sync

/// The GPU of an Apple device.
///
/// Shaders are written in Swift, see `Shaders`. They are made into what Metal takes right here, without a compiler in between, which takes a fraction of a millisecond.
///
/// All that it has made may be read and written by every shader, so nobody has to list what a draw needs. Where there is Metal 4, work goes that way.
public final class MetalDevice: GPUDevice {
    public let device: any MTLDevice
    private var lanes: [Lane] = []
    /// Whether it uses Metal 4.
    public let isMetal4: Bool
    public let abilities: GPUAbilities
    /// Everything that shaders may look at. `nil` in simulators: there, Metal wants to be told anew each time, and keeps the order by itself.
    private let resident: (any MTLResidencySet)?
    private var isNew = false
    /// Temporary memory is among the arrays, but nobody can give it back.
    var buffers = Table<(buffer: any MTLBuffer, isTemporary: Bool)>(), textures = Table<(texture: any MTLTexture, format: GPUPixelFormat)>()
    var pipelines = Table<Pipeline>(), kernels = Table<Kernel>(), tileKernels = Table<Pipeline>()
    var lists = Table<any MTLIndirectCommandBuffer>(), functionTables = Table<any MTLVisibleFunctionTable>(), rayTargets = Table<RayTargetInMemory>(), rateMaps = Table<any MTLRasterizationRateMap>()
    /// Whether shaders find textures by their numbers. They don't in simulators.
    let hasAddresses: Bool

    /// Whether passes have to be told what to wait for, and nothing else.
    var isResident: Bool { resident != nil }

    /// What was released while the GPU may have worked with it.
    private var released: [(end: Moment, object: any MTLAllocation, isOurs: Bool)] = []
    /// The buffers whose memory belongs to somebody else. They are never used for anything else.
    private var adopted: Set<UInt32> = []
    /// Arrays that nobody has any more, for the next that need as much. It saves telling Metal of them each time. The oldest come first.
    private var spare: [any MTLBuffer] = [], spareSize = 0
    private static let mostSpare = 64 << 20
    /// How many arrays were made so far, with those that were made before.
    private(set) var made = 0
    /// The queue that work is being taken down for.
    private var recording: GPUQueue?
    /// Where arrays are that have nothing in them, for shaders that look there even so: first for reading, which is zero, then for writing.
    private let nothing: any MTLBuffer
    private static let largestStride = 4096
    /// Whether shaders tell of an index that there isn't, so that whoever waits for them gets an error. Without that they take the last value there is, and say nothing.
    public let reportsMistakes: Bool
    /// Where the notes of shaders go.
    let log: (any MTLLogState)?
    /// Who wants to know what was compiled.
    private let compiled: (([Shader], Double) -> Void)?
    private var samplers: [GPUSamplerDescriptor: any MTLSamplerState] = [:]
    private var depthStates: [DepthState: any MTLDepthStencilState] = [:]
    /// The kernels of shaders that were written down where they were needed, by the key of their program.
    private var written: (all: [UInt64: [(shader: Shader, kernel: GPUKernel, turn: Int)]], count: Int, turn: Int) = ([:], 0, 0)
    private static let mostWritten = 2048
    private struct DepthState: Hashable { var depth: GPUDepth, stencil: GPUStencil? }
    private var temporaries = Temporaries()
    /// Large rooms of what is being taken down, for what is between two of its jobs.
    private var scratch: [GPUArray<UInt8>] = []

    /// - Parameters:
    ///   - device: The one the system prefers, unless told otherwise.
    ///   - metal4: Whether to use Metal 4 where there is. Without it, work costs more to take down, and the results are the same.
    ///   - reportsMistakes: Whether shaders tell of an index that there isn't: whoever waits for them gets ``GPUError/badIndex(_:)`` then. Without that they take the last value there is.
    ///     It is for finding mistakes, and takes time.
    ///   - prefersSums: Whether it says that it has ``GPUAbilities/fastSums``. Unless told otherwise it does where that is so. Say `true` to test on any GPU what was made for the newer ones, and `false` to see what they gain.
    ///   - notes: Gets each line that a shader writes with `note("…")`, and the name of that shader, some time after it ran. Without it, such lines go nowhere.
    ///   - compiled: Is told of all shaders of a kernel or a pipeline once they are ready, and how many seconds that took. So you see what made a frame late, or what became of them: `Shader`
    ///     has a program, and that has a `text`.
    public init(_ device: (any MTLDevice)? = nil, metal4: Bool = true, reportsMistakes: Bool = false, prefersSums: Bool? = nil, notes: (@Sendable (_ line: String, _ shader: String) -> Void)? = nil, compiled: ((_ shaders: [Shader], _ duration: Double) -> Void)? = nil) throws(GPUError) {
        guard let device = device ?? MTLCreateSystemDefaultDevice(), let nothing = device.makeBuffer(length: 2 * Self.largestStride, options: .storageModeShared) else { throw .unavailable }
        self.device = device; self.nothing = nothing; self.reportsMistakes = reportsMistakes; self.compiled = compiled
        if let notes {
            let d = MTLLogStateDescriptor()
            d.level = .debug; d.bufferSize = 1 << 20
            log = try? device.makeLogState(descriptor: d)
            log?.addLogHandler { _, by, _, line in notes(line, by ?? "") }
        } else { log = nil }
        #if targetEnvironment(simulator)
        resident = nil; hasAddresses = false; isMetal4 = false
        #else
        resident = try? device.makeResidencySet(descriptor: MTLResidencySetDescriptor())
        hasAddresses = true; isMetal4 = metal4 && device.supportsFamily(.metal4)
        #endif
        abilities = Self.abilities(of: device, isMetal4: isMetal4, hasAddresses: hasAddresses, prefersSums: prefersSums)
        resident?.addAllocation(nothing); isNew = true
        _ = try makeQueue()
    }
    public func makeQueue() throws(GPUError) -> GPUQueue {
        let id = GPUQueue(id: UInt8(lanes.count))
        guard lanes.count < Moment.scalarCount, let lane = Lane(id, device, isNew: isMetal4, resident) else { throw .unavailable }
        // So far nobody could wait for the first one.
        if lanes.count == 1 { lanes[0].signal() }
        lanes.append(lane)
        return id
    }
    /// How long the GPU worked on what was submitted to the first queue and done last, in seconds.
    public var lastDuration: Double { duration(of: .first) }
    public func duration(of queue: GPUQueue) -> Double { Int(queue.id) < lanes.count ? lanes[Int(queue.id)].progress.duration : 0 }
    /// How many different shaders were written down where they were needed, and have a kernel now.
    public var writtenCount: Int { written.count }
    /// How many submissions it hasn't finished yet.
    public var behind: Int { lanes.reduce(0) { $0 + Int($1.submitted - $1.progress.done) } }

    /// How far all queues are, and how far they will be when all is done that there is to do.
    private var now: Moment { var m = Moment.zero; for (i, l) in lanes.enumerated() { m[i] = l.progress.done }; return m }
    private var end: Moment { var m = Moment.zero; for (i, l) in lanes.enumerated() { m[i] = l.submitted + (recording?.id == UInt8(i) ? 1 : 0) }; return m }

    // MARK: - Memory

    func keep(_ object: any MTLAllocation) { resident?.addAllocation(object); isNew = true }
    /// Lets go of something once the GPU is done with everything that was submitted.
    func drop(_ object: any MTLAllocation, isOurs: Bool = true) { released.append((end, object, isOurs)); clean() }
    private func clean() {
        if released.isEmpty { return }
        let now = now
        released.removeAll { r in
            if !r.end.isOver(now) { return false }
            if r.isOurs, let b = r.object as? any MTLBuffer, b.length <= Self.mostSpare / 2 { spare.append(b); spareSize += b.length } else { forget(r.object) }
            return true
        }
        while spareSize > Self.mostSpare { let b = spare.removeFirst(); spareSize -= b.length; forget(b) }
    }
    private func forget(_ object: any MTLAllocation) { resident?.removeAllocation(object); isNew = true }
    private static func abilities(of device: any MTLDevice, isMetal4: Bool, hasAddresses: Bool, prefersSums: Bool?) -> GPUAbilities {
        var all: GPUAbilities = [.pictures, .overlap]
        // Older families follow rays too, but can't build scenes from addresses, and know no functions in buffers.
        if isMetal4, device.supportsRaytracing, device.supportsFamily(.apple9) { all.insert(.rays) }
        if device.supportsRasterizationRateMap(layerCount: 1) { all.insert(.rates) }
        if hasAddresses { all.insert(.lists) }
        if device.supports32BitFloatFiltering { all.insert(.smoothFloats) }
        if hasAddresses, device.supportsFamily(.apple9) { all.insert(.foundMeshes) }
        if device.supportsFamily(.apple10) { all.formUnion([.extremes, .corners]) }
        if device.supportsFamily(.apple11) { all.insert(.waiting) }
        // Simulators don't know tensors.
        if hasAddresses, device.supportsFamily(.metal4) {
            all.insert(.sums)
            if prefersSums ?? device.supportsFamily(.apple10) { all.insert(.fastSums) }
        }
        return all
    }
    func allocate(_ byteCount: Int) throws(GPUError) -> any MTLBuffer {
        made += 1
        // Up to an eighth more, so that there are fewer sizes.
        let step = max(16, 1 << (Int.bitWidth - 4 - max(byteCount, 16).leadingZeroBitCount)), size = (max(byteCount, 16) + step - 1) & ~(step - 1)
        if let i = spare.lastIndex(where: { $0.length == size }) { spareSize -= size; return spare.remove(at: i) }
        guard let made = device.makeBuffer(length: size, options: [.storageModeShared, isResident ? .hazardTrackingModeUntracked : .hazardTrackingModeTracked]) else { throw .outOfMemory }
        keep(made)
        return made
    }

    public func makeArray<T>(of type: T.Type, count: Int) throws(GPUError) -> GPUArray<T> {
        let (size, isTooLarge) = count.multipliedReportingOverflow(by: MemoryLayout<T>.stride)
        guard count >= 0, !isTooLarge else { throw .outOfMemory }
        let made = try allocate(size)
        return GPUArray(id: buffers.insert((made, false)), pointer: GPUPointer(rawValue: made.gpuAddress), count: count)
    }
    public func makeArray(mapping path: String) throws(GPUError) -> GPUArray<UInt8> {
        var made: GPUArray<UInt8>?
        _ = metal_map(device, path.utf8Span.span.bytes, !isResident) { buffer, size in made = self.adopt(buffer, 0, size) }
        guard let made else { throw .badArguments("There is no file \(path), or nothing in it.") }
        return made
    }
    private func adopt(_ buffer: any MTLBuffer, _ offset: Int, _ count: Int) -> GPUArray<UInt8> {
        keep(buffer)
        let id = buffers.insert((buffer, false))
        adopted.insert(id)
        return GPUArray(id: id, byteOffset: offset, pointer: GPUPointer(rawValue: buffer.gpuAddress + UInt64(offset)), count: count)
    }
    #if canImport(IOSurface) && !targetEnvironment(simulator)
    /// The memory of a surface as an array, which other programs and the system can see as well. Nothing is copied.
    ///
    ///     let (bytes, row) = try gpu.makeArray(sharing: frame, plane: 0)
    ///     let light = GPUTensor(bytes, shape: [height, width], strides: [row, 1])          // a picture as a tensor
    /// - Returns: The bytes of the plane, and how far a row is from the next.
    public func makeArray(sharing surface: IOSurface, plane: Int = 0) throws(GPUError) -> (array: GPUArray<UInt8>, bytesPerRow: Int) {
        var made: (GPUArray<UInt8>, Int)?
        _ = metal_share(device, surface, plane, !isResident) { buffer, offset, row, size in made = (self.adopt(buffer, offset, size), row) }
        guard let made else { throw .badHandle }
        return made
    }
    #endif
    public func write(_ bytes: RawSpan, to array: GPUArray<UInt8>) throws(GPUError) {
        guard bytes.byteCount <= array.count, metal_write(try buffers.find(array.id).buffer, array.byteOffset, bytes) else { throw .badHandle }
    }
    public func read(_ array: GPUArray<UInt8>, into bytes: inout MutableRawSpan) throws(GPUError) {
        guard bytes.byteCount <= array.count, metal_get(try buffers.find(array.id).buffer, array.byteOffset, &bytes) else { throw .badHandle }
    }
    /// Reads or changes values where they are, without a copy. The GPU must not be working with them.
    public func withContents<T: ConvertibleFromBytes & ConvertibleToBytes, Result>(of array: GPUArray<T>, _ body: (inout MutableSpan<T>) -> Result) throws(GPUError) -> Result {
        let buffer = try buffers.find(array.id).buffer
        guard array.byteOffset + array.byteCount <= buffer.length else { throw .badHandle }
        // The buffer stays until the end, even if `body` releases it.
        return withExtendedLifetime(buffer) {
            let owner: InlineArray<1, UInt8> = [0]
            var bytes = metal_contents(owner.span.bytes, buffer, array.byteOffset, array.byteCount), span = MutableSpan<T>(mutating: &bytes)
            return body(&span)
        }
    }
    /// Makes room for some bytes that are only needed once.
    private func makeRoom(_ size: Int) throws(GPUError) {
        if temporaries.fits(size) || temporaries.reuse(size, now) { return }
        let chunk = try allocate(max(size, 1 << 18))
        temporaries.add(chunk, id: buffers.insert((chunk, true)))
    }
    public func temporary(_ bytes: RawSpan) throws(GPUError) -> GPUArray<UInt8> {
        try makeRoom(bytes.byteCount)
        let (place, id) = temporaries.take(bytes.byteCount)
        precondition(metal_write(place.buffer, place.offset, bytes))
        return GPUArray(id: id, byteOffset: place.offset, pointer: GPUPointer(rawValue: place.address), count: bytes.byteCount)
    }
    public func temporary(byteCount n: Int) throws(GPUError) -> GPUArray<UInt8> {
        guard n >= 0 else { throw .outOfMemory }
        try makeRoom(n)
        let (place, id) = temporaries.take(n)
        return GPUArray(id: id, byteOffset: place.offset, pointer: GPUPointer(rawValue: place.address), count: n)
    }
    /// Room for what is between two jobs of what is being taken down.
    func room(byteCount n: Int) throws(GPUError) -> GPUArray<UInt8> {
        // What is small is among the temporary memory, which is never given back to the system.
        if n <= 1 << 18 { return try temporary(byteCount: n) }
        let a = try makeArray(of: UInt8.self, count: n)
        scratch.append(a)
        return a
    }
    /// Room for arguments, at a multiple of what they need.
    func page(_ size: Int) throws(GPUError) -> Place { try makeRoom(size); return temporaries.take(size).place }
    /// Where shaders look instead of into an array without values. What they write goes somewhere else than where they read, which stays zero.
    func nowhere(isWritten: Bool) -> UInt64 { nothing.gpuAddress + UInt64(isWritten ? Self.largestStride : 0) }
    func place<T>(_ a: GPUArray<T>) throws(GPUError) -> Place { Place(buffer: try buffers.find(a.id).buffer, offset: a.byteOffset, address: a.pointer.rawValue) }
    public func release<T>(_ array: GPUArray<T>) { if let b = try? buffers.find(array.id), !b.isTemporary { _ = buffers.remove(array.id); drop(b.buffer, isOurs: adopted.remove(array.id) == nil) } }

    // MARK: - Textures

    public func makeTexture(_ descriptor: GPUTextureDescriptor) throws(GPUError) -> GPUTexture {
        guard let made = device.makeTexture(descriptor: describe(descriptor)) else { throw .outOfMemory }
        return add(made, descriptor.format)
    }
    public var rowAlignment: Int { device.minimumLinearTextureAlignment(for: .rgba32Float) }
    public func makeTexture(_ descriptor: GPUTextureDescriptor, in array: GPUArray<UInt8>, bytesPerRow: Int) throws(GPUError) -> GPUTexture {
        let d = describe(descriptor), apart = rowAlignment, place = try place(array)
        guard d.textureType == .type2D, d.mipmapLevelCount == 1, !descriptor.format.isDepth else { throw .badArguments("Only flat textures with one level lie in an array.") }
        guard bytesPerRow >= d.width * descriptor.format.bytesPerPixel, bytesPerRow % apart == 0, place.offset % apart == 0 else { throw .badArguments("A row has \(bytesPerRow) bytes, and needs \(d.width * descriptor.format.bytesPerPixel), or the next multiple of \(apart).") }
        guard (d.height - 1) * bytesPerRow + d.width * descriptor.format.bytesPerPixel <= array.count else { throw .badArguments("The array has \(array.count) bytes, which is too little for \(d.height) rows.") }
        d.storageMode = place.buffer.storageMode
        guard let made = place.buffer.makeTexture(descriptor: d, offset: place.offset, bytesPerRow: bytesPerRow) else { throw .badHandle }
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
        d.hazardTrackingMode = isResident ? .untracked : .tracked
        return d
    }
    private func add(_ texture: any MTLTexture, _ format: GPUPixelFormat) -> GPUTexture {
        // What is only there while a pass draws is in no memory that anybody could keep.
        if texture.storageMode != .memoryless { keep(texture) }
        return GPUTexture(id: textures.insert((texture, format)), address: hasAddresses ? metal_number(texture.gpuResourceID) : 0)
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
        if let known = samplers[s] { return GPUSampler(address: metal_number(known.gpuResourceID)) }
        let d = MTLSamplerDescriptor()
        d.minFilter = s.filter == .linear ? .linear : .nearest; d.magFilter = d.minFilter; d.mipFilter = s.levels == .linear ? .linear : .nearest
        let edge: MTLSamplerAddressMode = switch s.edge { case .clamp: .clampToEdge; case .repeat: .repeat; case .mirror: .mirrorRepeat; case .transparent: .clampToZero }
        d.sAddressMode = edge; d.tAddressMode = edge; d.rAddressMode = edge
        d.maxAnisotropy = min(max(s.anisotropy, 1), 16)
        if let c = s.compare { d.compareFunction = c.metal }
        d.supportArgumentBuffers = true
        guard let made = device.makeSamplerState(descriptor: d) else { throw .outOfMemory }
        samplers[s] = made
        return GPUSampler(address: metal_number(made.gpuResourceID))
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

    /// Makes what Metal takes of some shaders.
    /// - Parameters:
    ///   - called: Functions that they may call by number.
    ///   - isForCommands: Whether commands use them that a shader has written. Nobody tells those where to tell of mistakes.
    private func functions(_ given: [Shader], calling called: [Shader] = [], isForCommands: Bool = false) throws(GPUError) -> (functions: [Made], program: Program) {
        let reportsMistakes = reportsMistakes && !isForCommands, shaders = reportsMistakes ? given.map { $0.telling } : given
        let signature = try GPUSignature(shaders), names = shaders.map { $0.program.name }.joined(separator: " and ")
        for f in shaders.flatMap({ $0.program.fields }) where f.stride > Self.largestStride { throw .badShader("\(names): one value of an array has \(f.stride) bytes, and can have \(Self.largestStride).") }
        var all: [Made] = []
        for s in shaders { all.append(try make(s)) }
        if isForCommands, all.contains(where: { !$0.called.isEmpty }) { throw .badShader("\(names): rays that ask while something moves can't be in what a shader commands.") }
        var report: Place?
        if reportsMistakes {
            let words = try makeArray(of: UInt32.self, count: 4)
            try write([UInt32](repeating: 0, count: 4).span.bytes, to: words.bound(to: UInt8.self))
            report = try place(words)
        }
        var program = Program(signature: signature, rooms: Self.rooms(shaders), report: report, names: names)
        for f in called {
            guard program.functions.updateValue(try make(f).main, forKey: f.program.name) == nil else { throw .badShader("\(names): two of the functions are called \(f.program.name)") }
        }
        return (all, program)
    }
    /// Each has a library of its own, so that it doesn't matter if two have the same name.
    private func make(_ s: Shader) throws(GPUError) -> Made {
        let parts = s.program.split(), bytes = AIR.library(parts)
        var why = "it isn't there", all: [any MTLFunction] = []
        let library = metal_library(device, bytes.span.bytes) { why = $0 }
        for p in parts { guard let f = library?.makeFunction(name: p.name) else { throw .badShader("\(p.name): \(why)") }; all.append(f) }
        return Made(main: all[0], called: zip(parts, all).compactMap { p, f in p.meeting.map { ($0.place, f) } })
    }
    /// Writes down where the functions are that the GPU calls on the way of rays. `find` knows them by the number of their shader.
    private func note(_ all: [Made], in p: inout Program, _ find: (Int, any MTLFunction) -> (any MTLFunctionHandle)?) throws(GPUError) {
        if all.allSatisfy({ $0.called.isEmpty }) { return }
        var numbers = [UInt64](repeating: 0, count: Meeting.mostPlaces)
        for (n, m) in all.enumerated() { for c in m.called { guard let h = find(n, c.function) else { throw .badShader("\(p.names): the GPU can't call \(c.function.name)") }; numbers[c.place] = metal_number(h.gpuResourceID) } }
        p.called = try place(makeArray(numbers.span))
    }
    private static func rooms(_ all: [Shader]) -> [Int] {
        var rooms: [Int] = []
        for s in all { for (i, n) in s.program.tileRooms { while rooms.count <= i { rooms.append(0) }; rooms[i] = max(rooms[i], n) } }
        return rooms
    }
    /// What a shader can call besides itself, if there is anything.
    private static func linked(_ m: Made, _ p: Program? = nil) -> MTLLinkedFunctions? {
        if m.called.isEmpty, p?.functions.isEmpty ?? true { return nil }
        let l = MTLLinkedFunctions()
        l.functions = m.called.map { $0.function } + (p.map { Array($0.functions.values) } ?? [])
        return l
    }
    public func makePipeline(_ p: GPUPipelineDescriptor) throws(GPUError) -> GPUPipeline {
        let start = HardwareSync.now
        defer { compiled?(p.shaders, Double(HardwareSync.now - start) / 1e9) }
        var (all, program) = try functions(p.shaders, calling: p.functions, isForCommands: p.isForCommands)
        let fragment = p.fragment == nil ? nil : all.last
        let state: any MTLRenderPipelineState
        switch p.corners {
        case .mesh(let mesh, let object):
            guard !p.isForCommands || abilities.contains(.foundMeshes) else { throw .unavailable }
            let d = MTLMeshRenderPipelineDescriptor()
            if let object { d.objectFunction = all[0].main; if let l = Self.linked(all[0]) { d.objectLinkedFunctions = l }; d.maxTotalThreadsPerObjectThreadgroup = max(object.program.group, 1); d.payloadMemoryLength = object.program.payloadBytes }
            let makes = all[object == nil ? 0 : 1]
            d.meshFunction = makes.main; if let l = Self.linked(makes) { d.meshLinkedFunctions = l }; d.fragmentFunction = fragment?.main
            if let fragment, let l = Self.linked(fragment, program) { d.fragmentLinkedFunctions = l }
            d.maxTotalThreadsPerMeshThreadgroup = max(mesh.program.group, 1)
            describe(d.colorAttachments, p)
            if let depth = p.depth { d.depthAttachmentPixelFormat = depth.metal; if depth == .depth32FloatStencil8 { d.stencilAttachmentPixelFormat = depth.metal } }
            d.rasterSampleCount = max(p.sampleCount, 1); d.supportIndirectCommandBuffers = p.isForCommands
            do { state = try device.makeRenderPipelineState(descriptor: d, options: []).0 } catch { throw .badShader("\(program.names): \(error.localizedDescription)") }
            try note(all, in: &program) { n, f in state.functionHandle(function: f, stage: n == all.count - 1 && fragment != nil ? .fragment : n == 0 && object != nil ? .object : .mesh) }
            return GPUPipeline(id: pipelines.insert(Pipeline(state, program, (mesh, object))), address: p.isForCommands ? metal_number(state.gpuResourceID) : 0)
        case .vertex:
            let d = MTLRenderPipelineDescriptor()
            d.vertexFunction = all[0].main; if let l = Self.linked(all[0]) { d.vertexLinkedFunctions = l }; d.fragmentFunction = fragment?.main
            if let fragment, let l = Self.linked(fragment, program) { d.fragmentLinkedFunctions = l }
            describe(d.colorAttachments, p)
            if let depth = p.depth { d.depthAttachmentPixelFormat = depth.metal; if depth == .depth32FloatStencil8 { d.stencilAttachmentPixelFormat = depth.metal } }
            d.rasterSampleCount = max(p.sampleCount, 1); d.supportIndirectCommandBuffers = p.isForCommands
            do { state = try device.makeRenderPipelineState(descriptor: d) } catch { throw .badShader("\(program.names): \(error.localizedDescription)") }
            try note(all, in: &program) { n, f in state.functionHandle(function: f, stage: n == 0 ? .vertex : .fragment) }
            return GPUPipeline(id: pipelines.insert(Pipeline(state, program, nil)), address: p.isForCommands ? metal_number(state.gpuResourceID) : 0)
        }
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
    public func makeKernel(_ k: GPUKernelDescriptor) throws(GPUError) -> GPUKernel {
        let start = HardwareSync.now
        defer { compiled?([k.shader], Double(HardwareSync.now - start) / 1e9) }
        var (all, program) = try functions([k.shader], calling: k.functions, isForCommands: k.isForCommands)
        let shader = k.shader, d = MTLComputePipelineDescriptor()
        d.computeFunction = all[0].main; if let l = Self.linked(all[0], program) { d.linkedFunctions = l }; d.supportIndirectCommandBuffers = k.isForCommands
        d.forwardProgressUsage = switch k.waiting { case .unknown: .automatic; case .seldom: .weak; case .often: .simdGroupParallel }
        // So the compiler leaves room for all of them.
        d.maxTotalThreadsPerThreadgroup = shader.program.group
        let state: any MTLComputePipelineState
        do { state = try device.makeComputePipelineState(descriptor: d, options: []).0 } catch { throw .badShader("\(program.names): \(error.localizedDescription)") }
        guard shader.program.group <= state.maxTotalThreadsPerThreadgroup else { throw .badShader("\(program.names): only \(state.maxTotalThreadsPerThreadgroup) threads fit in a group, not \(shader.program.group).") }
        try note(all, in: &program) { _, f in state.functionHandle(function: f) }
        return GPUKernel(id: kernels.insert(Kernel(state, program, reportsMistakes ? shader.telling : shader, group: shader.program.group)), address: k.isForCommands ? metal_number(state.gpuResourceID) : 0)
    }
    /// Finds the kernel of a shader, or makes it. Those that nobody has wanted for a long time are forgotten when there are too many.
    func kernel(of shader: Shader) throws(GPUError) -> GPUKernel {
        let key = shader.program.key
        written.turn += 1
        if let i = written.all[key]?.firstIndex(where: { $0.shader.program.isSame(as: shader.program) }) {
            written.all[key]![i].turn = written.turn
            return written.all[key]![i].kernel
        }
        let k = try makeKernel(GPUKernelDescriptor(shader))
        written.all[key, default: []].append((shader, k, written.turn))
        written.count += 1
        if written.count > Self.mostWritten { forgetWritten() }
        return k
    }
    func following(_ kernel: GPUKernel, _ isFollowed: (GPUFollowed.Place) -> Bool) throws(GPUError) -> GPUFollowed? { try kernels.find(kernel.id).followed.kernel(isFollowed) { s throws(GPUError) in try self.kernel(of: s) } }
    private func forgetWritten() {
        var turns: [Int] = []
        for (_, l) in written.all { for one in l { turns.append(one.turn) } }
        turns.sort()
        let middle = turns[turns.count / 2]
        for (key, l) in written.all {
            let left = l.filter { $0.turn >= middle }
            for one in l where one.turn < middle { if let k = kernels.remove(one.kernel.id) { drop(k.state) } }
            written.all[key] = left.isEmpty ? nil : left
        }
        written.count = written.all.reduce(0) { $0 + $1.value.count }
    }
    public func makeFunctions<Given: Parts, Result: ShaderValue>(_ all: [ShaderFunction<Given, Result>], for kernel: GPUKernel) throws(GPUError) -> GPUFunctions<Given, Result> {
        let k = try kernels.find(kernel.id), d = MTLVisibleFunctionTableDescriptor()
        d.functionCount = all.count
        return try add(all, k.program, k.state.makeVisibleFunctionTable(descriptor: d)) { k.state.functionHandle(function: $0) }
    }
    public func makeFunctions<Given: Parts, Result: ShaderValue>(_ all: [ShaderFunction<Given, Result>], for pipeline: GPUPipeline) throws(GPUError) -> GPUFunctions<Given, Result> {
        let p = try pipelines.find(pipeline.id), d = MTLVisibleFunctionTableDescriptor()
        d.functionCount = all.count
        return try add(all, p.program, p.state.makeVisibleFunctionTable(descriptor: d, stage: .fragment)) { p.state.functionHandle(function: $0, stage: .fragment) }
    }
    private func add<G: Parts, R: ShaderValue>(_ all: [ShaderFunction<G, R>], _ p: Program, _ table: (any MTLVisibleFunctionTable)?, _ find: (any MTLFunction) -> (any MTLFunctionHandle)?) throws(GPUError) -> GPUFunctions<G, R> {
        guard let table, !all.isEmpty else { throw .outOfMemory }
        for (i, f) in all.enumerated() {
            guard let known = p.functions[f.shader.program.name], let handle = find(known) else { throw .badShader("\(p.names) wasn't made to call \(f.shader.program.name)") }
            table.setFunction(handle, index: i)
        }
        keep(table)
        return GPUFunctions(id: functionTables.insert(table), address: metal_number(table.gpuResourceID))
    }
    public func release<Given: Parts, Result: ShaderValue>(_ f: GPUFunctions<Given, Result>) { if let t = functionTables.remove(f.id) { drop(t) } }

    /// What shaders find instead of an array without values, and where the arguments of a command are.
    private func arguments(_ a: borrowing GPUArguments, for p: Program) throws(GPUError) -> GPUArray<UInt8> {
        try p.signature.check(a)
        let all = try makeArray(of: UInt8.self, count: (max(p.signature.byteCount, a.byteCount, 8) + 15) & ~15)
        try write(a.bytes, to: all)
        var empty = a.emptyWords
        while empty != 0 {
            let word = empty.trailingZeroBitCount, address: InlineArray<1, UInt64> = [nowhere(isWritten: p.signature.writtenWords >> UInt64(word) & 1 != 0)]
            empty &= empty - 1
            try write(address.span.bytes, to: all[(8 * word)...])
        }
        return all
    }

    // MARK: - Work

    private func lane(_ q: GPUQueue) throws(GPUError) -> Lane { if Int(q.id) < lanes.count { lanes[Int(q.id)] } else { throw .badHandle } }

    @discardableResult
    public func submit(on queue: GPUQueue, after: [GPUTicket], _ record: (inout MetalCommands) throws(GPUError) -> Void) throws(GPUError) -> GPUTicket {
        clean()
        let lane = try lane(queue)
        var signals: [Signal] = []
        for t in after where t.queue != queue { signals.append(try self.lane(t.queue).signal(at: t.value)) }
        let sheet = try lane.begin(after: signals, self), outer = recording
        recording = queue
        let first = scratch.count
        defer {
            recording = outer
            for a in scratch[first...] { release(a) }
            scratch.removeSubrange(first...)
        }
        var commands = MetalCommands(device: self, sheet: sheet)
        // What was begun must be ended.
        do { try record(&commands) } catch { lane.finish(sheet, isGood: false, signals: false); throw error }
        if isNew { resident?.commit(); isNew = false }
        lane.finish(sheet, isGood: true, signals: lanes.count > 1)
        let ticket = GPUTicket(queue: queue, value: lane.submitted)
        temporaries.submit(ticket, isLast: outer == nil)
        return ticket
    }
    public func wait(for ticket: GPUTicket) throws(GPUError) {
        let lane = try lane(ticket.queue)
        lane.progress.block(until: min(ticket.value, lane.submitted))
        try arrive(ticket, lane)
    }
    public func waitUntilIdle() { for l in lanes { l.progress.block(until: l.submitted) }; clean() }
    public func finish(_ ticket: GPUTicket) async throws(GPUError) {
        let lane = try lane(ticket.queue)
        await lane.progress.wait(until: min(ticket.value, lane.submitted))
        try arrive(ticket, lane)
    }
    private func arrive(_ ticket: GPUTicket, _ lane: Lane) throws(GPUError) {
        clean()
        if lane.progress.hasFailed(ticket.value) { throw .failed }
        if reportsMistakes, let mistake = (kernels.all.lazy.compactMap { $0.program.mistake() }.first ?? pipelines.all.lazy.compactMap { $0.program.mistake() }.first) { throw mistake }
    }
}

extension MetalDevice: GPUListDevice {
    public func makeList<Kind: CommandKind>(of kind: Kind.Type, count: Int) throws(GPUError) -> GPUList<Kind> {
        guard hasAddresses else { throw .unavailable }
        let d = MTLIndirectCommandBufferDescriptor()
        let hasMeshes = Kind.detail == 0 && abilities.contains(.foundMeshes)
        d.commandTypes = hasMeshes ? [.draw, .drawIndexed, .drawMeshThreadgroups] : Kind.detail == 0 ? [.draw, .drawIndexed] : [.concurrentDispatch, .concurrentDispatchThreads]
        d.inheritBuffers = false; d.inheritPipelineState = false; d.supportRayTracing = device.supportsRaytracing
        d.maxVertexBufferBindCount = 1; d.maxFragmentBufferBindCount = 1; d.maxKernelBufferBindCount = 1
        if hasMeshes { d.maxObjectBufferBindCount = 1; d.maxMeshBufferBindCount = 1 }
        guard count > 0, let list = device.makeIndirectCommandBuffer(descriptor: d, maxCommandCount: count, options: [.storageModePrivate, .hazardTrackingModeUntracked]) else { throw .outOfMemory }
        keep(list)
        return GPUList(id: lists.insert(list), address: metal_number(list.gpuResourceID), count: count)
    }
    public func release<Kind: CommandKind>(_ list: GPUList<Kind>) { if let l = lists.remove(list.id) { drop(l) } }
    public func makeArguments(_ a: borrowing GPUArguments, for pipeline: GPUPipeline) throws(GPUError) -> GPUArray<UInt8> { try arguments(a, for: pipelines.find(pipeline.id).program) }
    public func makeArguments(_ a: borrowing GPUArguments, for kernel: GPUKernel) throws(GPUError) -> GPUArray<UInt8> { try arguments(a, for: kernels.find(kernel.id).program) }
}

extension MetalDevice: GPUTileDevice {
    public func makeTileKernel(_ shader: Shader, targets: [GPUPixelFormat], sampleCount: Int) throws(GPUError) -> GPUTileKernel {
        #if targetEnvironment(simulator)
        throw .unavailable
        #else
        let start = HardwareSync.now
        defer { compiled?([shader], Double(HardwareSync.now - start) / 1e9) }
        var (all, program) = try functions([shader])
        let d = MTLTileRenderPipelineDescriptor()
        d.tileFunction = all[0].main; if let l = Self.linked(all[0]) { d.linkedFunctions = l }; d.threadgroupSizeMatchesTileSize = true; d.rasterSampleCount = max(sampleCount, 1)
        for (i, f) in targets.enumerated() { d.colorAttachments[i].pixelFormat = f.metal }
        let state: any MTLRenderPipelineState
        do { state = try device.makeRenderPipelineState(tileDescriptor: d, options: []).0 } catch { throw .badShader("\(program.names): \(error.localizedDescription)") }
        try note(all, in: &program) { _, f in state.functionHandle(function: f, stage: .tile) }
        let made = Pipeline(state, program, nil)
        made.isForTiles = true; made.tileThreads = shader.program.group
        return GPUTileKernel(id: tileKernels.insert(made))
        #endif
    }
    public func makeTile(for these: [GPUPipeline], _ more: [GPUTileKernel]) throws(GPUError) -> GPUTile {
        var tile = GPUTile(), all: [Pipeline] = []
        for p in these { all.append(try pipelines.find(p.id)) }
        for k in more { all.append(try tileKernels.find(k.id)) }
        for p in all {
            #if !targetEnvironment(simulator)
            tile.bytesPerPixel = max(tile.bytesPerPixel, p.state.imageblockSampleLength)
            #endif
            for (i, n) in p.program.rooms.enumerated() { while tile.rooms.count <= i { tile.rooms.append(0) }; tile.rooms[i] = max(tile.rooms[i], n) }
        }
        // Tiles have 32 KB, and are 32 x 32, 32 x 16 or 16 x 16 pixels large, with a thread for each.
        let left = device.maxThreadgroupMemoryLength - tile.rooms.reduce(0, +), threads = all.map { $0.tileThreads }.filter { $0 > 0 }
        guard threads.allSatisfy({ $0 == threads[0] && [256, 512, 1024].contains($0) }) else { throw .badShader("Kernels for tiles run with 256, 512 or 1024 threads, and all of a pass with as many.") }
        if tile.bytesPerPixel * 1024 > left || threads.first ?? 1024 < 1024 { tile.height = 16 }
        if tile.bytesPerPixel * 512 > left || threads.first ?? 1024 < 512 { tile.width = 16 }
        guard tile.bytesPerPixel * 256 <= left else { throw .badShader("\(all.map { $0.program.names }.joined(separator: ", ")): a pixel keeps \(tile.bytesPerPixel) bytes, which is more than a tile has room for.") }
        return tile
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
