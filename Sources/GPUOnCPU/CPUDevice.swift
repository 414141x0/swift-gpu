// GPUOnCPU/CPUDevice.swift
// The processor as a GPU: for machines without one, for tests, and for what is too little to be sent anywhere.

public import GPU
import Parallel
import ShaderIR
public import Shaders
import Sync

/// Runs the same shaders on all cores of the processor.
///
///     let gpu = CPUDevice()
///     try gpu.submit { c throws(GPUError) in try c.run(kernel, count: n, numbers, results) }
///
/// It does what a `MetalDevice` does with arrays: kernels with all of their numbers and functions, groups with memory of their own, SIMD groups of 32 threads and what they
/// do together, atomics. A shader becomes a list of steps, and each core does them for 32 threads at a time. There are no textures, pictures, rays and lists of commands;
/// whoever asks for them gets an error that says so.
///
/// Work is done when `submit` returns. An array can be used right away, and `wait` has nothing to wait for.
public final class CPUDevice: GPUDevice {
    public typealias Commands = CPUCommands
    /// Whether shaders tell of an index that there isn't, and `submit` throws then. They are slower.
    public let reportsMistakes: Bool
    /// How many cores work at the same time.
    public let workers: Int
    public var abilities: GPUAbilities { [.sums, .fastSums] }
    let memory = SharedMemory()
    private let crew = Crew()
    /// What the cores have for themselves. It stays, so that nobody has to lay it out anew.

    /// A kernel, and the program that it was made of.
    final class Kernel {
        let tape: Tape, program: Program, signature: GPUSignature, name: String
        let followed: GPUFollowedShader
        let tables: UInt64
        /// If it multiplies matrices, where they are. The processor has something better for that than a list of steps.
        var product: ProductPlaces?
        init(tape: Tape, _ shader: Shader, signature: GPUSignature, name: String, tables: UInt64, product: ProductPlaces?) { self.tape = tape; program = shader.program; followed = GPUFollowedShader(shader); self.signature = signature; self.name = name; self.tables = tables; self.product = product }
    }
    private var kernels: [Kernel?] = []
    private var written: [UInt64: [(shader: Shader, kernel: GPUKernel)]] = [:]
    /// Memory for what is only needed once: pieces, and how much of the last one is taken.
    private var temporaries: [GPUArray<UInt8>] = [], taken = 0, spare: [GPUArray<UInt8>] = []
    private var tickets: UInt64 = 0, isRecording = false
    private var report: UInt64 = 0
    public private(set) var lastDuration = 0.0

    /// - Parameter workers: How many cores it takes at most.
    public init(workers: Int = Parallel.cores, reportsMistakes: Bool = false) { self.workers = max(workers, 1); self.reportsMistakes = reportsMistakes }

    // MARK: Memory

    public func makeArray<T>(of type: T.Type, count: Int) throws(GPUError) -> GPUArray<T> {
        let (size, isMore) = count.multipliedReportingOverflow(by: MemoryLayout<T>.stride)
        guard count >= 0, !isMore, let address = memory.allocate(byteCount: size) else { throw .outOfMemory }
        return GPUArray(id: UInt32(truncatingIfNeeded: address >> 40), pointer: GPUPointer(rawValue: address), count: count)
    }
    public func makeArray(mapping path: String) throws(GPUError) -> GPUArray<UInt8> {
        let memory = memory
        guard let address = memory.map(file: path) else { throw .badHandle }
        return GPUArray(id: UInt32(truncatingIfNeeded: address >> 40), pointer: GPUPointer(rawValue: address), count: memory[address].byteCount)
    }
    public func write(_ bytes: RawSpan, to array: GPUArray<UInt8>) throws(GPUError) {
        let memory = memory
        guard bytes.byteCount <= array.count, memory[array.pointer.rawValue].write(bytes) else { throw .badHandle }
    }
    public func read(_ array: GPUArray<UInt8>, into bytes: inout MutableRawSpan) throws(GPUError) {
        let memory = memory
        guard bytes.byteCount <= array.count, memory[array.pointer.rawValue].read(into: &bytes) else { throw .badHandle }
    }
    public func withContents<T: ConvertibleFromBytes & ConvertibleToBytes, Result>(of array: GPUArray<T>, _ body: (inout MutableSpan<T>) -> Result) throws(GPUError) -> Result {
        let memory = memory, result: Result? = memory[array.pointer.rawValue].withBytes(array.byteCount) { bytes in
            var span = MutableSpan<T>(mutating: &bytes)
            return body(&span)
        }
        guard let result else { throw .badHandle }
        return result
    }
    public func temporary(byteCount n: Int) throws(GPUError) -> GPUArray<UInt8> {
        guard n >= 0 else { throw .outOfMemory }
        if temporaries.isEmpty || taken + n > temporaries[temporaries.count - 1].count { temporaries.append(try makeArray(of: UInt8.self, count: max(n, 1 << 18))); taken = 0 }
        let a = temporaries[temporaries.count - 1][taken..<taken + n]
        taken += (n + 127) & ~127
        return a
    }
    public func temporary(_ bytes: RawSpan) throws(GPUError) -> GPUArray<UInt8> {
        let a = try temporary(byteCount: bytes.byteCount)
        try write(bytes, to: a)
        return a
    }
    /// While work is taken down that may want it, it stays.
    public func release<T>(_ array: GPUArray<T>) { if isRecording { spare.append(array.bound(to: UInt8.self)) } else { memory.free(array.pointer.rawValue) } }

    // MARK: Pictures

    public func makeTexture(_ descriptor: GPUTextureDescriptor) throws(GPUError) -> GPUTexture { throw .unavailable }
    public func write(_ pixels: RawSpan, bytesPerRow: Int, to texture: GPUTexture, x: Int, y: Int, width: Int, height: Int) throws(GPUError) { throw .unavailable }
    public func pixels(of texture: GPUTexture) throws(GPUError) -> [UInt8] { throw .unavailable }
    public func release(_ texture: GPUTexture) {}
    public func makeSampler(_ descriptor: GPUSamplerDescriptor) throws(GPUError) -> GPUSampler { throw .unavailable }

    // MARK: Shaders

    public func makePipeline(_ descriptor: GPUPipelineDescriptor) throws(GPUError) -> GPUPipeline { throw .unavailable }
    public func makeKernel(_ k: GPUKernelDescriptor) throws(GPUError) -> GPUKernel {
        let shader = reportsMistakes ? k.shader.telling : k.shader, tape = try Translation.tape(shader.program)
        var tables: UInt64 = 0
        if !tape.tables.isEmpty { tables = try makeArray(tape.tables).pointer.rawValue }
        kernels.append(Kernel(tape: tape, shader, signature: try GPUSignature([shader]), name: shader.program.name, tables: tables, product: ProductPlaces(k.shader)))
        return GPUKernel(id: UInt32(kernels.count - 1), address: 0)
    }
    func kernel(_ k: GPUKernel) throws(GPUError) -> Kernel {
        guard k.id < kernels.count, let found = kernels[Int(k.id)] else { throw .badHandle }
        return found
    }
    /// Finds the kernel of a shader, or makes it.
    func kernel(of shader: Shader) throws(GPUError) -> GPUKernel {
        let key = shader.program.key
        if let known = written[key]?.first(where: { $0.shader.program.isSame(as: shader.program) }) { return known.kernel }
        let made = try makeKernel(GPUKernelDescriptor(shader))
        written[key, default: []].append((shader, made))
        return made
    }
    public func makeFunctions<Given: Parts, Result: ShaderValue>(_ functions: [ShaderFunction<Given, Result>], for kernel: GPUKernel) throws(GPUError) -> GPUFunctions<Given, Result> { throw .unavailable }
    public func makeFunctions<Given: Parts, Result: ShaderValue>(_ functions: [ShaderFunction<Given, Result>], for pipeline: GPUPipeline) throws(GPUError) -> GPUFunctions<Given, Result> { throw .unavailable }
    public func release<Given: Parts, Result: ShaderValue>(_ functions: GPUFunctions<Given, Result>) {}

    // MARK: Work

    /// There is no order to choose: whatever is submitted is done.
    public func makeQueue() throws(GPUError) -> GPUQueue { .first }
    @discardableResult
    public func submit(on queue: GPUQueue, after: [GPUTicket], _ record: (inout CPUCommands) throws(GPUError) -> Void) throws(GPUError) -> GPUTicket {
        var c = CPUCommands(device: self)
        isRecording = true
        defer { isRecording = false; forget() }
        try record(&c)
        let start = HardwareSync.now
        let work = c.work
        try Parallel.inARow(workers: workers) { () throws(GPUError) in for w in work { try perform(w) } }
        lastDuration = Double(HardwareSync.now - start) / 1e9
        tickets += 1
        return GPUTicket(queue: queue, value: tickets)
    }
    public func wait(for ticket: GPUTicket) throws(GPUError) {}
    public func waitUntilIdle() {}
    public func finish(_ ticket: GPUTicket) async throws(GPUError) {}

    /// Temporary memory is used again, but not given back: the next work will want as much.
    private func forget() {
        for a in spare { release(a) }
        spare = []
        for a in temporaries.dropLast() { release(a) }
        temporaries.removeFirst(max(temporaries.count - 1, 0))
        taken = 0
    }
    func room(byteCount n: Int) throws(GPUError) -> GPUArray<UInt8> {
        if n <= 1 << 18 { return try temporary(byteCount: n) }
        let a = try makeArray(of: UInt8.self, count: n)
        spare.append(a)
        return a
    }

    private func perform(_ work: CPUCommands.Work) throws(GPUError) {
        let memory = memory
        switch work {
        case .copy(let from, let to):
            guard let isDone: Bool = memory[to.pointer.rawValue].withBytes(from.count, { bytes in memory[from.pointer.rawValue].read(into: &bytes) }), isDone else { throw .badHandle }
        case .run(let k, let count, let arguments):
            let tape = k.tape, group = tape.group > 0 ? tape.group : 32
            var n: SIMD3<Int>, groups: SIMD3<Int>
            switch count {
            case .exactly(let c):
                n = c
                groups = tape.group > 0 ? SIMD3((c.x + group - 1) / group, c.y, c.z) : SIMD3((c.x * c.y * c.z + 31) / 32, 1, 1)
                if tape.group > 0 { n.x = groups.x * group }
            case .found(let a):
                let here = memory[a.pointer.rawValue]
                groups = SIMD3(Int(here.load(as: UInt32.self)), Int(here.load(at: 4, as: UInt32.self)), Int(here.load(at: 8, as: UInt32.self)))
                n = SIMD3(groups.x * group, groups.y, groups.z)
                if tape.group == 0 { groups = SIMD3(groups.x * groups.y * groups.z, 1, 1) }
            }
            if n.min() <= 0 { return }
            if let product = k.product, product.multiply(n, arguments.pointer.rawValue, workers: workers, crew: crew, in: memory) { return }
            var job = Job(size: SIMD3(truncatingIfNeeded: n), group: UInt32(group), groups: SIMD3(truncatingIfNeeded: groups), tables: k.tables)
            job.arguments = arguments.pointer.rawValue
            if reportsMistakes {
                if report == 0 { report = try makeArray(of: UInt32.self, count: 4).pointer.rawValue }
                memory[report].store(SIMD4<UInt32>.zero)
                job.report = report
            }
            let all = groups.x * groups.y * groups.z, crew = crew, whole = job
            // A step takes some nanoseconds for 32 threads, and nobody should be called for less than some microseconds.
            (0..<all).concurrentRanges(atLeast: max(1000 / max(tape.steps.count * ((group + 31) / 32), 1), 1), workers: workers) { groups in
                crew.desks.withFirstFree { desk in desk.prepare(for: tape, whole, memory); tape.run(groups, of: whole, at: &desk, in: memory) }
            }
            if reportsMistakes {
                let words = memory[report].load(as: SIMD4<UInt32>.self, else: .zero)
                if words.x != 0 { throw .badIndex(k.name, wants: words.z, of: words.y, count: words.w, k.signature) }
            }
        }
    }
}

/// Work that is taken down for a `CPUDevice`. Use it only where `submit` hands it to you.
public struct CPUCommands: GPUCommands {
    enum Work { case run(CPUDevice.Kernel, GPUCount, GPUArray<UInt8>), copy(GPUArray<UInt8>, GPUArray<UInt8>) }
    let device: CPUDevice
    var work: [Work] = []
    private var last: (id: UInt32, kernel: CPUDevice.Kernel)?
    init(device: CPUDevice) { self.device = device }

    public mutating func run(_ id: GPUKernel, count: GPUCount, _ arguments: borrowing GPUArguments) throws(GPUError) {
        if last?.id != id.id { last = (id.id, try device.kernel(id)) }
        guard let kernel = last?.kernel else { throw .badHandle }
        try kernel.signature.check(arguments)
        if case .exactly(let n) = count {
            if n.min() <= 0 { return }
            let group = kernel.tape.group
            try kernel.signature.check(arguments, threads: (group > 0 ? (n.x + group - 1) / group * group : n.x) * n.y * n.z)
        } else if case .found(let a) = count, a.count < 3 { throw .badHandle }
        let room = try device.temporary(byteCount: max((arguments.byteCount + 15) & ~15, 16))
        // An array without values is nowhere: what is read there is 0, and what is written there is gone.
        let empty = arguments.emptyWords, bytes = arguments.bytes
        try device.withContents(of: room.bound(to: UInt64.self)) { to in for i in 0..<bytes.byteCount / 8 { to[i] = empty >> UInt64(i) & 1 != 0 ? 0 : bytes.load(fromByteOffset: 8 * i, as: UInt64.self) } }
        work.append(.run(kernel, count, room))
    }
    public func kernel(of shader: Shader) throws(GPUError) -> GPUKernel { try device.kernel(of: shader) }
    public func following(_ kernel: GPUKernel, _ isFollowed: (GPUFollowed.Place) -> Bool) throws(GPUError) -> GPUFollowed? {
        let all = try device.kernel(kernel)
        guard let found = try all.followed.kernel(isFollowed, { s throws(GPUError) in try device.kernel(of: s) }) else { return nil }
        if let product = all.product, case let made = try device.kernel(found.kernel), made.product == nil { made.product = product.followed(found, made.program) }
        return found
    }
    public func room(byteCount: Int, stays: Bool) throws(GPUError) -> GPUArray<UInt8> { stays ? try device.makeArray(of: UInt8.self, count: byteCount) : try device.room(byteCount: byteCount) }
    public var giveBack: (GPUArray<UInt8>) -> Void { { [device] in device.release($0) } }
    public var tellsMistakes: Bool { device.reportsMistakes }
    public var abilities: GPUAbilities { device.abilities }
    public var hasProducts: Bool { true }

    /// One after the other is as good: each job has all cores anyway.
    public mutating func concurrently(_ body: (inout CPUCommands) throws(GPUError) -> Void) throws(GPUError) { try body(&self) }
    public mutating func barrier() throws(GPUError) {}
    public mutating func copy(_ from: GPUArray<UInt8>, to: GPUArray<UInt8>) throws(GPUError) {
        guard from.count <= to.count else { throw .badHandle }
        if from.count > 0 { work.append(.copy(from, to)) }
    }

    public mutating func draw(into targets: GPUTargets, _ body: (inout CPUDrawing) throws(GPUError) -> Void) throws(GPUError) { throw .unavailable }
    public mutating func copy(_ from: GPUArray<UInt8>, bytesPerRow: Int, to texture: GPUTexture, level: Int, layer: Int) throws(GPUError) { throw .unavailable }
    public mutating func copy(_ texture: GPUTexture, level: Int, layer: Int, to: GPUArray<UInt8>, bytesPerRow: Int) throws(GPUError) { throw .unavailable }
    public mutating func makeLevels(of texture: GPUTexture) throws(GPUError) { throw .unavailable }
}
/// There is none: a processor doesn't paint here.
public struct CPUDrawing: GPUDrawing {
    private init() {}
    public mutating func draw(_ draw: borrowing GPUDraw) throws(GPUError) { throw .unavailable }
    public mutating func clip(x: Int, y: Int, width: Int, height: Int) {}
    public mutating func viewport(x: Float, y: Float, width: Float, height: Float) {}
}
