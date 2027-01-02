// GPU/Ownership.swift
// Memory with one owner, and work whose order follows from what it reads and writes.

public import Shaders

/// An array on the GPU that is given back when nobody has it any more.
///
/// There is always one owner, and only who may change it can have the GPU write to it: anything else doesn't compile. Whoever asks for its values while the GPU
/// works waits until it has nothing left to do, so nobody reads what isn't there yet.
public struct GPUUniqueArray<Element, Device: GPUDevice>: ~Copyable {
    @usableFromInline let device: Device
    /// The same memory as a handle, for `submit`, where you see to the order and to who reads what.
    public let array: GPUArray<Element>

    /// What is in it is left from before.
    @inlinable public init(count: Int, on device: Device) throws(GPUError) { array = try device.makeArray(of: Element.self, count: count); self.device = device }
    /// Takes over an array that nobody else may give back.
    @inlinable public init(_ array: GPUArray<Element>, of device: Device) { self.array = array; self.device = device }
    deinit { device.release(array) }

    @inlinable public var count: Int { array.count }
    @inlinable public var indices: Range<Int> { 0..<array.count }
}
extension GPUUniqueArray where Element: ConvertibleFromBytes & ConvertibleToBytes {
    @inlinable public init(_ values: Span<Element>, on device: Device) throws(GPUError) { self.init(try device.makeArray(values), of: device) }
    @inlinable public init(_ values: [Element], on device: Device) throws(GPUError) { self.init(try device.makeArray(values), of: device) }
    /// Reads the values where they are, without a copy.
    @inlinable public borrowing func withSpan<Result>(_ body: (Span<Element>) -> Result) throws(GPUError) -> Result {
        device.waitUntilIdle()
        return try device.withContents(of: array) { body($0.span) }
    }
    /// Changes the values where they are, without a copy.
    @inlinable public mutating func withMutableSpan<Result>(_ body: (inout MutableSpan<Element>) -> Result) throws(GPUError) -> Result {
        device.waitUntilIdle()
        return try device.withContents(of: array, body)
    }
    /// A copy of all values.
    public borrowing func values() throws(GPUError) -> [Element] { try withSpan { s in s.indices.map { s[$0] } } }
}

extension GPUUniqueArray where Element: Storable {
    @_disfavoredOverload @inlinable public init(_ values: Span<Element>, on device: Device) throws(GPUError) { self.init(try device.makeArray(values), of: device) }
    @_disfavoredOverload @inlinable public init(_ values: [Element], on device: Device) throws(GPUError) { self.init(try device.makeArray(values), of: device) }
    @_disfavoredOverload public borrowing func values() throws(GPUError) -> [Element] { device.waitUntilIdle(); return try device.values(of: array) }
}

/// A texture that is given back when nobody has it any more. See ``GPUUniqueArray``.
public struct GPUUniqueTexture<Device: GPUDevice>: ~Copyable {
    @usableFromInline let device: Device
    /// The same texture as a handle, for `submit`.
    public let texture: GPUTexture
    @inlinable public init(_ descriptor: GPUTextureDescriptor, on device: Device) throws(GPUError) { texture = try device.makeTexture(descriptor); self.device = device }
    @inlinable public init(_ texture: GPUTexture, of device: Device) { self.texture = texture; self.device = device }
    deinit { device.release(texture) }
    @inlinable public borrowing func pixels() throws(GPUError) -> [UInt8] { device.waitUntilIdle(); return try device.pixels(of: texture) }
}

/// What a job gets, in the order in which its shader asks for it, and what it does with it.
public struct GPUAccess: ~Copyable {
    @usableFromInline var arguments = GPUArguments()
    @usableFromInline var uses = GPUUses()
    @inlinable public init() {}

    @inlinable public mutating func value(_ value: some GPUValue) { arguments.append(value) }
    @inlinable public mutating func reads<T, D: GPUDevice>(_ a: borrowing GPUUniqueArray<T, D>) { reads(a.array) }
    @inlinable public mutating func writes<T, D: GPUDevice>(_ a: inout GPUUniqueArray<T, D>) { writes(a.array) }
    /// A part of an array. Jobs that write to parts of one array that don't overlap run at the same time.
    @inlinable public mutating func reads<T, D: GPUDevice>(_ a: borrowing GPUUniqueArray<T, D>, _ part: some RangeExpression<Int>) { reads(a.array[part]) }
    @inlinable public mutating func writes<T, D: GPUDevice>(_ a: inout GPUUniqueArray<T, D>, _ part: some RangeExpression<Int>) { writes(a.array[part]) }
    @inlinable public mutating func reads<D: GPUDevice>(_ t: borrowing GPUUniqueTexture<D>) { reads(t.texture) }
    @inlinable public mutating func writes<D: GPUDevice>(_ t: inout GPUUniqueTexture<D>) { writes(t.texture) }

    /// The same with handles, which nobody keeps from being used elsewhere.
    @inlinable public mutating func reads<T>(_ a: GPUArray<T>) { arguments.append(reading: a); uses.add(GPUUses.One(a, writes: false)) }
    @inlinable public mutating func writes<T>(_ a: GPUArray<T>) { arguments.append(a); uses.add(GPUUses.One(a, writes: true)) }
    @inlinable public mutating func reads(_ t: GPUTexture) { arguments.append(reading: t); uses.add(GPUUses.One(t, writes: false)) }
    @inlinable public mutating func writes(_ t: GPUTexture) { arguments.append(t); uses.add(GPUUses.One(t, writes: true)) }
    /// Something that has more to it than the array in which it is.
    @inlinable public mutating func use<T>(_ value: some GPUValue, of a: GPUArray<T>, writes: Bool) { if writes { arguments.append(value) } else { arguments.append(reading: value) }; uses.add(GPUUses.One(a, writes: writes)) }
}
extension GPUDrawing {
    /// Draws with arguments that say what they are for. What a pass draws only waits for what was there before the pass.
    @inlinable public mutating func draw(_ pipeline: GPUPipeline, _ shape: GPUDraw.Shape = .triangleStrip, vertexCount: Int = 4, instanceCount: Int = 1, depth: GPUDepth = .ignored, _ arguments: (inout GPUAccess) -> Void) throws(GPUError) {
        var access = GPUAccess()
        arguments(&access)
        var one = GPUDraw(pipeline, shape, vertexCount: vertexCount, instanceCount: instanceCount, access.arguments)
        one.depth = depth
        try draw(one)
    }
}

/// A job with memory that has an owner, and what it does with it.
public struct GPUOwnedJob: ~Copyable {
    public let kernel: GPUKernel, count: GPUCount, access: GPUAccess
    @inlinable public init(_ kernel: GPUKernel, count: GPUCount, _ access: consuming GPUAccess) { self.kernel = kernel; self.count = count; self.access = access }
}

/// Who reads and writes what since everybody waited last.
@usableFromInline struct GPUUses: BitwiseCopyable {
    @usableFromInline struct One: BitwiseCopyable {
        /// Arrays by their number, and textures by theirs above it.
        @usableFromInline var id: UInt64, start: Int, end: Int, writes: Bool
        @inlinable init<T>(_ a: GPUArray<T>, writes: Bool) { id = UInt64(a.id); start = a.byteOffset; end = a.byteOffset &+ a.byteCount; self.writes = writes }
        @inlinable init(_ t: GPUTexture, writes: Bool) { id = UInt64(t.id) | 1 << 32; start = 0; end = 1; self.writes = writes }
        @inlinable init() { id = .max; start = 0; end = 0; writes = false }
        @inlinable func disturbs(_ o: One) -> Bool { id == o.id && (writes || o.writes) && start < o.end && o.start < end }
    }
    @usableFromInline var all = InlineArray<24, One>(repeating: One()), count = 0, isFull = false
    @inlinable init() {}
    @inlinable mutating func add(_ one: One) { if count < 24 { all[count] = one; count &+= 1 } else { isFull = true } }

    /// Whether one job reads what it writes, each thread while others do.
    @inlinable var disturbsItself: Bool {
        for i in 0..<count where all[i].writes { for k in 0..<count where k != i && all[k].disturbs(all[i]) { return true } }
        return false
    }
    /// Adds those of one job. Returns whether it has to wait for what is there, which is forgotten then.
    @inlinable mutating func meet(_ job: GPUUses) -> Bool {
        let isFirst = count == 0 && !isFull
        var waits = !isFirst && (isFull || job.isFull || count &+ job.count > 24)
        var i = 0
        while !waits, i < job.count {
            for k in 0..<count where all[k].disturbs(job.all[i]) { waits = true; break }
            i &+= 1
        }
        if waits || isFirst { count = 0; isFull = job.isFull }
        for k in 0..<job.count { add(job.all[k]) }
        return waits
    }
}

/// Takes down work whose order follows from what it says about itself.
///
/// A job waits for those before it that write what it reads, or read what it writes. All others run at the same time, without anybody having to say so.
public struct GPUWork<Commands: GPUCommands>: ~Copyable {
    /// For what this can't do. Say `barrier()` where its order matters.
    public var commands: Commands
    @usableFromInline var uses = GPUUses()
    /// Where jobs go that aren't to be done now.
    @usableFromInline var planned: GPUPlan? = nil
    @usableFromInline var scratch = Scratch()
    /// In which directions arrays go, if somebody wants to know what that changes.
    @usableFromInline var directions: GPUDirections? = nil
    @inlinable init(_ commands: Commands) { self.commands = commands }

    /// A job of a kernel that was made from a struct. See ``Kernel(group:precise:)``.
    @inlinable public mutating func run(_ job: borrowing GPUOwnedJob) throws(GPUError) { try run(job.kernel, count: job.count, job.access) }
    /// - Parameter arguments: Says what the job gets, in the order in which the shader asks for it.
    @inlinable public mutating func run(_ kernel: GPUKernel, count: GPUCount, _ arguments: (inout GPUAccess) -> Void) throws(GPUError) {
        var access = GPUAccess()
        arguments(&access)
        try run(kernel, count: count, access)
    }
    @inlinable mutating func run(_ kernel: GPUKernel, count: GPUCount, _ access: borrowing GPUAccess) throws(GPUError) {
        var all = access.uses
        if all.disturbsItself { throw .badArguments("A job can't read the same memory that it writes. Where each thread only changes its own, have it share the array.") }
        if case .found(let a) = count { all.add(GPUUses.One(a, writes: false)) }
        try run(kernel, count: count, access.arguments, all)
    }
    @inlinable mutating func run(_ kernel: GPUKernel, count: GPUCount, _ arguments: borrowing GPUArguments, _ all: GPUUses) throws(GPUError) {
        if directions != nil { return try follow(kernel, count: count, arguments, all) }
        if planned != nil { planned!.jobs.append(GPUPlan.One(kernel: kernel, count: count, arguments: copy arguments, uses: all)); return }
        if uses.meet(all) { try commands.barrier() }
        try commands.run(kernel, count: count, arguments)
    }
    @inlinable func onlyJobs() throws(GPUError) { if planned != nil || directions != nil { throw .badArguments("Only jobs can be \(planned != nil ? "in a plan" : "followed").") } }
    @inlinable public mutating func run(_ kernel: GPUKernel, count: Int, _ arguments: (inout GPUAccess) -> Void) throws(GPUError) {
        try run(kernel, count: .exactly(SIMD3(count, 1, 1)), arguments)
    }
    @inlinable public mutating func run(_ kernel: GPUKernel, width: Int, height: Int, _ arguments: (inout GPUAccess) -> Void) throws(GPUError) {
        try run(kernel, count: .exactly(SIMD3(width, height, 1)), arguments)
    }
    /// Something that waits for everything before it, and that everything after it waits for.
    @inlinable public mutating func alone(_ body: (inout Commands) throws(GPUError) -> Void) throws(GPUError) { try onlyJobs(); try commands.barrier(); try body(&commands); try commands.barrier(); uses = GPUUses() }
    /// Draws into a texture, after all that was taken down before.
    @inlinable public mutating func draw<D: GPUDevice>(into target: inout GPUUniqueTexture<D>, clearColor: SIMD4<Float>? = nil, _ body: (inout Commands.Drawing) throws(GPUError) -> Void) throws(GPUError) {
        try draw(into: GPUTargets(target.texture, clearColor: clearColor), body)
    }
    @inlinable public mutating func draw(into targets: GPUTargets, _ body: (inout Commands.Drawing) throws(GPUError) -> Void) throws(GPUError) {
        try onlyJobs()
        // Passes wait by themselves, and so do jobs after them.
        uses = GPUUses()
        try commands.draw(into: targets, body)
    }
}

extension GPUDevice {
    /// Takes down work, has the GPU do it, and suspends the task until it is done.
    ///
    ///     var smooth = try GPUUniqueArray<Float, _>(count: n, on: gpu), light = try GPUUniqueArray<Float, _>(count: n, on: gpu)
    ///     try await gpu.perform { work throws(GPUError) in
    ///         try work.run(blur, count: n) { $0.reads(picture); $0.writes(&smooth) }
    ///         try work.run(brighten, count: n) { $0.reads(picture); $0.writes(&light); $0.value(Float(2)) }    // at the same time
    ///         try work.run(mix, count: n) { $0.reads(smooth); $0.reads(light); $0.writes(&result) }            // after both
    ///     }
    ///     let all = try result.values()
    ///
    /// - Parameter meanwhile: What the program does while the GPU works. If it asks for the values of an array, it waits for the GPU first.
    @inlinable public func perform(_ record: (inout GPUWork<Commands>) throws(GPUError) -> Void, meanwhile: () -> Void = {}) async throws(GPUError) {
        let ticket = try start(record)
        meanwhile()
        try await finish(ticket)
    }
    /// The same for code that isn't `async`: blocks the thread until the GPU is done.
    @inlinable public func performAndWait(_ record: (inout GPUWork<Commands>) throws(GPUError) -> Void, meanwhile: () -> Void = {}) throws(GPUError) {
        let ticket = try start(record)
        meanwhile()
        try wait(for: ticket)
    }
    /// The same without waiting: gives a ticket to wait for. So there is work for the GPU already when it is done with what it has.
    ///
    ///     let first = try gpu.start(step), second = try gpu.start(step)
    ///     try await gpu.finish(first)                     // what it made can be read, while the GPU is at the second
    @inlinable public func start(_ record: (inout GPUWork<Commands>) throws(GPUError) -> Void) throws(GPUError) -> GPUTicket {
        try submit { c throws(GPUError) in
            try c.concurrently { c throws(GPUError) in
                var work = GPUWork(c)
                do throws(GPUError) { try record(&work) } catch { c = work.commands; throw error }
                c = work.commands
            }
        }
    }
}
