// GPU/Device.swift
// What every GPU can do.

public import Shaders
import _Concurrency

/// A GPU.
///
/// Write what works with any of them for `some GPUDevice`: calls are resolved when the program is compiled, also in Embedded Swift.
public protocol GPUDevice: AnyObject {
    associatedtype Commands: GPUCommands

    /// What this one can do and others can't.
    var abilities: GPUAbilities { get }

    // MARK: Memory

    /// What is in it is left from before.
    func makeArray<T>(of type: T.Type, count: Int) throws(GPUError) -> GPUArray<T>
    /// Copies bytes into an array. The GPU must not be reading them.
    func write(_ bytes: RawSpan, to array: GPUArray<UInt8>) throws(GPUError)
    /// Copies bytes out of an array. Wait for what writes them first.
    func read(_ array: GPUArray<UInt8>, into bytes: inout MutableRawSpan) throws(GPUError)
    /// Copies bytes to the GPU for what is submitted next. Nobody has to give them back: the memory is used again when the GPU is done with it.
    func temporary(_ bytes: RawSpan) throws(GPUError) -> GPUArray<UInt8>
    /// Room for the same, which the program fills before it submits.
    func temporary(byteCount: Int) throws(GPUError) -> GPUArray<UInt8>
    /// Reads or changes values where they are, without a copy. The GPU must not be working with them.
    func withContents<T: ConvertibleFromBytes & ConvertibleToBytes, Result>(of array: GPUArray<T>, _ body: (inout MutableSpan<T>) -> Result) throws(GPUError) -> Result
    /// A file as an array that can only be read. Nothing is copied: parts of it come into memory when somebody looks at them, and the system can let go of them again.
    func makeArray(mapping path: String) throws(GPUError) -> GPUArray<UInt8>
    /// Gives an array back, or all that it is a part of. If the GPU still works with it, this happens as soon as it doesn't.
    func release<T>(_ array: GPUArray<T>)

    // MARK: Pictures

    func makeTexture(_ descriptor: GPUTextureDescriptor) throws(GPUError) -> GPUTexture
    /// A flat texture whose pixels are the bytes of an array, row after row. Nothing is copied: whoever changes the array changes the picture.
    ///
    /// It is for what changes all the time, such as a film: to write into it takes the processor a sixth of the time, and to draw from it the GPU is as quick as from a texture of its own. A job that writes the array and one that reads the picture don't
    /// know of each other, so put a `barrier()` between them.
    /// - Parameter bytesPerRow: How far one row is from the next: a multiple of ``rowAlignment``, and the array begins at one.
    func makeTexture(_ descriptor: GPUTextureDescriptor, in array: GPUArray<UInt8>, bytesPerRow: Int) throws(GPUError) -> GPUTexture
    /// What the bytes of a row are a multiple of, if an array is to be a picture: 16, and 256 in simulators.
    var rowAlignment: Int { get }
    /// Replaces part of a texture with rows of pixels that start `bytesPerRow` apart.
    func write(_ pixels: RawSpan, bytesPerRow: Int, to texture: GPUTexture, x: Int, y: Int, width: Int, height: Int) throws(GPUError)
    /// All pixels, row by row. Wait for what draws them first.
    func pixels(of texture: GPUTexture) throws(GPUError) -> [UInt8]
    /// Gives a texture back, as soon as the GPU doesn't work with it any more.
    func release(_ texture: GPUTexture)
    /// The same description gives the same sampler, so there is nothing to give back.
    func makeSampler(_ descriptor: GPUSamplerDescriptor) throws(GPUError) -> GPUSampler

    // MARK: Shaders

    func makePipeline(_ descriptor: GPUPipelineDescriptor) throws(GPUError) -> GPUPipeline
    func makeKernel(_ descriptor: GPUKernelDescriptor) throws(GPUError) -> GPUKernel
    /// Functions of which the shaders of a kernel choose by number, in this order. The kernel has to have been made with them.
    func makeFunctions<Given: Parts, Result: ShaderValue>(_ functions: [ShaderFunction<Given, Result>], for kernel: GPUKernel) throws(GPUError) -> GPUFunctions<Given, Result>
    /// The same for the pixels of a pipeline.
    func makeFunctions<Given: Parts, Result: ShaderValue>(_ functions: [ShaderFunction<Given, Result>], for pipeline: GPUPipeline) throws(GPUError) -> GPUFunctions<Given, Result>
    func release<Given: Parts, Result: ShaderValue>(_ functions: GPUFunctions<Given, Result>)

    // MARK: Work

    /// Another queue, for work that needn't wait for what is in the others. There can be eight. They aren't given back.
    func makeQueue() throws(GPUError) -> GPUQueue
    /// Records work, hands it over and returns at once. It runs after everything that was submitted to the same queue before, and sees all that it has written.
    /// - Parameter after: What it waits for in other queues. Nobody else makes sure that their results are there.
    @discardableResult
    func submit(on queue: GPUQueue, after: [GPUTicket], _ record: (inout Commands) throws(GPUError) -> Void) throws(GPUError) -> GPUTicket
    /// Blocks the thread until the GPU gets there.
    func wait(for ticket: GPUTicket) throws(GPUError)
    /// Blocks the thread until the GPU has nothing left to do. If something went wrong, those who wait for it are still told.
    func waitUntilIdle()
    /// Suspends the task until the GPU gets there.
    func finish(_ ticket: GPUTicket) async throws(GPUError)
    /// How many seconds the GPU worked on what was done last.
    var lastDuration: Double { get }
}

/// Takes down what a GPU is to do.
///
/// Everything sees what was written before it, unless it is done `concurrently`:
///
///     try gpu.submit { c throws(GPUError) in
///         try c.concurrently { c throws(GPUError) in
///             try c.run(blur, count: n, red)       // these two at the same time
///             try c.run(blur, count: n, green)
///         }
///         try c.run(mix, count: n, red, green)      // and this one afterwards
///     }
public protocol GPUCommands {
    associatedtype Drawing: GPUDrawing

    /// Runs a shader as often as `count` says.
    mutating func run(_ kernel: GPUKernel, count: GPUCount, _ arguments: borrowing GPUArguments) throws(GPUError)
    /// Jobs that don't need each other's results. The GPU does as many at a time as it can.
    mutating func concurrently(_ body: (inout Self) throws(GPUError) -> Void) throws(GPUError)
    /// What comes after this sees what was written before it. Only needed inside of `concurrently`.
    mutating func barrier() throws(GPUError)
    /// Draws into textures.
    mutating func draw(into targets: GPUTargets, _ body: (inout Drawing) throws(GPUError) -> Void) throws(GPUError)
    /// Copies as much as there is in `from`.
    mutating func copy(_ from: GPUArray<UInt8>, to: GPUArray<UInt8>) throws(GPUError)
    /// Fills one level and layer of a texture with rows of pixels that start `bytesPerRow` apart.
    mutating func copy(_ from: GPUArray<UInt8>, bytesPerRow: Int, to texture: GPUTexture, level: Int, layer: Int) throws(GPUError)
    /// Takes the pixels of one level and layer out of a texture.
    mutating func copy(_ texture: GPUTexture, level: Int, layer: Int, to: GPUArray<UInt8>, bytesPerRow: Int) throws(GPUError)
    /// Makes the smaller levels of a texture from its first one.
    mutating func makeLevels(of texture: GPUTexture) throws(GPUError)

    /// Room for what is between two jobs. It is there until all that is taken down here is done, or for as long as somebody wants it, and then `giveBack` is for it.
    func room(byteCount: Int, stays: Bool) throws(GPUError) -> GPUArray<UInt8>
    var giveBack: (GPUArray<UInt8>) -> Void { get }
    /// The kernel of a shader that was just written down. One that was made of the same shader before is taken again.
    func kernel(of shader: Shader) throws(GPUError) -> GPUKernel
    /// The same kernel with changes beside its values, or nil if nothing changes: see ``GPUFollowedShader``, which does all of it.
    func following(_ kernel: GPUKernel, _ isFollowed: (GPUFollowed.Place) -> Bool) throws(GPUError) -> GPUFollowed?
    /// Whether shaders are to tell of an index that there isn't.
    var tellsMistakes: Bool { get }
    /// What the device can do that not every one can.
    var abilities: GPUAbilities { get }
    /// Whether ``GPUWork/multiply(_:_:into:rows:inner:columns:matrices:)`` is the best way to multiply.
    var hasProducts: Bool { get }
}
/// Takes down what one pass draws.
public protocol GPUDrawing {
    /// Goes over everything before it.
    mutating func draw(_ draw: borrowing GPUDraw) throws(GPUError)
    /// Leaves out what later draws would paint outside of a rectangle, in pixels.
    mutating func clip(x: Int, y: Int, width: Int, height: Int)
    /// Where what comes now goes, in pixels. At first that is everywhere.
    mutating func viewport(x: Float, y: Float, width: Float, height: Float)
}

extension GPUCommands {
    public var abilities: GPUAbilities { [] }
    public var hasProducts: Bool { false }
    public func kernel(of shader: Shader) throws(GPUError) -> GPUKernel { throw .unavailable }
    public func following(_ kernel: GPUKernel, _ isFollowed: (GPUFollowed.Place) -> Bool) throws(GPUError) -> GPUFollowed? { throw .unavailable }
    public func room(byteCount: Int, stays: Bool) throws(GPUError) -> GPUArray<UInt8> { throw .unavailable }
    public var giveBack: (GPUArray<UInt8>) -> Void { { _ in } }
    public var tellsMistakes: Bool { false }

    @inlinable public mutating func run(_ job: borrowing GPUJob) throws(GPUError) { try run(job.kernel, count: job.count, job.arguments) }
    /// Runs a shader `count` times with up to eight arguments.
    @inlinable public mutating func run<A: GPUValue, B: GPUValue, C: GPUValue, D: GPUValue, E: GPUValue, F: GPUValue, G: GPUValue, H: GPUValue>(
        _ kernel: GPUKernel, count: Int,
        _ a: A, _ b: B = GPUNothing(), _ c: C = GPUNothing(), _ d: D = GPUNothing(), _ e: E = GPUNothing(), _ f: F = GPUNothing(), _ g: G = GPUNothing(), _ h: H = GPUNothing()
    ) throws(GPUError) { try run(kernel, count: .exactly(SIMD3(count, 1, 1)), GPUArguments(a, b, c, d, e, f, g, h)) }
    /// Runs a shader for every place of a grid.
    @inlinable public mutating func run<A: GPUValue, B: GPUValue, C: GPUValue, D: GPUValue, E: GPUValue, F: GPUValue, G: GPUValue, H: GPUValue>(
        _ kernel: GPUKernel, width: Int, height: Int,
        _ a: A, _ b: B = GPUNothing(), _ c: C = GPUNothing(), _ d: D = GPUNothing(), _ e: E = GPUNothing(), _ f: F = GPUNothing(), _ g: G = GPUNothing(), _ h: H = GPUNothing()
    ) throws(GPUError) { try run(kernel, count: .exactly(SIMD3(width, height, 1)), GPUArguments(a, b, c, d, e, f, g, h)) }

    /// Draws into a texture.
    /// - Parameter clearColor: What the texture is filled with first. `nil` keeps what is there.
    @inlinable public mutating func draw(into target: GPUTexture, clearColor: SIMD4<Float>?, _ body: (inout Drawing) throws(GPUError) -> Void) throws(GPUError) {
        try draw(into: GPUTargets(target, clearColor: clearColor), body)
    }
    @inlinable public mutating func copy(_ from: GPUArray<UInt8>, bytesPerRow: Int, to texture: GPUTexture) throws(GPUError) { try copy(from, bytesPerRow: bytesPerRow, to: texture, level: 0, layer: 0) }
    @inlinable public mutating func copy(_ texture: GPUTexture, to: GPUArray<UInt8>, bytesPerRow: Int) throws(GPUError) { try copy(texture, level: 0, layer: 0, to: to, bytesPerRow: bytesPerRow) }
    @inlinable public mutating func draw(_ pass: GPUPass) throws(GPUError) {
        try draw(into: pass.target, clearColor: pass.clearColor) { d throws(GPUError) in for one in pass.draws { try d.draw(one) } }
    }
    @inlinable public mutating func copy<T>(_ from: GPUArray<T>, to: GPUArray<T>) throws(GPUError) { try copy(from.bound(to: UInt8.self), to: to.bound(to: UInt8.self)) }
}

extension GPUDevice {
    // MARK: Memory

    /// An array with these values.
    @inlinable public func makeArray<T: ConvertibleToBytes>(_ values: Span<T>) throws(GPUError) -> GPUArray<T> {
        let a = try makeArray(of: T.self, count: values.count)
        try write(values, to: a)
        return a
    }
    @inlinable public func makeArray<T: ConvertibleToBytes>(_ values: [T]) throws(GPUError) -> GPUArray<T> { try makeArray(values.span) }
    /// Copies values to the start of an array.
    @inlinable public func write<T: ConvertibleToBytes>(_ values: Span<T>, to array: GPUArray<T>) throws(GPUError) { try write(values.bytes, to: array.bound(to: UInt8.self)) }
    @inlinable public func write<T: ConvertibleToBytes>(_ values: [T], to array: GPUArray<T>) throws(GPUError) { try write(values.span, to: array) }
    /// Copies values for what is submitted next. Nobody has to give them back.
    @inlinable public func temporary<T: ConvertibleToBytes>(_ values: Span<T>) throws(GPUError) -> GPUArray<T> { try temporary(values.bytes).bound(to: T.self) }
    /// Everything in an array. Wait for what writes it first.
    @inlinable public func values<T: ConvertibleFromBytes & ConvertibleToBytes>(of array: GPUArray<T>, repeating zero: T) throws(GPUError) -> [T] {
        var all = [T](repeating: zero, count: array.count)
        var span = all.mutableSpan, bytes = span.mutableBytes
        try read(array.bound(to: UInt8.self), into: &bytes)
        return all
    }
    @inlinable public func values<T: ConvertibleFromBytes & ConvertibleToBytes & ExpressibleByIntegerLiteral>(of array: GPUArray<T>) throws(GPUError) -> [T] { try values(of: array, repeating: 0) }

    // Structs that are `@Storable` are written and read field by field.

    @_disfavoredOverload @inlinable public func makeArray<T: Storable>(_ values: Span<T>) throws(GPUError) -> GPUArray<T> {
        let a = try makeArray(of: T.self, count: values.count)
        try write(values, to: a)
        return a
    }
    @_disfavoredOverload @inlinable public func makeArray<T: Storable>(_ values: [T]) throws(GPUError) -> GPUArray<T> { try makeArray(values.span) }
    @_disfavoredOverload @inlinable public func write<T: Storable>(_ values: Span<T>, to array: GPUArray<T>) throws(GPUError) {
        guard values.count <= array.count else { throw .badHandle }
        try withContents(of: array.bound(to: UInt8.self)) { all in
            var bytes = all.mutableBytes
            for i in values.indices { values[i].store(into: &bytes, at: i &* MemoryLayout<T>.stride) }
        }
    }
    @_disfavoredOverload @inlinable public func write<T: Storable>(_ values: [T], to array: GPUArray<T>) throws(GPUError) { try write(values.span, to: array) }
    @_disfavoredOverload @inlinable public func temporary<T: Storable>(_ values: Span<T>) throws(GPUError) -> GPUArray<T> {
        let a = try temporary(byteCount: values.count &* MemoryLayout<T>.stride).bound(to: T.self)
        try write(values, to: a)
        return a
    }
    @_disfavoredOverload @inlinable public func values<T: Storable>(of array: GPUArray<T>) throws(GPUError) -> [T] {
        try withContents(of: array.bound(to: UInt8.self)) { all in
            let values = all.span, bytes = values.bytes
            var out: [T] = []
            out.reserveCapacity(array.count)
            for i in array.indices { out.append(T(from: bytes, at: i &* MemoryLayout<T>.stride)) }
            return out
        }
    }

    @inlinable public func write(_ pixels: Span<UInt8>, bytesPerRow: Int, to texture: GPUTexture, x: Int, y: Int, width: Int, height: Int) throws(GPUError) {
        try write(pixels.bytes, bytesPerRow: bytesPerRow, to: texture, x: x, y: y, width: width, height: height)
    }

    /// Copies rows of bytes into an array, in which they may lie closer together or farther apart. If they don't, all go at once.
    public func write(_ rows: RawSpan, bytesPerRow: Int, to array: GPUArray<UInt8>, bytesPerRow step: Int) throws(GPUError) {
        if bytesPerRow == step { return try write(rows, to: array) }
        precondition(bytesPerRow > 0 && step > 0, "there is something in a row")
        for (r, from) in stride(from: 0, to: rows.byteCount, by: bytesPerRow).enumerated() { try write(rows.extracting(from..<min(from + min(bytesPerRow, step), rows.byteCount)), to: array[(r * step)...]) }
    }

    /// - Parameter isWritable: Whether kernels write into it. The GPU then keeps it in a way that takes a little longer to read.
    @inlinable public func makeTexture(width: Int, height: Int, format: GPUPixelFormat, isWritable: Bool = false) throws(GPUError) -> GPUTexture {
        try makeTexture(GPUTextureDescriptor(width: width, height: height, format: format, isWritable: isWritable))
    }

    @inlinable public func makeKernel(_ shader: Shader) throws(GPUError) -> GPUKernel { try makeKernel(GPUKernelDescriptor(shader)) }

    // MARK: Work

    /// Records work, hands it over and returns at once. It runs after everything that was submitted this way before, and sees all that it has written.
    @discardableResult
    @inlinable public func submit(_ record: (inout Commands) throws(GPUError) -> Void) throws(GPUError) -> GPUTicket { try submit(on: .first, after: [], record) }
    /// Work that waits only for what is in the same queue.
    @discardableResult
    @inlinable public func submit(on queue: GPUQueue, _ record: (inout Commands) throws(GPUError) -> Void) throws(GPUError) -> GPUTicket { try submit(on: queue, after: [], record) }
    /// Passes in this order.
    @discardableResult
    public func submit(_ passes: [GPUPass]) throws(GPUError) -> GPUTicket { try submit { c throws(GPUError) in for p in passes { try c.draw(p) } } }
    /// Runs a job, and suspends the task until its results are there.
    ///
    /// A trip to the GPU and back takes about 0.15 ms, however little there is to do. Loops that take less are better done here.
    public func run(_ job: GPUJob) async throws(GPUError) { try await finish(submit { c throws(GPUError) in try c.run(job) }) }
    @inlinable public func run<A: GPUValue, B: GPUValue, C: GPUValue, D: GPUValue, E: GPUValue, F: GPUValue, G: GPUValue, H: GPUValue>(
        _ kernel: GPUKernel, count: Int,
        _ a: A, _ b: B = GPUNothing(), _ c: C = GPUNothing(), _ d: D = GPUNothing(), _ e: E = GPUNothing(), _ f: F = GPUNothing(), _ g: G = GPUNothing(), _ h: H = GPUNothing()
    ) async throws(GPUError) { try await finish(submit { k throws(GPUError) in try k.run(kernel, count: count, a, b, c, d, e, f, g, h) }) }
    /// Draws into a texture, waits for it, and returns its pixels.
    public func render(_ draws: [GPUDraw], to target: GPUTexture, clearColor: SIMD4<Float>) throws(GPUError) -> [UInt8] {
        try wait(for: submit([GPUPass(target: target, clearColor: clearColor, draws: draws)]))
        return try pixels(of: target)
    }
}
