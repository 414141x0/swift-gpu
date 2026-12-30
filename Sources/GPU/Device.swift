// GPU/Device.swift
// What every GPU can do.

import _Concurrency

/// A GPU.
///
/// Write what works with any of them for `some GPUDevice`: calls are resolved when the program is compiled, also in Embedded Swift.
public protocol GPUDevice: AnyObject {
    associatedtype Commands: GPUCommands

    // MARK: Memory

    /// What is in it is left from before.
    func makeArray<T>(of type: T.Type, count: Int) throws(GPUError) -> GPUArray<T>
    /// Copies bytes into an array. The GPU must not be reading them.
    func write(_ bytes: RawSpan, to array: GPUArray<UInt8>) throws(GPUError)
    /// Copies bytes out of an array. Wait for what writes them first.
    func read(_ array: GPUArray<UInt8>, into bytes: inout MutableRawSpan) throws(GPUError)
    /// Copies bytes to the GPU for what is submitted next. Nobody has to give them back: the memory is used again when the GPU is done with it.
    /// - Returns: A place that is a multiple of 16.
    func temporary(_ bytes: RawSpan) throws(GPUError) -> GPUPointer<UInt8>
    /// Gives an array back, or all that it is a part of. If the GPU still works with it, this happens as soon as it doesn't.
    func release<T>(_ array: GPUArray<T>)

    // MARK: Pictures

    /// - Parameter isWritable: Whether kernels write into it. The GPU then keeps it in a way that takes a little longer to read.
    func makeTexture(width: Int, height: Int, format: GPUPixelFormat, isWritable: Bool) throws(GPUError) -> GPUTexture
    /// Replaces part of a texture with rows of pixels that start `bytesPerRow` apart.
    func write(_ pixels: RawSpan, bytesPerRow: Int, to texture: GPUTexture, x: Int, y: Int, width: Int, height: Int) throws(GPUError)
    /// All pixels, row by row. Wait for what draws them first.
    func pixels(of texture: GPUTexture) throws(GPUError) -> [UInt8]
    /// Gives a texture back, as soon as the GPU doesn't work with it any more.
    func release(_ texture: GPUTexture)

    // MARK: Shaders

    func makePipeline(_ descriptor: GPUPipelineDescriptor) throws(GPUError) -> GPUPipeline
    /// - Parameters:
    ///   - source: In the language of the device.
    ///   - function: The name of a function in it that computes.
    func makeKernel(source: String, function: String) throws(GPUError) -> GPUKernel

    // MARK: Work

    /// Records work, hands it over and returns at once. It runs after everything submitted before, and sees all that it has written.
    @discardableResult
    func submit(_ record: (inout Commands) throws(GPUError) -> Void) throws(GPUError) -> GPUTicket
    /// Blocks the thread until the GPU gets there.
    func wait(for ticket: GPUTicket) throws(GPUError)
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
///             try c.run(GPUJob(blur, count: n, GPUArguments(red)))       // these two at the same time
///             try c.run(GPUJob(blur, count: n, GPUArguments(green)))
///         }
///         try c.run(GPUJob(mix, count: n, GPUArguments(red, green)))      // and this one afterwards
///     }
public protocol GPUCommands {
    associatedtype Drawing: GPUDrawing

    mutating func run(_ job: borrowing GPUJob) throws(GPUError)
    /// Jobs that don't need each other's results. The GPU does as many at a time as it can.
    mutating func concurrently(_ body: (inout Self) throws(GPUError) -> Void) throws(GPUError)
    /// Draws into a texture.
    /// - Parameter clearColor: What the texture is filled with first. `nil` keeps what is there.
    mutating func draw(into target: GPUTexture, clearColor: SIMD4<Float>?, _ body: (inout Drawing) throws(GPUError) -> Void) throws(GPUError)
    /// Copies as much as there is in `from`.
    mutating func copy(_ from: GPUArray<UInt8>, to: GPUArray<UInt8>) throws(GPUError)
}
/// Takes down what goes into one texture.
public protocol GPUDrawing {
    /// Goes over everything before it.
    mutating func draw(_ draw: borrowing GPUDraw) throws(GPUError)
    /// Leaves out what later draws would paint outside of a rectangle, in pixels.
    mutating func clip(x: Int, y: Int, width: Int, height: Int)
}

extension GPUCommands {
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
    /// Copies values to the start of an array.
    @inlinable public func write<T: ConvertibleToBytes>(_ values: Span<T>, to array: GPUArray<T>) throws(GPUError) { try write(values.bytes, to: array.bound(to: UInt8.self)) }
    /// Copies values for what is submitted next. Nobody has to give them back.
    @inlinable public func temporary<T: ConvertibleToBytes>(_ values: Span<T>) throws(GPUError) -> GPUPointer<T> { try temporary(values.bytes).bound(to: T.self) }
    /// Everything in an array. Wait for what writes it first.
    @inlinable public func values<T: ConvertibleFromBytes & ConvertibleToBytes>(of array: GPUArray<T>, repeating zero: T) throws(GPUError) -> [T] {
        var all = [T](repeating: zero, count: array.count)
        var span = all.mutableSpan, bytes = span.mutableBytes
        try read(array.bound(to: UInt8.self), into: &bytes)
        return all
    }
    @inlinable public func values<T: ConvertibleFromBytes & ConvertibleToBytes & ExpressibleByIntegerLiteral>(of array: GPUArray<T>) throws(GPUError) -> [T] { try values(of: array, repeating: 0) }

    @inlinable public func write(_ pixels: Span<UInt8>, bytesPerRow: Int, to texture: GPUTexture, x: Int, y: Int, width: Int, height: Int) throws(GPUError) {
        try write(pixels.bytes, bytesPerRow: bytesPerRow, to: texture, x: x, y: y, width: width, height: height)
    }

    @inlinable public func makeTexture(width: Int, height: Int, format: GPUPixelFormat) throws(GPUError) -> GPUTexture { try makeTexture(width: width, height: height, format: format, isWritable: false) }

    // MARK: Work

    /// Passes in this order.
    @discardableResult
    public func submit(_ passes: [GPUPass]) throws(GPUError) -> GPUTicket { try submit { c throws(GPUError) in for p in passes { try c.draw(p) } } }
    /// Runs a job, and suspends the task until its results are there.
    ///
    /// A trip to the GPU and back takes about 0.15 ms, however little there is to do. Loops that take less are better done here.
    public func run(_ job: GPUJob) async throws(GPUError) { try await finish(submit { c throws(GPUError) in try c.run(job) }) }
    /// Draws into a texture, waits for it, and returns its pixels.
    public func render(_ draws: [GPUDraw], to target: GPUTexture, clearColor: SIMD4<Float>) throws(GPUError) -> [UInt8] {
        try wait(for: submit([GPUPass(target: target, clearColor: clearColor, draws: draws)]))
        return try pixels(of: target)
    }
}
