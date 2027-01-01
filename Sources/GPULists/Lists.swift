// GPULists/Lists.swift
// Work that the GPU decides on by itself: a kernel writes draws or jobs into a list, and the GPU does them without asking the program.

public import GPU
public import ShaderCommands
import Shaders

/// Room for commands that shaders write: a `DrawList` or a `DispatchList` there.
public struct GPUList<Kind: CommandKind>: BitwiseCopyable, Sendable {
    public let id: UInt32, address: UInt64, count: Int
    /// Devices make them.
    @inlinable public init(id: UInt32, address: UInt64, count: Int) { self.id = id; self.address = address; self.count = count }
}
public typealias GPUDrawList = GPUList<Draws>
public typealias GPUJobList = GPUList<Dispatches>

/// What commands draw or compute with: a pipeline or a kernel that was made with `isForCommands`.
public struct GPUCommandPipeline<Kind: CommandKind>: BitwiseCopyable, Sendable { @usableFromInline let address: UInt64 }
extension GPUCommandPipeline<Draws> { public init(_ p: GPUPipeline) { precondition(p.address != 0, "the pipeline wasn't made for commands"); address = p.address } }
extension GPUCommandPipeline<Dispatches> { public init(_ k: GPUKernel) { precondition(k.address != 0, "the kernel wasn't made for commands"); address = k.address } }

extension GPUList: GPUValue { @inlinable public func append(to a: inout GPUArguments) { a.append(handle: address, of: CommandList<Kind>.handleType) } }
extension GPUCommandPipeline: GPUValue { @inlinable public func append(to a: inout GPUArguments) { a.append(handle: address, of: Pipeline<Kind>.handleType) } }
extension CommandList: GPUArgument { public typealias Given = GPUList<Kind> }
extension Pipeline: GPUArgument { public typealias Given = GPUCommandPipeline<Kind> }

/// A GPU whose shaders can write commands.
///
///     let draws = try gpu.makeList(of: Draws.self, count: things.count)
///     let given = try gpu.makeArguments(GPUArguments(things, camera), for: look)
///     try gpu.submit { c throws(GPUError) in
///         try c.run(cull(count: things.count, things: things, draws: draws, look: GPUCommandPipeline(look), given: given))
///         try c.draw(into: picture, clearColor: .zero) { d throws(GPUError) in try d.draw(draws) }
///     }
public protocol GPUListDevice: GPUDevice where Commands: GPUListCommands {
    func makeList<Kind: CommandKind>(of kind: Kind.Type, count: Int) throws(GPUError) -> GPUList<Kind>
    func release<Kind: CommandKind>(_ list: GPUList<Kind>)
    /// Arguments in memory, as a command gives them to its shaders. Throws if they aren't what the shaders want.
    func makeArguments(_ arguments: borrowing GPUArguments, for pipeline: GPUPipeline) throws(GPUError) -> GPUArray<UInt8>
    func makeArguments(_ arguments: borrowing GPUArguments, for kernel: GPUKernel) throws(GPUError) -> GPUArray<UInt8>
}
public protocol GPUListCommands: GPUCommands where Drawing: GPUListDrawing {
    /// Does the jobs that are in a part of a list. They don't wait for each other unless they say so.
    mutating func run(_ list: GPUJobList, _ part: Range<Int>) throws(GPUError)
}
public protocol GPUListDrawing: GPUDrawing {
    /// Draws what is in a part of a list, in order.
    mutating func draw(_ list: GPUDrawList, _ part: Range<Int>, depth: GPUDepth) throws(GPUError)
}
extension GPUListCommands { @inlinable public mutating func run(_ list: GPUJobList) throws(GPUError) { try run(list, 0..<list.count) } }
extension GPUListDrawing { @inlinable public mutating func draw(_ list: GPUDrawList, depth: GPUDepth = .ignored) throws(GPUError) { try draw(list, 0..<list.count, depth: depth) } }
