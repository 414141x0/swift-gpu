// GPUMetal/Books.swift
// Who has what, and for how long.

#if canImport(Metal)
import CMetalBytes
import GPU
import Metal
import Synchronization

/// What handles stand for. A number is given out again, but never as the same handle: its upper bits count how often it was.
struct Table<Element> {
    private var slots: [(element: Element?, turn: UInt32)] = [], free: [Int] = []
    var all: some Sequence<Element> { slots.lazy.compactMap { $0.element } }

    mutating func insert(_ e: Element) -> UInt32 {
        if let i = free.popLast() { slots[i].element = e; return slots[i].turn << 20 | UInt32(i) }
        precondition(slots.count < 1 << 20, "too many of them")
        slots.append((e, 0))
        return UInt32(slots.count - 1)
    }
    mutating func remove(_ id: UInt32) -> Element? {
        let i = Int(id & 0xFFFFF)
        guard i < slots.count, slots[i].turn == id >> 20, let e = slots[i].element else { return nil }
        slots[i] = (nil, (slots[i].turn + 1) & 0x7FF)
        free.append(i)
        return e
    }
    func find(_ id: UInt32) throws(GPUError) -> Element {
        let i = Int(id & 0xFFFFF)
        guard i < slots.count, slots[i].turn == id >> 20, let e = slots[i].element else { throw .badHandle }
        return e
    }
}

/// How far the GPU is. It tells from a thread of its own.
final class Progress: Sendable {
    private struct State { var done: UInt64 = 0, failures: [UInt64] = [], duration = 0.0, waiting: [(ticket: UInt64, task: CheckedContinuation<Void, Never>)] = [] }
    private let state = Mutex(State())

    var done: UInt64 { state.withLock { $0.done } }
    var duration: Double { state.withLock { $0.duration } }
    /// Whether anything up to there went wrong that nobody was told of.
    func hasFailed(_ ticket: UInt64) -> Bool { state.withLock { s in let n = s.failures.count; s.failures.removeAll { $0 <= ticket }; return s.failures.count < n } }

    func arrive(at ticket: UInt64, _ isFine: Bool, _ duration: Double) {
        let ready = state.withLock { s in
            s.done = max(s.done, ticket); s.duration = duration
            if !isFine { s.failures.append(ticket) }
            let all = s.waiting.filter { $0.ticket <= ticket }
            if !all.isEmpty { s.waiting.removeAll { $0.ticket <= ticket } }
            return all
        }
        for r in ready { r.task.resume() }
    }
    func wait(until ticket: UInt64) async {
        await withCheckedContinuation { task in
            let isDone = state.withLock { s in
                if s.done >= ticket { return true }
                s.waiting.append((ticket, task))
                return false
            }
            if isDone { task.resume() }
        }
    }
}

/// Memory for what is only needed once: one thing after another in big buffers, which are used again when the GPU is done with them.
struct Temporaries {
    private var chunks: [(buffer: any MTLBuffer, ticket: UInt64)] = [], used = 0, isOpen = false
    var all: some Sequence<any MTLBuffer> { chunks.lazy.map { $0.buffer } }

    func fits(_ size: Int) -> Bool { isOpen && used + size <= chunks[chunks.count - 1].buffer.length }
    mutating func add(_ buffer: any MTLBuffer) { chunks.append((buffer, 0)); used = 0; isOpen = true }
    /// Takes the smallest one out that the GPU has finished with and that is large enough.
    mutating func reuse(_ size: Int, _ done: UInt64) -> (any MTLBuffer)? {
        let all = chunks.indices.filter { !(isOpen && $0 == chunks.count - 1) && chunks[$0].ticket <= done && chunks[$0].buffer.length >= size }
        guard let i = all.min(by: { chunks[$0].buffer.length < chunks[$1].buffer.length }) else { return nil }
        return chunks.remove(at: i).buffer
    }
    /// Room must have been made for it.
    mutating func take(_ bytes: RawSpan, _ size: Int, _ ticket: UInt64) -> GPUPointer<UInt8> {
        let last = chunks.count - 1, buffer = chunks[last].buffer, place = used
        precondition(metal_write(buffer, place, bytes))
        chunks[last].ticket = ticket; used += size
        return GPUPointer(rawValue: buffer.gpuAddress) + place
    }
    /// What comes now belongs to the next frame, which must not share a chunk that is given back earlier.
    mutating func submit() { if used > 0 { isOpen = false } }
}

final class Pipeline {
    let state: any MTLRenderPipelineState, wants: Wants
    /// How many threads groups have, if it makes meshes.
    let mesh: (threads: MTLSize, object: MTLSize)?
    init(_ state: any MTLRenderPipelineState, _ wants: Wants, _ d: GPUPipelineDescriptor) {
        self.state = state; self.wants = wants
        mesh = d.mesh.map { (MTLSize(width: max($0.meshThreads, 1), height: 1, depth: 1), MTLSize(width: max($0.objectThreads, 1), height: 1, depth: 1)) }
    }
}
final class Kernel {
    let state: any MTLComputePipelineState, wants: Wants
    /// How many threads the GPU runs at once, and how many can be in a group.
    let wide: Int, most: Int
    init(_ state: any MTLComputePipelineState, _ wants: Wants) { self.state = state; self.wants = wants; wide = state.threadExecutionWidth; most = state.maxTotalThreadsPerThreadgroup }
}

/// The arguments that a shader has declared.
struct Wants {
    private var shape: GPUShape?, size = 0
    private(set) var names = ""

    init(_ bindings: [any MTLBinding]) {
        for case let b as any MTLBufferBinding in bindings where b.index == 0 && b.isUsed {
            guard let s = b.bufferStructType else { continue }
            var all = GPUShape()
            names = "\(b.name): "
            add(s, &all)
            shape = all; size = b.bufferDataSize
            return
        }
    }
    private mutating func add(_ s: MTLStructType, _ all: inout GPUShape) {
        for m in s.members {
            names += "\(m.name) "
            add(m.dataType, m.structType(), m.arrayType(), m.pointerType(), &all)
            // Where a shader may write, it must have been given something to write to.
            if let access = m.pointerType()?.access ?? m.textureReferenceType()?.access, access != .readOnly { all.changeLast() }
        }
    }
    private mutating func add(_ type: MTLDataType, _ s: MTLStructType?, _ a: MTLArrayType?, _ p: MTLPointerType?, _ all: inout GPUShape) {
        if let s { return add(s, &all) }
        if let a { for _ in 0..<a.arrayLength { add(a.elementType, a.elementStructType(), a.element(), a.elementPointerType(), &all) }; return }
        // A pointer to bytes or to nothing in particular may be to anything.
        if type == .pointer { return all.append(.pointer, stride: p.map { $0.dataSize == 1 ? 0 : $0.dataSize } ?? 0) }
        all.append(Self.kind(type))
    }
    private static func kind(_ t: MTLDataType) -> GPUShape.Kind {
        switch t {
        case .float: .float; case .float2: .float2; case .float3: .float3; case .float4: .float4
        case .uint: .uint; case .uint2: .uint2; case .uint3: .uint3; case .uint4: .uint4
        case .int: .int; case .int2: .int2; case .int3: .int3; case .int4: .int4
        // A texture is its number. Where shaders can't find it by that, they declare a `ulong` in its place.
        case .ulong, .texture, .sampler: .ulong
        default: .other
        }
    }
    func check(_ a: borrowing GPUArguments) throws(GPUError) {
        guard let shape else { return }
        if shape.changesWhatIsLent(a.shape) { throw .badArguments("The shader could write to something that it was only given to read. Declare it as const there. It has \(names)") }
        if !shape.fits(a.shape) || (a.byteCount + 15) & ~15 < size { throw .badArguments(names) }
    }
}

extension MetalDevice {
    /// Textures by their place, for devices that can't tell where one is. Places that a shader doesn't look at get any.
    func bound(_ a: borrowing GPUArguments) throws(GPUError) -> [(any MTLTexture)?] {
        let known = a.textures.prefix(31).map { $0 == .none ? nil : try? textures.find($0.id).texture }
        let any = known.first { $0 != nil } ?? nil
        return known.map { $0 ?? any }
    }
}
#endif
