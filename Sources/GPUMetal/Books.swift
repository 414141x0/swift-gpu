// GPUMetal/Books.swift
// Who has what, and for how long.

#if canImport(Metal)
import CMetalBytes
import GPU
import Metal
import Shaders
import Sync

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
    mutating func update(_ id: UInt32, _ change: (inout Element) -> Void) {
        let i = Int(id & 0xFFFFF)
        guard i < slots.count, slots[i].turn == id >> 20, var e = slots[i].element else { return }
        change(&e); slots[i].element = e
    }
    func find(_ id: UInt32) throws(GPUError) -> Element {
        let i = Int(id & 0xFFFFF)
        guard i < slots.count, slots[i].turn == id >> 20, let e = slots[i].element else { throw .badHandle }
        return e
    }
}

/// How far the GPU is with the work of one queue. It tells from a thread of its own.
final class Progress: Sendable {
    private struct State { var failures: [UInt64] = [], duration = 0.0, waiting: [(ticket: UInt64, task: CheckedContinuation<Void, Never>)] = [] }
    private let state = Mutex(State()), reached = Atomic<UInt64>(0)

    var done: UInt64 { reached.load(ordering: .acquiring) }
    var duration: Double { state.withLock { $0.duration } }
    /// Whether anything up to there went wrong that nobody was told of.
    func hasFailed(_ ticket: UInt64) -> Bool { state.withLock { s in let n = s.failures.count; s.failures.removeAll { $0 <= ticket }; return s.failures.count < n } }

    func arrive(at ticket: UInt64, _ isFine: Bool, _ duration: Double) {
        let ready = state.withLock { s in
            s.duration = duration
            if !isFine { s.failures.append(ticket) }
            if ticket > done { reached.store(ticket, ordering: .releasing) }
            let all = s.waiting.filter { $0.ticket <= ticket }
            if !all.isEmpty { s.waiting.removeAll { $0.ticket <= ticket } }
            return all
        }
        reached.wakeAll()
        for r in ready { r.task.resume() }
    }
    func wait(until ticket: UInt64) async {
        await withCheckedContinuation { task in
            let isDone = state.withLock { s in
                if done >= ticket { return true }
                s.waiting.append((ticket, task))
                return false
            }
            if isDone { task.resume() }
        }
    }
    /// The same for the whole thread.
    func block(until ticket: UInt64) { while true { let now = done; if now >= ticket { return }; reached.wait(whileEqualTo: now) } }
}

/// A moment in the work of all queues at once.
typealias Moment = SIMD8<UInt64>
extension Moment {
    /// Whether all that was submitted up to then is done, if the queues are as far as `now`.
    func isOver(_ now: Moment) -> Bool { all(self .<= now) }
    init(_ t: GPUTicket) { self = .zero; self[Int(t.queue.id)] = t.value }
}

/// Some bytes in a buffer, for Metal before 4, and for Metal 4.
struct Place { let buffer: any MTLBuffer, offset: Int, address: UInt64 }

/// Memory for what is only needed once: one thing after another in big buffers, which are used again when the GPU is done with them.
struct Temporaries {
    struct Chunk { let buffer: any MTLBuffer, id: UInt32, address: UInt64, size: Int; var end = Moment(repeating: .max) }
    private var chunks: [Chunk] = [], current: Chunk?, used = 0, pending = Moment.zero
    /// What the places of arguments are a multiple of. Simulators need more.
    #if targetEnvironment(simulator)
    static let alignment = 256
    #else
    static let alignment = 32
    #endif

    func fits(_ size: Int) -> Bool { if let current { used + size <= current.size } else { false } }
    /// The number of its buffer in the table.
    mutating func add(_ buffer: any MTLBuffer, id: UInt32) { close(); current = Chunk(buffer: buffer, id: id, address: buffer.gpuAddress, size: buffer.length) }
    /// Begins with a chunk that the GPU has finished with, if there is one that is large enough: the smallest.
    mutating func reuse(_ size: Int, _ now: Moment) -> Bool {
        let all = chunks.indices.filter { chunks[$0].size >= size && chunks[$0].end.isOver(now) }
        guard let i = all.min(by: { chunks[$0].size < chunks[$1].size }) else { return false }
        var c = chunks.remove(at: i)
        c.end = Moment(repeating: .max)
        close(); current = c
        return true
    }
    private mutating func close() { if let current { chunks.append(current) }; current = nil; used = 0 }
    /// So many bytes, for which room must have been made.
    mutating func take(_ count: Int) -> (place: Place, id: UInt32) {
        guard let c = current else { preconditionFailure("no room was made") }
        let start = used
        used = (start + count + Self.alignment - 1) & ~(Self.alignment - 1)
        return (Place(buffer: c.buffer, offset: start, address: c.address + UInt64(start)), c.id)
    }
    /// What was taken so far is needed until `ticket`. What comes now belongs to the next submission, which must not share a chunk that is given back earlier.
    /// - Parameter isLast: Whether nothing else is being taken down, which would need it for longer.
    mutating func submit(_ ticket: GPUTicket, isLast: Bool) {
        pending = pointwiseMax(pending, Moment(ticket))
        guard isLast else { return }
        if used > 0 { close() }
        for i in chunks.indices where chunks[i].end[0] == .max { chunks[i].end = pending }
        pending = .zero
    }
}

/// Writes the arguments of one submission one after the other. It gets a whole page at once, so that it needn't ask the device each time.
struct Pen {
    private(set) var page: Place?
    private var room = metal_room(start: 0, size: 0), used = 0

    /// Returns where they are in its page.
    @inline(always) mutating func write(_ a: borrowing GPUArguments, for signature: GPUSignature, _ device: MetalDevice) throws(GPUError) -> Int {
        if used + GPUArguments.capacity > room.size {
            let p = try device.page(1 << 15)
            page = p; room = metal_open(p.buffer, p.offset, 1 << 15); used = 0
        }
        let start = used
        metal_put(room, start, a.bytes)
        used = (start + a.byteCount + Temporaries.alignment - 1) & ~(Temporaries.alignment - 1)
        var empty = a.emptyWords
        // An array without values has no place that is its own.
        while empty != 0 {
            let word = empty.trailingZeroBitCount, address: InlineArray<1, UInt64> = [device.nowhere(isWritten: signature.writtenWords >> UInt64(word) & 1 != 0)]
            empty &= empty - 1
            metal_put(room, start + 8 * word, address.span.bytes)
        }
        return start
    }
}

/// A shader as Metal knows it, and the functions that the GPU calls on the way of its rays, each with its place among them.
struct Made { let main: any MTLFunction, called: [(place: Int, function: any MTLFunction)] }

/// The shaders of a pipeline or a kernel, as far as both are the same.
struct Program {
    let signature: GPUSignature
    /// How much each room of a tile has that they share.
    let rooms: [Int]
    /// Functions that they may call by number, by their names.
    var functions: [String: any MTLFunction] = [:]
    /// Where they tell of an index that there isn't, if they do.
    let report: Place?, names: String
    /// Where the GPU finds the functions that it calls on the way of their rays, if there are any.
    var called: Place?

    /// Where the GPU looks for what isn't an argument: a place, and its number.
    var others: [(place: Place, number: Int)] { (report.map { [($0, 1)] } ?? []) + (called.map { [($0, 2)] } ?? []) }

    /// What went wrong, if anything did since somebody asked.
    func mistake() -> GPUError? {
        guard let report else { return nil }
        var words = InlineArray<4, UInt32>(repeating: 0)
        var span = words.mutableSpan, bytes = span.mutableBytes
        guard metal_get(report.buffer, report.offset, &bytes), words[0] != 0 else { return nil }
        let (array, index, count) = (words[1], words[2], words[3])
        let none = InlineArray<4, UInt32>(repeating: 0)
        _ = metal_write(report.buffer, report.offset, none.span.bytes)
        return .badIndex(names, wants: index, of: array, count: count, signature)
    }
}
final class Pipeline {
    let state: any MTLRenderPipelineState, program: Program
    /// How many threads groups have, if it makes meshes.
    let mesh: (threads: MTLSize, object: MTLSize)?
    /// Whether it is a kernel that runs for each tile, and how many threads the shader counts on, if it does.
    var isForTiles = false, tileThreads = 0
    init(_ state: any MTLRenderPipelineState, _ program: Program, _ mesh: (Shader, object: Shader?)?) {
        self.state = state; self.program = program
        self.mesh = mesh.map { (MTLSize(width: max($0.0.program.group, 1), height: 1, depth: 1), MTLSize(width: max($0.object?.program.group ?? 1, 1), height: 1, depth: 1)) }
    }
}
final class Kernel {
    let state: any MTLComputePipelineState, program: Program
    /// How many threads the GPU runs at once, how many can be in a group, and how many have to be, if the shader counts on it.
    let wide: Int, most: Int, group: Int
    let followed: GPUFollowedShader
    init(_ state: any MTLComputePipelineState, _ program: Program, _ shader: Shader, group: Int) { self.state = state; followed = GPUFollowedShader(shader); self.program = program; self.group = group; wide = state.threadExecutionWidth; most = state.maxTotalThreadsPerThreadgroup }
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
