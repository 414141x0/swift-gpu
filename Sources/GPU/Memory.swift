/// Memory for what stays: one thing after another in big buffers.
public struct GPUArena: ~Copyable {
    public private(set) var buffers: [GPUBuffer] = []
    /// How many bytes were written.
    public private(set) var byteCount = 0
    private var used = 0
    private let chunk: Int

    /// - Parameter chunk: The least size of a buffer.
    public init(chunk: Int) { precondition(chunk > 0); self.chunk = chunk }

    /// Copies bytes to the GPU. The address is a multiple of 16.
    public mutating func append(_ bytes: RawSpan, with device: inout some GPUDevice) throws(GPUError) -> GPUAddress {
        let n = (bytes.byteCount &+ 15) & ~15
        if buffers.isEmpty || used &+ n > buffers[buffers.count &- 1].byteCount {
            buffers.append(try device.makeBuffer(byteCount: max(chunk, n)))
            used = 0
        }
        let buffer = buffers[buffers.count &- 1], address = buffer.address + used
        try device.write(bytes, to: buffer, at: used)
        used &+= n; byteCount &+= n
        return address
    }

    /// Forgets everything. The buffers are yours to release, once the GPU is done with them.
    public mutating func takeAll() -> [GPUBuffer] {
        defer { buffers = []; used = 0; byteCount = 0 }
        return buffers
    }
}

/// Memory for what is new in each frame. The GPU may still be reading that of the frames before, so each of them has a buffer.
public struct GPUFrameBuffer: ~Copyable {
    private var ring: [GPUBuffer?]
    private var turn = 0
    /// Buffers that nothing new will use, and how many frames may still be reading them.
    private var retired: [(buffer: GPUBuffer, frames: Int)] = []

    /// - Parameter framesInFlight: How many frames the GPU may be behind.
    public init(framesInFlight: Int) { precondition(framesInFlight > 0); ring = Array(repeating: nil, count: framesInFlight) }

    /// Starts a frame with its data.
    public mutating func next(_ bytes: RawSpan, with device: inout some GPUDevice) throws(GPUError) -> GPUBuffer {
        for i in retired.indices { retired[i].frames &-= 1 }
        while let i = retired.firstIndex(where: { $0.frames < 0 }) { device.release(retired.remove(at: i).buffer) }
        turn = (turn &+ 1) % ring.count
        if let old = ring[turn], old.byteCount < bytes.byteCount { ring[turn] = nil; device.release(old) }
        let buffer: GPUBuffer
        if let own = ring[turn] { buffer = own } else { buffer = try device.makeBuffer(byteCount: max(4096, bytes.byteCount &* 3 / 2)) }
        ring[turn] = buffer
        try device.write(bytes, to: buffer, at: 0)
        return buffer
    }

    /// Releases a buffer as soon as no frame can be reading it any more.
    public mutating func retire(_ buffer: GPUBuffer) { retired.append((buffer, ring.count)) }
}
