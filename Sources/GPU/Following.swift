// GPU/Following.swift
// How much everything changes that jobs make, if what they begin with does: the same jobs once more, with the changes beside the values.

import ShaderIR
public import Shaders

/// In which directions arrays go: how much each of their values changes.
///
///     var directions = GPUDirections()
///     directions.put(v, for: weights)                       // the weights go this way
///     directions.put(change, for: slopes)                   // and here is how much the slopes change then
///     try work.following(directions) { work throws(GPUError) in try step(&work) }
public struct GPUDirections: Sendable {
    /// Memory that has changes beside it. In the order of where it is, and none is a part of another.
    private var all: [One] = []
    private struct One {
        let start: UInt64, count: Int, changes: GPUArray<UInt8>
        /// Whether somebody wants to have the changes just there, and whether they count. Where nobody has written any, nothing changes.
        var isGiven: Bool, isThere: Bool
        var end: UInt64 { start + UInt64(count) }
    }
    /// Pictures that have another one beside them.
    private var pictures: [(picture: GPUTexture, changes: GPUTexture)] = []
    public init() {}

    /// Says that `changes` has what the values of `array` change by: what is in there now, and what jobs make of it. Both have as many values, and no other array shares memory with them.
    public mutating func put<T>(_ changes: GPUArray<T>, for array: GPUArray<T>) {
        precondition(changes.count == array.count, "\(changes.count) changes aren't those of \(array.count) values")
        if array.count == 0 { return }
        let start = array.pointer.rawValue, near = near(start, array.byteCount)
        precondition(near.isEmpty, "some of these values have a direction already")
        all.insert(One(start: start, count: array.byteCount, changes: changes.bound(to: UInt8.self), isGiven: true, isThere: true), at: near.lowerBound)
    }
    /// The same for a picture, and another one of its size and form, whose pixels are numbers with a sign: what they are now says how much those of `picture` change, and what is painted on `picture` leaves
    /// its changes there. Who paints on a picture with what changes has to give it one.
    public mutating func put(_ changes: GPUTexture, for picture: GPUTexture) {
        precondition(!pictures.contains { $0.picture == picture }, "this picture has a direction already")
        pictures.append((picture, changes))
    }
    func changes(of picture: GPUTexture) -> GPUTexture? { pictures.first { picture.address != 0 ? $0.picture.address == picture.address : $0.picture == picture }?.changes }
    /// Those that have some of the bytes from an address on.
    private func near(_ start: UInt64, _ count: Int) -> Range<Int> {
        var low = 0, high = all.count
        while low < high { let m = (low + high) / 2; if all[m].end <= start { low = m + 1 } else { high = m } }
        while high < all.count, all[high].start < start + UInt64(count) { high += 1 }
        return low..<high
    }
    func doChange(_ start: UInt64, _ count: Int) -> Bool { near(start, count).contains { all[$0].isThere } }
    /// Where the changes of so many bytes are, if they are in one place.
    func changes(_ start: UInt64, _ count: Int) -> GPUArray<UInt8>? {
        let near = near(start, count)
        guard near.count == 1, case let one = all[near.lowerBound], one.isThere, one.start <= start, start + UInt64(count) <= one.end else { return nil }
        let from = Int(start - one.start)
        return one.changes[from..<from + count]
    }
    /// What was in this memory isn't needed any more.
    mutating func forget(_ memory: GPUArray<UInt8>) { for i in near(memory.pointer.rawValue, memory.count) where !all[i].isGiven { all[i].isThere = false } }

    /// What has to be done before there are changes for some memory.
    struct Room {
        let start: UInt64, count: Int
        /// The changes that are there already, and where they go.
        var moved: [(changes: GPUArray<UInt8>, to: Int)] = []
        /// The same room as before, if it is still large enough.
        var room: GPUArray<UInt8>?
    }
    func room(_ start: UInt64, _ count: Int) throws(GPUError) -> Room {
        var first = start, last = start + UInt64(count), moved: [One] = []
        for i in near(start, count) {
            let one = all[i]
            if one.isGiven { throw .badArguments("A job uses an array of which only a part has a direction.") }
            if one.start <= start, last <= one.end { return Room(start: one.start, count: one.count, room: one.changes) }
            first = min(first, one.start); last = max(last, one.end)
            if one.isThere { moved.append(one) }
        }
        return Room(start: first, count: Int(last - first), moved: moved.map { ($0.changes, Int($0.start - first)) })
    }
    mutating func put(_ r: Room, _ changes: GPUArray<UInt8>) {
        let near = near(r.start, r.count)
        all.replaceSubrange(near, with: [One(start: r.start, count: r.count, changes: changes[..<r.count], isGiven: false, isThere: true)])
    }
}

/// A kernel that was written down once more, with changes beside its values. See ``GPUWork/following(_:_:)``.
public struct GPUFollowed: Sendable {
    public let kernel: GPUKernel
    /// The arrays and textures among the arguments that have another one beside them. The kernel gets those after everything else.
    public let places: [Place]
    public struct Place: Equatable, Sendable {
        /// Where the array is among the arguments, in bytes, how far one of its values is from the next, and whether the kernel writes to it. If it is textures, that is 0.
        public let offset: Int, stride: Int, isWritten: Bool
        /// Which textures it is, if all of them are counted.
        public let textures: Range<Int>
    }
}
/// A shader, and what became of it each time that it was followed: a device keeps one of these for each of its kernels.
public final class GPUFollowedShader {
    private let shader: Shader
    private var all: [(followed: [Int], shader: Shader, arrays: [Int])] = []
    public init(_ shader: Shader) { self.shader = shader }

    /// - Parameters:
    ///   - isFollowed: Whether an array has changes.
    ///   - make: Makes a kernel, or finds the one that was made of the same shader.
    public func kernel(_ isFollowed: (GPUFollowed.Place) -> Bool, _ make: (Shader) throws(GPUError) -> GPUKernel) throws(GPUError) -> GPUFollowed? {
        let fields = shader.program.fields
        func place(_ n: Int) -> GPUFollowed.Place {
            let f = fields[n], isTexture = f.kind == .texture, before = isTexture ? fields[..<n].reduce(0) { $0 + ($1.kind == .texture ? $1.count : 0) } : 0
            return GPUFollowed.Place(offset: f.offset, stride: f.stride, isWritten: isTexture ? f.type.access == .write || f.type.access == .readWrite : f.kind == .writes, textures: before..<before + (isTexture ? f.count : 0))
        }
        let followed = fields.indices.filter { (fields[$0].stride > 0 || fields[$0].kind == .texture) && isFollowed(place($0)) }
        if followed.isEmpty { return nil }
        if !all.contains(where: { $0.followed == followed }) { let (s, arrays) = shader.following(followed); all.append((followed, s, arrays)) }
        guard let one = all.first(where: { $0.followed == followed }), !one.arrays.isEmpty else { return nil }
        return GPUFollowed(kernel: try make(one.shader), places: one.arrays.map(place))
    }
}

extension GPUWork {
    /// Does the jobs of `body`, and beside everything that they write, works out how much that changes if the arrays with a direction change that way.
    ///
    ///     try work.following(directions) { work throws(GPUError) in
    ///         try run(&work)                                 // nobody in there has to know: these are the same jobs, and plans of them are as good
    ///         change = work.direction(of: result)            // how much the result changes
    ///     }
    ///
    /// What is small enough changes everything in a straight line: this is its slope, without any error of going a little to one side. If the jobs work out a gradient, its changes say how much the gradient
    /// itself changes that way, which is what a matrix with all slopes of slopes would give, times the direction, and nobody has to make that matrix.
    ///
    /// A job that has to do with something that changes does both. That takes twice the memory and two to four times the time: a product of which both sides change is three of them. Others are done as
    /// they are. The rooms for changes are there until the work is done. Only jobs can be in it. What a shader finds in memory by an address isn't followed.
    public mutating func following<Result>(_ directions: GPUDirections, _ body: (inout Self) throws(GPUError) -> Result) throws(GPUError) -> Result {
        let before = self.directions
        self.directions = directions
        defer { self.directions = before }
        return try body(&self)
    }
    /// How much an array changes, as far as the work has come. Nil if it doesn't.
    public func direction<T>(of array: GPUArray<T>) -> GPUArray<T>? { directions?.changes(array.pointer.rawValue, array.byteCount)?.bound(to: T.self) }

    public func direction(of picture: GPUTexture) -> GPUTexture? { directions?.changes(of: picture) }

    @usableFromInline mutating func follow(_ kernel: GPUKernel, count: GPUCount, _ arguments: borrowing GPUArguments, _ all: GPUUses) throws(GPUError) {
        guard var directions else { return }
        // What is done for the changes isn't followed itself.
        self.directions = nil
        defer { self.directions = directions }
        let found = try commands.following(kernel) { [directions, arguments = copy arguments] place in
            if !place.textures.isEmpty { return place.textures.contains { directions.changes(of: arguments.texture($0, at: place.offset + 8 * ($0 - place.textures.lowerBound))) != nil } }
            let (start, count) = arguments.array(at: place.offset)
            return count > 0 && directions.doChange(start, count * place.stride)
        }
        guard let found else { return try run(kernel, count: count, arguments, all) }
        guard arguments.byteCount + 8 + found.places.reduce(0, { $0 + 16 * max($1.textures.count, 1) }) <= GPUArguments.capacity else { throw .badArguments("With a direction for each, these are too many arrays for one job.") }
        var more = copy arguments, uses = all
        for p in found.places {
            for n in p.textures {
                let picture = arguments.texture(n, at: p.offset + 8 * (n - p.textures.lowerBound)), changes = directions.changes(of: picture)
                if p.isWritten, changes == nil, picture != .none { throw .badArguments("What is painted on a picture changes, and it has no direction: put one for it.") }
                if p.isWritten { more.append(changes ?? .none) } else { more.append(reading: changes ?? .none) }
                if let changes { uses.add(GPUUses.One(changes, writes: p.isWritten)) }
            }
            if !p.textures.isEmpty { continue }
            let (start, count) = arguments.array(at: p.offset), size = count * p.stride
            if count > 0, directions.changes(start, size) == nil { try makeRoom(start, size, &directions) }
            let changes = count > 0 ? directions.changes(start, size) : nil
            more.append(array: changes?.pointer.rawValue ?? start, count: count, stride: p.stride, isLent: !p.isWritten)
            if let changes { uses.add(GPUUses.One(changes, writes: p.isWritten)) }
        }
        try run(found.kernel, count: count, more, uses)
    }
    /// Makes room for changes, where nothing has changed yet.
    private mutating func makeRoom(_ start: UInt64, _ count: Int, _ directions: inout GPUDirections) throws(GPUError) {
        let r = try directions.room(start, count), size = (r.count + 15) & ~15
        let room = if let same = r.room { same } else { try commands.room(byteCount: size, stays: planned != nil) }
        if r.room == nil, planned != nil { planned!.keep(room, giveBack: commands.giveBack) }
        let words = GPUArray<SIMD4<UInt32>>(id: room.id, byteOffset: room.byteOffset, pointer: room.pointer.bound(to: SIMD4<UInt32>.self), count: size / 16)
        try run(count: words.count, named: "no changes") { t in let to = t.writes(words); to[t.own] = uint4(0, 0, 0, 0) }
        for (changes, place) in r.moved { try run(count: changes.count, named: "changes") { t in let from = t.reads(changes), to = t.writes(room[place..<place + changes.count]); to[t.own] = from[t.index] } }
        directions.put(r, room)
    }
}
