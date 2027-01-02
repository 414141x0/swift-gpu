// GPU/Scratch.swift
// Room for what is between two jobs, and how the next ones get the same.

/// Which rooms are in use, and which nobody needs any more.
@usableFromInline struct Scratch {
    /// The rooms that were handed out, in order, and where each one is in there.
    private var given: [GPUArray<UInt8>?] = [], places: [UInt64: Int] = [:]
    /// What is free, the smallest first.
    private var free: [GPUArray<UInt8>] = []
    /// How much there is of it all.
    private(set) var byteCount = 0
    @usableFromInline init() {}

    /// A moment, to be told of what was handed out after it.
    var moment: Int { given.count }
    mutating func hand(out room: GPUArray<UInt8>, isNew: Bool) {
        if isNew { byteCount += room.count }
        places[room.pointer.rawValue] = given.count
        given.append(room)
    }
    /// A free room that is large enough, and not so large that it would be a pity.
    mutating func take(byteCount n: Int) -> GPUArray<UInt8>? {
        let i = index { $0.count < n }
        guard i < free.count, free[i].count <= n + n / 2 else { return nil }
        // Of those of the same size, the one that was needed last: what waits for it waits anyway.
        let size = free[i].count
        return free.remove(at: index { $0.count <= size } - 1)
    }
    private func index(_ isBefore: (GPUArray<UInt8>) -> Bool) -> Int {
        var low = 0, high = free.count
        while low < high { let m = (low + high) / 2; if isBefore(free[m]) { low = m + 1 } else { high = m } }
        return low
    }
    /// Gives the room that is free now.
    @discardableResult mutating func giveBack(at address: UInt64) -> GPUArray<UInt8>? {
        guard let place = places.removeValue(forKey: address), let room = given[place] else { return nil }
        given[place] = nil
        free.insert(room, at: index { $0.count <= room.count })
        return room
    }
    mutating func giveBack(since moment: Int, except kept: [GPUArray<UInt8>]) -> [GPUArray<UInt8>] {
        var all: [GPUArray<UInt8>] = []
        // From the last, so that the next to come gets the same as the one that was here first.
        for n in (moment..<given.count).reversed() {
            guard let room = given[n], !kept.contains(where: { $0.id == room.id && $0.byteOffset >= room.byteOffset && $0.byteOffset < room.byteOffset + room.count }) else { continue }
            if let free = giveBack(at: room.pointer.rawValue) { all.append(free) }
        }
        return all
    }
}

extension GPUWork {
    /// Room for what one job leaves for the next. Nobody has to give it back: it is there until the work is done, and if it is for a plan, for as long as the plan is.
    ///
    /// What is in it at first is anything. If you need much of it, give it back early: see ``giveBack(_:)`` and ``reusingScratch(keeping:_:)``.
    public mutating func scratch<T>(of type: T.Type = T.self, count: Int) throws(GPUError) -> GPUArray<T> {
        let (size, isTooLarge) = count.multipliedReportingOverflow(by: MemoryLayout<T>.stride)
        guard count >= 0, !isTooLarge else { throw .outOfMemory }
        if size > 0, let room = scratch.take(byteCount: size) { scratch.hand(out: room, isNew: false); return room[..<size].bound(to: type) }
        let room = try commands.room(byteCount: size, stays: planned != nil)
        if planned != nil { planned!.keep(room, giveBack: commands.giveBack) }
        if size > 0 { scratch.hand(out: room, isNew: true) }
        return room.bound(to: type)
    }
    /// Says that no job that is still to come needs this room. The next one that asks for as much gets the same. So a long way of jobs needs little memory.
    ///
    /// It is for what ``scratch(of:count:)`` gave, and does nothing for other memory. What was written down before isn't disturbed: whoever writes to the room again waits for it.
    public mutating func giveBack<T>(_ room: GPUArray<T>) { if let free = scratch.giveBack(at: room.pointer.rawValue) { directions?.forget(free) } }

    /// Does what `body` says. All room that was needed in there is free for what comes after it.
    ///
    ///     for l in layers { try work.reusingScratch { work throws(GPUError) in try l.run(&work, in: &state) } }      // as much as for one layer
    ///
    /// - Parameter kept: Of what `body` gives, what stays as it is.
    public mutating func reusingScratch<Result>(keeping kept: (Result) -> [GPUArray<UInt8>] = { _ in [] }, _ body: (inout Self) throws(GPUError) -> Result) throws(GPUError) -> Result {
        let before = scratch.moment, result = try body(&self)
        for free in scratch.giveBack(since: before, except: kept(result)) { directions?.forget(free) }
        return result
    }
    /// How much room there is for all that was taken so far, with what was given back: in the plan that is being made, or else in this work.
    public var scratchByteCount: Int { scratch.byteCount }
}
