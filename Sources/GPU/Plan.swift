// GPU/Plan.swift
// Jobs that are thought of once and done many times.

/// Jobs in order, with all that they get: to be done again and again without writing them down anew.
///
///     if plan == nil { plan = try work.plan { work throws(GPUError) in try layers(&work) } }
///     try work.run(plan!)
///
/// Everything that they get stays as it was, and so do the numbers among it. What changes from one time to the next belongs into an array that they read.
/// The arrays have to be there for as long as the plan is used: if one isn't, doing it throws.
public struct GPUPlan: ~Copyable {
    @usableFromInline var jobs: [One] = []
    @usableFromInline struct One {
        @usableFromInline let kernel: GPUKernel, count: GPUCount, arguments: GPUArguments, uses: GPUUses
        @inlinable init(kernel: GPUKernel, count: GPUCount, arguments: GPUArguments, uses: GPUUses) { self.kernel = kernel; self.count = count; self.arguments = arguments; self.uses = uses }
    }
    /// Room that its jobs need between them, and that of plans that it does.
    @usableFromInline var rooms: [Rooms] = []
    /// Keeps room for as long as there is a plan that needs it.
    @usableFromInline final class Rooms {
        var all: [GPUArray<UInt8>] = []
        let giveBack: (GPUArray<UInt8>) -> Void
        init(giveBack: @escaping (GPUArray<UInt8>) -> Void) { self.giveBack = giveBack }
        deinit { for r in all { giveBack(r) } }
    }
    private var mine: Rooms?
    @inlinable init() {}
    mutating func keep(_ room: GPUArray<UInt8>, giveBack: @escaping (GPUArray<UInt8>) -> Void) {
        if mine == nil { let m = Rooms(giveBack: giveBack); mine = m; rooms.append(m) }
        mine!.all.append(room)
    }
    /// How many jobs there are.
    @inlinable public var count: Int { jobs.count }
}

extension GPUWork {
    /// Takes down jobs without doing them. Only jobs can be in it, and no draws or copies.
    public mutating func plan(_ record: (inout Self) throws(GPUError) -> Void) throws(GPUError) -> GPUPlan {
        var before = planned.take()
        planned = GPUPlan()
        var wrong: GPUError?
        do throws(GPUError) { try record(&self) } catch { wrong = error }
        let made = planned.take()
        planned = before.take()
        if let wrong { throw wrong }
        return made ?? GPUPlan()
    }
    /// Room for what one job leaves for the next. Nobody has to give it back: it is there until the work is done, and if it is for a plan, for as long as the plan is.
    public mutating func scratch<T>(of type: T.Type = T.self, count: Int) throws(GPUError) -> GPUArray<T> {
        let (size, isTooLarge) = count.multipliedReportingOverflow(by: MemoryLayout<T>.stride)
        guard count >= 0, !isTooLarge else { throw .outOfMemory }
        let room = try commands.room(byteCount: size, stays: planned != nil)
        if planned != nil { planned!.keep(room, giveBack: commands.giveBack) }
        return room.bound(to: type)
    }
    /// Does all that is in a plan, after what it needs of what was before.
    @inlinable public mutating func run(_ plan: borrowing GPUPlan) throws(GPUError) {
        for i in plan.jobs.indices { let j = plan.jobs[i]; try run(j.kernel, count: j.count, j.arguments, j.uses) }
        if planned != nil { planned!.rooms += plan.rooms }
    }
    /// The same with other memory than the plan was made with. So what is done to many things that are alike, such as the layers of a network, has to be written down only once.
    ///
    ///     let layer = try work.plan { work throws(GPUError) in try run(layers[0], &work) }
    ///     for l in layers { try work.run(layer, replacing: l.replacements(of: layers[0])) }
    public mutating func run(_ plan: borrowing GPUPlan, replacing other: GPUReplacements) throws(GPUError) {
        for i in plan.jobs.indices {
            let j = plan.jobs[i]
            if j.uses.isFull { throw .badArguments("A job with more than 24 arrays can't get others.") }
            var arguments = j.arguments, uses = j.uses, count = j.count
            if case .found(let a) = count { count = .found(other.replaced(a)) }
            other.replace(&arguments); other.replace(&uses)
            try run(j.kernel, count: count, arguments, uses)
        }
        if planned != nil { planned!.rooms += plan.rooms }
    }
}

/// Which memory takes the place of which, see ``GPUWork/run(_:replacing:)``.
public struct GPUReplacements: Sendable {
    /// In the order of where the old memory is.
    private var all: [(old: GPUArray<UInt8>, new: GPUArray<UInt8>)] = []
    public init() {}

    /// Has `new` take the place of `old`, and of all parts of it. Both have as many values.
    public mutating func put<T>(_ new: GPUArray<T>, for old: GPUArray<T>) {
        precondition(new.count == old.count, "\(new.count) values can't take the place of \(old.count)")
        if old.count == 0 { return }
        let old = old.bound(to: UInt8.self), new = new.bound(to: UInt8.self), i = index(old.pointer.rawValue)
        precondition((i == all.count || old.pointer.rawValue + UInt64(old.count) <= all[i].old.pointer.rawValue) && (i == 0 || all[i - 1].old.pointer.rawValue + UInt64(all[i - 1].old.count) <= old.pointer.rawValue), "something takes its place already")
        all.insert((old, new), at: i)
    }
    /// How many begin before an address.
    private func index(_ address: UInt64) -> Int {
        var low = 0, high = all.count
        while low < high { let m = (low + high) / 2; if all[m].old.pointer.rawValue < address { low = m + 1 } else { high = m } }
        return low
    }
    /// Where something is now that was at an address.
    private func place(_ address: UInt64) -> (new: GPUArray<UInt8>, offset: Int)? {
        let i = index(address &+ 1) - 1
        guard i >= 0 else { return nil }
        let offset = address - all[i].old.pointer.rawValue
        return offset < UInt64(all[i].old.count) ? (all[i].new, Int(offset)) : nil
    }
    fileprivate func replaced<T>(_ a: GPUArray<T>) -> GPUArray<T> {
        guard let (new, offset) = place(a.pointer.rawValue), offset + a.byteCount <= new.count else { return a }
        return new[offset..<(offset + a.byteCount)].bound(to: T.self)
    }
    fileprivate func replace(_ a: inout GPUArguments) {
        var left = a.arrays & ~a.empty
        while left != 0 {
            let w = left.trailingZeroBitCount
            left &= left &- 1
            if let (new, offset) = place(a.storage[w]) { a.storage[w] = new.pointer.rawValue + UInt64(offset) }
        }
    }
    fileprivate func replace(_ uses: inout GPUUses) {
        for i in 0..<uses.count {
            let u = uses.all[i]
            for r in all where UInt64(r.old.id) == u.id && u.start >= r.old.byteOffset && u.start < r.old.byteOffset + r.old.count {
                precondition(u.end <= r.old.byteOffset + r.old.count, "only a part of an array would be somewhere else")
                uses.all[i].id = UInt64(r.new.id); uses.all[i].start = r.new.byteOffset + u.start - r.old.byteOffset; uses.all[i].end = uses.all[i].start + u.end - u.start
                break
            }
        }
    }
}
