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
    /// Room that its jobs need between them, and how it is given back.
    @usableFromInline var rooms: [GPUArray<UInt8>] = [], giveBack: (GPUArray<UInt8>) -> Void = { _ in }
    @inlinable init() {}
    deinit { for r in rooms { giveBack(r) } }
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
        if planned != nil { planned!.rooms.append(room); planned!.giveBack = commands.giveBack }
        return room.bound(to: type)
    }
    /// Does all that is in a plan, after what it needs of what was before.
    @inlinable public mutating func run(_ plan: borrowing GPUPlan) throws(GPUError) {
        for i in plan.jobs.indices { let j = plan.jobs[i]; try run(j.kernel, count: j.count, j.arguments, j.uses) }
    }
}
