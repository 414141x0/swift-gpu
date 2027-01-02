// GPUOnCPU/Registers.swift
// Gives the values of a program as few registers as they need, so that they stay in the nearest memory of the processor.

import ShaderIR

extension Step {
    /// Calls `body` with each register that it reads.
    func forEachRead(_ notes: [(ValueType, Int32)], _ body: (Int32) -> Void) {
        for r in [a, b, c, e, f, g] as InlineArray<6, Int32> where r >= 0 { body(r) }
        // What changes only for some keeps the rest.
        if what == .blend { body(d) }
        if what == .note { for n in notes[Int(x)..<Int(x + y)] { body(n.1) } }
    }
    fileprivate mutating func change(_ f: (Int32) -> Int32) {
        d = f(d); a = f(a); b = f(b); c = f(c); e = f(e); self.f = f(self.f); g = f(g)
    }
}

extension Tape {
    /// The same with each register where it stays. Until now every value had its own.
    /// - Parameters:
    ///   - owners: The first of those that have to follow each other, for each register.
    ///   - sizes: How many those are.
    consuming func placed(owners: [Int32], sizes: [Int32]) -> Tape {
        var owners = owners, sizes = sizes
        dropWhatNobodyNeeds(owners)
        keepWhatOthersWaitFor(&owners, &sizes)
        var places = [Int32](repeating: -1, count: owners.count), end: Int32 = 0
        // What is worked out once stays there.
        for s in before where s.d >= 0 && places[Int(owners[Int(s.d)])] < 0 { let o = Int(owners[Int(s.d)]); places[o] = end; end += sizes[o] }
        let spans = spans(owners), order = spans.indices.filter { spans[$0].end >= 0 && places[$0] < 0 }.sorted { spans[$0].start < spans[$1].start }
        var busy = [Bool](repeating: true, count: Int(end)), ending = order.sorted { spans[$0].end < spans[$1].end }[...]
        for o in order {
            // Steps read before they write, so the last one that needs a value can put its own there.
            while let e = ending.first, spans[e].end <= spans[o].start, spans[e].start < spans[o].start {
                for k in 0..<Int(sizes[e]) { busy[Int(places[e]) + k] = false }
                ending.removeFirst()
            }
            let size = Int(sizes[o])
            var at = 0, free = 0
            while free < size {
                if at == busy.count { busy.append(false) }
                free = busy[at] ? 0 : free + 1
                at += 1
            }
            for k in at - size..<at { busy[k] = true }
            places[o] = Int32(at - size)
        }
        registers = max(busy.count, 1)
        func place(_ r: Int32) -> Int32 { r < 0 ? r : places[Int(owners[Int(r)])] + r - owners[Int(r)] }
        for n in before.indices { before[n].change(place) }
        for n in steps.indices { steps[n].change(place) }
        for n in notes.indices { notes[n].1 = place(notes[n].1) }
        return self
    }

    /// The blocks where a step leads to.
    private func targets(of s: Step) -> [Int32] {
        switch s.what {
        case .jump: [s.x]
        case .branch: [s.x, s.y]
        case .choose: stride(from: Int(s.x), to: Int(s.x + s.y), by: 1).filter { $0 == Int(s.x) || ($0 - Int(s.x)) % 2 == 0 }.map { choices[$0] }
        default: []
        }
    }

    /// Leaves out what nobody asks for.
    private mutating func dropWhatNobodyNeeds(_ owners: [Int32]) {
        // Registers that belong together are needed together, even if a step names only the first.
        var reads = [Int32](repeating: 0, count: owners.count)
        for s in before { s.forEachRead(notes) { reads[Int(owners[Int($0)])] += 1 } }
        for s in steps { s.forEachRead(notes) { reads[Int(owners[Int($0)])] += 1 } }
        /// Whether somebody reads what a step makes. If not, it reads nothing itself any more.
        func isNeeded(_ s: Step) -> Bool {
            if s.d < 0 || s.what == .atomic || s.what == .blend { return true }
            if reads[Int(owners[Int(s.d)])] > 0 { return true }
            s.forEachRead(notes) { reads[Int(owners[Int($0)])] -= 1 }
            return false
        }
        var kept = [Bool](repeating: true, count: steps.count)
        for n in steps.indices.reversed() { kept[n] = isNeeded(steps[n]) }
        var places = [Int32](repeating: 0, count: steps.count + 1), n: Int32 = 0
        for k in steps.indices { places[k] = n; if kept[k] { n += 1 } }
        places[steps.count] = n
        for k in blocks.indices { blocks[k] = places[Int(blocks[k])] }
        steps = steps.indices.filter { kept[$0] }.map { steps[$0] }
        before = Array(before.reversed().filter(isNeeded).reversed())
    }

    private struct Life { var start: Int32 = .max, end: Int32 = -1, isLonger = false }
    /// From where to where each value is needed.
    private func spans(_ owners: [Int32]) -> [Life] {
        var all = [Life](repeating: Life(), count: owners.count)
        func touch(_ r: Int32, _ n: Int) { let o = Int(owners[Int(r)]); all[o].start = min(all[o].start, Int32(n)); all[o].end = max(all[o].end, Int32(n)) }
        for (n, s) in steps.enumerated() {
            s.forEachRead(notes) { touch($0, n) }
            if s.d >= 0 { touch(s.d, n) }
        }
        // What goes into a round of a loop, or comes out of one, is needed as long as there are rounds.
        var loops: [(start: Int32, end: Int32)] = []
        for k in blocks.indices {
            let end = k + 1 < blocks.count ? Int(blocks[k + 1]) : steps.count
            if end > 0, let back = targets(of: steps[end - 1]).min(), back <= k { loops.append((blocks[Int(back)], Int32(end - 1))) }
        }
        loops.sort { $0.end - $0.start < $1.end - $1.start }
        for o in all.indices where all[o].end >= 0 {
            for l in loops {
                if all[o].start < l.start, all[o].end >= l.start, all[o].end < l.end { all[o].end = l.end }
                if all[o].start >= l.start, all[o].start <= l.end, all[o].end > l.end { all[o].start = l.start; all[o].isLonger = true }
            }
        }
        return all
    }
    /// Threads that have left a loop wait for the others, and what they have taken along has to stay as it was. So it only changes for those who are still there.
    private mutating func keepWhatOthersWaitFor(_ owners: inout [Int32], _ sizes: inout [Int32]) {
        let spans = spans(owners)
        guard spans.contains(where: { $0.isLonger }) else { return }
        var out: [Step] = [], places = [Int32](repeating: 0, count: steps.count + 1)
        out.reserveCapacity(steps.count)
        for (n, s) in steps.enumerated() {
            places[n] = Int32(out.count)
            guard s.d >= 0, s.what != .blend, spans[Int(owners[Int(s.d)])].isLonger else { out.append(s); continue }
            var s = s
            let to = s.d, first = Int32(owners.count)
            for _ in 0..<s.made { owners.append(first); sizes.append(Int32(s.made)) }
            s.d = first
            out.append(s)
            for k in 0..<Int32(s.made) { out.append(Step(what: .blend, d: to + k, a: first + k)) }
        }
        steps = out
        for k in blocks.indices { blocks[k] = places[Int(blocks[k])] }
    }
}
