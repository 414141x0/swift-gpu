# swift-gpu

The GPU for Swift, without the paperwork. A shader is a struct in Swift, and its arguments are what is in it: numbers, arrays, textures. There are no binding tables, no lists of what a draw reads, and no books to keep about what the GPU still needs.

```swift
import GPU
import GPUMetal
import ShaderDialect
import Shaders

@Kernel struct Scale {
    let from: Reads<Float>, to: Writes<Float>, factor: float
    func body(_ thread: KernelInputs) { to[thread.own] = from[thread.index] * factor }
}

let gpu = try MetalDevice(), scale = try gpu.makeKernel(Scale.self)
let from = try gpu.makeArray(numbers.span), to = try gpu.makeArray(of: Float.self, count: numbers.count)
try await gpu.run(scale(count: numbers.count, from: from, to: to, factor: 2))
let results = try gpu.values(of: to)
```

What can be written in shaders, and how it gets to the GPU without any other language, is in [swift-shaders](https://github.com/414141x0/swift-shaders).

- **`GPU`** has the types and the `GPUDevice` protocol. It is strictly memory-safe, and works in Embedded Swift.
- **`GPUMetal`** has `MetalDevice`, which does the work with Metal 4, or with Metal as it was before where there is no other.

## What it takes care of

- **Arguments**: a struct with `@Kernel` or `@Drawing` says them once for both sides, so what doesn't fit doesn't compile. A shader that is only a closure (`.kernel("scale") { p in … }`) gets its `GPUArguments` in order, and if one is missing or of another type, you get an error that says what it wants, and not a black picture. That costs one comparison of numbers.
- **Indices**: a shader can't read or write beyond an array. `MetalDevice(reportsMistakes: true)` throws an error that says which index was wrong, and where.
- **Arrays** know their type and their length. `array[10..<20]` is a part of one, checked, and a shader can get it like the whole.
- **Lifetimes**: `gpu.temporary(values.span)` is memory for what you submit next, and nobody gives it back. `gpu.release(array)` waits by itself until the GPU is done. A handle that was released throws. The memory goes to the next array of about that size, so arrays for a moment cost almost nothing, but a new one isn't empty.
- **Order**: everything sees what was written before it, also by an earlier `submit`. What needs no results of each other runs `concurrently`:

```swift
try gpu.submit { c throws(GPUError) in
    try c.concurrently { c throws(GPUError) in
        try c.run(blur(count: n, channel: red))
        try c.run(blur(count: n, channel: green))
    }
    try c.draw(into: texture, clearColor: .zero) { d throws(GPUError) in
        try d.draw(both(red: red, green: green))
    }
}
```

- **Waiting**: `submit` returns at once with a ticket. `await gpu.finish(ticket)` suspends the task, `gpu.wait(for: ticket)` blocks the thread.

## Work that orders itself

Give memory an owner. What a job reads and writes is in the types of its shader, so the order follows, and so does what may run at the same time:

```swift
let picture = try GPUUniqueArray(pixels.span, on: gpu)
var smooth = try GPUUniqueArray<Float, _>(count: n, on: gpu), light = try GPUUniqueArray<Float, _>(count: n, on: gpu)
var result = try GPUUniqueArray<Float, _>(count: n, on: gpu)

try await gpu.perform { work throws(GPUError) in
    try work.run(blur(count: n, from: picture, to: &smooth))
    try work.run(brighten(count: n, from: picture, to: &light, by: 2))              // at the same time
    try work.run(mix(count: n, one: smooth, other: light, to: &result))             // after both
}
let all = try result.values()
```

- An array that isn't yours to change can't be written to, and a job can't read what it is overwriting: `blur(count: n, from: smooth, to: &smooth)` doesn't compile.
- Jobs that write to different parts of one array run together. Those say it themselves: `work.run(kernel, count: n) { $0.reads(picture); $0.writes(&all, 0..<half) }`.
- Whoever asks for values while the GPU works waits for it. The memory goes back when its owner does.

`perform` is made of `submit`, `concurrently` and `barrier`, which are there for when you know better.

## Several queues

What you submit waits for what was submitted before, unless it is in another queue. So a long job needn't hold up the next frame:

```swift
let background = try gpu.makeQueue()
let index = try gpu.submit(on: background) { c throws(GPUError) in try c.run(job) }
try gpu.submit(on: .first, after: [index]) { … }        // this one needs what the other has made
```

Behind a job of 22 ms, a short one in the same queue takes 22 ms, and in another one 0.4 ms.

## Pictures

```swift
@Drawing struct Dots {
    let centers: Reads<SIMD2<Float>>, radius: float, color: float4

    struct Corner: Varyings {
        var place = float2()
        mutating func visit(_ v: inout VaryingVisitor) { v.straight(&place) }
    }
    func corner(_ v: VertexInputs) -> (float4, Corner) {
        let place = float2(float(v.vertex & 1), float(v.vertex >> 1)) * 2 - 1
        return (float4(centers[v.instance] + place * radius, 0, 1), Corner(place: place))
    }
    func pixel(_ p: FragmentInputs, _ c: Corner) -> float4 { color * saturate((1 - length(c.place)) / fwidth(length(c.place))) }
}
let dots = try gpu.makePipeline(Dots.self, target: .bgra8)
try d.draw(dots(count: places.count, centers: places, radius: 0.1, color: [1, 0, 0, 1]))
```

What more there is, you add where you need it:

| | |
| --- | --- |
| Textures | `GPUTextureDescriptor`: smaller levels, layers, cubes, volumes, several samples, 16 formats, and where they are kept (`.shared`, `.gpuOnly`, `.passOnly`) |
| Passes | `GPUTargets`: several textures at once, depth and stencil, samples that become a smooth picture (`resolve:`) |
| Draws | indices, triangles, lines and points, `depth: .closest`, a `GPUStencil`, culling, clipping, viewports. None of it is a part of the pipeline |
| Pipelines | how colours come together, and meshes instead of corners |
| Samplers | `gpu.makeSampler(…)` is a value like any other: put it among the arguments |
| Copies | between arrays and any level and layer of a texture, `makeLevels(of:)` |

A shader can get as many textures as you like, without binding any. They are numbers: put their `address`es into an array, and pick one in the shader.

```swift
let pictures: Textures<Float>        // pictures[box.picture].sample(place)
```

Arrays can be found in the same way. `array.stored` says where one is and how long, and can itself be in an array or in a struct (`StoredArray`), so shaders go from one to the next.

Jobs and draws are values, so any code can make them without a GPU at hand. How many there are can also be read from memory that a shader has written (`.found(array)`).

## Running totals, finding, matrices

```swift
let sums = try GPUScanPipeline(device: gpu, monoid: GPUMonoid<uint>.sum)       // or any other way to make one of two: { max($0, $1) }
try sums.scan(input: lengths, output: starts, count: n)

let find = try GPUCompactPipeline(device: gpu)
let visible = try find.compactIndices(flags: isVisible, count: n)        // the places of all that aren't 0, in order

let multiplier = try GPUMatrixMultiplier(device: gpu)
let ticket = try multiplier.submitMultiply(a: a, b: b, c: c, rows: 2048, inner: 2048, columns: 2048)
```

Each can also take down its jobs in a submission of yours (`recordScan(into:…)`), so that the next job works with the result without a trip back. On an M4 Pro, with the trip:

| | GPU | One core |
| --- | ---: | ---: |
| Totals of a million numbers | 0.19 ms | 0.27 ms |
| Totals of three million | 0.28 ms | 0.77 ms |
| Finding in a million | 0.21 ms | 1.4 ms |
| 512 × 512 times the same | 0.25 ms | 0.38 ms |
| 2048 × 2048 times the same | 5.5 ms | 24 ms |

The core multiplies with its matrix unit, see [swift-simd](https://github.com/414141x0/swift-simd).

## When it is worth it

A job takes 0.09 µs to submit, or 0.12 if it has to wait for the one before. A trip to the GPU and back takes about 0.1 ms, however little there is to do. On an M4 Pro, with 16 multiplications and additions for each number:

| Numbers | GPU | All 12 cores | One core |
| ---: | ---: | ---: | ---: |
| 65,536 | 0.14 ms | 0.02 ms | 0.05 ms |
| 1,048,576 | 0.2 ms | 0.1 ms | 0.7 ms |
| 16,777,216 | 0.7 ms | 1.1 ms | 9.9 ms |

So use it for what ends up on the screen anyway, and for a lot of work on many millions of numbers. For the rest, there are the cores: see [swift-parallel](https://github.com/414141x0/swift-parallel).

## Limits

Metal 4 is used wherever it is there (`isMetal4`). It takes down jobs that run at the same time a little faster than Metal did before, and jobs that wait for each other a little slower, because each wait is a call of its own. `MetalDevice(metal4: false)` is the other way.

In simulators there is no Metal 4, and shaders can't find textures by themselves: they are bound by the order in which they are among the arguments, samplers have to be made in the shader, and textures can't be picked from an array in memory. Another GPU is a class that implements `GPUDevice`, and makes its own code of a shader's `program`.

## Add it

```swift
.package(url: "https://github.com/414141x0/swift-gpu.git", .upToNextMinor(from: "0.7.0"))
.package(url: "https://github.com/414141x0/swift-shaders.git", .upToNextMinor(from: "0.1.0"))
```

and `.product(name: "GPU", package: "swift-gpu")`, `"GPUMetal"`, and `"Shaders"` and `"ShaderDialect"` from swift-shaders to the target. Needs Swift 6.4 and macOS, iOS, tvOS or visionOS 27. `Tools/audit.sh` compiles the module `GPU` as Embedded Swift, and makes sure that what must not compile doesn't.

## Licence

MIT, see [LICENSE](LICENSE).
