# swift-gpu

The GPU for Swift, without the paperwork. A shader gets one struct, which may have pointers and textures in it. There are no binding tables, no lists of what a draw reads, and no books to keep about what the GPU still needs.

```swift
import GPU
import GPUMetal

let gpu = try MetalDevice()
let scale = try gpu.makeKernel(source: """
    #include <metal_stdlib>
    using namespace metal;
    struct Arguments { const device float *from; device float *to; float factor; };
    kernel void scale(constant Arguments &a [[buffer(0)]], uint i [[thread_position_in_grid]]) { a.to[i] = a.from[i] * a.factor; }
    """, function: "scale")

let from = try gpu.makeArray(numbers.span), to = try gpu.makeArray(of: Float.self, count: numbers.count)
try await gpu.run(GPUJob(scale, count: numbers.count, GPUArguments(from, to, Float(2))))
let results = try gpu.values(of: to)
```

- **`GPU`** has the types and the `GPUDevice` protocol. It is strictly memory-safe, depends on nothing, and works in Embedded Swift.
- **`GPUMetal`** has `MetalDevice`, which does the work with Metal.

## What it takes care of

- **Arguments**: they are laid out as the shader expects them. If one is missing, or is of another type than the shader has declared, you get an error that says what it wants, and not a black picture. It costs one comparison of numbers.
- **Arrays** know their type and their length. `array[10..<20]` is a part of one, checked, and a shader can get it like the whole.
- **Lifetimes**: `gpu.temporary(values.span)` is memory for what you submit next, and nobody gives it back. `gpu.release(array)` waits by itself until the GPU is done. A handle that was released throws. The memory goes to the next array of about that size, so arrays for a moment cost almost nothing, but a new one isn't empty.
- **Order**: everything sees what was written before it, also by an earlier `submit`. What needs no results of each other runs `concurrently`:

```swift
try gpu.submit { c throws(GPUError) in
    try c.concurrently { c throws(GPUError) in
        try c.run(GPUJob(blur, count: n, GPUArguments(red)))
        try c.run(GPUJob(blur, count: n, GPUArguments(green)))
    }
    try c.draw(into: texture, clearColor: .zero) { d throws(GPUError) in
        try d.draw(GPUDraw(mix, instanceCount: 1, GPUArguments(red, green)))
    }
}
```

- **Waiting**: `submit` returns at once with a ticket. `await gpu.finish(ticket)` suspends the task, `gpu.wait(for: ticket)` blocks the thread.

## Work that orders itself

Give memory an owner, and say what each job does with it. Then the order follows, and so does what may run at the same time:

```swift
var smooth = try GPUUniqueArray<Float, _>(count: n, on: gpu), light = try GPUUniqueArray<Float, _>(count: n, on: gpu)

try await gpu.perform { work throws(GPUError) in
    try work.run(blur, count: n) { $0.reads(picture); $0.writes(&smooth) }
    try work.run(brighten, count: n) { $0.reads(picture); $0.writes(&light); $0.value(Float(2)) }   // at the same time
    try work.run(mix, count: n) { $0.reads(smooth); $0.reads(light); $0.writes(&result) }           // after both
}
let all = try result.values()
```

- An array that isn't yours to change can't be written to: `writes(&picture)` doesn't compile then. And if the *shader* could write to what it was only given to read, you get an error before it runs.
- Jobs that write to different parts of one array run together: `$0.writes(&all, 0..<half)`.
- Whoever asks for values while the GPU works waits for it. The memory goes back when its owner does.

`perform` is made of `submit`, `concurrently` and `barrier`, which are there for when you know better. What a shader does inside of its arrays is up to the shader: nobody checks its indices.

## Pictures

Three lines are enough for a texture and a pass. What more there is, you add where you need it:

| | |
| --- | --- |
| Textures | `GPUTextureDescriptor`: smaller levels, layers, cubes, volumes, several samples, 16 formats, and where they are kept (`.shared`, `.gpuOnly`, `.passOnly`) |
| Passes | `GPUTargets`: several textures at once, depth and stencil, samples that become a smooth picture (`resolve:`) |
| Draws | indices, triangles, lines and points, `depth: .closest`, a `GPUStencil`, culling, clipping, viewports. None of it is a part of the pipeline |
| Pipelines | how colours come together, `constants` that are known when the shader is compiled, and meshes instead of corners |
| Samplers | `gpu.makeSampler(…)` is a value like any other: put it among the arguments |
| Copies | between arrays and any level and layer of a texture, `makeLevels(of:)` |

A shader can get as many textures as you like, without binding any. They are numbers: put their `address`es into an array, and pick one in the shader.

```metal
struct Picture { texture2d<float> texture; };
struct Arguments { const device Picture *all; sampler smooth; };      // a.all[material].texture.sample(a.smooth, at)
```

Jobs and draws are values, so any code can make them without a GPU at hand. How many there are can also be read from memory that a shader has written (`.found(array)`).

## Running totals, finding, matrices

```swift
let sums = try GPUScanPipeline(device: gpu, monoid: .sumUInt32)          // or any other way to make one of two
try sums.scan(input: lengths, output: starts, count: n)

let find = try GPUCompactPipeline(device: gpu)
let visible = try find.compactIndices(flags: isVisible, count: n)        // the places of all that aren't 0, in order

let multiplier = try GPUMatrixMultiplier(device: gpu)
let ticket = try multiplier.submitMultiply(a: a, b: b, c: c, rows: 2048, inner: 2048, columns: 2048)
```

Each can also take down its jobs in a submission of yours (`recordScan(into:…)`), so that the next job works with the result without a trip back. On an M4 Pro, with the trip:

| | GPU | One core |
| --- | ---: | ---: |
| Totals of a million numbers | 0.20 ms | 0.27 ms |
| Totals of three million | 0.28 ms | 0.77 ms |
| Finding in a million | 0.22 ms | 1.4 ms |
| 512 × 512 times the same | 0.47 ms | 0.38 ms |
| 2048 × 2048 times the same | 8.6 ms | 24 ms |

The core multiplies with its matrix unit, see [swift-simd](https://github.com/414141x0/swift-simd).

## When it is worth it

A job takes 0.11 µs to submit, and 0.06 µs with Metal alone. But a trip to the GPU and back takes about 0.15 ms, however little there is to do. On an M4 Pro, with 16 multiplications and additions for each number:

| Numbers | GPU | All 12 cores | One core |
| ---: | ---: | ---: | ---: |
| 65,536 | 0.15 ms | 0.04 ms | 0.15 ms |
| 1,048,576 | 0.73 ms | 0.22 ms | 2.4 ms |
| 16,777,216 | 1.8 ms | 2.2 ms | 38 ms |

So use it for what ends up on the screen anyway, and for a lot of work on many millions of numbers. For the rest, there are the cores: see [swift-parallel](https://github.com/414141x0/swift-parallel).

## Limits

There is one queue, so what you submit doesn't overtake what was submitted before. In simulators, shaders can't find textures by themselves: they are bound by the order in which they are among the arguments, and samplers have to be `constexpr` in the shader. Shaders that were compiled with the program are used with `gpu.adopt(library, as: "a name")`. Another GPU is a class that implements `GPUDevice`, `GPUCommands` and `GPUDrawing`.

## Add it

```swift
.package(url: "https://github.com/414141x0/swift-gpu.git", .upToNextMinor(from: "0.6.1"))
```

and `.product(name: "GPU", package: "swift-gpu")` and `"GPUMetal"` to the target. Needs Swift 6.4 and macOS, iOS, tvOS or visionOS 27. `Tools/audit.sh` compiles the module `GPU` as Embedded Swift, and makes sure that what must not compile doesn't.

## Licence

MIT, see [LICENSE](LICENSE).
