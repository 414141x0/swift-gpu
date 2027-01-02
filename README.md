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

| Module | |
| --- | --- |
| `GPU` | the types and the `GPUDevice` protocol |
| `GPUMetal` | `MetalDevice`, which does the work with Metal 4, or with Metal as it was before where there is no other |
| `GPURays` | shapes and scenes that rays ask |
| `GPUTensors` | memory with several indices |
| `GPULists` | draws and jobs that shaders write |
| `GPUOnCPU` | `CPUDevice`, which runs the same shaders on the cores of the processor |

All but `GPUMetal` work in Embedded Swift, and none of them is unsafe. Products of matrices and what else nets are made of are in [swift-tensors](https://github.com/414141x0/swift-tensors).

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

## Jobs where you need them

A job that is used in one place can be written there. What the program has is on the right, and what the threads see of it on the left:

```swift
try await gpu.perform { work throws(GPUError) in
    try work.run(count: n) { t in
        let x = t.reads(picture), y = t.writes(&bright)
        y[t.own] = x[t.index] * 2
    }
}
```

The body runs once, in the program, and says what each thread does. That takes some microseconds each time: 6 for a short one, 18 for one with a hundred steps. The kernel is only made if there was none for the same steps before. A number of Swift that the body uses is a part of the shader, so another number makes another kernel. What changes often goes through `t.value(x)`.

So there are three ways to a job. Start with the first:

| | |
| --- | --- |
| `work.run(count:) { t in … }` | used in one place |
| `@Kernel struct` | used in several places, or needs a name |
| `work.plan { work in … }` | many jobs that are done again and again: each is thought of once, and `work.run(plan)` only hands it on |

`work.scratch(of: Float.self, count: n)` is room for what one job leaves for the next. Nobody has to give it back. But a long way of jobs needs little memory if you say what is over: `work.giveBack(room)`, or for all that was taken in between:

```swift
for l in layers { try work.reusingScratch { work throws(GPUError) in try l.run(&work, in: &state) } }     // as much as for one layer
```

A job that writes to such a room waits for those before it that still read it.

Things that are alike share a plan. It is written down for the first of them, and the others only say whose memory takes the place of which:

```swift
let layer = try work.plan { work throws(GPUError) in try run(layers[0], &work) }
for l in layers {
    var other = GPUReplacements()
    other.put(l.weights, for: layers[0].weights)
    try work.run(layer, replacing: other)
}
```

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

`gpu.start { work in … }` is `perform` without the waiting, and returns a ticket. With two of them on their way, the GPU has the next one before it is done with the first.

## Memory that is there already

Nothing is copied in either case:

```swift
let weights = try gpu.makeArray(mapping: "/path/to/file")                 // comes into memory where somebody looks at it
let (light, row) = try gpu.makeArray(sharing: frame, plane: 0)            // an IOSurface: a frame of a film, or of the camera
let picture = GPUTensor(light, shape: [height, width], strides: [row, 1]) // and as a tensor
```

What a job writes into the second one is in the surface, for everybody who has it. While a job works on it, nobody else should.

**Pictures in arrays.** A texture keeps its pixels in an order of its own, so somebody has to put them there. For a film this is most of the work. A flat texture can also lie in an array, row after row, and then what is written into the array is the picture:

```swift
let rows = try gpu.makeArray(of: UInt8.self, count: step * height)        // step: a multiple of gpu.rowAlignment
let frame = try gpu.makeTexture(descriptor, in: rows, bytesPerRow: step)
```

A frame of 4K gets there in 0.15 ms and not in 0.9, and the GPU draws from it as quickly. What stays for long and is drawn smaller, such as photos, is still better off with a texture of its own, as only that has smaller levels.

**Taking turns.** Something that is made of its last state, step after step, needs no new memory and no copies. Make it twice, and let them change places:

```swift
var now = try GPUUniqueArray(pixels.span, on: gpu), next = try GPUUniqueArray<Float, _>(count: n, on: gpu)

try await gpu.perform { work throws(GPUError) in
    for _ in 0..<steps { try work.run(blur(count: n, from: now, to: &next)); swap(&now, &next) }
}
```

Each step waits for the one before, as it reads what that has written. What nobody but the next step needs never leaves the GPU. And what the program wants to know needn't be copied: `gpu.withContents(of: array[i..<j]) { … }` looks at just that, where it lies.

**In another program.** A surface can belong to several programs at once. Hand it over by XPC or a Mach port. Its number alone isn't enough: another program only finds surfaces by number that were made for everybody, which is no longer meant to be done, as then everybody can read them.

**Together with the processor.** Memory is the same for both, so each can do a part of a job at the same time. Where `abilities` has `.overlap`, the GPU works while the program goes on. Give each rows of its own that begin at multiples of 128 bytes, and never let both write into the same ones. [swift-tensors](https://github.com/414141x0/swift-tensors) solves large equations that way.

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
| Fewer pixels at the edge | `gpu.makeRateMap(width:height:_:)` says how many are drawn where, `targets.rates = map` draws so, and a shader that gets the map as a `RateMap` finds each place again |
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

## Rays

```swift
import GPURays
import ShaderRays

let shape = try await gpu.rayShape(of: .triangles(GPUPlaces(corners), indices: .large(numbers)))
let scene = try gpu.rayScene(of: [RayInstance(shape, label: 1), RayInstance(shape, at: RayPlace(at: [2, 0, 1], scale: 2), label: 7)])

try await gpu.perform { work throws(GPUError) in
    try work.run(count: 1024) { t in
        let scene = t.reads(scene), far = t.writes(&far)
        let hit = scene.nearest(Ray(from: float3(float(t.index), 0, 10), along: float3(0, 0, -1)))
        far[t.own] = select(hit.isHit, hit.distance, -1)
    }
}
```

Triangles, boxes and curves, things that move while a picture is taken, and scenes of scenes. A ray with a closure is asked about what moves as well, in jobs and in pictures. If something has triangles and curves that both move, each gets a shape of its own. A shader can write the instances, and how many there are. `refit` is for shapes that only change a little. `rayShape` makes the result as small as it gets, which `makeRayShape` leaves to you.

## On the chip

Apple's GPUs draw a picture tile by tile. What pixels keep there never goes to memory, and a kernel can work on it in the middle of a pass:

```swift
let fill = Shader.fragment("fill", of: Place.self) { f, v in Targets(float4(0, 0, 0, 1)).keeping(Surface(color: …, height: v.at.x)) }
let light = Shader.kernel("light") { t in
    let surface = TileMemory<Surface>()[t.pixel], strength = t.value(float.self)
    TileColor<float4>()[t.pixel] = float4(surface.color) * strength
}

targets.tile = try gpu.makeTile(for: [fills], [lights])
try c.draw(into: targets) { d throws(GPUError) in
    for thing in things { try d.draw(thing) }
    try d.run(lights, GPUArguments(Float(3)))        // sees what all of them have kept
}
```

## What the GPU decides

- **What is drawn.** A kernel writes draws into a list (`gpu.makeList(of: Draws.self, count: n)`), and `d.draw(list)` does them. The program never hears of it. The same goes for jobs, with `Dispatches`.
- **How many.** The count of a job or a draw can be a number in memory: `.found(array)`.
- **Which function.** `gpu.makeFunctions([wood, stone, glass], for: kernel)` is a table, and the shader calls `materials[n](surface)`. What they are given and what they return is in the type of the table.

## Running totals and finding

```swift
let sums = try GPUScanPipeline(device: gpu, monoid: GPUMonoid<uint>.sum)       // or any other way to make one of two: { max($0, $1) }
try sums.scan(input: lengths, output: starts, count: n)

let find = try GPUCompactPipeline(device: gpu)
let visible = try find.compactIndices(flags: isVisible, count: n)        // the places of all that aren't 0, in order
```

Each can also take down its jobs in a submission of yours (`recordScan(into:…)`), so that the next job works with the result without a trip back. On an M4 Pro, with the trip:

| | GPU | One core |
| --- | ---: | ---: |
| Totals of a million numbers | 0.19 ms | 0.27 ms |
| Totals of three million | 0.28 ms | 0.77 ms |
| Finding in a million | 0.21 ms | 1.4 ms |

## How much it all changes

If a job has numbers that could be a little larger or smaller, `following` says how much everything that comes of them would change. The jobs stay as they are; each of them is written down once more, with the changes beside the values:

```swift
var directions = GPUDirections()
directions.put(v, for: weights)                                       // the weights go this way
try work.following(directions) { work throws(GPUError) in
    try run(&work)                                                    // jobs, and plans of jobs
    change = work.direction(of: result)                               // and so the result goes that way
}
```

It goes through branches, loops, memory, pictures, what threads do together, and products of matrices. A picture gets another one for its changes, with `directions.put(change, for: picture)`; its format needs numbers with a sign, as `.r32Float` has. This is the exact slope and no estimate, whatever the jobs do. If they work out slopes themselves, it says how much those change: see [swift-tensors](https://github.com/414141x0/swift-tensors). Jobs that have nothing to do with what changes cost nothing more, and a product of two matrices that both change is three products.

## Without a GPU

```swift
import GPUOnCPU

let device = CPUDevice()
try device.submit { c throws(GPUError) in try c.run(scale(count: n, from: from, to: to, factor: 2)) }
```

`CPUDevice` is a `GPUDevice` like any other: for machines without a GPU that one may use, and for tests. It takes arrays and kernels with all that they can do, groups and SIMD groups of 32 threads too, and answers as the GPU does. Textures, pictures, rays and lists throw an error. A shader becomes a list of steps there, each core does them for 32 threads at once, and nothing is compiled. Products of matrices go to the matrix unit of the processor, with [swift-simd](https://github.com/414141x0/swift-simd), and so do those that are followed. On an M4 Pro:

| | GPU | 12 cores |
| --- | ---: | ---: |
| 4 million numbers, scaled | 0.18 ms | 0.6 to 0.9 ms |
| `exp` of 4 million numbers | | 1.1 ms |
| 1024 × 1024 times the same | 0.4 ms | 1.2 to 1.5 ms |
| The same, and how much it changes if both do | 2.7 ms | 4.2 ms |

Before M4 and A18, Apple's processors have a matrix unit that Apple never described. It is left alone unless your own package asks for it: `.package(url: "https://github.com/414141x0/swift-simd.git", …, traits: ["AMX"])`.

Running our tests on both found a mistake in the GPU's compiler: see [swift-shaders](https://github.com/414141x0/swift-shaders#good-to-know).

## What a device can do

Most of what is here works on every GPU since M1 and A14. What doesn't is in `gpu.abilities`, so you can ask before you make a shader:

```swift
let shadows = gpu.abilities.contains(.rays) ? byRays : byMaps
```

From the Apple 10 family on, each core has a unit for matrices. `.fastSums` says so, and [swift-tensors](https://github.com/414141x0/swift-tensors) uses it by itself. `MetalDevice(prefersSums: true)` takes the same ways on a GPU without such units, so you can test them on any.

If groups of a kernel wait for each other, say how often, with `waiting` in its description. Then the GPU can tune for that. But only where `abilities` has `.waiting` is it sure that the others go on meanwhile. Where it doesn't, let nobody wait for ever: an iPhone ends work that takes too long, and what others had running with it.

GPUs before the Apple 9 family, which began with M3 and A17 Pro, build no scenes for rays (`.rays`), draw no meshes from lists of commands (`.foundMeshes`), and take the nearest pixel of a texture with 32 bits for each colour instead of mixing some (`.smoothFloats`). M1 and M2 do mix them.

## Looking for mistakes

`MetalDevice(reportsMistakes: true)` throws an error for an index that is too large. And with `MetalDevice(notes: { line, shader in print(shader, line) })`, shaders can write lines:

```swift
If(x > 2) { note("\(x) at \(t.index)") }          // job 2.500000 at 2
```

What makes a frame late is often a shader that is new. `MetalDevice(compiled: { shaders, seconds in … })` tells you of each, and `shaders[0].program.text` is what it does.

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

All tests pass on an M4 Pro and on iPhones with an A19 Pro and an A14. Where an older GPU lacks something, its `abilities` say so.

Networks that are Core ML packages run on the same GPU, but not through this package. Textures of which only parts are in memory can't be made here yet, though shaders can read them.

In simulators there is no Metal 4 and there are no rays, and shaders can't find textures by themselves: they are bound by the order in which they are among the arguments, samplers have to be made in the shader, and textures can't be picked from an array in memory. Another GPU is a class that implements `GPUDevice`, and makes its own code of a shader's `program`.

## Add it

```swift
.package(url: "https://github.com/414141x0/swift-gpu.git", .upToNextMinor(from: "0.8.6"))
.package(url: "https://github.com/414141x0/swift-shaders.git", .upToNextMinor(from: "0.2.5"))
```

and `.product(name: "GPU", package: "swift-gpu")`, `"GPUMetal"`, and `"Shaders"` and `"ShaderDialect"` from swift-shaders to the target. Needs Swift 6.4 and macOS, iOS, tvOS or visionOS 27. `Tools/audit.sh` compiles all but `GPUMetal` as Embedded Swift, and makes sure that what must not compile doesn't.

## Licence

MIT, see [LICENSE](LICENSE).
