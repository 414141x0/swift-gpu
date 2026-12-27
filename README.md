# swift-gpu

A small layer over the GPU: memory with addresses, pictures, shaders, and draws that say what they read. There are no binding tables, no descriptor sets and no render state to keep track of. A shader gets one struct, and that struct has pointers in it.

```swift
import GPU
import GPUMetal

var gpu = try MetalDevice()
let pipeline = try gpu.makePipeline(GPUPipelineDescriptor(source: shaders, vertex: "corner", fragment: "color", target: .rgba8))
let target = try gpu.makeTexture(width: 256, height: 256, format: .rgba8)

let corners: [SIMD4<Float>] = [[-1, -1, 0, 1], [1, -1, 0, 1], [-1, 1, 0, 1], [1, 1, 0, 1]]
let buffer = try gpu.makeBuffer(byteCount: 64)
try gpu.write(corners.span.bytes, to: buffer)

var arguments = GPUArguments()                    // struct Arguments {
arguments.append(buffer.address)                  //     const device float4* corners;
arguments.append(SIMD4<Float>(1, 0, 0, 1))        //     float4 color;
                                                  // };
let draw = GPUDraw(pipeline, instanceCount: 1, arguments: arguments, buffers: [buffer])
let pixels = try gpu.render([draw], to: target, clearColor: [0, 0, 0, 1])
```

- **`GPU`** has the types and the `GPUDevice` protocol. It is strictly memory-safe, depends on nothing, and works in Embedded Swift.
- **`GPUMetal`** has `MetalDevice`, which does the work with Metal. Handles that were released and ranges outside of a buffer throw instead of crashing.

For what changes over time there are `GPUArena`, memory for what stays, and `GPUFrameBuffer`, memory for what is new in each frame.

Shaders can also compute:

```swift
let kernel = try gpu.makeKernel(source: shaders, function: "scale")
try gpu.wait(for: gpu.submit([GPUJob(kernel, count: 100_000, arguments: arguments, buffers: [from, to])]))
let results = try gpu.values(of: to, count: 100_000, repeating: Float(0))
```

There is no depth yet. Another device is a type that implements the 15 requirements of `GPUDevice`.

## Add it

```swift
.package(url: "https://github.com/414141x0/swift-gpu.git", from: "0.4.0")
```

and `.product(name: "GPU", package: "swift-gpu")` and `"GPUMetal"` to the target. Needs Swift 6.4.

## Licence

MIT, see [LICENSE](LICENSE).
