# ``GPUMetal``

The GPU of an Apple device, for code written against the module `GPU`.

## Overview

```swift
let gpu = try MetalDevice()
```

Shaders are written in the Metal Shading Language. A kernel and both functions of a pipeline get their arguments as `constant Arguments & [[buffer(0)]]`, a struct with the same members as the `GPUArguments`.

To draw into a window, adopt the texture of its drawable, and present it with the command buffer:

```swift
let target = try gpu.adopt(drawable.texture)
defer { gpu.release(target) }
try gpu.submit { c throws(GPUError) in
    try c.draw(GPUPass(target: target, clearColor: .zero, draws: draws))
    c.buffer.present(drawable)
}
```

## Topics

### Devices

- ``MetalDevice``
- ``MetalCommands``
- ``MetalDrawing``
