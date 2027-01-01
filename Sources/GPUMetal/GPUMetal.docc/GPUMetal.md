# ``GPUMetal``

The GPU of an Apple device, for code written against the module `GPU`.

## Overview

```swift
let gpu = try MetalDevice()
```

Work goes to the GPU with Metal 4, or with Metal as it was before where there is no other. Shaders are written in Swift, and the device hands the driver what it makes of them: there is no source text and no library file.

While you look for a mistake, take `MetalDevice(reportsMistakes: true)`. If a shader uses an index that there isn't, waiting for its work throws an error that says which, and of which array.

To draw into a window, adopt the texture of its drawable, and present it with the work:

```swift
let target = try gpu.adopt(drawable.texture)
defer { gpu.release(target) }
try gpu.submit { c throws(GPUError) in
    try c.draw(GPUPass(target: target, clearColor: .zero, draws: draws))
    c.present(drawable)
}
```

## Topics

### Devices

- ``MetalDevice``
- ``MetalCommands``
- ``MetalDrawing``
