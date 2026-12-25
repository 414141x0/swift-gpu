# ``GPUMetal``

The GPU of an Apple device, for code written against the module `GPU`.

## Overview

```swift
var gpu = try MetalDevice()
```

Shaders are written in the Metal Shading Language. Both functions of a pipeline get the arguments of a draw as `constant Arguments& [[buffer(0)]]`, a struct with the members that were appended to `GPUArguments`.

## Topics

### Devices

- ``MetalDevice``
