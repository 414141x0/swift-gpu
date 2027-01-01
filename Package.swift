// swift-tools-version: 6.4

import PackageDescription

let settings: [SwiftSetting] = [.enableExperimentalFeature("Lifetimes"), .swiftLanguageMode(.v6), .strictMemorySafety()]

let package = Package(
    name: "swift-gpu",
    platforms: [.macOS("27.0"), .iOS("27.0"), .tvOS("27.0"), .visionOS("27.0")],
    products: [
        .library(name: "GPU", targets: ["GPU"]),
        .library(name: "GPURays", targets: ["GPURays"]),
        .library(name: "GPUTensors", targets: ["GPUTensors"]),
        .library(name: "GPULists", targets: ["GPULists"]),
        .library(name: "GPUMetal", targets: ["GPUMetal"]),
    ],
    dependencies: [.package(url: "https://github.com/414141x0/swift-shaders.git", .upToNextMinor(from: "0.2.0")), .package(url: "https://github.com/414141x0/swift-sync", from: "0.2.1")],
    targets: [
        .target(name: "GPU", dependencies: [.product(name: "Shaders", package: "swift-shaders"), .product(name: "ShaderIR", package: "swift-shaders"), .product(name: "ShaderDialect", package: "swift-shaders")], swiftSettings: settings),
        .target(name: "GPURays", dependencies: ["GPU", .product(name: "ShaderRays", package: "swift-shaders")], swiftSettings: settings),
        .target(name: "GPUTensors", dependencies: ["GPU", .product(name: "ShaderTensors", package: "swift-shaders")], swiftSettings: settings),
        .target(name: "GPULists", dependencies: ["GPU", .product(name: "ShaderCommands", package: "swift-shaders")], swiftSettings: settings),
        // The header says how large everything is, so that Swift needs no pointers.
        .systemLibrary(name: "CMetalBytes"),
        .target(name: "GPUMetal", dependencies: ["GPU", "GPURays", "GPULists", "CMetalBytes", .product(name: "AIR", package: "swift-shaders"), .product(name: "ShaderRays", package: "swift-shaders"), .product(name: "ShaderCommands", package: "swift-shaders"), .product(name: "Sync", package: "swift-sync")], swiftSettings: settings + [.enableExperimentalFeature("SafeInteropWrappers")]),
        .testTarget(name: "GPUTests", dependencies: ["GPU", "GPURays", "GPUTensors", "GPULists", "GPUMetal", .product(name: "Sync", package: "swift-sync"), .product(name: "Shaders", package: "swift-shaders"), .product(name: "ShaderDialect", package: "swift-shaders")], swiftSettings: settings),
    ]
)
