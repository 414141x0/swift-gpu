// swift-tools-version: 6.4

import PackageDescription

let settings: [SwiftSetting] = [.enableExperimentalFeature("Lifetimes"), .swiftLanguageMode(.v6), .strictMemorySafety()]

let package = Package(
    name: "swift-gpu",
    platforms: [.macOS("27.0"), .iOS("27.0"), .tvOS("27.0"), .visionOS("27.0")],
    products: [
        .library(name: "GPU", targets: ["GPU"]),
        .library(name: "GPUMetal", targets: ["GPUMetal"]),
    ],
    targets: [
        .target(name: "GPU", swiftSettings: settings),
        .target(name: "GPUMetal", dependencies: ["GPU"], swiftSettings: settings),
        .testTarget(name: "GPUTests", dependencies: ["GPU", "GPUMetal"], swiftSettings: settings),
    ]
)
