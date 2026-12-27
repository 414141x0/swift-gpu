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
        // The header says how large everything is, so that Swift needs no pointers.
        .systemLibrary(name: "CMetalBytes"),
        .target(name: "GPUMetal", dependencies: ["GPU", "CMetalBytes"], swiftSettings: settings + [.enableExperimentalFeature("SafeInteropWrappers")]),
        .testTarget(name: "GPUTests", dependencies: ["GPU", "GPUMetal"], swiftSettings: settings),
    ]
)
