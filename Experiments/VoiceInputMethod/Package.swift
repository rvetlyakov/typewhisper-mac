// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "VoiceInputMethod",
    platforms: [.macOS(.v14)],
    targets: [
        .target(name: "VoiceComposition"),
        .executableTarget(name: "VoiceInputMethod", dependencies: ["VoiceComposition"]),
        .testTarget(name: "VoiceCompositionTests", dependencies: ["VoiceComposition"]),
    ]
)
