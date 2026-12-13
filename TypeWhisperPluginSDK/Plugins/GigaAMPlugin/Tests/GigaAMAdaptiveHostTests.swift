import AVFoundation
import Foundation
import TypeWhisperPluginSDK
import TypeWhisperPluginSDKTesting
import XCTest
@testable import GigaAMPlugin

// The host provides this optional selector without adding a v1 SDK dependency.
extension PluginTestHostServices {
    @objc var keepsModelLoaded: Bool { userDefault(forKey: "typeWhisper.keepModelLoaded") as? Bool ?? false }
}

final class GigaAMAdaptiveHostTests: XCTestCase {
    func testRetentionIsOptInPersistsAcrossActivationsAndNotifiesOnlyOnChange() throws {
        let host = try PluginTestHostServices(shouldRestoreLoadedModelsPassively: false,
                                             modelDownloadRefusal: "No network during test")
        let plugin = GigaAMPlugin()
        plugin.activate(host: host)
        XCTAssertTrue(plugin.supportsModelRetention)
        XCTAssertFalse(plugin.keepModelLoaded)
        plugin.keepModelLoaded = true
        plugin.keepModelLoaded = true
        XCTAssertEqual(host.capabilitiesChangedCount, 1)
        XCTAssertTrue(host.keepsModelLoaded)
        XCTAssertFalse(plugin.shouldRestoreLoadedModelsPassively, "The host still gates engine selection")
        plugin.deactivate()
        XCTAssertFalse(plugin.supportsModelRetention)

        let next = GigaAMPlugin()
        next.activate(host: host)
        defer { next.deactivate() }
        XCTAssertTrue(next.keepModelLoaded)
        next.keepModelLoaded = false
        XCTAssertNil(host.userDefault(forKey: "typeWhisper.keepModelLoaded"))
        XCTAssertEqual(host.capabilitiesChangedCount, 2)
        XCTAssertNil(host.userDefault(forKey: "loadedModel"))
    }

    @MainActor
    func testRealV4PluginUsesOptionalBackendAndRespectsUnload() async throws {
        #if !APPSTORE && arch(arm64)
        guard #available(macOS 15, *) else { throw XCTSkip("Multifunction Core ML needs macOS 15") }
        let env = ProcessInfo.processInfo.environment
        guard let cpu = env["GIGAAM_MODEL_DIR"],
              let accelerated = env["GIGAAM_COREML_MODEL_DIR"],
              let audioPath = env["GIGAAM_AUDIO"] else {
            throw XCTSkip("Set GIGAAM_MODEL_DIR, GIGAAM_COREML_MODEL_DIR and GIGAAM_AUDIO")
        }
        let modelID = "gigaam-v4-rnnt"
        let host = try PluginTestHostServices(defaults: ["selectedModel": modelID], shouldRestoreLoadedModelsPassively: false,
                                             modelDownloadRefusal: "No network during test")
        let manager = FileManager.default
        let definition = try XCTUnwrap(GigaAMPlugin.availableModels.first { $0.id == modelID })
        let modelContainer = host.pluginDataDirectory
            .appendingPathComponent("models/models--TypeWhisper--gigaam-v4-onnx/snapshots")
        let snapshot = modelContainer.appendingPathComponent(try XCTUnwrap(definition.revision))
        try manager.createDirectory(at: snapshot, withIntermediateDirectories: true)
        for file in try manager.contentsOfDirectory(atPath: cpu) where file.hasSuffix(".onnx") || file.hasSuffix(".txt") {
            try manager.createSymbolicLink(at: snapshot.appendingPathComponent(file),
                                           withDestinationURL: URL(fileURLWithPath: cpu).appendingPathComponent(file).resolvingSymlinksInPath())
        }
        let audioURL = URL(fileURLWithPath: audioPath)
        let file = try AVAudioFile(forReading: audioURL)
        XCTAssertEqual(file.processingFormat.sampleRate, 16_000)
        XCTAssertEqual(file.processingFormat.channelCount, 1)
        let buffer = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: AVAudioFrameCount(file.length)))
        try file.read(into: buffer)
        let channel = try XCTUnwrap(buffer.floatChannelData)
        let clip = AudioData(samples: Array(UnsafeBufferPointer(start: channel[0], count: Int(buffer.frameLength))),
                             wavData: try Data(contentsOf: audioURL), duration: Double(buffer.frameLength) / 16_000)
        let plugin = GigaAMPlugin()
        plugin.activate(host: host)
        defer { plugin.deactivate() }
        plugin.triggerRestoreModel(forModel: modelID as NSString)
        await plugin.explicitModelLoadTask?.value
        XCTAssertTrue(plugin.isConfigured)
        let cpuReady = await plugin.waitForAdaptivePreparation()
        XCTAssertFalse(cpuReady)
        let cpuText = try await plugin.transcribe(audio: clip, language: "ru", translate: false, prompt: nil)
        XCTAssertFalse(cpuText.text.isEmpty)
        let cpuMedian = try await Self.sampleMedian(for: clip, plugin: plugin)

        let directory = host.pluginDataDirectory.appendingPathComponent("accelerators", isDirectory: true)
        try manager.createDirectory(at: directory, withIntermediateDirectories: true)
        try manager.createSymbolicLink(at: directory.appendingPathComponent(GigaAMAdaptiveAssets.directoryName),
                                       withDestinationURL: URL(fileURLWithPath: accelerated))
        plugin.triggerPrewarmModel()
        let prepared = await plugin.waitForAdaptivePreparation()
        XCTAssertTrue(prepared)
        let acceleratedText = try await plugin.transcribe(audio: clip, language: "ru", translate: false, prompt: nil)
        XCTAssertFalse(acceleratedText.text.isEmpty)
        XCTAssertEqual(acceleratedText.detectedLanguage, cpuText.detectedLanguage)
        let acceleratedMedian = try await Self.sampleMedian(for: clip, plugin: plugin)
        let stillAccelerated = await plugin.waitForAdaptivePreparation()
        XCTAssertTrue(stillAccelerated, "Inference must not silently fall back to ONNX during the model test")
        print("GigaAM plugin median CPU: \(cpuMedian); Adaptive Core ML: \(acceleratedMedian)")

        // The small controlled command must produce the same result through both backends.
        XCTAssertEqual(acceleratedText.text, cpuText.text)
        plugin.triggerAutoUnload()
        let afterUnload = await plugin.waitForAdaptivePreparation()
        XCTAssertFalse(plugin.isConfigured)
        XCTAssertFalse(afterUnload)
        XCTAssertEqual(host.userDefault(forKey: "loadedModel") as? String, modelID)

        // Simulate the selected engine becoming eligible while the global timer is still enabled.
        host.shouldRestoreLoadedModelsPassively = true
        plugin.keepModelLoaded = true
        let deadline = ContinuousClock.now.advanced(by: .seconds(30))
        while !plugin.isConfigured, ContinuousClock.now < deadline {
            try await Task.sleep(for: .milliseconds(50))
        }
        XCTAssertTrue(plugin.isConfigured)
        let warmedAgain = await plugin.waitForAdaptivePreparation()
        XCTAssertTrue(warmedAgain)
        plugin.triggerAutoUnload() // Also used for explicit unload requests, even when retained.
        XCTAssertFalse(plugin.isConfigured)
        let reset = await plugin.waitForAdaptivePreparation()
        XCTAssertFalse(reset)
        XCTAssertTrue(host.keepsModelLoaded)
        #else
        throw XCTSkip("The opt-in backend is not part of this distribution")
        #endif
    }

    private static func sampleMedian(for audio: AudioData, plugin: GigaAMPlugin) async throws -> Duration {
        var durations: [Duration] = []
        for _ in 0..<7 {
            let start = ContinuousClock.now
            _ = try await plugin.transcribe(audio: audio, language: "ru", translate: false, prompt: nil)
            durations.append(ContinuousClock.now - start)
        }
        return durations.sorted()[durations.count / 2]
    }
}
