import AVFoundation
import Foundation
import XCTest
@testable import GigaAMPlugin

final class GigaAMAdaptiveTests: XCTestCase {
    func testShortestProfileThatFitsActualMelFrames() {
        XCTAssertEqual(GigaAMAdaptivePolicy.profile(frameCount: 1), .short)
        XCTAssertEqual(GigaAMAdaptivePolicy.profile(frameCount: 512), .short)
        XCTAssertEqual(GigaAMAdaptivePolicy.profile(frameCount: 513), .main)
        XCTAssertEqual(GigaAMAdaptivePolicy.profile(frameCount: 1_024), .main)
        XCTAssertNil(GigaAMAdaptivePolicy.profile(frameCount: 1_025))
        XCTAssertNil(GigaAMAdaptivePolicy.profile(frameCount: 0))
    }

    func testShortRecordingDoesNotWaitForMaximum() throws {
        XCTAssertEqual(try GigaAMAdaptivePolicy.ranges(in: [Float](repeating: 0, count: 8_000)), [0..<8_000])
        XCTAssertEqual(try GigaAMAdaptivePolicy.ranges(in: []), [])
    }

    func testLongRecordingUsesQuietBoundaryWithoutGapsOrOverlap() throws {
        var samples = [Float](repeating: 0.5, count: 320_000)
        samples.replaceSubrange(140_000..<142_000, with: [Float](repeating: 0, count: 2_000))
        let ranges = try GigaAMAdaptivePolicy.ranges(in: samples)
        XCTAssertEqual(ranges.first?.lowerBound, 0)
        XCTAssertTrue((140_700...141_300).contains(try XCTUnwrap(ranges.first).upperBound))
        XCTAssertEqual(ranges.last?.upperBound, samples.count)
        XCTAssertTrue(ranges.allSatisfy { $0.count <= 156_800 })
        XCTAssertTrue(zip(ranges, ranges.dropFirst()).allSatisfy { $0.upperBound == $1.lowerBound })
    }
}

extension GigaAMAdaptiveTests {
    /// Opt in with an audited model directory and a JSON array containing
    /// absolute WAV paths and matching benchmark transcripts.
    @MainActor
    func testRealAdaptiveModelMatchesReference() async throws {
        guard #available(macOS 15, *) else { throw XCTSkip("Multifunction Core ML needs macOS 15") }
        let env = ProcessInfo.processInfo.environment
        guard let model = env["GIGAAM_COREML_MODEL_DIR"], let corpus = env["GIGAAM_COREML_CORPUS"] else {
            throw XCTSkip("Set GIGAAM_COREML_MODEL_DIR and GIGAAM_COREML_CORPUS")
        }
        let cache = URL(fileURLWithPath: env["GIGAAM_COREML_CACHE_DIR"] ?? NSTemporaryDirectory())
            .appendingPathComponent("typewhisper-gigaam-verified-test-cache")
        let fixtureURL = URL(fileURLWithPath: corpus)
        let fixtures = try JSONDecoder().decode([AdaptiveFixture].self, from: Data(contentsOf: fixtureURL))
        XCTAssertFalse(fixtures.isEmpty)
        let prepareStart = ContinuousClock.now
        let runtime = try await GigaAMAdaptiveRuntime.prepare(assets: .init(root: URL(fileURLWithPath: model)), cache: cache)
        print("Adaptive Core ML prepared in \(ContinuousClock.now - prepareStart)")
        for fixture in fixtures {
            let audio = try AVAudioFile(forReading: URL(fileURLWithPath: fixture.path))
            let format = audio.processingFormat
            XCTAssertEqual(format.sampleRate, 16_000)
            XCTAssertEqual(format.channelCount, 1)
            let buffer = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(audio.length)))
            try audio.read(into: buffer)
            let channel = try XCTUnwrap(buffer.floatChannelData)
            let samples = Array(UnsafeBufferPointer(start: channel[0], count: Int(buffer.frameLength)))
            let start = ContinuousClock.now
            let ranges = try GigaAMAdaptivePolicy.ranges(in: samples)
            let text = try ranges.map { try runtime.transcribe(samples[$0]) }
                .filter { !$0.isEmpty }.joined(separator: " ")
            XCTAssertEqual(text, fixture.text, fixture.path)
            print("\(URL(fileURLWithPath: fixture.path).lastPathComponent) \(ContinuousClock.now - start)")
        }
    }

    func testUntrustedAssetsFailBeforeCoreMLLoads() throws {
        let root = URL(fileURLWithPath: NSTemporaryDirectory()).appendingPathComponent(UUID().uuidString)
        let manager = FileManager.default
        try manager.createDirectory(at: root, withIntermediateDirectories: false)
        defer { try? manager.removeItem(at: root) }
        try Data([0, 0, 0, 0]).write(to: root.appendingPathComponent("e2e.f32"))
        XCTAssertThrowsError(try GigaAMAdaptiveAssets(root: root).validate()) {
            guard case GigaAMAdaptiveError.invalidAsset = $0 else { return XCTFail("Expected an asset error") }
        }
    }

    private struct AdaptiveFixture: Decodable {
        let path: String
        let text: String
    }
}

extension GigaAMAdaptiveTests {
    private enum Failure: Error { case encoder }

    func testOptionalEngineCanFallBackOnlyBeforePublishingProgress() throws {
        let samples = [Float](repeating: 0, count: GigaAMAdaptivePolicy.maximumSamples + 100)
        var published: [String] = []
        var failures = 0
        XCTAssertFalse(try GigaAMAdaptivePolicy.transcribe(
            samples, recognize: { _ in throw Failure.encoder },
            publish: { published.append($0) }, failed: { failures += 1 }
        ))
        XCTAssertEqual(published, [])
        XCTAssertEqual(failures, 1)
        var chunks = 0
        XCTAssertThrowsError(try GigaAMAdaptivePolicy.transcribe(
            samples, recognize: { _ in
                chunks += 1
                if chunks == 2 { throw Failure.encoder }
                return "First"
            }, publish: { published.append($0) }, failed: { failures += 1 }
        )) { XCTAssertTrue($0 is Failure) }
        XCTAssertEqual(published, ["First"])
        XCTAssertEqual(failures, 2)
    }

    func testProgressCancellationDoesNotDisableAccelerator() {
        var failures = 0
        XCTAssertThrowsError(try GigaAMAdaptivePolicy.transcribe(
            [0], recognize: { _ in "Phrase" }, publish: { _ in throw CancellationError() },
            failed: { failures += 1 }
        )) { XCTAssertTrue($0 is CancellationError) }
        XCTAssertEqual(failures, 0)
    }

    @MainActor
    func testUnloadedPreparationCannotReplaceNewGeneration() async throws {
        let preparation = GigaAMAdaptivePreparation<Int>()
        let barrier = SelfBarrier()
        var first: Task<Void, Never>?
        await withCheckedContinuation { (started: CheckedContinuation<Void, Never>) in
            first = preparation.start {
                await withCheckedContinuation { (finish: CheckedContinuation<Int, Never>) in
                    Task {
                        // Only the test releases this older generation after it is invalidated.
                        await barrier.store(finish)
                        started.resume()
                    }
                }
            }
        }
        XCTAssertNil(preparation.start { 99 })
        preparation.reset()
        let current = try XCTUnwrap(preparation.start { 2 })
        await current.value
        await barrier.release(1)
        await first?.value
        XCTAssertEqual(preparation.ready?.value, 2)
        preparation.reset()
        XCTAssertNil(preparation.ready)
    }

    private actor SelfBarrier {
        private var continuation: CheckedContinuation<Int, Never>?
        func store(_ continuation: CheckedContinuation<Int, Never>) { self.continuation = continuation }
        func release(_ value: Int) {
            continuation?.resume(returning: value)
            continuation = nil
        }
    }
}
