import XCTest
import TypeWhisperPluginSDK
#if SWIFT_PACKAGE
@_spi(Testing) import TypeWhisperPluginSDKTesting
@testable import GigaAMPlugin
#else
@testable import TypeWhisper
#endif

final class GigaAMPluginTests: XCTestCase {
    #if SWIFT_PACKAGE
    func testDeletingModelAlsoRemovesOnlyItsStreamingBundle() async throws {
        let host = try PluginTestHostServices(shouldRestoreLoadedModelsPassively: false)
        let plugin = GigaAMPlugin()
        plugin.activate(host: host)
        defer { plugin.deactivate() }
        let streaming = host.pluginDataDirectory.appendingPathComponent("models/streaming")
        let target = streaming.appendingPathComponent("v4_rnnt")
        let other = streaming.appendingPathComponent("multilingual_v2_rnnt")
        try FileManager.default.createDirectory(at: target, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: other, withIntermediateDirectories: true)
        try Data("v4".utf8).write(to: target.appendingPathComponent("sentinel"))
        try Data("multilingual".utf8).write(to: other.appendingPathComponent("sentinel"))
        try await plugin.deleteDownloadedModel("gigaam-v4-rnnt")
        XCTAssertFalse(FileManager.default.fileExists(atPath: target.path))
        XCTAssertTrue(FileManager.default.fileExists(atPath: other.appendingPathComponent("sentinel").path))
    }
    #endif

    func testSupportedLanguagesFollowModelSelection() {
        let plugin = GigaAMPlugin()
        XCTAssertEqual(plugin.providerId, "gigaam")
        XCTAssertEqual(plugin.supportedLanguages, ["ru"])
        XCTAssertFalse(plugin.supportsTranslation)
        XCTAssertFalse(plugin.isConfigured)
        XCTAssertEqual(plugin.availableModels.map(\.languageCount), [1, 2, 21])
        plugin.selectModel("gigaam-v4-rnnt")
        XCTAssertEqual(plugin.supportedLanguages, ["ru", "en"])
        plugin.selectModel("gigaam-multilingual-v2-rnnt")
        XCTAssertEqual(plugin.supportedLanguages.count, 21)
        XCTAssertTrue(plugin.supportedLanguages.contains("de"))
        plugin.selectModel("gigaam-v3-e2e-rnnt")
        XCTAssertEqual(plugin.supportedLanguages, ["ru"])
    }

    func testLanguageVectorUsesExportedSlotsAndFallsBackToDetection() {
        let cases: [(String?, Int)] = [(nil, 0), ("zh", 0), ("ru", 1), ("en-US", 2), ("de", 16), ("tt", 21)]
        for (language, slot) in cases {
            var expected = [Float](repeating: 0, count: 32)
            expected[slot] = 1
            XCTAssertEqual(GigaAMModelFiles.multilingualV2.languageVector(for: language), expected)
        }
        XCTAssertNil(GigaAMModelFiles.v3.languageVector(for: "ru"))
        XCTAssertNil(GigaAMModelFiles.v4.languageVector(for: "en"))
    }

    func testFirstHeadTokensSkipEmptySteps() throws {
        // Three steps, two heads, one item: the first head emitted 5, nothing, 7.
        XCTAssertEqual(try GigaAMRuntime.firstHeadTokens([5, 9, -1, 8, 7, -1], shape: [3, 2, 1]), [5, 7])
        XCTAssertThrowsError(try GigaAMRuntime.firstHeadTokens([5, 9], shape: [1, 1, 2]))
        XCTAssertThrowsError(try GigaAMRuntime.firstHeadTokens([5], shape: [1, 2, 1]))
    }

    func testPreprocessorShipsWithThePlugin() throws {
        let url = try XCTUnwrap(GigaAMPlugin.preprocessorURL)
        XCTAssertGreaterThan(try Data(contentsOf: url).count, 10_000)
    }

    func testVocabularyJoinsWordPiecesAndPunctuation() throws {
        let vocabulary = try GigaAMVocabulary(text: """
        <unk> 0
        . 1
        , 2
        ▁ 3
        ▁При 4
        вет 5
        ▁мир 6
        ▁— 7
        ▁« 8
        » 9
        <blk> 10
        """)
        XCTAssertEqual(vocabulary.blankID, 10)
        XCTAssertEqual(vocabulary.text(for: [4, 5, 2, 6, 1]), "Привет, мир.")
        XCTAssertEqual(vocabulary.text(for: [4, 5, 7, 6]), "Привет — мир")
        XCTAssertEqual(vocabulary.text(for: [4, 5, 8, 6, 9, 1]), "Привет «мир».")
        XCTAssertEqual(vocabulary.text(for: [3, 6, 3, 1]), "мир.")
    }

    func testVocabularyRejectsFilesWithoutBlank() {
        XCTAssertThrowsError(try GigaAMVocabulary(text: "a 0\nb 1"))
        XCTAssertThrowsError(try GigaAMVocabulary(text: "broken"))
    }

    func testShortAudioIsPaddedToOneSecond() {
        XCTAssertEqual(GigaAMRuntime.paddedToMinimumDuration([0.5]).count, 16_000)
        XCTAssertEqual(GigaAMRuntime.paddedToMinimumDuration([Float](repeating: 0, count: 20_000)).count, 20_000)
    }

    func testArgmaxPicksTheFirstMaximum() {
        XCTAssertEqual(GigaAMRuntime.argmax([0.1, 0.9, 0.3, 0.9]), 1)
    }

    func testStreamingAudioBufferPreservesFFTOverlapAcrossPackets() {
        var buffer = GigaAMStreamingAudioBuffer(fftSize: 400, hopSize: 160)
        let samples = (0..<881).map { Float($0) }
        XCTAssertTrue(buffer.append(Array(samples[0..<399])).isEmpty)
        XCTAssertEqual(buffer.append(Array(samples[399..<400])), Array(samples[0..<400]))
        XCTAssertEqual(buffer.pendingSampleCount, 240)
        XCTAssertTrue(buffer.append(Array(samples[400..<559])).isEmpty)
        XCTAssertEqual(buffer.append(Array(samples[559..<560])), Array(samples[160..<560]))
        XCTAssertEqual(buffer.append(Array(samples[560..<881])), Array(samples[320..<880]))
        XCTAssertEqual(buffer.pendingSampleCount, 241)
        XCTAssertTrue(buffer.append([]).isEmpty)
        buffer.reset()
        XCTAssertEqual(buffer.pendingSampleCount, 0)
        XCTAssertEqual(buffer.append(Array(samples[0..<400])), Array(samples[0..<400]))
    }

    func testStreamingAudioBufferFramingDoesNotDependOnPacketBoundaries() {
        let samples = (0..<1_537).map { Float($0) }
        func windows(_ waveform: [Float]) -> [[Float]] {
            guard waveform.count >= 400 else { return [] }
            return stride(from: 0, through: waveform.count - 400, by: 160).map {
                Array(waveform[$0..<($0 + 400)])
            }
        }

        var whole = GigaAMStreamingAudioBuffer(fftSize: 400, hopSize: 160)
        let expected = windows(whole.append(samples))
        for packetSize in [1, 159, 160, 399, 512, 1_000] {
            var split = GigaAMStreamingAudioBuffer(fftSize: 400, hopSize: 160)
            var actual: [[Float]] = []
            for start in stride(from: 0, to: samples.count, by: packetSize) {
                actual.append(contentsOf: windows(split.append(Array(samples[start..<min(start + packetSize, samples.count)]))))
            }
            XCTAssertEqual(actual, expected, "packet size: \(packetSize)")
            XCTAssertEqual(split.pendingSampleCount, whole.pendingSampleCount)
        }
    }

    func testStatefulRNNTDecodingMatchesUninterruptedDecoding() throws {
        // Blank advances the encoder frame but not the recurrent predictor.
        // Frame 2 reaches the per-frame token limit without emitting a blank.
        let emissions = [[5, 0], [0], [7, 8, 9], [0]]
        func run(_ packets: [Int]) throws -> (tokens: [Int], predictorTokens: [Int], predictorStates: [Int]) {
            var decoder = GigaAMGreedyDecoder<Int, Int>(blankID: 0, initialState: 0, maxTokensPerFrame: 3)
            var tokens: [Int] = []
            var predictorTokens: [Int] = []
            var predictorStates: [Int] = []
            var frameOffset = 0
            var cursors = [Int](repeating: 0, count: emissions.count)
            for count in packets {
                let emitted = try decoder.decode(frameCount: count) { token, state in
                    predictorTokens.append(token)
                    predictorStates.append(state)
                    return (token, state + 1)
                } selectToken: { frame, _ in
                    let index = frameOffset + frame
                    let token = emissions[index][cursors[index]]
                    cursors[index] += 1
                    return token
                }
                tokens.append(contentsOf: emitted)
                frameOffset += count
            }
            return (tokens, predictorTokens, predictorStates)
        }

        let whole = try run([4])
        let split = try run([1, 0, 1, 1, 1])
        XCTAssertEqual(whole.tokens, [5, 7, 8, 9])
        XCTAssertEqual(whole.predictorTokens, [0, 5, 7, 8, 9])
        XCTAssertEqual(whole.predictorStates, [0, 1, 2, 3, 4])
        XCTAssertEqual(split.tokens, whole.tokens)
        XCTAssertEqual(split.predictorTokens, whole.predictorTokens)
        XCTAssertEqual(split.predictorStates, whole.predictorStates)
    }

    func testStreamingContextChoicesMatchGigaAMV4() {
        XCTAssertEqual(GigaAMStreamingContext.allCases.map(\.rawValue), [160, 320, 640])
    }

    func testStreamingFeatureBufferPreservesChannelOrderAndPadsOnlyFinalPacket() throws {
        var buffer = GigaAMStreamingFeatureBuffer(channels: 2, framesPerPacket: 4)
        XCTAssertTrue(try buffer.append([1, 2, 11, 12], frameCount: 2).isEmpty)
        let packets = try buffer.append([3, 4, 5, 6, 7, 13, 14, 15, 16, 17], frameCount: 5)
        XCTAssertEqual(packets.count, 1)
        XCTAssertEqual(packets.first?.values, [1, 2, 3, 4, 11, 12, 13, 14])
        XCTAssertEqual(packets.first?.validFrames, 4)
        let tail = try XCTUnwrap(buffer.finish())
        XCTAssertEqual(tail.values, [5, 6, 7, 0, 15, 16, 17, 0])
        XCTAssertEqual(tail.validFrames, 3)
        XCTAssertEqual(tail.paddedFrames, 4)
        XCTAssertNil(buffer.finish())
    }

    func testStreamingFeatureBufferEmitsEveryCompletePacket() throws {
        var buffer = GigaAMStreamingFeatureBuffer(channels: 2, framesPerPacket: 2)
        let packets = try buffer.append([1, 2, 3, 4, 5, 11, 12, 13, 14, 15], frameCount: 5)
        XCTAssertEqual(packets.map(\.values), [[1, 2, 11, 12], [3, 4, 13, 14]])
        XCTAssertEqual(buffer.finish()?.values, [5, 0, 15, 0])
    }

    func testStreamingFeatureBufferRejectsInvalidShapeWithoutConsumingAudio() throws {
        var buffer = GigaAMStreamingFeatureBuffer(channels: 2, framesPerPacket: 2)
        XCTAssertTrue(try buffer.append([1, 11], frameCount: 1).isEmpty)
        XCTAssertThrowsError(try buffer.append([2], frameCount: 1))
        XCTAssertThrowsError(try buffer.append([], frameCount: -1))
        XCTAssertThrowsError(try buffer.append([], frameCount: Int.max))
        let packets = try buffer.append([2, 12], frameCount: 1)
        XCTAssertEqual(packets.first?.values, [1, 2, 11, 12])
        XCTAssertNil(buffer.finish())
    }

    func testStreamingAudioConfigurationMatchesBundledPreprocessor() throws {
        let manifest = try Self.streamingManifest(extraFields: """
        , "fft_size": 320, "hop_size": 160, "feature_channels": 64, "center": false
        """)
        let config = try manifest.audioConfiguration()
        XCTAssertEqual(config.channels, 64)
        var buffer = GigaAMStreamingAudioBuffer(fftSize: config.fftSize, hopSize: config.hopSize)
        XCTAssertTrue(buffer.append(Array(repeating: 0, count: 319)).isEmpty)
        XCTAssertEqual(buffer.append([0]).count, 320)
        XCTAssertEqual(buffer.pendingSampleCount, 160)
        XCTAssertEqual(buffer.append(Array(repeating: 0, count: 160)).count, 320)
        XCTAssertThrowsError(try Self.streamingManifest().audioConfiguration())
        let incompatible = try Self.streamingManifest(extraFields: """
        , "fft_size": 400, "hop_size": 160, "feature_channels": 64, "center": false
        """)
        XCTAssertThrowsError(try incompatible.audioConfiguration())
    }

    func testStreamingManifestUsesExportedFrameGeometry() throws {
        let manifest = try Self.streamingManifest()
        try manifest.validateStates()
        XCTAssertEqual(try manifest.melFramesPerPacket(context: .balanced, dynamicContext: false), 32)
        XCTAssertThrowsError(try manifest.melFramesPerPacket(context: .lowLatency, dynamicContext: false))
        XCTAssertEqual(try GigaAMStreamingContext.allCases.map {
            try manifest.melFramesPerPacket(context: $0, dynamicContext: true)
        }, [16, 32, 64])
    }

    func testStreamingManifestRejectsInvalidStateShapesAndGraphPaths() throws {
        for shape in ["[-1, 4]", "[9223372036854775807, 2]", "[67108865]"] {
            let manifest = try Self.streamingManifest(shape: shape)
            XCTAssertThrowsError(try manifest.validateStates())
        }
        let unsafe = try Self.streamingManifest(frontend: "../outside.onnx")
        XCTAssertThrowsError(try unsafe.validateStates())
        let badGeometry = try Self.streamingManifest(frameShift: 25)
        XCTAssertThrowsError(try badGeometry.melFramesPerPacket(context: .balanced, dynamicContext: false))
    }

    private static func streamingManifest(
        shape: String = "[1, 4, 8]", frontend: String = "v4_rnnt_320ms_stream_frontend.onnx", frameShift: Int = 40,
        batched: Bool = false, extraFields: String = ""
    ) throws -> GigaAMStreamingManifest {
        let json = """
        {
          "model_name": "v4_rnnt_320ms",
          "future_context_ms": 320,
          "batched": \(batched),
          "subsampling_factor": 4,
          "frame_shift_ms": \(frameShift),
          "encoder_dim": 512,
          "frontend": {"file": "\(frontend)", "states": [{"shape": [1, 4], "dtype": "int64"}]},
          "step": {"file": "v4_rnnt_320ms_stream_step.onnx"},
          "states": [{"shape": \(shape), "dtype": "float32"}]\(extraFields)
        }
        """
        return try JSONDecoder().decode(GigaAMStreamingManifest.self, from: Data(json.utf8))
    }

    func testStreamingAssetsAcceptMultilingualExternalTensorInventory() throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        var inventory: [String: Int64] = [:]
        for index in 0..<537 {
            let name = "tensor-\(index).data"
            try Data([1]).write(to: directory.appendingPathComponent(name))
            inventory[name] = 1
        }
        XCTAssertTrue(GigaAMStreamingAssets.hasFiles(in: directory, required: ["tensor-0.data"], inventory: inventory))
        try FileManager.default.removeItem(at: directory.appendingPathComponent("tensor-536.data"))
        XCTAssertFalse(GigaAMStreamingAssets.hasFiles(in: directory, required: ["tensor-0.data"], inventory: inventory))
    }

    func testStreamingAssetsRequireCompleteExternalWeights() throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
        defer { try? FileManager.default.removeItem(at: directory) }
        let graph = directory.appendingPathComponent("step.onnx")
        let weights = directory.appendingPathComponent("step_weights.data")
        let required = ["step.onnx"]
        let inventory: [String: Int64] = ["step.onnx": 3, "step_weights.data": 4]
        try Data([1, 2, 3]).write(to: graph)
        XCTAssertFalse(GigaAMStreamingAssets.hasFiles(in: directory, required: required, inventory: inventory))
        try Data([1, 2]).write(to: weights)
        XCTAssertFalse(GigaAMStreamingAssets.hasFiles(in: directory, required: required, inventory: inventory))
        try Data([1, 2, 3, 4]).write(to: weights)
        XCTAssertTrue(GigaAMStreamingAssets.hasFiles(in: directory, required: required, inventory: inventory))
        XCTAssertFalse(GigaAMStreamingAssets.hasFiles(in: directory, required: required, inventory: nil))
        XCTAssertFalse(GigaAMStreamingAssets.hasFiles(
            in: directory, required: required, inventory: ["step_weights.data": 4]
        ))
        XCTAssertFalse(GigaAMStreamingAssets.hasFiles(
            in: directory, required: required, inventory: ["step.onnx": 3, "../escape": 4]
        ))
    }

    func testStreamingCacheRequiresAllNextStateOutputsBeforeUpdating() throws {
        var cache = GigaAMStreamingCache(prefix: "front", values: [10, 20])
        XCTAssertEqual(cache.inputs, ["front_0": 10, "front_1": 20])
        XCTAssertEqual(cache.outputNames, ["next_front_0", "next_front_1"])
        XCTAssertThrowsError(try cache.advance(outputs: ["next_front_0": 11]))
        XCTAssertEqual(cache.inputs, ["front_0": 10, "front_1": 20])
        try cache.advance(outputs: ["next_front_0": 11, "next_front_1": 21, "unrelated": 99])
        XCTAssertEqual(cache.inputs, ["front_0": 11, "front_1": 21])
    }

    func testStreamingManifestRejectsBatchedAndCTCExports() throws {
        let batched = try Self.streamingManifest(batched: true)
        XCTAssertThrowsError(try batched.validateStates())
        let ctc = try Self.streamingManifest(extraFields: """
        , "ctc_labels": ["raw", "e2e"]
        """)
        XCTAssertThrowsError(try ctc.validateStates())
    }

    func testStreamingManifestUsesCheckpointDecoderParameters() throws {
        let manifest = try Self.streamingManifest(extraFields: """
        , "prediction_hidden_size": 384, "prediction_layers": 2, "max_symbols_per_step": 10
        """)
        let config = try manifest.decoderConfiguration()
        XCTAssertEqual(config.hiddenSize, 384)
        XCTAssertEqual(config.layers, 2)
        XCTAssertEqual(config.maxSymbols, 10)
        XCTAssertThrowsError(try Self.streamingManifest().decoderConfiguration())
        let malformed = try Self.streamingManifest(extraFields: """
        , "prediction_hidden_size": 384, "prediction_layers": 0, "max_symbols_per_step": 10
        """)
        XCTAssertThrowsError(try malformed.decoderConfiguration())
    }

    func testStreamingIsNotAdvertisedWithoutInstalledModelAssets() {
        let plugin = GigaAMPlugin()
        for model in plugin.availableModels {
            plugin.selectModel(model.id)
            XCTAssertFalse(plugin.supportsStreaming)
            XCTAssertNil(plugin.liveTranscriptionPlugin(forModelId: model.id))
        }
    }

    /// The real streaming model is opt-in. Unlike a mock graph, this checks the actual
    /// frontend, Zapformer caches, RNN-T graphs and the bundled feature extractor.
    func testRealStreamingModelIsIndependentOfAudioPacketBoundaries() throws {
        let environment = ProcessInfo.processInfo.environment
        guard let directory = environment["GIGAAM_STREAMING_MODEL_DIR"],
              let audio = environment["GIGAAM_AUDIO"] else {
            throw XCTSkip("Set GIGAAM_STREAMING_MODEL_DIR and GIGAAM_AUDIO to run streaming inference")
        }
        let files = try XCTUnwrap(GigaAMModelFiles(rawValue: environment["GIGAAM_MODEL"] ?? GigaAMModelFiles.v4.rawValue))
        let modelURL = URL(fileURLWithPath: directory)
        let contexts = GigaAMStreamingRuntime.availableContexts(in: modelURL, files: files)
        XCTAssertFalse(contexts.isEmpty)
        let benchmark = environment["GIGAAM_BENCHMARK"] == "1"
        let initializationStart = ProcessInfo.processInfo.systemUptime
        let runtime = try GigaAMStreamingRuntime(
            directory: modelURL, files: files, preprocessorURL: try XCTUnwrap(GigaAMPlugin.preprocessorURL)
        )
        if benchmark {
            let initializationMs = (ProcessInfo.processInfo.systemUptime - initializationStart) * 1_000
            print("GIGAAM_BENCHMARK_COLD_INIT_MS=\(initializationMs)")
        }
        let samples = try Self.pcmSamples(Data(contentsOf: URL(fileURLWithPath: audio)))
        XCTAssertGreaterThan(samples.count, 16_000, "Use a speech fixture longer than one second")
        let language = environment["GIGAAM_LANGUAGE"]
        for context in contexts {
            func transcribe(packetSize: Int) throws -> (text: String, tokens: [Int], hadPartial: Bool) {
                let startTime = ProcessInfo.processInfo.systemUptime
                var state = try runtime.makeState(context: context, language: language)
                let audioStart = ProcessInfo.processInfo.systemUptime
                var firstPartial: (computeMs: Double, audioMs: Double)?
                for start in stride(from: 0, to: samples.count, by: packetSize) {
                    let end = min(start + packetSize, samples.count)
                    let text = try runtime.append(Array(samples[start..<end]), to: &state)
                    if firstPartial == nil, !text.isEmpty {
                        firstPartial = ((ProcessInfo.processInfo.systemUptime - audioStart) * 1_000,
                                        Double(end) / 16)
                    }
                }
                let finalizationStart = ProcessInfo.processInfo.systemUptime
                let text = try runtime.finish(&state)
                if benchmark {
                    let endTime = ProcessInfo.processInfo.systemUptime
                    let warmStartMs = (audioStart - startTime) * 1_000
                    let finalizationMs = (endTime - finalizationStart) * 1_000
                    let realTimeFactor = (endTime - audioStart) / (Double(samples.count) / 16_000)
                    print("GIGAAM_BENCHMARK context_ms=\(context.rawValue) packet_samples=\(packetSize) "
                          + "state_init_ms=\(warmStartMs) first_partial_compute_ms=\(firstPartial?.computeMs ?? -1) "
                          + "first_partial_audio_ms=\(firstPartial?.audioMs ?? -1) finalize_ms=\(finalizationMs) "
                          + "rtf=\(realTimeFactor)")
                }
                return (text, state.tokens, firstPartial != nil)
            }

            let first = try transcribe(packetSize: 1_600)
            let second = try transcribe(packetSize: 5_603)
            XCTAssertFalse(first.text.isEmpty)
            XCTAssertTrue(first.hadPartial, "Expected text before finishing; context: \(context.rawValue) ms")
            XCTAssertEqual(first.text, second.text, "Context: \(context.rawValue) ms")
            XCTAssertEqual(first.tokens, second.tokens, "Context: \(context.rawValue) ms")
            print("GIGAAM_STREAMING_\(context.rawValue) \(first.text)")
            if let referencePath = environment["GIGAAM_STREAMING_REFERENCE"] {
                let reference = try JSONDecoder().decode(
                    [String: [Int]].self, from: Data(contentsOf: URL(fileURLWithPath: referencePath))
                )
                XCTAssertEqual(first.tokens, try XCTUnwrap(reference[String(context.rawValue)]))
            }
        }
    }

    func testRealStreamingSessionRejectsUseAfterCancellationAndFinish() async throws {
        let environment = ProcessInfo.processInfo.environment
        guard let directory = environment["GIGAAM_STREAMING_MODEL_DIR"],
              let audio = environment["GIGAAM_AUDIO"] else {
            throw XCTSkip("Set GIGAAM_STREAMING_MODEL_DIR and GIGAAM_AUDIO to run streaming inference")
        }
        let files = try XCTUnwrap(GigaAMModelFiles(rawValue: environment["GIGAAM_MODEL"] ?? GigaAMModelFiles.v4.rawValue))
        let modelURL = URL(fileURLWithPath: directory)
        let context = try XCTUnwrap(GigaAMStreamingRuntime.availableContexts(in: modelURL, files: files).first)
        let runtime = try GigaAMStreamingRuntime(
            directory: modelURL, files: files, preprocessorURL: try XCTUnwrap(GigaAMPlugin.preprocessorURL)
        )
        let samples = try Self.pcmSamples(Data(contentsOf: URL(fileURLWithPath: audio)))
        let cancelled = try GigaAMLiveSession(runtime: runtime, context: context, language: nil,
                                               detectedLanguage: nil, onProgress: { _ in true })
        try await cancelled.appendAudio(samples: Array(samples.prefix(1_600)))
        await cancelled.cancel()
        do {
            try await cancelled.appendAudio(samples: [0])
            XCTFail("Cancelled session accepted audio")
        } catch is CancellationError {
            // Expected.
        }
        do {
            _ = try await cancelled.finish()
            XCTFail("Cancelled session finished")
        } catch is CancellationError {
            // Expected.
        }
        let completed = try GigaAMLiveSession(runtime: runtime, context: context, language: nil,
                                               detectedLanguage: nil, onProgress: { _ in true })
        try await completed.appendAudio(samples: samples)
        let result = try await completed.finish()
        XCTAssertFalse(result.text.isEmpty)
        do {
            _ = try await completed.finish()
            XCTFail("Completed session finished a second time")
        } catch is CancellationError {
            // Expected.
        }
    }

    func testChunkAfterMidSentenceCutStartsLowercase() {
        let progress = GigaAMTranscriptProgress()
        XCTAssertEqual(progress.continuing("Спустя десять лет"), "Спустя десять лет")
        _ = progress.append("Спустя десять лет")
        XCTAssertEqual(progress.continuing("Эта истина верна."), "эта истина верна.")
        _ = progress.append("эта истина верна.")
        XCTAssertEqual(progress.continuing("Новое предложение."), "Новое предложение.")
        XCTAssertEqual(progress.continuing("США подписали"), "США подписали")
    }

    func testTranscriptProgressJoinsChunks() {
        let progress = GigaAMTranscriptProgress()
        XCTAssertEqual(progress.append("Первая часть."), "Первая часть.")
        XCTAssertEqual(progress.append(""), "Первая часть.")
        XCTAssertEqual(progress.append("Вторая часть."), "Первая часть. Вторая часть.")
    }

    /// Opt-in check against the real model: set GIGAAM_MODEL_DIR to a directory with the
    /// downloaded model files, GIGAAM_AUDIO to a 16 kHz mono 16-bit WAV file, and
    /// optionally GIGAAM_MODEL to the model's file prefix and GIGAAM_LANGUAGE to a language code.
    func testTranscribesRealAudioWhenModelIsAvailable() throws {
        let environment = ProcessInfo.processInfo.environment
        guard let modelPath = environment["GIGAAM_MODEL_DIR"], let audioPath = environment["GIGAAM_AUDIO"] else {
            throw XCTSkip("Set GIGAAM_MODEL_DIR and GIGAAM_AUDIO to run the model")
        }
        let runtime = try GigaAMRuntime(
            modelDirectory: URL(fileURLWithPath: modelPath),
            files: try XCTUnwrap(GigaAMModelFiles(rawValue: environment["GIGAAM_MODEL"] ?? GigaAMModelFiles.v3.rawValue)),
            preprocessorURL: try XCTUnwrap(GigaAMPlugin.preprocessorURL)
        )
        let samples = try Self.pcmSamples(Data(contentsOf: URL(fileURLWithPath: audioPath)))
        let start = Date()
        let text = try runtime.transcribe(samples, language: environment["GIGAAM_LANGUAGE"])
        print("GIGAAM_MS \(Int(Date().timeIntervalSince(start) * 1000))")
        print("GIGAAM_TRANSCRIPT \(text)")
        XCTAssertFalse(text.isEmpty)
    }

    /// 16-bit PCM samples from the "data" chunk of a RIFF/WAVE file.
    private static func pcmSamples(_ data: Data) throws -> [Float] {
        let bytes = [UInt8](data)
        var offset = 12
        while offset + 8 <= bytes.count {
            let id = String(decoding: bytes[offset..<offset + 4], as: UTF8.self)
            let size = Int(bytes[offset + 4]) | Int(bytes[offset + 5]) << 8
                | Int(bytes[offset + 6]) << 16 | Int(bytes[offset + 7]) << 24
            if id == "data" {
                let end = min(bytes.count, offset + 8 + size)
                return stride(from: offset + 8, to: end - 1, by: 2).map {
                    Float(Int16(bitPattern: UInt16(bytes[$0]) | UInt16(bytes[$0 + 1]) << 8)) / 32_768
                }
            }
            offset += 8 + size + (size & 1)
        }
        throw XCTSkip("No data chunk in WAV file")
    }
}
