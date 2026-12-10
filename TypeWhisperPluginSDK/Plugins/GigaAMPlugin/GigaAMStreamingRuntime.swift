import Foundation
import OnnxRuntimeBindings
import TypeWhisperPluginSDK

/// A loaded, CPU-only GigaAM streaming export. The ONNX sessions are reused, while
/// each dictation owns its own audio buffers, encoder caches and RNN-T state.
/// Live inference is serialized by PluginLocalInferenceGate.shared.
final class GigaAMStreamingRuntime: @unchecked Sendable {
    private static let featureChannels = 64

    private let preprocessor: ORTSession
    private let frontend: ORTSession
    private let encoder: ORTSession
    private let predictor: ORTSession
    private let joint: ORTSession
    private let vocabulary: GigaAMVocabulary
    private let manifest: GigaAMStreamingManifest
    private let dynamicContext: Bool
    private let files: GigaAMModelFiles
    private let predictionHiddenSize: Int
    private let predictionLayers: Int
    private let maxTokensPerFrame: Int

    struct State {
        var audio: GigaAMStreamingAudioBuffer
        var features: GigaAMStreamingFeatureBuffer
        var frontend: GigaAMStreamingCache<ORTValue>
        var encoder: GigaAMStreamingCache<ORTValue>
        var position: ORTValue
        var cacheValid: ORTValue
        var decoder: GigaAMGreedyDecoder<ORTValue, (hidden: ORTValue, cell: ORTValue)>
        var tokens: [Int] = []
        let contextFrames: Int64
        let languageVector: [Float]?
    }

    /// The official export contains a manifest and separately exported E2E RNN-T heads.
    private static func readManifest(in directory: URL, files: GigaAMModelFiles) throws -> GigaAMStreamingManifest {
        let url = directory.appendingPathComponent("streaming.json")
        guard files != .v3, let size = try url.resourceValues(forKeys: [.fileSizeKey]).fileSize,
              size > 0, size <= 1_000_000 else {
            throw GigaAMRuntimeError.invalidStreamingManifest
        }
        let manifest = try JSONDecoder().decode(GigaAMStreamingManifest.self, from: Data(contentsOf: url))
        let prefix = files.rawValue
        guard manifest.modelName == "\(prefix)_dynamic" ||
                manifest.modelName == "\(prefix)_\(manifest.futureContextMs)ms" else {
            throw GigaAMRuntimeError.invalidStreamingManifest
        }
        try manifest.validateStates()
        _ = try manifest.audioConfiguration()
        _ = try manifest.decoderConfiguration()
        guard let context = GigaAMStreamingContext(rawValue: manifest.futureContextMs) else {
            throw GigaAMRuntimeError.invalidStreamingManifest
        }
        _ = try manifest.melFramesPerPacket(context: context, dynamicContext: false)
        return manifest
    }

    private static func hasModelFiles(in directory: URL, manifest: GigaAMStreamingManifest) -> Bool {
        let filenames = [manifest.frontend.file, manifest.step.file,
                         "\(manifest.modelName)_e2e_decoder.onnx", "\(manifest.modelName)_e2e_joint.onnx",
                         "\(manifest.modelName)_e2e_vocab.txt"]
        return filenames.allSatisfy {
            let url = directory.appendingPathComponent($0)
            let values = try? url.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey])
            return values?.isRegularFile == true && (values?.fileSize ?? 0) > 0
        }
    }

    static func availableContexts(in directory: URL, files: GigaAMModelFiles) -> [GigaAMStreamingContext] {
        guard let manifest = try? readManifest(in: directory, files: files),
              hasModelFiles(in: directory, manifest: manifest) else { return [] }
        let dynamic = manifest.modelName.hasSuffix("_dynamic")
        return GigaAMStreamingContext.allCases.filter {
            (try? manifest.melFramesPerPacket(context: $0, dynamicContext: dynamic)) != nil
        }
    }

    init(directory: URL, files: GigaAMModelFiles, preprocessorURL: URL) throws {
        let manifest = try Self.readManifest(in: directory, files: files)
        self.manifest = manifest
        self.files = files
        let configuration = try manifest.decoderConfiguration()
        predictionHiddenSize = configuration.hiddenSize
        predictionLayers = configuration.layers
        maxTokensPerFrame = configuration.maxSymbols
        let environment = try ORTEnv(loggingLevel: .warning)
        let options = try ORTSessionOptions()
        func load(_ url: URL) throws -> ORTSession {
            try ORTSession(env: environment, modelPath: url.path, sessionOptions: options)
        }
        preprocessor = try load(preprocessorURL)
        frontend = try load(directory.appendingPathComponent(manifest.frontend.file))
        let step = try load(directory.appendingPathComponent(manifest.step.file))
        encoder = step
        let names = Set(try step.inputNames())
        dynamicContext = names.contains("context_frames")
        guard dynamicContext == manifest.modelName.hasSuffix("_dynamic"),
              names.contains("language_vector") == (files == .multilingualV2) else {
            throw GigaAMRuntimeError.invalidStreamingManifest
        }
        predictor = try load(directory.appendingPathComponent("\(manifest.modelName)_e2e_decoder.onnx"))
        joint = try load(directory.appendingPathComponent("\(manifest.modelName)_e2e_joint.onnx"))
        vocabulary = try GigaAMVocabulary(contentsOf: directory.appendingPathComponent("\(manifest.modelName)_e2e_vocab.txt"))
        let frontendInputs = ["features", "feature_lengths"] + manifest.frontend.states.indices.map { "front_\($0)" }
        let frontendOutputs = ["pre_encoded", "encoded_lengths"] + manifest.frontend.states.indices.map { "next_front_\($0)" }
        try Self.validate(frontend, inputs: frontendInputs, outputs: frontendOutputs)
        var stepInputs = ["features", "feature_lengths", "position", "cache_valid"]
        if dynamicContext { stepInputs.append("context_frames") }
        if files == .multilingualV2 { stepInputs.append("language_vector") }
        stepInputs += manifest.states.indices.map { "cache_\($0)" }
        let stepOutputs = ["encoded", "encoded_lengths", "next_position", "next_cache_valid"]
            + manifest.states.indices.map { "next_cache_\($0)" }
        try Self.validate(encoder, inputs: stepInputs, outputs: stepOutputs)
        try Self.validate(predictor, inputs: ["x", "hi", "ci"], outputs: ["dec", "ho", "co"])
        try Self.validate(joint, inputs: ["enc", "dec"], outputs: ["joint"])
    }

    func makeState(context: GigaAMStreamingContext, language: String?) throws -> State {
        let audio = try manifest.audioConfiguration()
        let packetFrames = try manifest.melFramesPerPacket(context: context, dynamicContext: dynamicContext)
        let shape = [predictionLayers, 1, predictionHiddenSize]
        let zeros = [Float](repeating: 0, count: predictionLayers * predictionHiddenSize)
        return State(
            audio: GigaAMStreamingAudioBuffer(fftSize: audio.fftSize, hopSize: audio.hopSize),
            features: GigaAMStreamingFeatureBuffer(channels: audio.channels, framesPerPacket: packetFrames),
            frontend: GigaAMStreamingCache(prefix: "front", values: try manifest.frontend.states.map(Self.zero)),
            encoder: GigaAMStreamingCache(prefix: "cache", values: try manifest.states.map(Self.zero)),
            position: try Self.scalar(0),
            cacheValid: try Self.scalar(0),
            decoder: GigaAMGreedyDecoder(
                blankID: vocabulary.blankID,
                initialState: (try GigaAMTensor.make(zeros, type: .float, shape: shape),
                               try GigaAMTensor.make(zeros, type: .float, shape: shape)),
                maxTokensPerFrame: maxTokensPerFrame
            ),
            contextFrames: Int64(Double(context.rawValue) / manifest.frameShiftMs),
            languageVector: files.languageVector(for: language)
        )
    }

    func append(_ samples: [Float], to state: inout State) throws -> String {
        try Task.checkCancellation()
        let waveform = state.audio.append(samples)
        if !waveform.isEmpty {
            let result = try preprocessor.run(
                withInputs: [
                    "waveforms": try GigaAMTensor.make(waveform, type: .float, shape: [1, waveform.count]),
                    "waveforms_lens": try Self.scalar(Int64(waveform.count)),
                ],
                outputNames: ["features", "features_lens"], runOptions: nil
            )
            let features = try Self.required("features", from: result)
            let frames = try Self.length(try Self.required("features_lens", from: result))
            let shape = try features.tensorTypeAndShapeInfo().shape.map(\.intValue)
            guard shape == [1, Self.featureChannels, frames], frames > 0 else {
                throw GigaAMRuntimeError.unexpectedShape(shape)
            }
            let values = try Self.floats(features)
            for packet in try state.features.append(values, frameCount: frames) {
                try decode(packet, state: &state)
            }
        }
        return vocabulary.text(for: state.tokens)
    }

    func finish(_ state: inout State) throws -> String {
        try Task.checkCancellation()
        // The reference discards residual PCM shorter than one FFT window and pads
        // only the final incomplete mel packet, keeping its actual valid length.
        state.audio.reset()
        if let packet = state.features.finish() {
            try decode(packet, state: &state)
        }
        return vocabulary.text(for: state.tokens)
    }

    private func decode(_ packet: GigaAMStreamingFeatureBuffer.Packet, state: inout State) throws {
        try Task.checkCancellation()
        var inputs = state.frontend.inputs
        inputs["features"] = try GigaAMTensor.make(packet.values, type: .float,
                                                   shape: [1, Self.featureChannels, packet.paddedFrames])
        inputs["feature_lengths"] = try Self.scalar(Int64(packet.validFrames))
        let front = try frontend.run(withInputs: inputs,
                                     outputNames: Set(["pre_encoded", "encoded_lengths"] + state.frontend.outputNames),
                                     runOptions: nil)
        try state.frontend.advance(outputs: front)

        inputs = state.encoder.inputs
        inputs["features"] = try Self.required("pre_encoded", from: front)
        inputs["feature_lengths"] = try Self.required("encoded_lengths", from: front)
        inputs["position"] = state.position
        inputs["cache_valid"] = state.cacheValid
        if dynamicContext {
            inputs["context_frames"] = try Self.scalar(state.contextFrames)
        }
        if let vector = state.languageVector {
            inputs["language_vector"] = try GigaAMTensor.make(vector, type: .float, shape: [1, vector.count])
        }
        let result = try encoder.run(
            withInputs: inputs,
            outputNames: Set(["encoded", "encoded_lengths", "next_position", "next_cache_valid"] + state.encoder.outputNames),
            runOptions: nil
        )
        try state.encoder.advance(outputs: result)
        state.position = try Self.required("next_position", from: result)
        state.cacheValid = try Self.required("next_cache_valid", from: result)
        let encoded = try Self.required("encoded", from: result)
        let valid = try Self.length(try Self.required("encoded_lengths", from: result))
        let shape = try encoded.tensorTypeAndShapeInfo().shape.map(\.intValue)
        guard shape.count == 3, shape[0] == 1, shape[1] == manifest.encoderDim,
              shape[2] >= valid, valid >= 0 else { throw GigaAMRuntimeError.unexpectedShape(shape) }
        let values = try Self.floats(encoded)
        let (expected, overflow) = shape[1].multipliedReportingOverflow(by: shape[2])
        guard !overflow, expected == values.count else { throw GigaAMRuntimeError.unexpectedShape(shape) }

        let tokens = try state.decoder.decode(frameCount: valid) { token, state in
            try Task.checkCancellation()
            return try self.predict(token: token, hidden: state.hidden, cell: state.cell)
        } selectToken: { frame, prediction in
            try Task.checkCancellation()
            let vector = (0..<shape[1]).map { values[$0 * shape[2] + frame] }
            let outputs = try self.joint.run(
                withInputs: [
                    "enc": try GigaAMTensor.make(vector, type: .float, shape: [1, vector.count, 1]),
                    "dec": prediction,
                ],
                outputNames: ["joint"], runOptions: nil
            )
            let logits = try Self.floats(try Self.required("joint", from: outputs))
            guard !logits.isEmpty else { throw GigaAMRuntimeError.missingOutput("joint") }
            let token = GigaAMRuntime.argmax(logits)
            guard self.vocabulary.pieces[token] != nil else { throw GigaAMRuntimeError.invalidVocabulary }
            return token
        }
        state.tokens.append(contentsOf: tokens)
    }

    private func predict(token: Int, hidden: ORTValue, cell: ORTValue) throws -> (ORTValue, (ORTValue, ORTValue)) {
        let outputs = try predictor.run(
            withInputs: [
                "x": try GigaAMTensor.make([Int64(token)], type: .int64, shape: [1, 1]),
                "hi": hidden,
                "ci": cell,
            ],
            outputNames: ["dec", "ho", "co"], runOptions: nil
        )
        let values = try Self.floats(try Self.required("dec", from: outputs))
        guard values.count == predictionHiddenSize else {
            throw GigaAMRuntimeError.unexpectedShape([values.count])
        }
        let prediction = try GigaAMTensor.make(values, type: .float, shape: [1, predictionHiddenSize, 1])
        return (prediction, (try Self.required("ho", from: outputs), try Self.required("co", from: outputs)))
    }

    private static func validate(_ session: ORTSession, inputs: [String], outputs: [String]) throws {
        guard Set(try session.inputNames()) == Set(inputs),
              Set(try session.outputNames()).isSuperset(of: outputs) else {
            throw GigaAMRuntimeError.invalidStreamingManifest
        }
    }

    private static func floats(_ value: ORTValue) throws -> [Float] {
        let info = try value.tensorTypeAndShapeInfo()
        guard info.elementType == .float else { throw GigaAMRuntimeError.invalidStreamingManifest }
        return try GigaAMTensor.values(value)
    }

    private static func required(_ name: String, from outputs: [String: ORTValue]) throws -> ORTValue {
        guard let value = outputs[name] else { throw GigaAMRuntimeError.missingOutput(name) }
        return value
    }

    private static func scalar(_ value: Int64) throws -> ORTValue {
        try GigaAMTensor.make([value], type: .int64, shape: [1])
    }

    private static func length(_ value: ORTValue) throws -> Int {
        let info = try value.tensorTypeAndShapeInfo()
        guard info.shape.map(\.intValue) == [1] else {
            throw GigaAMRuntimeError.unexpectedShape(info.shape.map(\.intValue))
        }
        let result: Int?
        switch info.elementType {
        case .int64:
            result = (try GigaAMTensor.values(value) as [Int64]).first.flatMap(Int.init(exactly:))
        case .int32:
            result = (try GigaAMTensor.values(value) as [Int32]).first.map(Int.init)
        default:
            result = nil
        }
        guard let result, result >= 0 else { throw GigaAMRuntimeError.invalidStreamingManifest }
        return result
    }

    private static func zero(_ state: GigaAMStreamingManifest.State) throws -> ORTValue {
        // readManifest has already bounded the total size and checked for overflow.
        let count = state.shape.reduce(1, *)
        let type: ORTTensorElementDataType
        let elementBytes: Int
        switch state.dtype {
        case .float32: type = .float; elementBytes = 4
        case .int32: type = .int32; elementBytes = 4
        case .int64: type = .int64; elementBytes = 8
        }
        guard let data = NSMutableData(length: count * elementBytes) else {
            throw GigaAMRuntimeError.invalidStreamingManifest
        }
        return try ORTValue(tensorData: data, elementType: type, shape: state.shape.map { NSNumber(value: $0) })
    }
}

/// Each live session owns its mutable state. The global inference gate prevents it from
/// competing with batch transcription or another local engine; cancellation while waiting
/// for the gate does not allow an already closed session to resume.
actor GigaAMLiveSession: LiveTranscriptionSession {
    private let runtime: GigaAMStreamingRuntime
    private let onProgress: @Sendable (String) -> Bool
    private let detectedLanguage: String?
    private var state: GigaAMStreamingRuntime.State?
    private var lastText = ""

    init(runtime: GigaAMStreamingRuntime, context: GigaAMStreamingContext, language: String?,
         detectedLanguage: String?, onProgress: @escaping @Sendable (String) -> Bool) throws {
        self.runtime = runtime
        self.onProgress = onProgress
        self.detectedLanguage = detectedLanguage
        state = try runtime.makeState(context: context, language: language)
    }

    func appendAudio(samples: [Float]) async throws {
        try await PluginLocalInferenceGate.shared.withLock {
            try await self.append(samples)
        }
    }

    private func append(_ samples: [Float]) throws {
        guard var current = state else { throw CancellationError() }
        state = nil
        let text = try runtime.append(samples, to: &current)
        try Task.checkCancellation()
        if text != lastText {
            guard onProgress(text) else { throw CancellationError() }
            lastText = text
        }
        state = current
    }

    func finish() async throws -> PluginTranscriptionResult {
        try await PluginLocalInferenceGate.shared.withLock {
            try await self.finishSerially()
        }
    }

    private func finishSerially() throws -> PluginTranscriptionResult {
        guard var current = state else { throw CancellationError() }
        state = nil
        let text = try runtime.finish(&current)
        try Task.checkCancellation()
        return PluginTranscriptionResult(text: text, detectedLanguage: detectedLanguage)
    }

    func cancel() async {
        state = nil
    }
}
