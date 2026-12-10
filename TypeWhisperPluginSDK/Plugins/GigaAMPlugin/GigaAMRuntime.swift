import Foundation
import OnnxRuntimeBindings

/// Runs a GigaAM end-to-end RNN-T model (with punctuation and casing) through ONNX Runtime on
/// the CPU.
///
/// A small bundled ONNX graph turns 16 kHz audio into 64 log-mel features (all GigaAM models share
/// the feature settings) and the encoder runs once per chunk. The v3 export of onnx-asr (MIT,
/// github.com/istupakov/onnx-asr) is decoded by a greedy loop over its decoder and joint networks;
/// v4 and Multilingual v2 run that loop inside their `advance` graph.
final class GigaAMRuntime: @unchecked Sendable {
    static let sampleRate = 16_000
    /// The model was trained on short utterances; longer recordings are cut at quiet points.
    static let maximumChunkDuration: TimeInterval = 20

    private static let predictionHiddenSize = 320
    private static let maxTokensPerStep = 3

    private enum Decoder {
        case transducer(decoder: ORTSession, joint: ORTSession)
        case advance(ORTSession)
    }

    private let preprocessor: ORTSession
    private let encoder: ORTSession
    private let decoder: Decoder
    let files: GigaAMModelFiles
    private let vocabulary: GigaAMVocabulary
    private let lock = NSLock()
    private var liveRuntime: GigaAMStreamingRuntime?

    init(modelDirectory: URL, files: GigaAMModelFiles, preprocessorURL: URL) throws {
        let environment = try ORTEnv(loggingLevel: .warning)
        let options = try ORTSessionOptions()
        func session(_ url: URL) throws -> ORTSession {
            try ORTSession(env: environment, modelPath: url.path, sessionOptions: options)
        }
        func model(_ name: String) throws -> ORTSession {
            try session(modelDirectory.appendingPathComponent(name))
        }
        preprocessor = try session(preprocessorURL)
        encoder = try model(files.encoder)
        decoder = switch files.decoding {
        case .transducer(let decoder, let joint): .transducer(decoder: try model(decoder), joint: try model(joint))
        case .advance(let advance): .advance(try model(advance))
        }
        self.files = files
        vocabulary = try GigaAMVocabulary(contentsOf: modelDirectory.appendingPathComponent(files.vocabulary))
    }

    /// Transcribes one chunk of 16 kHz mono audio; a language-conditioned model detects the
    /// language itself when `language` is nil or not one of its languages.
    func transcribe(_ samples: [Float], language: String? = nil) throws -> String {
        guard !samples.isEmpty else { return "" }
        // The feature extractor uses no centering, so very short input would yield no frames.
        let padded = Self.paddedToMinimumDuration(samples)
        return try lock.withLock {
            let (features, featureLength) = try extractFeatures(padded)
            let tokens: [Int]
            switch decoder {
            case .transducer(let decoder, let joint):
                let (encoded, frameCount) = try encode(features, featureLength: featureLength)
                tokens = try decodeGreedy(encoded, frameCount: frameCount, decoder: decoder, joint: joint)
            case .advance(let advance):
                tokens = try decodeInGraph(features, featureLength: featureLength, language: language, advance: advance)
            }
            return vocabulary.text(for: tokens)
        }
    }

    /// Keep the streaming model lazy so batch-only users never load its weights.
    func streamingRuntime(directory: URL, preprocessorURL: URL) throws -> GigaAMStreamingRuntime {
        try lock.withLock {
            if let liveRuntime { return liveRuntime }
            let loaded = try GigaAMStreamingRuntime(directory: directory, files: files, preprocessorURL: preprocessorURL)
            liveRuntime = loaded
            return loaded
        }
    }

    static func paddedToMinimumDuration(_ samples: [Float]) -> [Float] {
        let minimum = sampleRate
        guard samples.count < minimum else { return samples }
        return samples + [Float](repeating: 0, count: minimum - samples.count)
    }

    // MARK: - Pipeline

    private func extractFeatures(_ samples: [Float]) throws -> (ORTValue, Int64) {
        let outputs = try preprocessor.run(
            withInputs: [
                "waveforms": try GigaAMTensor.make(samples, type: .float, shape: [1, samples.count]),
                "waveforms_lens": try GigaAMTensor.make([Int64(samples.count)], type: .int64, shape: [1]),
            ],
            outputNames: ["features", "features_lens"],
            runOptions: nil
        )
        guard let features = outputs["features"],
              let lengthValue = outputs["features_lens"],
              let length = (try GigaAMTensor.values(lengthValue) as [Int64]).first else {
            throw GigaAMRuntimeError.missingOutput("features")
        }
        return (features, length)
    }

    /// Returns the encoder output as frame-major vectors and the number of valid frames.
    private func encode(_ features: ORTValue, featureLength: Int64) throws -> ([[Float]], Int) {
        let outputs = try encoder.run(
            withInputs: [
                "audio_signal": features,
                "length": try GigaAMTensor.make([featureLength], type: .int64, shape: [1]),
            ],
            outputNames: ["encoded", "encoded_len"],
            runOptions: nil
        )
        guard let encodedValue = outputs["encoded"], let lengthValue = outputs["encoded_len"] else {
            throw GigaAMRuntimeError.missingOutput("encoded")
        }
        let shape = try encodedValue.tensorTypeAndShapeInfo().shape.map(\.intValue)
        guard shape.count == 3, shape[0] == 1 else { throw GigaAMRuntimeError.unexpectedShape(shape) }
        let (dimension, frames) = (shape[1], shape[2])
        let flat: [Float] = try GigaAMTensor.values(encodedValue)
        let validFrames = min(frames, Int((try GigaAMTensor.values(lengthValue) as [Int32]).first ?? 0))
        // The encoder emits [1, dimension, frames]; the joint network wants one frame at a time.
        let encoded = (0..<validFrames).map { frame in
            (0..<dimension).map { flat[$0 * frames + frame] }
        }
        return (encoded, validFrames)
    }

    /// The encoder emits the projections of both heads, and `advance` decodes both greedily;
    /// only the first, end-to-end head (with punctuation and casing) is read.
    private func decodeInGraph(_ features: ORTValue, featureLength: Int64, language: String?, advance: ORTSession) throws -> [Int] {
        var inputs = [
            "audio_signal": features,
            "length": try GigaAMTensor.make([featureLength], type: .int64, shape: [1]),
        ]
        if let vector = files.languageVector(for: language) {
            inputs["language_vector"] = try GigaAMTensor.make(vector, type: .float, shape: [1, vector.count])
        }
        let encoded = try encoder.run(
            withInputs: inputs,
            outputNames: ["head_outputs", "encoded_len"],
            runOptions: nil
        )
        guard let projected = encoded["head_outputs"], let lengths = encoded["encoded_len"] else {
            throw GigaAMRuntimeError.missingOutput("head_outputs")
        }
        let outputs = try advance.run(
            withInputs: ["projected": projected, "lengths": lengths],
            outputNames: ["tokens"],
            runOptions: nil
        )
        guard let tokens = outputs["tokens"] else { throw GigaAMRuntimeError.missingOutput("tokens") }
        return try Self.firstHeadTokens(
            GigaAMTensor.values(tokens), shape: tokens.tensorTypeAndShapeInfo().shape.map(\.intValue)
        )
    }

    /// `tokens` is [steps, heads, batch] with -1 where a step emitted nothing; the batch is one.
    static func firstHeadTokens(_ tokens: [Int64], shape: [Int]) throws -> [Int] {
        guard shape.count == 3, shape[1] > 0, shape[2] == 1,
              tokens.count.isMultiple(of: shape[1]), tokens.count / shape[1] == shape[0] else {
            throw GigaAMRuntimeError.unexpectedShape(shape)
        }
        return stride(from: 0, to: tokens.count, by: shape[1]).compactMap { tokens[$0] >= 0 ? Int(tokens[$0]) : nil }
    }

    private func decodeGreedy(_ encoded: [[Float]], frameCount: Int, decoder: ORTSession, joint: ORTSession) throws -> [Int] {
        let initial = [Float](repeating: 0, count: Self.predictionHiddenSize)
        var state = GigaAMGreedyDecoder<ORTValue, (hidden: [Float], cell: [Float])>(
            blankID: vocabulary.blankID,
            initialState: (initial, initial),
            maxTokensPerFrame: Self.maxTokensPerStep
        )
        return try state.decode(frameCount: frameCount) { token, state in
            let (output, hidden, cell) = try self.runDecoder(decoder, token: token, hidden: state.hidden, cell: state.cell)
            return (output, (hidden, cell))
        } selectToken: { frame, prediction in
            let logits = try self.runJoint(joint, encoded[frame], prediction: prediction)
            guard !logits.isEmpty else { throw GigaAMRuntimeError.missingOutput("joint") }
            return Self.argmax(logits)
        }
    }

    private func runDecoder(_ decoder: ORTSession, token: Int, hidden: [Float], cell: [Float]) throws -> (ORTValue, [Float], [Float]) {
        let size = Self.predictionHiddenSize
        let outputs = try decoder.run(
            withInputs: [
                "x": try GigaAMTensor.make([Int64(token)], type: .int64, shape: [1, 1]),
                "h.1": try GigaAMTensor.make(hidden, type: .float, shape: [1, 1, size]),
                "c.1": try GigaAMTensor.make(cell, type: .float, shape: [1, 1, size]),
            ],
            outputNames: ["dec", "h", "c"],
            runOptions: nil
        )
        guard let output = outputs["dec"], let newHidden = outputs["h"], let newCell = outputs["c"] else {
            throw GigaAMRuntimeError.missingOutput("dec")
        }
        // [1, 1, 320] and the joint input [1, 320, 1] share one memory layout.
        let reshaped = try GigaAMTensor.make(GigaAMTensor.values(output) as [Float], type: .float, shape: [1, size, 1])
        return (reshaped, try GigaAMTensor.values(newHidden), try GigaAMTensor.values(newCell))
    }

    private func runJoint(_ joint: ORTSession, _ frame: [Float], prediction: ORTValue) throws -> [Float] {
        let outputs = try joint.run(
            withInputs: [
                "enc": try GigaAMTensor.make(frame, type: .float, shape: [1, frame.count, 1]),
                "dec": prediction,
            ],
            outputNames: ["joint"],
            runOptions: nil
        )
        guard let logits = outputs["joint"] else { throw GigaAMRuntimeError.missingOutput("joint") }
        return try GigaAMTensor.values(logits)
    }

    static func argmax(_ values: [Float]) -> Int {
        var best = 0
        for index in values.indices where values[index] > values[best] { best = index }
        return best
    }
}

/// Greedy RNN-T decoding state for a single utterance. Keep this value between encoder
/// packets; the prediction network advances only when a non-blank token is emitted.
/// Prediction and recurrent state are backend-specific, so no tensor copies are required here.
struct GigaAMGreedyDecoder<Prediction, State> {
    private let blankID: Int
    private let maxTokensPerFrame: Int
    private var lastToken: Int
    private var state: State
    private var prediction: (output: Prediction, nextState: State)?

    init(blankID: Int, initialState: State, maxTokensPerFrame: Int) {
        precondition(maxTokensPerFrame > 0)
        self.blankID = blankID
        self.maxTokensPerFrame = maxTokensPerFrame
        lastToken = blankID
        state = initialState
    }

    /// Returns only tokens emitted by these frames. On inference failure the caller discards
    /// the utterance state rather than retrying a partially consumed packet.
    mutating func decode(
        frameCount: Int,
        predict: (Int, State) throws -> (Prediction, State),
        selectToken: (Int, Prediction) throws -> Int
    ) throws -> [Int] {
        var tokens: [Int] = []
        for frame in 0..<frameCount {
            for _ in 0..<maxTokensPerFrame {
                if prediction == nil {
                    let (output, nextState) = try predict(lastToken, state)
                    prediction = (output, nextState)
                }
                guard let current = prediction else { preconditionFailure("Missing RNN-T prediction") }
                let token = try selectToken(frame, current.output)
                if token == blankID { break }
                tokens.append(token)
                lastToken = token
                state = current.nextState
                prediction = nil
            }
        }
        return tokens
    }
}

/// Buffers mono PCM for a center=false feature extractor. Each returned waveform contains
/// complete FFT windows; the next packet retains their overlap plus any incomplete hop.
/// Geometry is supplied by the model export (GigaAM v4 uses 320/160 at 16 kHz).
struct GigaAMStreamingAudioBuffer {
    let fftSize: Int
    let hopSize: Int
    private var pending: [Float] = []

    init(fftSize: Int, hopSize: Int) {
        precondition(fftSize > 0 && hopSize > 0 && hopSize <= fftSize)
        self.fftSize = fftSize
        self.hopSize = hopSize
    }

    var pendingSampleCount: Int { pending.count }

    mutating func append(_ samples: [Float]) -> [Float] {
        pending.append(contentsOf: samples)
        guard pending.count >= fftSize else { return [] }
        let frames = (pending.count - fftSize) / hopSize + 1
        let count = (frames - 1) * hopSize + fftSize
        let waveform = Array(pending.prefix(count))
        pending.removeFirst(frames * hopSize)
        return waveform
    }

    /// The reference GigaAM streaming extractor ignores samples that cannot complete
    /// another FFT window at end of stream. Encoder feature padding is a separate step.
    mutating func reset() {
        pending.removeAll(keepingCapacity: false)
    }
}

enum GigaAMStreamingContext: Int, CaseIterable, Sendable {
    case lowLatency = 160
    case balanced = 320
    case extended = 640
}

/// Buffers channel-major log-mel features for the streaming frontend. Only the final
/// packet is padded, and its valid length is passed to the encoder separately.
/// This follows GigaAM's EncoderStreamState.take_ready and ONNX forward_many.
struct GigaAMStreamingFeatureBuffer {
    struct Packet {
        let values: [Float]
        let validFrames: Int
        let paddedFrames: Int
    }

    private let channels: Int
    private let framesPerPacket: Int
    private var pending: [[Float]]

    init(channels: Int, framesPerPacket: Int) {
        precondition(channels > 0 && framesPerPacket > 0)
        self.channels = channels
        self.framesPerPacket = framesPerPacket
        pending = Array(repeating: [], count: channels)
    }

    mutating func append(_ values: [Float], frameCount: Int) throws -> [Packet] {
        let (expected, overflow) = channels.multipliedReportingOverflow(by: frameCount)
        guard frameCount >= 0, !overflow, expected == values.count else {
            throw GigaAMRuntimeError.unexpectedShape([1, channels, frameCount])
        }
        guard frameCount > 0 else { return [] }
        for channel in 0..<channels {
            let start = channel * frameCount
            pending[channel].append(contentsOf: values[start..<(start + frameCount)])
        }

        let ready = pending[0].count / framesPerPacket * framesPerPacket
        guard ready > 0 else { return [] }
        let packets = stride(from: 0, to: ready, by: framesPerPacket).map {
            packet(offset: $0, validFrames: framesPerPacket)
        }
        for channel in 0..<channels {
            pending[channel].removeFirst(ready)
        }
        return packets
    }

    mutating func finish() -> Packet? {
        let count = pending[0].count
        guard count > 0 else { return nil }
        let tail = packet(offset: 0, validFrames: count)
        pending = Array(repeating: [], count: channels)
        return tail
    }

    private func packet(offset: Int, validFrames: Int) -> Packet {
        var values: [Float] = []
        values.reserveCapacity(channels * framesPerPacket)
        for channel in pending {
            values.append(contentsOf: channel[offset..<(offset + validFrames)])
            values.append(contentsOf: repeatElement(Float.zero, count: framesPerPacket - validFrames))
        }
        return Packet(values: values, validFrames: validFrames, paddedFrames: framesPerPacket)
    }
}

/// The streaming manifest emitted by the official GigaAM ONNX exporter. Decode only
/// fields needed by the Swift runtime; additional upstream metadata is harmless.
struct GigaAMStreamingManifest: Decodable {
    struct State: Decodable {
        enum DataType: String, Decodable {
            case float32, int32, int64
        }

        let shape: [Int]
        let dtype: DataType
    }

    struct Graph: Decodable {
        let file: String
    }

    struct Frontend: Decodable {
        let file: String
        let states: [State]
    }

    let modelName: String
    let artifactSizes: [String: Int64]?
    let batched: Bool?
    let ctcLabels: [String]?
    let fftSize: Int?
    let hopSize: Int?
    let featureChannels: Int?
    let center: Bool?
    let predictionHiddenSize: Int?
    let predictionLayers: Int?
    let maxSymbolsPerStep: Int?
    let futureContextMs: Int
    let subsamplingFactor: Int
    let frameShiftMs: Double
    let encoderDim: Int
    let frontend: Frontend
    let step: Graph
    let states: [State]

    /// The caller determines dynamic-context support from the actual step graph inputs.
    func melFramesPerPacket(context: GigaAMStreamingContext, dynamicContext: Bool) throws -> Int {
        guard dynamicContext || context.rawValue == futureContextMs,
              GigaAMStreamingContext(rawValue: futureContextMs) != nil,
              (1...16).contains(subsamplingFactor),
              frameShiftMs == Double(subsamplingFactor * 10),
              encoderDim > 0 else {
            throw GigaAMRuntimeError.invalidStreamingManifest
        }
        let frames = Double(context.rawValue) / frameShiftMs
        guard frames.rounded(.down) == frames else {
            throw GigaAMRuntimeError.invalidStreamingManifest
        }
        return Int(frames) * subsamplingFactor
    }

    /// The bundled GigaAM v3 feature extractor is also used for v4 and Multilingual v2.
    /// Reject a checkpoint with different acoustics instead of silently shifting mel frames.
    func audioConfiguration() throws -> (fftSize: Int, hopSize: Int, channels: Int) {
        guard fftSize == 320, hopSize == 160, featureChannels == 64, center == false else {
            throw GigaAMRuntimeError.invalidStreamingManifest
        }
        return (320, 160, 64)
    }

    /// The TypeWhisper export records the E2E predictor geometry and decoder limit
    /// from the checkpoint, rather than assuming v3's architecture for newer models.
    func decoderConfiguration() throws -> (hiddenSize: Int, layers: Int, maxSymbols: Int) {
        guard let predictionHiddenSize, (1...4096).contains(predictionHiddenSize),
              let predictionLayers, (1...8).contains(predictionLayers),
              let maxSymbolsPerStep, (1...64).contains(maxSymbolsPerStep) else {
            throw GigaAMRuntimeError.invalidStreamingManifest
        }
        return (predictionHiddenSize, predictionLayers, maxSymbolsPerStep)
    }

    /// Reject malformed shapes and unreasonable allocations before creating ONNX tensors.
    func validateStates() throws {
        guard batched != true, ctcLabels == nil, !frontend.states.isEmpty, !states.isEmpty,
              frontend.states.count <= 64, states.count <= 512 else {
            throw GigaAMRuntimeError.invalidStreamingManifest
        }
        var totalBytes = 0
        for state in frontend.states + states {
            guard state.shape.count <= 8, state.shape.allSatisfy({ $0 >= 0 }) else {
                throw GigaAMRuntimeError.invalidStreamingManifest
            }
            var count = 1
            for dimension in state.shape {
                let (size, overflow) = count.multipliedReportingOverflow(by: dimension)
                guard !overflow, size <= 64 * 1024 * 1024 else {
                    throw GigaAMRuntimeError.invalidStreamingManifest
                }
                count = size
            }
            let bytes = count * (state.dtype == .int64 ? 8 : 4)
            let (total, overflow) = totalBytes.addingReportingOverflow(bytes)
            guard !overflow, total <= 256 * 1024 * 1024 else {
                throw GigaAMRuntimeError.invalidStreamingManifest
            }
            totalBytes = total
        }
        for filename in [frontend.file, step.file] {
            guard filename.hasSuffix(".onnx"), filename == URL(fileURLWithPath: filename).lastPathComponent,
                  !filename.contains("\\") else {
                throw GigaAMRuntimeError.invalidStreamingManifest
            }
        }
    }

    enum CodingKeys: String, CodingKey {
        case modelName = "model_name"
        case artifactSizes = "artifact_sizes"
        case batched
        case ctcLabels = "ctc_labels"
        case fftSize = "fft_size"
        case hopSize = "hop_size"
        case featureChannels = "feature_channels"
        case center
        case predictionHiddenSize = "prediction_hidden_size"
        case predictionLayers = "prediction_layers"
        case maxSymbolsPerStep = "max_symbols_per_step"
        case futureContextMs = "future_context_ms"
        case subsamplingFactor = "subsampling_factor"
        case frameShiftMs = "frame_shift_ms"
        case encoderDim = "encoder_dim"
        case frontend, step, states
    }
}

/// Check the local export's complete file inventory, including external tensor data.
/// This is a completeness check, not an authenticity check for untrusted ONNX files.
enum GigaAMStreamingAssets {
    static func hasFiles(in directory: URL, required: [String], inventory: [String: Int64]?) -> Bool {
        guard let inventory, !inventory.isEmpty, inventory.count <= 1024,
              Set(required).isSubset(of: inventory.keys) else { return false }
        return inventory.allSatisfy { name, size in
            guard !name.isEmpty, name != ".", name != "..", !name.contains("/"), !name.contains("\\"),
                  size > 0 else { return false }
            let values = try? directory.appendingPathComponent(name).resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey])
            return values?.isRegularFile == true && values?.fileSize.map(Int64.init) == size
        }
    }
}

/// Maps the numbered state inputs to their corresponding next-state outputs.
/// Replace the cache only after every required output was returned.
struct GigaAMStreamingCache<Value> {
    let prefix: String
    private(set) var values: [Value]

    var inputs: [String: Value] {
        Dictionary(uniqueKeysWithValues: values.enumerated().map { ("\(prefix)_\($0.offset)", $0.element) })
    }

    var outputNames: [String] {
        values.indices.map { "next_\(prefix)_\($0)" }
    }

    mutating func advance(outputs: [String: Value]) throws {
        values = try outputNames.map { name in
            guard let value = outputs[name] else { throw GigaAMRuntimeError.missingOutput(name) }
            return value
        }
    }
}

/// The files of one GigaAM ONNX export and how its tokens are decoded.
enum GigaAMModelFiles: String, Sendable {
    case v3 = "v3_e2e_rnnt"
    case v4 = "v4_rnnt"
    case multilingualV2 = "multilingual_v2_rnnt"

    enum Decoding: Sendable {
        /// Separate decoder and joint networks, driven by the greedy loop in Swift.
        case transducer(decoder: String, joint: String)
        /// One graph that runs the greedy loop itself.
        case advance(String)
    }

    var encoder: String { "\(rawValue)_encoder.int8.onnx" }
    var vocabulary: String { rawValue + (self == .v3 ? "_vocab.txt" : "_e2e_vocab.txt") }

    var decoding: Decoding {
        switch self {
        case .v3: .transducer(decoder: "\(rawValue)_decoder.int8.onnx", joint: "\(rawValue)_joint.int8.onnx")
        case .v4, .multilingualV2: .advance("\(rawValue)_advance.onnx")
        }
    }

    var all: [String] {
        switch decoding {
        case .transducer(let decoder, let joint): [encoder, decoder, joint, vocabulary]
        case .advance(let advance): [encoder, advance, vocabulary]
        }
    }

    var languages: [String] {
        switch self {
        case .v3: ["ru"]
        case .v4: ["ru", "en"]
        // The encoder's language slots, not alphabetical order.
        case .multilingualV2: ["ru", "en", "kk", "ky", "uz", "be", "fr", "es", "ba", "ka", "hy",
                               "ro", "tk", "az", "tg", "de", "it", "nl", "pl", "pt", "tt"]
        }
    }

    /// Neither advance graph returns a detected language. Report a language only when it
    /// was explicitly selected for Multilingual v2, or when using the monolingual v3.
    func transcriptLanguage(for language: String?) -> String? {
        switch self {
        case .v3: return "ru"
        case .v4: return nil
        case .multilingualV2:
            guard let language, let code = Locale(identifier: language).language.languageCode?.identifier,
                  languages.contains(code) else { return nil }
            return code
        }
    }

    /// Only Multilingual v2 takes this 32-slot input; slot 0 requests automatic detection.
    func languageVector(for language: String?) -> [Float]? {
        guard self == .multilingualV2 else { return nil }
        let index = transcriptLanguage(for: language).flatMap { languages.firstIndex(of: $0) }
        var vector = [Float](repeating: 0, count: 32)
        vector[index.map { $0 + 1 } ?? 0] = 1
        return vector
    }
}

enum GigaAMRuntimeError: LocalizedError {
    case missingOutput(String)
    case unexpectedShape([Int])
    case invalidVocabulary
    case invalidStreamingManifest

    var errorDescription: String? {
        switch self {
        case .missingOutput(let name):
            String(localized: "GigaAM returned no \(name) output.", bundle: gigaAMPluginBundle)
        case .unexpectedShape(let shape):
            String(localized: "GigaAM returned an unexpected tensor shape \(String(describing: shape)).", bundle: gigaAMPluginBundle)
        case .invalidVocabulary:
            String(localized: "The GigaAM vocabulary file is invalid.", bundle: gigaAMPluginBundle)
        case .invalidStreamingManifest:
            String(localized: "The GigaAM streaming model manifest is invalid.", bundle: gigaAMPluginBundle)
        }
    }
}

/// SentencePiece pieces with "▁" marking the start of a word, one "<piece> <id>" per line.
struct GigaAMVocabulary {
    let pieces: [Int: String]
    let blankID: Int

    init(contentsOf url: URL) throws {
        try self.init(text: String(contentsOf: url, encoding: .utf8))
    }

    init(text: String) throws {
        var pieces: [Int: String] = [:]
        for line in text.split(separator: "\n", omittingEmptySubsequences: true) {
            // The piece itself can be a space-free symbol only, so the id is after the last space.
            guard let separator = line.lastIndex(of: " "), let id = Int(line[line.index(after: separator)...]) else {
                throw GigaAMRuntimeError.invalidVocabulary
            }
            pieces[id] = String(line[..<separator])
        }
        guard let blank = pieces.first(where: { $0.value == "<blk>" })?.key else {
            throw GigaAMRuntimeError.invalidVocabulary
        }
        self.pieces = pieces
        self.blankID = blank
    }

    func text(for tokens: [Int]) -> String {
        let joined = tokens.compactMap { pieces[$0] }.joined().replacingOccurrences(of: "\u{2581}", with: " ")
        return Self.normalizeSpacing(joined)
    }

    /// Collapses runs of spaces and removes spaces before closing and after opening punctuation.
    static func normalizeSpacing(_ text: String) -> String {
        var result = text.replacingOccurrences(of: "\\s+", with: " ", options: .regularExpression)
        result = result.replacingOccurrences(of: " +([.,!?:;…»)\\]])", with: "$1", options: .regularExpression)
        result = result.replacingOccurrences(of: "([«(\\[]) +", with: "$1", options: .regularExpression)
        return result.trimmingCharacters(in: .whitespaces)
    }
}

enum GigaAMTensor {
    static func make<T>(_ values: [T], type: ORTTensorElementDataType, shape: [Int]) throws -> ORTValue {
        let data = values.withUnsafeBytes { NSMutableData(bytes: $0.baseAddress, length: $0.count) }
        return try ORTValue(tensorData: data, elementType: type, shape: shape.map { NSNumber(value: $0) })
    }

    static func values<T>(_ value: ORTValue) throws -> [T] {
        let data = try value.tensorData() as Data
        return data.withUnsafeBytes { Array($0.bindMemory(to: T.self)) }
    }
}
