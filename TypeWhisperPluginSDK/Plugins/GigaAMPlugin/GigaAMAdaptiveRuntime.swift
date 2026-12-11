import CoreML
import Foundation

@available(macOS 15, *)
final class GigaAMAdaptiveRuntime: @unchecked Sendable {
    private let models: [GigaAMAdaptiveProfile: MLModel]
    private let frontend: GigaAMAdaptiveFeatures
    private let decoder: GigaAMAdaptiveDecoder
    // MLModel and the DFT setup never execute concurrently on this instance.
    private let lock = NSLock()

    private init(models: [GigaAMAdaptiveProfile: MLModel], frontend: GigaAMAdaptiveFeatures, decoder: GigaAMAdaptiveDecoder) {
        self.models = models
        self.frontend = frontend
        self.decoder = decoder
    }

    static func prepare(assets: GigaAMAdaptiveAssets, cache: URL) async throws -> GigaAMAdaptiveRuntime {
        try assets.validate()
        let frontend = try assets.features()
        let decoder = try assets.decoder()
        let fileManager = FileManager.default
        let destination = cache.appendingPathComponent("encoder-v1.mlmodelc", isDirectory: true)
        try fileManager.createDirectory(at: cache, withIntermediateDirectories: true)
        if !fileManager.fileExists(atPath: destination.path) {
            let compiled = try await MLModel.compileModel(at: assets.root.appendingPathComponent(GigaAMAdaptiveAssets.encoder))
            defer { try? fileManager.removeItem(at: compiled) }
            try Task.checkCancellation()
            // Another generation may already have published this same pinned graph.
            do { try fileManager.moveItem(at: compiled, to: destination) }
            catch {
                guard fileManager.fileExists(atPath: destination.path) else { throw error }
            }
        }
        var models: [GigaAMAdaptiveProfile: MLModel] = [:]
        for profile in GigaAMAdaptiveProfile.allCases {
            try Task.checkCancellation()
            let configuration = MLModelConfiguration()
            configuration.functionName = profile.functionName
            configuration.computeUnits = .cpuAndNeuralEngine
            let model = try await MLModel.load(contentsOf: destination, configuration: configuration)
            let frames = profile == .short ? 100 : 600
            _ = try predict([Float](repeating: 0, count: GigaAMAdaptivePolicy.melBins * frames),
                            frames: frames, profile: profile, model: model)
            models[profile] = model
        }
        try Task.checkCancellation()
        return GigaAMAdaptiveRuntime(models: models, frontend: frontend, decoder: decoder)
    }

    func transcribe(_ samples: ArraySlice<Float>) throws -> String {
        guard !samples.isEmpty else { return "" }
        return try lock.withLock {
            let features = try frontend.compute(samples)
            guard let profile = GigaAMAdaptivePolicy.profile(frameCount: features.frames),
                  let model = models[profile] else { throw GigaAMAdaptiveError.unsupportedAudio }
            let encoded = try Self.predict(features.values, frames: features.frames, profile: profile, model: model)
            return decoder.text(for: try decoder.tokens(in: encoded, frames: (features.frames + 3) / 4))
        }
    }

    private static func predict(_ mel: [Float], frames: Int, profile: GigaAMAdaptiveProfile, model: MLModel) throws -> [Float] {
        let capacity = profile.rawValue
        let bins = GigaAMAdaptivePolicy.melBins
        let width = GigaAMAdaptivePolicy.encoderWidth
        let features = try MLMultiArray(shape: [1, NSNumber(value: bins), NSNumber(value: capacity)], dataType: .float16)
        let mask = try MLMultiArray(shape: [1, NSNumber(value: capacity)], dataType: .float16)
        features.withUnsafeMutableBufferPointer(ofType: Float16.self) { buffer, strides in
            for b in 0..<bins {
                for f in 0..<capacity {
                    buffer[b * strides[1] + f * strides[2]] = f < frames ? Float16(mel[b * frames + f]) : 0
                }
            }
        }
        mask.withUnsafeMutableBufferPointer(ofType: Float16.self) { buffer, strides in
            for f in 0..<capacity { buffer[f * strides[1]] = f < frames ? 1 : 0 }
        }
        let input = try MLDictionaryFeatureProvider(dictionary: ["features": features, "mask": mask])
        let prediction = try model.prediction(from: input)
        guard let encoded = prediction.featureValue(for: "encoded")?.multiArrayValue,
              encoded.dataType == .float16,
              encoded.shape.map(\.intValue) == [1, width, capacity / 4] else {
            throw GigaAMAdaptiveError.invalidTensor
        }
        let outputFrames = (frames + 3) / 4
        let strides = encoded.strides.map(\.intValue)
        return encoded.withUnsafeBufferPointer(ofType: Float16.self) { buffer in
            var values = [Float](repeating: 0, count: width * outputFrames)
            for w in 0..<width {
                for f in 0..<outputFrames {
                    values[w * outputFrames + f] = Float(buffer[w * strides[1] + f * strides[2]])
                }
            }
            return values
        }
    }
}
