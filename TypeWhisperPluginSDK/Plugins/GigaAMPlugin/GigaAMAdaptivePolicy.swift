import Foundation

enum GigaAMAdaptiveProfile: Int, CaseIterable, Sendable {
    case short = 512
    case main = 1_024

    var functionName: String {
        switch self {
        case .short: "short"
        case .main: "main"
        }
    }
}

enum GigaAMAdaptivePolicy {
    static let sampleRate = 16_000
    static let maximumSamples = 156_800 // 9.8 seconds; not a minimum or a wait.
    static let fftSize = 320
    static let hop = 160
    static let melBins = 64
    static let encoderWidth = 768

    static func profile(frameCount: Int) -> GigaAMAdaptiveProfile? {
        guard frameCount > 0 else { return nil }
        return GigaAMAdaptiveProfile.allCases.first { frameCount <= $0.rawValue }
    }

    /// Keep all samples. For long dictations, compare 100 ms of energy around
    /// candidates in the second half of each window, on the 10 ms feature grid.
    static func ranges(in samples: [Float]) throws -> [Range<Int>] {
        var ranges: [Range<Int>] = []
        var start = 0
        while samples.count - start > maximumSamples {
            try Task.checkCancellation()
            let latest = start + maximumSamples
            let earliest = start + maximumSamples / 2
            var boundary = earliest
            var quietest = Float.infinity
            for candidate in stride(from: earliest, through: latest, by: hop) {
                let left = candidate - 800
                let right = min(candidate + 800, samples.count)
                var power: Float = 0
                for sample in samples[left..<right] { power += sample * sample }
                power /= Float(right - left)
                if power < quietest {
                    quietest = power
                    boundary = candidate
                }
            }
            ranges.append(start..<boundary)
            start = boundary
        }
        if start < samples.count { ranges.append(start..<samples.count) }
        return ranges
    }

    /// Return false only if the caller can retry the audio without replaying observed progress.
    static func transcribe(
        _ samples: [Float],
        progressIsObservable: Bool = true,
        recognize: (ArraySlice<Float>) throws -> String,
        publish: (String) throws -> Void,
        failed: () -> Void
    ) throws -> Bool {
        var published = false
        let chunks = try ranges(in: samples)
        for chunk in chunks {
            try Task.checkCancellation()
            let text: String
            do {
                text = try recognize(samples[chunk])
            } catch is CancellationError {
                throw CancellationError()
            } catch {
                try Task.checkCancellation()
                failed()
                if published { throw error }
                return false
            }
            try Task.checkCancellation()
            try publish(text)
            published = published || (progressIsObservable && !text.isEmpty)
        }
        return true
    }
}
