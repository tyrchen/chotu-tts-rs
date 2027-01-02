import Foundation
#if canImport(TensaZoo)
import TensaZoo
#endif

private struct SmokeFailure: Error, CustomStringConvertible {
    let description: String
}

private func expect(_ condition: Bool, _ message: String) throws {
    if !condition {
        throw SmokeFailure(description: message)
    }
}

@main
struct SwiftSmoke {
    static func main() throws {
        let version = TensaZoo.version
        try expect(!version.isEmpty, "TensaZoo.version must be non-empty")
        print("[Swift-Smoke] tensa-zoo version: \(version)")

        let env = ProcessInfo.processInfo.environment
        let modelsDir: String
        if CommandLine.arguments.count > 1 && !CommandLine.arguments[1].isEmpty {
            modelsDir = CommandLine.arguments[1]
        } else if let studio = env["STUDIO_MODELS"], !studio.isEmpty {
            modelsDir = studio
        } else if let tzDir = env["TENSA_ZOO_MODELS_DIR"], !tzDir.isEmpty {
            modelsDir = tzDir
        } else {
            modelsDir = "studio/public/models"
        }

        let dirUrl = URL(fileURLWithPath: modelsDir, isDirectory: true)
        print("[Swift-Smoke] Running live Swift FFI checks against: \(dirUrl.path)")

        // 1. OpenMed-PII 33M privacy redaction
        let piiPath = dirUrl.appendingPathComponent("openmed_pii_33m_q4.pii").path
        let pii = try OpenMedPii(modelPath: piiPath)
        let sampleText = "Email john.doe@example.com, SSN 123-45-6789"
        let detectJson = try pii.detectJson(sampleText, minScore: 0.5)
        try expect(
            detectJson.hasPrefix("[") && detectJson.hasSuffix("]"),
            "OpenMedPii.detectJson must return a JSON array, got: \(detectJson)"
        )
        let redactedLabel = try pii.redactJson(sampleText, minScore: 0.5, maskStyle: .label)
        try expect(
            redactedLabel.contains("[EMAIL]") && redactedLabel.contains("[SSN]"),
            "OpenMedPii label redaction must contain [EMAIL] and [SSN], got: \(redactedLabel)"
        )
        let redactedMask = try pii.redactJson(sampleText, minScore: 0.5, maskStyle: .asterisks)
        try expect(
            redactedMask.contains("***"),
            "OpenMedPii asterisks redaction must contain ***, got: \(redactedMask)"
        )
        print("[Swift-Smoke] 1/3 OpenMedPii: \(redactedLabel) (PASS)")

        // 2. Glossa EN->ZH Markdown Translator
        let glmPath = dirUrl.appendingPathComponent("glossa_en2zh_v6_q4_mixed.glm").path
        let vocabPath = dirUrl.appendingPathComponent("glossa_vocab_32k.json").path
        let glxPath = dirUrl.appendingPathComponent("glossa_en2zh_v5_6.glx").path
        let lexiconPath: String? = FileManager.default.fileExists(atPath: glxPath) ? glxPath : nil
        let glossa = try GlossaTranslator(
            modelPath: glmPath,
            vocabJsonPath: vocabPath,
            lexiconPath: lexiconPath
        )
        let english = "Rust runs safely in the browser."
        let chinese = try glossa.translate(english)
        try expect(!chinese.isEmpty, "GlossaTranslator.translate returned empty string")
        let hasCjk = chinese.unicodeScalars.contains { scalar in
            (0x4E00...0x9FFF).contains(scalar.value)
        }
        try expect(hasCjk, "GlossaTranslator output must contain Chinese characters, got: \(chinese)")
        print("[Swift-Smoke] 2/3 GlossaTranslator: \"\(english)\" -> \"\(chinese)\" (PASS)")

        // 3. MiniLM-L6-v2 Cross-Encoder Reranker
        let rerankPath = dirUrl.appendingPathComponent("minilm_l6_reranker_q4.rerank").path
        let reranker = try MiniLmReranker(modelPath: rerankPath)
        let query = "How does WebAssembly SIMD accelerate browser AI?"
        let relevant = "WebAssembly SIMD128 vectorizes float32 and int8 dot products directly in the browser for fast neural network inference."
        let irrelevant = "Whisk eggs with salt and cook slowly in a buttered skillet."
        let relScore = try reranker.score(query: query, passage: relevant, maxLen: 256)
        let irrScore = try reranker.score(query: query, passage: irrelevant, maxLen: 256)
        try expect(relScore.score > 0.5, "relevant score must be > 0.5, got \(relScore.score)")
        try expect(irrScore.score < 0.5, "irrelevant score must be < 0.5, got \(irrScore.score)")
        try expect(
            relScore.logit > irrScore.logit + 5.0,
            "relevant logit (\(relScore.logit)) must strongly beat irrelevant (\(irrScore.logit))"
        )
        print(
            String(
                format: "[Swift-Smoke] 3/3 MiniLmReranker: rel=(logit=%.2f, p=%.4f) > irr=(logit=%.2f, p=%.4f) (PASS)",
                relScore.logit,
                relScore.score,
                irrScore.logit,
                irrScore.score
            )
        )

        print("[Swift-Smoke] ALL LIVE SWIFT FFI CHECKS PASSED")
    }
}
