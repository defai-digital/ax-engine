import Foundation

/// Folders with complete weight files that `ax-engine serve` still cannot run
/// by themselves. Only definite cases are named; everything else is left to
/// the runtime's own compatibility check at start.
public enum ModelServability {
    public static func reason(folder: URL) -> String? {
        let config = folder.appendingPathComponent("config.json")
        let fields: [String: Any]?
        if let size = try? config.resolvingSymlinksInPath().resourceValues(forKeys: [.fileSizeKey]).fileSize, size <= 4 * 1024 * 1024,
           let data = try? Data(contentsOf: config) {
            fields = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any]
        } else { fields = nil }
        let hasManifest = FileManager.default.fileExists(atPath: folder.appendingPathComponent("model-manifest.json").path)
        return reason(repository: repositoryName(folder), config: fields, hasManifest: hasManifest)
    }

    static func reason(repository: String, config: [String: Any]?, hasManifest: Bool) -> String? {
        if repository.uppercased().split(whereSeparator: { "-_".contains($0) }).contains("CUDA") {
            return "Packaged for NVIDIA GPUs. AX Engine runs MLX packs on Apple silicon; download the MLX version from the Catalog."
        }
        guard let config else { return nil }
        let architectures = config["architectures"] as? [String] ?? []
        if architectures.contains(where: { $0.hasSuffix("DraftModel") }) {
            return "A draft model that speeds up another model. It cannot be served by itself."
        }
        // The runtime writes model-manifest.json for packs it can identify.
        if !hasManifest, !config.isEmpty, config["model_type"] == nil, architectures.isEmpty {
            return "Not a language model: its config names no model type, so the server cannot run it."
        }
        return nil
    }

    private static func repositoryName(_ folder: URL) -> String {
        let parent = folder.deletingLastPathComponent()
        return parent.lastPathComponent == "snapshots" ? parent.deletingLastPathComponent().lastPathComponent : folder.lastPathComponent
    }
}

/// Column order for the library table.
public enum LibrarySort: String, CaseIterable, Sendable {
    case status, name, size

    /// `status` puts servable models first, then complete, then incomplete
    /// ones; ties fall back to the name so the order is stable.
    public func sorted(_ models: [LocalModel], checked: Set<String>, reversed: Bool = false) -> [LocalModel] {
        func rank(_ item: LocalModel) -> Int {
            guard item.ready && checked.contains(item.path) else { return 2 }
            return item.unservableReason == nil ? 0 : 1
        }
        func byName(_ a: LocalModel, _ b: LocalModel) -> Bool {
            let order = a.displayName.localizedStandardCompare(b.displayName)
            return order == .orderedSame ? a.path < b.path : order == .orderedAscending
        }
        let result = models.sorted { a, b in
            switch self {
            case .name: return byName(a, b)
            case .status:
                let (left, right) = (rank(a), rank(b))
                return left == right ? byName(a, b) : left < right
            case .size:
                // Largest first: the usual question is what takes the space.
                let (left, right) = (a.displayBytes ?? -1, b.displayBytes ?? -1)
                return left == right ? byName(a, b) : left > right
            }
        }
        return reversed ? result.reversed() : result
    }
}
