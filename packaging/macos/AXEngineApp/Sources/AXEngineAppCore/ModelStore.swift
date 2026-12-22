import Foundation
import Combine

public struct CatalogModel: Decodable, Identifiable, Sendable, Equatable {
    public let alias: String
    public let repoId: String
    public let revision: String?
    public let mtpIncluded: Bool?
    /// The runtime's serve preset for this entry, when it has one.
    public var preset: String?
    /// Point-in-time catalog estimate of the whole pack; not a memory-fit claim.
    public var approxSizeBytes: Int64?
    /// Runtime certification word such as "candidate"; nil when unrecorded.
    public var certification: String?
    public var id: String { alias + "|" + target }
    /// An AutomatosX pack. Other catalog entries are community models the
    /// runtime has a profile for, offered without official support.
    public var isOfficial: Bool { repoId.hasPrefix("AutomatosX/") }
    public var target: String { repoId + (revision.map { "@" + $0 } ?? "") }
    public var folderName: String { repoId.replacingOccurrences(of: "/", with: "--") + (revision.map { "--" + $0 } ?? "") }
}

/// Which discovered models the GUI lists and serves. Catalog downloads and
/// removal stay with AutomatosX packs in both scopes.
public enum LibraryScope: String, CaseIterable, Sendable {
    case automatosX, all
    public var title: String { self == .automatosX ? "AutomatosX" : "All models" }
    /// Tag for every model AutomatosX did not publish, in the library and the catalog.
    public static let unofficialTag = "Unofficial"
    public static let unofficialNote = "Not officially supported: AutomatosX has not tested this model. The runtime checks compatibility at start and may refuse it."

    /// Rows listed under this scope. `keeping` is a path that stays listed
    /// whatever the scope: the model the app is serving.
    public func visible(_ library: [LocalModel], keeping: String = "") -> [LocalModel] {
        self == .all ? library : library.filter { $0.isAutomatosX || (!keeping.isEmpty && $0.path == keeping) }
    }
}

public struct LocalModel: Codable, Identifiable, Sendable, Equatable {
    public let path: String
    public let ready: Bool
    public let managed: Bool
    public var source = "Local folder"
    /// Bytes that removing this row frees (whole repository for a cache snapshot).
    public var sizeBytes: Int64?
    /// Bytes of the model's own files, following links. A cache whose blobs are
    /// linked to another volume frees almost nothing but is still a large model.
    public var contentBytes: Int64?
    /// Why the server cannot serve this folder by itself, or nil.
    public var unservableReason: String?
    /// The size to show for the model; `sizeBytes` is what removal frees.
    public var displayBytes: Int64? { contentBytes ?? sizeBytes }
    /// Human title plus variant tags, e.g. "Tiel Coder 35B A3B" + [MXFP4, MTP].
    public var label: ModelLabel { ModelLabel(repositoryName: repositoryName) }
    /// One-line text form for alerts and accessibility: "Clef 27B · MXFP4".
    public var displayName: String { label.text }
    /// The repository part of the name without organization or revision.
    public var repositoryName: String {
        let url = URL(fileURLWithPath: path)
        if url.deletingLastPathComponent().lastPathComponent == "snapshots" {
            return name.components(separatedBy: " · ").first?.components(separatedBy: "/").last ?? name
        }
        var folder = url.lastPathComponent
        if managed, let range = folder.range(of: "--") { folder = String(folder[range.upperBound...]) }
        // App-managed folders end with "--<revision>".
        if let range = folder.range(of: #"--[0-9a-f]{7,40}$"#, options: .regularExpression) { folder.removeSubrange(range) }
        return folder
    }
    public var id: String { path }
    public var isAutomatosX: Bool {
        let url = URL(fileURLWithPath: path)
        if url.deletingLastPathComponent().lastPathComponent == "snapshots" {
            return url.deletingLastPathComponent().deletingLastPathComponent().lastPathComponent.hasPrefix("models--AutomatosX--")
        }
        return managed && url.lastPathComponent.hasPrefix("AutomatosX--")
    }

    /// Publishing organization, when the folder name records one (a hub cache
    /// repository or an app-managed "Org--Repo" folder).
    public var organization: String? {
        let url = URL(fileURLWithPath: path)
        if url.deletingLastPathComponent().lastPathComponent == "snapshots" {
            let repository = url.deletingLastPathComponent().deletingLastPathComponent().lastPathComponent
            guard repository.hasPrefix("models--") else { return nil }
            let parts = repository.dropFirst("models--".count).components(separatedBy: "--")
            return parts.count > 1 && !parts[0].isEmpty ? parts[0] : nil
        }
        guard managed, let range = url.lastPathComponent.range(of: "--"), range.lowerBound != url.lastPathComponent.startIndex else { return nil }
        return String(url.lastPathComponent[..<range.lowerBound])
    }

    public func isCatalogAssociated(_ catalog: [CatalogModel]) -> Bool {
        let url = URL(fileURLWithPath: path)
        if url.deletingLastPathComponent().lastPathComponent == "snapshots" {
            let repository = url.deletingLastPathComponent().deletingLastPathComponent().lastPathComponent
            return catalog.contains {
                repository == "models--" + $0.repoId.replacingOccurrences(of: "/", with: "--")
                    && ($0.revision == nil || $0.revision == url.lastPathComponent)
            }
        }
        return managed && catalog.contains { url.lastPathComponent == $0.folderName }
    }
    public var name: String {
        let url = URL(fileURLWithPath: path)
        if url.deletingLastPathComponent().lastPathComponent == "snapshots" {
            return url.deletingLastPathComponent().deletingLastPathComponent().lastPathComponent
                .replacingOccurrences(of: "models--", with: "").replacingOccurrences(of: "--", with: "/")
                + " · " + String(url.lastPathComponent.prefix(8))
        }
        return url.lastPathComponent
    }
}

/// Display name for a model pack. Brand and format words every pack shares
/// (AX, MLX, AXQ) are dropped; quantization and MTP become tags so variants
/// of one model stay distinguishable without a long string.
public struct ModelLabel: Equatable, Sendable {
    public let title: String
    public let tags: [String]
    public var text: String { ([title] + tags).joined(separator: " · ") }

    public init(title: String, tags: [String]) { self.title = title; self.tags = tags }

    public init(repositoryName: String) {
        var tokens = repositoryName.split(separator: "-").map(String.init).filter { !$0.isEmpty }
        if tokens.first?.uppercased() == "AX", tokens.count > 1 { tokens.removeFirst() }
        var words: [String] = [], quant: [String] = [], features: [String] = []
        for token in tokens {
            let upper = token.uppercased()
            if ["MLX", "AXQ"].contains(upper) { continue }
            if upper == "MTP" { features.append("MTP") }
            else if upper.range(of: #"^(MX|NV)FP\d+$"#, options: .regularExpression) != nil { quant.append(upper) }
            else if let match = token.range(of: #"^(\d+)[- ]?bits?$"#, options: [.regularExpression, .caseInsensitive]) {
                quant.append(String(token[match].prefix { $0.isNumber }) + "-bit")
            } else { words.append(token) }
        }
        // A name made only of tags keeps its original spelling as the title.
        title = words.isEmpty ? repositoryName : words.joined(separator: " ")
        tags = words.isEmpty ? [] : quant + features
    }
}

public struct DownloadItem: Identifiable, Sendable {
    public let id = UUID()
    public let model: CatalogModel
    public let destination: String
    public var state = "Queued"
    public var fraction: Double?
    public var detail = "Waiting"
    public var phase: DownloadPhase?
    /// Byte counts from the runtime's transfer phase, or catalog estimates.
    public var bytesDone: Int64?
    public var bytesTotal: Int64?
    public var bytesEstimated = false
    public var bytesPerSecond: Double?
    public var stalledSeconds: TimeInterval?
    public var queuedAt = Date()
    public var startedAt: Date?
    public var finishedAt: Date?
    public var isActive: Bool { ["Queued", "Downloading"].contains(state) }
    public var isFinished: Bool { ["Ready", "Failed", "Cancelled"].contains(state) }
    public var phaseTitle: String {
        if state != "Downloading" { return state }
        return (phase ?? DownloadPhase.inferred(fromFraction: fraction))?.title ?? "Downloading"
    }
    /// Sizes, throughput and time remaining on one line, or nil before any data.
    public var progressSummary: String? {
        guard state == "Downloading" else {
            if state == "Ready", let total = bytesTotal, total > 0 { return (bytesEstimated ? "about " : "") + TransferFormat.bytes(total) }
            return nil
        }
        let remaining = (bytesDone, bytesTotal)
        let eta = remaining.0.flatMap { done in remaining.1.map { $0 - done } }
            .flatMap { TransferRateEstimator.remainingSeconds(remainingBytes: $0, rate: bytesPerSecond) }
        return TransferFormat.summary(done: bytesDone, total: bytesTotal, rate: bytesPerSecond,
                                      remaining: phase == .transfer || phase == nil ? eta : nil, estimated: bytesEstimated)
    }
}

public struct DownloadProgress: Equatable, Sendable {
    public var fraction: Double?
    public var detail: String?
    public var phase: DownloadPhase?
    public var bytesDone: Int64?
    public var bytesTotal: Int64?
    public var terminalReady = false
    public var destination: String?
    public static func parse(_ output: String) -> Self {
        var result = Self()
        for line in output.split(separator: "\n") {
            guard let object = try? JSONSerialization.jsonObject(with: Data(line.utf8)) as? [String: Any] else { continue }
            if object["event"] as? String == "progress" {
                if let done = object["done"] as? Double, let total = object["total"] as? Double,
                   total > 0, done.isFinite, total.isFinite {
                    result.fraction = min(1, max(0, done / total))
                }
                result.detail = object["file"] as? String
                result.phase = (object["phase"] as? String).flatMap(DownloadPhase.init(rawValue:))
                if let done = object["bytes_done"] as? Double, let total = object["bytes_total"] as? Double,
                   done.isFinite, total.isFinite, done >= 0, total > 0, total < Double(Int64.max) {
                    result.bytesDone = Int64(min(done, total)); result.bytesTotal = Int64(total)
                } else {
                    result.bytesDone = nil; result.bytesTotal = nil
                }
            }
            if object["schema_version"] as? String == "ax.download_model.v1" {
                result.terminalReady = object["status"] as? String == "ready"
                result.destination = object["dest"] as? String
                if let errors = object["errors"] as? [String], !errors.isEmpty { result.detail = errors.joined(separator: "\n") }
            }
        }
        return result
    }
}

@MainActor
public final class ModelStore: ObservableObject {
    @Published public private(set) var catalog: [CatalogModel] = []
    /// Other publishers' models the runtime lists, without official support.
    /// Empty for runtimes that predate `community_targets`.
    @Published public private(set) var communityCatalog: [CatalogModel] = []
    /// Community entries offered under the current scope.
    public var visibleCommunityCatalog: [CatalogModel] { scope == .all ? communityCatalog : [] }
    /// The runtime model id for a community model's folder. The runtime
    /// identifies AutomatosX packs and several families from the files, but a
    /// community folder such as a Llama pack needs its catalog preset named.
    public func servingModelID(forPath path: String) -> String? {
        guard let row = library.first(where: { $0.path == path }), !row.isAutomatosX else { return nil }
        return communityCatalog.first { $0.preset != nil && row.isCatalogAssociated([$0]) }?.preset
    }
    @Published public private(set) var supportsNativeDownloads = false
    /// Which discovered models are listed; the app persists the choice.
    @Published public var scope: LibraryScope = .automatosX
    /// The model the app is serving. It stays listed under the narrow scope so
    /// switching back never hides a running model.
    @Published public var servedPath = ""
    /// Models the GUI lists, selects and serves under the current scope.
    public var productLibrary: [LocalModel] { scope.visible(library, keeping: servedPath) }
    /// Discovered models the current scope leaves out.
    public var hiddenCount: Int { library.count - productLibrary.count }
    public func canSelectInGUI(_ path: String) -> Bool {
        productLibrary.contains { $0.path == path && $0.ready && $0.unservableReason == nil && checkedPaths.contains(path) }
    }
    /// A checked, complete library row for this catalog entry, if downloaded.
    public func installedModel(for item: CatalogModel) -> LocalModel? {
        productLibrary.first { $0.ready && checkedPaths.contains($0.path) && $0.isCatalogAssociated([item]) }
    }
    public func activeDownload(for item: CatalogModel) -> DownloadItem? {
        downloads.first { $0.model.target == item.target && $0.isActive }
    }
    public var activeDownloadCount: Int { downloads.filter(\.isActive).count }
    public var finishedDownloadCount: Int { downloads.filter(\.isFinished).count }
    /// Why no catalog download can start right now, or nil when downloads can run.
    public var downloadsBlockReason: String? {
        if refreshing { return "Reading the runtime catalog…" }
        if !supportsNativeDownloads { return "Update your AX Engine runtime for downloads without Python, then refresh the catalog." }
        if removing { return "Wait for model removal to finish." }
        return nil
    }
    /// Why Download is unavailable for one catalog row, or nil when it can start.
    public func downloadBlockReason(for item: CatalogModel) -> String? {
        if let reason = downloadsBlockReason { return reason }
        if !downloadable(item) { return "This model is not in the runtime's catalog. Refresh the catalog, or download it with the AX Engine CLI." }
        return nil
    }
    /// AutomatosX packs, plus community models the runtime itself lists.
    private func downloadable(_ item: CatalogModel) -> Bool {
        item.isOfficial || communityCatalog.contains { $0.target == item.target }
    }
    public func clearFinishedDownloads(id: UUID? = nil) {
        downloads.removeAll { $0.isFinished && (id == nil || $0.id == id) }
    }
    public func dismissError() { error = nil }
    /// The catalog entry whose native download stage this interrupted folder is,
    /// so a retry can be queued from the same row.
    public func catalogEntry(forPartial partial: PartialDownload) -> CatalogModel? {
        let name = URL(fileURLWithPath: partial.path).lastPathComponent
        return (catalog + communityCatalog).first { name == "." + $0.folderName + ".ax-download" }
    }

    @Published public private(set) var library: [LocalModel] = []
    @Published public private(set) var downloads: [DownloadItem] = []
    @Published public private(set) var error: String?
    @Published public private(set) var refreshing = false
    @Published public private(set) var scanning = false
    @Published public private(set) var libraryIssue: String?
    @Published public private(set) var checkedPaths = Set<String>()
    @Published public private(set) var lastScanAt: Date?
    @Published public private(set) var discoveryAttempted = false
    @Published public private(set) var partialDownloads: [PartialDownload] = []
    private var scanGeneration = 0
    private var activeScan: ProcessJob?
    private let scannerURL: URL
    private let scanTimeout: TimeInterval
    private let scanEnvironment: [String: String]
    @Published public private(set) var downloading = false
    @Published public private(set) var removing = false
    public let downloadJob = ProcessJob()
    private let catalogJob = ProcessJob()
    private let removalJob = ProcessJob()
    private var queueTask: Task<Void, Never>?
    /// Downloads cancelled only to start again (a stalled transfer).
    private var restartRequested: Set<UUID> = []
    private var estimators: [UUID: TransferRateEstimator] = [:]
    private var imported: [String] = []
    private let importsURL: URL
    public init(importsURL: URL = AppPaths.support.appendingPathComponent("imported-models.json"),
                scannerURL: URL? = nil, scanTimeout: TimeInterval = 20,
                scanEnvironment: [String: String] = [:]) {
        let sibling = Bundle.main.executableURL!.deletingLastPathComponent().appendingPathComponent("AXEngineModelScanner")
        self.scannerURL = scannerURL ?? (FileManager.default.isExecutableFile(atPath: sibling.path) ? sibling
            : Bundle.main.bundleURL.deletingLastPathComponent().appendingPathComponent("AXEngineModelScanner"))
        self.scanTimeout = scanTimeout
        self.scanEnvironment = scanEnvironment
        self.importsURL = importsURL
        if let data = try? Data(contentsOf: importsURL), let paths = try? JSONDecoder().decode([String].self, from: data) { imported = paths }
    }

    public func refresh(settings: AppSettings) async {
        guard !refreshing else { return }
        refreshing = true; error = nil; supportsNativeDownloads = false
        async let libraryScan: Void = scan(settings: settings)
        do {
            let result = try await catalogJob.run(executable: settings.runtime(),
                arguments: ["download", "--list", "--json"], timeout: 30)
            guard result.status == 0, !result.truncated else { throw AppFailure.message("Cannot read runtime catalog: " + String(result.stderr.suffix(2048))) }
            struct Catalog: Decodable {
                let schemaVersion: String; let downloadBackend: String?; let targets: [CatalogModel]
                let communityTargets: [CatalogModel]?
            }
            let decoder = JSONDecoder(); decoder.keyDecodingStrategy = .convertFromSnakeCase
            let value = try decoder.decode(Catalog.self, from: Data(result.stdout.utf8))
            guard value.schemaVersion == "ax.download_options.v1" else { throw AppFailure.message("Unsupported runtime catalog version.") }
            catalog = value.targets.filter(\.isOfficial)
            communityCatalog = (value.communityTargets ?? []).filter { !$0.isOfficial }
            supportsNativeDownloads = value.downloadBackend == "native-rust-public-v1"
        } catch { self.error = error.localizedDescription }
        refreshing = false
        await libraryScan
    }

    public func scan(settings: AppSettings) async {
        scanGeneration += 1
        let generation = scanGeneration
        let previous = activeScan
        previous?.cancel()
        scanning = true; libraryIssue = nil; checkedPaths = []
        // A superseding scan waits for the previous owned worker to be reaped;
        // repeated navigation cannot accumulate blocked filesystem workers.
        while previous?.running == true { await Task.detached { try? await Task.sleep(for: .milliseconds(50)) }.value }
        guard generation == scanGeneration else { return }
        let job = ProcessJob(); activeScan = job
        var parsedLines = 0
        var found: [String: LocalModel] = [:]
        var partials: [PartialDownload] = []
        var completed = false
        var invalid = false
        var warnings: [String] = []
        defer {
            if generation == scanGeneration {
                scanning = false; discoveryAttempted = true; activeScan = nil
            }
        }
        do {
            guard FileManager.default.isExecutableFile(atPath: scannerURL.path) else {
                libraryIssue = "The library scanner is unavailable. Rebuild or reinstall the app, then retry."
                return
            }
            let request = LibraryScanRequest(root: settings.modelsDirectory, imported: imported)
            let encoded = String(decoding: try JSONEncoder().encode(request), as: UTF8.self)
            let result = try await job.run(executable: scannerURL, arguments: [encoded],
                environment: scanEnvironment, timeout: scanTimeout) { [weak self] output in
                guard let self, generation == self.scanGeneration, !output.truncated else { return }
                // Ignore a partial trailing line. ProcessJob batches UI updates.
                let lines = output.stdout.split(separator: "\n", omittingEmptySubsequences: false).dropLast()
                for line in lines.dropFirst(parsedLines) {
                    guard let event = try? JSONDecoder().decode(LibraryScanEvent.self, from: Data(line.utf8)) else { invalid = true; continue }
                    if let item = event.model { found[item.path] = item; self.checkedPaths.insert(item.path) }
                    if let warning = event.warning, warnings.count < 8 { warnings.append(warning) }
                    if let partial = event.partial, partials.count < 64 { partials.append(partial) }
                    if event.complete { completed = true }
                }
                parsedLines = lines.count
                if !found.isEmpty {
                    var rows = Dictionary(self.library.map { ($0.path, $0) }, uniquingKeysWith: { _, new in new })
                    rows.merge(found) { _, new in new }
                    self.library = rows.values.sorted { $0.path < $1.path }
                }
                if !warnings.isEmpty { self.libraryIssue = warnings.joined(separator: "\n") }
            }
            guard generation == scanGeneration else { return }
            guard result.status == 0, !result.truncated, completed, !invalid else {
                throw AppFailure.message("The library scan did not finish. Retry to check remaining folders.")
            }
            partialDownloads = partials
            if warnings.isEmpty {
                library = found.values.sorted { $0.path < $1.path }; lastScanAt = Date()
            }
        } catch {
            guard generation == scanGeneration else { return }
            libraryIssue = error is CancellationError
                ? "Scan stopped. Results already found are kept; some folders have not been checked."
                : "Scan incomplete. A folder may be slow or unavailable, or macOS may be asking to allow access to an external drive. Results already found are kept. Retry to check remaining folders."
        }
    }

    public func cancelScan() {
        guard scanning else { return }
        scanGeneration += 1
        activeScan?.cancel()
        scanning = false; discoveryAttempted = true
        libraryIssue = "Scan stopped. Results already found are kept; some folders have not been checked."
    }

    public nonisolated static func scanLibrary(root: String, imported: [String], environment: [String: String] = ProcessInfo.processInfo.environment,
                                               emit: ((LocalModel) -> Void)? = nil,
                                               warning: ((String) -> Void)? = nil) -> [LocalModel] {
        let fm = FileManager.default
        var found: [LocalModel] = [], seen = Set<String>()
        func entries(_ url: URL, optional: Bool = false) -> [URL] {
            do { return try fm.contentsOfDirectory(at: url, includingPropertiesForKeys: nil).sorted { $0.path < $1.path } }
            catch {
                let failure = error as NSError
                if !(optional && failure.domain == NSCocoaErrorDomain && failure.code == NSFileReadNoSuchFileError) {
                    warning?("Could not read " + url.lastPathComponent + ". Check its location or storage connection.")
                }
                return []
            }
        }
        func add(_ path: URL, source: String, ready: Bool? = nil, sizeOf: URL? = nil) {
            guard !path.lastPathComponent.hasPrefix(".") else { return }
            let canonical = path.resolvingSymlinksInPath().standardizedFileURL.path
            guard !seen.contains(canonical), fm.fileExists(atPath: path.appendingPathComponent("config.json").path)
                || fm.fileExists(atPath: path.appendingPathComponent("model-manifest.json").path) else { return }
            seen.insert(canonical)
            let item = LocalModel(path: canonical, ready: ready ?? modelReady(path),
                                  managed: canRemove(path: canonical, root: root), source: source,
                                  sizeBytes: ModelFiles.allocatedSize(of: sizeOf ?? path),
                                  contentBytes: ModelFiles.contentSize(of: path),
                                  unservableReason: ModelServability.reason(folder: path))
            found.append(item); emit?(item)
        }
        func linked(_ url: URL) -> Bool { (try? fm.destinationOfSymbolicLink(atPath: url.path)) != nil || url.path.hasPrefix("/Volumes/") }
        var deferred: [() -> Void] = []
        func visit(_ url: URL, action: @escaping () -> Void) {
            if linked(url) { deferred.append(action) } else { action() }
        }
        let rootURL = URL(fileURLWithPath: root)
        visit(rootURL) { for path in entries(rootURL, optional: !root.hasPrefix("/Volumes/")) { add(path, source: "App folder") } }
        if let configured = environment["AX_ENGINE_MODELS_DIR"], configured != root {
            let url = URL(fileURLWithPath: configured)
            visit(url) { for path in entries(url) { add(path, source: "Configured folder") } }
        }
        for path in imported.map({ URL(fileURLWithPath: $0) }) {
            visit(path) {
                guard fm.fileExists(atPath: path.path) else { warning?("An imported folder is unavailable. Reconnect its storage or import it again."); return }
                add(path, source: "Imported")
            }
        }
        let cache = ModelFiles.hubCacheRoot(environment: environment)
        func repository(_ repo: URL) {
            let snapshots = entries(repo.appendingPathComponent("snapshots"), optional: true)
                .filter { (try? $0.resourceValues(forKeys: [.isDirectoryKey]).isDirectory) == true }
            let ranked = snapshots.map { snapshot in
                (url: snapshot, ready: modelReady(snapshot),
                 modified: (try? snapshot.resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate) ?? .distantPast)
            }.sorted { left, right in
                if left.ready != right.ready { return !left.ready && right.ready }
                return left.modified == right.modified ? left.url.path < right.url.path : left.modified < right.modified
            }
            if let selected = ranked.last { add(selected.url, source: "Hugging Face cache", ready: selected.ready, sizeOf: repo) }
        }
        visit(cache) {
            for repo in entries(cache, optional: !cache.path.hasPrefix("/Volumes/")) where repo.lastPathComponent.hasPrefix("models--") {
                visit(repo) { repository(repo) }
            }
        }
        // Deferred roots may enqueue linked repositories. Drain in order.
        var index = 0
        while index < deferred.count { deferred[index](); index += 1 }
        return found.sorted { $0.path < $1.path }
    }

    // Library readiness requires metadata plus complete
    // safetensor files. The runtime still performs format/admission validation.
    public nonisolated static func modelReady(_ path: URL) -> Bool {
        let fm = FileManager.default
        guard fm.fileExists(atPath: path.appendingPathComponent("config.json").path)
            || fm.fileExists(atPath: path.appendingPathComponent("model-manifest.json").path) else { return false }
        let index = path.appendingPathComponent("model.safetensors.index.json")
        if fm.fileExists(atPath: index.path) {
            guard let size = try? index.resourceValues(forKeys: [.fileSizeKey]).fileSize, size <= 16 * 1024 * 1024,
                  let data = try? Data(contentsOf: index),
                  let payload = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                  let map = payload["weight_map"] as? [String: String], !map.isEmpty else { return false }
            return Set(map.values).allSatisfy { shard in
                guard !shard.isEmpty, !shard.hasPrefix("/"),
                      shard.split(separator: "/", omittingEmptySubsequences: false).allSatisfy({ !["", ".", ".."].contains(String($0)) }) else { return false }
                var directory: ObjCBool = false
                return fm.fileExists(atPath: path.appendingPathComponent(shard).path, isDirectory: &directory) && !directory.boolValue
            }
        }
        return ((try? fm.contentsOfDirectory(at: path, includingPropertiesForKeys: [.isRegularFileKey])) ?? [])
            .contains {
                var directory: ObjCBool = false
                return $0.pathExtension.lowercased() == "safetensors" && fm.fileExists(atPath: $0.path, isDirectory: &directory) && !directory.boolValue
            }
    }

    public nonisolated static func canRemove(path: String, root: String) -> Bool {
        let url = URL(fileURLWithPath: path).standardizedFileURL
        let parent = URL(fileURLWithPath: root).resolvingSymlinksInPath().standardizedFileURL
        return url == url.resolvingSymlinksInPath() && url.deletingLastPathComponent() == parent
            && url.path != parent.path && FileManager.default.fileExists(atPath: url.appendingPathComponent("model-manifest.json").path)
    }

    public func importFolder(_ url: URL, settings: AppSettings) async {
        guard FileManager.default.fileExists(atPath: url.appendingPathComponent("config.json").path) else { error = "Choose a model directory containing config.json."; return }
        let path = url.resolvingSymlinksInPath().path
        if !imported.contains(path) { imported.append(path) }
        do {
            try FileManager.default.createDirectory(at: importsURL.deletingLastPathComponent(), withIntermediateDirectories: true)
            try JSONEncoder().encode(imported).write(to: importsURL, options: .atomic)
            await scan(settings: settings)
        } catch { self.error = error.localizedDescription }
    }

    /// The Hugging Face cache the scanner reads, with the same environment.
    public var hubCacheRoot: URL {
        ModelFiles.hubCacheRoot(environment: ProcessInfo.processInfo.environment.merging(scanEnvironment) { _, new in new })
    }

    public func removalTarget(for model: LocalModel, settings: AppSettings) -> ModelRemovalTarget? {
        let target = ModelFiles.removalTarget(path: model.path, modelsRoot: settings.modelsDirectory, cacheRoot: hubCacheRoot)
        // Folders this app downloaded are removable whoever published them;
        // in the shared Hugging Face cache only AutomatosX repositories are.
        if case .cacheRepository = target, !model.isAutomatosX { return nil }
        return target
    }

    /// Delete a downloaded model. The caller owns confirmation and the guard
    /// that the model is not served by this app.
    @discardableResult
    public func remove(_ model: LocalModel, settings: AppSettings) async -> Bool {
        guard !downloading, !removing, let target = removalTarget(for: model, settings: settings) else {
            error = downloading || removing
                ? "Wait for downloads and model removal to finish."
                : "Only models downloaded by AX Engine can be removed here."
            return false
        }
        removing = true; error = nil
        defer { removing = false }
        do {
            switch target {
            case .managedFolder(let url):
                let result = try await removalJob.run(executable: settings.runtime(),
                    arguments: ["models", "rm", url.path, "--yes", "--json"], timeout: 120)
                guard result.status == 0 else { throw AppFailure.message(String(result.stderr.suffix(2048))) }
            case .cacheRepository(let url):
                // The runtime CLI leaves Hugging Face cache entries to Hub
                // tools; the app removes only AutomatosX repositories it fenced.
                try await Task.detached(priority: .userInitiated) { try ModelFiles.removeCacheRepository(url) }.value
            }
            library.removeAll { $0.path == model.path }
            checkedPaths.remove(model.path)
            await scan(settings: settings)
            return true
        } catch {
            self.error = "Could not remove \(model.displayName): " + error.localizedDescription
            await scan(settings: settings)
            return false
        }
    }

    /// Delete an interrupted download stage. Refuses while any download runs
    /// here or the runtime still holds the stage lock.
    public func discardPartial(_ partial: PartialDownload, settings: AppSettings) async {
        guard !downloading, !removing else { error = "Wait for downloads and model removal to finish."; return }
        guard ModelFiles.isPartialDownload(path: partial.path, modelsRoot: settings.modelsDirectory, cacheRoot: hubCacheRoot) else {
            error = "This folder is not an AX Engine partial download."; return
        }
        removing = true; error = nil
        defer { removing = false }
        let url = URL(fileURLWithPath: partial.path)
        do {
            try await Task.detached(priority: .userInitiated) { try ModelFiles.discardPartialDownload(url) }.value
            partialDownloads.removeAll { $0.path == partial.path }
        } catch { self.error = "Could not discard the partial download: " + error.localizedDescription }
    }

    public func enqueue(_ model: CatalogModel, settings: AppSettings) {
        guard !removing else { error = "Wait for model removal to finish."; return }
        guard !downloads.contains(where: { $0.model.target == model.target && ["Queued", "Downloading"].contains($0.state) }) else { return }
        guard downloadable(model) else {
            error = "This model is not in the runtime's catalog. Download other models separately and use the AX Engine CLI."; return
        }
        guard supportsNativeDownloads else {
            error = "Update AX Engine to a runtime with native public-model downloads, then refresh the catalog."; return
        }
        guard model.repoId.split(separator: "/").count == 2,
              model.repoId.range(of: #"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$"#, options: .regularExpression) != nil,
              model.revision?.range(of: #"^[A-Za-z0-9._-]+$"#, options: .regularExpression) != nil || model.revision == nil else {
            error = "The runtime supplied an invalid model identifier."; return
        }
        let destination = URL(fileURLWithPath: settings.modelsDirectory).appendingPathComponent(model.folderName).path
        downloads.append(.init(model: model, destination: destination))
        if queueTask == nil {
            downloading = true
            queueTask = Task { await runQueue(settings: settings) }
        }
    }

    public func retry(_ id: UUID, settings: AppSettings) {
        guard let item = downloads.first(where: { $0.id == id }), ["Failed", "Cancelled"].contains(item.state) else { return }
        downloads.removeAll { $0.id == id }; enqueue(item.model, settings: settings)
    }
    /// Stop an active download and queue it again at once. Verified files
    /// stay, so the new run resumes; used when a transfer stalls.
    public func restartDownload(_ id: UUID) {
        guard let item = downloads.first(where: { $0.id == id }), item.state == "Downloading" else { return }
        restartRequested.insert(id)
        downloadJob.cancel()
    }
    public func cancel(_ id: UUID) {
        restartRequested.remove(id)
        guard let index = downloads.firstIndex(where: { $0.id == id }) else { return }
        if downloads[index].state == "Downloading" { downloadJob.cancel() }
        else if downloads[index].state == "Queued" { downloads[index].state = "Cancelled" }
    }
    public func shutdown() async {
        restartRequested.removeAll()
        for index in downloads.indices where downloads[index].state == "Queued" { downloads[index].state = "Cancelled" }
        cancelScan(); catalogJob.cancel(); removalJob.cancel(); downloadJob.cancel()
        await queueTask?.value
        while catalogJob.running || removalJob.running || activeScan?.running == true {
            await Task.detached { try? await Task.sleep(for: .milliseconds(50)) }.value
        }
    }
    /// Merge one progress snapshot into a transfer row, keeping catalog
    /// estimates until the runtime reports real byte counts.
    private func apply(_ progress: DownloadProgress, to index: Int, id: UUID, now: Date = Date()) {
        downloads[index].fraction = progress.fraction
        if let detail = progress.detail { downloads[index].detail = detail }
        downloads[index].phase = progress.phase ?? DownloadPhase.inferred(fromFraction: progress.fraction)
        var done = progress.bytesDone, total = progress.bytesTotal, estimated = false
        if done == nil, let approx = downloads[index].model.approxSizeBytes, let fraction = progress.fraction,
           (downloads[index].phase ?? .transfer) == .transfer {
            // Legacy runtimes report only the overall ratio; transfers span 0–90 %.
            done = Int64((min(fraction / 0.9, 1) * Double(approx)).rounded()); total = approx; estimated = true
        }
        if let total, total > 0 {
            downloads[index].bytesTotal = total; downloads[index].bytesEstimated = estimated
            downloads[index].bytesDone = done
            if let done, downloads[index].phase == .transfer {
                downloads[index].bytesPerSecond = estimators[id]?.observe(bytes: done, at: now)
                downloads[index].stalledSeconds = estimators[id]?.stalledFor(at: now)
            }
        }
        if downloads[index].phase != .transfer { downloads[index].bytesPerSecond = nil; downloads[index].stalledSeconds = nil }
    }

    /// A long transfer must survive an unattended Mac.
    let downloadPower = PowerActivity(reason: "Downloading models")

    private func runQueue(settings: AppSettings) async {
        downloadPower.active = true
        defer { queueTask = nil; downloading = false; downloadPower.active = false }
        while let index = downloads.firstIndex(where: { $0.state == "Queued" }) {
            let id = downloads[index].id, item = downloads[index]
            downloads[index].state = "Downloading"; downloads[index].startedAt = Date()
            downloads[index].bytesTotal = item.model.approxSizeBytes; downloads[index].bytesEstimated = item.model.approxSizeBytes != nil
            estimators[id] = TransferRateEstimator()
            defer { estimators[id] = nil }
            do {
                try FileManager.default.createDirectory(atPath: settings.modelsDirectory, withIntermediateDirectories: true)
                let result = try await downloadJob.run(executable: settings.runtime(),
                    arguments: ["download", item.model.target, "--dest", item.destination, "--progress-json"]) { [weak self] value in
                        guard let self, let i = self.downloads.firstIndex(where: { $0.id == id }) else { return }
                        let progress = DownloadProgress.parse(String(value.stdout.suffix(65_536)))
                        self.apply(progress, to: i, id: id)
                    }
                let progress = DownloadProgress.parse(result.stdout)
                guard result.status == 0, progress.terminalReady, let destination = progress.destination,
                      URL(fileURLWithPath: destination).resolvingSymlinksInPath() == URL(fileURLWithPath: item.destination).resolvingSymlinksInPath(),
                      FileManager.default.fileExists(atPath: URL(fileURLWithPath: destination).appendingPathComponent("model-manifest.json").path),
                      Self.modelReady(URL(fileURLWithPath: destination)) else {
                    throw AppFailure.message(progress.detail ?? String(result.stderr.suffix(2048)))
                }
                if let i = downloads.firstIndex(where: { $0.id == id }) {
                    downloads[i].state = "Ready"; downloads[i].fraction = 1; downloads[i].phase = .ready
                    downloads[i].finishedAt = Date(); downloads[i].bytesPerSecond = nil; downloads[i].stalledSeconds = nil
                    if let total = downloads[i].bytesTotal { downloads[i].bytesDone = total }
                    downloads[i].detail = "Complete weight files verified. The runtime validates compatibility when you start the model."
                }
                await scan(settings: settings)
            } catch {
                if restartRequested.remove(id) != nil, let i = downloads.firstIndex(where: { $0.id == id }) {
                    // Same row, back at the head of the queue.
                    downloads[i].state = "Queued"; downloads[i].fraction = nil; downloads[i].phase = nil
                    downloads[i].bytesPerSecond = nil; downloads[i].stalledSeconds = nil; downloads[i].bytesDone = nil
                    downloads[i].detail = "Restarting; verified files are kept."
                    continue
                }
                if let i = downloads.firstIndex(where: { $0.id == id }) {
                    downloads[i].state = error is CancellationError ? "Cancelled" : "Failed"
                    downloads[i].finishedAt = Date(); downloads[i].bytesPerSecond = nil; downloads[i].stalledSeconds = nil
                    downloads[i].detail = error is CancellationError ? "Download cancelled. Retry resumes through AX Engine." : error.localizedDescription
                }
            }
        }
    }
}
