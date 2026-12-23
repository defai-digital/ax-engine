import Foundation
import Combine

// MTPLX's supervisor/client separation is retained, with AX Engine contracts.
// Ownership is a live Process handle; no PID-file adoption or port-based kills.
@MainActor
public final class RuntimeController: ObservableObject {
    @Published public private(set) var state = "Stopped"
    @Published public private(set) var models: [RunningModel] = []
    @Published public private(set) var metrics: [String: Double] = [:]
    @Published public private(set) var error: String?
    @Published public private(set) var connection: EngineConnection?
    @Published public private(set) var owned = false
    @Published public private(set) var busy = false
    @Published public private(set) var logs = ""
    @Published public private(set) var startedAt: Date?
    @Published public private(set) var lastSuccessfulCheck: Date?
    @Published public private(set) var selectedModel = ""
    /// The serving mode the current app-owned launch was started with.
    @Published public private(set) var servingMode: ServingMode = .auto
    /// The request admission cap the current app-owned launch was started with.
    @Published public private(set) var concurrentRequests = AppSettings.defaultConcurrentRequests
    /// Whether the current app-owned launch requires a bearer key.
    @Published public private(set) var requiresAPIKey = false
    @Published public private(set) var history = MetricHistory()
    private var mtpWindow = MTPCounterWindow()
    private var tokenRate = CounterRate(key: "ax_engine_scheduled_tokens_total")
    /// History key for tokens the runtime scheduled per second (prompt and
    /// output together) between successful polls.
    public nonisolated static let tokenRateKey = "scheduledTokensPerSecond"
    public let job = ProcessJob(terminationGrace: 8)
    private let logStore = BoundedLogStore(capacity: 250)
    private var generation = UUID()
    private var launch: Task<Void, Never>?
    private var polling: Task<Void, Never>?
    public var ready: Bool { connection != nil && !models.isEmpty && ["Running", "Attached"].contains(state) }
    private let portAvailable: @Sendable (Int) -> Bool
    public init(portAvailable: @escaping @Sendable (Int) -> Bool = PortProbe.isAvailable) {
        self.portAvailable = portAvailable
    }

    /// The Home error line for a runtime that exited on its own.
    public nonisolated static func exitMessage(status: Int32, signaled: Bool, stderr: String) -> String {
        let head: String
        if signaled {
            let name = status == SIGKILL ? " (SIGKILL)" : status == SIGTERM ? " (SIGTERM)" : status == SIGSEGV ? " (SIGSEGV)" : status == SIGABRT ? " (SIGABRT)" : ""
            head = "The runtime was killed by signal \(status)\(name)"
        } else {
            head = "Runtime exited (\(status))"
        }
        // A killed runtime's last line is usually routine ("listening on ..."),
        // so quote only a problem line; an exit code keeps the last line.
        let diagnostic = signaled
            ? stderr.split(whereSeparator: \.isNewline).last(where: LogFilter.isProblem).map(String.init).flatMap(lastDiagnostic)
            : lastDiagnostic(stderr)
        if let diagnostic { return head + ": " + diagnostic }
        return head + (signaled ? ", without an error message. Another process or macOS stopped it." : ". Check the runtime output.")
    }

    /// The last meaningful runtime diagnostic line, for an exit message.
    public nonisolated static func lastDiagnostic(_ stderr: String) -> String? {
        let lines = stderr.split(whereSeparator: \.isNewline).map { $0.trimmingCharacters(in: .whitespaces) }
        guard let line = lines.last(where: { !$0.isEmpty }) else { return nil }
        return line.count > 400 ? String(line.prefix(400)) + "…" : line
    }

    /// The `ax-engine serve` argument list for one launch. Loopback and offline
    /// are fixed; the serving mode and request cap are forwarded after `--`.
    /// Names the model for a folder the runtime cannot identify by itself.
    /// The app sets it for community models, whose folders carry no AX
    /// manifest identity; nil leaves identification to the runtime.
    public var modelIDResolver: ((String) -> String?)?

    public nonisolated static func launchArguments(model: String, settings: AppSettings, modelID: String? = nil) -> [String] {
        let options = settings.serverOptions + (modelID.map { ["--model-id", $0] } ?? [])
        return ["serve", model, "--offline", "--host", "127.0.0.1", "--port", String(settings.port)]
            + (options.isEmpty ? [] : ["--"] + options)
    }

    public func start(model: String, settings: AppSettings) {
        guard !busy, !owned, connection == nil else { return }
        do {
            try settings.validate()
            let executable = try settings.runtime()
            guard !model.isEmpty, !model.hasPrefix("-"), !model.contains("\0") else {
                throw AppFailure.message("Select an installed model or enter a model alias.")
            }
            // A second listener would fail to bind only after model load, and a
            // different service there could answer readiness probes instead.
            guard portAvailable(settings.port) else {
                throw AppFailure.message("Port \(settings.port) is already in use, possibly by another AX Engine service. Connect to it below, stop that service, or choose another port in Settings.")
            }
            let identity = UUID(); generation = identity
            history = MetricHistory(); mtpWindow.reset(); tokenRate.reset()
            // Empty disables auth on the runtime and overrides any inherited key.
            let key = settings.requireAPIKey ? UUID().uuidString + UUID().uuidString : ""
            let redact: (String) -> String = { key.isEmpty ? $0 : $0.replacingOccurrences(of: key, with: "[redacted]") }
            let candidate = EngineConnection(port: settings.port, apiKey: key)
            busy = true; owned = true; state = "Starting"; error = nil; logs = ""; issueFollowsLaunch = true
            selectedModel = model; servingMode = settings.servingMode; concurrentRequests = settings.concurrentRequests
            requiresAPIKey = settings.requireAPIKey
            startedAt = Date(); lastSuccessfulCheck = nil
            launch = Task { [self] in
                do {
                    let result = try await job.run(executable: executable,
                        arguments: Self.launchArguments(model: model, settings: settings, modelID: modelIDResolver?(model)),
                        environment: ["AX_ENGINE_API_KEY": key]) { [weak self] value in
                            guard let self else { return }
                            let next = redact(String(value.stderr.suffix(32_768)))
                            if next != self.logs { self.logs = next }
                        }
                    guard generation == identity else { return }
                    error = Self.exitMessage(status: result.status, signaled: result.signaled, stderr: redact(result.stderr))
                } catch is CancellationError {
                    guard generation == identity else { return }
                } catch {
                    guard generation == identity else { return }
                    self.error = redact(error.localizedDescription)
                }
                guard generation == identity else { return }
                polling?.cancel(); connection = nil; models = []; metrics = [:]
                history.append([:]); mtpWindow.reset(); tokenRate.reset()
                busy = false; owned = false; state = error == nil ? "Stopped" : "Failed"
            }
            polling = Task {
                let deadline = Date().addingTimeInterval(600)
                while !Task.isCancelled && generation == identity {
                    do {
                        let discovered = try await candidate.models()
                        guard !Task.isCancelled, generation == identity, job.running else { return }
                        models = discovered; connection = candidate; state = "Running"; busy = false; lastSuccessfulCheck = Date()
                        await monitor(candidate, identity: identity)
                        return
                    } catch {
                        guard !Task.isCancelled, generation == identity else { return }
                        if Date() > deadline {
                            self.error = "Runtime readiness timed out. Stop the runtime or inspect its output."
                            state = "Not ready"; busy = false
                            return
                        }
                    }
                    try? await Task.sleep(for: .seconds(1))
                }
            }
        } catch { issueFollowsLaunch = false; self.error = error.localizedDescription; state = "Failed" }
    }

    public func attach(port: Int, apiKey: String) async {
        guard !busy, !owned, connection == nil else { return }
        guard (1024...65535).contains(port) else { error = "Choose a port between 1024 and 65535."; return }
        let identity = UUID(); generation = identity
        history = MetricHistory(); mtpWindow.reset(); tokenRate.reset()
        busy = true; state = "Connecting"; error = nil; issueFollowsLaunch = false
        startedAt = Date(); lastSuccessfulCheck = nil; selectedModel = ""
        let candidate = EngineConnection(port: port, apiKey: apiKey)
        do {
            let discovered = try await candidate.models()
            guard generation == identity else { return }
            connection = candidate; models = discovered; state = "Attached"; busy = false; lastSuccessfulCheck = Date()
            polling = Task { await monitor(candidate, identity: identity) }
        } catch {
            guard generation == identity else { return }
            self.error = error.localizedDescription; state = "Failed"; busy = false
        }
    }

    /// Misses in a row before the connection counts as degraded. One slow
    /// probe is routine while a long prompt is being processed.
    nonisolated static func toleratedMisses(_ error: any Error) -> Int {
        (error as? URLError)?.code == .timedOut ? 4 : 1
    }

    /// Heading for `error`: only a runtime that was launched and exited has
    /// "stopped"; a probe, attach or launch failure says so.
    public nonisolated static func issueTitle(state: String, launched: Bool) -> String {
        switch state {
        case "Connection degraded": return "The server is not responding"
        case "Not ready": return "The model is taking too long to load"
        default: return launched ? "The server stopped" : "Could not connect or start"
        }
    }
    /// Whether the current error follows a runtime this app launched.
    @Published public private(set) var issueFollowsLaunch = false
    public var issueTitle: String { Self.issueTitle(state: state, launched: issueFollowsLaunch) }

    private func monitor(_ client: EngineConnection, identity: UUID) async {
        var misses = 0
        while !Task.isCancelled && generation == identity {
            do {
                let latest = try await client.metrics()
                let discovered = try await client.models()
                guard !Task.isCancelled, generation == identity else { return }
                let modelsChanged = models != discovered
                if modelsChanged && models.map(\.id).sorted() != discovered.map(\.id).sorted() {
                    history = MetricHistory(); mtpWindow.reset(); tokenRate.reset()
                }
                misses = 0
                let checked = Date()
                var plotted = latest
                plotted["mtpAcceptedPercent"] = mtpWindow.observe(latest, at: checked)
                plotted[Self.tokenRateKey] = tokenRate.observe(latest, at: checked)
                history.append(plotted, at: checked)
                // Each @Published write notifies every observer, so write
                // only what changed; the steady-state poll stays one update.
                if metrics != latest { metrics = latest }
                if modelsChanged { models = discovered }
                if error != nil { error = nil }
                let healthy = owned ? "Running" : "Attached"
                if state != healthy { state = healthy }
                lastSuccessfulCheck = checked
            } catch {
                guard !Task.isCancelled, generation == identity else { return }
                // A busy, unauthorized or changed-schema service is not dead.
                // Never auto-kill a serving model on a probe failure.
                misses += 1
                history.append([:]); mtpWindow.reset(); tokenRate.reset()
                if misses > Self.toleratedMisses(error) {
                    metrics = [:]
                    state = "Connection degraded"; self.error = error.localizedDescription
                }
            }
            try? await Task.sleep(for: .seconds(2))
        }
    }

    public func stop() async {
        guard owned else { detach(); return }
        generation = UUID(); polling?.cancel(); polling = nil
        state = "Stopping"; busy = true
        history.append([:]); mtpWindow.reset(); tokenRate.reset()
        launch?.cancel(); job.cancel()
        await launch?.value
        await logStore.append(logs, stream: .stderr)
        connection = nil; models = []; metrics = [:]; owned = false; busy = false; state = "Stopped"
        error = nil; lastSuccessfulCheck = nil; startedAt = nil
    }

    /// Stop the app-owned server and start it again, optionally on another
    /// model. Settings such as the port are re-read for the new launch.
    public func restart(model: String? = nil, settings: AppSettings) async {
        guard owned, state != "Stopping" else { return }
        let target = model ?? selectedModel
        await stop()
        start(model: target, settings: settings)
    }

    /// Clear a reported problem once nothing is running.
    public func dismissError() {
        guard !owned, !busy, connection == nil else { return }
        error = nil; state = "Stopped"
    }

    public func detach() {
        guard !owned else { return }
        generation = UUID(); polling?.cancel(); polling = nil
        history.append([:]); mtpWindow.reset(); tokenRate.reset()
        connection = nil; models = []; metrics = [:]; busy = false; state = "Stopped"; error = nil; lastSuccessfulCheck = nil; startedAt = nil
    }
}
