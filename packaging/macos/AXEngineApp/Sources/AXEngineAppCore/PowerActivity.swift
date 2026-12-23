import Foundation

/// Holds off idle system sleep while `active` is true. The display may still
/// sleep, and closing a laptop lid still sleeps the Mac.
@MainActor
public final class PowerActivity {
    private let reason: String
    private var token: (any NSObjectProtocol)?
    public init(reason: String) { self.reason = reason }
    public var active: Bool {
        get { token != nil }
        set {
            guard newValue != active else { return }
            if newValue {
                token = ProcessInfo.processInfo.beginActivity(options: [.userInitiated, .idleSystemSleepDisabled], reason: reason)
            } else if let token {
                ProcessInfo.processInfo.endActivity(token); self.token = nil
            }
        }
    }
}
