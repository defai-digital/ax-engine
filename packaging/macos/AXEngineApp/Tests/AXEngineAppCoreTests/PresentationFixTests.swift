import Foundation
import Testing
@testable import AXEngineAppCore

@Test func explicitLogLevelWinsOverKeywords() {
    #expect(LogFilter.level("2026-12-22T01:02:03Z  INFO ax_engine: summary failed=0 error_rate=0") == .info)
    #expect(LogFilter.level("2026-12-22T01:02:03Z ERROR ax_engine: load") == .error)
    #expect(!LogFilter.isProblem("INFO ax_engine: 0 requests failed"))
    #expect(LogFilter.isProblem("2026-12-22T01:02:03Z  WARN ax_engine: slow"))
    #expect(LogFilter.isProblem("thread 'main' panicked at src/main.rs"))
}

@Test func issueTitleFollowsTheState() {
    #expect(RuntimeController.issueTitle(state: "Connection degraded", launched: true) == "The server is not responding")
    #expect(RuntimeController.issueTitle(state: "Failed", launched: true) == "The server stopped")
    #expect(RuntimeController.issueTitle(state: "Failed", launched: false) == "Could not connect or start")
    #expect(RuntimeController.toleratedMisses(URLError(.timedOut)) > RuntimeController.toleratedMisses(URLError(.cannotConnectToHost)))
}

@Test func markdownListsQuotesTablesAndRules() {
    #expect(MarkdownBlocks.split("Intro:\n- one\n  more\n  - nested\n\n- [x] done\nAfter") == [
        .text("Intro:"),
        .list([.init(marker: "•", level: 0, text: "one\nmore"), .init(marker: "•", level: 1, text: "nested"),
               .init(marker: "☑", level: 0, text: "done")]),
        .text("After")])
    #expect(MarkdownBlocks.split("1. a\n2) b") == [.list([.init(marker: "1.", level: 0, text: "a"), .init(marker: "2)", level: 0, text: "b")])])
    #expect(MarkdownBlocks.split("> q1\n>q2\n\n---\nend") == [.quote("q1\nq2"), .rule, .text("end")])
    #expect(MarkdownBlocks.split("| A | B |\n|---|:-:|\n| 1 | x\\|y |\n| 2 |\n\nafter") == [
        .table(header: ["A", "B"], rows: [["1", "x|y"], ["2", ""]]), .text("after")])
    // Near misses stay text.
    for text in ["a | b\nplain", "-5 degrees", "3.14 is pi", "*emphasis* here", "--"] {
        #expect(MarkdownBlocks.split(text) == [.text(text)])
    }
    // Code is never parsed as prose.
    #expect(MarkdownBlocks.split("```\n- x\n| a |\n```") == [.code(language: nil, body: "- x\n| a |\n")])
}

@Test @MainActor func powerActivityTogglesOnce() {
    let power = PowerActivity(reason: "Test")
    power.active = true; power.active = true
    #expect(power.active)
    power.active = false
    #expect(!power.active)
}
