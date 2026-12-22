import SwiftUI
import AppKit
import AXEngineAppCore

/// Saved conversations, newest first: a column beside the chat when there is
/// room, otherwise a popover with the same content.
struct ConversationList: View {
    @ObservedObject var chat: ChatStore
    /// Called after a choice, so a popover can close.
    var chosen: () -> Void = {}
    @State private var query = ""
    @State private var renaming: ConversationSummary?
    @State private var newName = ""
    @State private var deleting: ConversationSummary?
    @State private var deletingAll = false

    var body: some View {
        let rows = chat.conversations.filter { $0.matches(query) }
        VStack(alignment: .leading, spacing: 0) {
            HStack(spacing: 6) {
                Image(systemName: "magnifyingglass").font(.system(size: 11)).foregroundStyle(Brand.text3)
                TextField("Search conversations", text: $query).textFieldStyle(.plain).font(.system(size: 12))
                Menu {
                    Button("Delete All Conversations…", role: .destructive) { deletingAll = true }
                        .disabled(chat.generating || !chat.conversations.contains(where: \.readable))
                } label: { Image(systemName: "ellipsis").font(.system(size: 11)) }
                .menuStyle(.borderlessButton).menuIndicator(.hidden).fixedSize()
                .accessibilityLabel("Conversation list actions")
            }
            .padding(.horizontal, 9).padding(.vertical, 6)
            .background(Brand.inset, in: RoundedRectangle(cornerRadius: 7, style: .continuous))
            .padding(10)
            ScrollView {
                LazyVStack(alignment: .leading, spacing: 1) {
                    ForEach(rows) { row($0) }
                    if rows.isEmpty {
                        Text(query.isEmpty ? "Conversations you start appear here." : "No conversation matches “\(query)”.")
                            .font(.system(size: 12)).foregroundStyle(Brand.text3).padding(10)
                    }
                }
                .padding(.horizontal, 8).padding(.bottom, 10)
            }
        }
        .task { await chat.refreshConversations() }
        .alert("Rename conversation", isPresented: Binding(get: { renaming != nil }, set: { if !$0 { renaming = nil } })) {
            TextField("Name", text: $newName)
            Button("Rename") { if let target = renaming { chat.rename(target, to: newName) }; renaming = nil }
            Button("Cancel", role: .cancel) { renaming = nil }
        } message: { Text("Leave it empty to use the first message.") }
        .alert(deleting.map { "Delete “\($0.title)”?" } ?? "Delete conversation?",
               isPresented: Binding(get: { deleting != nil }, set: { if !$0 { deleting = nil } })) {
            Button("Delete", role: .destructive) { if let target = deleting { chat.delete(target) }; deleting = nil }
            Button("Cancel", role: .cancel) { deleting = nil }
        } message: { Text("This removes the conversation from this Mac. It can't be undone.") }
        .alert("Delete all conversations?", isPresented: $deletingAll) {
            Button("Delete All", role: .destructive) { Task { await chat.deleteAllConversations() } }
            Button("Cancel", role: .cancel) {}
        } message: { Text("This removes every saved conversation from this Mac. Files that could not be read are kept. It can't be undone.") }
    }

    private func row(_ item: ConversationSummary) -> some View {
        let selected = item.id == chat.currentID
        return Button { chat.open(item); chosen() } label: {
            VStack(alignment: .leading, spacing: 2) {
                HStack(spacing: 5) {
                    if !item.readable { Image(systemName: "exclamationmark.triangle").font(.system(size: 10)).foregroundStyle(Brand.warn) }
                    Text(item.title).font(.system(size: 12.5, weight: selected ? .semibold : .regular))
                        .foregroundStyle(Brand.text1).lineLimit(1)
                }
                Text(item.updated.formatted(.relative(presentation: .named))).font(.system(size: 11)).foregroundStyle(Brand.text3).lineLimit(1)
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding(.horizontal, 9).padding(.vertical, 6)
            .background(selected ? Brand.control : .clear, in: RoundedRectangle(cornerRadius: 7, style: .continuous))
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .disabled(chat.generating && !selected)
        .help(chat.generating && !selected ? "Wait for the reply to finish, or stop it, to switch conversations." : item.title)
        .accessibilityAddTraits(selected ? .isSelected : [])
        .contextMenu {
            Button("Rename…") { newName = item.title; renaming = item }.disabled(!item.readable || chat.generating)
            Button("Show in Finder") { NSWorkspace.shared.activateFileViewerSelecting([item.url]) }
            Divider()
            Button("Delete…", role: .destructive) { deleting = item }.disabled(chat.generating)
        }
    }
}

/// Playground sampling and length, changed in place. Values save at once and
/// apply to the next message.
struct GenerationPopover: View {
    @ObservedObject var model: ApplicationModel
    let supportsTemperature: Bool
    @State private var maxTokens = 0
    @State private var custom = false
    @State private var temperature = 0.7

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            Text("Request settings").font(Brand.Font.cardTitle)
            HStack {
                Text("Maximum output")
                Spacer()
                TextField("Tokens", value: $maxTokens, format: .number.grouping(.never))
                    .textFieldStyle(.roundedBorder).multilineTextAlignment(.trailing).frame(width: 76).onSubmit(apply)
                Stepper("Maximum output tokens", value: $maxTokens, in: 256...32768, step: 1024).labelsHidden()
                Text("tokens").foregroundStyle(Brand.text3)
            }
            Toggle("Set temperature", isOn: $custom).disabled(!supportsTemperature)
            if custom {
                HStack {
                    Slider(value: $temperature, in: 0...2, step: 0.05) { Text("Temperature") }.labelsHidden()
                        .accessibilityLabel("Temperature")
                    Text(String(format: "%.2f", temperature)).monospacedDigit().frame(width: 36, alignment: .trailing)
                }
                .disabled(!supportsTemperature)
            }
            Text(supportsTemperature ? "Without a temperature, the model's own sampling defaults apply. Reasoning counts toward the output limit."
                                     : "The running model does not report a temperature control. Reasoning counts toward the output limit.")
                .font(Brand.Font.caption).foregroundStyle(Brand.text3).fixedSize(horizontal: false, vertical: true)
        }
        .font(.system(size: 12.5)).padding(16).frame(width: 320)
        .onAppear {
            maxTokens = model.settings.maxTokens
            custom = !model.settings.useRuntimeSampling
            temperature = model.settings.temperature
        }
        .onChange(of: custom) { _, _ in apply() }
        .onChange(of: temperature) { _, _ in apply() }
        .onChange(of: maxTokens) { _, _ in apply() }
        .onDisappear(perform: apply)
    }

    private func apply() {
        // The field may hold a value outside the range while it is edited.
        guard (1...32768).contains(maxTokens) else { return }
        model.updateGeneration(maxTokens: maxTokens, useRuntimeSampling: !custom, temperature: temperature)
    }
}
