// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// A window with the controls that programs of a Mac have, for mac_e2e.py. After every change it writes what it holds and what was done to it into the file
// that TOOLPAD_STATE names, so that the check can compare what the tools say with what the program saw.
import AppKit

final class Canvas: NSView {
    var report: (String) -> Void = { _ in }
    private var start = NSPoint.zero
    private var moves = 0

    override var isFlipped: Bool { true }
    override func isAccessibilityElement() -> Bool { false }

    override func draw(_ dirty: NSRect) {
        NSColor.systemTeal.setFill()
        bounds.fill()
        NSColor.systemRed.setFill()
        NSRect(x: bounds.midX - 20, y: bounds.midY - 20, width: 40, height: 40).fill()
    }

    private func place(_ event: NSEvent) -> NSPoint { convert(event.locationInWindow, from: nil) }
    override func mouseDown(with event: NSEvent) { (start, moves) = (place(event), 0) }
    override func mouseDragged(with event: NSEvent) { moves += 1 }
    override func rightMouseUp(with event: NSEvent) { report("right click") }
    override func mouseUp(with event: NSEvent) {
        let end = place(event)
        report(moves == 0 ? String(format: "click %.0f %.0f x%d", end.x, end.y, event.clickCount)
            : String(format: "drag %.0f %.0f to %.0f %.0f", start.x, start.y, end.x, end.y))
    }
}

final class ToolPad: NSObject, NSApplicationDelegate, NSTableViewDataSource, NSTableViewDelegate, NSTextViewDelegate, NSTextFieldDelegate {
    private let state = ProcessInfo.processInfo.environment["TOOLPAD_STATE"] ?? NSTemporaryDirectory() + "toolpad.json"
    private let window = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 760, height: 560), styleMask: [.titled, .closable, .miniaturizable, .resizable], backing: .buffered, defer: false)
    private let name = NSTextField(), password = NSSecureTextField(), news = NSButton(checkboxWithTitle: "Newsletter", target: nil, action: nil)
    private let size = NSPopUpButton(), volume = NSSlider(value: 20, minValue: 0, maxValue: 100, target: nil, action: nil)
    private let notes = NSTextView(), table = NSTableView(), canvas = Canvas(), status = NSTextField(labelWithString: "Nothing sent yet")
    private var sent: [String] = [], drawn: [String] = [], picked = -1, opened = -1

    func applicationDidFinishLaunching(_ notification: Notification) {
        makeMenus()
        window.title = "Tool Pad"
        label("Name", 20, 20)
        put(name, 110, 18, 220, 24, called: "Name")
        label("Password", 20, 52)
        put(password, 110, 50, 220, 24, called: "Password")
        put(news, 110, 82, 160, 20)
        label("Size", 20, 112)
        put(size, 110, 108, 140, 26)
        label("Volume", 20, 144)
        put(volume, 110, 142, 220, 24, called: "Volume")
        label("Notes", 20, 176)
        put(NSButton(title: "Send", target: self, action: #selector(send)), 110, 340, 100, 30)
        put(status, 20, 380, 400, 20)
        put(canvas, 440, 340, 290, 190)

        name.delegate = self
        password.delegate = self
        password.stringValue = "hunter2"
        news.state = .on
        size.addItems(withTitles: ["Small", "Medium", "Large"])
        for control in [news, size, volume] as [NSControl] {
            control.target = self
            control.action = #selector(changed)
        }
        canvas.report = { [unowned self] what in
            drawn.append(what)
            write()
        }

        notes.string = "Line one"
        notes.delegate = self
        notes.isRichText = false
        notes.allowsUndo = true
        notes.isAutomaticQuoteSubstitutionEnabled = false
        notes.isAutomaticDashSubstitutionEnabled = false
        notes.isAutomaticTextReplacementEnabled = false
        notes.isAutomaticSpellingCorrectionEnabled = false
        notes.autoresizingMask = [.width]
        notes.setAccessibilityLabel("Notes")
        scroll(notes, 110, 176, 300, 150)
        notes.frame = NSRect(x: 0, y: 0, width: 285, height: 150)

        for (id, title, width) in [("item", "Item", 130.0), ("price", "Price", 90.0)] {
            let column = NSTableColumn(identifier: .init(id))
            column.title = title
            column.width = width
            table.addTableColumn(column)
        }
        table.dataSource = self
        table.delegate = self
        table.target = self
        table.doubleAction = #selector(open)
        table.setAccessibilityLabel("Goods")
        scroll(table, 440, 20, 290, 300)

        window.center()
        window.makeKeyAndOrderFront(nil)
        window.makeFirstResponder(name)
        NSApp.activate(ignoringOtherApps: true)
        write()
    }

    private func put(_ view: NSView, _ x: CGFloat, _ y: CGFloat, _ width: CGFloat, _ height: CGFloat, called: String? = nil) {
        view.frame = NSRect(x: x, y: 560 - y - height, width: width, height: height)
        if let called { view.setAccessibilityLabel(called) }
        window.contentView!.addSubview(view)
    }

    private func label(_ text: String, _ x: CGFloat, _ y: CGFloat) { put(NSTextField(labelWithString: text), x, y, 90, 20) }

    private func scroll(_ view: NSView, _ x: CGFloat, _ y: CGFloat, _ width: CGFloat, _ height: CGFloat) {
        let area = NSScrollView()
        area.hasVerticalScroller = true
        area.documentView = view
        put(area, x, y, width, height)
    }

    private func makeMenus() {
        let bar = NSMenu()
        func menu(_ title: String, _ entries: [(String, Selector, String)]) {
            let item = NSMenuItem()
            item.submenu = NSMenu(title: title)
            for (name, action, key) in entries {
                item.submenu!.addItem(withTitle: name, action: action, keyEquivalent: key).target = responds(to: action) ? self : nil
            }
            bar.addItem(item)
        }
        menu("Tool Pad", [("About Tool Pad", #selector(about), ""), ("Quit Tool Pad", #selector(NSApplication.terminate), "q")])
        menu("File", [("Save Notes", #selector(save), "s"), ("Close", #selector(NSWindow.performClose), "w")])
        menu("Edit", [("Undo", Selector(("undo:")), "z"), ("Cut", #selector(NSText.cut), "x"), ("Copy", #selector(NSText.copy(_:)), "c"),
                      ("Paste", #selector(NSText.paste), "v"), ("Select All", #selector(NSText.selectAll), "a")])
        NSApp.mainMenu = bar
    }

    @objc func about() {
        let alert = NSAlert()
        alert.messageText = "Tool Pad"
        alert.informativeText = "A window for checks."
        alert.addButton(withTitle: "Fine")
        alert.beginSheetModal(for: window) { [unowned self] _ in
            sent.append("about closed")
            write()
        }
    }

    @objc func save() {
        try? notes.string.write(toFile: state + ".notes.txt", atomically: true, encoding: .utf8)
        status.stringValue = "Notes saved"
        write()
    }

    @objc func send() {
        status.stringValue = "Thanks, \(name.stringValue) (\(size.titleOfSelectedItem ?? "")\(news.state == .on ? ", news" : ""))"
        sent.append(status.stringValue)
        write()
    }

    @objc func open() {
        opened = table.clickedRow
        status.stringValue = "Opened item \(opened)"
        write()
    }

    @objc func changed() { write() }
    func controlTextDidChange(_ notification: Notification) { write() }
    func textDidChange(_ notification: Notification) { write() }
    func applicationShouldTerminateAfterLastWindowClosed(_ app: NSApplication) -> Bool { true }

    func numberOfRows(in table: NSTableView) -> Int { 300 }
    func tableView(_ table: NSTableView, viewFor column: NSTableColumn?, row: Int) -> NSView? {
        NSTextField(labelWithString: column?.identifier.rawValue == "item" ? String(format: "item %03d", row) : String(format: "%.2f", Double(row) * 1.25 + 0.5))
    }
    func tableViewSelectionDidChange(_ notification: Notification) {
        picked = table.selectedRow
        write()
    }

    private func write() {
        let all: [String: Any] = ["name": name.stringValue, "passwordIsTheSame": password.stringValue == "hunter2", "news": news.state == .on,
                                  "size": size.titleOfSelectedItem ?? "", "volume": volume.doubleValue, "notes": notes.string, "sent": sent, "drawn": drawn,
                                  "picked": picked, "opened": opened, "status": status.stringValue]
        try? JSONSerialization.data(withJSONObject: all, options: .sortedKeys).write(to: URL(fileURLWithPath: state), options: .atomic)
    }
}

let app = NSApplication.shared, pad = ToolPad()
app.delegate = pad
app.setActivationPolicy(.regular)
app.run()
