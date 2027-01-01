// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// A page in the web view of macOS, which is TensorAgent's on Apple devices, for browser.mjs (--browser webkit): it takes one JSON message a
// line, { id, run: code } or { id, picture: file }, and answers { id, value } or { id, error }. The page is silent and has no real
// microphone; its window is off the screen.
//   webkit URL WIDTH HEIGHT    (standard input's first line: a JSON list of scripts to run before the page's own)
import Cocoa
import WebKit

final class Driver: NSObject, WKScriptMessageHandler, WKNavigationDelegate, WKUIDelegate {
    var view: WKWebView!
    var window: NSWindow!

    func answer(_ message: [String: Any]) {
        guard let data = try? JSONSerialization.data(withJSONObject: message, options: [.fragmentsAllowed]) else { return }
        FileHandle.standardOutput.write(data + Data("\n".utf8))
    }

    func open(_ url: URL, _ size: NSSize, _ scripts: [String]) {
        let configuration = WKWebViewConfiguration()
        // As MAUI makes the app's.
        configuration.mediaTypesRequiringUserActionForPlayback = []
        configuration.websiteDataStore = .nonPersistent()
        configuration.userContentController.add(self, name: "log")
        let console = "for (const kind of ['log', 'info', 'warn', 'error', 'debug']) { const real = console[kind]; console[kind] = (...all) => { "
            + "webkit.messageHandlers.log.postMessage(kind + ': ' + all.map(v => v instanceof Error ? v.stack || String(v) : typeof v === 'object' ? JSON.stringify(v) : String(v)).join(' ')); real.apply(console, all); }; }"
            + "addEventListener('error', e => webkit.messageHandlers.log.postMessage('exception: ' + (e.error && e.error.stack || e.message)));"
            + "addEventListener('unhandledrejection', e => webkit.messageHandlers.log.postMessage('exception: ' + (e.reason && e.reason.stack || e.reason)));"
        for script in [console] + scripts {
            configuration.userContentController.addUserScript(WKUserScript(source: script, injectionTime: .atDocumentStart, forMainFrameOnly: true))
        }
        view = WKWebView(frame: NSRect(origin: .zero, size: size), configuration: configuration)
        view.navigationDelegate = self
        view.uiDelegate = self
        // Without these a page that nobody can see sleeps, and its sound would be heard.
        view.setValue(false, forKey: "windowOcclusionDetectionEnabled")
        typealias Mute = @convention(c) (AnyObject, Selector, UInt) -> Void
        let mute = NSSelectorFromString("_setPageMuted:")
        unsafeBitCast(view.method(for: mute), to: Mute.self)(view, mute, 1)
        window = NSWindow(contentRect: NSRect(x: -20000, y: -20000, width: size.width, height: size.height), styleMask: [.borderless], backing: .buffered, defer: false)
        window.contentView = view
        window.orderBack(nil)
        view.load(URLRequest(url: url))
    }

    func userContentController(_ controller: WKUserContentController, didReceive message: WKScriptMessage) { answer(["log": String(describing: message.body)]) }
    func webView(_ view: WKWebView, didFailProvisionalNavigation navigation: WKNavigation!, withError error: Error) { answer(["log": "exception: " + error.localizedDescription]) }
    func webViewWebContentProcessDidTerminate(_ view: WKWebView) { answer(["log": "exception: the page's process ended"]) }
    // The real microphone is the user's: a page here brings its own.
    func webView(_ view: WKWebView, requestMediaCapturePermissionFor origin: WKSecurityOrigin, initiatedByFrame frame: WKFrameInfo, type: WKMediaCaptureType,
                 decisionHandler: @escaping (WKPermissionDecision) -> Void) { decisionHandler(.deny) }

    func take(_ line: String) {
        guard let message = try? JSONSerialization.jsonObject(with: Data(line.utf8)) as? [String: Any], let id = message["id"] else { return }
        if let code = message["run"] as? String {
            view.callAsyncJavaScript(code, arguments: [:], in: nil, in: .page) { result in
                switch result {
                case .success(let value): self.answer(["id": id, "value": value is NSNull ? NSNull() : value])
                case .failure(let error): self.answer(["id": id, "error": (error as NSError).userInfo["WKJavaScriptExceptionMessage"] as? String ?? error.localizedDescription])
                }
            }
        } else if let file = message["picture"] as? String {
            view.takeSnapshot(with: nil) { image, error in
                guard let tiff = image?.tiffRepresentation, let png = NSBitmapImageRep(data: tiff)?.representation(using: .png, properties: [:]) else {
                    self.answer(["id": id, "error": error?.localizedDescription ?? "no picture"]); return
                }
                try? png.write(to: URL(fileURLWithPath: file))
                self.answer(["id": id, "value": file])
            }
        }
    }
}

let given = CommandLine.arguments, driver = Driver()
let scripts = (readLine().flatMap { try? JSONSerialization.jsonObject(with: Data($0.utf8)) as? [String] }) ?? []
let application = NSApplication.shared
application.setActivationPolicy(.prohibited)
driver.open(URL(string: given[1])!, NSSize(width: Double(given[2])!, height: Double(given[3])!), scripts)
Thread.detachNewThread {
    while let line = readLine() { DispatchQueue.main.async { driver.take(line) } }
    exit(0)
}
application.run()
