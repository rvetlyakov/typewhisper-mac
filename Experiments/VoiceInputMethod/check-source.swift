import Carbon
import Foundation

func inputSourceID(_ source: TISInputSource) -> String? {
    guard let pointer = TISGetInputSourceProperty(source, kTISPropertyInputSourceID) else { return nil }
    return Unmanaged<CFString>.fromOpaque(pointer).takeUnretainedValue() as String
}

func flag(_ source: TISInputSource, _ key: CFString) -> Bool? {
    guard let pointer = TISGetInputSourceProperty(source, key) else { return nil }
    return CFBooleanGetValue(Unmanaged<CFBoolean>.fromOpaque(pointer).takeUnretainedValue())
}

func report(bundleID: String) {
    guard let list = TISCreateInputSourceList(nil, true)?.takeRetainedValue() as? [TISInputSource] else {
        print("Input source inventory unavailable")
        return
    }
    for id in ["com.apple.keylayout.ABC", bundleID, bundleID + ".en"] {
        guard let source = list.first(where: { inputSourceID($0) == id }) else {
            print("\(id): absent")
            continue
        }
        let enabled = flag(source, kTISPropertyInputSourceIsEnabled)
        let selectable = flag(source, kTISPropertyInputSourceIsSelectCapable)
        print("\(id): present; enabled=\(enabled.map(String.init) ?? "unknown"); selectable=\(selectable.map(String.init) ?? "unknown")")
    }
}

let arguments = Array(CommandLine.arguments.dropFirst())
guard arguments.count == 1 || (arguments.count == 2 && arguments[1] == "--register") else {
    print("Usage: swift check-source.swift /path/to/TypeWhisper Voice Probe.app [--register]")
    exit(2)
}
let url = URL(fileURLWithPath: arguments[0], isDirectory: true)
guard let bundleID = Bundle(url: url)?.bundleIdentifier,
      bundleID.hasPrefix("com.typewhisper.mac.dev.inputmethod.") else {
    print("Not a TypeWhisper development input source")
    exit(2)
}

report(bundleID: bundleID)
if arguments.count == 2 {
    let ownInputMethods = FileManager.default.homeDirectoryForCurrentUser
        .appendingPathComponent("Library/Input Methods", isDirectory: true)
    guard url.deletingLastPathComponent().resolvingSymlinksInPath().path
            == ownInputMethods.resolvingSymlinksInPath().path else {
        print("Register only the installed user-scoped probe in ~/Library/Input Methods")
        exit(2)
    }
    let status = TISRegisterInputSource(url as CFURL)
    print("Registration status: \(status)")
    report(bundleID: bundleID)
    if status != noErr { exit(1) }
}
