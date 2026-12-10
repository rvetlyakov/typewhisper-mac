#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "$0")" && pwd)"
swift build --package-path "$root" --product VoiceInputMethod
bin_dir="$(swift build --package-path "$root" --show-bin-path)"
bundle="$root/build/TypeWhisper Voice Probe.app"
mkdir -p "$bundle/Contents/MacOS"
install -m 755 "$bin_dir/VoiceInputMethod" "$bundle/Contents/MacOS/VoiceInputMethod"
install -m 644 "$root/Info.plist" "$bundle/Contents/Info.plist"
plutil -lint "$bundle/Contents/Info.plist"
if [[ -n "${VOICE_PROBE_SIGNING_IDENTITY:-}" ]]; then
    codesign --force --options runtime --timestamp --sign "$VOICE_PROBE_SIGNING_IDENTITY" "$bundle"
else
    codesign --force --sign - "$bundle"
fi
codesign --verify --strict "$bundle"
"$bundle/Contents/MacOS/VoiceInputMethod" --check-bundle
printf '%s\n' "$bundle"
