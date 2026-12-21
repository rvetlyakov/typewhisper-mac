# Microphone key: Toggle and Siri (experiment, Direct edition)

In **Settings → Hotkeys**, choose **Toggle** for the microphone key, then turn on
**Hold for Siri (experimental)**. The switch is off by default. It changes no macOS
preferences. Hybrid, Push-to-Talk, other shortcuts, and the App Store edition are
unchanged.

- Tap and release the microphone key to start or stop TypeWhisper. Starting on
  release is intentional: until then the app cannot distinguish a tap from a hold.
- Hold for at least 500 ms when idle to request Siri. This is **TypeWhisper's**
  threshold. Apple documents [holding the microphone key or clicking the Siri
  menu icon](https://support.apple.com/guide/mac-help/turn-on-and-activate-siri-mchlb66b4ad6/mac),
  but does not publish an exact keyboard hold time.
- Siri must already be on and its menu-bar icon available. The app asks the actual
  system menu item to perform its [public Accessibility press action](https://developer.apple.com/documentation/applicationservices/1462091-axuielementperformaction).
  It does not replay keys, type a shortcut, change the user's input mode, or send
  any audio to Siri itself. Siri's interface and voice/text mode are up to macOS.
- No trusted menu item, no action. A hold never falls back to starting or stopping
  dictation. While TypeWhisper is recording, a short release can still stop ordinary
  dictation; holding the key does not open Siri or interrupt the recording.

## Physical-key acceptance check

Use only the experimental build, with no second app handling the microphone key.
Grant Accessibility access only if you intend to use this feature.

1. With the experiment **off**, verify that Toggle starts immediately on key-down.
2. With the experiment **on**, tap twice. Check for start/stop on release and no
   Apple Dictation overlay. Hold while recording: no Siri, no stop; tap to stop.
3. When idle, press and hold, without saying anything first. Confirm Siri appears
   **before releasing**, TypeWhisper stays idle, and release does not toggle either
   app. If desired, ask Siri a harmless question to distinguish voice input from
   **Type to Siri**.
4. Verify Fn + the microphone key sends ordinary F5 on a default function-row layout.
   Switch to Hybrid and Push-to-Talk to confirm their normal behavior.
5. Where Siri or its menu icon is unavailable, verify that a short press still works
   and a hold never starts TypeWhisper. No settings have to be changed automatically.
