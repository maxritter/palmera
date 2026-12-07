# Streaming to a 4K TV with Sunshine & Moonlight

Play on your couch with your Apple Silicon Mac doing the rendering and a Bluetooth controller paired directly to your TV. **Sunshine** streams hardware-encoded HEVC video from macOS over your local network, and **Moonlight** receives it on the TV with low latency.

## 1. Install Sunshine on your Mac

1. Install [Sunshine](https://github.com/LizardByte/Sunshine/releases) (`Sunshine.app`) on your Apple Silicon Mac and open it.
2. Grant **Screen Recording** and **Accessibility** permissions when prompted (needed for ScreenCaptureKit video capture and virtual controller input).
3. Open `https://localhost:47990` to finish first-time setup. Sunshine automatically selects Apple Silicon **VideoToolbox** (`hevc_vt` / `h264_vt`, low-latency rate control).

## 2. Install Moonlight on your TV and pair your controller

| TV / Device | Moonlight client |
| --- | --- |
| **Samsung Smart TV (Tizen)** | [`brightcraft/moonlight-tizen`](https://github.com/brightcraft/moonlight-tizen) (sideload via Tizen Studio or Docker) |
| **Apple TV (tvOS)** | Moonlight on the tvOS App Store |
| **Android TV / Google TV / Shield** | Moonlight on Google Play |
| **LG Smart TV (webOS)** | [`mariotaku/moonlight-tv`](https://github.com/mariotaku/moonlight-tv) via Homebrew Channel |
| **iPad · iPhone · Laptop · Steam Deck** | [Moonlight official clients](https://moonlight-stream.org) |

1. Pair your Bluetooth gamepad (Xbox Series, DualSense, DualShock 4, or Switch Pro) directly to the TV in the TV's Bluetooth settings.
2. Open Moonlight on the TV, select your Mac, and enter the 4-digit PIN in Sunshine's Web UI (`https://localhost:47990/pin`).
3. In Moonlight's settings, pick **4K (3840×2160) @ 60 FPS**, **HEVC**, and **60–100 Mbps** bitrate (wired Ethernet or 5/6 GHz Wi-Fi recommended).

## 3. Add a Palmera entry to Sunshine

Use the bundled [`tools/macos/sunshine-launch.sh`](../tools/macos/sunshine-launch.sh) wrapper. It applies TV-optimized defaults:

- **`PALMERA_METAL_RETINA=backing` + `PALMERA_METAL_PRESENT_UPSCALE=1`:** runs MetalFX Frame Generation at fast world resolution (e.g. 1080p) and edge-directed upscales every displayed frame to crisp **4K (3840×2160)** via `MTLFXSpatialScaler` with subtle `0.35` RCAS sharpening.
- **`PALMERA_BVH_BUILDER=0` + `PALMERA_METALFX_FG=1` + `PALMERA_METAL_VSYNC=1`:** skips heavy software BVH ray tracing by default (`PALMERA_BVH_BUILDER=1` re-enables it) and paces interpolated frames cleanly to a 60 Hz TV without thermal throttling.
- **`PALMERA_ONE_PAD=1` + `PALMERA_AUDIO_FOLLOW_DEFAULT=1`:** merges Moonlight's virtual Xbox controller cleanly and follows Sunshine's system audio capture automatically.
- **Clean Quit Game teardown:** forwards `SIGTERM` cleanly so closing the app from Moonlight exits the title and restores your display.

Add an entry to `~/.config/sunshine/apps.json` (replace `/path/to/palmera` and `/path/to/your/title.exe`):

```json
{
  "name": "My GDK Title",
  "cmd": "/path/to/palmera/tools/macos/sunshine-launch.sh launch /path/to/your/title.exe --console series-s",
  "auto-detach": false,
  "wait-all": false
}
```

Restart Sunshine (`Quit` from menu bar, then reopen `Sunshine.app`) for `apps.json` changes to appear in Moonlight.

## 4. Optional: Automatic 16:9 4K60 virtual display (MacBook & ultrawide hosts)

If your Mac has an ultrawide monitor (21:9) or a 16:10 MacBook screen, streaming directly leaves black bars on a 16:9 TV. [BetterDisplay](https://github.com/waydabber/BetterDisplay) fixes this automatically:

1. In BetterDisplay, create a **16:9 Virtual Screen** (for example named `TV 4K`) with HiDPI enabled.
2. Find your physical display UUID with:
   ```bash
   /Applications/BetterDisplay.app/Contents/MacOS/BetterDisplay get -identifiers
   ```
3. Wire `prep-cmd` in `~/.config/sunshine/apps.json` using `PALMERA_TV_VIRTUAL_DISPLAY` and `PALMERA_TV_TARGET_UUID`:

```json
{
  "name": "My GDK Title",
  "prep-cmd": [
    {
      "do": "PALMERA_TV_VIRTUAL_DISPLAY='TV 4K' PALMERA_TV_TARGET_UUID='YOUR-DISPLAY-UUID' /path/to/palmera/tools/macos/sunshine-launch.sh prepare",
      "undo": "PALMERA_TV_VIRTUAL_DISPLAY='TV 4K' PALMERA_TV_TARGET_UUID='YOUR-DISPLAY-UUID' /path/to/palmera/tools/macos/sunshine-launch.sh restore"
    }
  ],
  "cmd": "PALMERA_TV_VIRTUAL_DISPLAY='TV 4K' PALMERA_TV_TARGET_UUID='YOUR-DISPLAY-UUID' /path/to/palmera/tools/macos/sunshine-launch.sh launch /path/to/your/title.exe --console series-s",
  "auto-detach": false,
  "wait-all": false
}
```

When you start a stream from Moonlight, Palmera switches your Mac to a crisp **16:9 4K60** mirrored display; when you disconnect or quit, it restores your desktop display automatically.
