#!/bin/sh
# Exercise the CoreAudio event timer with synthetic WASAPI playback under Wine.
set -eu
root=$(CDPATH='' cd -- "$(dirname -- "$0")/../../.." && pwd)
wine=${WINE:-"$root/target/wine-cx/bin/wine"}
if [ ! -x "$wine" ] && [ -z "${WINE:-}" ]; then
    wine="$HOME/Library/Caches/macbox-gdk/target/wine-cx/bin/wine"
fi
[ -x "$wine" ] || { echo "Set WINE to the CrossOver wine executable." >&2; exit 1; }
wineserver="$(dirname -- "$wine")/wineserver"
[ -x "$wineserver" ] || { echo "Cannot find wineserver next to wine." >&2; exit 1; }
cc=${MINGW_CC:-x86_64-w64-mingw32-gcc}
tmp=$(mktemp -d "${TMPDIR:-/tmp}/macbox-coreaudio.XXXXXX")
export WINEPREFIX="$tmp/prefix"
export WINESERVER="$wineserver"
cleanup() {
    if [ -d "$WINEPREFIX" ]; then
        "$wineserver" -w
    fi
    rm -rf "$tmp"
}
trap cleanup EXIT

"$cc" -std=gnu11 -Wall -Wextra -Werror -O2 -x c - -lole32 -luuid -o "$tmp/probe.exe" <<'PROBE'
// Synthetic WASAPI regression probe. It queues silent PCM to the default device.
#define COBJMACROS
#define WIN32_LEAN_AND_MEAN
#define _WIN32_WINNT 0x0a00
#include <windows.h>
#include <initguid.h>
#include <mmdeviceapi.h>
#include <audioclient.h>
#include <tlhelp32.h>
#include <stdio.h>
#include <string.h>
#include <wchar.h>

#define STREAM_COUNT 6
#define WAIT_MS 5000
#define BUFFER_DURATION_100NS 1000000

struct stream {
    IAudioClient *client;
    IAudioRenderClient *render;
    HANDLE event;
    UINT32 capacity;
    BOOL started;
};

typedef HRESULT (WINAPI *thread_description_fn)(HANDLE, PWSTR *);

static BOOL checked(const char *operation, HRESULT result)
{
    if (FAILED(result)) {
        fprintf(stderr, "%s failed: HRESULT 0x%08lx\n", operation, (unsigned long)result);
        return FALSE;
    }
    return TRUE;
}

static BOOL open_stream(IMMDevice *device, struct stream *stream, BOOL event_driven)
{
    WAVEFORMATEX *format = NULL;
    DWORD flags = event_driven ? AUDCLNT_STREAMFLAGS_EVENTCALLBACK : 0;
    if (!checked("IMMDevice::Activate", IMMDevice_Activate(device, &IID_IAudioClient,
                   CLSCTX_INPROC_SERVER, NULL, (void **)&stream->client)) ||
        !checked("IAudioClient::GetMixFormat", IAudioClient_GetMixFormat(stream->client, &format))) {
        return FALSE;
    }

    HRESULT result = IAudioClient_Initialize(stream->client, AUDCLNT_SHAREMODE_SHARED, flags,
                                             BUFFER_DURATION_100NS, 0, format, NULL);
    CoTaskMemFree(format);
    if (!checked("IAudioClient::Initialize", result)) return FALSE;

    if (event_driven) {
        stream->event = CreateEventW(NULL, FALSE, FALSE, NULL);
        if (!stream->event) {
            fprintf(stderr, "CreateEventW failed: %lu\n", GetLastError());
            return FALSE;
        }
        if (!checked("IAudioClient::SetEventHandle",
                     IAudioClient_SetEventHandle(stream->client, stream->event))) {
            return FALSE;
        }
    }

    return checked("IAudioClient::GetBufferSize",
                   IAudioClient_GetBufferSize(stream->client, &stream->capacity)) &&
           checked("IAudioClient::GetService",
                   IAudioClient_GetService(stream->client, &IID_IAudioRenderClient,
                                           (void **)&stream->render));
}

static BOOL prime_stream(struct stream *stream)
{
    BYTE *samples = NULL;
    UINT32 padding = 0;

    if (!checked("IAudioRenderClient::GetBuffer",
                 IAudioRenderClient_GetBuffer(stream->render, stream->capacity, &samples)) ||
        !checked("IAudioRenderClient::ReleaseBuffer",
                 IAudioRenderClient_ReleaseBuffer(stream->render, stream->capacity,
                                                  AUDCLNT_BUFFERFLAGS_SILENT)) ||
        !checked("IAudioClient::GetCurrentPadding",
                 IAudioClient_GetCurrentPadding(stream->client, &padding))) {
        return FALSE;
    }

    if (padding != stream->capacity || padding == 0) {
        fprintf(stderr, "Primed padding %u differs from capacity %u\n", padding, stream->capacity);
        return FALSE;
    }
    return TRUE;
}

static BOOL start_stream(struct stream *stream)
{
    if (!checked("IAudioClient::Start", IAudioClient_Start(stream->client))) return FALSE;
    stream->started = TRUE;
    return TRUE;
}

static BOOL stop_stream(struct stream *stream)
{
    if (!checked("IAudioClient::Stop", IAudioClient_Stop(stream->client))) return FALSE;
    stream->started = FALSE;
    return TRUE;
}

static void close_stream(struct stream *stream)
{
    if (stream->started) IAudioClient_Stop(stream->client);
    if (stream->render) IAudioRenderClient_Release(stream->render);
    if (stream->client) IAudioClient_Release(stream->client);
    if (stream->event) CloseHandle(stream->event);
}

static BOOL wait_for_empty(struct stream *stream)
{
    ULONGLONG deadline = GetTickCount64() + WAIT_MS;
    UINT32 padding = stream->capacity;

    do {
        if (!checked("IAudioClient::GetCurrentPadding",
                     IAudioClient_GetCurrentPadding(stream->client, &padding))) {
            return FALSE;
        }
        if (!padding) return TRUE;
        Sleep(5);
    } while (GetTickCount64() < deadline);

    fprintf(stderr, "Playback failed to drain (%u/%u frames buffered)\n", padding, stream->capacity);
    return FALSE;
}

static BOOL wait_for_event(HANDLE event)
{
    DWORD result = WaitForSingleObject(event, WAIT_MS);
    if (result == WAIT_OBJECT_0) return TRUE;
    fprintf(stderr, "Audio event wait returned 0x%08lx\n", (unsigned long)result);
    return FALSE;
}

static int count_audio_timers(thread_description_fn describe)
{
    HANDLE snapshot = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
    if (snapshot == INVALID_HANDLE_VALUE) return -1;
    THREADENTRY32 entry = {.dwSize = sizeof(entry)};
    if (!Thread32First(snapshot, &entry)) {
        CloseHandle(snapshot);
        return -1;
    }
    DWORD pid = GetCurrentProcessId();
    int count = 0;
    do {
        if (entry.th32OwnerProcessID != pid) continue;
        HANDLE thread = OpenThread(THREAD_QUERY_LIMITED_INFORMATION, FALSE, entry.th32ThreadID);
        if (!thread) continue;
        PWSTR name = NULL;
        if (SUCCEEDED(describe(thread, &name)) && name) {
            if (wcscmp(name, L"audio_client_timer") == 0) ++count;
            LocalFree(name);
        }
        CloseHandle(thread);
    } while (Thread32Next(snapshot, &entry));
    CloseHandle(snapshot);
    return count;
}

static BOOL expect_timers(thread_description_fn describe, const char *stage, int expected)
{
    int actual;
    ULONGLONG deadline = GetTickCount64() + WAIT_MS;
    do {
        actual = count_audio_timers(describe);
        if (actual == expected) break;
        Sleep(20);
    } while (actual >= 0 && GetTickCount64() < deadline);

    printf("%s: %d audio_client_timer threads (expected %d)\n", stage, actual, expected);
    if (actual != expected) return FALSE;
    // Give newly created Wine threads time to enter their Unix loop and get named.
    Sleep(150);
    actual = count_audio_timers(describe);
    if (actual != expected) {
        fprintf(stderr, "%s: timer count changed to %d\n", stage, actual);
        return FALSE;
    }
    return TRUE;
}

int main(int argc, char **argv)
{
    BOOL baseline = argc == 2 && strcmp(argv[1], "--expect-unpatched") == 0;
    if (argc > 2 || (argc == 2 && !baseline)) {
        fprintf(stderr, "usage: wasapi_timer_probe.exe [--expect-unpatched]\n");
        return 2;
    }
    thread_description_fn describe = GetThreadDescription;

    IMMDeviceEnumerator *enumerator = NULL;
    IMMDevice *device = NULL;
    struct stream streams[STREAM_COUNT] = {0};
    struct stream event_stream = {0};
    int status = 1;
    int polling_timers = baseline ? STREAM_COUNT : 0;

    if (!checked("CoInitializeEx", CoInitializeEx(NULL, COINIT_MULTITHREADED))) return status;
    if (!checked("CoCreateInstance(MMDeviceEnumerator)",
                 CoCreateInstance(&CLSID_MMDeviceEnumerator, NULL, CLSCTX_INPROC_SERVER,
                                  &IID_IMMDeviceEnumerator, (void **)&enumerator)) ||
        !checked("IMMDeviceEnumerator::GetDefaultAudioEndpoint",
                 IMMDeviceEnumerator_GetDefaultAudioEndpoint(enumerator, eRender, eMultimedia,
                                                             &device)) ||
        !expect_timers(describe, "Before opening playback", 0)) {
        goto cleanup;
    }

    for (int i = 0; i < STREAM_COUNT; ++i) {
        if (!open_stream(device, &streams[i], FALSE) || !prime_stream(&streams[i]) ||
            !start_stream(&streams[i])) goto cleanup;
    }
    if (!expect_timers(describe, "After starting six polling streams", polling_timers)) goto cleanup;
    for (int i = 0; i < STREAM_COUNT; ++i) {
        if (!wait_for_empty(&streams[i])) goto cleanup;
    }
    puts("All six polling buffers drained");

    if (!open_stream(device, &event_stream, TRUE) || !prime_stream(&event_stream) ||
        !start_stream(&event_stream) || !wait_for_event(event_stream.event) ||
        !wait_for_empty(&event_stream) ||
        !expect_timers(describe, "After event-driven start", polling_timers + 1)) goto cleanup;
    puts("Event-driven buffer drained and event signaled");

    if (!stop_stream(&event_stream) ||
        !checked("IAudioClient::Reset", IAudioClient_Reset(event_stream.client)) ||
        !prime_stream(&event_stream) || !start_stream(&event_stream) ||
        !ResetEvent(event_stream.event) || !wait_for_event(event_stream.event) ||
        !wait_for_empty(&event_stream) ||
        !expect_timers(describe, "After event-driven restart", polling_timers + 1)) goto cleanup;
    puts("Restarted event-driven buffer drained and event signaled");

    status = 0;

cleanup:
    close_stream(&event_stream);
    for (int i = 0; i < STREAM_COUNT; ++i) close_stream(&streams[i]);
    if (device) IMMDevice_Release(device);
    if (enumerator) IMMDeviceEnumerator_Release(enumerator);
    CoUninitialize();
    if (!status && !expect_timers(describe, "After releasing all clients", 0)) status = 1;
    if (!status) puts("PASS: WASAPI timer and playback regression probe");
    return status;
}
PROBE

# An isolated prefix leaves the installed runtime and user prefixes alone.
WINEDEBUG=-all WINEMSYNC=1 \
    WINEDLLOVERRIDES='mscoree,mshtml=;winedbg.exe=d;winemenubuilder.exe=d' \
    "$wine" "$tmp/probe.exe" "$@"
