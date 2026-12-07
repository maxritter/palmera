#!/bin/sh
# Run a synthetic x86-64 Windows ABI regression against CrossOver Wine.
set -eu
cd "$(dirname "$0")/../../.."
wine=${WINE:-$PWD/target/wine-cx/bin/wine}
[ -x "$wine" ] || { echo "Set WINE to a Wine executable." >&2; exit 1; }
server="$(dirname "$wine")/wineserver"
tmp=$(mktemp -d "${TMPDIR:-/tmp}/palmera-query-directory.XXXXXX")
export WINEPREFIX="$tmp/prefix"
export WINEDLLOVERRIDES='mscoree,mshtml=;winedbg.exe=d'
export WINEDEBUG="${WINEDEBUG:--all}"
trap '[ ! -d "$WINEPREFIX" ] || "$server" -w; rm -rf "$tmp"' EXIT

tools/macos/gnullvm-cc.sh -O2 -Wall -Wextra -x c - -lntdll -o "$tmp/query-directory.exe" <<'C'
#include <stdio.h>
#define WIN32_NO_STATUS
#include <windows.h>
#undef WIN32_NO_STATUS
#include <ntstatus.h>
#include <winternl.h>

#define DIRECTORY_QUERY 0x0001
#define DIRECTORY_CREATE_OBJECT 0x0004

typedef struct
{
    UNICODE_STRING name;
    UNICODE_STRING type;
} DIRECTORY_ENTRY;

NTSYSAPI NTSTATUS NTAPI NtCreateDirectoryObject(HANDLE *, ACCESS_MASK, OBJECT_ATTRIBUTES *);
NTSYSAPI NTSTATUS NTAPI NtCreateEvent(HANDLE *, ACCESS_MASK, OBJECT_ATTRIBUTES *, ULONG, BOOLEAN);
NTSYSAPI NTSTATUS NTAPI NtQueryDirectoryObject(HANDLE, DIRECTORY_ENTRY *, ULONG, BOOLEAN,
                                              BOOLEAN, ULONG *, ULONG *);
NTSTATUS NTAPI query_with_padding(HANDLE, DIRECTORY_ENTRY *, ULONG, BOOLEAN, BOOLEAN, ULONG *, ULONG *);

/* Preserve the BOOLEAN in the fifth argument's low byte. Set one padding
 * byte in the same Windows x64 stack slot before entering the real syscall. */
__asm__(".text\n"
        "query_with_padding:\n"
        "movb $1, 41(%rsp)\n"
        "jmp NtQueryDirectoryObject\n");

static void check(BOOL condition, const char *step, NTSTATUS status, ULONG context)
{
    if (condition) return;
    fprintf(stderr, "%s: status=%08lx, context=%lu\n", step, (unsigned long)status,
            (unsigned long)context);
    ExitProcess(1);
}

int main(void)
{
    OBJECT_ATTRIBUTES attributes;
    HANDLE directory, events[2];
    const WCHAR *names[] = {L"alpha", L"beta"};
    union
    {
        DIRECTORY_ENTRY entry;
        BYTE bytes[512];
    } result;
    unsigned int first;
    ULONG context = 0;
    NTSTATUS status;

    InitializeObjectAttributes(&attributes, NULL, 0, NULL, NULL);
    status = NtCreateDirectoryObject(&directory, DIRECTORY_QUERY | DIRECTORY_CREATE_OBJECT, &attributes);
    check(status == 0, "create directory", status, context);

    for (unsigned int i = 0; i < ARRAYSIZE(events); i++)
    {
        UNICODE_STRING name;
        RtlInitUnicodeString(&name, names[i]);
        InitializeObjectAttributes(&attributes, &name, 0, directory, NULL);
        status = NtCreateEvent(&events[i], EVENT_ALL_ACCESS, &attributes, 0, FALSE);
        check(status == 0, "create directory entry", status, context);
    }

    status = NtQueryDirectoryObject(directory, &result.entry, sizeof(result), TRUE, TRUE, &context, NULL);
    check(status == 0 && context == 1, "read first entry", status, context);
    first = wcscmp(names[0], result.entry.name.Buffer) != 0;
    check(wcscmp(names[first], result.entry.name.Buffer) == 0, "check first entry name", status, context);

    status = query_with_padding(directory, &result.entry, sizeof(result), TRUE, FALSE, &context, NULL);
    check(status == 0 && context == 2, "continue after first entry", status, context);
    check(wcscmp(names[1 - first], result.entry.name.Buffer) == 0, "read second entry", status, context);

    status = query_with_padding(directory, &result.entry, sizeof(result), TRUE, FALSE, &context, NULL);
    check(status == STATUS_NO_MORE_ENTRIES, "reach end of directory", status, context);

    status = query_with_padding(directory, &result.entry, sizeof(result), TRUE, TRUE, &context, NULL);
    check(status == 0 && context == 1, "restart enumeration", status, context);
    check(wcscmp(names[first], result.entry.name.Buffer) == 0, "read first entry after restart", status, context);

    for (unsigned int i = 0; i < ARRAYSIZE(events); i++) CloseHandle(events[i]);
    CloseHandle(directory);
    puts("directory enumeration passed");
    return 0;
}
C

"$wine" "$tmp/query-directory.exe"
