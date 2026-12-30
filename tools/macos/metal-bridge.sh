#!/bin/sh
# Builds the bridge to Metal for PALMERA_GPU=metal (crates/gdk-gpu/src/metal):
#   tools/macos/metal-bridge.sh OUTPUT_DIR WINDOWS_CC
# It writes OUTPUT_DIR/x86_64-unix/palmera_metal.so, an x86_64 macOS library
# that calls Metal, and OUTPUT_DIR/x86_64-windows/palmera_metal.dll, a PE stub
# marked as a Wine builtin DLL. Wine loads the stub with the library as its
# unix side when OUTPUT_DIR is on WINEDLLPATH. Palmera loads the stub by its
# full path (PALMERA_METAL_DLL) or from beside gdk-run.exe; Wine then loads
# the WINEDLLPATH copy and binds the library to it.
#
# WINDOWS_CC is the llvm-mingw clang for x86_64-w64-mingw32. The sources are
# kept here because the repository's asset policy allows shell scripts but
# not C or Objective-C files. The library is x86_64 because gdk-run.exe runs
# under Rosetta: one process, one architecture. macOS 15 is the floor: the
# backend keeps all its memory resident through one MTLResidencySet.
set -e
out="$1"
cc="$2"
[ -n "$out" ] && [ -n "$cc" ] || { echo "usage: $0 OUTPUT_DIR WINDOWS_CC" >&2; exit 2; }
mkdir -p "$out/x86_64-unix" "$out/x86_64-windows"
so="$out/x86_64-unix/palmera_metal.so"
dll="$out/x86_64-windows/palmera_metal.dll"
so_tmp="$so.tmp.$$"
dll_tmp="$dll.tmp.$$"
trap 'rm -f "$so_tmp" "$dll_tmp"' EXIT

/usr/bin/clang -arch x86_64 -mmacosx-version-min=15.0 -O2 -g -fobjc-arc -fvisibility=hidden \
    -Wall -Wno-unused-function -dynamiclib -install_name @rpath/palmera_metal.so -o "$so_tmp" \
    -x objective-c - -framework Metal -framework MetalFX -framework QuartzCore -framework Foundation -framework AppKit -framework GameController -framework CoreGraphics <<'OBJC'
// The unix side of Palmera's Metal backend. Wine calls these entries from
// gdk-run.exe through ntdll's __wine_unix_call with one argument pointer, on
// the calling thread's unix stack (1 MiB). Every argument struct holds only
// 64-bit words and byte arrays, so Win64 and SysV lay it out alike; the Rust
// side (crates/gdk-gpu/src/metal/bridge.rs) declares the same structs.
//
// Objects are handed to the PE side as handles: a retained pointer as a
// 64-bit word, released by the release entry. Both halves share one address
// space, so the PE side's memory (command streams, argument bytes, uploads)
// is read here in place.
#import <Metal/Metal.h>
#import <MetalFX/MetalFX.h>
#if __has_include(<MetalFX/MTLFXFrameInterpolator.h>)
#define PALMERA_HAVE_MFX_FG 1
#else
#define PALMERA_HAVE_MFX_FG 0
#endif
#import <QuartzCore/QuartzCore.h>
#import <QuartzCore/CAMetalLayer.h>
#import <AppKit/AppKit.h>
#import <GameController/GameController.h>
#include <CommonCrypto/CommonDigest.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <malloc/malloc.h>
#include <math.h>
#include <objc/message.h>
#include <objc/runtime.h>
#include <stdlib.h>
#include <mach/mach.h>
#include <mach/mach_time.h>
#include <mach/mach_vm.h>
#include <mach/thread_policy.h>
#include <os/lock.h>
#include <pthread.h>
#include <pthread/qos.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <unistd.h>

typedef uint32_t NTSTATUS;
typedef uint64_t u64;

// Raised whenever an entry, an argument struct or a stream command changes.
#define ABI 22

static id<MTLDevice> device;
static id<MTLCommandQueue> queue;
static id<MTLSharedEvent> event;
// Every resource is untracked, so Metal orders nothing by itself: `fence`
// orders compute/blit/present transitions, `fg_fence` decouples MetalFX Frame
// Interpolation + present passes so Frame N+1 overlaps ANE interpolation once
// `fg_blit` copies `src -> cur_c`, and `rfences[]` tracks up to 32 concurrent
// barrier-free disjoint-target render passes (e.g. shadow slices) so
// independent render passes overlap across GPU cores and dependent passes
// pipeline vertex/mesh tiling against prior fragment stages on Apple Silicon TBDR.
enum { RFENCE_POOL = 32, RGROUP_ATT_CAP = 64 };
static id<MTLFence> fence;
static id<MTLFence> fg_fence;
static int fg_fence_pending;
static id<MTLFence> rfences[RFENCE_POOL];
static int rfence_count;
static int render_barrier_pending;
static int render_frag_barrier_pending;
struct rgroup_att { uintptr_t tex; u64 level_slice; };
static struct rgroup_att rgroup_atts[RGROUP_ATT_CAP];
static int rgroup_att_n;

static inline void wait_rfences_compute(id<MTLComputeCommandEncoder> enc)
{
    for (int i = 0; i < rfence_count; i++) [enc waitForFence:rfences[i]];
}
static inline void wait_rfences_blit(id<MTLBlitCommandEncoder> enc)
{
    for (int i = 0; i < rfence_count; i++) [enc waitForFence:rfences[i]];
}
static inline void wait_rfences_render(id<MTLRenderCommandEncoder> enc, MTLRenderStages stages)
{
    for (int i = 0; i < rfence_count; i++) [enc waitForFence:rfences[i] beforeStages:stages];
}
static inline void clear_rfences(void)
{
    rfence_count = 0;
    rgroup_att_n = 0;
    render_barrier_pending = 0;
    render_frag_barrier_pending = 0;
}
static inline struct rgroup_att canonical_att_key(id<MTLTexture> t, u64 level, u64 slice, int layered)
{
    id<MTLTexture> base = t.parentTexture ?: t;
    u64 ls = layered ? ~0ull : (((level + (t.parentTexture ? t.parentRelativeLevel : 0)) & 0xffffull)
                                | (((slice + (t.parentTexture ? t.parentRelativeSlice : 0)) & 0xffffull) << 16));
    return (struct rgroup_att){ .tex = (uintptr_t)(__bridge void *)base, .level_slice = ls };
}
static inline int rgroup_att_overlaps(const struct rgroup_att *a, const struct rgroup_att *b)
{
    if (a->tex != b->tex) return 0;
    return (a->level_slice == ~0ull || b->level_slice == ~0ull || a->level_slice == b->level_slice);
}
static id<MTLResidencySet> residency;
static id<MTLResidencySet> residency_wraps;
static id<MTLResidencySet> residency_recent;
static id<MTLResidencySet> residency_fg;
static os_unfair_lock residency_lock = OS_UNFAIR_LOCK_INIT;
static int residency_added;
static u64 residency_removed;
static u64 residency_removed_bytes;
static int residency_wraps_added;
static u64 residency_wraps_removed;
static u64 residency_wraps_removed_bytes;
static int residency_recent_added;
static u64 residency_recent_removed;
static u64 residency_recent_removed_bytes;
static int residency_fg_added;
static _Atomic int residency_fg_dirty;
static _Atomic int residency_any_added;
static _Atomic u64 heap_releases;
static u64 heap_releases_pruned;
static NSString *const WRAP_LABEL = @"wrap";
static _Atomic u64 res_wrap_cnt, res_wrap_bytes;
static _Atomic u64 res_th_cnt, res_th_bytes;
static _Atomic u64 res_rh_cnt, res_rh_bytes;
static _Atomic u64 res_bh_cnt, res_bh_bytes;
static _Atomic u64 res_stex_cnt, res_stex_bytes;
static _Atomic u64 res_sbuf_cnt, res_sbuf_bytes;
static u64 now_ns(void);
static int mem_tier(void);
static int low_ram_mode(void);
static int mem_pressure_level(void);
static void prune_empty_tex_heaps(void);
// Metal IR (converted MTLLibrary + reflection) and sharded MTLBinaryArchive cache.
// Read archives are partitioned by pipeline kind (render, compute, mesh, geom)
// so lookups only probe matching shards. File-backed page-cache pages of every
// opened/written shard are evicted immediately via F_NOCACHE + MADV_DONTNEED +
// MS_INVALIDATE so multi-GiB archives do not displace live title RAM, and idle
// archive objects are unloaded on `archive_save_queue` and reloaded in parallel
// on demand if a later pipeline compiles.
static NSString *ir_cache_dir;
static NSString *archive_root;
static NSMutableDictionary<NSString *, NSArray *> *ir_cache;
static os_unfair_lock ir_cache_lock = OS_UNFAIR_LOCK_INIT;
static _Atomic u64 ir_cache_last_use_ns;
// Separate binary archive streams for vertex render (0), compute (1),
// mesh+fragment (2), and object+mesh+fragment geometry emulation (3) so Apple's
// gpuarchiver never mixes mismatched pipeline stage layouts in one shard.
enum { ARCHIVE_KIND_RENDER = 0, ARCHIVE_KIND_COMPUTE = 1, ARCHIVE_KIND_MESH = 2, ARCHIVE_KIND_GEOM = 3, ARCHIVE_KINDS = 4 };
static os_unfair_lock read_archives_lock = OS_UNFAIR_LOCK_INIT;
static pthread_mutex_t read_archive_reload_lock[ARCHIVE_KINDS] = {
    PTHREAD_MUTEX_INITIALIZER, PTHREAD_MUTEX_INITIALIZER,
    PTHREAD_MUTEX_INITIALIZER, PTHREAD_MUTEX_INITIALIZER
};
static NSArray<id<MTLBinaryArchive>> *read_archives_by_kind[ARCHIVE_KINDS];
static NSArray<NSString *> *read_archive_paths[ARCHIVE_KINDS];
static int read_archives_have_any[ARCHIVE_KINDS];
static _Atomic u64 archive_last_use_ns[ARCHIVE_KINDS];
static _Atomic u64 archive_last_evict_ns[ARCHIVE_KINDS];
static _Atomic u64 archive_write_last_ns[ARCHIVE_KINDS];
static _Atomic u64 archive_unloads, archive_reloads;
static _Atomic int archive_trim_in_flight;
static NSString *write_archive_path[ARCHIVE_KINDS];
static id<MTLBinaryArchive> write_archive[ARCHIVE_KINDS];
static int write_archive_loaded[ARCHIVE_KINDS];
static int write_shard_idx[ARCHIVE_KINDS];
static dispatch_queue_t archive_save_queue;
// The adds since each kind's last successful save, replayed onto a new shard if
// the shard fails to serialize. Touched only on archive_save_queue.
static NSMutableArray *archive_dirty_adds[ARCHIVE_KINDS];
static int archive_replaying;
static _Atomic u64 archive_dirty_count[ARCHIVE_KINDS], archive_save_scheduled, archive_pending;
static _Atomic u64 archive_hits, archive_misses;
// Shards read at init, shards written to disk, and failures registering a
// pipeline, serializing a shard or moving it into place (`archive_stats`).
static _Atomic u64 archive_shards_loaded, archive_shards_written;
static _Atomic u64 archive_add_failures, archive_save_failures, archive_rename_failures;
static int gpu_family;

static const u64 ARCHIVE_SHARD_MAX_BYTES = 32ull << 20;
static const int ARCHIVE_MAX_SHARDS = 127;

static NSString *archive_shard_path(int kind, int idx)
{
    if (!archive_root) return nil;
    if (kind == ARCHIVE_KIND_COMPUTE) {
        return [archive_root stringByAppendingPathComponent:[NSString stringWithFormat:@"pipelines-c-%02d.metallib", idx]];
    }
    if (kind == ARCHIVE_KIND_MESH) {
        return [archive_root stringByAppendingPathComponent:[NSString stringWithFormat:@"pipelines-m-%02d.metallib", idx]];
    }
    if (kind == ARCHIVE_KIND_GEOM) {
        return [archive_root stringByAppendingPathComponent:[NSString stringWithFormat:@"pipelines-g-%02d.metallib", idx]];
    }
    if (idx <= 0) return [archive_root stringByAppendingPathComponent:@"pipelines.metallib"];
    return [archive_root stringByAppendingPathComponent:[NSString stringWithFormat:@"pipelines-%02d.metallib", idx]];
}

// Rate-limited: the first few archive write failures of each kind.
static void archive_warn(_Atomic u64 *count, const char *what, NSString *path, const char *why)
{
    if (atomic_fetch_add(count, 1) < 8)
        fprintf(stderr, "palmera_metal: binary archive %s failed for %s (%s)\n",
                what, path.lastPathComponent.UTF8String ?: "?", why ?: "?");
}

static u64 file_size_bytes(NSString *path)
{
    if (!path) return 0;
    struct stat st;
    return (stat(path.UTF8String, &st) == 0 && st.st_size > 0) ? (u64)st.st_size : 0;
}

// Drop clean file-backed pages of a one-shot cache shard from the macOS UBC
// page cache so multi-GiB .metallib archives do not push live title memory
// into memory compression or swap. Existing MTLBinaryArchive lookups still hit.
static void evict_file_page_cache(NSString *path)
{
    if (!path || !path.length) return;
    int fd = open(path.fileSystemRepresentation, O_RDONLY);
    if (fd < 0) return;
    (void)fcntl(fd, F_NOCACHE, 1);
    struct stat st;
    if (fstat(fd, &st) == 0 && st.st_size > 0) {
        size_t len = (size_t)st.st_size;
        void *m = mmap(NULL, len, PROT_READ, MAP_SHARED, fd, 0);
        if (m != MAP_FAILED) {
            (void)madvise(m, len, MADV_DONTNEED);
            (void)msync(m, len, MS_INVALIDATE);
            munmap(m, len);
        }
    }
    close(fd);
}

// Read a cache file with F_NOCACHE so thousands of one-shot .ir shader cache
// reads do not accumulate in the macOS file page cache.
static NSData *read_file_nocache(NSString *path)
{
    if (!path || !path.length) return nil;
    int fd = open(path.fileSystemRepresentation, O_RDONLY);
    if (fd < 0) return nil;
    (void)fcntl(fd, F_NOCACHE, 1);
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size <= 0 || st.st_size > (64ll << 20)) {
        close(fd);
        return nil;
    }
    size_t len = (size_t)st.st_size;
    NSMutableData *data = [NSMutableData dataWithLength:len];
    if (!data) {
        close(fd);
        return nil;
    }
    uint8_t *dst = (uint8_t *)data.mutableBytes;
    size_t off = 0;
    while (off < len) {
        ssize_t n = read(fd, dst + off, len - off);
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            close(fd);
            return nil;
        }
        off += (size_t)n;
    }
    close(fd);
    return data;
}

// Seconds of inactivity before unloading read_archives_by_kind[kind] to reclaim
// MTLBinaryArchive heap allocations (0 = never unload, only evict page cache).
static u64 archive_idle_unload_ns(void)
{
    static int env_checked = 0;
    static long env_sec = -1;
    if (!env_checked) {
        const char *e = getenv("PALMERA_METAL_ARCHIVE_IDLE_S");
        if (e && e[0]) {
            char *end = NULL;
            long v = strtol(e, &end, 10);
            if (end != e && v >= 0) env_sec = v;
        }
        env_checked = 1;
    }
    if (env_sec >= 0) return (u64)env_sec * 1000000000ull;
    int pressure = mem_pressure_level();
    if (pressure >= 2) return 1000000000ull;
    if (pressure == 1) return 5000000000ull;
    int tier = mem_tier();
    u64 sec = (tier == 0) ? 15ull : ((tier == 1) ? 30ull : 45ull);
    return sec * 1000000000ull;
}

static u64 open_archive_shards_count(void)
{
    u64 n = 0;
    os_unfair_lock_lock(&read_archives_lock);
    for (int k = 0; k < ARCHIVE_KINDS; k++) {
        if (read_archives_by_kind[k]) n += (u64)read_archives_by_kind[k].count;
    }
    os_unfair_lock_unlock(&read_archives_lock);
    return n;
}

// Find the existing prefix before creating a cache path. Inspect its real
// ancestors so a symlink cannot redirect a cache write into a source tree.
static BOOL external_cache_path(NSString *path)
{
    if (!path.isAbsolutePath || [path.pathComponents containsObject:@".."]) return NO;
    NSString *existing = path;
    struct stat st;
    while (lstat(existing.fileSystemRepresentation, &st) != 0) {
        if (errno != ENOENT) return NO;
        existing = existing.stringByDeletingLastPathComponent;
        if (!existing.length) return NO;
    }
    char *resolved = realpath(existing.fileSystemRepresentation, NULL);
    if (!resolved) return NO;
    NSString *ancestor = [[NSFileManager defaultManager]
        stringWithFileSystemRepresentation:resolved length:strlen(resolved)];
    free(resolved);
    while (ancestor.length) {
        NSString *marker = [ancestor stringByAppendingPathComponent:@".palmera-root"];
        if (lstat(marker.fileSystemRepresentation, &st) == 0 || (errno != ENOENT && errno != ENOTDIR)) return NO;
        if ([ancestor isEqualToString:@"/"]) break;
        ancestor = ancestor.stringByDeletingLastPathComponent;
    }
    return YES;
}

static uint64_t ir_compat_flags(void);

// `raw`: the cache folder the caller found in its environment (empty: none).
static int is_transient_compiler_error(NSError *error);

static void init_cache(const char *raw)
{
    for (gpu_family = 1010; gpu_family > 1001 && ![device supportsFamily:(MTLGPUFamily)gpu_family]; gpu_family--) {}
    ir_cache = [NSMutableDictionary new];
    if (!raw[0]) return;
    // Convert Wine Z:\... paths to POSIX /...
    char buf[1024];
    size_t i = 0, o = 0;
    if ((raw[0] == 'Z' || raw[0] == 'z') && raw[1] == ':') i = 2;
    for (; raw[i] && o + 1 < sizeof(buf); i++) buf[o++] = raw[i] == '\\' ? '/' : raw[i];
    buf[o] = 0;
    if (raw[i] || buf[0] != '/') return;
    NSString *base = [NSString stringWithUTF8String:buf];
    NSString *tag = [NSString stringWithFormat:@"metal-cache-v2-f%d-c%llx", gpu_family, (unsigned long long)ir_compat_flags()];
    NSString *root = [base stringByAppendingPathComponent:tag];
    ir_cache_dir = [root stringByAppendingPathComponent:@"ir"];
    archive_root = root;
    NSError *err = nil;
    if (!external_cache_path(ir_cache_dir) || ![[NSFileManager defaultManager] createDirectoryAtPath:ir_cache_dir withIntermediateDirectories:YES attributes:nil error:&err]) {
        fprintf(stderr, "palmera_metal: cache %s unusable (%s); pipelines are not cached\n",
                root.UTF8String ?: "?", err ? err.localizedDescription.UTF8String ?: "?" : "inside the source tree");
        ir_cache_dir = nil;
        archive_root = nil;
        return;
    }
    dispatch_queue_attr_t qa = dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, QOS_CLASS_BACKGROUND, 0);
    archive_save_queue = dispatch_queue_create("palmera.metal.archive_save", qa);
    struct shard_job { int kind, idx; u64 sz; __strong NSString *path; __strong id<MTLBinaryArchive> arc; };
    const size_t max_jobs = (size_t)ARCHIVE_KINDS * (size_t)(ARCHIVE_MAX_SHARDS + 1);
    struct shard_job *jobs = calloc(max_jobs, sizeof(*jobs));
    size_t n_jobs = 0;
    for (int kind = 0; kind < ARCHIVE_KINDS; kind++) {
        for (int idx = 0; idx <= ARCHIVE_MAX_SHARDS; idx++) {
            NSString *p = archive_shard_path(kind, idx);
            u64 sz = file_size_bytes(p);
            if (!sz || n_jobs >= max_jobs) continue;
            jobs[n_jobs].kind = kind;
            jobs[n_jobs].idx = idx;
            jobs[n_jobs].sz = sz;
            jobs[n_jobs].path = p;
            n_jobs++;
        }
    }
    if (n_jobs > 1) {
        dispatch_apply(n_jobs, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t j) {
            @autoreleasepool {
                MTLBinaryArchiveDescriptor *bd = [MTLBinaryArchiveDescriptor new];
                bd.url = [NSURL fileURLWithPath:jobs[j].path];
                NSError *jerr = nil;
                id<MTLBinaryArchive> a = [device newBinaryArchiveWithDescriptor:bd error:&jerr];
                evict_file_page_cache(jobs[j].path);
                if (a) {
                    jobs[j].arc = a;
                } else {
                    fprintf(stderr, "palmera_metal: binary archive %s reload failed (%s), skipping\n",
                            jobs[j].path.lastPathComponent.UTF8String ?: "?", jerr.localizedDescription.UTF8String ?: "?");
                }
            }
        });
    } else if (n_jobs == 1) {
        MTLBinaryArchiveDescriptor *bd = [MTLBinaryArchiveDescriptor new];
        bd.url = [NSURL fileURLWithPath:jobs[0].path];
        NSError *jerr = nil;
        id<MTLBinaryArchive> a = [device newBinaryArchiveWithDescriptor:bd error:&jerr];
        evict_file_page_cache(jobs[0].path);
        if (a) {
            jobs[0].arc = a;
        } else {
            fprintf(stderr, "palmera_metal: binary archive %s reload failed (%s), skipping\n",
                    jobs[0].path.lastPathComponent.UTF8String ?: "?", jerr.localizedDescription.UTF8String ?: "?");
        }
    }
    NSMutableArray<id<MTLBinaryArchive>> *loaded_k[ARCHIVE_KINDS];
    NSMutableArray<NSString *> *paths_k[ARCHIVE_KINDS];
    int last_existing[ARCHIVE_KINDS];
    u64 last_size[ARCHIVE_KINDS];
    for (int kind = 0; kind < ARCHIVE_KINDS; kind++) {
        loaded_k[kind] = [NSMutableArray new];
        paths_k[kind] = [NSMutableArray new];
        last_existing[kind] = -1;
        last_size[kind] = 0;
    }
    for (size_t j = 0; j < n_jobs; j++) {
        if (jobs[j].arc) {
            int k = jobs[j].kind;
            [loaded_k[k] addObject:jobs[j].arc];
            [paths_k[k] addObject:jobs[j].path];
            atomic_fetch_add(&archive_shards_loaded, 1);
            if (jobs[j].idx > last_existing[k]) {
                last_existing[k] = jobs[j].idx;
                last_size[k] = jobs[j].sz;
            }
        }
        jobs[j].arc = nil;
        jobs[j].path = nil;
    }
    free(jobs);
    u64 t0 = now_ns();
    os_unfair_lock_lock(&read_archives_lock);
    for (int kind = 0; kind < ARCHIVE_KINDS; kind++) {
        if (last_existing[kind] < 0) {
            write_shard_idx[kind] = 0;
        } else if (last_size[kind] < ARCHIVE_SHARD_MAX_BYTES) {
            write_shard_idx[kind] = last_existing[kind];
        } else if (last_existing[kind] < ARCHIVE_MAX_SHARDS) {
            write_shard_idx[kind] = last_existing[kind] + 1;
        } else {
            write_shard_idx[kind] = ARCHIVE_MAX_SHARDS;
        }
        write_archive_path[kind] = archive_shard_path(kind, write_shard_idx[kind]);
        read_archives_by_kind[kind] = loaded_k[kind].count ? [loaded_k[kind] copy] : nil;
        read_archive_paths[kind] = paths_k[kind].count ? [paths_k[kind] copy] : nil;
        read_archives_have_any[kind] = (loaded_k[kind].count > 0);
        atomic_store_explicit(&archive_last_use_ns[kind], t0, memory_order_relaxed);
        atomic_store_explicit(&archive_last_evict_ns[kind], t0, memory_order_relaxed);
    }
    os_unfair_lock_unlock(&read_archives_lock);
}

static NSArray<id<MTLBinaryArchive>> *acquire_read_archives(int kind)
{
    static int on = -1;
    if (on < 0) on = !getenv("MTL_SHADER_VALIDATION");
    if (!on || kind < 0 || kind >= ARCHIVE_KINDS) return nil;
    u64 now = now_ns();
    os_unfair_lock_lock(&read_archives_lock);
    NSArray<id<MTLBinaryArchive>> *arcs = read_archives_by_kind[kind];
    int has_any = read_archives_have_any[kind];
    if (arcs) {
        atomic_store_explicit(&archive_last_use_ns[kind], now, memory_order_relaxed);
        os_unfair_lock_unlock(&read_archives_lock);
        return arcs;
    }
    os_unfair_lock_unlock(&read_archives_lock);
    if (!has_any || !archive_root) return nil;

    // Lazy parallel per-kind reload after an idle unload.
    pthread_mutex_lock(&read_archive_reload_lock[kind]);
    os_unfair_lock_lock(&read_archives_lock);
    arcs = read_archives_by_kind[kind];
    if (arcs) {
        atomic_store_explicit(&archive_last_use_ns[kind], now_ns(), memory_order_relaxed);
        os_unfair_lock_unlock(&read_archives_lock);
        pthread_mutex_unlock(&read_archive_reload_lock[kind]);
        return arcs;
    }
    os_unfair_lock_unlock(&read_archives_lock);

    struct reload_job { __strong NSString *path; __strong id<MTLBinaryArchive> arc; };
    const size_t max_jobs = (size_t)(ARCHIVE_MAX_SHARDS + 1);
    struct reload_job *jobs = calloc(max_jobs, sizeof(*jobs));
    size_t n_jobs = 0;
    for (int idx = 0; idx <= ARCHIVE_MAX_SHARDS; idx++) {
        NSString *p = archive_shard_path(kind, idx);
        if (file_size_bytes(p) > 0 && n_jobs < max_jobs) {
            jobs[n_jobs++].path = p;
        }
    }
    if (n_jobs > 1) {
        dispatch_apply(n_jobs, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t j) {
            @autoreleasepool {
                MTLBinaryArchiveDescriptor *bd = [MTLBinaryArchiveDescriptor new];
                bd.url = [NSURL fileURLWithPath:jobs[j].path];
                NSError *jerr = nil;
                id<MTLBinaryArchive> a = [device newBinaryArchiveWithDescriptor:bd error:&jerr];
                evict_file_page_cache(jobs[j].path);
                if (a) jobs[j].arc = a;
            }
        });
    } else if (n_jobs == 1) {
        MTLBinaryArchiveDescriptor *bd = [MTLBinaryArchiveDescriptor new];
        bd.url = [NSURL fileURLWithPath:jobs[0].path];
        NSError *jerr = nil;
        id<MTLBinaryArchive> a = [device newBinaryArchiveWithDescriptor:bd error:&jerr];
        evict_file_page_cache(jobs[0].path);
        if (a) jobs[0].arc = a;
    }
    NSMutableArray<id<MTLBinaryArchive>> *loaded = [NSMutableArray arrayWithCapacity:n_jobs];
    NSMutableArray<NSString *> *paths = [NSMutableArray arrayWithCapacity:n_jobs];
    for (size_t j = 0; j < n_jobs; j++) {
        if (jobs[j].arc) {
            [loaded addObject:jobs[j].arc];
            [paths addObject:jobs[j].path];
        }
        jobs[j].arc = nil;
        jobs[j].path = nil;
    }
    free(jobs);
    arcs = loaded.count ? [loaded copy] : nil;
    NSArray<NSString *> *paths_copy = paths.count ? [paths copy] : nil;
    u64 t1 = now_ns();
    os_unfair_lock_lock(&read_archives_lock);
    read_archives_by_kind[kind] = arcs;
    read_archive_paths[kind] = paths_copy;
    read_archives_have_any[kind] = (arcs != nil);
    atomic_store_explicit(&archive_last_use_ns[kind], t1, memory_order_relaxed);
    atomic_store_explicit(&archive_last_evict_ns[kind], t1, memory_order_relaxed);
    os_unfair_lock_unlock(&read_archives_lock);
    if (arcs) atomic_fetch_add(&archive_reloads, 1);
    pthread_mutex_unlock(&read_archive_reload_lock[kind]);
    return arcs;
}

static void archive_trim_on_queue_ex(int force_pressure)
{
    u64 now = now_ns();
    int low = low_ram_mode();
    int pressure = force_pressure > mem_pressure_level() ? force_pressure : mem_pressure_level();
    int relieved = 0;

    // 1. Drop in-memory MTLLibrary IR cache after inactivity (or immediately under memory pressure).
    if (ir_cache_dir || pressure >= 1) {
        u64 ir_idle = (pressure >= 1) ? 0ull : (low ? 5000000000ull : 10000000000ull);
        u64 ir_last = atomic_load_explicit(&ir_cache_last_use_ns, memory_order_relaxed);
        if (ir_idle == 0 || (ir_last && now > ir_last && (now - ir_last) >= ir_idle)) {
            NSArray *dropped = nil;
            os_unfair_lock_lock(&ir_cache_lock);
            if (ir_cache.count > 0) {
                dropped = [ir_cache allValues];
                [ir_cache removeAllObjects];
            }
            os_unfair_lock_unlock(&ir_cache_lock);
            if (dropped) {
                @autoreleasepool { dropped = nil; }
                relieved = 1;
            }
        }
    }

    // 2. Release idle clean write_archive objects (up to 4 x 32 MiB = 128 MiB).
    u64 write_idle = (pressure >= 1) ? 0ull : (low ? 15000000000ull : 20000000000ull);
    for (int kind = 0; kind < ARCHIVE_KINDS; kind++) {
        if (write_archive[kind]
            && atomic_load_explicit(&archive_dirty_count[kind], memory_order_relaxed) == 0
            && (!archive_dirty_adds[kind] || archive_dirty_adds[kind].count == 0)) {
            u64 wl = atomic_load_explicit(&archive_write_last_ns[kind], memory_order_relaxed);
            if (write_idle == 0 || (wl && now > wl && (now - wl) >= write_idle)) {
                write_archive[kind] = nil;
                write_archive_loaded[kind] = 0;
                relieved = 1;
            }
        }
    }

    // 3. Unload idle read_archives_by_kind[kind] (reclaiming multi-GiB MTLBinaryArchive
    //    heap allocations) or sweep file page cache when unloading is disabled.
    u64 idle_ns = (pressure >= 2) ? 0ull : ((pressure == 1) ? 5000000000ull : archive_idle_unload_ns());
    int unload_enabled = (pressure >= 1) || (archive_idle_unload_ns() > 0);
    for (int kind = 0; kind < ARCHIVE_KINDS; kind++) {
        u64 last = atomic_load_explicit(&archive_last_use_ns[kind], memory_order_relaxed);
        if (unload_enabled && (idle_ns == 0 || (last && now > last && (now - last) >= idle_ns))) {
            NSArray<id<MTLBinaryArchive>> *old = nil;
            NSArray<NSString *> *paths = nil;
            os_unfair_lock_lock(&read_archives_lock);
            u64 cur_last = atomic_load_explicit(&archive_last_use_ns[kind], memory_order_relaxed);
            if (read_archives_by_kind[kind]
                && (idle_ns == 0 || (cur_last && now > cur_last && (now - cur_last) >= idle_ns))) {
                old = read_archives_by_kind[kind];
                read_archives_by_kind[kind] = nil;
                paths = read_archive_paths[kind];
            }
            os_unfair_lock_unlock(&read_archives_lock);
            if (old) {
                @autoreleasepool { old = nil; }
                for (NSString *p in paths) evict_file_page_cache(p);
                atomic_store_explicit(&archive_last_evict_ns[kind], now, memory_order_relaxed);
                atomic_fetch_add(&archive_unloads, 1);
                relieved = 1;
            }
        } else if (last && now > last && (now - last) >= 45000000000ull) {
            u64 lev = atomic_load_explicit(&archive_last_evict_ns[kind], memory_order_relaxed);
            if (!lev || (now > lev && (now - lev) >= 45000000000ull)) {
                os_unfair_lock_lock(&read_archives_lock);
                NSArray<NSString *> *paths = read_archives_by_kind[kind] ? read_archive_paths[kind] : nil;
                os_unfair_lock_unlock(&read_archives_lock);
                if (paths) {
                    for (NSString *p in paths) evict_file_page_cache(p);
                }
                atomic_store_explicit(&archive_last_evict_ns[kind], now, memory_order_relaxed);
            }
        }
    }

    if (relieved || pressure >= 1) {
        (void)malloc_zone_pressure_relief(NULL, 0);
    }
}

static void archive_trim_on_queue(void)
{
    archive_trim_on_queue_ex(0);
}

static void archive_trim_pressure_async(int level)
{
    if (level >= 2) prune_empty_tex_heaps();
    if (archive_save_queue) {
        dispatch_async(archive_save_queue, ^{
            @autoreleasepool {
                archive_trim_on_queue_ex(level);
            }
        });
    } else {
        (void)malloc_zone_pressure_relief(NULL, 0);
    }
}

static void archive_trim_maybe_async(void)
{
    if (!archive_save_queue) return;
    static u64 last_sched_ns;
    u64 now = now_ns();
    if (last_sched_ns && now > last_sched_ns && (now - last_sched_ns) < 5000000000ull) return;
    if (atomic_exchange_explicit(&archive_trim_in_flight, 1, memory_order_acq_rel) != 0) return;
    last_sched_ns = now;
    dispatch_async(archive_save_queue, ^{
        @autoreleasepool {
            archive_trim_on_queue();
        }
        atomic_store_explicit(&archive_trim_in_flight, 0, memory_order_release);
    });
}

static void ensure_write_archive_on_queue(int kind)
{
    if (write_archive_loaded[kind]) return;
    write_archive_loaded[kind] = 1;
    if (!write_archive_path[kind]) return;
    MTLBinaryArchiveDescriptor *bd = [MTLBinaryArchiveDescriptor new];
    NSError *err = nil;
    u64 sz = file_size_bytes(write_archive_path[kind]);
    if (sz > 0 && sz < ARCHIVE_SHARD_MAX_BYTES) {
        bd.url = [NSURL fileURLWithPath:write_archive_path[kind]];
        write_archive[kind] = [device newBinaryArchiveWithDescriptor:bd error:&err];
        evict_file_page_cache(write_archive_path[kind]);
    }
    if (!write_archive[kind]) {
        bd.url = nil;
        err = nil;
        write_archive[kind] = [device newBinaryArchiveWithDescriptor:bd error:&err];
        if (!write_archive[kind]) archive_warn(&archive_save_failures, "creation", write_archive_path[kind], err.localizedDescription.UTF8String);
    }
}

static void save_archive_kind_on_queue(int kind)
{
    if (!write_archive[kind] || !write_archive_path[kind]) return;
    u64 dirty = atomic_exchange(&archive_dirty_count[kind], 0);
    if (!dirty) return;
    NSString *tmp = [NSString stringWithFormat:@"%@.tmp.%d", write_archive_path[kind], (int)getpid()];
    if (!external_cache_path(tmp) || !external_cache_path(write_archive_path[kind])) {
        archive_warn(&archive_save_failures, "save", write_archive_path[kind], "path inside the source tree");
        return;
    }
    NSURL *tmp_url = [NSURL fileURLWithPath:tmp];
    NSError *err = nil;
    if (![write_archive[kind] serializeToURL:tmp_url error:&err]) {
        archive_warn(&archive_save_failures, "serialization", tmp, err.localizedDescription.UTF8String);
        unlink(tmp.UTF8String);
        if (is_transient_compiler_error(err)) {
            atomic_fetch_add(&archive_dirty_count[kind], dirty);
        } else {
            // Reset a poisoned write archive so future pipelines still serialize cleanly.
            // The adds since the last save go to a fresh new shard so they are not lost.
            NSArray *pending = [archive_dirty_adds[kind] copy];
            [archive_dirty_adds[kind] removeAllObjects];
            write_archive[kind] = nil;
            write_archive_loaded[kind] = 0;
            if (write_shard_idx[kind] < ARCHIVE_MAX_SHARDS) {
                write_shard_idx[kind]++;
                write_archive_path[kind] = archive_shard_path(kind, write_shard_idx[kind]);
            }
            if (!archive_replaying && pending.count) {
                archive_replaying = 1;
                MTLBinaryArchiveDescriptor *bd = [MTLBinaryArchiveDescriptor new];
                NSError *berr = nil;
                write_archive[kind] = [device newBinaryArchiveWithDescriptor:bd error:&berr];
                write_archive_loaded[kind] = 1;
                if (write_archive[kind]) {
                    for (void (^add_fn)(id<MTLBinaryArchive>, NSString *) in pending) {
                        add_fn(write_archive[kind], write_archive_path[kind]);
                        [archive_dirty_adds[kind] addObject:add_fn];
                    }
                    atomic_store(&archive_dirty_count[kind], pending.count);
                    save_archive_kind_on_queue(kind);
                }
                archive_replaying = 0;
            }
        }
        return;
    }
    if (rename(tmp.UTF8String, write_archive_path[kind].UTF8String) != 0) {
        archive_warn(&archive_rename_failures, "rename", write_archive_path[kind], strerror(errno));
        unlink(tmp.UTF8String);
        return;
    }
    evict_file_page_cache(write_archive_path[kind]);
    atomic_store_explicit(&archive_write_last_ns[kind], now_ns(), memory_order_relaxed);
    atomic_fetch_add(&archive_shards_written, 1);
    [archive_dirty_adds[kind] removeAllObjects];
    if (file_size_bytes(write_archive_path[kind]) >= ARCHIVE_SHARD_MAX_BYTES && write_shard_idx[kind] < ARCHIVE_MAX_SHARDS) {
        write_shard_idx[kind]++;
        write_archive_path[kind] = archive_shard_path(kind, write_shard_idx[kind]);
        write_archive[kind] = nil;
        write_archive_loaded[kind] = 0;
    }
}

static void save_archive_on_queue(void)
{
    for (int kind = 0; kind < ARCHIVE_KINDS; kind++) {
        save_archive_kind_on_queue(kind);
    }
}

static void mark_archive_dirty_on_queue(int kind)
{
    u64 n = atomic_fetch_add(&archive_dirty_count[kind], 1) + 1;
    if (!archive_save_queue) return;
    if (n >= 128) {
        save_archive_kind_on_queue(kind);
        return;
    }
    if (atomic_exchange(&archive_save_scheduled, 1) == 0) {
        dispatch_after(dispatch_time(DISPATCH_TIME_NOW, 15LL * NSEC_PER_SEC), archive_save_queue, ^{
            @autoreleasepool {
                save_archive_on_queue();
            }
            atomic_store(&archive_save_scheduled, 0);
        });
    }
}

static int archive_write_enabled(void)
{
    static int on = -1;
    if (on < 0) on = !getenv("MTL_SHADER_VALIDATION");
    return on && archive_save_queue != nil;
}

static void enqueue_archive_add(int kind, void (^add_fn)(id<MTLBinaryArchive>, NSString *))
{
    if (!archive_write_enabled()) return;
    if (atomic_fetch_add(&archive_pending, 1) >= 4096) {
        atomic_fetch_sub(&archive_pending, 1);
        return;
    }
    dispatch_async(archive_save_queue, ^{
        @autoreleasepool {
            ensure_write_archive_on_queue(kind);
            if (write_archive[kind]) {
                add_fn(write_archive[kind], write_archive_path[kind]);
                atomic_store_explicit(&archive_write_last_ns[kind], now_ns(), memory_order_relaxed);
                if (!archive_dirty_adds[kind]) archive_dirty_adds[kind] = [NSMutableArray new];
                [archive_dirty_adds[kind] addObject:add_fn];
                mark_archive_dirty_on_queue(kind);
            }
        }
        atomic_fetch_sub(&archive_pending, 1);
    });
}
// Serials are taken and committed under this lock, so they rise in the
// queue's order.
static pthread_mutex_t submit_lock = PTHREAD_MUTEX_INITIALIZER;
static u64 last_serial;
// PE memory: the last serial the GPU finished, and how many command buffers
// ended in an error.
static _Atomic u64 *completion_word;
static _Atomic u64 *error_word;
// Nanoseconds the GPU spent running command buffers, summed.
static _Atomic u64 *gpu_word;

static u64 now_ns(void)
{
    static mach_timebase_info_data_t base;
    if (!base.denom) mach_timebase_info(&base);
    return mach_absolute_time() * base.numer / base.denom;
}

// Opt-in GPU stream profiler (`PALMERA_METAL_STATS=1`: counts/frame;
// `PALMERA_METAL_STATS=2`: counts/frame + Apple Silicon hardware GPU pass timestamps).
static int metal_stats = -1;
struct stream_stats {
    u64 frames, cbs, words, tlab_bytes;
    u64 compute_enc, render_enc, blit_enc, render_pipelined, render_parallel, render_merged;
    u64 dispatches, draws, mesh_draws;
    u64 ind_c_batches, ind_c_calls, ind_c_u1, ind_r_batches, ind_r_calls;
    u64 barriers_c, barriers_c_imp, barriers_c_narrow, barriers_c_skip, barriers_r, sync_depth, clear_uav, res_commits;
    u64 res_commit_ns;
    u64 enc_cpu_ns;
    u64 last_report_ns;
    u64 hud_samples, hud_dips10, hud_dips5;
    double hud_fps_sum, hud_min_fps;
};
static struct stream_stats gstats;
static _Atomic u64 gstats_gpu_gap_ns;
static _Atomic u64 gstats_gpu_gap_n02;
static _Atomic u64 gstats_gpu_gap_n2;
static _Atomic u64 gstats_gpu_gap_max_ns;
static _Atomic u64 gstats_ind_budget_cuts;
static _Atomic u64 gstats_ind_mesh_2d;
static double gstats_last_gpu_end;
static os_unfair_lock gstats_gap_lock = OS_UNFAIR_LOCK_INIT;

// Host time of the last commit of title work, under `submit_lock`.
static double last_commit_at;

// The GPU's idle time before a command buffer that ran from `gpu_start` to
// `gpu_end`, for the stats line; returns it in seconds (0 if none).
static double stats_note_gpu_span(double gpu_start, double gpu_end)
{
    double gap = 0.0;
    os_unfair_lock_lock(&gstats_gap_lock);
    if (gstats_last_gpu_end > 0.0 && gpu_start > gstats_last_gpu_end) {
        gap = gpu_start - gstats_last_gpu_end;
        if (gap < 1.0) {
            u64 gn = (u64)(gap * 1e9);
            atomic_fetch_add(&gstats_gpu_gap_ns, gn);
            if (gn > 200000ull) atomic_fetch_add(&gstats_gpu_gap_n02, 1);
            if (gn > 2000000ull) atomic_fetch_add(&gstats_gpu_gap_n2, 1);
            u64 prev_max = atomic_load(&gstats_gpu_gap_max_ns);
            while (gn > prev_max && !atomic_compare_exchange_weak(&gstats_gpu_gap_max_ns, &prev_max, gn)) {}
        }
    }
    if (gpu_end > gstats_last_gpu_end) gstats_last_gpu_end = gpu_end;
    os_unfair_lock_unlock(&gstats_gap_lock);
    return gap;
}

// `stats_note_gpu_span` for `done`. A gap past 100 ms is written at once with
// when `done` was committed: late after the commit before it, the CPU held the
// work back; late after its own commit, the GPU did.
static void note_gpu_gap(id<MTLCommandBuffer> done, const char *what, u64 serial, double committed, double prev_committed)
{
    double gap = stats_note_gpu_span(done.GPUStartTime, done.GPUEndTime);
    if (gap > 0.1 && gap < 1.0)
        fprintf(stderr,
                "palmera_metal: GPU idle %.0f ms before %s %llu: committed %.0f ms after the commit before, "
                "started %.0f ms after its own commit, ran %.1f ms\n",
                gap * 1e3, what, serial, (committed - prev_committed) * 1e3, (done.GPUStartTime - committed) * 1e3,
                (done.GPUEndTime - done.GPUStartTime) * 1e3);
}

enum {
    GPROF_COMP_TITLE = 0,
    GPROF_COMP_CLAMP = 1,
    GPROF_COMP_MIX   = 2,
    GPROF_COMP_AUX   = 3,
    GPROF_REND_VTX   = 4,
    GPROF_REND_FRAG  = 5,
    GPROF_REND_DEPTH = 6,
    GPROF_REND_COLOR = 7,
    GPROF_BLIT_SDEPTH = 8,
    GPROF_BLIT_OTHER  = 9,
    GPROF_CB_WALL_NS  = 10,
    GPROF_MFX_WALL_NS = 11,
    GPROF_BUCKETS     = 12,
    GPROF_MAX_SAMPLES = 4096,
    GPROF_MAX_RECS    = 1024,
    GPROF_SLOTS       = 32,
};

struct gprof_rec {
    uint16_t kind;   // 0=compute, 1=render, 2=blit
    uint16_t flags;  // compute: 1=title 2=clamp 4=aux; render: 1=depth_only; blit: 1=sdepth 2=other
    uint16_t s0, s1, s2, s3;
    uint16_t rw, rh;
    u64 cpipe;       // 0=none, ~0ull=multi-pipeline, else single pipeline handle
};

struct gprof_cmeta { u64 handle, hash; uint32_t dxil_len; uint16_t tx, ty, tz; };
struct gprof_chot  { u64 cpipe, ticks, encs; };
struct gprof_rhot  { uint16_t w, h, depth_only; u64 ticks, encs; };
static os_unfair_lock gprof_hot_lock = OS_UNFAIR_LOCK_INIT;
static struct gprof_cmeta gprof_cmeta_tab[4096];
static u64 gprof_cmeta_n;
static struct gprof_chot gprof_chot_tab[512];
static u64 gprof_chot_n;
static struct gprof_rhot gprof_rhot_tab[64];
static u64 gprof_rhot_n;

static void gprof_note_cpipe(u64 handle, const uint8_t *dxil, u64 len, u64 tx, u64 ty, u64 tz)
{
    u64 h = 14695981039346656037ull;
    for (u64 i = 0; i < len && i < 4096; i++) { h ^= dxil[i]; h *= 1099511628211ull; }
    h ^= len * 1099511628211ull;
    os_unfair_lock_lock(&gprof_hot_lock);
    if (gprof_cmeta_n < 4096) {
        gprof_cmeta_tab[gprof_cmeta_n++] = (struct gprof_cmeta){
            .handle = handle, .hash = h, .dxil_len = (uint32_t)len,
            .tx = (uint16_t)tx, .ty = (uint16_t)ty, .tz = (uint16_t)tz,
        };
    }
    os_unfair_lock_unlock(&gprof_hot_lock);
}

static _Atomic u64 gprof_accum[GPROF_BUCKETS];
static id<MTLCounterSet> gprof_ts_set;
static int gprof_ts_checked;
static __strong id<MTLCounterSampleBuffer> gprof_ring_sb[GPROF_SLOTS];
static _Atomic int gprof_ring_busy[GPROF_SLOTS];
static u64 gprof_cal_wall_ns;
static MTLTimestamp gprof_cal_gpu;

static int stats_enabled(void)
{
    if (metal_stats < 0) {
        const char *v = getenv("PALMERA_METAL_STATS");
        metal_stats = (v && v[0]) ? atoi(v) : 0;
    }
    return metal_stats;
}

static id<MTLCounterSampleBuffer> gprof_acquire_sb(int *out_slot)
{
    *out_slot = -1;
    if (!device) return nil;
    if (!gprof_ts_checked) {
        gprof_ts_checked = 1;
        if ([device supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary]) {
            for (id<MTLCounterSet> cs in device.counterSets) {
                if ([cs.name isEqualToString:MTLCommonCounterSetTimestamp]) {
                    gprof_ts_set = cs;
                    break;
                }
            }
        }
        if (gprof_ts_set) {
            MTLTimestamp c0 = 0, g0 = 0;
            [device sampleTimestamps:&c0 gpuTimestamp:&g0];
            gprof_cal_wall_ns = now_ns();
            gprof_cal_gpu = g0;
        }
    }
    if (!gprof_ts_set) return nil;
    for (int i = 0; i < GPROF_SLOTS; i++) {
        int expected = 0;
        if (atomic_compare_exchange_strong(&gprof_ring_busy[i], &expected, 1)) {
            if (!gprof_ring_sb[i]) {
                MTLCounterSampleBufferDescriptor *d = [MTLCounterSampleBufferDescriptor new];
                d.counterSet = gprof_ts_set;
                d.sampleCount = GPROF_MAX_SAMPLES;
                d.storageMode = MTLStorageModeShared;
                NSError *err = nil;
                gprof_ring_sb[i] = [device newCounterSampleBufferWithDescriptor:d error:&err];
                if (!gprof_ring_sb[i]) {
                    atomic_store(&gprof_ring_busy[i], 0);
                    return nil;
                }
            }
            *out_slot = i;
            return gprof_ring_sb[i];
        }
    }
    return nil;
}

static void tex_heap_used_bytes(u64 *th_out, u64 *rh_out);

static void stats_maybe_report_locked(void)
{
    int st = stats_enabled();
    if (!st) return;
    gstats.frames++;
    u64 now = now_ns();
    if (!gstats.last_report_ns) {
        gstats.last_report_ns = now;
        return;
    }
    u64 dt_ns = now - gstats.last_report_ns;
    if (dt_ns < 5000000000ull || !gstats.frames) return;
    double f = (double)gstats.frames;
    os_unfair_lock_lock(&residency_lock);
    u64 res_allocs = (residency ? residency.allocationCount : 0)
        + (residency_wraps ? residency_wraps.allocationCount : 0)
        + (residency_recent ? residency_recent.allocationCount : 0);
    u64 res_bytes = (residency ? residency.allocatedSize : 0)
        + (residency_wraps ? residency_wraps.allocatedSize : 0)
        + (residency_recent ? residency_recent.allocatedSize : 0);
    os_unfair_lock_unlock(&residency_lock);
    u64 gap_ns = atomic_exchange(&gstats_gpu_gap_ns, 0);
    u64 gap_n02 = atomic_exchange(&gstats_gpu_gap_n02, 0);
    u64 gap_n2 = atomic_exchange(&gstats_gpu_gap_n2, 0);
    u64 gap_max = atomic_exchange(&gstats_gpu_gap_max_ns, 0);
    u64 ind_cuts = atomic_exchange(&gstats_ind_budget_cuts, 0);
    u64 ind_m2d = atomic_exchange(&gstats_ind_mesh_2d, 0);
    u64 th_used = 0, rh_used = 0;
    tex_heap_used_bytes(&th_used, &rh_used);
    double hud_min = gstats.hud_samples ? gstats.hud_min_fps : -1.0;
    double hud_avg = gstats.hud_samples ? (gstats.hud_fps_sum / (double)gstats.hud_samples) : -1.0;
    fprintf(stderr,
            "palmera_metal: stats/frame (n=%llu %.1fs): cbs=%.1f enc(c=%.1f r=%.1f b=%.1f) "
            "disp=%.1f draw=%.1f mesh=%.1f ind(c=%.1f/%.1f/u1=%.1f r=%.1f/%.1f) "
            "bar(c=%.1f+%.1f/n=%.1f/s=%.1f r=%.1f) sdepth=%.1f clruav=%.1f rpipe=%.1f rpar=%.1f rmerge=%.1f res_commit=%.2f(%.2fms) "
            "enc_cpu=%.2fms gpu_gap=%.2fms(>.2:%.1f >2:%.1f max:%.2fms) "
            "hud(min=%.1f avg=%.1f <10=%llu <5=%llu) "
            "tlab=%.0fKiB res=%llu(%.2fGiB w=%llu/%.2fG th=%llu/%.2fG(u=%.2fG) rh=%llu/%.2fG(u=%.2fG) bh=%llu/%.2fG st=%llu/%.2fG sb=%llu/%.2fG) "
            "dev=%.2fGiB arch=%llu/%llu shards(l=%llu w=%llu open=%llu unl=%llu rel=%llu) arch_fail(add=%llu save=%llu mv=%llu)\n",
            gstats.frames, dt_ns * 1e-9,
            gstats.cbs / f, gstats.compute_enc / f, gstats.render_enc / f, gstats.blit_enc / f,
            gstats.dispatches / f, gstats.draws / f, gstats.mesh_draws / f,
            gstats.ind_c_batches / f, gstats.ind_c_calls / f, gstats.ind_c_u1 / f,
            gstats.ind_r_batches / f, gstats.ind_r_calls / f,
            gstats.barriers_c / f, gstats.barriers_c_imp / f, gstats.barriers_c_narrow / f, gstats.barriers_c_skip / f, gstats.barriers_r / f,
            gstats.sync_depth / f, gstats.clear_uav / f, gstats.render_pipelined / f, gstats.render_parallel / f, gstats.render_merged / f,
            gstats.res_commits / f, (gstats.res_commit_ns * 1e-6) / f,
            (gstats.enc_cpu_ns * 1e-6) / f, (gap_ns * 1e-6) / f,
            gap_n02 / f, gap_n2 / f, gap_max * 1e-6,
            hud_min, hud_avg, gstats.hud_dips10, gstats.hud_dips5,
            (gstats.tlab_bytes / f) / 1024.0,
            res_allocs, res_bytes / 1073741824.0,
            atomic_load(&res_wrap_cnt), atomic_load(&res_wrap_bytes) / 1073741824.0,
            atomic_load(&res_th_cnt), atomic_load(&res_th_bytes) / 1073741824.0, th_used / 1073741824.0,
            atomic_load(&res_rh_cnt), atomic_load(&res_rh_bytes) / 1073741824.0, rh_used / 1073741824.0,
            atomic_load(&res_bh_cnt), atomic_load(&res_bh_bytes) / 1073741824.0,
            atomic_load(&res_stex_cnt), atomic_load(&res_stex_bytes) / 1073741824.0,
            atomic_load(&res_sbuf_cnt), atomic_load(&res_sbuf_bytes) / 1073741824.0,
            device ? device.currentAllocatedSize / 1073741824.0 : 0.0,
            atomic_load(&archive_hits), atomic_load(&archive_misses),
            atomic_load(&archive_shards_loaded), atomic_load(&archive_shards_written),
            open_archive_shards_count(), atomic_load(&archive_unloads), atomic_load(&archive_reloads),
            atomic_load(&archive_add_failures), atomic_load(&archive_save_failures), atomic_load(&archive_rename_failures));
    if (ind_cuts || ind_m2d) {
        fprintf(stderr, "palmera_metal: indirect clamp diagnostics: budget_cuts=%llu mesh_2d=%llu\n", ind_cuts, ind_m2d);
    }
    if (st >= 2 && gprof_ts_set && device) {
        MTLTimestamp c1 = 0, g1 = 0;
        [device sampleTimestamps:&c1 gpuTimestamp:&g1];
        u64 w1 = now_ns();
        u64 raw[GPROF_BUCKETS];
        for (int b = 0; b < GPROF_BUCKETS; b++) raw[b] = atomic_exchange(&gprof_accum[b], 0);
        if (w1 > gprof_cal_wall_ns && g1 > gprof_cal_gpu) {
            double to_ms = ((double)(w1 - gprof_cal_wall_ns) / (double)(g1 - gprof_cal_gpu)) * 1e-6 / f;
            double cb_ms = (double)raw[GPROF_CB_WALL_NS] * 1e-6 / f;
            double mfx_ms = (double)raw[GPROF_MFX_WALL_NS] * 1e-6 / f;
            double ct = raw[GPROF_COMP_TITLE] * to_ms;
            double cc = raw[GPROF_COMP_CLAMP] * to_ms;
            double cm = raw[GPROF_COMP_MIX] * to_ms;
            double ca = raw[GPROF_COMP_AUX] * to_ms;
            double rv = raw[GPROF_REND_VTX] * to_ms;
            double rf = raw[GPROF_REND_FRAG] * to_ms;
            double rd = raw[GPROF_REND_DEPTH] * to_ms;
            double rc = raw[GPROF_REND_COLOR] * to_ms;
            double bs = raw[GPROF_BLIT_SDEPTH] * to_ms;
            double bo = raw[GPROF_BLIT_OTHER] * to_ms;
            double enc_sum = ct + cc + cm + ca + rd + rc + bs + bo;
            fprintf(stderr,
                    "palmera_metal: gpu_ms/frame (n=%llu): cb=%.2f mfx=%.2f | comp(title=%.2f clamp=%.2f mix=%.2f aux=%.2f) "
                    "| rend(vtx=%.2f frag=%.2f depth=%.2f color=%.2f) | blit(sdepth=%.2f other=%.2f) | enc_sum=%.2f\n",
                    gstats.frames, cb_ms, mfx_ms, ct, cc, cm, ca, rv, rf, rd, rc, bs, bo, enc_sum);
            struct gprof_chot csnap[512];
            struct gprof_rhot rsnap[64];
            u64 cn = 0, rn = 0;
            os_unfair_lock_lock(&gprof_hot_lock);
            cn = gprof_chot_n;
            if (cn > 512) cn = 512;
            memcpy(csnap, gprof_chot_tab, cn * sizeof(csnap[0]));
            gprof_chot_n = 0;
            rn = gprof_rhot_n;
            if (rn > 64) rn = 64;
            memcpy(rsnap, gprof_rhot_tab, rn * sizeof(rsnap[0]));
            gprof_rhot_n = 0;
            os_unfair_lock_unlock(&gprof_hot_lock);
            u64 top_c = (st >= 3) ? 12 : 6;
            // Selection-sort top compute & top 5 render buckets.
            for (u64 i = 0; i < cn && i < top_c; i++) {
                u64 best = i;
                for (u64 j = i + 1; j < cn; j++) if (csnap[j].ticks > csnap[best].ticks) best = j;
                if (best != i) { struct gprof_chot tmp = csnap[i]; csnap[i] = csnap[best]; csnap[best] = tmp; }
            }
            for (u64 i = 0; i < rn && i < 5; i++) {
                u64 best = i;
                for (u64 j = i + 1; j < rn; j++) if (rsnap[j].ticks > rsnap[best].ticks) best = j;
                if (best != i) { struct gprof_rhot tmp = rsnap[i]; rsnap[i] = rsnap[best]; rsnap[best] = tmp; }
            }
            fprintf(stderr, "palmera_metal: gpu_hot/frame: comp=[");
            for (u64 i = 0; i < cn && i < top_c; i++) {
                if (i) fprintf(stderr, " ");
                if (csnap[i].cpipe == ~0ull) {
                    fprintf(stderr, "multi:%.2fms(%.1f)", csnap[i].ticks * to_ms, csnap[i].encs / f);
                } else {
                    u64 h = 0; uint32_t dl = 0; uint16_t tx = 0, ty = 0, tz = 0;
                    os_unfair_lock_lock(&gprof_hot_lock);
                    for (u64 m = 0; m < gprof_cmeta_n; m++) {
                        if (gprof_cmeta_tab[m].handle == csnap[i].cpipe) {
                            h = gprof_cmeta_tab[m].hash; dl = gprof_cmeta_tab[m].dxil_len;
                            tx = gprof_cmeta_tab[m].tx; ty = gprof_cmeta_tab[m].ty; tz = gprof_cmeta_tab[m].tz;
                            break;
                        }
                    }
                    os_unfair_lock_unlock(&gprof_hot_lock);
                    fprintf(stderr, "%08llx(%ux%ux%u,%uB):%.2fms(%.1f)",
                            h & 0xffffffffull, tx, ty, tz, dl, csnap[i].ticks * to_ms, csnap[i].encs / f);
                }
            }
            fprintf(stderr, "] rend=[");
            for (u64 i = 0; i < rn && i < 5; i++) {
                if (i) fprintf(stderr, " ");
                fprintf(stderr, "%ux%u%c:%.2fms(%.1f)",
                        rsnap[i].w, rsnap[i].h, rsnap[i].depth_only ? 'd' : 'c',
                        rsnap[i].ticks * to_ms, rsnap[i].encs / f);
            }
            fprintf(stderr, "]\n");
        }
        gprof_cal_wall_ns = w1;
        gprof_cal_gpu = g1;
    }
    memset(&gstats, 0, sizeof(gstats));
    gstats.last_report_ns = now;
}

#define SAY(field, ...) snprintf(field, sizeof(field), __VA_ARGS__)
#define OBJ(handle) ((__bridge id)(void *)(uintptr_t)(handle))

static u64 hand_out(id object) { return (u64)(uintptr_t)(__bridge_retained void *)object; }

static u64 host_mem_bytes, host_wire_limit_bytes;
static _Atomic u64 wrap_refused_total;
static _Atomic int os_mem_pressure_level; // 0 = normal, 1 = warn, 2 = critical
static _Atomic int mem_pressure_trim_needed;
static dispatch_source_t mem_pressure_source;
static id<NSObject> app_nap_activity;

static int mem_pressure_level(void)
{
    return atomic_load_explicit(&os_mem_pressure_level, memory_order_relaxed);
}

// Unified-memory tier (0 = low <=24 GiB, 1 = mid 25..48 GiB, 2 = high >48 GiB).
// Honors `PALMERA_MEM_TIER=low|mid|high` and legacy `PALMERA_METAL_LOW_RAM=1|0`.
static int mem_tier(void)
{
    static int cached = -1;
    if (cached < 0) {
        const char *mt = getenv("PALMERA_MEM_TIER");
        if (mt && mt[0]) {
            if (strcasecmp(mt, "low") == 0 || strcmp(mt, "0") == 0) { cached = 0; return cached; }
            if (strcasecmp(mt, "mid") == 0 || strcasecmp(mt, "medium") == 0 || strcmp(mt, "1") == 0) { cached = 1; return cached; }
            if (strcasecmp(mt, "high") == 0 || strcmp(mt, "2") == 0) { cached = 2; return cached; }
        }
        const char *e = getenv("PALMERA_METAL_LOW_RAM");
        if (e && e[0]) {
            if (strcmp(e, "1") == 0 || strcasecmp(e, "on") == 0 || strcasecmp(e, "true") == 0) {
                cached = 0;
                return cached;
            }
            if (strcmp(e, "0") == 0 || strcasecmp(e, "off") == 0 || strcasecmp(e, "false") == 0) {
                cached = 2;
                return cached;
            }
        }
        u64 mem = host_mem_bytes;
        if (mem == 0) mem = (u64)[NSProcessInfo processInfo].physicalMemory;
        u64 ws = device ? (u64)device.recommendedMaxWorkingSetSize : 0;
        if (mem > 0 || ws > 0) {
            if ((mem > 0 && mem <= (24ull << 30)) || (ws > 0 && ws <= (18ull << 30))) {
                cached = 0;
            } else if ((mem > 0 && mem <= (48ull << 30)) || (ws > 0 && ws <= (36ull << 30))) {
                cached = 1;
            } else {
                cached = 2;
            }
        } else {
            return 2;
        }
    }
    return cached;
}

// Compact RAM profile for 16–24 GiB Macs, `PALMERA_MEM_TIER=low`, or active
// macOS WARN/CRITICAL memory pressure: tighter idle archive/IR/ring unload
// timers, smaller heap slabs, and zero empty-heap retention.
static int low_ram_mode(void)
{
    return (mem_tier() == 0) || (mem_pressure_level() >= 1);
}

// Scoped per-process App Nap suppression (never touches global NSAppSleepDisabled).
// Default ON once a presentation window attaches (disable with PALMERA_NO_APPNAP=0);
// also activates in init() when PALMERA_NO_APPNAP=1 is set explicitly.
static void app_nap_suppress(int from_init)
{
    const char *e = getenv("PALMERA_NO_APPNAP");
    if (e && (strcmp(e, "0") == 0 || strcasecmp(e, "off") == 0 || strcasecmp(e, "false") == 0))
        return;
    if (from_init && (!e || !e[0])) return;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        NSActivityOptions opts = NSActivityUserInitiatedAllowingIdleSystemSleep | NSActivityLatencyCritical;
        app_nap_activity = [[NSProcessInfo processInfo] beginActivityWithOptions:opts
                                                                          reason:@"Palmera Metal GPU rendering"];
        if (app_nap_activity) {
            fprintf(stderr, "palmera_metal: App Nap suppressed for this process "
                    "(NSActivityUserInitiatedAllowingIdleSystemSleep | NSActivityLatencyCritical)\n");
        }
    });
}

static void os_health_init(void)
{
    size_t sz = sizeof(host_mem_bytes);
    if (sysctlbyname("hw.memsize", &host_mem_bytes, &sz, NULL, 0) != 0) host_mem_bytes = 0;
    if (host_mem_bytes == 0) host_mem_bytes = (u64)[NSProcessInfo processInfo].physicalMemory;
    sz = sizeof(host_wire_limit_bytes);
    if (sysctlbyname("vm.global_user_wire_limit", &host_wire_limit_bytes, &sz, NULL, 0) != 0) host_wire_limit_bytes = 0;

    u64 ws = device ? (u64)device.recommendedMaxWorkingSetSize : 0;
    if (ws > 0 && host_wire_limit_bytes > 0 && host_wire_limit_bytes < ws) {
        fprintf(stderr,
                "palmera_metal: WARNING: vm.global_user_wire_limit is %.1f GiB "
                "(RAM %.1f GiB, Metal working set %.1f GiB) — GPU evictions "
                "may cause submission stalls\n",
                host_wire_limit_bytes / 1073741824.0,
                host_mem_bytes / 1073741824.0,
                ws / 1073741824.0);
    }
    // Observe macOS unified-memory pressure (NORMAL / WARN / CRITICAL) so
    // 16–24 GiB MacBooks immediately drop idle binary archives, IR cache,
    // empty heaps, and malloc arenas before jetsam/swapping stalls frames.
    if (!mem_pressure_source) {
        unsigned long mask = DISPATCH_MEMORYPRESSURE_NORMAL
            | DISPATCH_MEMORYPRESSURE_WARN
            | DISPATCH_MEMORYPRESSURE_CRITICAL;
        mem_pressure_source = dispatch_source_create(
            DISPATCH_SOURCE_TYPE_MEMORYPRESSURE, 0, mask,
            dispatch_get_global_queue(QOS_CLASS_UTILITY, 0));
        if (mem_pressure_source) {
            dispatch_source_set_event_handler(mem_pressure_source, ^{
                unsigned long flags = dispatch_source_get_data(mem_pressure_source);
                int level = 0;
                if (flags & DISPATCH_MEMORYPRESSURE_CRITICAL) level = 2;
                else if (flags & DISPATCH_MEMORYPRESSURE_WARN) level = 1;
                int prev = atomic_exchange_explicit(&os_mem_pressure_level, level, memory_order_acq_rel);
                if (level >= 1) {
                    atomic_store_explicit(&mem_pressure_trim_needed, 1, memory_order_release);
                    archive_trim_pressure_async(level);
                }
                if (level != prev && (level >= 1 || prev >= 1)) {
                    fprintf(stderr, "palmera_metal: memory pressure %s (device=%.2f GiB / ws=%.1f GiB)\n",
                            level == 2 ? "CRITICAL" : (level == 1 ? "WARN" : "NORMAL"),
                            device ? device.currentAllocatedSize / 1073741824.0 : 0.0,
                            device ? device.recommendedMaxWorkingSetSize / 1073741824.0 : 0.0);
                }
            });
            dispatch_resume(mem_pressure_source);
        }
    }
    (void)mem_tier();
    app_nap_suppress(1);
}

// GPU memory and residency summary, reported on GPU errors and refused wraps.
static void say_memory(const char *when)
{
    os_unfair_lock_lock(&residency_lock);
    u64 resident = (residency ? residency.allocatedSize : 0)
        + (residency_wraps ? residency_wraps.allocatedSize : 0)
        + (residency_recent ? residency_recent.allocatedSize : 0);
    u64 count = (residency ? residency.allocationCount : 0)
        + (residency_wraps ? residency_wraps.allocationCount : 0)
        + (residency_recent ? residency_recent.allocationCount : 0);
    os_unfair_lock_unlock(&residency_lock);
    u64 refused = atomic_load(&wrap_refused_total);
    fprintf(stderr,
            "palmera_metal: memory at %s: device %.1f GiB allocated of %.1f GiB working set"
            " (wire_limit %.1f GiB); residency set %.1f GiB in %llu allocations; refused_wraps=%llu\n",
            when, device.currentAllocatedSize / 1073741824.0, device.recommendedMaxWorkingSetSize / 1073741824.0,
            host_wire_limit_bytes / 1073741824.0, resident / 1073741824.0, count, refused);
}

static void make_resident(id<MTLAllocation> allocation)
{
    os_unfair_lock_lock(&residency_lock);
    [residency addAllocation:allocation];
    residency_added = 1;
    atomic_store_explicit(&residency_any_added, 1, memory_order_release);
    os_unfair_lock_unlock(&residency_lock);
}

static void make_resident_wrap(id<MTLAllocation> allocation)
{
    os_unfair_lock_lock(&residency_lock);
    [residency_recent addAllocation:allocation];
    residency_recent_added = 1;
    atomic_store_explicit(&residency_any_added, 1, memory_order_release);
    os_unfair_lock_unlock(&residency_lock);
}

static void unmake_resident_wrap(id<MTLAllocation> allocation, u64 sz)
{
    os_unfair_lock_lock(&residency_lock);
    if (residency_recent && [residency_recent containsAllocation:allocation]) {
        [residency_recent removeAllocation:allocation];
        residency_recent_removed++;
        residency_recent_removed_bytes += sz;
    } else if (residency_wraps) {
        [residency_wraps removeAllocation:allocation];
        residency_wraps_removed++;
        residency_wraps_removed_bytes += sz;
    }
    os_unfair_lock_unlock(&residency_lock);
}

static void make_resident_fg(id<MTLAllocation> allocation)
{
    if (!residency_fg) { make_resident(allocation); return; }
    os_unfair_lock_lock(&residency_lock);
    [residency_fg addAllocation:allocation];
    residency_fg_added = 1;
    atomic_store_explicit(&residency_fg_dirty, 1, memory_order_release);
    os_unfair_lock_unlock(&residency_lock);
}

static void unmake_resident_fg(id<MTLAllocation> allocation)
{
    if (!residency_fg) {
        os_unfair_lock_lock(&residency_lock);
        [residency removeAllocation:allocation];
        residency_removed++;
        os_unfair_lock_unlock(&residency_lock);
        return;
    }
    os_unfair_lock_lock(&residency_lock);
    [residency_fg removeAllocation:allocation];
    residency_fg_added = 1;
    atomic_store_explicit(&residency_fg_dirty, 1, memory_order_release);
    os_unfair_lock_unlock(&residency_lock);
}

static void commit_residency_added(int measure, u64 *cnt_out, u64 *ns_out);

static void commit_residency_fg(void)
{
    if (!residency_fg) { commit_residency_added(0, NULL, NULL); return; }
    if (!atomic_load_explicit(&residency_fg_dirty, memory_order_acquire)) return;
    os_unfair_lock_lock(&residency_lock);
    if (residency_fg_added) {
        [residency_fg commit];
        residency_fg_added = 0;
    }
    atomic_store_explicit(&residency_fg_dirty, 0, memory_order_release);
    os_unfair_lock_unlock(&residency_lock);
}

static void commit_residency_added(int measure, u64 *cnt_out, u64 *ns_out)
{
    if (!atomic_load_explicit(&residency_any_added, memory_order_acquire)) return;
    os_unfair_lock_lock(&residency_lock);
    if (residency_added || residency_wraps_added || residency_recent_added) {
        u64 r0 = measure ? now_ns() : 0;
        u64 n = 0;
        if (residency_added) {
            [residency commit];
            residency_added = 0;
            residency_removed = 0;
            residency_removed_bytes = 0;
            n++;
        }
        if (residency_wraps_added) {
            [residency_wraps commit];
            residency_wraps_added = 0;
            residency_wraps_removed = 0;
            residency_wraps_removed_bytes = 0;
            n++;
        }
        if (residency_recent_added) {
            [residency_recent commit];
            residency_recent_added = 0;
            residency_recent_removed = 0;
            residency_recent_removed_bytes = 0;
            n++;
        }
        atomic_store_explicit(&residency_any_added, 0, memory_order_release);
        if (measure) {
            if (ns_out) *ns_out += now_ns() - r0;
            if (cnt_out) *cnt_out += n;
        }
    } else {
        atomic_store_explicit(&residency_any_added, 0, memory_order_release);
    }
    os_unfair_lock_unlock(&residency_lock);
}

static void prune_empty_tex_heaps(void);
static void trim_submit_rings_locked(u64 frame);
static u64 present_frame_seq;

static void maintain_residency_on_present(u64 frame)
{
    present_frame_seq = frame;
    int low = low_ram_mode();
    int pressure_trim = atomic_exchange_explicit(&mem_pressure_trim_needed, 0, memory_order_acq_rel);
    u64 hr = atomic_load_explicit(&heap_releases, memory_order_relaxed);
    if (pressure_trim || (hr != heap_releases_pruned && (frame & (low ? 3ull : 15ull)) == 0)) {
        heap_releases_pruned = hr;
        prune_empty_tex_heaps();
    }
    if (pressure_trim || (frame & (low ? 31ull : 63ull)) == 0) {
        trim_submit_rings_locked(frame);
    }
    if ((frame & (low ? 63ull : 127ull)) == 0) {
        archive_trim_maybe_async();
    }
    u64 byte_thresh = low ? (8ull << 20) : (16ull << 20);
    os_unfair_lock_lock(&residency_lock);
    u64 r0 = stats_enabled() ? now_ns() : 0;
    u64 n = 0;
    if ((pressure_trim && residency_removed > 0) || residency_removed >= 4 || residency_removed_bytes >= byte_thresh
        || (residency_removed > 0 && (frame & 31) == 0)) {
        [residency commit];
        residency_added = 0;
        residency_removed = 0;
        residency_removed_bytes = 0;
        n++;
    }
    if (residency_recent && residency_recent.allocationCount >= 256 && (frame & 255) == 0) {
        NSArray<id<MTLAllocation>> *all = residency_recent.allAllocations;
        if (all.count > 0) {
            for (id<MTLAllocation> al in all) [residency_wraps addAllocation:al];
            [residency_wraps commit];
            residency_wraps_added = 0;
            residency_wraps_removed = 0;
            residency_wraps_removed_bytes = 0;
            for (id<MTLAllocation> al in all) [residency_recent removeAllocation:al];
            [residency_recent commit];
            residency_recent_added = 0;
            residency_recent_removed = 0;
            residency_recent_removed_bytes = 0;
            n += 2;
        }
    } else if (residency_recent_removed >= 32 || residency_recent_removed_bytes >= byte_thresh
               || (residency_recent_removed > 0 && (frame & 31) == 0)) {
        [residency_recent commit];
        residency_recent_added = 0;
        residency_recent_removed = 0;
        residency_recent_removed_bytes = 0;
        n++;
    }
    if (residency_wraps_removed >= 64 || residency_wraps_removed_bytes >= byte_thresh
        || (residency_wraps_removed > 0 && (frame & 63) == 0)) {
        [residency_wraps commit];
        residency_wraps_added = 0;
        residency_wraps_removed = 0;
        residency_wraps_removed_bytes = 0;
        n++;
    }
    if (n > 0 && stats_enabled()) {
        gstats.res_commits += n;
        gstats.res_commit_ns += now_ns() - r0;
    }
    os_unfair_lock_unlock(&residency_lock);
}

// Queue-attached 3-tier MTLResidencySet default (avoids per-CB attachment
// overhead now that dynamic wraps commit into the small `residency_recent`
// tier; set PALMERA_METAL_PER_CB_RESIDENCY=1 to restore per-CB mode).
static int per_cb_residency = 0;
static inline void attach_residency(id<MTLCommandBuffer> cb)
{
    if (per_cb_residency && cb) {
        if (residency) [cb useResidencySet:residency];
        if (residency_wraps) [cb useResidencySet:residency_wraps];
        if (residency_recent) [cb useResidencySet:residency_recent];
        if (residency_fg) [cb useResidencySet:residency_fg];
    }
}

static void mfx_fg_init(void);

// 0: the device, its queue, the completion event and the residency set,
// made once. `completion` and `errors` are PE words this library writes.
struct init_args { u64 abi, ok, completion, errors, gpu_ns, max_buffer, working_set, unified, max_samplers; char cache[1024]; char name[64]; char err[128]; };
static NTSTATUS init(void *p)
{
    struct init_args *a = p;
    @autoreleasepool {
        if (a->abi != ABI) {
            SAY(a->err, "the library has ABI %d and the caller %llu: rebuild both", ABI, a->abi);
            a->abi = ABI;
            return 0;
        }
        if (!device) {
            device = MTLCreateSystemDefaultDevice();
            queue = [device newCommandQueueWithMaxCommandBufferCount:256];
            event = [device newSharedEvent];
            fence = [device newFence];
            fg_fence = [device newFence];
            int rf_ok = 1;
            for (int i = 0; i < RFENCE_POOL; i++) {
                rfences[i] = [device newFence];
                if (!rfences[i]) rf_ok = 0;
            }
            (void)rf_ok;
            MTLResidencySetDescriptor *rd = [MTLResidencySetDescriptor new];
            rd.label = @"palmera";
            rd.initialCapacity = 512;
            NSError *e = nil;
            const char *pcbr = getenv("PALMERA_METAL_PER_CB_RESIDENCY");
            if (pcbr && pcbr[0] == '1' && pcbr[1] == '\0') per_cb_residency = 1;
            residency = [device newResidencySetWithDescriptor:rd error:&e];
            MTLResidencySetDescriptor *rdw = [MTLResidencySetDescriptor new];
            rdw.label = @"palmera_wraps";
            rdw.initialCapacity = 2048;
            residency_wraps = [device newResidencySetWithDescriptor:rdw error:&e];
            MTLResidencySetDescriptor *rdr = [MTLResidencySetDescriptor new];
            rdr.label = @"palmera_recent";
            rdr.initialCapacity = 256;
            residency_recent = [device newResidencySetWithDescriptor:rdr error:&e];
            MTLResidencySetDescriptor *rdf = [MTLResidencySetDescriptor new];
            rdf.label = @"palmera_fg";
            rdf.initialCapacity = 16;
            residency_fg = [device newResidencySetWithDescriptor:rdf error:&e];
            if (residency && residency_wraps && residency_recent) {
                [residency requestResidency];
                [residency_wraps requestResidency];
                [residency_recent requestResidency];
                if (residency_fg) [residency_fg requestResidency];
                if (!per_cb_residency) {
                    [queue addResidencySet:residency];
                    [queue addResidencySet:residency_wraps];
                    [queue addResidencySet:residency_recent];
                    if (residency_fg) [queue addResidencySet:residency_fg];
                }
            }
            os_health_init();
            init_cache(a->cache);
            mfx_fg_init();
        }
        if (!device || !queue || !event || !fence || !residency || !residency_wraps || !residency_recent) {
            SAY(a->err, "no Metal device, queue, event or residency set");
            return 0;
        }
        completion_word = (_Atomic u64 *)(uintptr_t)a->completion;
        error_word = (_Atomic u64 *)(uintptr_t)a->errors;
        gpu_word = (_Atomic u64 *)(uintptr_t)a->gpu_ns;
        a->max_buffer = device.maxBufferLength;
        a->working_set = device.recommendedMaxWorkingSetSize;
        a->unified = device.hasUnifiedMemory;
        a->max_samplers = device.maxArgumentBufferSamplerCount;
        strncpy(a->name, device.name.UTF8String, sizeof(a->name) - 1);
        a->ok = 1;
    }
    return 0;
}

// 1: nothing; the cost of a call.
static NTSTATUS nop(void *p)
{
    (void)p;
    return 0;
}

// winemac's table for D3DMetal (winemac.drv/d3dmetal.c): its first ten
// entries. client_cocoa_view is at offset 24 of the window data.
struct macdrv_functions {
    void (*init_display_devices)(int);
    void *(*get_win_data)(void *hwnd);
    void (*release_win_data)(void *data);
    void *(*get_cocoa_window)(void *hwnd, int require_on_screen);
    void *(*create_metal_device)(void);
    void (*release_metal_device)(void *device);
    void *(*view_create_metal_view)(void *view, void *device);
    void *(*view_get_metal_layer)(void *metal_view);
    void (*view_release_metal_view)(void *metal_view);
    void (*on_main_thread)(dispatch_block_t block);
};
static struct macdrv_functions *macdrv;
static CAMetalLayer *layer;
static void *metal_view;
static int mfx_fg_enabled;
static _Atomic int display_max_fps = 60;

// kDisplayModeNativeFlag from IOKit/graphics/IOGraphicsTypes.h.
static const uint32_t PALMERA_DISPLAY_MODE_NATIVE_FLAG = 0x02000000u;

// Physical pixels per logical point for `screen`, capped at `backing`.
// On scaled HiDPI displays (e.g. a 3440x1440 panel at "Looks like 2752x1152"
// with backingScaleFactor 2.0, whose virtual backing store is 5504x2304), this
// caps the Metal drawable 1:1 to the physical panel instead of supersampling
// beyond what the display can show.
static CGFloat native_screen_scale(NSScreen *screen, CGFloat backing)
{
    if (!screen || backing <= 1.0) return backing;
    NSNumber *num = screen.deviceDescription[@"NSScreenNumber"];
    if (![num isKindOfClass:[NSNumber class]]) return backing;
    CGDirectDisplayID display_id = (CGDirectDisplayID)[num unsignedIntValue];
    CGSize frame_pts = screen.frame.size;
    if (frame_pts.width < 1.0 || frame_pts.height < 1.0) return backing;

    static CGDirectDisplayID cached_id;
    static CGSize cached_pts;
    static CGFloat cached_backing, cached_scale;
    if (cached_id == display_id
        && CGSizeEqualToSize(cached_pts, frame_pts)
        && cached_backing == backing
        && cached_scale > 0.0)
        return cached_scale;

    size_t native_w = 0, native_h = 0;
    NSDictionary *opts = @{ (__bridge id)kCGDisplayShowDuplicateLowResolutionModes: @YES };
    CFArrayRef modes = CGDisplayCopyAllDisplayModes(display_id, (__bridge CFDictionaryRef)opts);
    if (modes) {
        CFIndex count = CFArrayGetCount(modes);
        for (CFIndex i = 0; i < count; i++) {
            CGDisplayModeRef mode = (CGDisplayModeRef)CFArrayGetValueAtIndex(modes, i);
            if ((CGDisplayModeGetIOFlags(mode) & PALMERA_DISPLAY_MODE_NATIVE_FLAG) == 0)
                continue;
            size_t pw = CGDisplayModeGetPixelWidth(mode);
            size_t ph = CGDisplayModeGetPixelHeight(mode);
            if (pw * ph > native_w * native_h) {
                native_w = pw;
                native_h = ph;
            }
        }
        CFRelease(modes);
    }

    CGFloat scale = backing;
    if (native_w > 0 && native_h > 0) {
        if ((frame_pts.width > frame_pts.height) != (native_w > native_h)) {
            size_t tmp = native_w;
            native_w = native_h;
            native_h = tmp;
        }
        CGFloat sx = (CGFloat)native_w / frame_pts.width;
        CGFloat sy = (CGFloat)native_h / frame_pts.height;
        CGFloat native_scale = sx < sy ? sx : sy;
        if (native_scale > 0.0 && native_scale < scale)
            scale = native_scale;
    }
    cached_id = display_id;
    cached_pts = frame_pts;
    cached_backing = backing;
    cached_scale = scale;
    return scale;
}

// The pixel scale of the screen the layer's window is on, on the main thread.
// winemac leaves the Metal layer at scale 1, so by default we match the
// display's physical pixels (1:1 with the panel, capped below macOS's virtual
// HiDPI backing store on scaled displays). PALMERA_METAL_RETINA=0 keeps the
// layer's own scale (1x logical points); PALMERA_METAL_RETINA=backing uses the
// un-capped window backingScaleFactor.
static CGFloat window_scale(void)
{
    static int mode = -1; // 0 = keep (1x), 1 = native 1:1 (default), 2 = raw backing
    if (mode < 0) {
        const char *v = getenv("PALMERA_METAL_RETINA");
        if (v && !strcmp(v, "0")) mode = 0;
        else if (v && !strcmp(v, "backing")) mode = 2;
        else mode = 1;
    }
    NSView *view = (__bridge NSView *)metal_view;
    NSWindow *window = [view isKindOfClass:[NSView class]] ? view.window : nil;
    NSScreen *screen = (window && window.screen) ? window.screen : NSScreen.mainScreen;
    if (screen && [screen respondsToSelector:@selector(maximumFramesPerSecond)]) {
        NSInteger fps = screen.maximumFramesPerSecond;
        if (fps >= 24 && fps <= 240)
            atomic_store_explicit(&display_max_fps, (int)fps, memory_order_relaxed);
    }
    if (mode == 0) return layer.contentsScale;
    CGFloat backing = window ? window.backingScaleFactor : (screen ? screen.backingScaleFactor : 1.0);
    if (backing < 1.0) return layer.contentsScale;
    CGFloat scale = (mode == 2) ? backing : native_screen_scale(screen, backing);
    return scale > 0.0 ? scale : layer.contentsScale;
}

// The layer's size in pixels from its bounds and its window's scale, on the
// main thread; set as its drawable size when it differs (the window was
// resized or moved to a screen of another scale).
static CGSize fit_layer(void)
{
    __block CGSize size;
    macdrv->on_main_thread(^{
        if (layer.maximumDrawableCount < 3)
            layer.maximumDrawableCount = 3;
        static int vsync_cfg = -1;
        if (vsync_cfg < 0) {
            const char *vs = getenv("PALMERA_METAL_VSYNC");
            vsync_cfg = (vs && (strcmp(vs, "0") == 0 || strcasecmp(vs, "off") == 0 || strcasecmp(vs, "false") == 0)) ? 0 : 1;
        }
        if (layer.displaySyncEnabled != (vsync_cfg != 0))
            layer.displaySyncEnabled = (vsync_cfg != 0);
        CGSize points = layer.bounds.size;
        CGFloat scale = window_scale();
        if (layer.contentsScale != scale) layer.contentsScale = scale;
        CGSize pixels = CGSizeMake(floor(points.width * scale + 0.5), floor(points.height * scale + 0.5));
        if (pixels.width >= 1 && pixels.height >= 1 && !CGSizeEqualToSize(pixels, layer.drawableSize))
            layer.drawableSize = pixels;
        size = layer.drawableSize;
    });
    return size;
}

// Native AppKit relative mouse-look capture (`PALMERA_MOUSE_PAD`, on unless 0):
// clicking inside the game window hides the cursor and disassociates cursor
// position so `event.deltaX/deltaY` deliver true sub-pixel relative motion
// without screen-edge clamping; Esc, F8, or losing window focus releases it.
static os_unfair_lock mouse_lock = OS_UNFAIR_LOCK_INIT;
static double mouse_dx, mouse_dy, mouse_scroll_y;
static uint32_t mouse_held, mouse_pressed;
static int mouse_captured, mouse_cursor_hidden, mouse_monitor_installed;
static __weak NSWindow *mouse_window;

static int mouse_pad_enabled(void)
{
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("PALMERA_MOUSE_PAD");
        on = !(v && (!strcmp(v, "0") || !strcmp(v, "off") || !strcmp(v, "false")));
    }
    return on;
}

static void set_mouse_captured_main(int on)
{
    if (on && !mouse_captured) {
        mouse_captured = 1;
        CGAssociateMouseAndMouseCursorPosition(false);
        if (!mouse_cursor_hidden) {
            [NSCursor hide];
            mouse_cursor_hidden = 1;
        }
    } else if (!on && mouse_captured) {
        mouse_captured = 0;
        CGAssociateMouseAndMouseCursorPosition(true);
        if (mouse_cursor_hidden) {
            [NSCursor unhide];
            mouse_cursor_hidden = 0;
        }
        os_unfair_lock_lock(&mouse_lock);
        mouse_dx = 0.0;
        mouse_dy = 0.0;
        mouse_scroll_y = 0.0;
        mouse_held = 0;
        mouse_pressed = 0;
        os_unfair_lock_unlock(&mouse_lock);
    }
}

static void install_mouse_monitor_main(void)
{
    if (mouse_monitor_installed) return;
    mouse_monitor_installed = 1;
    NSView *view = (__bridge NSView *)metal_view;
    NSWindow *win = [view isKindOfClass:[NSView class]] ? view.window : nil;
    mouse_window = win;
    NSNotificationCenter *nc = [NSNotificationCenter defaultCenter];
    [nc addObserverForName:NSApplicationDidResignActiveNotification
                    object:nil
                     queue:[NSOperationQueue mainQueue]
                usingBlock:^(__unused NSNotification *note) {
                    set_mouse_captured_main(0);
                }];
    if (win) {
        [nc addObserverForName:NSWindowDidResignKeyNotification
                        object:win
                         queue:[NSOperationQueue mainQueue]
                    usingBlock:^(__unused NSNotification *note) {
                        set_mouse_captured_main(0);
                    }];
    }
    NSEventMask mask = NSEventMaskMouseMoved
        | NSEventMaskLeftMouseDragged
        | NSEventMaskRightMouseDragged
        | NSEventMaskOtherMouseDragged
        | NSEventMaskLeftMouseDown
        | NSEventMaskLeftMouseUp
        | NSEventMaskRightMouseDown
        | NSEventMaskRightMouseUp
        | NSEventMaskScrollWheel
        | NSEventMaskKeyDown;
    [NSEvent addLocalMonitorForEventsMatchingMask:mask handler:^NSEvent *(NSEvent *event) {
        if (!mouse_pad_enabled()) return event;
        NSWindow *gw = mouse_window;
        if (!gw && metal_view) {
            NSView *v = (__bridge NSView *)metal_view;
            if ([v isKindOfClass:[NSView class]]) {
                gw = v.window;
                mouse_window = gw;
            }
        }
        NSEventType type = event.type;
        if (type == NSEventTypeKeyDown) {
            unsigned short kc = event.keyCode;
            if (kc == 53) { // Escape releases capture
                if (mouse_captured) set_mouse_captured_main(0);
            } else if (kc == 100) { // F8 toggles capture
                if (mouse_captured) {
                    set_mouse_captured_main(0);
                } else if (gw && gw.isKeyWindow && NSApp.isActive) {
                    set_mouse_captured_main(1);
                }
            }
            return event;
        }
        if (type == NSEventTypeLeftMouseUp) {
            os_unfair_lock_lock(&mouse_lock);
            mouse_held &= ~1u;
            os_unfair_lock_unlock(&mouse_lock);
            return event;
        }
        if (type == NSEventTypeRightMouseUp) {
            os_unfair_lock_lock(&mouse_lock);
            mouse_held &= ~2u;
            os_unfair_lock_unlock(&mouse_lock);
            return event;
        }
        if (type == NSEventTypeLeftMouseDown) {
            if (mouse_captured) {
                os_unfair_lock_lock(&mouse_lock);
                mouse_held |= 1u;
                mouse_pressed |= 1u;
                os_unfair_lock_unlock(&mouse_lock);
            } else if (gw && event.window == gw && gw.isKeyWindow && NSApp.isActive) {
                NSView *cv = gw.contentView;
                NSPoint pt = cv ? [cv convertPoint:event.locationInWindow fromView:nil] : NSZeroPoint;
                if (cv && NSPointInRect(pt, cv.bounds)) {
                    set_mouse_captured_main(1);
                }
            }
            return event;
        }
        if (type == NSEventTypeRightMouseDown) {
            if (mouse_captured) {
                os_unfair_lock_lock(&mouse_lock);
                mouse_held |= 2u;
                mouse_pressed |= 2u;
                os_unfair_lock_unlock(&mouse_lock);
            }
            return event;
        }
        if (!mouse_captured) return event;
        if (gw && (!gw.isKeyWindow || !NSApp.isActive)) {
            set_mouse_captured_main(0);
            return event;
        }
        if (type == NSEventTypeScrollWheel) {
            if (event.momentumPhase == NSEventPhaseNone) {
                double sy = event.scrollingDeltaY;
                if (isfinite(sy) && sy != 0.0) {
                    os_unfair_lock_lock(&mouse_lock);
                    mouse_scroll_y += sy;
                    os_unfair_lock_unlock(&mouse_lock);
                }
            }
            return event;
        }
        double dx = event.deltaX;
        double dy = event.deltaY;
        if (isfinite(dx) && isfinite(dy) && (dx != 0.0 || dy != 0.0)) {
            os_unfair_lock_lock(&mouse_lock);
            mouse_dx += dx;
            mouse_dy += dy;
            os_unfair_lock_unlock(&mouse_lock);
        }
        return event;
    }];
}

// 2: a Metal layer on window `hwnd`'s client area, through winemac.
struct layer_args { u64 hwnd, ok, width, height; char err[128]; };
static NTSTATUS make_layer(void *p)
{
    struct layer_args *a = p;
    @autoreleasepool {
        if (!device) {
            SAY(a->err, "no device yet");
            return 0;
        }
        if (!macdrv) macdrv = dlsym(RTLD_DEFAULT, "macdrv_functions");
        if (!macdrv) {
            SAY(a->err, "winemac's macdrv_functions not found");
            return 0;
        }
        if (!layer) {
            void *data = macdrv->get_win_data((void *)a->hwnd);
            if (!data) {
                SAY(a->err, "no winemac data for the window");
                return 0;
            }
            void *view = *(void **)((char *)data + 24);
            metal_view = view ? macdrv->view_create_metal_view(view, (__bridge void *)device) : NULL;
            layer = metal_view ? (__bridge CAMetalLayer *)macdrv->view_get_metal_layer(metal_view) : nil;
            macdrv->release_win_data(data);
            if (!layer) {
                SAY(a->err, view ? "no Metal layer on the window's view" : "the window has no view yet");
                return 0;
            }
            macdrv->on_main_thread(^{
                layer.pixelFormat = MTLPixelFormatBGRA8Unorm;
                install_mouse_monitor_main();
            });
            app_nap_suppress(0);
        }
        CGSize size = fit_layer();
        a->width = size.width;
        a->height = size.height;
        a->ok = 1;
    }
    return 0;
}

// The present pass: a full-screen triangle that samples the plane at the
// nearest texel centre for each drawable pixel (composite.rs's rule), plus
// an optional live FPS HUD pill (disable with PALMERA_METAL_FPS_OVERLAY=0).
static id<MTLRenderPipelineState> present_pipeline, overlay_pipeline, fps_hud_pipeline;
struct fps_hud_uniform {
    float rect[4];
    float inv_target[4];
    float color[4];
    uint32_t count0, fps_chars, count1, pad1;
    uint8_t chars[64];
};
static NSString *const PRESENT_SOURCE = @
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "struct V { float4 position [[position]]; float2 uv; };\n"
    "vertex V present_vertex(uint id [[vertex_id]]) {\n"
    "    float2 uv = float2((id << 1) & 2, id & 2);\n"
    "    V v; v.position = float4(uv * float2(2, -2) + float2(-1, 1), 0, 1); v.uv = uv; return v;\n"
    "}\n"
    "fragment float4 present_fragment(V v [[stage_in]], texture2d<float> plane [[texture(0)]]) {\n"
    "    constexpr sampler s(coord::normalized, address::clamp_to_edge, filter::linear);\n"
    "    return float4(plane.sample(s, v.uv).rgb, 1);\n"
    "}\n"
    "fragment float4 overlay_fragment(V v [[stage_in]], texture2d<float> plane [[texture(0)]]) {\n"
    "    constexpr sampler s(coord::normalized, address::clamp_to_edge, filter::linear);\n"
    "    return plane.sample(s, v.uv);\n"
    "}\n"
    "struct FpsHud {\n"
    "    float4 rect;\n"
    "    float4 inv_target;\n"
    "    float4 color;\n"
    "    uint count0, fps_chars, count1, pad1;\n"
    "    uchar chars[64];\n"
    "};\n"
    "constant uchar kHudGlyphs[26][7] = {\n"
    "    {0x0E,0x11,0x13,0x15,0x19,0x11,0x0E},\n" // 0
    "    {0x04,0x0C,0x04,0x04,0x04,0x04,0x0E},\n" // 1
    "    {0x0E,0x11,0x01,0x06,0x08,0x10,0x1F},\n" // 2
    "    {0x0E,0x11,0x01,0x06,0x01,0x11,0x0E},\n" // 3
    "    {0x02,0x06,0x0A,0x12,0x1F,0x02,0x02},\n" // 4
    "    {0x1F,0x10,0x1E,0x01,0x01,0x11,0x0E},\n" // 5
    "    {0x0E,0x10,0x1E,0x11,0x11,0x11,0x0E},\n" // 6
    "    {0x1F,0x01,0x02,0x04,0x08,0x08,0x08},\n" // 7
    "    {0x0E,0x11,0x11,0x0E,0x11,0x11,0x0E},\n" // 8
    "    {0x0E,0x11,0x11,0x0F,0x01,0x01,0x0E},\n" // 9
    "    {0x00,0x00,0x00,0x00,0x00,0x0C,0x0C},\n" // 10: .
    "    {0x00,0x00,0x00,0x00,0x00,0x00,0x00},\n" // 11: space
    "    {0x1F,0x10,0x10,0x1E,0x10,0x10,0x10},\n" // 12: F
    "    {0x1E,0x11,0x11,0x1E,0x10,0x10,0x10},\n" // 13: P
    "    {0x0F,0x10,0x10,0x0E,0x01,0x01,0x1E},\n" // 14: S
    "    {0x00,0x00,0x1A,0x15,0x15,0x11,0x11},\n" // 15: m
    "    {0x00,0x00,0x0F,0x10,0x0E,0x01,0x1E},\n" // 16: s
    "    {0x00,0x00,0x00,0x1F,0x00,0x00,0x00},\n" // 17: -
    "    {0x00,0x00,0x00,0x04,0x00,0x00,0x00},\n" // 18: dot sep
    "    {0x0E,0x11,0x10,0x10,0x10,0x11,0x0E},\n" // 19: C
    "    {0x11,0x11,0x11,0x11,0x11,0x11,0x0E},\n" // 20: U
    "    {0x18,0x19,0x02,0x04,0x08,0x13,0x03},\n" // 21: %
    "    {0x1E,0x11,0x11,0x1E,0x14,0x12,0x11},\n" // 22: R
    "    {0x0E,0x11,0x11,0x1F,0x11,0x11,0x11},\n" // 23: A
    "    {0x11,0x1B,0x15,0x15,0x11,0x11,0x11},\n" // 24: M
    "    {0x0E,0x11,0x10,0x17,0x11,0x11,0x0F},\n" // 25: G
    "};\n"
    "static inline bool hud_hit(int2 gp, constant FpsHud &h, thread uint &row_out, thread uint &ci_out) {\n"
    "    if (gp.x < 0 || gp.y < 0) return false;\n"
    "    uint row, ry, cnt;\n"
    "    if (gp.y < 7) {\n"
    "        row = 0u; ry = uint(gp.y); cnt = h.count0;\n"
    "    } else if (gp.y >= 10 && gp.y < 17) {\n"
    "        row = 1u; ry = uint(gp.y - 10); cnt = h.count1;\n"
    "    } else {\n"
    "        return false;\n"
    "    }\n"
    "    uint ci = uint(gp.x) / 6u;\n"
    "    uint gx = uint(gp.x) % 6u;\n"
    "    if (ci >= cnt || gx >= 5u) return false;\n"
    "    uchar g = h.chars[row * 32u + ci];\n"
    "    if (g >= 26u) return false;\n"
    "    row_out = row;\n"
    "    ci_out = ci;\n"
    "    return ((kHudGlyphs[g][ry] >> (4u - gx)) & 1u) != 0u;\n"
    "}\n"
    "vertex V fps_hud_vertex(uint id [[vertex_id]], constant FpsHud &h [[buffer(0)]]) {\n"
    "    const float2 c[6] = { float2(0,0), float2(1,0), float2(0,1), float2(1,0), float2(1,1), float2(0,1) };\n"
    "    float2 k = c[id];\n"
    "    float2 px = h.rect.xy + k * h.rect.zw;\n"
    "    float2 ndc = float2(px.x * h.inv_target.x * 2.0 - 1.0, 1.0 - px.y * h.inv_target.y * 2.0);\n"
    "    V o; o.position = float4(ndc, 0.0, 1.0); o.uv = k * h.rect.zw; return o;\n"
    "}\n"
    "fragment float4 fps_hud_fragment(V v [[stage_in]], constant FpsHud &h [[buffer(0)]]) {\n"
    "    float sc = h.inv_target.z;\n"
    "    float radius = 3.5 * sc;\n"
    "    float2 half_sz = h.rect.zw * 0.5;\n"
    "    float2 q = abs(v.uv - half_sz) - (half_sz - radius);\n"
    "    float d = length(max(q, 0.0)) + min(max(q.x, q.y), 0.0) - radius;\n"
    "    if (d > 0.5) discard_fragment();\n"
    "    float edge_a = clamp(0.5 - d, 0.0, 1.0);\n"
    "    float border = smoothstep(-1.5, -0.5, d);\n"
    "    float4 bg = mix(float4(0.05, 0.07, 0.10, 0.76), float4(1.0, 1.0, 1.0, 0.24), border);\n"
    "    bg.a *= edge_a;\n"
    "    int2 gp = int2(floor((v.uv - float2(5.0 * sc, 3.0 * sc)) / sc));\n"
    "    uint row = 0, ci = 0;\n"
    "    if (hud_hit(gp, h, row, ci)) {\n"
    "        float3 fg = (row == 0u) ? ((ci < h.fps_chars) ? h.color.rgb : float3(0.86, 0.90, 0.94)) : float3(0.76, 0.84, 0.92);\n"
    "        return float4(fg, 0.98 * edge_a);\n"
    "    }\n"
    "    uint srow = 0, sci = 0;\n"
    "    if (hud_hit(gp - int2(1, 1), h, srow, sci)) {\n"
    "        return float4(0.0, 0.0, 0.0, 0.85 * edge_a);\n"
    "    }\n"
    "    return bg;\n"
    "}\n";

static int fps_overlay_enabled(void)
{
    static int on = -1;
    if (on < 0) {
        const char *e = getenv("PALMERA_METAL_FPS_OVERLAY");
        on = (!e || strcmp(e, "0") != 0) ? 1 : 0;
    }
    return on;
}

static int present_stretch_enabled(void)
{
    static int on = -1;
    if (on < 0) {
        const char *e = getenv("PALMERA_METAL_STRETCH");
        on = (e && strcmp(e, "1") == 0) ? 1 : 0;
    }
    return on;
}

static uint8_t hud_char_code(char ch)
{
    if (ch >= '0' && ch <= '9') return (uint8_t)(ch - '0');
    switch (ch) {
    case '.': return 10;
    case ' ': return 11;
    case 'F': return 12;
    case 'P': return 13;
    case 'S': return 14;
    case 'm': return 15;
    case 's': return 16;
    case '-': return 17;
    case '|': return 18;
    case 'C': return 19;
    case 'U': return 20;
    case '%': return 21;
    case 'R': return 22;
    case 'A': return 23;
    case 'M': return 24;
    case 'G': return 25;
    default:  return 11;
    }
}

static void fill_fps_hud(struct fps_hud_uniform *hud, float target_w, float target_h, int presented_frames, int fg_active)
{
    static u64 ts[128];
    static uint8_t fw[128];
    static int head = 0, count = 0;
    static double disp_fps = -1.0, disp_ms = -1.0;
    static int disp_fg = 0;
    static double disp_cpu = -1.0, disp_ram_gb = -1.0;
    static u64 last_update = 0, last_sys_update = 0;
    static int have_cpu = 0;
    static u64 prev_active = 0, prev_total = 0;

    u64 now = now_ns();
    if (presented_frames > 0) {
        ts[head] = now;
        fw[head] = (uint8_t)presented_frames;
        head = (head + 1) & 127;
        if (count < 128) count++;
        disp_fg = fg_active ? 1 : 0;

        if (count >= 2 && (last_update == 0 || now - last_update >= 200000000ull)) {
            // Walk back up to ~500 ms (at least 2 samples) and sum presented frames
            // after `oldest` so MetalFX FG interpolated frames are counted accurately.
            int samples = 1;
            int oldest_idx = (head - 1) & 127;
            u64 oldest = ts[oldest_idx];
            u64 sum_frames = fw[oldest_idx];
            for (int i = 1; i < count; i++) {
                int idx = (head - 1 - i) & 127;
                u64 t = ts[idx];
                if (now - t > 500000000ull && samples >= 2) break;
                oldest = t;
                oldest_idx = idx;
                sum_frames += fw[idx];
                samples++;
            }
            u64 total_frames = sum_frames - fw[oldest_idx];
            if (samples >= 2 && now > oldest && total_frames > 0) {
                double dt = (double)(now - oldest) * 1e-9;
                disp_fps = (double)total_frames / dt;
                disp_ms = (disp_fps > 0.01) ? (1000.0 / disp_fps) : 999.9;
                last_update = now;
                if (stats_enabled()) {
                    if (gstats.hud_samples == 0 || disp_fps < gstats.hud_min_fps) gstats.hud_min_fps = disp_fps;
                    gstats.hud_fps_sum += disp_fps;
                    gstats.hud_samples++;
                    if (disp_fps < 10.0) {
                        gstats.hud_dips10++;
                        if (disp_fps < 5.0) gstats.hud_dips5++;
                        fprintf(stderr, "palmera_metal: hud_dip fps=%.1f ms=%.1f (dt=%.0fms frames=%llu)\n",
                                disp_fps, disp_ms, dt * 1e3, total_frames);
                    }
                }
            }
        }
    }

    if (last_sys_update == 0 || now - last_sys_update >= 500000000ull) {
        last_sys_update = now;
        host_cpu_load_info_data_t cpu;
        mach_msg_type_number_t ccnt = HOST_CPU_LOAD_INFO_COUNT;
        if (host_statistics(mach_host_self(), HOST_CPU_LOAD_INFO, (host_info_t)&cpu, &ccnt) == KERN_SUCCESS) {
            u64 active = (u64)cpu.cpu_ticks[CPU_STATE_USER]
                       + (u64)cpu.cpu_ticks[CPU_STATE_SYSTEM]
                       + (u64)cpu.cpu_ticks[CPU_STATE_NICE];
            u64 total = active + (u64)cpu.cpu_ticks[CPU_STATE_IDLE];
            if (have_cpu && total > prev_total) {
                double pct = 100.0 * (double)(active - prev_active) / (double)(total - prev_total);
                if (pct < 0.0) pct = 0.0;
                if (pct > 100.0) pct = 100.0;
                disp_cpu = pct;
            }
            prev_active = active;
            prev_total = total;
            have_cpu = 1;
        }
        task_vm_info_data_t vm;
        mach_msg_type_number_t vcnt = TASK_VM_INFO_COUNT;
        if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&vm, &vcnt) == KERN_SUCCESS) {
            u64 bytes = vm.phys_footprint ? (u64)vm.phys_footprint : (u64)vm.resident_size;
            disp_ram_gb = (double)bytes / 1073741824.0;
        }
    }

    char row0[32], row1[32];
    int fps_len = 8;
    if (disp_fps >= 0.0) {
        double f = disp_fps > 999.9 ? 999.9 : disp_fps;
        double m = disp_ms > 999.9 ? 999.9 : disp_ms;
        fps_len = snprintf(row0, sizeof(row0), "%4.1f FPS", f);
        if (fps_len < 0) fps_len = 8;
        if (fps_len > 12) fps_len = 12;
        snprintf(row0 + fps_len, sizeof(row0) - (size_t)fps_len, "%s | %4.1f ms", disp_fg ? " FG" : "", m);
    } else {
        snprintf(row0, sizeof(row0), "--.- FPS | --.- ms");
    }
    if (disp_cpu >= 0.0 && disp_ram_gb >= 0.0) {
        double r = disp_ram_gb > 99.9 ? 99.9 : disp_ram_gb;
        snprintf(row1, sizeof(row1), "CPU %3.0f%% | RAM %4.1fG", disp_cpu, r);
    } else if (disp_ram_gb >= 0.0) {
        double r = disp_ram_gb > 99.9 ? 99.9 : disp_ram_gb;
        snprintf(row1, sizeof(row1), "CPU  --%% | RAM %4.1fG", r);
    } else {
        snprintf(row1, sizeof(row1), "CPU  --%% | RAM --.-G");
    }

    memset(hud, 0, sizeof(*hud));
    uint32_t len0 = (uint32_t)strlen(row0);
    uint32_t len1 = (uint32_t)strlen(row1);
    if (len0 > 32) len0 = 32;
    if (len1 > 32) len1 = 32;
    for (uint32_t i = 0; i < len0; i++) hud->chars[i] = hud_char_code(row0[i]);
    for (uint32_t i = 0; i < len1; i++) hud->chars[32u + i] = hud_char_code(row1[i]);
    hud->count0 = len0;
    hud->fps_chars = (uint32_t)fps_len;
    hud->count1 = len1;

    uint32_t max_len = len0 > len1 ? len0 : len1;
    float sc = (target_h >= 1200.0f) ? 4.0f : ((target_h >= 800.0f) ? 3.0f : 2.0f);
    float box_w = ((float)(max_len * 6u - 1u) + 10.0f) * sc;
    float box_h = (17.0f + 6.0f) * sc;
    float margin = 6.0f * sc;
    hud->rect[0] = margin;
    hud->rect[1] = margin;
    hud->rect[2] = box_w;
    hud->rect[3] = box_h;
    hud->inv_target[0] = target_w > 0.0f ? (1.0f / target_w) : 0.0f;
    hud->inv_target[1] = target_h > 0.0f ? (1.0f / target_h) : 0.0f;
    hud->inv_target[2] = sc;
    hud->inv_target[3] = 0.0f;

    if (disp_fps < 0.0 || disp_fps >= 28.0) {
        hud->color[0] = 0.35f; hud->color[1] = 0.96f; hud->color[2] = 0.55f; hud->color[3] = 1.0f;
    } else if (disp_fps >= 20.0) {
        hud->color[0] = 1.00f; hud->color[1] = 0.82f; hud->color[2] = 0.25f; hud->color[3] = 1.0f;
    } else {
        hud->color[0] = 1.00f; hud->color[1] = 0.38f; hud->color[2] = 0.35f; hud->color[3] = 1.0f;
    }
}

static id<MTLRenderPipelineState> make_present_pipeline(void)
{
    if (present_pipeline) return present_pipeline;
    NSError *e = nil;
    id<MTLLibrary> library = [device newLibraryWithSource:PRESENT_SOURCE options:nil error:&e];
    if (!library) {
        fprintf(stderr, "palmera_metal: present shader failed: %s\n", e.localizedDescription.UTF8String ?: "?");
        return nil;
    }
    MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
    d.vertexFunction = [library newFunctionWithName:@"present_vertex"];
    d.fragmentFunction = [library newFunctionWithName:@"present_fragment"];
    d.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
    present_pipeline = [device newRenderPipelineStateWithDescriptor:d error:&e];
    // The overlay plane over it: lerp by the overlay's alpha (composite.rs).
    d.fragmentFunction = [library newFunctionWithName:@"overlay_fragment"];
    d.colorAttachments[0].blendingEnabled = YES;
    d.colorAttachments[0].sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
    d.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
    d.colorAttachments[0].sourceAlphaBlendFactor = MTLBlendFactorZero;
    d.colorAttachments[0].destinationAlphaBlendFactor = MTLBlendFactorOne;
    overlay_pipeline = [device newRenderPipelineStateWithDescriptor:d error:&e];
    // Live FPS HUD overlay (drawn on top of game & UI overlay).
    d.vertexFunction = [library newFunctionWithName:@"fps_hud_vertex"];
    d.fragmentFunction = [library newFunctionWithName:@"fps_hud_fragment"];
    fps_hud_pipeline = [device newRenderPipelineStateWithDescriptor:d error:&e];
    return present_pipeline;
}

// MetalFX Frame Interpolation (`MTLFXFrameInterpolator`, macOS 26+).
// Live presentation FG (`PALMERA_METALFX_FG=1`) consumes depth and motion-vector
// snapshots captured by `K_TEMPORAL_UPSCALE` (or, when `PALMERA_METALFX_FG_FALLBACK=1`
// is set, from the frame's render passes), sanitizes sentinel MVs and border-exit
// occlusions in a single compute pass, generates an intermediate frame with
// `MTLFXFrameInterpolator`, composites the crisp UI overlay onto both frames
// independently, and paces the real frame via non-blocking `presentDrawable:afterMinimumDuration:`.
static int mfx_fg_ok;
static int mfx_fg_mtl4_ok;
static int fg_mv_scale_custom;
static float fg_mv_sx = 1.0f, fg_mv_sy = 1.0f;
static int fg_fallback_enabled;
static int fg_fallback_reverse_z = -1;
static char fg_color_writes_key, fg_depth_compare_key;

#if PALMERA_HAVE_MFX_FG
struct mfx_fg_entry {
    int used;
    int failed;
    u64 color_fmt, depth_fmt, motion_fmt, ui_fmt, output_fmt;
    u64 in_w, in_h, out_w, out_h;
    u64 last_use;
    __strong id interp; // id<MTLFXFrameInterpolator> on macOS 26+
};
#define MFX_FG_CACHE_CAP 8
static struct mfx_fg_entry mfx_fg_cache[MFX_FG_CACHE_CAP];
static u64 mfx_fg_use_clock;
#endif

// Guarded by `submit_lock`; `fg_snap_valid`, `fg_fallback_ready`, and
// `fg_prev_ready` are atomic for lock-free pre-checks before `[layer nextDrawable]`.
static _Atomic int fg_snap_valid;
static _Atomic int fg_prev_ready;
static int fg_snap_slot;
static id<MTLTexture> fg_depth_r32f[2];
static u64 fg_depth_w[2], fg_depth_h[2], fg_depth_fmt[2], fg_depth_usage[2];
static id<MTLTexture> fg_motion_snap[2];
static u64 fg_mv_w[2], fg_mv_h[2], fg_mv_fmt[2], fg_mv_usage[2];
static id<MTLTexture> fg_cmd_depth;
static u64 fg_cmd_depth_w, fg_cmd_depth_h, fg_cmd_depth_fmt, fg_cmd_depth_usage;
static id<MTLTexture> fg_cmd_motion;
static u64 fg_cmd_mv_w, fg_cmd_mv_h, fg_cmd_mv_fmt, fg_cmd_mv_usage;
static id<MTLTexture> fg_prev_color;
static u64 fg_prev_w, fg_prev_h, fg_prev_fmt, fg_prev_usage;
static id<MTLTexture> fg_curr_color;
static u64 fg_curr_w, fg_curr_h, fg_curr_fmt, fg_curr_usage;
static id<MTLTexture> fg_interp_out;
static u64 fg_out_w, fg_out_h, fg_out_fmt, fg_out_usage;
static NSUInteger fg_snap_w, fg_snap_h;
static float fg_snap_mv_sx = 1.0f, fg_snap_mv_sy = 1.0f;
static float fg_snap_near = 0.1f, fg_snap_far = 1000.0f, fg_snap_fov = 60.0f, fg_snap_dt = 0.0f;
static int fg_snap_depth_rev = 1;
static int fg_snap_reset = 0;
static int fg_snap_from_fallback;
static NSUInteger fg_history_w, fg_history_h;
static int fg_history_from_fallback, fg_history_depth_rev;
static u64 fg_prev_time_ns;
static double fg_ema_dt = 1.0 / 30.0;
static double fg_pace_err = 0.0;
static int fg_need_reset = 1;
static u64 fg_interp_count;
static _Atomic int fg_backoff_rem;
static int fg_backoff_len = 15;
static id<MTLComputePipelineState> fg_snap_pso[2]; // 0 = depth2d, 1 = r32f
static int fg_snap_pso_failed;

enum { FG_FALLBACK_SIZES = 8, FG_DEPTH_WRITE = 1 << 8 };
struct fg_targets {
    __strong id<MTLTexture> depth, motion;
    NSUInteger width, height;
    int depth_reversed;
};
static struct fg_targets fg_fallback_targets[FG_FALLBACK_SIZES];
static _Atomic int fg_fallback_ready;
static int fg_temporal_seen;

static int fg_reverse_for_compare(NSUInteger compare)
{
    switch (compare) {
    case MTLCompareFunctionGreater:
    case MTLCompareFunctionGreaterEqual: return 1;
    case MTLCompareFunctionLess:
    case MTLCompareFunctionLessEqual: return 0;
    default: return -1;
    }
}

static id<MTLTexture> fg_render_target(MTLRenderPassAttachmentDescriptor *attachment,
                                       NSUInteger width, NSUInteger height)
{
    id<MTLTexture> tex = attachment.texture;
    if (tex.textureType != MTLTextureType2D || attachment.level || attachment.slice
        || tex.width != width || tex.height != height) return nil;
    return tex;
}

static void fg_note_render_targets(MTLRenderPassDescriptor *pass, unsigned writes, int reverse_z)
{
    NSUInteger width = pass.renderTargetWidth, height = pass.renderTargetHeight;
    if (width < 1280 || height < 720 || pass.renderTargetArrayLength > 1) return;

    MTLRenderPassDepthAttachmentDescriptor *da = pass.depthAttachment;
    id<MTLTexture> depth = fg_render_target(da, width, height);
    if ((depth.pixelFormat != MTLPixelFormatDepth32Float
         && depth.pixelFormat != MTLPixelFormatDepth32Float_Stencil8)
        || !(depth.usage & MTLTextureUsageShaderRead)) depth = nil;

    struct fg_targets *slot = NULL, *smallest = &fg_fallback_targets[0];
    for (int i = 0; i < FG_FALLBACK_SIZES; i++) {
        struct fg_targets *t = &fg_fallback_targets[i];
        if (t->width == width && t->height == height) { slot = t; break; }
        if (t->width * t->height < smallest->width * smallest->height) smallest = t;
    }

    id<MTLTexture> motion = nil;
    for (int i = 0; i < 8; i++) {
        MTLRenderPassColorAttachmentDescriptor *ca = pass.colorAttachments[i];
        id<MTLTexture> tex = fg_render_target(ca, width, height);
        if (tex.pixelFormat != MTLPixelFormatRG16Float) continue;
        if (!motion && (writes & (1u << i)) && ca.storeAction == MTLStoreActionStore)
            motion = tex;
        else if (slot && slot->motion == tex
                 && (ca.loadAction != MTLLoadActionLoad || ca.storeAction != MTLStoreActionStore))
            slot->motion = nil;
    }
    int depth_written = depth && (writes & FG_DEPTH_WRITE) && da.storeAction == MTLStoreActionStore;
    if (!depth_written && slot && depth && slot->depth == depth
        && (da.loadAction != MTLLoadActionLoad || da.storeAction != MTLStoreActionStore))
        slot->depth = nil;
    if (!depth_written && !motion) return;

    if (!slot) {
        if (width * height < smallest->width * smallest->height) return;
        slot = smallest;
        *slot = (struct fg_targets){ .width = width, .height = height };
    }
    if (depth_written) {
        if (reverse_z < 0 && da.loadAction == MTLLoadActionClear)
            reverse_z = da.clearDepth == 0.0 ? 1 : da.clearDepth == 1.0 ? 0 : -1;
        if (reverse_z >= 0 || slot->depth != depth) slot->depth_reversed = reverse_z;
        slot->depth = depth;
    }
    if (motion) slot->motion = motion;
}

static struct fg_targets *fg_find_targets(id<MTLTexture> color)
{
    struct fg_targets *best = NULL;
    for (int i = 0; i < FG_FALLBACK_SIZES; i++) {
        struct fg_targets *t = &fg_fallback_targets[i];
        if (!t->depth || !t->motion) continue;
        if (color && t->width == color.width && t->height == color.height) return t;
        if (!best || t->width * t->height > best->width * best->height) best = t;
    }
    return best;
}

static void fg_reset_fallback_frame(void)
{
    for (int i = 0; i < FG_FALLBACK_SIZES; i++) fg_fallback_targets[i] = (struct fg_targets){0};
    fg_temporal_seen = 0;
    atomic_store_explicit(&fg_fallback_ready, 0, memory_order_release);
}

static int mfx_is_depth_format(MTLPixelFormat f)
{
    return f == MTLPixelFormatDepth32Float
        || f == MTLPixelFormatDepth32Float_Stencil8
        || f == MTLPixelFormatDepth16Unorm
        || f == MTLPixelFormatDepth24Unorm_Stencil8;
}

static void mfx_fg_init(void)
{
#if PALMERA_HAVE_MFX_FG
    if (@available(macOS 26.0, *)) {
        if ([MTLFXFrameInterpolatorDescriptor class]) {
            mfx_fg_ok = [MTLFXFrameInterpolatorDescriptor supportsDevice:device] ? 1 : 0;
            mfx_fg_mtl4_ok = [MTLFXFrameInterpolatorDescriptor supportsMetal4FX:device] ? 1 : 0;
        }
    }
#endif
    const char *fg = getenv("PALMERA_METALFX_FG");
    if (fg && fg[0] && strcmp(fg, "0") != 0 && strcasecmp(fg, "false") != 0 && strcasecmp(fg, "off") != 0) {
        if (mfx_fg_ok) {
            mfx_fg_enabled = 1;
            const char *fallback = getenv("PALMERA_METALFX_FG_FALLBACK");
            fg_fallback_enabled = fallback && strcmp(fallback, "1") == 0;
            const char *reverse_z = getenv("PALMERA_METALFX_FG_REVERSE_Z");
            if (reverse_z && (strcmp(reverse_z, "0") == 0 || strcmp(reverse_z, "1") == 0))
                fg_fallback_reverse_z = reverse_z[0] - '0';
            const char *mvs = getenv("PALMERA_METALFX_FG_MV_SCALE");
            if (mvs && mvs[0]) {
                float sx = 0.0f, sy = 0.0f;
                char extra;
                if (sscanf(mvs, "%f,%f %c", &sx, &sy, &extra) == 2 && isfinite(sx) && isfinite(sy)) {
                    fg_mv_scale_custom = 1;
                    fg_mv_sx = sx;
                    fg_mv_sy = sy;
                }
            }
            fprintf(stderr, "palmera_metal: MetalFX Frame Interpolation enabled (fg=1, fallback=%d, metal4fx=%d, mv_scale=%s)\n",
                    fg_fallback_enabled, mfx_fg_mtl4_ok, fg_mv_scale_custom ? mvs : "temporal-input-px");
        } else {
            fprintf(stderr, "palmera_metal: PALMERA_METALFX_FG=1 requested but MTLFXFrameInterpolator is unavailable on this OS/GPU; falling back\n");
        }
    }
}

struct fg_snap_args {
    uint32_t dst_w, dst_h;
    uint32_t src_w, src_h;
    float mv_sx, mv_sy;
    uint32_t depth_rev, _pad;
};

// Single-pass compute pipeline for MetalFX Frame Interpolation: resamples
// active DRS rect `src_w x src_h` into fixed `dst_w x dst_h`, converts depth
// to R32Float, skips far-sky sentinels in O(1), inpaints non-sky sentinel MVs
// from the closest-depth valid neighbor (3x3 then 7x7), dilates foreground
// silhouettes (4-neighbor), and ray-clamps border-exiting MVs when hitting a
// closer occluder or divergent perspective flow while preserving uniform pans.
static id<MTLComputePipelineState> mfx_fg_snap_pipeline(int depth_is_r32f)
{
    int idx = depth_is_r32f ? 1 : 0;
    if (fg_snap_pso[idx] || fg_snap_pso_failed || !device) return fg_snap_pso[idx];
    static NSString *const src =
        @"#include <metal_stdlib>\n"
        @"using namespace metal;\n"
        @"struct FgSnapArgs { uint dst_w; uint dst_h; uint src_w; uint src_h; float mv_sx; float mv_sy; uint depth_rev; uint _pad; };\n"
        @"static inline bool mv_is_bad(float4 mv, FgSnapArgs a) {\n"
        @"    float2 px = mv.xy * float2(a.mv_sx, a.mv_sy);\n"
        @"    return !isfinite(mv.x) || !isfinite(mv.y)\n"
        @"        || fabs(mv.x) > 4096.0f || fabs(mv.y) > 4096.0f\n"
        @"        || fabs(px.x) > float(a.src_w) || fabs(px.y) > float(a.src_h);\n"
        @"}\n"
        @"static inline bool depth_is_closer(float cand, float cur, uint depth_rev) {\n"
        @"    return depth_rev != 0u ? (cand > cur) : (cand < cur);\n"
        @"}\n"
        @"static inline bool depth_closer_margin(float cand, float cur, uint depth_rev) {\n"
        @"    if (depth_rev != 0u) return cand > cur * 1.05f + 1e-5f;\n"
        @"    return (1.0f - cand) > (1.0f - cur) * 1.05f + 1e-5f;\n"
        @"}\n"
        @"static inline bool is_far_sky(float d, uint depth_rev) {\n"
        @"    return depth_rev != 0u ? (d <= 1e-6f) : (d >= 1.0f - 1e-6f);\n"
        @"}\n"
        @"static inline float border_exit_t(float2 p, float2 mv_px, FgSnapArgs a) {\n"
        @"    float2 h = -0.5f * mv_px;\n"
        @"    float margin = min(2.0f, 0.125f * float(min(a.src_w, a.src_h)));\n"
        @"    float2 lo = float2(margin);\n"
        @"    float2 hi = float2(float(a.src_w) - 1.0f - margin, float(a.src_h) - 1.0f - margin);\n"
        @"    float t = 1.0f;\n"
        @"    if (p.x + h.x < lo.x && h.x < -1e-4f) t = min(t, max(0.0f, (lo.x - p.x) / h.x));\n"
        @"    if (p.x + h.x > hi.x && h.x >  1e-4f) t = min(t, max(0.0f, (hi.x - p.x) / h.x));\n"
        @"    if (p.y + h.y < lo.y && h.y < -1e-4f) t = min(t, max(0.0f, (lo.y - p.y) / h.y));\n"
        @"    if (p.y + h.y > hi.y && h.y >  1e-4f) t = min(t, max(0.0f, (hi.y - p.y) / h.y));\n"
        @"    return t;\n"
        @"}\n"
        @"template<typename DTex>\n"
        @"static inline float read_d(DTex t, uint2 p);\n"
        @"template<> inline float read_d<depth2d<float, access::read>>(depth2d<float, access::read> t, uint2 p) { return t.read(p); }\n"
        @"template<> inline float read_d<texture2d<float, access::read>>(texture2d<float, access::read> t, uint2 p) { return t.read(p).r; }\n"
        @"template<typename DTex>\n"
        @"static inline void fg_snap_impl(DTex src_d, texture2d<float, access::read> src_m,\n"
        @"    texture2d<float, access::write> dst_d, texture2d<float, access::write> dst_m,\n"
        @"    FgSnapArgs a, uint2 gid, uint2 tid, uint2 tgid, threadgroup float (&tg_d)[18][18]) {\n"
        @"    int sw = int(a.src_w) - 1, sh = int(a.src_h) - 1;\n"
        @"    bool same_size = (a.src_w == a.dst_w && a.src_h == a.dst_h);\n"
        @"    if (same_size) {\n"
        @"        int2 base = int2(tgid * 16u) - int2(1, 1);\n"
        @"        uint lin = tid.y * 16u + tid.x;\n"
        @"        uint ty0 = lin / 18u, tx0 = lin % 18u;\n"
        @"        tg_d[ty0][tx0] = read_d(src_d, uint2(uint(clamp(base.x + int(tx0), 0, sw)), uint(clamp(base.y + int(ty0), 0, sh))));\n"
        @"        if (lin < 68u) {\n"
        @"            uint idx1 = lin + 256u;\n"
        @"            uint ty1 = idx1 / 18u, tx1 = idx1 % 18u;\n"
        @"            tg_d[ty1][tx1] = read_d(src_d, uint2(uint(clamp(base.x + int(tx1), 0, sw)), uint(clamp(base.y + int(ty1), 0, sh))));\n"
        @"        }\n"
        @"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        @"    }\n"
        @"    if (gid.x >= a.dst_w || gid.y >= a.dst_h) return;\n"
        @"    uint2 sp = same_size\n"
        @"        ? gid\n"
        @"        : uint2(min(a.src_w - 1u, (gid.x * a.src_w) / a.dst_w),\n"
        @"                min(a.src_h - 1u, (gid.y * a.src_h) / a.dst_h));\n"
        @"    float d0 = same_size ? tg_d[tid.y + 1u][tid.x + 1u] : read_d(src_d, sp);\n"
        @"    float d_clean = isfinite(d0) ? d0 : (a.depth_rev != 0u ? 0.0f : 1.0f);\n"
        @"    dst_d.write(float4(d_clean, 0.0f, 0.0f, 1.0f), gid);\n"
        @"    float4 m0 = src_m.read(sp);\n"
        @"    bool bad = mv_is_bad(m0, a);\n"
        @"    if (bad && is_far_sky(d_clean, a.depth_rev)) {\n"
        @"        dst_m.write(float4(0.0f), gid);\n"
        @"        return;\n"
        @"    }\n"
        @"    float4 best_m = bad ? float4(0.0f) : m0;\n"
        @"    float best_d = bad ? (a.depth_rev != 0u ? -1.0f : 2.0f) : d_clean;\n"
        @"    int sx = int(sp.x), sy = int(sp.y);\n"
        @"    if (!bad) {\n"
        @"        uint2 n4[4] = {\n"
        @"            uint2(uint(max(0, sx - 1)), sp.y),\n"
        @"            uint2(uint(min(sw, sx + 1)), sp.y),\n"
        @"            uint2(sp.x, uint(max(0, sy - 1))),\n"
        @"            uint2(sp.x, uint(min(sh, sy + 1))),\n"
        @"        };\n"
        @"        float nd4[4];\n"
        @"        if (same_size) {\n"
        @"            nd4[0] = tg_d[tid.y + 1u][tid.x];\n"
        @"            nd4[1] = tg_d[tid.y + 1u][tid.x + 2u];\n"
        @"            nd4[2] = tg_d[tid.y][tid.x + 1u];\n"
        @"            nd4[3] = tg_d[tid.y + 2u][tid.x + 1u];\n"
        @"        } else {\n"
        @"            nd4[0] = read_d(src_d, n4[0]);\n"
        @"            nd4[1] = read_d(src_d, n4[1]);\n"
        @"            nd4[2] = read_d(src_d, n4[2]);\n"
        @"            nd4[3] = read_d(src_d, n4[3]);\n"
        @"        }\n"
        @"        for (int k = 0; k < 4; k++) {\n"
        @"            float nd = nd4[k];\n"
        @"            if (isfinite(nd) && depth_closer_margin(nd, best_d, a.depth_rev)) {\n"
        @"                float4 nm = src_m.read(n4[k]);\n"
        @"                if (!mv_is_bad(nm, a)) { best_d = nd; best_m = nm; }\n"
        @"            }\n"
        @"        }\n"
        @"    } else {\n"
        @"        bool found = false;\n"
        @"        int x0 = max(0, sx - 1), x1 = min(sw, sx + 1);\n"
        @"        int y0 = max(0, sy - 1), y1 = min(sh, sy + 1);\n"
        @"        for (int ny = y0; ny <= y1; ny++) {\n"
        @"            for (int nx = x0; nx <= x1; nx++) {\n"
        @"                uint2 np = uint2(uint(nx), uint(ny));\n"
        @"                float nd = same_size\n"
        @"                    ? tg_d[uint(int(tid.y) + 1 + (ny - sy))][uint(int(tid.x) + 1 + (nx - sx))]\n"
        @"                    : read_d(src_d, np);\n"
        @"                if (!isfinite(nd) || !depth_is_closer(nd, best_d, a.depth_rev)) continue;\n"
        @"                float4 nm = src_m.read(np);\n"
        @"                if (mv_is_bad(nm, a)) continue;\n"
        @"                best_d = nd; best_m = nm; found = true;\n"
        @"            }\n"
        @"        }\n"
        @"        if (!found) {\n"
        @"            int bx0 = max(0, sx - 3), bx1 = min(sw, sx + 3);\n"
        @"            int by0 = max(0, sy - 3), by1 = min(sh, sy + 3);\n"
        @"            for (int ny = by0; ny <= by1; ny++) {\n"
        @"                for (int nx = bx0; nx <= bx1; nx++) {\n"
        @"                    if (abs(nx - sx) <= 1 && abs(ny - sy) <= 1) continue;\n"
        @"                    uint2 np = uint2(uint(nx), uint(ny));\n"
        @"                    float nd = read_d(src_d, np);\n"
        @"                    if (!isfinite(nd) || !depth_is_closer(nd, best_d, a.depth_rev)) continue;\n"
        @"                    float4 nm = src_m.read(np);\n"
        @"                    if (mv_is_bad(nm, a)) continue;\n"
        @"                    best_d = nd; best_m = nm;\n"
        @"                }\n"
        @"            }\n"
        @"        }\n"
        @"    }\n"
        @"    float2 mv_s = float2(a.mv_sx, a.mv_sy);\n"
        @"    float2 mv_px = best_m.xy * mv_s;\n"
        @"    float bt = border_exit_t(float2(sp), mv_px, a);\n"
        @"    if (bt < 1.0f) {\n"
        @"        float2 max_p = float2(float(a.src_w - 1u), float(a.src_h - 1u));\n"
        @"        uint2 p1 = uint2(clamp(float2(sp) + 0.5f * mv_px, float2(0.0f), max_p));\n"
        @"        uint2 p2 = uint2(clamp(float2(sp) + 0.25f * mv_px, float2(0.0f), max_p));\n"
        @"        float dp1 = read_d(src_d, p1);\n"
        @"        float dp2 = read_d(src_d, p2);\n"
        @"        float4 pm1 = src_m.read(p1);\n"
        @"        float4 pm2 = src_m.read(p2);\n"
        @"        bool occl = !isfinite(dp1) || !isfinite(dp2) || mv_is_bad(pm1, a) || mv_is_bad(pm2, a)\n"
        @"            || depth_closer_margin(dp1, best_d, a.depth_rev)\n"
        @"            || depth_closer_margin(dp2, best_d, a.depth_rev);\n"
        @"        float mv_mag = length(mv_px);\n"
        @"        float mv_diff = max(length(pm1.xy * mv_s - mv_px), length(pm2.xy * mv_s - mv_px));\n"
        @"        float mismatch = mv_diff / max(mv_mag, 1.0f);\n"
        @"        float w_clamp = occl ? 1.0f : clamp((mismatch - 0.04f) / 0.10f, 0.0f, 1.0f);\n"
        @"        best_m.xy *= (1.0f - w_clamp * (1.0f - bt));\n"
        @"    }\n"
        @"    dst_m.write(best_m, gid);\n"
        @"}\n"
        @"kernel void fg_snap_depth_mv(\n"
        @"    depth2d<float, access::read> src_d [[texture(0)]],\n"
        @"    texture2d<float, access::read> src_m [[texture(1)]],\n"
        @"    texture2d<float, access::write> dst_d [[texture(2)]],\n"
        @"    texture2d<float, access::write> dst_m [[texture(3)]],\n"
        @"    constant FgSnapArgs &a [[buffer(0)]],\n"
        @"    uint2 gid [[thread_position_in_grid]],\n"
        @"    uint2 tid [[thread_position_in_threadgroup]],\n"
        @"    uint2 tgid [[threadgroup_position_in_grid]]) {\n"
        @"    threadgroup float tg_d[18][18];\n"
        @"    fg_snap_impl(src_d, src_m, dst_d, dst_m, a, gid, tid, tgid, tg_d);\n"
        @"}\n"
        @"kernel void fg_snap_r32f_mv(\n"
        @"    texture2d<float, access::read> src_d [[texture(0)]],\n"
        @"    texture2d<float, access::read> src_m [[texture(1)]],\n"
        @"    texture2d<float, access::write> dst_d [[texture(2)]],\n"
        @"    texture2d<float, access::write> dst_m [[texture(3)]],\n"
        @"    constant FgSnapArgs &a [[buffer(0)]],\n"
        @"    uint2 gid [[thread_position_in_grid]],\n"
        @"    uint2 tid [[thread_position_in_threadgroup]],\n"
        @"    uint2 tgid [[threadgroup_position_in_grid]]) {\n"
        @"    threadgroup float tg_d[18][18];\n"
        @"    fg_snap_impl(src_d, src_m, dst_d, dst_m, a, gid, tid, tgid, tg_d);\n"
        @"}\n";
    NSError *err = nil;
    id<MTLLibrary> lib = [device newLibraryWithSource:src options:nil error:&err];
    NSString *names[2] = { @"fg_snap_depth_mv", @"fg_snap_r32f_mv" };
    for (int i = 0; i < 2; i++) {
        id<MTLFunction> fn = lib ? [lib newFunctionWithName:names[i]] : nil;
        fg_snap_pso[i] = fn ? [device newComputePipelineStateWithFunction:fn error:&err] : nil;
    }
    if (!fg_snap_pso[0] || !fg_snap_pso[1]) {
        fg_snap_pso_failed = 1;
        fprintf(stderr, "palmera_metal: fg_snap pipeline failed: %s\n",
                err.localizedDescription.UTF8String ?: "?");
    }
    return fg_snap_pso[idx];
}

static id<MTLTexture> mfx_ensure_private_tex(
    __strong id<MTLTexture> *slot, u64 *sw, u64 *sh, u64 *sfmt, u64 *susage,
    NSUInteger w, NSUInteger h, MTLPixelFormat fmt, MTLTextureUsage usage,
    NSMutableArray *cb_retain)
{
    if (*slot && *sw == (u64)w && *sh == (u64)h && *sfmt == (u64)fmt
        && ((*susage & (u64)usage) == (u64)usage)) {
        return *slot;
    }
    if (*slot) {
        if (cb_retain) [cb_retain addObject:*slot];
        unmake_resident_fg(*slot);
        *slot = nil;
    }
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt
                                                                                  width:w
                                                                                 height:h
                                                                              mipmapped:NO];
    td.storageMode = MTLStorageModePrivate;
    td.hazardTrackingMode = MTLHazardTrackingModeUntracked;
    td.usage = usage;
    id<MTLTexture> t = [device newTextureWithDescriptor:td];
    if (!t) return nil;
    make_resident_fg(t);
    *slot = t;
    *sw = (u64)w;
    *sh = (u64)h;
    *sfmt = (u64)fmt;
    *susage = (u64)usage;
    return t;
}

static int fg_capture_fallback(id<MTLTexture> color)
{
    struct fg_targets *targets = fg_temporal_seen ? NULL : fg_find_targets(color);
    if (!targets) return 0;
    id<MTLComputePipelineState> spso = mfx_fg_snap_pipeline(0);
    if (!spso) return 0;
    NSUInteger w = targets->width, h = targets->height;
    int sslot = fg_snap_slot & 1;
    id<MTLTexture> depth = mfx_ensure_private_tex(
        &fg_depth_r32f[sslot], &fg_depth_w[sslot], &fg_depth_h[sslot], &fg_depth_fmt[sslot], &fg_depth_usage[sslot],
        w, h, MTLPixelFormatR32Float, MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite, nil);
    id<MTLTexture> motion = mfx_ensure_private_tex(
        &fg_motion_snap[sslot], &fg_mv_w[sslot], &fg_mv_h[sslot], &fg_mv_fmt[sslot], &fg_mv_usage[sslot],
        w, h, MTLPixelFormatRG16Float, MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite, nil);
    if (!depth || !motion) return 0;
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    if (!cb) return 0;
    int depth_rev = fg_fallback_reverse_z >= 0 ? fg_fallback_reverse_z : (targets->depth_reversed == 1);
    struct fg_snap_args sa = {
        (uint32_t)w, (uint32_t)h, (uint32_t)w, (uint32_t)h,
        fg_mv_scale_custom ? fg_mv_sx : 1.0f,
        fg_mv_scale_custom ? fg_mv_sy : 1.0f,
        depth_rev ? 1u : 0u, 0u,
    };
    id<MTLComputeCommandEncoder> c = [cb computeCommandEncoder];
    [c waitForFence:fence];
    wait_rfences_compute(c);
    [c setComputePipelineState:spso];
    [c setTexture:targets->depth atIndex:0];
    [c setTexture:targets->motion atIndex:1];
    [c setTexture:depth atIndex:2];
    [c setTexture:motion atIndex:3];
    [c setBytes:&sa length:sizeof(sa) atIndex:0];
    [c dispatchThreadgroups:MTLSizeMake((w + 15) / 16, (h + 15) / 16, 1)
      threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
    [c updateFence:fence];
    [c endEncoding];
    commit_residency_fg();
    attach_residency(cb);
    [cb commit];
    clear_rfences();
    fg_snap_w = w;
    fg_snap_h = h;
    fg_snap_mv_sx = fg_snap_mv_sy = 1.0f;
    fg_snap_depth_rev = depth_rev;
    fg_snap_reset = 0;
    fg_snap_from_fallback = 1;
    return 1;
}

#if PALMERA_HAVE_MFX_FG
API_AVAILABLE(macos(26.0))
static id<MTLFXFrameInterpolator> mfx_get_frame_interpolator(
    MTLPixelFormat color_fmt, MTLPixelFormat depth_fmt, MTLPixelFormat motion_fmt,
    MTLPixelFormat ui_fmt, MTLPixelFormat output_fmt,
    NSUInteger in_w, NSUInteger in_h, NSUInteger out_w, NSUInteger out_h)
{
    if (!mfx_fg_ok || !in_w || !in_h || !out_w || !out_h) return nil;
    int pressure = mem_pressure_level();
    int cap = (pressure >= 2) ? 1 : (low_ram_mode() ? 2 : 4);
    if (cap > MFX_FG_CACHE_CAP) cap = MFX_FG_CACHE_CAP;
    int victim = 0;
    u64 oldest = ~0ull;
    for (int i = 0; i < cap; i++) {
        struct mfx_fg_entry *e = &mfx_fg_cache[i];
        if (e->used && e->color_fmt == (u64)color_fmt && e->depth_fmt == (u64)depth_fmt
            && e->motion_fmt == (u64)motion_fmt && e->ui_fmt == (u64)ui_fmt
            && e->output_fmt == (u64)output_fmt
            && e->in_w == (u64)in_w && e->in_h == (u64)in_h
            && e->out_w == (u64)out_w && e->out_h == (u64)out_h) {
            e->last_use = ++mfx_fg_use_clock;
            return e->failed ? nil : (id<MTLFXFrameInterpolator>)e->interp;
        }
        if (!e->used) { victim = i; oldest = 0; }
        else if (e->last_use < oldest) { oldest = e->last_use; victim = i; }
    }
    MTLFXFrameInterpolatorDescriptor *d = [MTLFXFrameInterpolatorDescriptor new];
    d.colorTextureFormat = color_fmt;
    d.outputTextureFormat = output_fmt;
    d.depthTextureFormat = depth_fmt;
    d.motionTextureFormat = motion_fmt;
    if (ui_fmt != MTLPixelFormatInvalid) d.uiTextureFormat = ui_fmt;
    d.inputWidth = in_w;
    d.inputHeight = in_h;
    d.outputWidth = out_w;
    d.outputHeight = out_h;
    id<MTLFXFrameInterpolator> fg = [d newFrameInterpolatorWithDevice:device];
    struct mfx_fg_entry *slot = &mfx_fg_cache[victim];
    slot->used = 1;
    slot->failed = (fg == nil) ? 1 : 0;
    slot->color_fmt = (u64)color_fmt;
    slot->depth_fmt = (u64)depth_fmt;
    slot->motion_fmt = (u64)motion_fmt;
    slot->ui_fmt = (u64)ui_fmt;
    slot->output_fmt = (u64)output_fmt;
    slot->in_w = (u64)in_w;
    slot->in_h = (u64)in_h;
    slot->out_w = (u64)out_w;
    slot->out_h = (u64)out_h;
    slot->last_use = ++mfx_fg_use_clock;
    slot->interp = fg;
    if (!fg) {
        static _Atomic u64 fg_fail;
        if (atomic_fetch_add(&fg_fail, 1) < 4)
            fprintf(stderr, "palmera_metal: MTLFXFrameInterpolator creation failed (%lux%lu c=%lu d=%lu mv=%lu ui=%lu -> %lux%lu o=%lu)\n",
                    (unsigned long)in_w, (unsigned long)in_h, (unsigned long)color_fmt,
                    (unsigned long)depth_fmt, (unsigned long)motion_fmt, (unsigned long)ui_fmt,
                    (unsigned long)out_w, (unsigned long)out_h, (unsigned long)output_fmt);
        return nil;
    }
    return fg;
}
#endif

static void present_fit_rect(
    id<MTLTexture> src, id<MTLTexture> target,
    MTLViewport *vp, MTLScissorRect *sc, int *letterboxed)
{
    *vp = (MTLViewport){ 0.0, 0.0, (double)target.width, (double)target.height, 0.0, 1.0 };
    *sc = (MTLScissorRect){ 0, 0, target.width, target.height };
    *letterboxed = 0;
    if (src && !present_stretch_enabled()
        && src.width > 0 && src.height > 0 && target.width > 0 && target.height > 0) {
        double sw = (double)src.width, sh = (double)src.height;
        double tw = (double)target.width, th = (double)target.height;
        double scale = fmin(tw / sw, th / sh);
        double vw = floor(sw * scale + 0.5);
        double vh = floor(sh * scale + 0.5);
        if (vw < 1.0) vw = 1.0;
        if (vh < 1.0) vh = 1.0;
        if (vw > tw) vw = tw;
        if (vh > th) vh = th;
        if (fabs(vw - tw) > 1.5 || fabs(vh - th) > 1.5) {
            vp->originX = floor((tw - vw) * 0.5);
            vp->originY = floor((th - vh) * 0.5);
            vp->width = vw;
            vp->height = vh;
            sc->x = (NSUInteger)vp->originX;
            sc->y = (NSUInteger)vp->originY;
            sc->width = (NSUInteger)vp->width;
            sc->height = (NSUInteger)vp->height;
            *letterboxed = 1;
        }
    }
}

// 3: presents frame `frame`: texture `texture` scaled to the drawable, or a
// clear to a colour that moves with the frame number when it is 0. The
// present is committed behind everything submitted before it. `cpu_ns` is
// the time in this call, `waited_ns` the part of it spent waiting for a
// drawable. Every `refit` frames the drawable size follows the window.
static _Thread_local int bridge_thread_qos_promoted = 0;
static _Thread_local pthread_override_t bridge_thread_qos_override = NULL;

static int apply_thread_qos_self(qos_class_t qc)
{
    if (pthread_set_qos_class_self_np(qc, 0) == 0) return 1;
    // Wine threads with explicit pthread_setschedparam priorities reject
    // pthread_set_qos_class_self_np with EPERM; a QoS override still promotes
    // them onto Apple Silicon P-cores.
    if (bridge_thread_qos_override) {
        pthread_override_qos_class_end_np(bridge_thread_qos_override);
        bridge_thread_qos_override = NULL;
    }
    bridge_thread_qos_override = pthread_override_qos_class_start_np(pthread_self(), qc, 0);
    return bridge_thread_qos_override != NULL;
}

static inline void promote_bridge_thread_qos_once(void)
{
    if (__builtin_expect(!bridge_thread_qos_promoted, 0)) {
        apply_thread_qos_self(QOS_CLASS_USER_INTERACTIVE);
        bridge_thread_qos_promoted = 1;
    }
}

// Optional edge-directed MetalFX Spatial upscale at present()
// (`PALMERA_METAL_PRESENT_UPSCALE=1`, default ON): when the presented viewport
// is larger than the title's swapchain (e.g., 1920x1080 -> 3840x2160 4K TV),
// upscale cleanly via MTLFXSpatialScaler instead of bilinear stretching while
// keeping MTLFXFrameInterpolator running at fast world resolution.
struct present_spatial_key {
    MTLPixelFormat color_fmt;
    NSUInteger in_w, in_h, out_w, out_h;
};
static id<MTLFXSpatialScaler> present_mfx_spatial;
static struct present_spatial_key present_mfx_spatial_k;
static id<MTLTexture> present_mfx_out[2];
static u64 present_mfx_out_w[2], present_mfx_out_h[2], present_mfx_out_fmt[2], present_mfx_out_usage[2];

static int present_upscale_enabled(void)
{
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("PALMERA_METAL_PRESENT_UPSCALE");
        on = (v && strcmp(v, "0") == 0) ? 0 : 1;
    }
    return on;
}

static id<MTLTexture> maybe_upscale_present(
    id<MTLCommandBuffer> cb,
    id<MTLTexture> src,
    NSUInteger dst_w,
    NSUInteger dst_h,
    int slot,
    id<MTLFence> sync_fence,
    NSMutableArray *retain_list)
{
    if (!present_upscale_enabled() || !src || !device) return src;
    if (dst_w <= src.width || dst_h <= src.height) return src;
    if (dst_w > src.width * 4 || dst_h > src.height * 4) return src;
    if (![MTLFXSpatialScalerDescriptor supportsDevice:device]) return src;
    MTLPixelFormat fmt = src.pixelFormat;
    MTLPixelFormat out_fmt = fmt;
    if (fmt == MTLPixelFormatBGRA8Unorm_sRGB) out_fmt = MTLPixelFormatBGRA8Unorm;
    else if (fmt == MTLPixelFormatRGBA8Unorm_sRGB) out_fmt = MTLPixelFormatRGBA8Unorm;
    struct present_spatial_key want = { fmt, src.width, src.height, dst_w, dst_h };
    if (!present_mfx_spatial || memcmp(&present_mfx_spatial_k, &want, sizeof(want)) != 0) {
        MTLFXSpatialScalerDescriptor *sd = [MTLFXSpatialScalerDescriptor new];
        sd.colorTextureFormat = fmt;
        sd.outputTextureFormat = out_fmt;
        sd.inputWidth = want.in_w;
        sd.inputHeight = want.in_h;
        sd.outputWidth = want.out_w;
        sd.outputHeight = want.out_h;
        sd.colorProcessingMode = MTLFXSpatialScalerColorProcessingModePerceptual;
        present_mfx_spatial = [sd newSpatialScalerWithDevice:device];
        if (present_mfx_spatial) {
            present_mfx_spatial_k = want;
            fprintf(stderr, "palmera_metal: MetalFX present spatial scaler active %lux%lu -> %lux%lu (fmt=%lu)\n",
                    (unsigned long)want.in_w, (unsigned long)want.in_h,
                    (unsigned long)want.out_w, (unsigned long)want.out_h,
                    (unsigned long)fmt);
        } else {
            return src;
        }
    }
    if ((src.usage & present_mfx_spatial.colorTextureUsage) != present_mfx_spatial.colorTextureUsage) return src;
    MTLTextureUsage need_u = present_mfx_spatial.outputTextureUsage | MTLTextureUsageShaderRead;
    id<MTLTexture> dst = mfx_ensure_private_tex(
        &present_mfx_out[slot], &present_mfx_out_w[slot], &present_mfx_out_h[slot],
        &present_mfx_out_fmt[slot], &present_mfx_out_usage[slot],
        dst_w, dst_h, out_fmt, need_u, retain_list);
    if (!dst) return src;
    commit_residency_fg();
    present_mfx_spatial.colorTexture = src;
    present_mfx_spatial.inputContentWidth = src.width;
    present_mfx_spatial.inputContentHeight = src.height;
    present_mfx_spatial.outputTexture = dst;
    present_mfx_spatial.fence = sync_fence;
    [present_mfx_spatial encodeToCommandBuffer:cb];
    present_mfx_spatial.colorTexture = nil;
    present_mfx_spatial.outputTexture = nil;
    present_mfx_spatial.fence = nil;
    return dst;
}

struct present_args { u64 frame, refit, texture, overlay, ok, width, height, cpu_ns, waited_ns; };
static NTSTATUS present(void *p)
{
    struct present_args *a = p;
    promote_bridge_thread_qos_once();
    @autoreleasepool {
        if (!layer) return 0;
        u64 start = now_ns();
        if (a->refit) fit_layer();
        u64 asked = now_ns();
        int want_fg = (mfx_fg_enabled && mfx_fg_ok && a->texture
                       && atomic_load_explicit(&fg_backoff_rem, memory_order_relaxed) <= 0
                       && (atomic_load_explicit(&fg_snap_valid, memory_order_acquire)
                           || atomic_load_explicit(&fg_fallback_ready, memory_order_acquire))
                       && atomic_load_explicit(&fg_prev_ready, memory_order_acquire));
        id<CAMetalDrawable> drawable_interp = want_fg ? [layer nextDrawable] : nil;
        id<CAMetalDrawable> drawable = [layer nextDrawable];
        a->waited_ns = now_ns() - asked;
        if (!drawable) {
            drawable_interp = nil;
            if (fg_fallback_enabled) {
                pthread_mutex_lock(&submit_lock);
                fg_reset_fallback_frame();
                atomic_store_explicit(&fg_snap_valid, 0, memory_order_release);
                atomic_store_explicit(&fg_prev_ready, 0, memory_order_release);
                fg_need_reset = 1;
                pthread_mutex_unlock(&submit_lock);
            }
            a->cpu_ns = now_ns() - start;
            return 0;
        }
        id<MTLTexture> target = drawable.texture;
        id<MTLTexture> src = a->texture ? OBJ(a->texture) : nil;
        MTLViewport vp;
        MTLScissorRect sc;
        int letterboxed = 0;
        present_fit_rect(src, target, &vp, &sc, &letterboxed);
        MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
        pass.colorAttachments[0].texture = target;
        pass.colorAttachments[0].storeAction = MTLStoreActionStore;
        id<MTLRenderPipelineState> pipeline = src ? make_present_pipeline() : nil;
        if (!pipeline && fps_overlay_enabled()) make_present_pipeline();
        if (pipeline) {
            if (letterboxed) {
                pass.colorAttachments[0].loadAction = MTLLoadActionClear;
                pass.colorAttachments[0].clearColor = MTLClearColorMake(0.0, 0.0, 0.0, 1.0);
            } else {
                pass.colorAttachments[0].loadAction = MTLLoadActionDontCare;
            }
        } else {
            double f = (double)(a->frame % 240) / 240.0;
            pass.colorAttachments[0].loadAction = MTLLoadActionClear;
            pass.colorAttachments[0].clearColor = MTLClearColorMake(0.1 + 0.5 * f, 0.25, 0.6 - 0.5 * f, 1.0);
        }
        // Encoded and committed under the submit lock: Metal orders a fence's
        // waits and updates as they are encoded, so a command buffer must
        // be committed in the order its fence waits were encoded, or one
        // waits for an update committed after it and the queue stalls.
        pthread_mutex_lock(&submit_lock);
        id<MTLTexture> present_src = src;
        int fg_seeded_this_frame = 0;
        int fg_paced_real = 0;
        int fg_overlap_active = 0;
        double fg_pace_dt = 0.0;
        id<MTLTexture> fg_seed_dst = nil;
        if (__builtin_expect(mfx_fg_enabled && mfx_fg_ok, 0)) {
            int has_snap = atomic_exchange_explicit(&fg_snap_valid, 0, memory_order_acq_rel);
            if (fg_fallback_enabled) {
                if (!has_snap && src && pipeline) has_snap = fg_capture_fallback(src);
                fg_reset_fallback_frame();
            }
            NSUInteger snap_w = fg_snap_w, snap_h = fg_snap_h;
            fg_snap_w = 0;
            fg_snap_h = 0;
            int sslot = fg_snap_slot & 1;
            id<MTLTexture> snap_d = fg_depth_r32f[sslot];
            id<MTLTexture> snap_m = fg_motion_snap[sslot];
            if (has_snap && src && pipeline && snap_d && snap_m) {
                if (fg_history_w != snap_w || fg_history_h != snap_h
                    || fg_history_from_fallback != fg_snap_from_fallback
                    || fg_history_depth_rev != fg_snap_depth_rev) fg_need_reset = 1;
                fg_history_w = snap_w;
                fg_history_h = snap_h;
                fg_history_from_fallback = fg_snap_from_fallback;
                fg_history_depth_rev = fg_snap_depth_rev;
#if PALMERA_HAVE_MFX_FG
                if (@available(macOS 26.0, *)) {
                    NSUInteger in_w = snap_w, in_h = snap_h;
                    NSUInteger out_w = src.width, out_h = src.height;
                    id<MTLFXFrameInterpolator> fg = mfx_get_frame_interpolator(
                        src.pixelFormat, MTLPixelFormatR32Float, snap_m.pixelFormat,
                        MTLPixelFormatInvalid, src.pixelFormat,
                        in_w, in_h, out_w, out_h);
                    if (fg
                        && (snap_d.usage & fg.depthTextureUsage) == fg.depthTextureUsage
                        && (snap_m.usage & fg.motionTextureUsage) == fg.motionTextureUsage) {
                        MTLTextureUsage col_u = MTLTextureUsageShaderRead | fg.colorTextureUsage;
                        MTLTextureUsage out_u = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget | fg.outputTextureUsage;
                        int prev_matches = atomic_load_explicit(&fg_prev_ready, memory_order_acquire)
                            && fg_prev_color != nil
                            && fg_prev_w == (u64)out_w && fg_prev_h == (u64)out_h
                            && fg_prev_fmt == (u64)src.pixelFormat
                            && (fg_prev_usage & (u64)col_u) == (u64)col_u;
                        int bo_rem = atomic_load_explicit(&fg_backoff_rem, memory_order_relaxed);
                        if (bo_rem > 0) {
                            atomic_store_explicit(&fg_backoff_rem, bo_rem - 1, memory_order_relaxed);
                            drawable_interp = nil;
                        }
                        if (!prev_matches || !drawable_interp) {
                            id<MTLTexture> seed = mfx_ensure_private_tex(
                                &fg_prev_color, &fg_prev_w, &fg_prev_h, &fg_prev_fmt, &fg_prev_usage,
                                out_w, out_h, src.pixelFormat, col_u, nil);
                            if (seed) {
                                fg_seed_dst = seed;
                                fg_seeded_this_frame = 1;
                                atomic_store_explicit(&fg_prev_ready, 1, memory_order_release);
                                fg_need_reset = 1;
                                fg_prev_time_ns = now_ns();
                            } else {
                                atomic_store_explicit(&fg_prev_ready, 0, memory_order_release);
                                fg_need_reset = 1;
                            }
                            drawable_interp = nil;
                        } else {
                            NSMutableArray *fg_retain = [NSMutableArray new];
                            id<MTLTexture> cur_c = mfx_ensure_private_tex(
                                &fg_curr_color, &fg_curr_w, &fg_curr_h, &fg_curr_fmt, &fg_curr_usage,
                                out_w, out_h, src.pixelFormat, col_u, fg_retain);
                            id<MTLTexture> out_c = mfx_ensure_private_tex(
                                &fg_interp_out, &fg_out_w, &fg_out_h, &fg_out_fmt, &fg_out_usage,
                                out_w, out_h, src.pixelFormat, out_u, fg_retain);
                            if (cur_c && out_c) {
                                commit_residency_fg();

                                u64 now_fg = now_ns();
                                double elapsed_s = (fg_prev_time_ns > 0 && now_fg > fg_prev_time_ns)
                                    ? (double)(now_fg - fg_prev_time_ns) * 1e-9 : (1.0 / 30.0);
                                fg_prev_time_ns = now_fg;
                                // Drop-aware FG backoff: if real frame pacing hitched (>85 ms),
                                // briefly pause interpolation instead of piling GPU work onto an
                                // overloaded frame, then resume cleanly with reset history.
                                if (elapsed_s > 0.085 && elapsed_s < 0.5) {
                                    atomic_store_explicit(&fg_backoff_rem, fg_backoff_len, memory_order_relaxed);
                                    if (fg_backoff_len < 120) fg_backoff_len *= 2;
                                    fg_need_reset = 1;
                                } else if (elapsed_s <= 0.055) {
                                    fg_backoff_len = 15;
                                }
                                if (elapsed_s > 0.25) {
                                    fg_need_reset = 1;
                                    fg_ema_dt = 1.0 / 30.0;
                                    fg_pace_err = 0.0;
                                } else {
                                    double clamped_e = elapsed_s < 0.008 ? 0.008 : (elapsed_s > 0.125 ? 0.125 : elapsed_s);
                                    fg_ema_dt = 0.85 * fg_ema_dt + 0.15 * clamped_e;
                                }
                                float dt = (float)elapsed_s;
                                if (dt < 0.008f) dt = 0.008f;
                                if (dt > 0.125f) dt = 0.125f;
                                // Pace real frames on the display's refresh grid via a fractional
                                // tick accumulator so non-divisor rates (e.g. 30->60 FPS on a 100 Hz
                                // display = 1.67 ticks -> 1/2/2 cadence) reach full 2x FPS instead
                                // of rounding up to 2 ticks (50 FPS cap), while integer divisors
                                // (25->50 on 100 Hz, 30->60 on 120 Hz) stay locked to exact ticks.
                                if (fg_need_reset) fg_pace_err = 0.0;
                                int disp_hz = atomic_load_explicit(&display_max_fps, memory_order_relaxed);
                                double refresh_s = (disp_hz >= 24 && disp_hz <= 240) ? (1.0 / (double)disp_hz) : (1.0 / 60.0);
                                double target_half = fg_ema_dt * 0.5;
                                double exact_ticks = target_half / refresh_s;
                                fg_pace_err += exact_ticks;
                                long ticks = (long)floor(fg_pace_err + 1e-6);
                                if (ticks < 1) ticks = 1;
                                fg_pace_err -= (double)ticks;
                                if (fg_pace_err < -1.0) fg_pace_err = 0.0;
                                if (fg_pace_err > 1.0) fg_pace_err = 1.0;
                                double half_dt = ((double)ticks - 0.35) * refresh_s;
                                if (half_dt < 0.004) half_dt = 0.004;
                                if (half_dt > 0.028) half_dt = 0.028;

                                // MTLFXFrameInterpolator expects motionVectorScale in inputWidth x inputHeight
                                // pixel units and internally scales to outputWidth x outputHeight.
                                float mv_sx = fg_mv_scale_custom ? fg_mv_sx : fg_snap_mv_sx;
                                float mv_sy = fg_mv_scale_custom ? fg_mv_sy : fg_snap_mv_sy;

                                // Default `PALMERA_METAL_FG_OVERLAP=0` (opt-in `=1`): on Apple Silicon
                                // unified memory, overlapping ANE interpolation + 2x present passes
                                // against Frame N+1's bandwidth-bound compute/render thrashes SLC
                                // bandwidth (+4.2 ms cb); keeping them serialized hits full 50 FPS.
                                static int fg_overlap_env = -1;
                                if (fg_overlap_env < 0) {
                                    const char *ov = getenv("PALMERA_METAL_FG_OVERLAP");
                                    fg_overlap_env = (ov && strcmp(ov, "1") == 0);
                                }
                                int fg_overlap = (fg_overlap_env && fg_fence != nil && a->overlay == 0);
                                id<MTLFence> fg_chain_fence = fg_overlap ? fg_fence : fence;

                                id<MTLCommandBuffer> cb_interp = [queue commandBuffer];
                                id<MTLBlitCommandEncoder> fg_blit = [cb_interp blitCommandEncoder];
                                [fg_blit waitForFence:fence];
                                if (rfence_count > 0) {
                                    wait_rfences_blit(fg_blit);
                                    clear_rfences();
                                }
                                if (fg_fence_pending) {
                                    [fg_blit waitForFence:fg_fence];
                                    fg_fence_pending = 0;
                                }
                                [fg_blit copyFromTexture:src sourceSlice:0 sourceLevel:0
                                            sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(out_w, out_h, 1)
                                               toTexture:cur_c destinationSlice:0 destinationLevel:0
                                       destinationOrigin:MTLOriginMake(0, 0, 0)];
                                // Signal `fence` right after copying `src -> cur_c` so Frame N+1
                                // starts immediately while ANE interpolation + both present passes
                                // run asynchronously behind `fg_fence` on double-buffered snapshots.
                                [fg_blit updateFence:fence];
                                if (fg_overlap) [fg_blit updateFence:fg_fence];
                                [fg_blit endEncoding];

                                fg.colorTexture = cur_c;
                                fg.prevColorTexture = fg_prev_color;
                                fg.depthTexture = snap_d;
                                fg.motionTexture = snap_m;
                                fg.uiTexture = nil;
                                fg.uiTextureComposited = NO;
                                fg.outputTexture = out_c;
                                fg.motionVectorScaleX = mv_sx;
                                fg.motionVectorScaleY = mv_sy;
                                // `src` at present() has already been de-jittered by K_TEMPORAL_UPSCALE
                                // (MTLFXTemporalScaler), so pass 0 jitter to MTLFXFrameInterpolator.
                                fg.jitterOffsetX = 0.0f;
                                fg.jitterOffsetY = 0.0f;
                                float fg_dt = (fg_snap_dt > 0.0f && isfinite(fg_snap_dt)) ? fg_snap_dt : dt;
                                if (fg_dt < 0.004f) fg_dt = 0.004f;
                                if (fg_dt > 0.25f) fg_dt = 0.25f;
                                float near_p = (isfinite(fg_snap_near) && fg_snap_near > 0.0f) ? fg_snap_near : 0.1f;
                                float far_p = (isfinite(fg_snap_far) && fg_snap_far > near_p) ? fg_snap_far : 1000.0f;
                                float fov_d = (isfinite(fg_snap_fov) && fg_snap_fov > 0.0f && fg_snap_fov < 180.0f) ? fg_snap_fov : 60.0f;
                                fg.deltaTime = fg_dt;
                                fg.nearPlane = near_p;
                                fg.farPlane = far_p;
                                fg.fieldOfView = fov_d;
                                fg.aspectRatio = (float)out_w / (float)out_h;
                                fg.shouldResetHistory = (fg_need_reset || fg_snap_reset) ? YES : NO;
                                fg.depthReversed = fg_snap_depth_rev ? YES : NO;
                                fg.fence = fg_chain_fence;
                                [fg encodeToCommandBuffer:cb_interp];
                                fg.colorTexture = nil;
                                fg.prevColorTexture = nil;
                                fg.depthTexture = nil;
                                fg.motionTexture = nil;
                                fg.uiTexture = nil;
                                fg.outputTexture = nil;
                                fg_need_reset = 0;

                                u64 fg_seq = ++fg_interp_count;
                                if (fg_seq == 1) {
                                    fprintf(stderr,
                                            "palmera_metal: MetalFX Frame Generation active (world=%lux%lu fmt=%lu, mv/depth=%lux%lu, mv_scale=%.2f,%.2f, drawable=%lux%lu, overlap=%d)\n",
                                            (unsigned long)out_w, (unsigned long)out_h, (unsigned long)src.pixelFormat,
                                            (unsigned long)in_w, (unsigned long)in_h, mv_sx, mv_sy,
                                            (unsigned long)drawable_interp.texture.width, (unsigned long)drawable_interp.texture.height,
                                            fg_overlap);
                                }

                                id<MTLTexture> itarget = drawable_interp.texture;
                                MTLViewport ivp;
                                MTLScissorRect isc;
                                int iletterboxed = 0;
                                present_fit_rect(out_c, itarget, &ivp, &isc, &iletterboxed);
                                id<MTLTexture> ipresent_tex = maybe_upscale_present(
                                    cb_interp, out_c, (NSUInteger)ivp.width, (NSUInteger)ivp.height,
                                    0, fg_chain_fence, fg_retain);
                                MTLRenderPassDescriptor *ipass = [MTLRenderPassDescriptor renderPassDescriptor];
                                ipass.colorAttachments[0].texture = itarget;
                                ipass.colorAttachments[0].storeAction = MTLStoreActionStore;
                                if (iletterboxed) {
                                    ipass.colorAttachments[0].loadAction = MTLLoadActionClear;
                                    ipass.colorAttachments[0].clearColor = MTLClearColorMake(0.0, 0.0, 0.0, 1.0);
                                } else {
                                    ipass.colorAttachments[0].loadAction = MTLLoadActionDontCare;
                                }
                                id<MTLRenderCommandEncoder> ienc = [cb_interp renderCommandEncoderWithDescriptor:ipass];
                                [ienc waitForFence:fg_chain_fence beforeStages:MTLRenderStageFragment];
                                if (iletterboxed) {
                                    [ienc setViewport:ivp];
                                    [ienc setScissorRect:isc];
                                }
                                [ienc setRenderPipelineState:pipeline];
                                [ienc setFragmentTexture:ipresent_tex atIndex:0];
                                [ienc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                                if (a->overlay && overlay_pipeline) {
                                    [ienc setRenderPipelineState:overlay_pipeline];
                                    [ienc setFragmentTexture:OBJ(a->overlay) atIndex:0];
                                    [ienc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                                }
                                if (fps_overlay_enabled() && fps_hud_pipeline) {
                                    struct fps_hud_uniform ihud;
                                    fill_fps_hud(&ihud, (float)ivp.width, (float)ivp.height, 2, 1);
                                    [ienc setRenderPipelineState:fps_hud_pipeline];
                                    [ienc setVertexBytes:&ihud length:sizeof(ihud) atIndex:0];
                                    [ienc setFragmentBytes:&ihud length:sizeof(ihud) atIndex:0];
                                    [ienc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
                                }
                                [ienc updateFence:fg_chain_fence afterStages:MTLRenderStageFragment];
                                [ienc endEncoding];

                                [fg_retain addObject:fg];
                                [fg_retain addObject:snap_d];
                                [fg_retain addObject:snap_m];
                                [cb_interp addCompletedHandler:^(id<MTLCommandBuffer> done) {
                                    (void)fg_retain;
                                    if (done.status == MTLCommandBufferStatusError) {
                                        if (error_word) atomic_fetch_add(error_word, 1);
                                        static _Atomic u64 fgsaid;
                                        if (atomic_fetch_add(&fgsaid, 1) < 4)
                                            fprintf(stderr, "palmera_metal: fg interp command buffer failed: code %ld, %s\n",
                                                    (long)done.error.code, done.error.localizedDescription.UTF8String ?: "?");
                                    } else if (gpu_word && done.status == MTLCommandBufferStatusCompleted
                                               && done.GPUEndTime > done.GPUStartTime && (done.GPUEndTime - done.GPUStartTime) < 60.0) {
                                        u64 cb_ns = (u64)((done.GPUEndTime - done.GPUStartTime) * 1e9);
                                        atomic_fetch_add(gpu_word, cb_ns);
                                    }
                                }];
                                [cb_interp presentDrawable:drawable_interp];
                                attach_residency(cb_interp);
                                [cb_interp commit];

                                // Swap fg_prev_color <-> fg_curr_color for O(1) history handoff
                                // and present the already-copied `cur_c` as the paced real frame.
                                present_src = cur_c;
                                id<MTLTexture> tmp_t = fg_prev_color; fg_prev_color = fg_curr_color; fg_curr_color = tmp_t;
                                u64 tmp_u;
                                tmp_u = fg_prev_w; fg_prev_w = fg_curr_w; fg_curr_w = tmp_u;
                                tmp_u = fg_prev_h; fg_prev_h = fg_curr_h; fg_curr_h = tmp_u;
                                tmp_u = fg_prev_fmt; fg_prev_fmt = fg_curr_fmt; fg_curr_fmt = tmp_u;
                                tmp_u = fg_prev_usage; fg_prev_usage = fg_curr_usage; fg_curr_usage = tmp_u;
                                if (fg_overlap) {
                                    fg_snap_slot ^= 1;
                                    fg_overlap_active = 1;
                                }

                                fg_paced_real = 1;
                                fg_pace_dt = half_dt;
                                drawable_interp = nil;
                            } else {
                                drawable_interp = nil;
                            }
                        }
                    } else {
                        drawable_interp = nil;
                    }
                } else {
                    drawable_interp = nil;
                }
#else
                (void)snap_w; (void)snap_h;
                drawable_interp = nil;
#endif
            }
            if (!fg_seeded_this_frame && !fg_paced_real) {
                // Frames without a usable depth/MV snapshot (e.g. menus): reset history.
                atomic_store_explicit(&fg_prev_ready, 0, memory_order_release);
                fg_need_reset = 1;
                drawable_interp = nil;
            }
        }
        id<MTLCommandBuffer> commands = [queue commandBuffer];
        if (__builtin_expect(fg_seeded_this_frame && fg_seed_dst != nil && present_src != nil, 0)) {
            commit_residency_fg();
            id<MTLBlitCommandEncoder> sblit = [commands blitCommandEncoder];
            [sblit waitForFence:fence];
            if (rfence_count > 0) {
                wait_rfences_blit(sblit);
                clear_rfences();
            }
            if (fg_fence_pending) {
                [sblit waitForFence:fg_fence];
                fg_fence_pending = 0;
            }
            [sblit copyFromTexture:present_src sourceSlice:0 sourceLevel:0
                      sourceOrigin:MTLOriginMake(0, 0, 0)
                        sourceSize:MTLSizeMake(present_src.width, present_src.height, 1)
                         toTexture:fg_seed_dst destinationSlice:0 destinationLevel:0
                 destinationOrigin:MTLOriginMake(0, 0, 0)];
            [sblit updateFence:fence];
            [sblit endEncoding];
        }
        NSMutableArray *present_retain = nil;
        id<MTLTexture> present_draw_src = present_src;
        if (present_src && present_upscale_enabled()
            && (NSUInteger)vp.width > present_src.width
            && (NSUInteger)vp.height > present_src.height) {
            id<MTLFence> pfence = fg_overlap_active ? fg_fence : fence;
            if (!fg_overlap_active && (rfence_count > 0 || fg_fence_pending)) {
                id<MTLBlitCommandEncoder> psync = [commands blitCommandEncoder];
                [psync waitForFence:fence];
                if (rfence_count > 0) {
                    wait_rfences_blit(psync);
                    clear_rfences();
                }
                if (fg_fence_pending) {
                    [psync waitForFence:fg_fence];
                    fg_fence_pending = 0;
                }
                [psync updateFence:fence];
                [psync endEncoding];
            }
            present_retain = [NSMutableArray new];
            present_draw_src = maybe_upscale_present(
                commands, present_src, (NSUInteger)vp.width, (NSUInteger)vp.height,
                1, pfence, present_retain);
        }
        id<MTLRenderCommandEncoder> encoder = [commands renderCommandEncoderWithDescriptor:pass];
        // After every encoder submitted before it, and before the next frame
        // overwrites the presented texture (all untracked).
        if (fg_overlap_active) {
            [encoder waitForFence:fg_fence beforeStages:MTLRenderStageFragment];
        } else {
            [encoder waitForFence:fence beforeStages:MTLRenderStageFragment];
            if (fg_fence_pending) {
                [encoder waitForFence:fg_fence beforeStages:MTLRenderStageFragment];
                fg_fence_pending = 0;
            }
        }
        wait_rfences_render(encoder, MTLRenderStageFragment);
        if (letterboxed) {
            [encoder setViewport:vp];
            [encoder setScissorRect:sc];
        }
        if (pipeline) {
            [encoder setRenderPipelineState:pipeline];
            [encoder setFragmentTexture:present_draw_src atIndex:0];
            [encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            if (a->overlay && overlay_pipeline) {
                [encoder setRenderPipelineState:overlay_pipeline];
                [encoder setFragmentTexture:OBJ(a->overlay) atIndex:0];
                [encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            }
        }
        if (fps_overlay_enabled() && fps_hud_pipeline) {
            struct fps_hud_uniform hud;
            fill_fps_hud(&hud, (float)vp.width, (float)vp.height, fg_paced_real ? 0 : 1, fg_paced_real);
            [encoder setRenderPipelineState:fps_hud_pipeline];
            [encoder setVertexBytes:&hud length:sizeof(hud) atIndex:0];
            [encoder setFragmentBytes:&hud length:sizeof(hud) atIndex:0];
            [encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
        }
        if (fg_overlap_active) {
            [encoder updateFence:fg_fence afterStages:MTLRenderStageFragment];
            fg_fence_pending = 1;
        } else {
            [encoder updateFence:fence afterStages:MTLRenderStageFragment];
        }
        clear_rfences();
        [encoder endEncoding];
        int st_on = stats_enabled();
        u64 shown = a->frame;
        double committed = CACurrentMediaTime(), prev_committed = last_commit_at;
        last_commit_at = committed;
        [commands addCompletedHandler:^(id<MTLCommandBuffer> done) {
            (void)present_retain;
            if (st_on && done.status == MTLCommandBufferStatusCompleted && done.GPUEndTime > done.GPUStartTime)
                note_gpu_gap(done, "the present of frame", shown, committed, prev_committed);
            if (done.status == MTLCommandBufferStatusError) {
                static _Atomic u64 psaid;
                if (atomic_fetch_add(&psaid, 1) < 4)
                    fprintf(stderr, "palmera_metal: present command buffer failed: code %ld, %s\n",
                            (long)done.error.code, done.error.localizedDescription.UTF8String ?: "?");
            }
        }];
        if (fg_paced_real) {
            [commands presentDrawable:drawable afterMinimumDuration:fg_pace_dt];
        } else {
            [commands presentDrawable:drawable];
        }
        attach_residency(commands);
        [commands commit];
        maintain_residency_on_present(a->frame);
        stats_maybe_report_locked();
        pthread_mutex_unlock(&submit_lock);
        a->width = target.width;
        a->height = target.height;
        a->cpu_ns = now_ns() - start;
        a->ok = 1;
    }
    return 0;
}

// Wine implements MEM_WRITE_WATCH by keeping untouched pages at Mach
// VM_PROT_READ while VirtualQuery reports PAGE_READWRITE (and
// VirtualProtect(PAGE_READWRITE) leaves VPROT_WRITEWATCH pages
// VM_PROT_READ). On Apple Silicon, newBufferWithBytesNoCopy maps
// VM_PROT_READ pages read-only in the GPU MMU, so a GPU write there
// faults. Lift any writable-max read-only Mach subregions before
// wrapping so every page receives a read-write GPU mapping.
// Returns how many subregions it lifted.
static int lift_readonly(u64 va, u64 len)
{
    int lifted = 0;
    mach_vm_address_t cur = (mach_vm_address_t)va;
    mach_vm_address_t end = cur + (mach_vm_address_t)len;
    natural_t depth = 0;
    while (cur < end) {
        mach_vm_address_t reg_addr = cur;
        mach_vm_size_t reg_size = 0;
        vm_region_submap_info_data_64_t info;
        mach_msg_type_number_t count = VM_REGION_SUBMAP_INFO_COUNT_64;
        kern_return_t kr = mach_vm_region_recurse(mach_task_self(), &reg_addr, &reg_size, &depth,
                                                  (vm_region_recurse_info_t)&info, &count);
        if (kr != KERN_SUCCESS || reg_size == 0) break;
        if (info.is_submap) {
            depth++;
            continue;
        }
        if (reg_addr >= end) break;
        mach_vm_address_t seg_start = reg_addr > cur ? reg_addr : cur;
        mach_vm_address_t seg_end = reg_addr + reg_size;
        if (seg_end > end) seg_end = end;
        if (seg_end <= cur) break;
        if ((info.protection & VM_PROT_READ) && !(info.protection & VM_PROT_WRITE)
            && (info.max_protection & VM_PROT_WRITE)) {
            if (mach_vm_protect(mach_task_self(), seg_start, seg_end - seg_start, FALSE,
                                info.protection | VM_PROT_WRITE) == KERN_SUCCESS)
                lifted++;
        }
        cur = seg_end;
        depth = 0;
    }
    return lifted;
}

// 4: wraps PE memory [va, va + len) as a shared, untracked Metal buffer with
// no copy, and makes it resident. Both ends must be page-aligned.
struct wrap_args { u64 va, len, ok, handle, gpu; };
enum { WRAP_RETRIES = 2 };
static NTSTATUS wrap(void *p)
{
    struct wrap_args *a = p;
    @autoreleasepool {
        // Wine's write watch can set pages read-only again on another
        // thread between the lift and the wrap, and newBufferWithBytesNoCopy
        // then refuses the range; lift again and retry.
        lift_readonly(a->va, a->len);
        id<MTLBuffer> b = [device newBufferWithBytesNoCopy:(void *)(uintptr_t)a->va length:a->len
                                                    options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked
                                                deallocator:nil];
        for (int k = 1; !b && k <= WRAP_RETRIES; k++) {
            int lifted = lift_readonly(a->va, a->len);
            b = [device newBufferWithBytesNoCopy:(void *)(uintptr_t)a->va length:a->len
                                         options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked
                                     deallocator:nil];
            static _Atomic u64 retry_said;
            if (atomic_fetch_add(&retry_said, 1) < 16) {
                fprintf(stderr, "palmera_metal: wrap retry %d of %d (%d read-only subregions lifted again): %s\n",
                        k, WRAP_RETRIES, lifted, b ? "made" : "still refused");
            }
            if (!b && lifted == 0) break;
        }
        if (!b) {
            if (atomic_fetch_add(&wrap_refused_total, 1) < 4) {
                char why[96];
                snprintf(why, sizeof(why), "a refused wrap (va=0x%llx len=%llu)", a->va, a->len);
                say_memory(why);
            }
            return 0;
        }
        b.label = WRAP_LABEL;
        make_resident_wrap(b);
        atomic_fetch_add(&res_wrap_cnt, 1);
        atomic_fetch_add(&res_wrap_bytes, (u64)b.allocatedSize);
        a->handle = hand_out(b);
        a->gpu = b.gpuAddress;
        a->ok = 1;
    }
    return 0;
}

// 5: releases a handle (any object this library handed out); a buffer or
// texture also leaves the residency set.
// Per-compute-pipeline static buffer/texture access masks (`write_mask` in bits 0..1,
// `touch_mask` in bits 2..3; 0xF = conservative both). Open-addressed table keyed by
// handle pointer for O(1) lock-free reads inside `submit()` (write-locked only on
// pipeline creation/release).
#define CPIPE_MASK_CAP 4096
static _Atomic u64 cpipe_mask_keys[CPIPE_MASK_CAP];
static _Atomic uint8_t cpipe_mask_vals[CPIPE_MASK_CAP];
static os_unfair_lock cpipe_mask_lock = OS_UNFAIR_LOCK_INIT;

static inline u64 cpipe_mask_hash(u64 h)
{
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdull;
    h ^= h >> 33;
    return h & (CPIPE_MASK_CAP - 1);
}

static void cpipe_mask_set(u64 handle, uint8_t wmask, uint8_t tmask)
{
    if (!handle) return;
    uint8_t val = (uint8_t)(((wmask & 3u) | ((tmask & 3u) << 2)) | 0x80u);
    os_unfair_lock_lock(&cpipe_mask_lock);
    u64 idx = cpipe_mask_hash(handle);
    for (u64 n = 0; n < CPIPE_MASK_CAP; n++) {
        u64 s = (idx + n) & (CPIPE_MASK_CAP - 1);
        u64 k = atomic_load_explicit(&cpipe_mask_keys[s], memory_order_relaxed);
        if (k == 0 || k == 1 || k == handle) {
            atomic_store_explicit(&cpipe_mask_vals[s], val, memory_order_relaxed);
            atomic_store_explicit(&cpipe_mask_keys[s], handle, memory_order_release);
            break;
        }
    }
    os_unfair_lock_unlock(&cpipe_mask_lock);
}

static void cpipe_mask_remove(u64 handle)
{
    if (!handle) return;
    u64 idx = cpipe_mask_hash(handle);
    // Fast probe without lock if not present.
    int found = 0;
    for (u64 n = 0; n < 32; n++) {
        u64 s = (idx + n) & (CPIPE_MASK_CAP - 1);
        u64 k = atomic_load_explicit(&cpipe_mask_keys[s], memory_order_acquire);
        if (k == handle) { found = 1; break; }
        if (k == 0) return;
    }
    if (!found) return;
    os_unfair_lock_lock(&cpipe_mask_lock);
    for (u64 n = 0; n < CPIPE_MASK_CAP; n++) {
        u64 s = (idx + n) & (CPIPE_MASK_CAP - 1);
        u64 k = atomic_load_explicit(&cpipe_mask_keys[s], memory_order_relaxed);
        if (k == handle) {
            atomic_store_explicit(&cpipe_mask_vals[s], 0x8fu, memory_order_relaxed);
            atomic_store_explicit(&cpipe_mask_keys[s], 1, memory_order_release);
            break;
        }
        if (k == 0) break;
    }
    os_unfair_lock_unlock(&cpipe_mask_lock);
}

static inline uint8_t cpipe_mask_get(u64 handle)
{
    if (!handle) return 0x0fu;
    u64 idx = cpipe_mask_hash(handle);
    for (u64 n = 0; n < 32; n++) {
        u64 s = (idx + n) & (CPIPE_MASK_CAP - 1);
        u64 k = atomic_load_explicit(&cpipe_mask_keys[s], memory_order_acquire);
        if (k == handle) return atomic_load_explicit(&cpipe_mask_vals[s], memory_order_relaxed) & 0x0fu;
        if (k == 0) break;
    }
    return 0x0fu;
}

static void prune_empty_tex_heaps(void);
struct release_args { u64 handle; };
static NTSTATUS release_handle(void *p)
{
    struct release_args *a = p;
    cpipe_mask_remove(a->handle);
    @autoreleasepool {
        id object = (__bridge_transfer id)(void *)(uintptr_t)a->handle;
        // Heap-backed resources stay resident via their owning MTLHeap, and
        // texture/buffer views stay resident via their parent; none of them
        // are added to or removed from the residency set individually.
        int from_heap = [object conformsToProtocol:@protocol(MTLResource)] && [(id<MTLResource>)object heap] != nil;
        int is_view = [object conformsToProtocol:@protocol(MTLTexture)]
            && ([(id<MTLTexture>)object parentTexture] != nil || [(id<MTLTexture>)object buffer] != nil);
        if (!from_heap && !is_view && [object conformsToProtocol:@protocol(MTLAllocation)]) {
            u64 sz = (u64)[(id<MTLAllocation>)object allocatedSize];
            int is_churn = 0;
            if ([object conformsToProtocol:@protocol(MTLTexture)]) {
                is_churn = 1;
                atomic_fetch_sub(&res_stex_cnt, 1);
                atomic_fetch_sub(&res_stex_bytes, sz);
            } else if ([object conformsToProtocol:@protocol(MTLBuffer)]) {
                if ([(id<MTLBuffer>)object label] == WRAP_LABEL) {
                    is_churn = 1;
                    atomic_fetch_sub(&res_wrap_cnt, 1);
                    atomic_fetch_sub(&res_wrap_bytes, sz);
                } else {
                    atomic_fetch_sub(&res_sbuf_cnt, 1);
                    atomic_fetch_sub(&res_sbuf_bytes, sz);
                }
            }
            if (is_churn) {
                unmake_resident_wrap(object, sz);
            } else {
                os_unfair_lock_lock(&residency_lock);
                [residency removeAllocation:object];
                residency_removed++;
                residency_removed_bytes += sz;
                os_unfair_lock_unlock(&residency_lock);
            }
        }
        object = nil;
        if (from_heap) {
            if ((atomic_fetch_add(&heap_releases, 1) & 15) == 15)
                prune_empty_tex_heaps();
        }
    }
    return 0;
}

// The converter's C API (Apple's Metal shader converter), loaded at run time
// from PALMERA_MSC_LIB. The shader's DXIL container carries its root
// signature, which the converter honours.
typedef struct IRCompiler IRCompiler;
typedef struct IRObject IRObject;
typedef struct IRError IRError;
typedef struct IRMetalLibBinary IRMetalLibBinary;
typedef struct IRShaderReflection IRShaderReflection;
static struct {
    IRCompiler *(*CompilerCreate)(void);
    void (*CompilerDestroy)(IRCompiler *);
    IRObject *(*ObjectCreateFromDXIL)(const uint8_t *, size_t, int);
    IRObject *(*CompileAndLink)(IRCompiler *, const char *, const IRObject *, IRError **);
    int (*ObjectStage)(const IRObject *);
    IRMetalLibBinary *(*LibCreate)(void);
    bool (*ObjectLib)(const IRObject *, int, IRMetalLibBinary *);
    size_t (*LibSize)(const IRMetalLibBinary *);
    size_t (*LibBytes)(const IRMetalLibBinary *, uint8_t *);
    void (*LibDestroy)(IRMetalLibBinary *);
    uint32_t (*ErrorCode)(const IRError *);
    void (*ErrorDestroy)(IRError *);
    IRShaderReflection *(*ReflCreate)(void);
    bool (*ObjectRefl)(const IRObject *, int, IRShaderReflection *);
    const char *(*ReflEntry)(const IRShaderReflection *);
    const char *(*ReflJSON)(const IRShaderReflection *);
    void (*ReflReleaseString)(const char *);
    void (*ReflDestroy)(IRShaderReflection *);
    void (*ObjectDestroy)(IRObject *);
    // Geometry emulation; may be missing (then kind 3 pipelines are refused).
    void (*EnableEmulation)(IRCompiler *, bool);
    void (*HasGeometryShader)(IRCompiler *, bool);
    void (*InputTopology)(IRCompiler *, int);
    // Dual-source blending (IRDualSourceBlendingConfiguration); may be missing.
    void (*DualSource)(IRCompiler *, int);
    // The settings D3DMetal makes (`configure`); each may be missing.
    void (*CompatibilityFlags)(IRCompiler *, uint64_t);
    void (*MinimumFamily)(IRCompiler *, int);
    void (*Yield)(IRCompiler *, bool, int, uint16_t, uint16_t);
    void (*GloballyCoherent)(IRCompiler *, bool);
    void (*FP64Emulation)(IRCompiler *, bool);
    void (*FloatToUnorm)(IRCompiler *, bool);
    void (*PayloadReadWA)(IRCompiler *, bool);
    void (*ShaderDetection)(IRCompiler *, bool);
} ir;
static pthread_mutex_t converter_lock = PTHREAD_MUTEX_INITIALIZER;

static int load_converter(char *err, size_t errlen)
{
    pthread_mutex_lock(&converter_lock);
    int ok = ir.CompilerCreate != NULL;
    if (!ok) {
        const char *path = getenv("PALMERA_MSC_LIB");
        void *h = path ? dlopen(path, RTLD_NOW | RTLD_LOCAL) : NULL;
        ok = h != NULL;
        if (!h) snprintf(err, errlen, "dlopen %s: %s", path ? path : "(PALMERA_MSC_LIB unset)", dlerror());
#define SYM(field, name) if (ok && !(*(void **)&ir.field = dlsym(h, name))) { snprintf(err, errlen, "missing %s", name); ok = 0; }
        SYM(CompilerDestroy, "IRCompilerDestroy")
        SYM(ObjectCreateFromDXIL, "IRObjectCreateFromDXIL") SYM(CompileAndLink, "IRCompilerAllocCompileAndLink")
        SYM(ObjectStage, "IRObjectGetMetalIRShaderStage") SYM(LibCreate, "IRMetalLibBinaryCreate")
        SYM(ObjectLib, "IRObjectGetMetalLibBinary") SYM(LibSize, "IRMetalLibGetBytecodeSize")
        SYM(LibBytes, "IRMetalLibGetBytecode") SYM(LibDestroy, "IRMetalLibBinaryDestroy")
        SYM(ErrorCode, "IRErrorGetCode") SYM(ErrorDestroy, "IRErrorDestroy")
        SYM(ReflCreate, "IRShaderReflectionCreate") SYM(ObjectRefl, "IRObjectGetReflection")
        SYM(ReflEntry, "IRShaderReflectionGetEntryPointFunctionName") SYM(ReflDestroy, "IRShaderReflectionDestroy")
        SYM(ReflJSON, "IRShaderReflectionCopyJSONString") SYM(ReflReleaseString, "IRShaderReflectionReleaseString")
        SYM(ObjectDestroy, "IRObjectDestroy")
        if (ok) {
            *(void **)&ir.EnableEmulation = dlsym(h, "IRCompilerEnableGeometryAndTessellationEmulation");
            *(void **)&ir.HasGeometryShader = dlsym(h, "IRCompilerSetHasGeometryShader");
            *(void **)&ir.InputTopology = dlsym(h, "IRCompilerSetInputTopology");
            *(void **)&ir.DualSource = dlsym(h, "IRCompilerSetDualSourceBlendingConfiguration");
            *(void **)&ir.CompatibilityFlags = dlsym(h, "IRCompilerSetCompatibilityFlags");
            *(void **)&ir.MinimumFamily = dlsym(h, "IRCompilerSetMinimumGPUFamily");
            // C++ entries of the converter D3DMetal ships, by their mangled names.
            *(void **)&ir.Yield = dlsym(h, "_Z21IRCompilerEnableYieldP10IRCompilerb17DXIL2AIRYieldModett");
            *(void **)&ir.GloballyCoherent = dlsym(h, "_Z33IRCompilerSupportGloballyCoherentP10IRCompilerb");
            *(void **)&ir.FP64Emulation = dlsym(h, "_Z29IRCompilerEnableFP64EmulationP10IRCompilerb");
            *(void **)&ir.FloatToUnorm = dlsym(h, "_Z27IRCompilerPatchFloatToUnormP10IRCompilerb");
            *(void **)&ir.PayloadReadWA = dlsym(h, "_Z32IRCompilerEnableGOSPayloadReadWAP10IRCompilerb");
            *(void **)&ir.ShaderDetection = dlsym(h, "_Z31IRCompilerEnableShaderDetectionP10IRCompilerb");
        }
        // Last: the other calls test this one to know the table is whole.
        SYM(CompilerCreate, "IRCompilerCreate")
#undef SYM
    }
    pthread_mutex_unlock(&converter_lock);
    return ok;
}

static int fast_ir_mode(void)
{
    static int mode = -1;
    if (mode < 0) {
        const char *v = getenv("PALMERA_METAL_FAST_IR");
        if (v && (!strcmp(v, "nan") || !strcmp(v, "safe"))) {
            mode = 3;
        } else {
            mode = (v && v[0]) ? atoi(v) : 3;
        }
    }
    return mode;
}

static uint64_t ir_compat_flags(void)
{
    int family = gpu_family;
    int fast = fast_ir_mode();
    // Bounds check 1, positions inf to NaN 2, minimum LOD clamp 4, LOD bias 8
    // (below Apple 10), position invariance 16, sample NaN to zero 32 (below
    // Apple 10), D3DMetal's 0x80 and 0x100 (below Apple 8 only), and 0x600.
    // Bit 0x100 is omitted on Apple 8/9 GPUs where it causes flat-colour panels
    // and zeroed deferred lighting/sky HDR outputs.
    uint64_t flags = 1 | 2 | 4 | 16 | 0x80 | 0x600;
    if (family < 1010) flags |= 8 | 32;
    if (family < 1008) flags |= 0x100;
    if (fast == 3) {
        // Safe fast IR (`nan`/`safe`, default): drop loop yield for speed while
        // keeping hardware bounds checks (bit 1) and sample-NaN-to-zero (bit 32)
        // so out-of-bounds tile/edge reads never inject garbage/Inf into HDR
        // bloom or DOF tile classification.
    } else if (fast >= 1) {
        flags &= ~(uint64_t)(1 | 32);
    }
    if (fast == 2) flags &= ~(uint64_t)(2 | 16 | 0x100);
    return flags;
}

// Inspects a DXBC/DXIL container header for `SFI0` double-precision usage
// (bit 0) and `DXIL` program type (geometry=2, mesh=13, amplification=14) so
// plain compute/vertex/pixel shaders without FP64 do not pay for unused
// FP64 emulation or geometry/object payload read workarounds in MSC.
static void dxil_inspect(const uint8_t *buf, size_t len, int *has_fp64, int *needs_payload_wa)
{
    *has_fp64 = 1;
    *needs_payload_wa = 1;
    if (!buf || len < 32 || memcmp(buf, "DXBC", 4) != 0) return;
    uint32_t parts = 0;
    memcpy(&parts, buf + 28, 4);
    if (parts == 0 || parts > 64 || 32 + (size_t)parts * 4 > len) return;
    int saw_sfi0 = 0, saw_dxil = 0;
    for (uint32_t i = 0; i < parts; i++) {
        uint32_t off = 0;
        memcpy(&off, buf + 32 + i * 4, 4);
        if ((size_t)off + 8 > len) continue;
        uint32_t sz = 0;
        memcpy(&sz, buf + off + 4, 4);
        if ((size_t)off + 8 + sz > len) continue;
        if (!saw_sfi0 && memcmp(buf + off, "SFI0", 4) == 0 && sz >= 8) {
            uint64_t sfi0 = 0;
            memcpy(&sfi0, buf + off + 8, 8);
            *has_fp64 = (sfi0 & 1ull) != 0;
            saw_sfi0 = 1;
        } else if (!saw_dxil && memcmp(buf + off, "DXIL", 4) == 0 && sz >= 4) {
            uint32_t prog_ver = 0;
            memcpy(&prog_ver, buf + off + 8, 4);
            uint32_t ptype = (prog_ver >> 16) & 0xffffu;
            // Geometry (2), Mesh (13), Amplification/Object (14) use GOS payloads.
            *needs_payload_wa = (ptype == 2 || ptype == 13 || ptype == 14) ? 1 : 0;
            saw_dxil = 1;
        }
    }
}

// How convert() takes a program: by itself, or as one of the converter's
// geometry emulation: a vertex program feeding a geometry program (its
// object function) or the geometry program (a mesh function).
enum { PLAIN = 0, EMULATED_VERTEX = 1, EMULATED_GEOMETRY = 2 };

// Configure the shader converter with bounds checks, loop yield on Apple 9/10,
// globally coherent views, FP64 emulation (only when SFI0 declares doubles),
// GOS payload WA (only for mesh/object/geometry stages), and family workarounds
// for the highest GPU family supported by the device (up to Apple 10).
static void configure_for(IRCompiler *compiler, int mode, int has_fp64, int needs_payload_wa)
{
    int family = gpu_family;
    int fast = fast_ir_mode();
    int yield = (fast == 0) && (family == 1009 || family == 1010);
    uint64_t flags = ir_compat_flags();
    if (ir.CompatibilityFlags) ir.CompatibilityFlags(compiler, flags);
    if (ir.MinimumFamily) ir.MinimumFamily(compiler, family);
    if (ir.Yield) ir.Yield(compiler, yield, yield ? 3 : 0, yield ? 128 : 0, yield ? 2048 : 0);
    if (ir.GloballyCoherent) ir.GloballyCoherent(compiler, fast == 2 ? 0 : 1);
    if (ir.FP64Emulation) ir.FP64Emulation(compiler, (fast == 2 || !has_fp64) ? 0 : 1);
    if (ir.FloatToUnorm) ir.FloatToUnorm(compiler, 1);
    if (ir.PayloadReadWA) ir.PayloadReadWA(compiler, (mode != PLAIN || needs_payload_wa) ? 1 : 0);
    if (ir.ShaderDetection) ir.ShaderDetection(compiler, family >= 1008);
}

// The attribute index the converter gave vertex input `name` (its
// "vertex_inputs" entry's "index"), or -1 if the program reads no such input.
static long vertex_input_index(NSString *json, const char *name)
{
    const char *text = json.UTF8String;
    const char *start = text ? strstr(text, "\"vertex_inputs\":[") : NULL;
    if (!start) return -1;
    const char *end = strchr(start, ']');
    char key[64];
    snprintf(key, sizeof(key), "\"name\":\"%s\"", name);
    const char *at = strstr(start, key);
    if (!at || (end && at > end)) return -1;
    const char *object = at;
    while (object > start && *object != '{') object--;
    const char *index = strstr(object, "\"index\":");
    return index && index < at ? strtol(index + 8, NULL, 10) : -1;
}

// "name":number in a reflection's text, else `otherwise`.
static long number(NSString *json, const char *name, long otherwise)
{
    const char *text = json.UTF8String;
    char key[96];
    snprintf(key, sizeof(key), "\"%s\":", name);
    const char *at = text ? strstr(text, key) : NULL;
    long value;
    return at && sscanf(at + strlen(key), "%ld", &value) == 1 ? value : otherwise;
}

static NSString *ir_cache_key(u64 dxil, u64 len, int mode, int dual)
{
    CC_SHA256_CTX ctx;
    CC_SHA256_Init(&ctx);
    uint32_t hdr[3] = {(uint32_t)mode, (uint32_t)dual, (uint32_t)gpu_family};
    CC_SHA256_Update(&ctx, hdr, sizeof(hdr));
    uint64_t flags = ir_compat_flags();
    CC_SHA256_Update(&ctx, &flags, sizeof(flags));
    int fast = fast_ir_mode();
    if (fast) {
        uint32_t fv = (uint32_t)fast;
        CC_SHA256_Update(&ctx, &fv, sizeof(fv));
    }
    CC_SHA256_Update(&ctx, (const void *)(uintptr_t)dxil, (CC_LONG)len);
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256_Final(digest, &ctx);
    char hex[CC_SHA256_DIGEST_LENGTH * 2 + 1];
    static const char d[] = "0123456789abcdef";
    for (int i = 0; i < CC_SHA256_DIGEST_LENGTH; i++) {
        hex[i * 2] = d[digest[i] >> 4];
        hex[i * 2 + 1] = d[digest[i] & 15];
    }
    hex[CC_SHA256_DIGEST_LENGTH * 2] = 0;
    return [NSString stringWithUTF8String:hex];
}

static void on_big_stack(void (^body)(void));

// Converts one DXIL container (carrying its root signature) to a Metal
// function; with `json`, the converter's reflection as text. The emulated
// programs are specialized with the vertex program's output size,
// `*vertex_output` (the vertex program sets it). A pixel program for
// dual-source blending (`dual`) writes its second target as the first
// target's second source. Uses an in-memory and on-disk IR cache; only
// cache misses invoke `libmetalirconverter` (on a big stack).
static id<MTLFunction> convert_as(u64 dxil, u64 len, int mode, long *vertex_output, int dual, char *err, size_t errlen, NSString **json)
{
    static const uint32_t IR_MAGIC = 0x564D4952u; // "VMIR"
    NSString *key = ir_cache_key(dxil, len, mode, dual);
    id<MTLLibrary> library = nil;
    NSString *entry = nil, *reflected = nil;

    // 1. In-memory IR cache lookup.
    atomic_store_explicit(&ir_cache_last_use_ns, now_ns(), memory_order_relaxed);
    os_unfair_lock_lock(&ir_cache_lock);
    NSArray *cached = ir_cache[key];
    os_unfair_lock_unlock(&ir_cache_lock);
    if (cached) {
        library = cached[0];
        entry = cached[1];
        NSString *r = cached[2];
        reflected = r.length ? r : nil;
    }

    // 2. On-disk IR cache lookup (F_NOCACHE to avoid polluting macOS page cache).
    NSString *file_path = (!library && ir_cache_dir) ? [ir_cache_dir stringByAppendingPathComponent:[key stringByAppendingString:@".ir"]] : nil;
    if (!library && file_path) {
        NSData *blob = read_file_nocache(file_path);
        if (blob.length >= 16) {
            const uint8_t *p = (const uint8_t *)blob.bytes;
            uint32_t h[4];
            memcpy(h, p, 16);
            if (h[0] == IR_MAGIC && (size_t)16 + h[1] + h[2] + h[3] == blob.length && h[1] > 0 && h[3] > 0) {
                NSString *e_str = [[NSString alloc] initWithBytes:p + 16 length:h[1] encoding:NSUTF8StringEncoding];
                NSString *j_str = h[2] ? [[NSString alloc] initWithBytes:p + 16 + h[1] length:h[2] encoding:NSUTF8StringEncoding] : nil;
                dispatch_data_t data = dispatch_data_create(p + 16 + h[1] + h[2], h[3], NULL, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
                NSError *lib_err = nil;
                id<MTLLibrary> lib = [device newLibraryWithData:data error:&lib_err];
                if (lib && e_str) {
                    library = lib;
                    entry = e_str;
                    reflected = j_str;
                    NSUInteger ir_cap = low_ram_mode() ? 64 : 128;
                    os_unfair_lock_lock(&ir_cache_lock);
                    if (ir_cache_dir && ir_cache.count >= ir_cap) [ir_cache removeAllObjects];
                    ir_cache[key] = @[library, entry, reflected ?: @""];
                    os_unfair_lock_unlock(&ir_cache_lock);
                }
            }
        }
    }

    // 3. Cache miss: run Apple's DXIL-to-Metal-IR converter.
    if (!library) {
        if (!load_converter(err, errlen)) return nil;
        IRCompiler *compiler = ir.CompilerCreate();
        int has_fp64 = 1, needs_payload_wa = 1;
        dxil_inspect((const uint8_t *)(uintptr_t)dxil, (size_t)len, &has_fp64, &needs_payload_wa);
        configure_for(compiler, mode, has_fp64, needs_payload_wa);
        if (dual) {
            if (!ir.DualSource) {
                snprintf(err, errlen, "this converter has no dual-source blending");
                ir.CompilerDestroy(compiler);
                return nil;
            }
            // IRDualSourceBlendingConfigurationForceEnabled.
            ir.DualSource(compiler, 1);
        }
        if (mode != PLAIN) {
            if (!ir.EnableEmulation || !ir.HasGeometryShader || !ir.InputTopology) {
                snprintf(err, errlen, "this converter has no geometry emulation");
                ir.CompilerDestroy(compiler);
                return nil;
            }
            ir.EnableEmulation(compiler, true);
            if (mode == EMULATED_VERTEX) {
                ir.HasGeometryShader(compiler, true);
                // Triangles: the only input the recorder feeds a geometry program.
                ir.InputTopology(compiler, 3);
            }
        }
        IRObject *in = ir.ObjectCreateFromDXIL((const uint8_t *)(uintptr_t)dxil, len, 0);
        __block IRError *e = NULL;
        __block IRObject *out = NULL;
        if (in) {
            on_big_stack(^{
                out = ir.CompileAndLink(compiler, NULL, in, &e);
            });
        }
        if (!out) {
            snprintf(err, errlen, "the converter refused it (error %u)", e ? ir.ErrorCode(e) : 0);
            if (e) ir.ErrorDestroy(e);
            if (in) ir.ObjectDestroy(in);
            ir.CompilerDestroy(compiler);
            return nil;
        }
        int stage = ir.ObjectStage(out);
        IRMetalLibBinary *lib = ir.LibCreate();
        NSMutableData *bytes = nil;
        if (ir.ObjectLib(out, stage, lib)) {
            bytes = [NSMutableData dataWithLength:ir.LibSize(lib)];
            ir.LibBytes(lib, bytes.mutableBytes);
        }
        entry = @"main";
        IRShaderReflection *r = ir.ReflCreate();
        if (ir.ObjectRefl(out, stage, r)) {
            if (ir.ReflEntry(r)) entry = [NSString stringWithUTF8String:ir.ReflEntry(r)];
            // Always capture reflection JSON so cache hits serve any caller needing it.
            const char *text = ir.ReflJSON(r);
            if (text) {
                reflected = [NSString stringWithUTF8String:text];
                ir.ReflReleaseString(text);
            }
        }
        ir.ReflDestroy(r);
        ir.LibDestroy(lib);
        ir.ObjectDestroy(out);
        ir.ObjectDestroy(in);
        ir.CompilerDestroy(compiler);
        if (!bytes) {
            snprintf(err, errlen, "no metallib for stage %d", stage);
            return nil;
        }
        NSError *lib_err = nil;
        dispatch_data_t data = dispatch_data_create(bytes.bytes, bytes.length, NULL, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
        library = [device newLibraryWithData:data error:&lib_err];
        if (!library) {
            snprintf(err, errlen, "newLibraryWithData: %s", lib_err.localizedDescription.UTF8String ?: "?");
            return nil;
        }
        NSUInteger ir_cap = low_ram_mode() ? 64 : 128;
        os_unfair_lock_lock(&ir_cache_lock);
        if (ir_cache_dir && ir_cache.count >= ir_cap) [ir_cache removeAllObjects];
        ir_cache[key] = @[library, entry, reflected ?: @""];
        os_unfair_lock_unlock(&ir_cache_lock);
        if (file_path) {
            NSData *e_data = [entry dataUsingEncoding:NSUTF8StringEncoding];
            NSData *j_data = reflected ? [reflected dataUsingEncoding:NSUTF8StringEncoding] : [NSData data];
            uint32_t h[4] = {IR_MAGIC, (uint32_t)e_data.length, (uint32_t)j_data.length, (uint32_t)bytes.length};
            NSMutableData *out_blob = [NSMutableData dataWithCapacity:16 + e_data.length + j_data.length + bytes.length];
            [out_blob appendBytes:h length:16];
            [out_blob appendData:e_data];
            [out_blob appendData:j_data];
            [out_blob appendData:bytes];
            NSString *tmp = [NSString stringWithFormat:@"%@.tmp.%d.%llu", file_path, (int)getpid(), (u64)(uintptr_t)pthread_self()];
            if (external_cache_path(tmp) && external_cache_path(file_path) && [out_blob writeToFile:tmp atomically:YES]) {
                if (rename(tmp.UTF8String, file_path.UTF8String) == 0)
                    evict_file_page_cache(file_path);
                else
                    unlink(tmp.UTF8String);
            } else {
                unlink(tmp.UTF8String);
            }
        }
    }

    if (json) *json = reflected;
    NSError *error = nil;
    if (mode == PLAIN) {
        id<MTLFunction> function = [library newFunctionWithName:entry];
        if (!function) snprintf(err, errlen, "no function: %s", error.localizedDescription.UTF8String ?: "");
        return function;
    }
    if (mode == EMULATED_VERTEX) {
        *vertex_output = number(reflected, "vertex_output_size_in_bytes", 0);
        entry = [entry stringByAppendingString:@".dxil_irconverter_object_shader"];
    }
    MTLFunctionConstantValues *constants = [MTLFunctionConstantValues new];
    bool tessellation = false;
    int size = (int)*vertex_output;
    [constants setConstantValue:&tessellation type:MTLDataTypeBool withName:@"tessellationEnabled"];
    [constants setConstantValue:&size type:MTLDataTypeInt withName:@"vertex_shader_output_size_fc"];
    id<MTLFunction> function = [library newFunctionWithName:entry constantValues:constants error:&error];
    if (!function) snprintf(err, errlen, "no %s: %s", entry.UTF8String, error.localizedDescription.UTF8String ?: "");
    return function;
}

static id<MTLFunction> convert(u64 dxil, u64 len, char *err, size_t errlen, NSString **json)
{
    return convert_as(dxil, len, PLAIN, NULL, 0, err, errlen, json);
}

// "name":[x,y,z] in a reflection's text, into `out`.
static void three(NSString *json, const char *name, u64 *out)
{
    const char *text = json.UTF8String;
    char key[64];
    snprintf(key, sizeof(key), "\"%s\":[", name);
    const char *at = text ? strstr(text, key) : NULL;
    unsigned x = 0, y = 0, z = 0;
    if (at && sscanf(at + strlen(key), "%u,%u,%u", &x, &y, &z) == 3) {
        out[0] = x;
        out[1] = y;
        out[2] = z;
    }
}

// Runs `body` on a thread with a 16 MiB stack (the converter recurses
// deeply; the unix-call stack is 1 MiB).
static void *run_block(void *p)
{
    void (^body)(void) = (__bridge void (^)(void))p;
    body();
    return NULL;
}
static void on_big_stack(void (^body)(void))
{
    pthread_attr_t attr;
    pthread_t thread;
    pthread_attr_init(&attr);
    pthread_attr_setstacksize(&attr, 16 << 20);
    if (pthread_create(&thread, &attr, run_block, (__bridge void *)body) == 0) pthread_join(thread, NULL);
    pthread_attr_destroy(&attr);
}

// 6: a compute pipeline from a DXIL container that carries its root
// signature; `threads` is its thread-group size.
struct pipeline_args { u64 kind, dxil, len, ok, handle, threads_x, threads_y, threads_z, convert_us, build_us; char err[256]; };

// The blit option that moves a combined depth-stencil texture's depth plane
// to or from a buffer (Metal refuses such a blit without one); none for any
// other texture.
static MTLBlitOption depth_plane_option(id<MTLTexture> t)
{
    switch (t.pixelFormat) {
    case MTLPixelFormatDepth32Float_Stencil8:
    case MTLPixelFormatDepth24Unorm_Stencil8:
        return MTLBlitOptionDepthFromDepthStencil;
    default:
        return MTLBlitOptionNone;
    }
}

static int is_transient_compiler_error(NSError *error)
{
    if (!error) return 0;
    NSString *desc = error.localizedDescription;
    if (!desc) return 0;
    return ([desc rangeOfString:@"interrupt" options:NSCaseInsensitiveSearch].location != NSNotFound
            || [desc rangeOfString:@"compiler service" options:NSCaseInsensitiveSearch].location != NSNotFound
            || [desc rangeOfString:@"XPC" options:NSCaseInsensitiveSearch].location != NSNotFound);
}

// Cap concurrent live Metal compiler XPC requests (archive hits stay unthrottled)
// and serialize transient XPC retries so worker bursts never thundering-herd
// MTLCompilerService into dropping connections.
static dispatch_semaphore_t compiler_xpc_sem(void)
{
    static dispatch_semaphore_t sem;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        const char *v = getenv("PALMERA_METAL_COMPILER_JOBS");
        long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
        long def_jobs = (ncpu > 4) ? (ncpu - 2) : 4;
        if (def_jobs > 12) def_jobs = 12;
        long n = (v && v[0]) ? strtol(v, NULL, 10) : def_jobs;
        if (n < 1) n = 1;
        if (n > 16) n = 16;
        sem = dispatch_semaphore_create(n);
    });
    return sem;
}
static pthread_mutex_t compiler_retry_lock = PTHREAD_MUTEX_INITIALIZER;

static id compile_with_retry(const char *kind_name, NSError **out_error, id (^build)(NSError **))
{
    dispatch_semaphore_t sem = compiler_xpc_sem();
    dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
    NSError *err = nil;
    id obj = build(&err);
    dispatch_semaphore_signal(sem);
    if (!obj && is_transient_compiler_error(err)) {
        pthread_mutex_lock(&compiler_retry_lock);
        for (int retry = 0; !obj && retry < 2 && is_transient_compiler_error(err); retry++) {
            fprintf(stderr, "palmera_metal: compiler service interrupted; retrying %s pipeline (%d/2)\n", kind_name, retry + 1);
            usleep((useconds_t)(100000u << retry));
            err = nil;
            dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
            obj = build(&err);
            dispatch_semaphore_signal(sem);
        }
        pthread_mutex_unlock(&compiler_retry_lock);
    }
    if (out_error) *out_error = err;
    return obj;
}

static NTSTATUS make_pipeline(void *p)
{
    struct pipeline_args *a = p;
    if ((a->kind & 0xffull) != 0) {
        SAY(a->err, "pipeline kind %llu: use the graphics entry", a->kind);
        return 0;
    }
    uint8_t wmask = (a->kind & (1ull << 16)) ? (uint8_t)((a->kind >> 8) & 3u) : 3u;
    uint8_t tmask = (a->kind & (1ull << 16)) ? (uint8_t)((a->kind >> 12) & 3u) : 3u;
    @autoreleasepool {
        u64 t = now_ns();
        NSString *json = nil;
        id<MTLFunction> function = convert(a->dxil, a->len, a->err, sizeof(a->err), &json);
        a->convert_us = (now_ns() - t) / 1000;
        if (!function) return 0;
        three(json, "tg_size", &a->threads_x);
        t = now_ns();
        NSError *error = nil;
        id<MTLComputePipelineState> pipeline = nil;
        MTLComputePipelineDescriptor *cd = [MTLComputePipelineDescriptor new];
        cd.computeFunction = function;
        u64 cthreads = a->threads_x * (a->threads_y ? a->threads_y : 1) * (a->threads_z ? a->threads_z : 1);
        if (cthreads > 0 && cthreads <= 1024) {
            cd.maxTotalThreadsPerThreadgroup = (NSUInteger)cthreads;
            if ((cthreads & 31) == 0) cd.threadGroupSizeIsMultipleOfThreadExecutionWidth = YES;
        }
        NSArray<id<MTLBinaryArchive>> *arcs = acquire_read_archives(ARCHIVE_KIND_COMPUTE);
        if (arcs) {
            cd.binaryArchives = arcs;
            pipeline = [device newComputePipelineStateWithDescriptor:cd options:MTLPipelineOptionFailOnBinaryArchiveMiss reflection:nil error:nil];
        }
        if (pipeline) {
            atomic_fetch_add(&archive_hits, 1);
        } else {
            if (arcs) atomic_fetch_add(&archive_misses, 1);
            cd.binaryArchives = nil;
            pipeline = compile_with_retry("compute", &error, ^id(NSError **e) {
                return [device newComputePipelineStateWithDescriptor:cd options:MTLPipelineOptionNone reflection:nil error:e];
            });
            if (pipeline) {
                enqueue_archive_add(ARCHIVE_KIND_COMPUTE, ^(id<MTLBinaryArchive> wa, NSString *wp) {
                    NSError *e = nil;
                    if (![wa addComputePipelineFunctionsWithDescriptor:cd error:&e]) archive_warn(&archive_add_failures, "compute pipeline registration", wp, e.localizedDescription.UTF8String);
                });
            }
        }
        a->build_us = (now_ns() - t) / 1000;
        if (!pipeline) {
            SAY(a->err, "pipeline: %s", error.localizedDescription.UTF8String ?: "?");
            return 0;
        }
        a->handle = hand_out(pipeline);
        cpipe_mask_set(a->handle, wmask, tmask);
        if (stats_enabled() >= 2) {
            gprof_note_cpipe(a->handle, (const uint8_t *)(uintptr_t)a->dxil, a->len,
                             a->threads_x, a->threads_y, a->threads_z);
        }
        a->ok = 1;
    }
    return 0;
}

// 12: a render pipeline: kind 1, a vertex and a fragment program; kind 2, a
// mesh and a fragment program (no object stage); kind 3, a vertex, a
// geometry and a fragment program, through the converter's geometry
// emulation (the vertex program as an object function, the geometry
// program as a mesh function). `fragment` may be 0 (depth only). Formats are MTLPixelFormat values; each `blend` word packs
// one target's state: enabled (bit 0), source and destination factors and
// operation for colour (bits 1-5, 6-10, 11-13) and alpha (14-18, 19-23,
// 24-26), and the MTLColorWriteMask (27-30). `topology` is the input
// MTLPrimitiveTopologyClass of a vertex pipeline. `threads` returns a mesh
// program's thread-group size; for kind 3, the vertices an object thread
// group runs (whole triangles whose outputs fit the payload), the input
// triangles a mesh thread group takes and the geometry program's instances.
// A vertex input of an input layout: the converter's name for it (the
// semantic in lower case and its index), MTLVertexFormat, byte offset, the
// title's vertex buffer slot, per instance, instance step rate.
struct vertex_input { char name[40]; u64 format, offset, slot, instanced, step_rate; };
struct graphics_args {
    u64 kind, first, first_len, geometry, geometry_len, fragment, fragment_len;
    u64 colors[8], depth, stencil, samples, alpha_to_coverage, topology, blend[8];
    u64 inputs;
    struct vertex_input input[16];
    u64 ok, handle, threads[3], convert_us, build_us;
    char err[256];
};
static NTSTATUS make_graphics(void *p)
{
    struct graphics_args *a = p;
    @autoreleasepool {
        u64 t = now_ns();
        NSString *json = nil;
        long vertex_output = 0;
        id<MTLFunction> first = a->kind == 3
            ? convert_as(a->first, a->first_len, EMULATED_VERTEX, &vertex_output, 0, a->err, sizeof(a->err), NULL)
            : convert(a->first, a->first_len, a->err, sizeof(a->err), &json);
        id<MTLFunction> geometry = first && a->kind == 3
            ? convert_as(a->geometry, a->geometry_len, EMULATED_GEOMETRY, &vertex_output, 0, a->err, sizeof(a->err), &json)
            : nil;
        // Dual-source blending: the first target's blending reads the
        // second source (MTLBlendFactorSource1Color to
        // OneMinusSource1Alpha, 15 to 18).
        static const int factors_at[] = {1, 6, 14, 19};
        int dual = 0;
        for (int i = 0; i < 4 && (a->blend[0] & 1); i++) {
            u64 factor = a->blend[0] >> factors_at[i] & 31;
            dual |= factor >= 15 && factor <= 18;
        }
        id<MTLFunction> fragment = first && (a->kind != 3 || geometry) && a->fragment
            ? convert_as(a->fragment, a->fragment_len, PLAIN, NULL, dual, a->err, sizeof(a->err), NULL) : nil;
        a->convert_us = (now_ns() - t) / 1000;
        if (!first || (a->kind == 3 && !geometry) || (a->fragment && !fragment)) return 0;
            t = now_ns();
            NSError *error = nil;
            id<MTLRenderPipelineState> pipeline = nil;
            void (^targets)(MTLRenderPipelineColorAttachmentDescriptorArray *) = ^(MTLRenderPipelineColorAttachmentDescriptorArray *colors) {
                for (int i = 0; i < 8; i++) {
                    if (!a->colors[i]) continue;
                    MTLRenderPipelineColorAttachmentDescriptor *c = colors[i];
                    u64 b = a->blend[i];
                    c.pixelFormat = (MTLPixelFormat)a->colors[i];
                    c.blendingEnabled = b & 1;
                    c.sourceRGBBlendFactor = (MTLBlendFactor)(b >> 1 & 31);
                    c.destinationRGBBlendFactor = (MTLBlendFactor)(b >> 6 & 31);
                    c.rgbBlendOperation = (MTLBlendOperation)(b >> 11 & 7);
                    c.sourceAlphaBlendFactor = (MTLBlendFactor)(b >> 14 & 31);
                    c.destinationAlphaBlendFactor = (MTLBlendFactor)(b >> 19 & 31);
                    c.alphaBlendOperation = (MTLBlendOperation)(b >> 24 & 7);
                    c.writeMask = (MTLColorWriteMask)(b >> 27 & 15);
                }
            };
            if (a->kind == 1) {
                MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
                d.vertexFunction = first;
                d.fragmentFunction = fragment;
                targets(d.colorAttachments);
                d.depthAttachmentPixelFormat = (MTLPixelFormat)a->depth;
                d.stencilAttachmentPixelFormat = (MTLPixelFormat)a->stencil;
                d.rasterSampleCount = a->samples ? a->samples : 1;
                d.alphaToCoverageEnabled = a->alpha_to_coverage != 0;
                d.inputPrimitiveTopology = (MTLPrimitiveTopologyClass)a->topology;
                // An input layout: Metal's vertex fetch, the converter's
                // stage-in attributes from 11, the title's slot s at buffer
                // 6 + s, strides given with each draw's buffers.
                if (a->inputs) {
                    MTLVertexDescriptor *v = [MTLVertexDescriptor vertexDescriptor];
                    for (u64 i = 0; i < a->inputs && i < 16; i++) {
                        const struct vertex_input *e = &a->input[i];
                        char name[41];
                        memcpy(name, e->name, 40);
                        name[40] = 0;
                        long index = vertex_input_index(json, name);
                        if (index < 0) continue;
                        MTLVertexAttributeDescriptor *at = v.attributes[11 + index];
                        at.format = (MTLVertexFormat)e->format;
                        at.offset = e->offset;
                        at.bufferIndex = 6 + e->slot;
                        MTLVertexBufferLayoutDescriptor *l = v.layouts[6 + e->slot];
                        l.stride = MTLBufferLayoutStrideDynamic;
                        if (!e->instanced) {
                            l.stepFunction = MTLVertexStepFunctionPerVertex;
                        } else if (e->step_rate) {
                            l.stepFunction = MTLVertexStepFunctionPerInstance;
                            l.stepRate = e->step_rate;
                        } else {
                            l.stepFunction = MTLVertexStepFunctionConstant;
                            l.stepRate = 0;
                        }
                    }
                    d.vertexDescriptor = v;
                }
                NSArray<id<MTLBinaryArchive>> *arcs = acquire_read_archives(ARCHIVE_KIND_RENDER);
                if (arcs) {
                    d.binaryArchives = arcs;
                    pipeline = [device newRenderPipelineStateWithDescriptor:d options:MTLPipelineOptionFailOnBinaryArchiveMiss reflection:nil error:nil];
                }
                if (pipeline) {
                    atomic_fetch_add(&archive_hits, 1);
                } else {
                    if (arcs) atomic_fetch_add(&archive_misses, 1);
                    d.binaryArchives = nil;
                    pipeline = compile_with_retry("render", &error, ^id(NSError **e) {
                        return [device newRenderPipelineStateWithDescriptor:d error:e];
                    });
                    // Depth-only render pipelines (fragment == nil) trigger Apple gpuarchiver
                    // serialization failures ("expecting 'fragment' stage") and compile fast.
                    if (pipeline && fragment) {
                        enqueue_archive_add(ARCHIVE_KIND_RENDER, ^(id<MTLBinaryArchive> wa, NSString *wp) {
                            NSError *e = nil;
                            if (![wa addRenderPipelineFunctionsWithDescriptor:d error:&e]) archive_warn(&archive_add_failures, "render pipeline registration", wp, e.localizedDescription.UTF8String);
                        });
                    }
                }
            } else if (a->kind == 2) {
                three(json, "num_threads", a->threads);
                MTLMeshRenderPipelineDescriptor *d = [MTLMeshRenderPipelineDescriptor new];
                d.meshFunction = first;
                d.fragmentFunction = fragment;
                targets(d.colorAttachments);
                d.depthAttachmentPixelFormat = (MTLPixelFormat)a->depth;
                d.stencilAttachmentPixelFormat = (MTLPixelFormat)a->stencil;
                d.rasterSampleCount = a->samples ? a->samples : 1;
                d.alphaToCoverageEnabled = a->alpha_to_coverage != 0;
                u64 threads = a->threads[0] * (a->threads[1] ? a->threads[1] : 1) * (a->threads[2] ? a->threads[2] : 1);
                if (threads) {
                    d.maxTotalThreadsPerMeshThreadgroup = threads;
                    if ((threads & 31) == 0) d.meshThreadgroupSizeIsMultipleOfThreadExecutionWidth = YES;
                }
                NSArray<id<MTLBinaryArchive>> *arcs = acquire_read_archives(ARCHIVE_KIND_MESH);
                if (arcs) {
                    d.binaryArchives = arcs;
                    pipeline = [device newRenderPipelineStateWithMeshDescriptor:d options:MTLPipelineOptionFailOnBinaryArchiveMiss reflection:nil error:nil];
                }
                if (pipeline) {
                    atomic_fetch_add(&archive_hits, 1);
                } else {
                    if (arcs) atomic_fetch_add(&archive_misses, 1);
                    d.binaryArchives = nil;
                    pipeline = compile_with_retry("mesh", &error, ^id(NSError **e) {
                        return [device newRenderPipelineStateWithMeshDescriptor:d options:MTLPipelineOptionNone reflection:nil error:e];
                    });
                    if (pipeline && fragment) {
                        enqueue_archive_add(ARCHIVE_KIND_MESH, ^(id<MTLBinaryArchive> wa, NSString *wp) {
                            NSError *e = nil;
                            if (![wa addMeshRenderPipelineFunctionsWithDescriptor:d error:&e]) archive_warn(&archive_add_failures, "mesh pipeline registration", wp, e.localizedDescription.UTF8String);
                        });
                    }
                }
            } else if (a->kind == 3) {
                long payload = number(json, "max_payload_size_in_bytes", 0);
                long prims = number(json, "max_input_primitives_per_mesh_threadgroup", 0);
                if (vertex_output <= 0 || payload <= 0 || prims <= 0) {
                    SAY(a->err, "geometry emulation sizes: vertex output %ld, payload %ld, primitives %ld", vertex_output, payload, prims);
                    return 0;
                }
                MTLMeshRenderPipelineDescriptor *d = [MTLMeshRenderPipelineDescriptor new];
                d.objectFunction = first;
                d.meshFunction = geometry;
                d.fragmentFunction = fragment;
                targets(d.colorAttachments);
                d.depthAttachmentPixelFormat = (MTLPixelFormat)a->depth;
                d.stencilAttachmentPixelFormat = (MTLPixelFormat)a->stencil;
                d.rasterSampleCount = a->samples ? a->samples : 1;
                d.alphaToCoverageEnabled = a->alpha_to_coverage != 0;
                NSArray<id<MTLBinaryArchive>> *arcs = acquire_read_archives(ARCHIVE_KIND_GEOM);
                if (arcs) {
                    d.binaryArchives = arcs;
                    pipeline = [device newRenderPipelineStateWithMeshDescriptor:d options:MTLPipelineOptionFailOnBinaryArchiveMiss reflection:nil error:nil];
                }
                if (pipeline) {
                    atomic_fetch_add(&archive_hits, 1);
                } else {
                    if (arcs) atomic_fetch_add(&archive_misses, 1);
                    d.binaryArchives = nil;
                    pipeline = compile_with_retry("geom", &error, ^id(NSError **e) {
                        return [device newRenderPipelineStateWithMeshDescriptor:d options:MTLPipelineOptionNone reflection:nil error:e];
                    });
                    if (pipeline && fragment) {
                        enqueue_archive_add(ARCHIVE_KIND_GEOM, ^(id<MTLBinaryArchive> wa, NSString *wp) {
                            NSError *e = nil;
                            if (![wa addMeshRenderPipelineFunctionsWithDescriptor:d error:&e]) archive_warn(&archive_add_failures, "geom pipeline registration", wp, e.localizedDescription.UTF8String);
                        });
                    }
                }
                // Whole triangles: as many as the payload holds and an
                // object thread group runs.
                long most = pipeline ? (long)pipeline.maxTotalThreadsPerObjectThreadgroup : 0;
                long vertices = payload / vertex_output / 3 * 3;
                if (vertices > most / 3 * 3) vertices = most / 3 * 3;
                if (pipeline && vertices < 3) {
                    SAY(a->err, "geometry emulation: a %ld-byte vertex leaves no triangle in %ld payload bytes", vertex_output, payload);
                    return 0;
                }
                a->threads[0] = (u64)vertices;
                a->threads[1] = (u64)prims;
                a->threads[2] = (u64)number(json, "instance_count", 1);
            } else {
                SAY(a->err, "graphics kind %llu unknown", a->kind);
                return 0;
            }
            a->build_us = (now_ns() - t) / 1000;
            if (!pipeline) {
                SAY(a->err, "pipeline: %s", error.localizedDescription.UTF8String ?: "?");
                return 0;
            }
            if (fg_fallback_enabled && fragment) {
                unsigned writes = 0;
                for (int i = 0; i < 8; i++) {
                    if (a->colors[i] == MTLPixelFormatRG16Float && (a->blend[i] >> 27 & 15))
                        writes |= 1u << i;
                }
                if (writes) objc_setAssociatedObject(pipeline, &fg_color_writes_key, @(writes), OBJC_ASSOCIATION_RETAIN_NONATOMIC);
            }
            a->handle = hand_out(pipeline);
            a->ok = 1;
        }
    return 0;
}

// 13: a depth-stencil state. Compares are MTLCompareFunction values, the
// stencil operations MTLStencilOperation values (front, then back face:
// fail, depth fail, pass, compare).
struct depth_args { u64 compare, write, stencil, front[4], back[4], read_mask, write_mask, ok, handle; };
static NTSTATUS make_depth(void *p)
{
    struct depth_args *a = p;
    @autoreleasepool {
        MTLDepthStencilDescriptor *d = [MTLDepthStencilDescriptor new];
        d.depthCompareFunction = (MTLCompareFunction)a->compare;
        d.depthWriteEnabled = a->write != 0;
        if (a->stencil) {
            MTLStencilDescriptor *faces[2] = {[MTLStencilDescriptor new], [MTLStencilDescriptor new]};
            const u64 *ops[2] = {a->front, a->back};
            for (int f = 0; f < 2; f++) {
                faces[f].stencilFailureOperation = (MTLStencilOperation)ops[f][0];
                faces[f].depthFailureOperation = (MTLStencilOperation)ops[f][1];
                faces[f].depthStencilPassOperation = (MTLStencilOperation)ops[f][2];
                faces[f].stencilCompareFunction = (MTLCompareFunction)ops[f][3];
                faces[f].readMask = (uint32_t)a->read_mask;
                faces[f].writeMask = (uint32_t)a->write_mask;
            }
            d.frontFaceStencil = faces[0];
            d.backFaceStencil = faces[1];
        }
        id<MTLDepthStencilState> state = [device newDepthStencilStateWithDescriptor:d];
        if (!state) return 0;
        if (d.depthWriteEnabled && d.depthCompareFunction != MTLCompareFunctionNever)
            objc_setAssociatedObject(state, &fg_depth_compare_key, @(d.depthCompareFunction), OBJC_ASSOCIATION_RETAIN_NONATOMIC);
        a->handle = hand_out(state);
        a->ok = 1;
    }
    return 0;
}

// The command stream: 64-bit words, each command a header word (kind in
// bits 0-15, its length in words, header included, in bits 16-31) and its
// operands. Kinds (crates/gdk-gpu/src/metal/stream.rs keeps the same):
enum {
    K_DISPATCH = 1,  // pipeline, resource heap, sampler heap, tlab address, tlab bytes, groups x y z, threads x y z
    K_BARRIER = 2,   // (nothing): earlier writes are visible to later commands
    K_COPY = 3,      // source buffer, source offset, destination buffer, destination offset, bytes
    K_FILL = 4,      // buffer, offset, bytes, byte value
    K_PASS = 5,      // a render pass: 8 colours (texture, level | slice << 16, load | store << 8,
                     // clear red | green << 32, clear blue | alpha << 32, as float bits), depth
                     // (texture, level | slice << 16, load | store << 8, clear depth bits), stencil
                     // (texture, level | slice << 16, load | store << 8, clear value), width,
                     // height, samples, layers. Load: 0 load, 1 clear, 2 don't care. Store: 0
                     // store, 1 don't care.
    K_END_PASS = 6,  // (nothing)
    K_RENDER_PIPELINE = 7, // pipeline, depth-stencil state (0: none)
    K_RASTER = 8,    // cull, winding, fill, depth bias, slope, clamp (float bits), depth clip mode
    K_VIEWPORTS = 9, // count, then x | y << 32, width | height << 32, near | far << 32 (float bits) each
    K_SCISSORS = 10, // count, then x | y << 32, width | height << 32 each
    K_BLEND_COLOR = 11, // red | green << 32, blue | alpha << 32 (float bits)
    K_STENCIL_REF = 12, // front, back
    K_ARGS = 13,     // stage (0 vertex, 1 fragment, 2 mesh, 3 object), tlab address, tlab bytes, resource heap, sampler heap
    K_DRAW = 14,     // primitive, vertex start, vertex count, instances, base instance
    K_DRAW_INDEXED = 15, // primitive, index count, index type (0 16-bit, 1 32-bit), index buffer,
                     // index offset, instances, base vertex, base instance
    K_DRAW_MESH = 16, // groups x y z, threads per mesh group x y z
    K_UPLOAD = 17,   // buffer, offset, row bytes, image bytes, texture, level, slice, x, y, z, width, height, depth
    K_DOWNLOAD = 18, // texture, level, slice, x, y, z, width, height, depth, buffer, offset, row bytes, image bytes
    K_DRAW_GEOMETRY = 19, // through a kind 3 pipeline: index type (0 none, 1 16-bit, 2 32-bit), index
                     // buffer GPU address, count, instances, first vertex or index, base vertex,
                     // base instance, vertices per object group, triangles per mesh group, instances
                     // of the geometry program
    K_COPY_TEXTURE = 20, // source texture, slice, level, x, y, z, width, height, depth, destination
                     // texture, slice, level, x, y, z
    K_VERTEX_BUFFERS = 22, // count, then per buffer: the title's slot, buffer, offset, stride
    K_INDIRECT = 21, // ExecuteIndirect of one argument: kind (0 draw, 1 indexed draw, 2 dispatch, 3 mesh
                     // dispatch), records buffer, offset, stride, most records, count buffer (0: none),
                     // offset, the most groups in x; then a draw's primitive, an indexed draw's primitive,
                     // index type (0 16-bit, 1 32-bit), index buffer and offset, a dispatch's pipeline,
                     // resource heap, sampler heap, tlab address, tlab bytes, threads x y z, a mesh
                     // dispatch's threads x y z (16 operands in all)
    K_SYNC_DEPTH = 23, // mode (0 u16->d, 1 d->u16, 2 u32->d, 3 d->u32, 4 u8->s, 5 s->u8), src tex, dst tex, w, h
    K_CLEAR_UAV = 25, // mode (0 buf, 1..9 tex), handle, p2, p3, p4, v0|v1, v2|v3
    K_SPATIAL_UPSCALE = 27,
    K_TEMPORAL_UPSCALE = 28,
    K_RESOLVE = 29, // src tex, src_lvl | src_slc<<16, dst tex, dst_lvl | dst_slc<<16, format (0: src), flags (bit0: depth)
    K_METALFX_INTERPOLATE = 31, // flags, color, prev_color, depth, motion, ui, output, mv_scale, jitter, dt|near, far|fov, aspect, pad
    K_EXPAND_RECTS_INDIRECT = 26, // slot, src_buf, src_off, stride, max_rects, elems_len, elems...
};
// Header bit 32 on K_BARRIER: texture-only barrier that cannot synchronize
// indirect argument buffers, so clamp look-ahead may batch across it while
// the barrier itself still executes at its exact stream position.
static const u64 K_BARRIER_NO_IND = 1ull << 32;
static const u64 K_BARRIER_SCOPE_TEX_ONLY = 1ull << 33;
static const u64 K_BARRIER_SCOPE_BUF_ONLY = 1ull << 34;
static const u64 K_BARRIER_NO_COMPUTE = 1ull << 35;
static const u64 K_BARRIER_NO_RENDER = 1ull << 36;
static const u64 K_BARRIER_RENDER_FRAG_ONLY = 1ull << 37;
static const u64 K_BARRIER_NO_ATT_HAZARD = 1ull << 38;
static const u64 K_DISPATCH_NO_IMP_BARRIER = 1ull << 32;
static const u64 K_DISPATCH_WRITE_BUF = 1ull << 33;
static const u64 K_DISPATCH_WRITE_TEX = 1ull << 34;
static const u64 K_DISPATCH_HAS_WRITE_MASK = 1ull << 35;

// Indirect records are clamped on the GPU before they run, as the D3D12
// path clamps them (src/indirect-clamp.hlsl, the same rules): vertex and
// index counts to 2^24, instances to 2^26 vertex instances, groups to
// 65,535 a dimension (x up to `widest`) and 2^20 a dispatch, mesh
// dispatches one-dimensional, and a budget of 2^29 vertex instances or
// threads per command buffer past which records run empty. Records past
// the count run empty too. The clamped records go to the command buffer's
// scratch, 20 bytes each (a budget word first); indirect draws are clamped
// before their render pass, so that nothing comes between its draws.
static const char *CLAMP_SOURCE =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "static constant uint CLAMP_BUDGET = 1u << 29;\n"
    "static uint clamped(device const uint *a, device uint *d, device atomic_uint *diag, uint kind, uint widest, uint vertices) {\n"
    "    if (kind <= 1 || kind >= 4) {\n"
    "        uint indexed = (kind == 1 || kind == 5) ? 1u : 0u;\n"
    "        uint count = min(a[0], 1u << 24);\n"
    "        uint instances = min(a[1], (1u << 26) / max(count, 1u));\n"
    "        d[0] = count; d[1] = instances; d[2] = a[2]; d[3] = a[3]; d[4] = indexed ? a[4] : 0;\n"
    "        if (kind >= 4) {\n"
    "            uint gx = (count && instances && vertices) ? (count + vertices - 1u) / vertices : 0u;\n"
    "            d[5] = gx; d[6] = gx ? instances : 0u; d[7] = gx ? 1u : 0u;\n"
    "        }\n"
    "        return count * instances;\n"
    "    }\n"
    "    uint3 g = uint3(a[0], a[1], a[2]);\n"
    "    if (kind == 2) {\n"
    "        g = uint3(g.x <= widest ? g.x : 65535u, min(g.y, 65535u), min(g.z, 65535u));\n"
    "        if ((g.y != 0 && g.x > (1u << 20) / g.y) || (g.z != 0 && g.x * g.y > (1u << 20) / g.z)) g = uint3(0);\n"
    "    } else {\n"
    "        if (g.x && ((g.y > 1u && g.y <= 65535u) || (g.z > 1u && g.z <= 65535u))) {\n"
    "            atomic_fetch_add_explicit(&diag[2], 1u, memory_order_relaxed);\n"
    "        }\n"
    "        g = uint3(min(g.x, 65535u), g.x ? 1u : min(g.y, 1u), g.x ? 1u : min(g.z, 1u));\n"
    "    }\n"
    "    d[0] = g.x; d[1] = g.y; d[2] = g.z; d[3] = 0; d[4] = 0;\n"
    "    return g.x * g.y * g.z * (kind == 2 ? 64u : 128u);\n"
    "}\n"
    "struct ClampJob {\n"
    "    ulong in_gpu;\n"
    "    ulong count_gpu;\n"
    "    uint out_off, kind, stride, records, counted, widest, vertices, _pad;\n"
    "};\n"
    "kernel void clamp_batch(device const ClampJob *jobs [[buffer(0)]], device atomic_uint *budget [[buffer(1)]],\n"
    "                        device uchar *dest_base [[buffer(2)]], uint tg [[threadgroup_position_in_grid]],\n"
    "                        uint lane [[thread_index_in_threadgroup]]) {\n"
    "    ClampJob r = jobs[tg];\n"
    "    device const uchar *args = (device const uchar *)r.in_gpu;\n"
    "    device const uint *count = (device const uint *)r.count_gpu;\n"
    "    device uint *dest = (device uint *)(dest_base + r.out_off);\n"
    "    threadgroup uint costs[64];\n"
    "    uint walked = r.counted ? min(r.records, count[0]) : r.records;\n"
    "    uint words = r.kind >= 4 ? 8u : 5u;\n"
    "    for (uint tile = 0; tile < (r.records + 63) / 64; tile++) {\n"
    "        uint record = tile * 64 + lane;\n"
    "        device uint *d = dest + record * words;\n"
    "        uint cost = 0;\n"
    "        if (record < walked) cost = clamped((device const uint *)(args + record * r.stride), d, budget, r.kind, r.widest, r.vertices);\n"
    "        else if (record < r.records) {\n"
    "            for (uint j = 0; j < words; j++) d[j] = 0;\n"
    "        }\n"
    "        costs[lane] = cost;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (lane == 0 && tile * 64 < walked) {\n"
    "            uint tile_sum = 0;\n"
    "            for (uint i = 0; i < 64; i++) {\n"
    "                tile_sum = (costs[i] > CLAMP_BUDGET - tile_sum) ? CLAMP_BUDGET : (tile_sum + costs[i]);\n"
    "            }\n"
    "            uint prev = atomic_load_explicit(&budget[0], memory_order_relaxed);\n"
    "            if (tile_sum) {\n"
    "                while (prev < CLAMP_BUDGET) {\n"
    "                    uint next = (tile_sum > CLAMP_BUDGET - prev) ? CLAMP_BUDGET : (prev + tile_sum);\n"
    "                    if (atomic_compare_exchange_weak_explicit(&budget[0], &prev, next, memory_order_relaxed, memory_order_relaxed)) break;\n"
    "                }\n"
    "            }\n"
    "            if (prev >= CLAMP_BUDGET || tile_sum > CLAMP_BUDGET - prev) {\n"
    "                uint left = (prev < CLAMP_BUDGET) ? (CLAMP_BUDGET - prev) : 0u;\n"
    "                uint cuts = 0;\n"
    "                for (uint i = 0; i < 64; i++) {\n"
    "                    if (costs[i] > left) { costs[i] = 0xffffffffu; left = 0; cuts++; } else { left -= costs[i]; }\n"
    "                }\n"
    "                if (cuts) atomic_fetch_add_explicit(&budget[1], cuts, memory_order_relaxed);\n"
    "            }\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (costs[lane] == 0xffffffffu) {\n"
    "            d[0] = 0;\n"
    "            if (r.kind >= 4) { d[5] = 0; d[6] = 0; d[7] = 0; }\n"
    "        }\n"
    "    }\n"
    "}\n";

// Optional specialization compiled separately so a build failure cannot
// affect the general kernel. One thread per uncounted, single-record draw.
static const char *DRAW_SOURCE =
    "struct DrawStream { ulong base; uint out_off, stride; };\n"
    "static_assert(sizeof(DrawStream) == 16, \"draw stream header\");\n"
    "// A successful group CAS linearizes a run of fitting records. A failed\n"
    "// fit changes nothing: let the individual jobs compete for the remainder.\n"
    "static bool charge_draws(device atomic_uint *budget, uint cost, bool saturate) {\n"
    "    uint prev = atomic_load_explicit(budget, memory_order_relaxed);\n"
    "    while (prev < CLAMP_BUDGET) {\n"
    "        bool fits = cost <= CLAMP_BUDGET - prev;\n"
    "        if (!fits && !saturate) return false;\n"
    "        uint next = fits ? prev + cost : CLAMP_BUDGET;\n"
    "        if (atomic_compare_exchange_weak_explicit(budget, &prev, next, memory_order_relaxed, memory_order_relaxed)) return fits;\n"
    "    }\n"
    "    return false;\n"
    "}\n"
    "static void clamp_draw(ulong addr, uint kind, device uint *d, device atomic_uint *budget) {\n"
    "    uint cost = clamped((device const uint *)addr, d, budget, kind, 0, 0);\n"
    "    // At most 32 active lanes of at most 2^26 each. Keep zero-cost\n"
    "    // lanes active through the vote, even in the final partial group.\n"
    "    uint total = simd_sum(cost);\n"
    "    uint paid = simd_is_first() && total && charge_draws(budget, total, false);\n"
    "    if (simd_broadcast_first(paid) || !cost) return;\n"
    "    if (!charge_draws(budget, cost, true)) {\n"
    "        d[0] = 0;\n"
    "        atomic_fetch_add_explicit(&budget[1], 1u, memory_order_relaxed);\n"
    "    }\n"
    "}\n"
    "kernel void clamp_draws(device const DrawStream *s [[buffer(0)]], device atomic_uint *budget [[buffer(1)]],\n"
    "                        device uchar *dest [[buffer(2)]], uint i [[thread_position_in_grid]]) {\n"
    "    uint code = ((device const uint *)(s + 1))[i];\n"
    "    ulong addr = s->base + (code & ~1u);\n"
    "    clamp_draw(addr, code & 1u, (device uint *)(dest + s->out_off + i * s->stride), budget);\n"
    "}\n";

// Compute kernels that sync a depth/stencil texture with its compute-writable twin
// (matching crates/gdk-gpu/src/twin.rs, including the 16-bit 0x37800080 scale).
// Apple Silicon forbids compute `access::write` on depth/stencil pixel formats, so
// twin -> depth/stencil copies go through a scratch buffer + MTLBlitCommandEncoder
// (with `u16_to_f32_buf` converting R16_UINT -> float32 for upgraded D16 -> Depth32Float).
static const char *SYNC_DEPTH_SOURCE =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "kernel void u16_to_f32_buf(texture2d<uint, access::read> s [[texture(0)]], device float *d [[buffer(0)]], constant uint &stride [[buffer(1)]], uint2 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < s.get_width() && p.y < s.get_height()) d[p.y * stride + p.x] = float(s.read(p).x) * as_type<float>(0x37800080u);\n"
    "}\n"
    "kernel void depth_to_u16(texture2d<float, access::read> s [[texture(0)]], texture2d<uint, access::write> d [[texture(1)]], uint2 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < d.get_width() && p.y < d.get_height()) d.write(uint4(uint(saturate(s.read(p).x) * 65535.0f + 0.5f), 0, 0, 0), p);\n"
    "}\n"
    "kernel void depth_to_u32(texture2d<float, access::read> s [[texture(0)]], texture2d<uint, access::write> d [[texture(1)]], uint2 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < d.get_width() && p.y < d.get_height()) d.write(uint4(as_type<uint>(s.read(p).x), 0, 0, 0), p);\n"
    "}\n"
    "kernel void u8_copy(texture2d<uint, access::read> s [[texture(0)]], texture2d<uint, access::write> d [[texture(1)]], uint2 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < d.get_width() && p.y < d.get_height()) d.write(uint4(s.read(p).x, 0, 0, 0), p);\n"
    "}\n"
    "kernel void u16_to_u16_buf(texture2d<uint, access::read> s [[texture(0)]], device ushort *d [[buffer(0)]], constant uint &stride [[buffer(1)]], uint2 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < s.get_width() && p.y < s.get_height()) d[p.y * stride + p.x] = ushort(s.read(p).x);\n"
    "}\n"
    "kernel void u32_to_u32_buf(texture2d<uint, access::read> s [[texture(0)]], device uint *d [[buffer(0)]], constant uint &stride [[buffer(1)]], uint2 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < s.get_width() && p.y < s.get_height()) d[p.y * stride + p.x] = s.read(p).x;\n"
    "}\n"
    "kernel void u8_to_u8_buf(texture2d<uint, access::read> s [[texture(0)]], device uchar *d [[buffer(0)]], constant uint &stride [[buffer(1)]], uint2 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < s.get_width() && p.y < s.get_height()) d[p.y * stride + p.x] = uchar(s.read(p).x);\n"
    "}\n";

static id<MTLComputePipelineState> sync_depth_pipeline(u64 mode)
{
    static id<MTLComputePipelineState> made[7];
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        NSError *e = nil;
        id<MTLLibrary> l = [device newLibraryWithSource:[NSString stringWithUTF8String:SYNC_DEPTH_SOURCE] options:nil error:&e];
        static NSString *names[7] = {
            @"u16_to_f32_buf", @"depth_to_u16", @"depth_to_u32", @"u8_copy",
            @"u16_to_u16_buf", @"u32_to_u32_buf", @"u8_to_u8_buf"
        };
        for (int i = 0; i < 7; i++) {
            id<MTLFunction> f = [l newFunctionWithName:names[i]];
            made[i] = f ? [device newComputePipelineStateWithFunction:f error:&e] : nil;
            if (!made[i]) fprintf(stderr, "palmera_metal: sync_depth[%d] failed: %s\n", i, e.localizedDescription.UTF8String ?: "?");
        }
    });
    return mode < 7 ? made[mode] : nil;
}

// Serial-ring pools of private/shared scratch and TLAB MTLBuffers (guarded by
// `submit_lock`, never overwritten while in-flight on GPU). Idle slots beyond
// a small warm floor are reaped periodically in `trim_submit_rings_locked`.
enum { PRIV_RING_SLOTS = 16, SHARED_RING_SLOTS = 32 };
static u64 rect_ring_serial[PRIV_RING_SLOTS], depth_ring_serial[PRIV_RING_SLOTS];
static u64 rect_ring_frame[PRIV_RING_SLOTS], depth_ring_frame[PRIV_RING_SLOTS];
static __strong id<MTLBuffer> rect_ring_buf[PRIV_RING_SLOTS], depth_ring_buf[PRIV_RING_SLOTS];
static u64 scratch_serial[SHARED_RING_SLOTS], scratch_frame[SHARED_RING_SLOTS];
static __strong id<MTLBuffer> scratch_buf[SHARED_RING_SLOTS];
static u64 tlab_serial[SHARED_RING_SLOTS], tlab_frame[SHARED_RING_SLOTS];
static __strong id<MTLBuffer> tlab_buf[SHARED_RING_SLOTS];

static void trim_one_ring_locked(
    __strong id<MTLBuffer> *ring, u64 *serials, u64 *frames, int cap_slots,
    u64 done_serial, u64 now_frame, u64 idle_frames, int keep_warm, u64 keep_max_bytes)
{
    int kept = 0;
    for (int i = 0; i < cap_slots; i++) {
        id<MTLBuffer> b = ring[i];
        if (!b || serials[i] > done_serial) continue;
        u64 age = (now_frame >= frames[i]) ? (now_frame - frames[i]) : 0;
        if (age < idle_frames) {
            if (b.length <= keep_max_bytes) kept++;
            continue;
        }
        if (kept < keep_warm && b.length <= keep_max_bytes) {
            kept++;
            continue;
        }
        ring[i] = nil;
        serials[i] = 0;
        frames[i] = 0;
    }
}

static void trim_submit_rings_locked(u64 frame)
{
    u64 done_serial = event ? event.signaledValue : 0;
    int low = low_ram_mode();
    int pressure = mem_pressure_level();
    u64 idle = (pressure >= 1) ? 30ull : (low ? 60ull : 120ull);
    int keep = low ? 1 : 2;
    u64 small_cap = low ? (2ull << 20) : (4ull << 20);
    u64 depth_cap = low ? (8ull << 20) : (16ull << 20);
    trim_one_ring_locked(rect_ring_buf, rect_ring_serial, rect_ring_frame, PRIV_RING_SLOTS,
                         done_serial, frame, idle, keep, small_cap);
    trim_one_ring_locked(depth_ring_buf, depth_ring_serial, depth_ring_frame, PRIV_RING_SLOTS,
                         done_serial, frame, idle, keep, depth_cap);
    trim_one_ring_locked(scratch_buf, scratch_serial, scratch_frame, SHARED_RING_SLOTS,
                         done_serial, frame, idle, keep, small_cap);
    trim_one_ring_locked(tlab_buf, tlab_serial, tlab_frame, SHARED_RING_SLOTS,
                         done_serial, frame, idle, keep, small_cap);
}

static id<MTLBuffer> acquire_private_scratch(
    __strong id<MTLBuffer> *ring, u64 *serials, int cap_slots,
    u64 bytes, u64 done_serial, int *out_slot)
{
    *out_slot = -1;
    int best = -1;
    u64 best_len = ~0ull;
    for (int i = 0; i < cap_slots; i++) {
        if (ring[i] && serials[i] <= done_serial && ring[i].length >= bytes && ring[i].length < best_len) {
            best = i;
            best_len = ring[i].length;
        }
    }
    if (best >= 0) {
        *out_slot = best;
        return ring[best];
    }
    u64 want = (bytes + 65535ull) & ~65535ull;
    if (want < (256ull << 10)) want = 256ull << 10;
    id<MTLBuffer> next = [device newBufferWithLength:want
                                             options:MTLResourceStorageModePrivate | MTLResourceHazardTrackingModeUntracked];
    if (!next) return nil;
    for (int i = 0; i < cap_slots; i++) {
        if (!ring[i] || serials[i] <= done_serial) {
            ring[i] = next;
            *out_slot = i;
            break;
        }
    }
    return next;
}

// Compute kernels for ClearUnorderedAccessViewUint / Float (buffers & 2D/2DArray/3D textures).
static const char *CLEAR_UAV_SOURCE =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "struct ClearUavArgs { uint4 v; uint x0; uint y0; uint w; uint h; uint slices; uint channels; uint z0; uint _pad; };\n"
    "kernel void clear_buf_u32(device uint *dst [[buffer(0)]], constant ClearUavArgs &a [[buffer(1)]], uint id [[thread_position_in_grid]]) {\n"
    "    if (id < a.w) { uint ch = max(a.channels, 1u); dst[id] = a.v[id % ch]; }\n"
    "}\n"
    "kernel void inline_copy_u32(const device uint *src [[buffer(0)]], device uint *dst [[buffer(1)]], constant uint &n [[buffer(2)]], uint id [[thread_position_in_grid]]) {\n"
    "    if (id < n) dst[id] = src[id];\n"
    "}\n"
    "kernel void inline_fill_u32(device uint *dst [[buffer(0)]], constant uint2 &a [[buffer(1)]], uint id [[thread_position_in_grid]]) {\n"
    "    if (id < a.x) dst[id] = a.y;\n"
    "}\n"
    "kernel void inline_copy_u4(const device uint4 *src [[buffer(0)]], device uint4 *dst [[buffer(1)]], constant uint &n [[buffer(2)]], uint id [[thread_position_in_grid]]) {\n"
    "    if (id < n) dst[id] = src[id];\n"
    "}\n"
    "kernel void inline_fill_u4(device uint4 *dst [[buffer(0)]], constant uint2 &a [[buffer(1)]], uint id [[thread_position_in_grid]]) {\n"
    "    if (id < a.x) dst[id] = uint4(a.y);\n"
    "}\n"
    "struct CopyTex2DArgs { uint sx; uint sy; uint dx; uint dy; uint w; uint h; uint s_slice; uint d_slice; uint s_lvl; uint _pad; };\n"
    "kernel void copy_tex2d_f(texture2d<float, access::read> s [[texture(0)]], texture2d<float, access::write> d [[texture(1)]], constant CopyTex2DArgs &a [[buffer(0)]], uint2 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < a.w && p.y < a.h) d.write(s.read(uint2(a.sx + p.x, a.sy + p.y), a.s_lvl), uint2(a.dx + p.x, a.dy + p.y));\n"
    "}\n"
    "kernel void copy_tex2d_u(texture2d<uint, access::read> s [[texture(0)]], texture2d<uint, access::write> d [[texture(1)]], constant CopyTex2DArgs &a [[buffer(0)]], uint2 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < a.w && p.y < a.h) d.write(s.read(uint2(a.sx + p.x, a.sy + p.y), a.s_lvl), uint2(a.dx + p.x, a.dy + p.y));\n"
    "}\n"
    "kernel void copy_tex2da_f(texture2d_array<float, access::read> s [[texture(0)]], texture2d_array<float, access::write> d [[texture(1)]], constant CopyTex2DArgs &a [[buffer(0)]], uint2 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < a.w && p.y < a.h) d.write(s.read(uint2(a.sx + p.x, a.sy + p.y), a.s_slice, a.s_lvl), uint2(a.dx + p.x, a.dy + p.y), a.d_slice);\n"
    "}\n"
    "kernel void copy_tex2da_u(texture2d_array<uint, access::read> s [[texture(0)]], texture2d_array<uint, access::write> d [[texture(1)]], constant CopyTex2DArgs &a [[buffer(0)]], uint2 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < a.w && p.y < a.h) d.write(s.read(uint2(a.sx + p.x, a.sy + p.y), a.s_slice, a.s_lvl), uint2(a.dx + p.x, a.dy + p.y), a.d_slice);\n"
    "}\n"
    "kernel void clear_tex2d_f(texture2d<float, access::write> d [[texture(0)]], constant ClearUavArgs &a [[buffer(0)]], uint2 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < a.w && p.y < a.h) d.write(as_type<float4>(a.v), uint2(a.x0 + p.x, a.y0 + p.y));\n"
    "}\n"
    "kernel void clear_tex2d_u(texture2d<uint, access::write> d [[texture(0)]], constant ClearUavArgs &a [[buffer(0)]], uint2 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < a.w && p.y < a.h) d.write(a.v, uint2(a.x0 + p.x, a.y0 + p.y));\n"
    "}\n"
    "kernel void clear_tex2d_i(texture2d<int, access::write> d [[texture(0)]], constant ClearUavArgs &a [[buffer(0)]], uint2 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < a.w && p.y < a.h) d.write(as_type<int4>(a.v), uint2(a.x0 + p.x, a.y0 + p.y));\n"
    "}\n"
    "kernel void clear_tex2da_f(texture2d_array<float, access::write> d [[texture(0)]], constant ClearUavArgs &a [[buffer(0)]], uint3 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < a.w && p.y < a.h && p.z < a.slices) d.write(as_type<float4>(a.v), uint2(a.x0 + p.x, a.y0 + p.y), p.z);\n"
    "}\n"
    "kernel void clear_tex2da_u(texture2d_array<uint, access::write> d [[texture(0)]], constant ClearUavArgs &a [[buffer(0)]], uint3 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < a.w && p.y < a.h && p.z < a.slices) d.write(a.v, uint2(a.x0 + p.x, a.y0 + p.y), p.z);\n"
    "}\n"
    "kernel void clear_tex2da_i(texture2d_array<int, access::write> d [[texture(0)]], constant ClearUavArgs &a [[buffer(0)]], uint3 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < a.w && p.y < a.h && p.z < a.slices) d.write(as_type<int4>(a.v), uint2(a.x0 + p.x, a.y0 + p.y), p.z);\n"
    "}\n"
    "kernel void clear_tex3d_f(texture3d<float, access::write> d [[texture(0)]], constant ClearUavArgs &a [[buffer(0)]], uint3 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < a.w && p.y < a.h && p.z < a.slices) d.write(as_type<float4>(a.v), uint3(a.x0 + p.x, a.y0 + p.y, a.z0 + p.z));\n"
    "}\n"
    "kernel void clear_tex3d_u(texture3d<uint, access::write> d [[texture(0)]], constant ClearUavArgs &a [[buffer(0)]], uint3 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < a.w && p.y < a.h && p.z < a.slices) d.write(a.v, uint3(a.x0 + p.x, a.y0 + p.y, a.z0 + p.z));\n"
    "}\n"
    "kernel void clear_tex3d_i(texture3d<int, access::write> d [[texture(0)]], constant ClearUavArgs &a [[buffer(0)]], uint3 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < a.w && p.y < a.h && p.z < a.slices) d.write(as_type<int4>(a.v), uint3(a.x0 + p.x, a.y0 + p.y, a.z0 + p.z));\n"
    "}\n"
    "kernel void scale_tex3d_f(texture3d<float, access::read_write> d [[texture(0)]], constant ClearUavArgs &a [[buffer(0)]], uint3 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < a.w && p.y < a.h && p.z < a.slices) { uint3 c = uint3(a.x0 + p.x, a.y0 + p.y, a.z0 + p.z); d.write(d.read(c) * as_type<float>(a.v.x), c); }\n"
    "}\n";

static id<MTLComputePipelineState> spatial_upscale_pipeline(int dst_rgb9e5)
{
    static id<MTLComputePipelineState> pipelines[2];
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        NSString *source = @"#include <metal_stdlib>\nusing namespace metal;\n"
            "static inline uint pack_rgb9e5(float3 v) {"
            "float3 c = clamp(select(float3(0.0f), v, isfinite(v)), float3(0.0f), float3(65408.0f));"
            "float max_c = max(c.r, max(c.g, c.b));"
            "int exp_shared = max(-16, (max_c > 0.0f) ? int(floor(log2(max_c))) : -16) + 16;"
            "float denom = exp2(float(exp_shared - 24));"
            "int max_m = int(floor(max_c / denom + 0.5f));"
            "if (max_m == 512) { denom *= 2.0f; exp_shared += 1; }"
            "uint r = min(511u, uint(floor(c.r / denom + 0.5f)));"
            "uint g = min(511u, uint(floor(c.g / denom + 0.5f)));"
            "uint b = min(511u, uint(floor(c.b / denom + 0.5f)));"
            "return r | (g << 9u) | (b << 18u) | (uint(clamp(exp_shared, 0, 31)) << 27u); }\n"
            "kernel void upscale(texture2d<float,access::sample> src [[texture(0)]],"
            "texture2d<float,access::write> dst [[texture(1)]],constant uint4 &size [[buffer(0)]],"
            "uint2 p [[thread_position_in_grid]]) {"
            "if (any(p >= size.zw)) return;"
            "constexpr sampler s(coord::pixel, address::clamp_to_edge, filter::linear);"
            "float2 uv = clamp((float2(p)+0.5f)*float2(size.xy)/float2(size.zw), float2(0.5f), float2(size.xy)-0.5f);"
            "dst.write(src.sample(s, uv), p); }\n"
            "kernel void upscale_rgb9e5(texture2d<float,access::sample> src [[texture(0)]],"
            "texture2d<uint,access::write> dst [[texture(1)]],constant uint4 &size [[buffer(0)]],"
            "uint2 p [[thread_position_in_grid]]) {"
            "if (any(p >= size.zw)) return;"
            "constexpr sampler s(coord::pixel, address::clamp_to_edge, filter::linear);"
            "float2 uv = clamp((float2(p)+0.5f)*float2(size.xy)/float2(size.zw), float2(0.5f), float2(size.xy)-0.5f);"
            "dst.write(uint4(pack_rgb9e5(src.sample(s, uv).rgb), 0u, 0u, 0u), p); }";
        NSError *error = nil;
        id<MTLLibrary> lib = [device newLibraryWithSource:source options:nil error:&error];
        NSString *names[2] = { @"upscale", @"upscale_rgb9e5" };
        for (int i = 0; i < 2; i++) {
            id<MTLFunction> f = [lib newFunctionWithName:names[i]];
            if (f) pipelines[i] = [device newComputePipelineStateWithFunction:f error:&error];
            if (!pipelines[i]) fprintf(stderr, "palmera_metal: spatial upscaler (%s): %s\n",
                names[i].UTF8String, error.localizedDescription.UTF8String ?: "?");
        }
    });
    return pipelines[dst_rgb9e5 ? 1 : 0];
}

struct mfx_finish_args { uint32_t w, h; float sharpness, pad; };

static id<MTLComputePipelineState> mfx_finish_pipeline(int idx)
{
    static id<MTLComputePipelineState> pipelines[3];
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        NSString *source = @"#include <metal_stdlib>\nusing namespace metal;\n"
            "struct Args { uint w; uint h; float sharpness; float pad; };\n"
            "static inline uint pack_rgb9e5(float3 v) {\n"
            "    float3 c = clamp(select(float3(0.0f), v, isfinite(v)), float3(0.0f), float3(65408.0f));\n"
            "    float max_c = max(c.r, max(c.g, c.b));\n"
            "    int exp_shared = max(-16, (max_c > 0.0f) ? int(floor(log2(max_c))) : -16) + 16;\n"
            "    float denom = exp2(float(exp_shared - 24));\n"
            "    int max_m = int(floor(max_c / denom + 0.5f));\n"
            "    if (max_m == 512) { denom *= 2.0f; exp_shared += 1; }\n"
            "    uint r = min(511u, uint(floor(c.r / denom + 0.5f)));\n"
            "    uint g = min(511u, uint(floor(c.g / denom + 0.5f)));\n"
            "    uint b = min(511u, uint(floor(c.b / denom + 0.5f)));\n"
            "    return r | (g << 9u) | (b << 18u) | (uint(clamp(exp_shared, 0, 31)) << 27u);\n"
            "}\n"
            "static inline float luma(float3 v) { return dot(max(v, 0.0f), float3(0.2126f, 0.7152f, 0.0722f)); }\n"
            "static inline float3 to_perceptual(float3 v) { float3 c = max(select(float3(0.0f), v, isfinite(v)), 0.0f); return c / (1.0f + luma(c)); }\n"
            "static inline float3 from_perceptual(float3 v) { return v / max(1.0f - luma(v), 1e-4f); }\n"
            "static inline float3 cas_sample(texture2d<float, access::read> src, uint2 p, Args a) {\n"
            "    float3 c = src.read(p).rgb;\n"
            "    if (a.sharpness <= 0.001f) return c;\n"
            "    uint2 hi = uint2(a.w - 1u, a.h - 1u);\n"
            "    float3 tc = to_perceptual(c);\n"
            "    float3 tn = to_perceptual(src.read(uint2(p.x, p.y > 0u ? p.y - 1u : 0u)).rgb);\n"
            "    float3 ts = to_perceptual(src.read(uint2(p.x, min(p.y + 1u, hi.y))).rgb);\n"
            "    float3 tw = to_perceptual(src.read(uint2(p.x > 0u ? p.x - 1u : 0u, p.y)).rgb);\n"
            "    float3 te = to_perceptual(src.read(uint2(min(p.x + 1u, hi.x), p.y)).rgb);\n"
            "    float3 mn = min(tc, min(min(tn, ts), min(tw, te)));\n"
            "    float3 mx = max(tc, max(max(tn, ts), max(tw, te)));\n"
            "    float3 amp = sqrt(clamp(min(mn, 1.0f - mx) / max(mx, 1e-5f), 0.0f, 1.0f));\n"
            "    float3 wt = amp * (-0.125f * clamp(a.sharpness, 0.0f, 1.0f));\n"
            "    float3 out_t = clamp((tc + (tn + ts + tw + te) * wt) / (1.0f + 4.0f * wt), mn, mx);\n"
            "    return max(from_perceptual(out_t), 0.0f);\n"
            "}\n"
            "kernel void mfx_finish(texture2d<float, access::read> src [[texture(0)]],\n"
            "                       texture2d<float, access::write> dst [[texture(1)]],\n"
            "                       constant Args &a [[buffer(0)]], uint2 p [[thread_position_in_grid]]) {\n"
            "    if (p.x >= a.w || p.y >= a.h) return;\n"
            "    float4 c = src.read(p);\n"
            "    dst.write(float4(cas_sample(src, p, a), c.a), p);\n"
            "}\n"
            "kernel void mfx_finish_rgb9e5(texture2d<float, access::read> src [[texture(0)]],\n"
            "                              texture2d<uint, access::write> dst [[texture(1)]],\n"
            "                              constant Args &a [[buffer(0)]], uint2 p [[thread_position_in_grid]]) {\n"
            "    if (p.x >= a.w || p.y >= a.h) return;\n"
            "    dst.write(uint4(pack_rgb9e5(cas_sample(src, p, a)), 0u, 0u, 0u), p);\n"
            "}\n"
            "kernel void mfx_copy_exposure(texture2d<float, access::read> src [[texture(0)]],\n"
            "                              texture2d<half, access::write> dst [[texture(1)]],\n"
            "                              uint2 p [[thread_position_in_grid]]) {\n"
            "    if (p.x != 0u || p.y != 0u) return;\n"
            "    float e = src.read(uint2(0u, 0u)).r;\n"
            "    if (!isfinite(e) || e <= 0.0f) e = 1.0f;\n"
            "    dst.write(half4(half(clamp(e, 1e-4f, 65504.0f)), 0.0h, 0.0h, 1.0h), uint2(0u, 0u));\n"
            "}\n";
        NSError *error = nil;
        id<MTLLibrary> lib = [device newLibraryWithSource:source options:nil error:&error];
        NSString *names[3] = { @"mfx_finish", @"mfx_finish_rgb9e5", @"mfx_copy_exposure" };
        for (int i = 0; i < 3; i++) {
            id<MTLFunction> f = [lib newFunctionWithName:names[i]];
            if (f) pipelines[i] = [device newComputePipelineStateWithFunction:f error:&error];
            if (!pipelines[i]) fprintf(stderr, "palmera_metal: mfx finish (%s): %s\n",
                names[i].UTF8String, error.localizedDescription.UTF8String ?: "?");
        }
    });
    return (idx >= 0 && idx < 3) ? pipelines[idx] : nil;
}

// Cached MetalFX scaler + private intermediate textures (guarded by submit_lock).
struct mfx_temporal_key {
    MTLPixelFormat color_fmt, depth_fmt, motion_fmt, reactive_fmt;
    NSUInteger in_w, in_h, out_w, out_h;
    uint64_t cfg_flags;
};
struct mfx_spatial_key {
    MTLPixelFormat color_fmt;
    NSUInteger in_w, in_h, out_w, out_h;
    MTLFXSpatialScalerColorProcessingMode mode;
};
static id<MTLFXTemporalScaler> mfx_temporal;
static struct mfx_temporal_key mfx_temporal_k;
static id<MTLFXSpatialScaler> mfx_spatial;
static struct mfx_spatial_key mfx_spatial_k;
static id<MTLTexture> mfx_out;
static NSUInteger mfx_out_w, mfx_out_h;
static MTLTextureUsage mfx_out_usage;
static id<MTLTexture> mfx_exp;

// MetalFX temporal upscaling needs a process with a valid code signature.
// Without one the Neural Engine refuses to compile the scaler's model. After
// that, under load, the scaler's command buffers have been seen to take about
// 4 s each and time out, and after a few such timeouts macOS ignores all of
// this process's work. Wine runs every program as its loader
// (lib/wine/x86_64-unix/wine), which setup.sh signs. csops has no public
// header: CS_OPS_STATUS is 0 and CS_VALID is 0x1.
extern int csops(pid_t pid, unsigned int ops, void *useraddr, size_t usersize);
static int mfx_temporal_allowed(void)
{
    static _Atomic int known = -1;
    int v = atomic_load(&known);
    if (v < 0) {
        uint32_t flags = 0;
        int ok = csops(getpid(), 0, &flags, sizeof(flags)) == 0 && (flags & 0x1u) != 0;
        int expect = -1;
        if (atomic_compare_exchange_strong(&known, &expect, ok) && !ok)
            fprintf(stderr, "palmera_metal: MetalFX temporal upscaling is off and spatial is used: this process has no valid code signature, "
                            "so the Neural Engine refuses the temporal scaler and the GPU would time out. The title still jitters its frames for temporal, "
                            "so the image shimmers. Run ./setup.sh to sign Wine's loader, or set PALMERA_FIDELITYFX_METALFX=spatial for a steady image.\n");
        v = ok;
    }
    return v;
}

static id<MTLTexture> ensure_mfx_out(NSUInteger w, NSUInteger h, MTLTextureUsage req_usage, NSMutableArray *cb_retain)
{
    MTLTextureUsage need = req_usage | MTLTextureUsageShaderRead;
    if (mfx_out && mfx_out_w == w && mfx_out_h == h && (mfx_out_usage & need) == need) return mfx_out;
    if (mfx_out) {
        [cb_retain addObject:mfx_out];
        u64 sz = (u64)mfx_out.allocatedSize;
        os_unfair_lock_lock(&residency_lock);
        [residency removeAllocation:mfx_out];
        residency_removed++;
        residency_removed_bytes += sz;
        os_unfair_lock_unlock(&residency_lock);
        mfx_out = nil;
    }
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float
                                                                                 width:w height:h mipmapped:NO];
    d.storageMode = MTLStorageModePrivate;
    d.hazardTrackingMode = MTLHazardTrackingModeUntracked;
    d.usage = need;
    mfx_out = [device newTextureWithDescriptor:d];
    if (mfx_out) {
        make_resident(mfx_out);
        mfx_out_w = w;
        mfx_out_h = h;
        mfx_out_usage = need;
    }
    return mfx_out;
}

static id<MTLTexture> ensure_mfx_exp(void)
{
    if (mfx_exp) return mfx_exp;
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR16Float
                                                                                 width:1 height:1 mipmapped:NO];
    d.storageMode = MTLStorageModePrivate;
    d.hazardTrackingMode = MTLHazardTrackingModeUntracked;
    d.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    mfx_exp = [device newTextureWithDescriptor:d];
    if (mfx_exp) make_resident(mfx_exp);
    return mfx_exp;
}

static id<MTLTexture> mfx_exp_one;
static id<MTLTexture> ensure_mfx_exp_one(void)
{
    if (mfx_exp_one) return mfx_exp_one;
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR16Float
                                                                                 width:1 height:1 mipmapped:NO];
    d.storageMode = MTLStorageModeShared;
    d.usage = MTLTextureUsageShaderRead;
    id<MTLTexture> t = [device newTextureWithDescriptor:d];
    if (t) {
        uint16_t one = 0x3C00; // 1.0 in IEEE-754 binary16
        [t replaceRegion:MTLRegionMake2D(0, 0, 1, 1) mipmapLevel:0 withBytes:&one bytesPerRow:2];
        make_resident(t);
        mfx_exp_one = t;
    }
    return mfx_exp_one;
}

struct clear_uav_args { uint32_t v[4]; uint32_t x0, y0, w, h, slices, channels, z0, _pad; };

static id<MTLComputePipelineState> clear_uav_pipeline(u64 mode)
{
    static id<MTLComputePipelineState> made[19];
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        NSError *e = nil;
        id<MTLLibrary> l = [device newLibraryWithSource:[NSString stringWithUTF8String:CLEAR_UAV_SOURCE] options:nil error:&e];
        static NSString *names[19] = {
            @"clear_buf_u32",
            @"clear_tex2d_f", @"clear_tex2d_u", @"clear_tex2d_i",
            @"clear_tex2da_f", @"clear_tex2da_u", @"clear_tex2da_i",
            @"clear_tex3d_f", @"clear_tex3d_u", @"clear_tex3d_i",
            @"scale_tex3d_f",
            @"inline_copy_u32", @"inline_fill_u32",
            @"inline_copy_u4", @"inline_fill_u4",
            @"copy_tex2d_f", @"copy_tex2d_u",
            @"copy_tex2da_f", @"copy_tex2da_u"
        };
        for (int i = 0; i < 19; i++) {
            id<MTLFunction> f = [l newFunctionWithName:names[i]];
            made[i] = f ? [device newComputePipelineStateWithFunction:f error:&e] : nil;
            if (!made[i]) fprintf(stderr, "palmera_metal: clear_uav[%d] failed: %s\n", i, e.localizedDescription.UTF8String ?: "?");
        }
    });
    return mode < 19 ? made[mode] : nil;
}

// Returns 1 for bit-exact linear float/unorm 2D compute copies, 2 for unsigned
// integer formats, or 0 to fall back to MTLBlitCommandEncoder (sRGB/BCn/depth).
static inline int inline_copy_tex2d_kind(MTLPixelFormat fmt)
{
    switch (fmt) {
    case MTLPixelFormatR8Unorm:
    case MTLPixelFormatRG8Unorm:
    case MTLPixelFormatRGBA8Unorm:
    case MTLPixelFormatBGRA8Unorm:
    case MTLPixelFormatR16Unorm:
    case MTLPixelFormatRG16Unorm:
    case MTLPixelFormatRGBA16Unorm:
    case MTLPixelFormatR16Float:
    case MTLPixelFormatRG16Float:
    case MTLPixelFormatRGBA16Float:
    case MTLPixelFormatR32Float:
    case MTLPixelFormatRG32Float:
    case MTLPixelFormatRGBA32Float:
    case MTLPixelFormatRG11B10Float:
    case MTLPixelFormatRGB10A2Unorm:
        return 1;
    case MTLPixelFormatR8Uint:
    case MTLPixelFormatRG8Uint:
    case MTLPixelFormatRGBA8Uint:
    case MTLPixelFormatR16Uint:
    case MTLPixelFormatRG16Uint:
    case MTLPixelFormatRGBA16Uint:
    case MTLPixelFormatR32Uint:
    case MTLPixelFormatRG32Uint:
    case MTLPixelFormatRGBA32Uint:
        return 2;
    default:
        return 0;
    }
}

// Compute kernels for GPU-side indirect RECTANGLE_LIST vertex expansion (3 corners -> 6 triangle vertices).
static const char *EXPAND_RECTS_SOURCE =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "struct RectExpandParams {\n"
    "    uint stride; uint max_rects; uint elems_len; uint indexed; uint src_verts;\n"
    "    uint elem_off[16]; uint elem_kind[16]; uint elem_n[16];\n"
    "};\n"
    "struct RectRewriteParams { uint max_rects; uint is_indexed; };\n"
    "static inline uint elem_bytes(uint k) { return k == 0 ? 4u : ((k == 1 || k == 2 || k == 4) ? 2u : 1u); }\n"
    "static inline float read_comp(const device uchar *p, uint k) {\n"
    "    if (k == 0) { uint u = uint(p[0]) | (uint(p[1]) << 8) | (uint(p[2]) << 16) | (uint(p[3]) << 24); return as_type<float>(u); }\n"
    "    if (k == 1) { ushort u = ushort(p[0]) | (ushort(p[1]) << 8); return float(as_type<half>(u)); }\n"
    "    if (k == 2) { ushort u = ushort(p[0]) | (ushort(p[1]) << 8); return float(u) / 65535.0f; }\n"
    "    if (k == 3) { return float(p[0]) / 255.0f; }\n"
    "    if (k == 4) { short s = as_type<short>(ushort(uint(p[0]) | (uint(p[1]) << 8))); return max(float(s) / 32767.0f, -1.0f); }\n"
    "    char s = as_type<char>(p[0]); return max(float(s) / 127.0f, -1.0f);\n"
    "}\n"
    "static inline void write_comp(device uchar *p, uint k, float v) {\n"
    "    if (k == 0) { uint u = as_type<uint>(v); p[0]=u&255; p[1]=(u>>8)&255; p[2]=(u>>16)&255; p[3]=(u>>24)&255; }\n"
    "    else if (k == 1) { ushort u = as_type<ushort>(half(v)); p[0]=u&255; p[1]=(u>>8)&255; }\n"
    "    else if (k == 2) { ushort u = ushort(rint(clamp(v, 0.0f, 1.0f) * 65535.0f)); p[0]=u&255; p[1]=(u>>8)&255; }\n"
    "    else if (k == 3) { p[0] = uchar(rint(clamp(v, 0.0f, 1.0f) * 255.0f)); }\n"
    "    else if (k == 4) { ushort u = as_type<ushort>(short(rint(clamp(v, -1.0f, 1.0f) * 32767.0f))); p[0]=u&255; p[1]=(u>>8)&255; }\n"
    "    else { p[0] = as_type<uchar>(char(rint(clamp(v, -1.0f, 1.0f) * 127.0f))); }\n"
    "}\n"
    "static inline uint fetch_index(const device uchar *ib, uint idx, uint indexed, int base_v, uint max_v) {\n"
    "    uint raw = (indexed == 2u)\n"
    "        ? (uint(ib[idx*4u]) | (uint(ib[idx*4u+1u]) << 8) | (uint(ib[idx*4u+2u]) << 16) | (uint(ib[idx*4u+3u]) << 24))\n"
    "        : (uint(ib[idx*2u]) | (uint(ib[idx*2u+1u]) << 8));\n"
    "    int v = int(raw) + base_v;\n"
    "    return uint(clamp(v, 0, max(int(max_v) - 1, 0)));\n"
    "}\n"
    "kernel void expand_rects_indirect(\n"
    "    const device uint *args [[buffer(0)]],\n"
    "    const device uchar *src [[buffer(1)]],\n"
    "    device uchar *dst [[buffer(2)]],\n"
    "    constant RectExpandParams &p [[buffer(3)]],\n"
    "    const device uchar *ib [[buffer(4)]],\n"
    "    uint rid [[thread_position_in_grid]]\n"
    ") {\n"
    "    uint rects = min(args[0] / 3u, p.max_rects);\n"
    "    if (rid >= rects || p.stride == 0 || p.src_verts == 0) return;\n"
    "    uint start_i = args[2];\n"
    "    uint v0, v1, v2;\n"
    "    if (p.indexed == 0u) {\n"
    "        uint last = p.src_verts - 1u;\n"
    "        v0 = min(start_i + rid * 3u, last);\n"
    "        v1 = min(v0 + 1u, last);\n"
    "        v2 = min(v0 + 2u, last);\n"
    "    } else {\n"
    "        int bv = as_type<int>(args[3]);\n"
    "        v0 = fetch_index(ib, start_i + rid * 3u, p.indexed, bv, p.src_verts);\n"
    "        v1 = fetch_index(ib, start_i + rid * 3u + 1u, p.indexed, bv, p.src_verts);\n"
    "        v2 = fetch_index(ib, start_i + rid * 3u + 2u, p.indexed, bv, p.src_verts);\n"
    "    }\n"
    "    uint s0 = v0 * p.stride;\n"
    "    uint s1 = v1 * p.stride;\n"
    "    uint s2 = v2 * p.stride;\n"
    "    uint right = 1u;\n"
    "    for (uint e = 0; e < p.elems_len; e++) {\n"
    "        uint k = p.elem_kind[e], off = p.elem_off[e], n = p.elem_n[e];\n"
    "        uint eb = elem_bytes(k);\n"
    "        if (k <= 1u && n >= 2u && off + 2u * eb <= p.stride) {\n"
    "            float2 q0 = float2(read_comp(src + s0 + off, k), read_comp(src + s0 + off + eb, k));\n"
    "            float2 q1 = float2(read_comp(src + s1 + off, k), read_comp(src + s1 + off + eb, k));\n"
    "            float2 q2 = float2(read_comp(src + s2 + off, k), read_comp(src + s2 + off + eb, k));\n"
    "            float d0 = abs(dot(q1 - q0, q2 - q0));\n"
    "            float d1 = abs(dot(q0 - q1, q2 - q1));\n"
    "            float d2 = abs(dot(q0 - q2, q1 - q2));\n"
    "            right = (d0 <= d1 && d0 <= d2) ? 0u : ((d1 <= d2) ? 1u : 2u);\n"
    "            break;\n"
    "        }\n"
    "    }\n"
    "    uint a = (right + 2u) % 3u, b = (right + 1u) % 3u;\n"
    "    uint sv[3] = { s0, s1, s2 };\n"
    "    uint map[6] = { 0u, 1u, 2u, a, b, a };\n"
    "    uint db = rid * 6u * p.stride;\n"
    "    for (uint slot = 0; slot < 6u; slot++) {\n"
    "        uint sp = sv[map[slot]], dp = db + slot * p.stride;\n"
    "        for (uint i = 0; i < p.stride; i++) dst[dp + i] = src[sp + i];\n"
    "    }\n"
    "    uint d5 = db + 5u * p.stride;\n"
    "    for (uint e = 0; e < p.elems_len; e++) {\n"
    "        uint k = p.elem_kind[e], off = p.elem_off[e], n = p.elem_n[e];\n"
    "        uint eb = elem_bytes(k);\n"
    "        uint inside = (off < p.stride) ? ((p.stride - off) / eb) : 0u;\n"
    "        uint cnt = min(n, inside);\n"
    "        for (uint c = 0; c < cnt; c++) {\n"
    "            uint co = off + c * eb;\n"
    "            float va = read_comp(src + sv[a] + co, k);\n"
    "            float vb = read_comp(src + sv[b] + co, k);\n"
    "            float vr = read_comp(src + sv[right] + co, k);\n"
    "            write_comp(dst + d5 + co, k, va + vb - vr);\n"
    "        }\n"
    "    }\n"
    "}\n"
    "kernel void rewrite_rect_indirect(device uint *args [[buffer(0)]], constant RectRewriteParams &rw [[buffer(1)]]) {\n"
    "    uint rects = min(args[0] / 3u, rw.max_rects);\n"
    "    args[0] = rects * 6u;\n"
    "    args[2] = 0u;\n"
    "    if (rw.is_indexed != 0u) args[3] = args[4];\n"
    "}\n";

struct rect_expand_params {
    uint32_t stride, max_rects, elems_len, indexed, src_verts;
    uint32_t elem_off[16], elem_kind[16], elem_n[16];
};
struct rect_rewrite_params { uint32_t max_rects, is_indexed; };

static id<MTLComputePipelineState> expand_rects_pipeline(int rewrite)
{
    static id<MTLComputePipelineState> made[2];
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        NSError *e = nil;
        id<MTLLibrary> l = [device newLibraryWithSource:[NSString stringWithUTF8String:EXPAND_RECTS_SOURCE] options:nil error:&e];
        static NSString *names[2] = {@"expand_rects_indirect", @"rewrite_rect_indirect"};
        for (int i = 0; i < 2; i++) {
            id<MTLFunction> f = [l newFunctionWithName:names[i]];
            made[i] = f ? [device newComputePipelineStateWithFunction:f error:&e] : nil;
            if (!made[i]) fprintf(stderr, "palmera_metal: expand_rects[%d] failed: %s\n", i, e.localizedDescription.UTF8String ?: "?");
        }
    });
    return made[rewrite ? 1 : 0];
}

static id<MTLComputePipelineState> clamp_batch_pipeline(void)
{
    static id<MTLComputePipelineState> made;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        NSError *e = nil;
        id<MTLLibrary> l = [device newLibraryWithSource:[NSString stringWithUTF8String:CLAMP_SOURCE] options:nil error:&e];
        id<MTLFunction> f = [l newFunctionWithName:@"clamp_batch"];
        made = f ? [device newComputePipelineStateWithFunction:f error:&e] : nil;
        if (!made) fprintf(stderr, "palmera_metal: indirect clamp did not build: %s\n", e.localizedDescription.UTF8String ?: "?");
    });
    return made;
}

struct clamp_job {
    u64 in_gpu;
    u64 count_gpu;
    uint32_t out_off, kind, stride, records, counted, widest, vertices, _pad;
};
_Static_assert(sizeof(struct clamp_job) == 48, "clamp_job must match MSL ClampJob (48 bytes)");

static id<MTLComputePipelineState> clamp_draws_pipeline(void)
{
    static id<MTLComputePipelineState> made;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        NSError *e = nil;
        NSString *source = [NSString stringWithFormat:@"%s%s", CLAMP_SOURCE, DRAW_SOURCE];
        id<MTLLibrary> l = [device newLibraryWithSource:source options:nil error:&e];
        id<MTLFunction> f = [l newFunctionWithName:@"clamp_draws"];
        made = f ? [device newComputePipelineStateWithFunction:f error:&e] : nil;
        if (made && (made.threadExecutionWidth > 32 || made.maxTotalThreadsPerThreadgroup < 64)) made = nil;
        if (!made) fprintf(stderr, "palmera_metal: using general indirect clamp: %s\n", e.localizedDescription.UTF8String ?: "?");
    });
    return made;
}

// Each code is a byte delta from the lowest GPU address with the index
// flag in bit zero. Validate each source separately. Only integer addresses
// share a range, never a pointer into another allocation.
struct draw_stream { u64 base; uint32_t out_off, stride; };
_Static_assert(sizeof(struct draw_stream) == 16, "draw_stream must match MSL DrawStream");

struct draw_range { u64 handle, base, length, low, high; };

static int note_draw(struct draw_range *r, const u64 *c)
{
    if (c[0] > 1 || c[4] != 1 || c[5] || (c[2] & 3)) return 0;
    if (r->handle != c[1]) {
        __unsafe_unretained id<MTLBuffer> input = OBJ(c[1]);
        r->handle = c[1];
        r->base = input.gpuAddress;
        r->length = input.length;
        if (!r->base || (r->base & 3) || r->length > UINT64_MAX - r->base) return 0;
    }
    if (c[2] > r->length || (c[0] ? 20u : 16u) > r->length - c[2]) return 0;
    u64 addr = r->base + c[2];
    if (addr < r->low) r->low = addr;
    if (addr > r->high) r->high = addr;
    return r->high - r->low <= UINT32_MAX;
}

// The stream and the retained buffers' addresses stay fixed while encoding.
// Reuse the last source within a run on the fill pass as well.
static uint32_t draw_code(struct draw_range *r, const u64 *c)
{
    if (r->handle != c[1]) {
        __unsafe_unretained id<MTLBuffer> input = OBJ(c[1]);
        r->handle = c[1];
        r->base = input.gpuAddress;
    }
    return (uint32_t)(r->base + c[2] - r->low) | (uint32_t)c[0];
}

static u64 draw_stream_bytes(u64 used, u64 capacity, u64 n)
{
    // Prove every 32-byte output allocation and its offset fit before
    // choosing a layout. Reserve the general path's full scratch as usual.
    if (!n || n > UINT32_MAX / 32 || used > UINT32_MAX || used > capacity) return 0;
    u64 bytes = sizeof(struct draw_stream) + ((4 * n + 15) & ~15ull);
    u64 need = bytes + 32 * n;
    return need <= UINT32_MAX - used && need <= capacity - used ? bytes : 0;
}

// Dispatches `n_jobs` clamp_job entries written at `scratch + jobs_off`.
static void dispatch_clamp_batch(id<MTLComputeCommandEncoder> compute, id<MTLBuffer> scratch, u64 jobs_off, u64 n_jobs)
{
    id<MTLComputePipelineState> p = clamp_batch_pipeline();
    if (!p || !scratch || !n_jobs) return;
    [compute setComputePipelineState:p];
    [compute setBuffer:scratch offset:jobs_off atIndex:0];
    [compute setBuffer:scratch offset:0 atIndex:1];
    [compute setBuffer:scratch offset:0 atIndex:2];
    [compute dispatchThreadgroups:MTLSizeMake(n_jobs, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
}

// What the converter's emulated stages read at buffer 5 (object and mesh).
struct __attribute__((packed)) draw_info {
    uint16_t index_type;
    uint8_t topology, threads_per_patch;
    uint16_t primitives_per_mesh_group, object_group_vertices, mesh_group_primitives;
    uint16_t geometry_instances, patches_per_object_group, control_points;
    uint64_t index_buffer;
};
_Static_assert(sizeof(struct draw_info) == 24, "the converter's draw info is 24 bytes");

static float as_float(u64 bits)
{
    uint32_t b = (uint32_t)bits;
    float f;
    memcpy(&f, &b, 4);
    return f;
}

// Clamp a float clear channel to the target integer pixel format's exact
// bounds in double precision (D3D12 ClearRenderTargetView saturation).
// Under x86_64 Rosetta, Apple's Metal driver converts double MTLClearColor
// channels to integer formats via unchecked x86 float-to-int conversion,
// turning +inf or >= 2^32 into 0x00000000 on R32Uint (breaking 0xFFFFFFFF
// depth sentinels) and 0x80000000 on R32Sint.
static double clamp_int_clear(MTLPixelFormat fmt, int ch, float v)
{
    double d = (double)v;
    double lo, hi;
    switch (fmt) {
    case MTLPixelFormatR8Uint:
    case MTLPixelFormatRG8Uint:
    case MTLPixelFormatRGBA8Uint:
        lo = 0.0; hi = 255.0; break;
    case MTLPixelFormatR8Sint:
    case MTLPixelFormatRG8Sint:
    case MTLPixelFormatRGBA8Sint:
        lo = -128.0; hi = 127.0; break;
    case MTLPixelFormatR16Uint:
    case MTLPixelFormatRG16Uint:
    case MTLPixelFormatRGBA16Uint:
        lo = 0.0; hi = 65535.0; break;
    case MTLPixelFormatR16Sint:
    case MTLPixelFormatRG16Sint:
    case MTLPixelFormatRGBA16Sint:
        lo = -32768.0; hi = 32767.0; break;
    case MTLPixelFormatR32Uint:
    case MTLPixelFormatRG32Uint:
    case MTLPixelFormatRGBA32Uint:
        lo = 0.0; hi = (double)UINT32_MAX; break;
    case MTLPixelFormatR32Sint:
    case MTLPixelFormatRG32Sint:
    case MTLPixelFormatRGBA32Sint:
        lo = (double)INT32_MIN; hi = (double)INT32_MAX; break;
    case MTLPixelFormatRGB10A2Uint:
        lo = 0.0; hi = (ch == 3) ? 3.0 : 1023.0; break;
    default:
        return d;
    }
    if (isnan(d)) return 0.0;
    if (d <= lo) return lo;
    if (d >= hi) return hi;
    return trunc(d);
}

static MTLClearColor make_clear_color(MTLPixelFormat fmt, u64 w0, u64 w1)
{
    return MTLClearColorMake(
        clamp_int_clear(fmt, 0, as_float(w0)),
        clamp_int_clear(fmt, 1, as_float(w0 >> 32)),
        clamp_int_clear(fmt, 2, as_float(w1)),
        clamp_int_clear(fmt, 3, as_float(w1 >> 32))
    );
}

// The stages a fence or barrier waits for or covers in a render pass.
static const MTLRenderStages ALL_RENDER = MTLRenderStageVertex | MTLRenderStageFragment | MTLRenderStageObject | MTLRenderStageMesh;

// Report the first few command buffers that caused GPU errors (not the victims
// of an earlier fault, code 1).
static void report_error(id<MTLCommandBuffer> done, u64 serial)
{
    static _Atomic u64 said, said_code1;
    NSError *e = done.error;
    if (e.code == 1) {
        if (atomic_fetch_add(&said_code1, 1) >= 4) return;
    } else if (atomic_fetch_add(&said, 1) >= 10) {
        return;
    }
    say_memory("a GPU error");
    fprintf(stderr, "palmera_metal: command buffer %llu failed: code %ld, %s\n", serial, (long)e.code,
            e.localizedDescription.UTF8String ?: "?");
}

// Cached IMPs for the hottest MTLComputeCommandEncoder and MTLRenderCommandEncoder
// selectors. Guarded by `submit_lock`; re-validated on encoder creation so any
// debug/capture wrapper class change is handled seamlessly.
struct compute_imps {
    Class cls;
    SEL s_pipe, s_buf, s_boff, s_bytes, s_disp, s_disp_ind, s_bar;
    void (*pipe)(id, SEL, id);
    void (*buf)(id, SEL, id, NSUInteger, NSUInteger);
    void (*boff)(id, SEL, NSUInteger, NSUInteger);
    void (*bytes)(id, SEL, const void *, NSUInteger, NSUInteger);
    void (*disp)(id, SEL, MTLSize, MTLSize);
    void (*disp_ind)(id, SEL, id, NSUInteger, MTLSize);
    void (*bar)(id, SEL, MTLBarrierScope);
};
struct render_imps {
    Class cls;
    SEL s_pipe, s_depth, s_bar;
    SEL s_vbuf, s_vboff, s_vbufs, s_fbuf, s_fboff, s_mbuf, s_mboff, s_obuf, s_oboff;
    SEL s_draw, s_drawi, s_draw_ind, s_drawi_ind, s_mesh, s_mesh_ind;
    void (*pipe)(id, SEL, id);
    void (*depth)(id, SEL, id);
    void (*bar)(id, SEL, MTLBarrierScope, MTLRenderStages, MTLRenderStages);
    void (*vbuf)(id, SEL, id, NSUInteger, NSUInteger);
    void (*vboff)(id, SEL, NSUInteger, NSUInteger);
    void (*vbufs)(id, SEL, id, NSUInteger, NSUInteger, NSUInteger);
    void (*fbuf)(id, SEL, id, NSUInteger, NSUInteger);
    void (*fboff)(id, SEL, NSUInteger, NSUInteger);
    void (*mbuf)(id, SEL, id, NSUInteger, NSUInteger);
    void (*mboff)(id, SEL, NSUInteger, NSUInteger);
    void (*obuf)(id, SEL, id, NSUInteger, NSUInteger);
    void (*oboff)(id, SEL, NSUInteger, NSUInteger);
    void (*draw)(id, SEL, MTLPrimitiveType, NSUInteger, NSUInteger, NSUInteger, NSUInteger);
    void (*drawi)(id, SEL, MTLPrimitiveType, NSUInteger, MTLIndexType, id, NSUInteger, NSUInteger, NSInteger, NSUInteger);
    void (*draw_ind)(id, SEL, MTLPrimitiveType, id, NSUInteger);
    void (*drawi_ind)(id, SEL, MTLPrimitiveType, MTLIndexType, id, NSUInteger, id, NSUInteger);
    void (*mesh)(id, SEL, MTLSize, MTLSize, MTLSize);
    void (*mesh_ind)(id, SEL, id, NSUInteger, MTLSize, MTLSize);
};
static struct compute_imps c_imp;
static struct render_imps r_imp;

static inline IMP lookup_real_imp(Class cls, SEL sel)
{
    Method m = class_getInstanceMethod(cls, sel);
    return m ? method_getImplementation(m) : NULL;
}

static void refresh_compute_imps(id<MTLComputeCommandEncoder> enc)
{
    Class cls = object_getClass(enc);
    if (__builtin_expect(cls == c_imp.cls, 1)) return;
    c_imp.cls = cls;
    c_imp.s_pipe = @selector(setComputePipelineState:);
    c_imp.s_buf = @selector(setBuffer:offset:atIndex:);
    c_imp.s_boff = @selector(setBufferOffset:atIndex:);
    c_imp.s_bytes = @selector(setBytes:length:atIndex:);
    c_imp.s_disp = @selector(dispatchThreadgroups:threadsPerThreadgroup:);
    c_imp.s_disp_ind = @selector(dispatchThreadgroupsWithIndirectBuffer:indirectBufferOffset:threadsPerThreadgroup:);
    c_imp.s_bar = @selector(memoryBarrierWithScope:);
    c_imp.pipe = (void (*)(id, SEL, id))lookup_real_imp(cls, c_imp.s_pipe);
    c_imp.buf = (void (*)(id, SEL, id, NSUInteger, NSUInteger))lookup_real_imp(cls, c_imp.s_buf);
    c_imp.boff = (void (*)(id, SEL, NSUInteger, NSUInteger))lookup_real_imp(cls, c_imp.s_boff);
    c_imp.bytes = (void (*)(id, SEL, const void *, NSUInteger, NSUInteger))lookup_real_imp(cls, c_imp.s_bytes);
    c_imp.disp = (void (*)(id, SEL, MTLSize, MTLSize))lookup_real_imp(cls, c_imp.s_disp);
    c_imp.disp_ind = (void (*)(id, SEL, id, NSUInteger, MTLSize))lookup_real_imp(cls, c_imp.s_disp_ind);
    c_imp.bar = (void (*)(id, SEL, MTLBarrierScope))lookup_real_imp(cls, c_imp.s_bar);
}

static void refresh_render_imps(id<MTLRenderCommandEncoder> enc)
{
    Class cls = object_getClass(enc);
    if (__builtin_expect(cls == r_imp.cls, 1)) return;
    r_imp.cls = cls;
    r_imp.s_pipe = @selector(setRenderPipelineState:);
    r_imp.s_depth = @selector(setDepthStencilState:);
    r_imp.s_bar = @selector(memoryBarrierWithScope:afterStages:beforeStages:);
    r_imp.s_vbuf = @selector(setVertexBuffer:offset:atIndex:);
    r_imp.s_vboff = @selector(setVertexBufferOffset:atIndex:);
    r_imp.s_vbufs = @selector(setVertexBuffer:offset:attributeStride:atIndex:);
    r_imp.s_fbuf = @selector(setFragmentBuffer:offset:atIndex:);
    r_imp.s_fboff = @selector(setFragmentBufferOffset:atIndex:);
    r_imp.s_mbuf = @selector(setMeshBuffer:offset:atIndex:);
    r_imp.s_mboff = @selector(setMeshBufferOffset:atIndex:);
    r_imp.s_obuf = @selector(setObjectBuffer:offset:atIndex:);
    r_imp.s_oboff = @selector(setObjectBufferOffset:atIndex:);
    r_imp.s_draw = @selector(drawPrimitives:vertexStart:vertexCount:instanceCount:baseInstance:);
    r_imp.s_drawi = @selector(drawIndexedPrimitives:indexCount:indexType:indexBuffer:indexBufferOffset:instanceCount:baseVertex:baseInstance:);
    r_imp.s_draw_ind = @selector(drawPrimitives:indirectBuffer:indirectBufferOffset:);
    r_imp.s_drawi_ind = @selector(drawIndexedPrimitives:indexType:indexBuffer:indexBufferOffset:indirectBuffer:indirectBufferOffset:);
    r_imp.s_mesh = @selector(drawMeshThreadgroups:threadsPerObjectThreadgroup:threadsPerMeshThreadgroup:);
    r_imp.s_mesh_ind = @selector(drawMeshThreadgroupsWithIndirectBuffer:indirectBufferOffset:threadsPerObjectThreadgroup:threadsPerMeshThreadgroup:);
    r_imp.pipe = (void (*)(id, SEL, id))lookup_real_imp(cls, r_imp.s_pipe);
    r_imp.depth = (void (*)(id, SEL, id))lookup_real_imp(cls, r_imp.s_depth);
    r_imp.bar = (void (*)(id, SEL, MTLBarrierScope, MTLRenderStages, MTLRenderStages))lookup_real_imp(cls, r_imp.s_bar);
    r_imp.vbuf = (void (*)(id, SEL, id, NSUInteger, NSUInteger))lookup_real_imp(cls, r_imp.s_vbuf);
    r_imp.vboff = (void (*)(id, SEL, NSUInteger, NSUInteger))lookup_real_imp(cls, r_imp.s_vboff);
    r_imp.vbufs = (void (*)(id, SEL, id, NSUInteger, NSUInteger, NSUInteger))lookup_real_imp(cls, r_imp.s_vbufs);
    r_imp.fbuf = (void (*)(id, SEL, id, NSUInteger, NSUInteger))lookup_real_imp(cls, r_imp.s_fbuf);
    r_imp.fboff = (void (*)(id, SEL, NSUInteger, NSUInteger))lookup_real_imp(cls, r_imp.s_fboff);
    r_imp.mbuf = (void (*)(id, SEL, id, NSUInteger, NSUInteger))lookup_real_imp(cls, r_imp.s_mbuf);
    r_imp.mboff = (void (*)(id, SEL, NSUInteger, NSUInteger))lookup_real_imp(cls, r_imp.s_mboff);
    r_imp.obuf = (void (*)(id, SEL, id, NSUInteger, NSUInteger))lookup_real_imp(cls, r_imp.s_obuf);
    r_imp.oboff = (void (*)(id, SEL, NSUInteger, NSUInteger))lookup_real_imp(cls, r_imp.s_oboff);
    r_imp.draw = (void (*)(id, SEL, MTLPrimitiveType, NSUInteger, NSUInteger, NSUInteger, NSUInteger))lookup_real_imp(cls, r_imp.s_draw);
    r_imp.drawi = (void (*)(id, SEL, MTLPrimitiveType, NSUInteger, MTLIndexType, id, NSUInteger, NSUInteger, NSInteger, NSUInteger))lookup_real_imp(cls, r_imp.s_drawi);
    r_imp.draw_ind = (void (*)(id, SEL, MTLPrimitiveType, id, NSUInteger))lookup_real_imp(cls, r_imp.s_draw_ind);
    r_imp.drawi_ind = (void (*)(id, SEL, MTLPrimitiveType, MTLIndexType, id, NSUInteger, id, NSUInteger))lookup_real_imp(cls, r_imp.s_drawi_ind);
    r_imp.mesh = (void (*)(id, SEL, MTLSize, MTLSize, MTLSize))lookup_real_imp(cls, r_imp.s_mesh);
    r_imp.mesh_ind = (void (*)(id, SEL, id, NSUInteger, MTLSize, MTLSize))lookup_real_imp(cls, r_imp.s_mesh_ind);
}

// Helper: peeks past consecutive K_BARRIER words and returns the next command
// kind (`0` at end of stream).
static inline u64 peek_after_barriers(const u64 *w, u64 words, u64 pos)
{
    while (pos < words) {
        u64 ph = w[pos], pl = (ph >> 16) & 0xffff, pk = ph & 0xffff;
        if (pl == 0 || pos + pl > words) return 0;
        if (pk != K_BARRIER) return pk;
        pos += pl;
    }
    return 0;
}

static inline int kind_ends_compute_unconditionally(u64 k)
{
    return k == 0 || k == K_UPLOAD || k == K_DOWNLOAD || k == K_RESOLVE
        || k == K_TEMPORAL_UPSCALE || k == K_SPATIAL_UPSCALE || k == K_METALFX_INTERPOLATE;
}

// 7: encodes one stream into one command buffer and commits it. `serial`
// gets the number the completion word reaches when the GPU has finished it.
// `bad` names the word where decoding stopped, when it did.
struct submit_args { u64 stream, words, ok, serial, bad; };
static NTSTATUS submit(void *p)
{
    struct submit_args *a = p;
    promote_bridge_thread_qos_once();
    @autoreleasepool {
        const u64 *w = (const u64 *)(uintptr_t)a->stream;
        // Encoded and committed under the submit lock, in one piece: fence
        // waits are ordered as encoded (see `present`).
        u64 sub_enter_ns = stats_enabled() ? now_ns() : 0;
        pthread_mutex_lock(&submit_lock);
        u64 sub_locked_ns = sub_enter_ns ? now_ns() : 0;
        id<MTLCommandBuffer> commands = [queue commandBufferWithUnretainedReferences];
        NSMutableArray *cb_retain = nil;
        id<MTLComputeCommandEncoder> compute = nil;
        id<MTLBlitCommandEncoder> blit = nil;
        id<MTLRenderCommandEncoder> render = nil;
        MTLRenderPassDescriptor *fg_pass = nil;
        unsigned fg_pipeline_writes = 0, fg_draw_writes = 0;
        int fg_pipeline_reverse_z = -1, fg_draw_reverse_z = -1;
        u64 cur_cpipe = 0, cur_ch0 = 0, cur_ch1 = 0;
        int cur_ctlab = 0, cur_rtlab[4] = {0, 0, 0, 0};
        u64 cur_rpipe = 0, cur_rdstate = ~0ull, cur_rh[4][2] = {{0}};
        u64 cur_raster[7] = {0}, cur_blend[2] = {0}, cur_sref[2] = {0};
        u64 cur_vp_n = 0, cur_vp[48] = {0}, cur_sc_n = 0, cur_sc[32] = {0};
        u64 cur_vb_buf[32] = {0}, cur_vb_off[32] = {0}, cur_vb_str[32] = {0};
        uint8_t cur_vb_set[32] = {0};
        int cur_has_raster = 0, cur_has_blend = 0, cur_has_sref = 0;
        int compute_dirty = 0, pending_c_bar = 0, render_dirty = 0, rect_expanded_next = 0;
        // Compute encoder dispatch mode (`PALMERA_METAL_SERIAL_COMPUTE`):
        // - default (`pipeline`): `MTLDispatchTypeConcurrent` with an automatic
        //   memory barrier on every compute pipeline switch (both direct and
        //   indirect).
        // - `direct`: opt-in `MTLDispatchTypeConcurrent` with an automatic
        //   memory barrier only on direct compute (`K_DISPATCH`) pipeline
        //   switches, letting back-to-back indirect compute (`K_INDIRECT`)
        //   passes overlap until an explicit `K_BARRIER`.
        // - `1`: strict `MTLDispatchTypeSerial` (drains after every dispatch).
        // - `0`: full `MTLDispatchTypeConcurrent` (only explicit barriers sync).
        static int serial_compute = -1;
        if (serial_compute < 0) {
            const char *v = getenv("PALMERA_METAL_SERIAL_COMPUTE");
            if (!v || !v[0] || strcmp(v, "direct") == 0) serial_compute = 3;
            else if (strcmp(v, "0") == 0) serial_compute = 0;
            else if (strcmp(v, "pipeline") == 0) serial_compute = 2;
            else serial_compute = 1;
        }
        static id<MTLDepthStencilState> default_depth = nil;
        if (!default_depth) {
            MTLDepthStencilDescriptor *dd = [MTLDepthStencilDescriptor new];
            dd.depthCompareFunction = MTLCompareFunctionAlways;
            dd.depthWriteEnabled = NO;
            default_depth = [device newDepthStencilStateWithDescriptor:dd];
        }
        int st_on = stats_enabled();
        u64 st_enc_t0 = st_on ? now_ns() : 0;
        u64 st_cenc = 0, st_renc = 0, st_benc = 0, st_rpipe = 0, st_rpar = 0, st_rmerge = 0;
        u64 st_disp = 0, st_draw = 0, st_mesh = 0;
        u64 st_icb = 0, st_icc = 0, st_icu1 = 0, st_irb = 0, st_irc = 0;
        u64 st_bc = 0, st_bc_imp = 0, st_bc_narrow = 0, st_bc_skip = 0, st_br = 0, st_sdepth = 0, st_cuav = 0, st_rcom = 0, st_rcom_ns = 0, st_extra_cbs = 0;
        u64 pass_w = 0, pass_h = 0;
        int depth_scratch_dirty = 0, cb_encoded = 0, sub_cb_committed = 0;
        static int tbdr_pipeline = -1;
        if (tbdr_pipeline < 0) {
            const char *v = getenv("PALMERA_METAL_TBDR_PIPELINE");
            tbdr_pipeline = (!v || strcmp(v, "0") != 0);
        }
        static int parallel_render = -1;
        if (parallel_render < 0) {
            const char *v = getenv("PALMERA_METAL_PARALLEL_RENDER");
            parallel_render = (!v || strcmp(v, "0") != 0);
        }
        static int merge_passes = -1;
        if (merge_passes < 0) {
            const char *v = getenv("PALMERA_METAL_MERGE_PASSES");
            merge_passes = (!v || strcmp(v, "0") != 0);
        }
        u64 cur_pass_o[52];
        int has_cur_pass = 0, skip_next_pass = 0;
        int cur_pass_wrote_depth = 0, cur_dstate_writes_depth = 0;
        // Direct dispatch for uncounted single-record indirect compute (`o[5] == 0 && records == 1`):
        // avoids GPU clamp_batch + MTLFence compute encoder splits (`=1` default, `=2` fence split on dirty, `=0` off).
        static int direct_ind_c = -1;
        if (direct_ind_c < 0) {
            const char *v = getenv("PALMERA_METAL_DIRECT_INDIRECT_COMPUTE");
            direct_ind_c = (v && v[0]) ? atoi(v) : 1;
        }
        static int compact_draws = -1;
        if (compact_draws < 0) {
            const char *v = getenv("PALMERA_METAL_COMPACT_DRAWS");
            compact_draws = v && !strcmp(v, "1") && [device supportsFamily:MTLGPUFamilyApple4] && !getenv("MTL_DEBUG_LAYER");
        }
        int pack_draws = compact_draws && st_on < 3 && !MTLCaptureManager.sharedCaptureManager.isCapturing;
        int compute_wrote_since_enc = 0;
        int ind_c_saw_barrier = 0;
        int saved_rfence_count = rfence_count;
        int saved_render_barrier = render_barrier_pending;
        int saved_render_frag_barrier = render_frag_barrier_pending;
        int saved_rgroup_att_n = rgroup_att_n;
        // Command buffers split across separate submissions always serialize at entry.
        if (rfence_count > 0) render_barrier_pending = 1;
        int gprof_slot = -1;
        id<MTLCounterSampleBuffer> gprof_sb = (st_on >= 2) ? gprof_acquire_sb(&gprof_slot) : nil;
        MTLTimestamp gprof_min_ts = 0;
        if (gprof_sb) {
            MTLTimestamp _c = 0;
            [device sampleTimestamps:&_c gpuTimestamp:&gprof_min_ts];
        }
        struct gprof_rec gprof_recs[GPROF_MAX_RECS];
        u64 gprof_rc = 0, gprof_nsamp = 0;
        int gprof_cur = -1;
#define GPROF_TAG(bit) do { if (gprof_cur >= 0) gprof_recs[gprof_cur].flags |= (uint16_t)(bit); } while (0)
#define GPROF_CPIPE(h) do { if (gprof_cur >= 0 && (h)) { \
            u64 _cp = gprof_recs[gprof_cur].cpipe; \
            if (_cp == 0) gprof_recs[gprof_cur].cpipe = (h); \
            else if (_cp != (h)) gprof_recs[gprof_cur].cpipe = ~0ull; \
        } } while (0)
#define C_PIPE(p) do { __unsafe_unretained id _p = (p); if (__builtin_expect(c_imp.pipe != NULL, 1)) c_imp.pipe(compute, c_imp.s_pipe, _p); else [compute setComputePipelineState:_p]; } while (0)
#define C_BUF(b, off, idx) do { __unsafe_unretained id _b = (b); if (__builtin_expect(c_imp.buf != NULL, 1)) c_imp.buf(compute, c_imp.s_buf, _b, (off), (idx)); else [compute setBuffer:_b offset:(off) atIndex:(idx)]; } while (0)
#define C_BOFF(off, idx) do { if (__builtin_expect(c_imp.boff != NULL, 1)) c_imp.boff(compute, c_imp.s_boff, (off), (idx)); else [compute setBufferOffset:(off) atIndex:(idx)]; } while (0)
#define C_BYTES(ptr, ln, idx) do { if (__builtin_expect(c_imp.bytes != NULL, 1)) c_imp.bytes(compute, c_imp.s_bytes, (ptr), (ln), (idx)); else [compute setBytes:(ptr) length:(ln) atIndex:(idx)]; } while (0)
#define C_DISP(g, t) do { if (__builtin_expect(c_imp.disp != NULL, 1)) c_imp.disp(compute, c_imp.s_disp, (g), (t)); else [compute dispatchThreadgroups:(g) threadsPerThreadgroup:(t)]; } while (0)
#define C_DISP_IND(b, off, t) do { __unsafe_unretained id _b = (b); if (__builtin_expect(c_imp.disp_ind != NULL, 1)) c_imp.disp_ind(compute, c_imp.s_disp_ind, _b, (off), (t)); else [compute dispatchThreadgroupsWithIndirectBuffer:_b indirectBufferOffset:(off) threadsPerThreadgroup:(t)]; } while (0)
#define C_BAR(sc) do { if (__builtin_expect(c_imp.bar != NULL, 1)) c_imp.bar(compute, c_imp.s_bar, (sc)); else [compute memoryBarrierWithScope:(sc)]; } while (0)
#define FLUSH_C_BAR(extra_mask) do { \
            int _em = (extra_mask); \
            int _tm = pending_c_bar | _em; \
            if (_tm) { \
                MTLBarrierScope _sc = 0; \
                if (_tm & 1) _sc |= MTLBarrierScopeBuffers; \
                if (_tm & 2) _sc |= MTLBarrierScopeTextures; \
                C_BAR(_sc); \
                if (pending_c_bar) { \
                    st_bc++; \
                    if (_tm != 3) st_bc_narrow++; \
                    if (_em) st_bc_skip++; \
                } \
                pending_c_bar = 0; \
                compute_dirty &= ~_tm; \
            } \
        } while (0)
#define R_PIPE(p) do { __unsafe_unretained id _p = (p); if (__builtin_expect(r_imp.pipe != NULL, 1)) r_imp.pipe(render, r_imp.s_pipe, _p); else [render setRenderPipelineState:_p]; } while (0)
#define R_DEPTH(d) do { __unsafe_unretained id _d = (d); if (__builtin_expect(r_imp.depth != NULL, 1)) r_imp.depth(render, r_imp.s_depth, _d); else [render setDepthStencilState:_d]; } while (0)
#define R_BAR(sc, af, bf) do { if (__builtin_expect(r_imp.bar != NULL, 1)) r_imp.bar(render, r_imp.s_bar, (sc), (af), (bf)); else [render memoryBarrierWithScope:(sc) afterStages:(af) beforeStages:(bf)]; } while (0)
#define R_VBUF(b, off, idx) do { __unsafe_unretained id _b = (b); if (__builtin_expect(r_imp.vbuf != NULL, 1)) r_imp.vbuf(render, r_imp.s_vbuf, _b, (off), (idx)); else [render setVertexBuffer:_b offset:(off) atIndex:(idx)]; } while (0)
#define R_VBOFF(off, idx) do { if (__builtin_expect(r_imp.vboff != NULL, 1)) r_imp.vboff(render, r_imp.s_vboff, (off), (idx)); else [render setVertexBufferOffset:(off) atIndex:(idx)]; } while (0)
#define R_VBUFS(b, off, str, idx) do { __unsafe_unretained id _b = (b); if (__builtin_expect(r_imp.vbufs != NULL, 1)) r_imp.vbufs(render, r_imp.s_vbufs, _b, (off), (str), (idx)); else [render setVertexBuffer:_b offset:(off) attributeStride:(str) atIndex:(idx)]; } while (0)
#define R_FBUF(b, off, idx) do { __unsafe_unretained id _b = (b); if (__builtin_expect(r_imp.fbuf != NULL, 1)) r_imp.fbuf(render, r_imp.s_fbuf, _b, (off), (idx)); else [render setFragmentBuffer:_b offset:(off) atIndex:(idx)]; } while (0)
#define R_FBOFF(off, idx) do { if (__builtin_expect(r_imp.fboff != NULL, 1)) r_imp.fboff(render, r_imp.s_fboff, (off), (idx)); else [render setFragmentBufferOffset:(off) atIndex:(idx)]; } while (0)
#define R_MBUF(b, off, idx) do { __unsafe_unretained id _b = (b); if (__builtin_expect(r_imp.mbuf != NULL, 1)) r_imp.mbuf(render, r_imp.s_mbuf, _b, (off), (idx)); else [render setMeshBuffer:_b offset:(off) atIndex:(idx)]; } while (0)
#define R_MBOFF(off, idx) do { if (__builtin_expect(r_imp.mboff != NULL, 1)) r_imp.mboff(render, r_imp.s_mboff, (off), (idx)); else [render setMeshBufferOffset:(off) atIndex:(idx)]; } while (0)
#define R_OBUF(b, off, idx) do { __unsafe_unretained id _b = (b); if (__builtin_expect(r_imp.obuf != NULL, 1)) r_imp.obuf(render, r_imp.s_obuf, _b, (off), (idx)); else [render setObjectBuffer:_b offset:(off) atIndex:(idx)]; } while (0)
#define R_OBOFF(off, idx) do { if (__builtin_expect(r_imp.oboff != NULL, 1)) r_imp.oboff(render, r_imp.s_oboff, (off), (idx)); else [render setObjectBufferOffset:(off) atIndex:(idx)]; } while (0)
#define R_DRAW(pt, vs, vc, ic, bi) do { if (__builtin_expect(r_imp.draw != NULL, 1)) r_imp.draw(render, r_imp.s_draw, (pt), (vs), (vc), (ic), (bi)); else [render drawPrimitives:(pt) vertexStart:(vs) vertexCount:(vc) instanceCount:(ic) baseInstance:(bi)]; } while (0)
#define R_DRAWI(pt, icnt, it, ib, ioff, inst, bv, bi) do { __unsafe_unretained id _ib = (ib); if (__builtin_expect(r_imp.drawi != NULL, 1)) r_imp.drawi(render, r_imp.s_drawi, (pt), (icnt), (it), _ib, (ioff), (inst), (bv), (bi)); else [render drawIndexedPrimitives:(pt) indexCount:(icnt) indexType:(it) indexBuffer:_ib indexBufferOffset:(ioff) instanceCount:(inst) baseVertex:(bv) baseInstance:(bi)]; } while (0)
#define R_DRAW_IND(pt, ib, ioff) do { __unsafe_unretained id _ib = (ib); if (__builtin_expect(r_imp.draw_ind != NULL, 1)) r_imp.draw_ind(render, r_imp.s_draw_ind, (pt), _ib, (ioff)); else [render drawPrimitives:(pt) indirectBuffer:_ib indirectBufferOffset:(ioff)]; } while (0)
#define R_DRAWI_IND(pt, it, idx_b, idx_off, ind_b, ind_off) do { __unsafe_unretained id _xb = (idx_b); __unsafe_unretained id _nb = (ind_b); if (__builtin_expect(r_imp.drawi_ind != NULL, 1)) r_imp.drawi_ind(render, r_imp.s_drawi_ind, (pt), (it), _xb, (idx_off), _nb, (ind_off)); else [render drawIndexedPrimitives:(pt) indexType:(it) indexBuffer:_xb indexBufferOffset:(idx_off) indirectBuffer:_nb indirectBufferOffset:(ind_off)]; } while (0)
#define R_MESH(g, ot, mt) do { if (__builtin_expect(r_imp.mesh != NULL, 1)) r_imp.mesh(render, r_imp.s_mesh, (g), (ot), (mt)); else [render drawMeshThreadgroups:(g) threadsPerObjectThreadgroup:(ot) threadsPerMeshThreadgroup:(mt)]; } while (0)
#define R_MESH_IND(b, off, ot, mt) do { __unsafe_unretained id _b = (b); if (__builtin_expect(r_imp.mesh_ind != NULL, 1)) r_imp.mesh_ind(render, r_imp.s_mesh_ind, _b, (off), (ot), (mt)); else [render drawMeshThreadgroupsWithIndirectBuffer:_b indirectBufferOffset:(off) threadsPerObjectThreadgroup:(ot) threadsPerMeshThreadgroup:(mt)]; } while (0)
#define NOTE_FG_DRAW() do { \
            if (cur_dstate_writes_depth) cur_pass_wrote_depth = 1; \
            if (__builtin_expect(fg_pass != nil, 0)) { \
                fg_draw_writes |= fg_pipeline_writes; \
                if (fg_pipeline_reverse_z >= 0) fg_draw_reverse_z = fg_pipeline_reverse_z; \
            } \
        } while (0)
#define RESET_COMPUTE_CACHE() do { cur_cpipe = 0; cur_ch0 = 0; cur_ch1 = 0; cur_ctlab = 0; } while (0)
#define RESET_RENDER_CACHE() do { cur_rpipe = 0; cur_rdstate = ~0ull; memset(cur_rh, 0, sizeof(cur_rh)); memset(cur_rtlab, 0, sizeof(cur_rtlab)); cur_has_raster = 0; cur_has_blend = 0; cur_has_sref = 0; cur_vp_n = 0; cur_sc_n = 0; memset(cur_vb_set, 0, sizeof(cur_vb_set)); } while (0)
#define END_COMPUTE if (compute) { if (pending_c_bar) { st_bc_skip++; pending_c_bar = 0; } [compute updateFence:fence]; [compute endEncoding]; compute = nil; compute_dirty = 0; compute_wrote_since_enc = 0; ind_c_saw_barrier = 0; clear_rfences(); gprof_cur = -1; RESET_COMPUTE_CACHE(); }
#define END_BLIT if (blit) { [blit updateFence:fence]; [blit endEncoding]; blit = nil; depth_scratch_dirty = 0; clear_rfences(); gprof_cur = -1; }
#define END_RENDER if (render) { \
            if (rfence_count < RFENCE_POOL) [render updateFence:rfences[rfence_count++] afterStages:ALL_RENDER]; \
            else [render updateFence:fence afterStages:ALL_RENDER]; \
            [render endEncoding]; \
            if (__builtin_expect(fg_pass != nil, 0)) { \
                fg_note_render_targets(fg_pass, fg_draw_writes, fg_draw_reverse_z); \
                fg_pass = nil; fg_draw_writes = 0; fg_draw_reverse_z = -1; \
                fg_pipeline_writes = 0; fg_pipeline_reverse_z = -1; \
            } \
            render = nil; render_dirty = 0; rect_expanded_next = 0; pass_w = 0; pass_h = 0; has_cur_pass = 0; skip_next_pass = 0; cur_pass_wrote_depth = 0; cur_dstate_writes_depth = 0; gprof_cur = -1; RESET_RENDER_CACHE(); }
#define COMPUTE if (!compute) { END_BLIT END_RENDER \
            if (gprof_sb && gprof_nsamp + 2 <= GPROF_MAX_SAMPLES && gprof_rc < GPROF_MAX_RECS) { \
                MTLComputePassDescriptor *cpd = [MTLComputePassDescriptor computePassDescriptor]; \
                cpd.dispatchType = (serial_compute == 1) ? MTLDispatchTypeSerial : MTLDispatchTypeConcurrent; \
                cpd.sampleBufferAttachments[0].sampleBuffer = gprof_sb; \
                cpd.sampleBufferAttachments[0].startOfEncoderSampleIndex = (NSUInteger)gprof_nsamp; \
                cpd.sampleBufferAttachments[0].endOfEncoderSampleIndex = (NSUInteger)(gprof_nsamp + 1); \
                compute = [commands computeCommandEncoderWithDescriptor:cpd]; \
                gprof_cur = (int)gprof_rc; \
                gprof_recs[gprof_rc++] = (struct gprof_rec){ .kind = 0, .flags = 0, .s0 = (uint16_t)gprof_nsamp, .s1 = (uint16_t)(gprof_nsamp + 1), .s2 = 0, .s3 = 0 }; \
                gprof_nsamp += 2; \
            } else { \
                compute = [commands computeCommandEncoderWithDispatchType:(serial_compute == 1) ? MTLDispatchTypeSerial : MTLDispatchTypeConcurrent]; \
                gprof_cur = -1; \
            } \
            refresh_compute_imps(compute); \
            [compute waitForFence:fence]; if (rfence_count > 0) { wait_rfences_compute(compute); clear_rfences(); } st_cenc++; cb_encoded = 1; }
#define BLIT if (!blit) { END_COMPUTE END_RENDER \
            if (gprof_sb && gprof_nsamp + 2 <= GPROF_MAX_SAMPLES && gprof_rc < GPROF_MAX_RECS) { \
                MTLBlitPassDescriptor *bpd = [MTLBlitPassDescriptor blitPassDescriptor]; \
                bpd.sampleBufferAttachments[0].sampleBuffer = gprof_sb; \
                bpd.sampleBufferAttachments[0].startOfEncoderSampleIndex = (NSUInteger)gprof_nsamp; \
                bpd.sampleBufferAttachments[0].endOfEncoderSampleIndex = (NSUInteger)(gprof_nsamp + 1); \
                blit = [commands blitCommandEncoderWithDescriptor:bpd]; \
                gprof_cur = (int)gprof_rc; \
                gprof_recs[gprof_rc++] = (struct gprof_rec){ .kind = 2, .flags = 0, .s0 = (uint16_t)gprof_nsamp, .s1 = (uint16_t)(gprof_nsamp + 1), .s2 = 0, .s3 = 0 }; \
                gprof_nsamp += 2; \
            } else { \
                blit = [commands blitCommandEncoder]; \
                gprof_cur = -1; \
            } \
            [blit waitForFence:fence]; if (rfence_count > 0) { wait_rfences_blit(blit); clear_rfences(); } st_benc++; cb_encoded = 1; }
#define FLUSH_RESIDENCY() do { commit_residency_added(st_on, &st_rcom, &st_rcom_ns); commit_residency_fg(); } while (0)
#define FLUSH_PRE_MFX() do { \
            if (render || rfence_count > 0) { BLIT END_BLIT } \
            else { END_COMPUTE END_BLIT END_RENDER } \
            FLUSH_RESIDENCY(); \
            if (cb_encoded) { \
                id<MTLCommandBuffer> _pre_cb = commands; \
                u64 _pre_ser = last_serial + 1; \
                double _pre_at = CACurrentMediaTime(), _pre_prev = last_commit_at; \
                last_commit_at = _pre_at; \
                [_pre_cb addCompletedHandler:^(id<MTLCommandBuffer> done) { \
                    if (done.status == MTLCommandBufferStatusError && error_word) { \
                        atomic_fetch_add(error_word, 1); \
                        report_error(done, _pre_ser); \
                    } \
                    if (gpu_word && done.status == MTLCommandBufferStatusCompleted \
                        && done.GPUEndTime > done.GPUStartTime && (done.GPUEndTime - done.GPUStartTime) < 60.0) { \
                        u64 cb_ns = (u64)((done.GPUEndTime - done.GPUStartTime) * 1e9); \
                        atomic_fetch_add(gpu_word, cb_ns); \
                        if (gprof_sb) atomic_fetch_add(&gprof_accum[GPROF_CB_WALL_NS], cb_ns); \
                        if (st_on) note_gpu_gap(done, "serial", _pre_ser, _pre_at, _pre_prev); \
                    } \
                }]; \
                attach_residency(_pre_cb); \
                [_pre_cb commit]; \
                commands = [queue commandBufferWithUnretainedReferences]; \
                cb_encoded = 0; \
                sub_cb_committed = 1; \
                st_extra_cbs++; \
            } \
        } while (0)
        // Indirect commands + TLAB arguments: pre-size pooled scratch and TLAB
        // shared buffers in one pass so dispatches/draws use `setBufferOffset:`
        // instead of per-call `setBytes:`.
        u64 at = 0;
        int ok = 1;
        u64 indirect = 0, indirect_clamped = 0, has_ind_render = 0, scratch_bytes = 16, tlab_bytes = 0;
        u64 rect_expands = 0, rect_scratch_bytes = 0, sync_depth_max_bytes = 0;
        u64 sync_depth_run_bytes = 0, sync_depth_run_count = 0;
        for (u64 i = 0; i < a->words;) {
            u64 h = w[i], k = h & 0xffff, l = (h >> 16) & 0xffff;
            // All look-ahead passes must see the same complete stream as the sizing pass.
            if (!l || l > a->words - i) { at = i; ok = 0; break; }
            int is_write_sdepth = 0;
            if (k == K_DISPATCH && l == 12) {
                tlab_bytes += (w[i + 5] + 15) & ~15ull;
            } else if (k == K_ARGS && l == 6) {
                tlab_bytes += (w[i + 3] + 15) & ~15ull;
            } else if (k == K_INDIRECT && l == 17) {
                indirect++;
                u64 ikind = w[i + 1];
                if (ikind == 2) {
                    tlab_bytes += (w[i + 13] + 15) & ~15ull;
                    // Uncounted single-record compute indirects execute directly without clamping.
                    if (!(direct_ind_c > 0 && w[i + 6] == 0 && w[i + 5] == 1 && w[i + 2])) {
                        indirect_clamped++;
                        scratch_bytes += ((w[i + 5] * 20 + 15) & ~15ull) + sizeof(struct clamp_job);
                    }
                } else {
                    has_ind_render = 1;
                    indirect_clamped++;
                    u64 rec_bytes = ikind >= 4 ? 32 : 20;
                    scratch_bytes += ((w[i + 5] * rec_bytes + 15) & ~15ull) + sizeof(struct clamp_job);
                }
            } else if (k == K_EXPAND_RECTS_INDIRECT && l >= 9) {
                rect_expands++;
                u64 out_b = w[i + 5] * 6ull * (w[i + 4] & 0xffffffffu);
                rect_scratch_bytes += (out_b + 15) & ~15ull;
            } else if (k == K_SYNC_DEPTH && l == 6) {
                u64 smode = w[i + 1];
                if (smode == 0 || smode == 2 || smode == 4) {
                    is_write_sdepth = 1;
                    if (sync_depth_run_count >= 64) {
                        sync_depth_run_bytes = 0;
                        sync_depth_run_count = 0;
                    }
                    u64 sw = w[i + 4], sh = w[i + 5];
                    u64 sbpp = (smode == 4) ? 1 : 4;
                    u64 sbpr = ((sw * sbpp) + 255ull) & ~255ull;
                    u64 sb = (sbpr * sh + 255ull) & ~255ull;
                    sync_depth_run_bytes += sb;
                    sync_depth_run_count++;
                    if (sync_depth_run_bytes > sync_depth_max_bytes) sync_depth_max_bytes = sync_depth_run_bytes;
                }
            }
            if (!is_write_sdepth) {
                sync_depth_run_bytes = 0;
                sync_depth_run_count = 0;
            }
            i += l;
        }
        static u64 *clamped_pool = NULL, clamped_pool_cap = 0;
        static u64 *rect_offs_pool = NULL, rect_offs_pool_cap = 0;
        id<MTLBuffer> scratch = nil;
        int scratch_slot = -1, rect_slot = -1, depth_slot = -1;
        u64 *clamped_at = NULL, scratch_used = 16, indirect_seen = 0;
        u64 done_serial = (indirect_clamped || tlab_bytes || rect_scratch_bytes || sync_depth_max_bytes) ? event.signaledValue : 0;
        id<MTLBuffer> rect_scratch = rect_scratch_bytes > 0
            ? acquire_private_scratch(rect_ring_buf, rect_ring_serial, PRIV_RING_SLOTS, rect_scratch_bytes, done_serial, &rect_slot)
            : nil;
        id<MTLBuffer> depth_scratch = sync_depth_max_bytes > 0
            ? acquire_private_scratch(depth_ring_buf, depth_ring_serial, PRIV_RING_SLOTS, sync_depth_max_bytes, done_serial, &depth_slot)
            : nil;
        u64 *rect_offs = NULL;
        if (rect_expands) {
            if (rect_expands > rect_offs_pool_cap) {
                u64 new_cap = rect_expands < 64 ? 64 : rect_expands * 2;
                u64 *nb = realloc(rect_offs_pool, (size_t)new_cap * sizeof(u64));
                if (nb) { rect_offs_pool = nb; rect_offs_pool_cap = new_cap; }
            }
            if (rect_offs_pool && rect_expands <= rect_offs_pool_cap) {
                memset(rect_offs_pool, 0, (size_t)rect_expands * sizeof(u64));
                rect_offs = rect_offs_pool;
            }
        }
        u64 rect_scratch_used = 0, rect_seen = 0, rect_prepped = 0;
        if (indirect_clamped) {
            u64 best_len = ~0ull;
            for (int i = 0; i < SHARED_RING_SLOTS; i++) {
                if (scratch_buf[i] && scratch_serial[i] <= done_serial
                    && scratch_buf[i].length >= scratch_bytes && scratch_buf[i].length < best_len) {
                    scratch = scratch_buf[i];
                    scratch_slot = i;
                    best_len = scratch_buf[i].length;
                }
            }
            if (!scratch) {
                u64 want = (scratch_bytes + 65535) & ~65535ull;
                scratch = [device newBufferWithLength:want options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
                if (scratch) {
                    for (int i = 0; i < SHARED_RING_SLOTS; i++) {
                        if (!scratch_buf[i] || scratch_serial[i] <= done_serial) {
                            scratch_buf[i] = scratch;
                            scratch_slot = i;
                            break;
                        }
                    }
                }
            }
            if (scratch) memset(scratch.contents, 0, 16);
            if (indirect > clamped_pool_cap) {
                u64 new_cap = indirect < 256 ? 256 : indirect * 2;
                u64 *nb = realloc(clamped_pool, (size_t)new_cap * sizeof(u64));
                if (nb) { clamped_pool = nb; clamped_pool_cap = new_cap; }
            }
            if (clamped_pool && indirect <= clamped_pool_cap) {
                memset(clamped_pool, 0, (size_t)indirect * sizeof(u64));
                clamped_at = clamped_pool;
            }
        }
        id<MTLBuffer> tlab = nil;
        uint8_t *tlab_ptr = NULL;
        u64 tlab_cap = 0, tlab_used = 0;
        int tlab_slot = -1;
        if (tlab_bytes) {
            u64 best_len = ~0ull;
            for (int i = 0; i < SHARED_RING_SLOTS; i++) {
                if (tlab_buf[i] && tlab_serial[i] <= done_serial
                    && tlab_buf[i].length >= tlab_bytes && tlab_buf[i].length < best_len) {
                    tlab = tlab_buf[i];
                    tlab_slot = i;
                    best_len = tlab_buf[i].length;
                }
            }
            if (!tlab) {
                u64 want = (tlab_bytes + 65535ull) & ~65535ull;
                if (want < (256ull << 10)) want = 256ull << 10;
                tlab = [device newBufferWithLength:want options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
                if (tlab) {
                    for (int i = 0; i < SHARED_RING_SLOTS; i++) {
                        if (!tlab_buf[i] || tlab_serial[i] <= done_serial) {
                            tlab_buf[i] = tlab;
                            tlab_slot = i;
                            break;
                        }
                    }
                }
            }
            if (tlab) {
                tlab_ptr = (uint8_t *)tlab.contents;
                tlab_cap = tlab.length;
            }
        }
        while (ok && at < a->words) {
            u64 header = w[at];
            u64 kind = header & 0xffff, len = (header >> 16) & 0xffff;
            if (len == 0 || at + len > a->words) { ok = 0; break; }
            const u64 *o = w + at + 1;
            switch (kind) {
            case K_INDIRECT: {
                if (len != 17) { ok = 0; break; }
                u64 k = indirect_seen++, records = o[4];
                if (!records) { rect_expanded_next = 0; break; }
                u64 off = ~0ull;
                if (o[0] == 2) {
                    COMPUTE
                    if (direct_ind_c > 0 && o[5] == 0 && records == 1 && o[1]) {
                        if (direct_ind_c == 2 && compute_wrote_since_enc && (ind_c_saw_barrier || (cur_cpipe && cur_cpipe != o[8]))) {
                            END_COMPUTE
                            COMPUTE
                        } else {
                            int imp_m = (compute_dirty && serial_compute == 2 && cur_cpipe && cur_cpipe != o[8]) ? 3 : 0;
                            int tot_m = pending_c_bar | imp_m;
                            if (tot_m) {
                                MTLBarrierScope bsc = 0;
                                if (tot_m & 1) bsc |= MTLBarrierScopeBuffers;
                                if (tot_m & 2) bsc |= MTLBarrierScopeTextures;
                                if (tot_m != 3) st_bc_narrow++;
                                C_BAR(bsc);
                                if (pending_c_bar) { st_bc++; if (imp_m) st_bc_skip++; }
                                else st_bc_imp++;
                                pending_c_bar = 0;
                                compute_dirty &= ~tot_m;
                            }
                        }
                        if (st_on >= 3 && compute && cur_cpipe && cur_cpipe != o[8]) { END_COMPUTE COMPUTE }
                        st_icu1++;
                        if (cur_cpipe != o[8]) { C_PIPE(OBJ(o[8])); cur_cpipe = o[8]; }
                        if (o[9] && cur_ch0 != o[9]) { C_BUF(OBJ(o[9]), 0, 0); cur_ch0 = o[9]; }
                        if (o[10] && cur_ch1 != o[10]) { C_BUF(OBJ(o[10]), 0, 1); cur_ch1 = o[10]; }
                        if (tlab_ptr && o[12] && tlab_used + o[12] <= tlab_cap) {
                            u64 toff = tlab_used;
                            memcpy(tlab_ptr + toff, (const void *)(uintptr_t)o[11], o[12]);
                            tlab_used += (o[12] + 15) & ~15ull;
                            if (!cur_ctlab) { C_BUF(tlab, toff, 2); cur_ctlab = 1; }
                            else C_BOFF(toff, 2);
                        } else {
                            C_BYTES((const void *)(uintptr_t)o[11], o[12], 2);
                            cur_ctlab = 0;
                        }
                        C_DISP_IND(OBJ(o[1]), o[2], MTLSizeMake(o[13], o[14], o[15]));
                        GPROF_TAG(1);
                        GPROF_CPIPE(o[8]);
                        st_icc += 1;
                        int iwmask = cpipe_mask_get(o[8]) & 3;
                        compute_dirty |= iwmask;
                        if (iwmask) compute_wrote_since_enc = 1;
                        break;
                    }
                    if (clamped_at && clamped_at[k]) {
                        off = clamped_at[k];
                    } else if (scratch && clamped_at) {
                        // Batch all kind-2 K_INDIRECTs across barrier-free compute dispatches,
                        // texture-only barriers (K_BARRIER_NO_IND), and texture-only UAV clears,
                        // cutting redundant clamp + MTLFence compute encoder splits.
                        u64 n_jobs = 0;
                        for (u64 si = at, sk = k; si < a->words;) {
                            u64 sh = w[si], sl = (sh >> 16) & 0xffff, skind = sh & 0xffff;
                            if (sl == 0) break;
                            if (skind == K_INDIRECT && sl == 17 && w[si + 1] == 2) {
                                if (!clamped_at[sk] && w[si + 5] && w[si + 2]) n_jobs++;
                                sk++;
                            } else if ((skind == K_DISPATCH && sl == 12)
                                       || (skind == K_BARRIER && (sh & K_BARRIER_NO_IND) != 0)
                                       || (skind == K_CLEAR_UAV && sl == 8 && w[si + 1] >= 1)) {
                                // Cannot modify indirect argument buffers: safe to look past.
                            } else {
                                break;
                            }
                            si += sl;
                        }
                        if (n_jobs > 0) {
                            u64 jobs_off = scratch_used;
                            scratch_used += n_jobs * sizeof(struct clamp_job);
                            struct clamp_job *jobs = (struct clamp_job *)((uint8_t *)scratch.contents + jobs_off);
                            u64 ji = 0;
                            for (u64 si = at, sk = k; si < a->words && ji < n_jobs;) {
                                u64 sh = w[si], sl = (sh >> 16) & 0xffff, skind = sh & 0xffff;
                                if (sl == 0) break;
                                if (skind == K_INDIRECT && sl == 17 && w[si + 1] == 2) {
                                    const u64 *co = w + si + 1;
                                    if (!clamped_at[sk] && co[4] && co[1]) {
                                        u64 out_off = scratch_used;
                                        scratch_used += (co[4] * 20 + 15) & ~15ull;
                                        __unsafe_unretained id<MTLBuffer> inb = OBJ(co[1]);
                                        __unsafe_unretained id<MTLBuffer> cntb = co[5] ? OBJ(co[5]) : nil;
                                        jobs[ji++] = (struct clamp_job){
                                            .in_gpu = inb.gpuAddress + co[2],
                                            .count_gpu = cntb ? (cntb.gpuAddress + co[6]) : 0,
                                            .out_off = (uint32_t)out_off,
                                            .kind = 2,
                                            .stride = (uint32_t)co[3],
                                            .records = (uint32_t)co[4],
                                            .counted = co[5] != 0,
                                            .widest = (uint32_t)co[7],
                                            .vertices = 0,
                                            ._pad = 0,
                                        };
                                        clamped_at[sk] = out_off;
                                    }
                                    sk++;
                                } else if ((skind == K_DISPATCH && sl == 12)
                                           || (skind == K_BARRIER && (sh & K_BARRIER_NO_IND) != 0)
                                           || (skind == K_CLEAR_UAV && sl == 8 && w[si + 1] >= 1)) {
                                    // Cannot modify indirect argument buffers: keep scanning.
                                } else {
                                    break;
                                }
                                si += sl;
                            }
                            FLUSH_C_BAR(compute_dirty & 1);
                            dispatch_clamp_batch(compute, scratch, jobs_off, ji);
                            GPROF_TAG(2);
                            st_icb++;
                            // End and restart the compute encoder so the indirect command
                            // processor waits on the MTLFence before reading clamped args
                            // from `scratch` (`MTLBarrierScopeBuffers` only orders shader
                            // buffer reads, not indirect dispatch fetches).
                            END_COMPUTE
                            COMPUTE
                        }
                        off = clamped_at[k] ? clamped_at[k] : ~0ull;
                    }
                    if (off == ~0ull) break;
                    if (st_on >= 3 && compute && cur_cpipe && cur_cpipe != o[8]) { END_COMPUTE COMPUTE }
                    {
                        int imp_m = (compute_dirty && serial_compute == 2 && cur_cpipe && cur_cpipe != o[8]) ? 3 : 0;
                        int tot_m = pending_c_bar | imp_m;
                        if (tot_m) {
                            MTLBarrierScope bsc = 0;
                            if (tot_m & 1) bsc |= MTLBarrierScopeBuffers;
                            if (tot_m & 2) bsc |= MTLBarrierScopeTextures;
                            if (tot_m != 3) st_bc_narrow++;
                            C_BAR(bsc);
                            if (pending_c_bar) { st_bc++; if (imp_m) st_bc_skip++; }
                            else st_bc_imp++;
                            pending_c_bar = 0;
                            compute_dirty &= ~tot_m;
                        }
                    }
                    if (o[5] == 0 && records == 1) st_icu1++;
                    if (cur_cpipe != o[8]) { C_PIPE(OBJ(o[8])); cur_cpipe = o[8]; }
                    if (o[9] && cur_ch0 != o[9]) { C_BUF(OBJ(o[9]), 0, 0); cur_ch0 = o[9]; }
                    if (o[10] && cur_ch1 != o[10]) { C_BUF(OBJ(o[10]), 0, 1); cur_ch1 = o[10]; }
                    if (tlab_ptr && o[12] && tlab_used + o[12] <= tlab_cap) {
                        u64 toff = tlab_used;
                        memcpy(tlab_ptr + toff, (const void *)(uintptr_t)o[11], o[12]);
                        tlab_used += (o[12] + 15) & ~15ull;
                        if (!cur_ctlab) { C_BUF(tlab, toff, 2); cur_ctlab = 1; }
                        else C_BOFF(toff, 2);
                    } else {
                        C_BYTES((const void *)(uintptr_t)o[11], o[12], 2);
                        cur_ctlab = 0;
                    }
                    for (u64 r = 0; r < records; r++)
                        C_DISP_IND(scratch, off + 20 * r, MTLSizeMake(o[13], o[14], o[15]));
                    GPROF_TAG(1);
                    GPROF_CPIPE(o[8]);
                    st_icc += records;
                    {
                        int iwmask = cpipe_mask_get(o[8]) & 3;
                        compute_dirty |= iwmask;
                        if (iwmask) compute_wrote_since_enc = 1;
                    }
                    break;
                }
                if (!render) { ok = 0; break; }
                off = clamped_at ? clamped_at[k] : 0;
                if (!off || off == ~0ull) { rect_expanded_next = 0; break; }
                render_dirty = 1;
                if (records) NOTE_FG_DRAW();
                st_irc += records;
                if (o[0] == 4 || o[0] == 5) {
                    uint32_t vertices = (uint32_t)o[8], prims = (uint32_t)o[9];
                    if (!vertices || !prims) break;
                    struct draw_info info = {
                        .index_type = (uint16_t)(o[0] == 5 ? o[11] : 0), .topology = 3,
                        .primitives_per_mesh_group = (uint16_t)prims, .object_group_vertices = (uint16_t)vertices,
                        .mesh_group_primitives = (uint16_t)prims, .geometry_instances = (uint16_t)(o[10] ? o[10] : 1),
                        .index_buffer = o[0] == 5 ? o[12] : 0,
                    };
                    [render setObjectBytes:&info length:sizeof(info) atIndex:5];
                    [render setMeshBytes:&info length:sizeof(info) atIndex:5];
                    for (u64 r = 0; r < records; r++) {
                        u64 rec = off + 32 * r;
                        R_OBUF(scratch, rec, 4);
                        R_MESH_IND(scratch, rec + 20, MTLSizeMake(vertices, 1, 1), MTLSizeMake(prims, 1, 1));
                    }
                    break;
                }
                for (u64 r = 0; r < records; r++) {
                    u64 rec = off + 20 * r;
                    if (o[0] == 0 || (o[0] == 1 && rect_expanded_next))
                        R_DRAW_IND((MTLPrimitiveType)o[8], scratch, rec);
                    else if (o[0] == 1)
                        R_DRAWI_IND((MTLPrimitiveType)o[8], o[9] ? MTLIndexTypeUInt32 : MTLIndexTypeUInt16,
                                    OBJ(o[10]), o[11], scratch, rec);
                    else
                        R_MESH_IND(scratch, rec, MTLSizeMake(1, 1, 1), MTLSizeMake(o[8], o[9], o[10]));
                }
                rect_expanded_next = 0;
                break;
            }
            case K_DISPATCH:
                if (len != 12) { ok = 0; break; }
                if (st_on >= 3 && compute && cur_cpipe && cur_cpipe != o[0]) { END_COMPUTE }
                COMPUTE
                {
                    int imp_eff = 0;
                    if (compute_dirty && (serial_compute == 2 || serial_compute == 3) && cur_cpipe && cur_cpipe != o[0]) {
                        if (serial_compute == 3 && (header & K_DISPATCH_NO_IMP_BARRIER)) {
                            st_bc_skip++;
                        } else {
                            int tmask = (serial_compute == 3) ? ((cpipe_mask_get(o[0]) >> 2) & 3) : 3;
                            imp_eff = compute_dirty & tmask;
                            if (imp_eff == 0) st_bc_skip++;
                        }
                    }
                    int tot_bar = pending_c_bar | imp_eff;
                    if (tot_bar) {
                        MTLBarrierScope iscope = 0;
                        if (tot_bar & 1) iscope |= MTLBarrierScopeBuffers;
                        if (tot_bar & 2) iscope |= MTLBarrierScopeTextures;
                        if (tot_bar != 3) st_bc_narrow++;
                        C_BAR(iscope);
                        if (pending_c_bar) {
                            st_bc++;
                            if (imp_eff) st_bc_skip++;
                        } else {
                            st_bc_imp++;
                        }
                        pending_c_bar = 0;
                        compute_dirty &= ~tot_bar;
                    }
                }
                if (cur_cpipe != o[0]) { C_PIPE(OBJ(o[0])); cur_cpipe = o[0]; }
                if (o[1] && cur_ch0 != o[1]) { C_BUF(OBJ(o[1]), 0, 0); cur_ch0 = o[1]; }
                if (o[2] && cur_ch1 != o[2]) { C_BUF(OBJ(o[2]), 0, 1); cur_ch1 = o[2]; }
                if (tlab_ptr && o[4] && tlab_used + o[4] <= tlab_cap) {
                    u64 toff = tlab_used;
                    memcpy(tlab_ptr + toff, (const void *)(uintptr_t)o[3], o[4]);
                    tlab_used += (o[4] + 15) & ~15ull;
                    if (!cur_ctlab) { C_BUF(tlab, toff, 2); cur_ctlab = 1; }
                    else C_BOFF(toff, 2);
                } else {
                    C_BYTES((const void *)(uintptr_t)o[3], o[4], 2);
                    cur_ctlab = 0;
                }
                C_DISP(MTLSizeMake(o[5], o[6], o[7]), MTLSizeMake(o[8], o[9], o[10]));
                GPROF_TAG(1);
                GPROF_CPIPE(o[0]);
                st_disp++;
                if (header & K_DISPATCH_HAS_WRITE_MASK) {
                    int wmask = ((header & K_DISPATCH_WRITE_BUF) ? 1 : 0)
                              | ((header & K_DISPATCH_WRITE_TEX) ? 2 : 0);
                    compute_dirty |= wmask;
                    if (wmask) compute_wrote_since_enc = 1;
                } else {
                    compute_dirty = 3;
                    compute_wrote_since_enc = 1;
                }
                break;
            case K_BARRIER:
                // Inside a compute encoder or a render pass, a memory barrier;
                // skip redundant barriers with no intervening work (new encoders
                // already synchronized via `waitForFence:`), skip compute barriers
                // immediately before encoder-ending commands (`END_COMPUTE` updates
                // `fence`; `K_PASS` keeps `compute_dirty` for any hoisted clamp),
                // skip non-compute transitions inside compute encoders, and narrow
                // scope to only the dirty (Buffers/Textures) subset requested.
                if (compute && compute_dirty) {
                    u64 nk_after = peek_after_barriers(w, a->words, at + len);
                    if ((header & K_BARRIER_NO_COMPUTE) || kind_ends_compute_unconditionally(nk_after) || nk_after == K_PASS) {
                        st_bc_skip++;
                    } else {
                        int wanted = (header & K_BARRIER_SCOPE_TEX_ONLY) ? 2
                            : ((header & K_BARRIER_SCOPE_BUF_ONLY) ? 1 : 3);
                        int eff = compute_dirty & wanted;
                        if (eff == 0) {
                            st_bc_skip++;
                        } else {
                            // Defer emission until the next compute dispatch so
                            // adjacent K_BARRIERs or an explicit barrier + implicit
                            // dispatch barrier coalesce into a single GPU barrier.
                            if (pending_c_bar) st_bc_skip++;
                            pending_c_bar |= eff;
                            compute_dirty &= ~eff;
                        }
                    }
                }
                if (compute && (header & K_BARRIER_NO_IND) == 0) ind_c_saw_barrier = 1;
                if (render && render_dirty && (header & K_BARRIER_NO_RENDER) == 0) {
                    MTLBarrierScope rscope = MTLBarrierScopeBuffers | MTLBarrierScopeTextures;
                    if (header & K_BARRIER_SCOPE_TEX_ONLY) rscope = MTLBarrierScopeTextures;
                    else if (header & K_BARRIER_SCOPE_BUF_ONLY) rscope = MTLBarrierScopeBuffers;
                    if (skip_next_pass && (rscope & MTLBarrierScopeTextures) && !(header & K_BARRIER_NO_ATT_HAZARD)) {
                        rscope |= MTLBarrierScopeRenderTargets;
                    }
                    MTLRenderStages before_st = (header & K_BARRIER_RENDER_FRAG_ONLY)
                        ? MTLRenderStageFragment : ALL_RENDER;
                    R_BAR(rscope, ALL_RENDER, before_st);
                    st_br++;
                    render_dirty = 0;
                }
                if (rfence_count > 0 && (header & K_BARRIER_NO_RENDER) == 0) {
                    if (header & K_BARRIER_RENDER_FRAG_ONLY) render_frag_barrier_pending = 1;
                    else render_barrier_pending = 1;
                }
                END_BLIT
                break;
            case K_COPY: {
                if (len != 6) { ok = 0; break; }
                // Keep aligned non-overlapping buffer copies (up to 4 MiB for 16B-aligned
                // uint4, 1 MiB for 4B-aligned uint) inside an active compute encoder (or
                // open compute directly when followed by K_DISPATCH/K_CLEAR_UAV) to avoid
                // COMPUTE -> BLIT -> COMPUTE MTLFence pipeline drains. Batch up to 16
                // consecutive mutually-disjoint copies with full-batch RAW/WAW/WAR checks.
                if (o[4] > 0 && (o[0] != o[2] || o[1] + o[4] <= o[3] || o[3] + o[4] <= o[1])) {
                    int want_comp = (compute != nil);
                    if (!want_comp && !blit && !render) {
                        u64 nk_pre = peek_after_barriers(w, a->words, at + len);
                        if (nk_pre == K_DISPATCH || nk_pre == K_CLEAR_UAV) want_comp = 1;
                    }
                    if (want_comp) {
                        struct cbuf_item { u64 sb, so, db, doff, sz; int use_u4; };
                        struct cbuf_item batch[16];
                        u64 bn = 0, run_end = at;
                        while (run_end < a->words && bn < 16) {
                            u64 ch = w[run_end], ck = ch & 0xffff, clen = (ch >> 16) & 0xffff;
                            if (ck != K_COPY || clen != 6 || run_end + clen > a->words) break;
                            const u64 *co = w + run_end + 1;
                            if (co[4] == 0 || (co[0] == co[2] && co[1] + co[4] > co[3] && co[3] + co[4] > co[1])) break;
                            int use_u4 = (co[4] <= (4ull << 20)) && (((co[1] | co[3] | co[4]) & 15) == 0);
                            int use_u1 = !use_u4 && (co[4] <= (1ull << 20)) && (((co[1] | co[3] | co[4]) & 3) == 0);
                            if (!use_u4 && !use_u1) break;
                            if (!clear_uav_pipeline(use_u4 ? 13 : 11)) break;
                            int hazard = 0;
                            for (u64 pi = 0; pi < bn; pi++) {
                                int waw = (co[2] == batch[pi].db && batch[pi].doff + batch[pi].sz > co[3] && co[3] + co[4] > batch[pi].doff);
                                int raw = (co[0] == batch[pi].db && batch[pi].doff + batch[pi].sz > co[1] && co[1] + co[4] > batch[pi].doff);
                                int war = (co[2] == batch[pi].sb && batch[pi].so + batch[pi].sz > co[3] && co[3] + co[4] > batch[pi].so);
                                if (waw || raw || war) { hazard = 1; break; }
                            }
                            if (hazard) break;
                            batch[bn++] = (struct cbuf_item){ co[0], co[1], co[2], co[3], co[4], use_u4 };
                            run_end += clen;
                        }
                        if (bn > 0) {
                            COMPUTE
                            FLUSH_C_BAR(compute_dirty & 1);
                            int last_u4 = -1;
                            for (u64 bi = 0; bi < bn; bi++) {
                                if (batch[bi].use_u4 != last_u4) {
                                    C_PIPE(clear_uav_pipeline(batch[bi].use_u4 ? 13 : 11));
                                    last_u4 = batch[bi].use_u4;
                                }
                                uint32_t nw = (uint32_t)(batch[bi].use_u4 ? (batch[bi].sz >> 4) : (batch[bi].sz >> 2));
                                C_BUF(OBJ(batch[bi].sb), batch[bi].so, 0);
                                C_BUF(OBJ(batch[bi].db), batch[bi].doff, 1);
                                C_BYTES(&nw, sizeof(nw), 2);
                                C_DISP(MTLSizeMake((nw + 255) / 256, 1, 1), MTLSizeMake(256, 1, 1));
                            }
                            u64 nk_after = peek_after_barriers(w, a->words, run_end);
                            if (kind_ends_compute_unconditionally(nk_after) || nk_after == K_PASS) {
                                compute_dirty |= 1;
                            } else {
                                C_BAR(MTLBarrierScopeBuffers);
                                compute_dirty &= ~1;
                            }
                            RESET_COMPUTE_CACHE();
                            compute_wrote_since_enc = 1;
                            at = run_end - len;
                            break;
                        }
                    }
                }
                BLIT
                GPROF_TAG(2);
                [blit copyFromBuffer:OBJ(o[0]) sourceOffset:o[1] toBuffer:OBJ(o[2]) destinationOffset:o[3] size:o[4]];
                break;
            }
            case K_FILL: {
                if (len != 5) { ok = 0; break; }
                // Keep aligned buffer fills (up to 4 MiB uint4, 1 MiB uint) inside an active
                // compute encoder (or open compute directly before K_DISPATCH/K_CLEAR_UAV).
                if (o[2] > 0) {
                    int want_comp = (compute != nil);
                    if (!want_comp && !blit && !render) {
                        u64 nk_pre = peek_after_barriers(w, a->words, at + len);
                        if (nk_pre == K_DISPATCH || nk_pre == K_CLEAR_UAV) want_comp = 1;
                    }
                    if (want_comp) {
                        struct fbuf_item { u64 db, doff, sz; uint32_t val; int use_u4; };
                        struct fbuf_item batch[16];
                        u64 bn = 0, run_end = at;
                        while (run_end < a->words && bn < 16) {
                            u64 ch = w[run_end], ck = ch & 0xffff, clen = (ch >> 16) & 0xffff;
                            if (ck != K_FILL || clen != 5 || run_end + clen > a->words) break;
                            const u64 *fo = w + run_end + 1;
                            if (fo[2] == 0) break;
                            int use_u4 = (fo[2] <= (4ull << 20)) && (((fo[1] | fo[2]) & 15) == 0);
                            int use_u1 = !use_u4 && (fo[2] <= (1ull << 20)) && (((fo[1] | fo[2]) & 3) == 0);
                            if (!use_u4 && !use_u1) break;
                            if (!clear_uav_pipeline(use_u4 ? 14 : 12)) break;
                            int hazard = 0;
                            for (u64 pi = 0; pi < bn; pi++) {
                                if (fo[0] == batch[pi].db && batch[pi].doff + batch[pi].sz > fo[1] && fo[1] + fo[2] > batch[pi].doff) {
                                    hazard = 1; break;
                                }
                            }
                            if (hazard) break;
                            uint32_t b = (uint32_t)(fo[3] & 0xffu);
                            batch[bn++] = (struct fbuf_item){ fo[0], fo[1], fo[2], b | (b << 8) | (b << 16) | (b << 24), use_u4 };
                            run_end += clen;
                        }
                        if (bn > 0) {
                            COMPUTE
                            FLUSH_C_BAR(compute_dirty & 1);
                            int last_u4 = -1;
                            for (u64 bi = 0; bi < bn; bi++) {
                                if (batch[bi].use_u4 != last_u4) {
                                    C_PIPE(clear_uav_pipeline(batch[bi].use_u4 ? 14 : 12));
                                    last_u4 = batch[bi].use_u4;
                                }
                                uint32_t args[2] = { (uint32_t)(batch[bi].use_u4 ? (batch[bi].sz >> 4) : (batch[bi].sz >> 2)), batch[bi].val };
                                C_BUF(OBJ(batch[bi].db), batch[bi].doff, 0);
                                C_BYTES(args, sizeof(args), 1);
                                C_DISP(MTLSizeMake((args[0] + 255) / 256, 1, 1), MTLSizeMake(256, 1, 1));
                            }
                            u64 nk_after = peek_after_barriers(w, a->words, run_end);
                            if (kind_ends_compute_unconditionally(nk_after) || nk_after == K_PASS) {
                                compute_dirty |= 1;
                            } else {
                                C_BAR(MTLBarrierScopeBuffers);
                                compute_dirty &= ~1;
                            }
                            RESET_COMPUTE_CACHE();
                            compute_wrote_since_enc = 1;
                            at = run_end - len;
                            break;
                        }
                    }
                }
                BLIT
                GPROF_TAG(2);
                [blit fillBuffer:OBJ(o[0]) range:NSMakeRange(o[1], o[2]) value:(uint8_t)o[3]];
                break;
            }
            case K_PASS: {
                if (len != 53) { ok = 0; break; }
                if (skip_next_pass && render) {
                    skip_next_pass = 0;
                    st_rmerge++;
                    break;
                }
                END_BLIT
                END_RENDER
                // Hoist indirect-draw clamping across all consecutive barrier-free render
                // passes (no intervening K_BARRIER / compute / blit), avoiding redundant
                // RENDER -> COMPUTE(clamp) -> RENDER pipeline drains between back-to-back
                // render passes and keeping TBDR vertex/fragment overlap intact.
                if (has_ind_render && clamped_at && scratch) {
                    u64 n_jobs = 0;
                    struct draw_range range = { .low = UINT64_MAX };
                    int pack = pack_draws;
                    for (u64 i = at + len, k = indirect_seen; i < a->words;) {
                        u64 h = w[i], l = (h >> 16) & 0xffff, sk = h & 0xffff;
                        if (l == 0 || l > a->words - i) break;
                        if (sk == K_INDIRECT && l == 17) {
                            if (w[i + 1] == 2) break;
                            if (!clamped_at[k] && w[i + 5] && w[i + 2]) {
                                n_jobs++;
                                if (pack) pack = note_draw(&range, w + i + 1);
                            }
                            k++;
                        } else if (sk == K_PASS || sk == K_END_PASS || sk == K_RENDER_PIPELINE
                                   || sk == K_RASTER || sk == K_VIEWPORTS || sk == K_SCISSORS
                                   || sk == K_BLEND_COLOR || sk == K_STENCIL_REF || sk == K_ARGS
                                   || sk == K_DRAW || sk == K_DRAW_INDEXED || sk == K_VERTEX_BUFFERS
                                   || sk == K_DRAW_GEOMETRY || sk == K_DRAW_MESH
                                   || sk == K_EXPAND_RECTS_INDIRECT
                                   || (sk == K_BARRIER && (h & K_BARRIER_NO_IND) != 0)) {
                            // Barrier-free render pass or texture-only barrier: safe to hoist clamps across.
                        } else {
                            break;
                        }
                        i += l;
                    }
                    if (n_jobs > 0) {
                        u64 jobs_off = scratch_used;
                        u64 bytes = pack ? draw_stream_bytes(jobs_off, scratch.length, n_jobs) : 0;
                        id<MTLComputePipelineState> draws = bytes ? clamp_draws_pipeline() : nil;
                        // A fitting short table may still need the original 48 + 32
                        // bytes per job if the optional pipeline is unavailable.
                        const u64 full = sizeof(struct clamp_job) + 32;
                        if (pack && !draws && (jobs_off > scratch.length || jobs_off > UINT32_MAX ||
                            n_jobs > (scratch.length - jobs_off) / full || n_jobs > (UINT32_MAX - jobs_off) / full)) {
                            ok = 0;
                            break;
                        }
                        scratch_used += draws ? bytes : n_jobs * sizeof(struct clamp_job);
                        void *table = (uint8_t *)scratch.contents + jobs_off;
                        struct clamp_job *jobs = table;
                        uint32_t *codes = NULL;
                        if (draws) {
                            struct draw_stream *s = table;
                            *s = (struct draw_stream){ range.low, (uint32_t)scratch_used, 32 };
                            codes = (uint32_t *)(s + 1);
                        }
                        u64 ji = 0;
                        for (u64 i = at + len, k = indirect_seen; i < a->words && ji < n_jobs;) {
                            u64 h = w[i], l = (h >> 16) & 0xffff, sk = h & 0xffff;
                            if (l == 0 || l > a->words - i) break;
                            if (sk == K_INDIRECT && l == 17) {
                                if (w[i + 1] == 2) break;
                                const u64 *c = w + i + 1;
                                if (!clamped_at[k] && c[4] && c[1]) {
                                    u64 out_off = scratch_used;
                                    if (codes) {
                                        codes[ji++] = draw_code(&range, c);
                                        scratch_used += 32;
                                    } else {
                                        u64 rec_bytes = c[0] >= 4 ? 32 : 20;
                                        scratch_used += (c[4] * rec_bytes + 15) & ~15ull;
                                        __unsafe_unretained id<MTLBuffer> inb = OBJ(c[1]);
                                        __unsafe_unretained id<MTLBuffer> cntb = c[5] ? OBJ(c[5]) : nil;
                                        jobs[ji++] = (struct clamp_job){
                                            .in_gpu = inb.gpuAddress + c[2],
                                            .count_gpu = cntb ? (cntb.gpuAddress + c[6]) : 0,
                                            .out_off = (uint32_t)out_off,
                                            .kind = (uint32_t)c[0],
                                            .stride = (uint32_t)c[3],
                                            .records = (uint32_t)c[4],
                                            .counted = c[5] != 0,
                                            .widest = (uint32_t)c[7],
                                            .vertices = (uint32_t)(c[0] >= 4 ? c[8] : 0),
                                            ._pad = 0,
                                        };
                                    }
                                    clamped_at[k] = out_off;
                                }
                                k++;
                            } else if (sk == K_PASS || sk == K_END_PASS || sk == K_RENDER_PIPELINE
                                       || sk == K_RASTER || sk == K_VIEWPORTS || sk == K_SCISSORS
                                       || sk == K_BLEND_COLOR || sk == K_STENCIL_REF || sk == K_ARGS
                                       || sk == K_DRAW || sk == K_DRAW_INDEXED || sk == K_VERTEX_BUFFERS
                                       || sk == K_DRAW_GEOMETRY || sk == K_DRAW_MESH
                                       || sk == K_EXPAND_RECTS_INDIRECT
                                       || (sk == K_BARRIER && (h & K_BARRIER_NO_IND) != 0)) {
                                // Keep scanning the same render-pass region.
                            } else {
                                break;
                            }
                            i += l;
                        }
                        COMPUTE
                        FLUSH_C_BAR(compute_dirty & 1);
                        if (draws) {
                            [compute setComputePipelineState:draws];
                            [compute setBuffer:scratch offset:jobs_off atIndex:0];
                            [compute setBuffer:scratch offset:0 atIndex:1];
                            [compute setBuffer:scratch offset:0 atIndex:2];
                            [compute dispatchThreads:MTLSizeMake(ji, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                        } else {
                            dispatch_clamp_batch(compute, scratch, jobs_off, ji);
                        }
                        GPROF_TAG(2);
                        st_irb++;
                        RESET_COMPUTE_CACHE();
                    }
                    // GPU-side indirect RECTANGLE_LIST vertex expansion right after clamping.
                    if (rect_scratch && rect_offs) {
                        u64 n_rects_pass = 0;
                        for (u64 i = at + len; i < a->words;) {
                            u64 h = w[i], l = (h >> 16) & 0xffff;
                            if (l == 0 || (h & 0xffff) == K_END_PASS || (h & 0xffff) == K_PASS) break;
                            if ((h & 0xffff) == K_EXPAND_RECTS_INDIRECT && l >= 9) n_rects_pass++;
                            i += l;
                        }
                        if (n_rects_pass > 0) {
                            id<MTLComputePipelineState> ep = expand_rects_pipeline(0);
                            id<MTLComputePipelineState> rp = expand_rects_pipeline(1);
                            COMPUTE
                            [compute memoryBarrierWithScope:MTLBarrierScopeBuffers];
                            for (u64 i = at + len, k = indirect_seen; i < a->words;) {
                                u64 h = w[i], l = (h >> 16) & 0xffff;
                                if (l == 0 || (h & 0xffff) == K_END_PASS || (h & 0xffff) == K_PASS) break;
                                if ((h & 0xffff) == K_EXPAND_RECTS_INDIRECT && l >= 9) {
                                    // Find the immediately following K_INDIRECT's clamped slot `k` and rewrite once.
                                    u64 group_start = i, group_end = i;
                                    u64 min_max_rects = ~0ull;
                                    uint32_t group_indexed = 0;
                                    while (group_end < a->words) {
                                        u64 gh = w[group_end], gl = (gh >> 16) & 0xffff;
                                        if (gl == 0 || (gh & 0xffff) != K_EXPAND_RECTS_INDIRECT || gl < 9) break;
                                        if (w[group_end + 5] < min_max_rects) min_max_rects = w[group_end + 5];
                                        if ((w[group_end + 1] >> 33) & 1u) group_indexed = 1;
                                        group_end += gl;
                                    }
                                    u64 args_off = (k < indirect) ? clamped_at[k] : 0;
                                    for (u64 gi = group_start; gi < group_end;) {
                                        u64 gl = (w[gi] >> 16) & 0xffff;
                                        const u64 *ro = w + gi + 1;
                                        u64 stride = ro[3] & 0xffffffffu, src_verts = ro[3] >> 32;
                                        u64 max_rects = ro[4], elen = ro[5];
                                        uint32_t is_idx = (uint32_t)((ro[0] >> 33) & 1u);
                                        uint32_t wide_idx = (uint32_t)((ro[0] >> 32) & 1u);
                                        if (elen > 16) elen = 16;
                                        u64 out_b = (max_rects * 6ull * stride + 15) & ~15ull;
                                        u64 out_off = rect_scratch_used;
                                        rect_scratch_used += out_b;
                                        if (rect_prepped < rect_expands) rect_offs[rect_prepped++] = out_off;
                                        if (ep && args_off && ro[1] && (!is_idx || ro[6]) && max_rects > 0 && stride > 0) {
                                            struct rect_expand_params prm = {0};
                                            prm.stride = (uint32_t)stride;
                                            prm.max_rects = (uint32_t)max_rects;
                                            prm.elems_len = (uint32_t)elen;
                                            prm.indexed = is_idx ? (wide_idx ? 2u : 1u) : 0u;
                                            prm.src_verts = (uint32_t)src_verts;
                                            for (u64 ei = 0; ei < elen; ei++) {
                                                u64 ew = ro[8 + ei];
                                                prm.elem_off[ei] = (uint32_t)(ew & 0xffffffffu);
                                                prm.elem_kind[ei] = (uint32_t)((ew >> 32) & 0xffu);
                                                prm.elem_n[ei] = (uint32_t)((ew >> 40) & 0xffu);
                                            }
                                            [compute setComputePipelineState:ep];
                                            [compute setBuffer:scratch offset:args_off atIndex:0];
                                            [compute setBuffer:OBJ(ro[1]) offset:ro[2] atIndex:1];
                                            [compute setBuffer:rect_scratch offset:out_off atIndex:2];
                                            [compute setBytes:&prm length:sizeof(prm) atIndex:3];
                                            [compute setBuffer:(is_idx ? OBJ(ro[6]) : scratch) offset:(is_idx ? ro[7] : 0) atIndex:4];
                                            [compute dispatchThreadgroups:MTLSizeMake((max_rects + 63) / 64, 1, 1)
                                                    threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                                        }
                                        gi += gl;
                                    }
                                    if (rp && args_off && min_max_rects != ~0ull) {
                                        struct rect_rewrite_params rw = { (uint32_t)min_max_rects, group_indexed };
                                        [compute memoryBarrierWithScope:MTLBarrierScopeBuffers];
                                        [compute setComputePipelineState:rp];
                                        [compute setBuffer:scratch offset:args_off atIndex:0];
                                        [compute setBytes:&rw length:sizeof(rw) atIndex:1];
                                        [compute dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                                                threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
                                        [compute memoryBarrierWithScope:MTLBarrierScopeBuffers];
                                    }
                                    RESET_COMPUTE_CACHE();
                                    i = group_end;
                                    continue;
                                }
                                if ((h & 0xffff) == K_INDIRECT && l == 17) k++;
                                i += l;
                            }
                        }
                    }
                }
                END_COMPUTE
                MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
                static const MTLLoadAction loads[3] = {MTLLoadActionLoad, MTLLoadActionClear, MTLLoadActionDontCare};
                static const MTLStoreAction stores[2] = {MTLStoreActionStore, MTLStoreActionDontCare};
                for (int i = 0; i < 8; i++) {
                    const u64 *c = o + 5 * i;
                    if (!c[0]) continue;
                    __unsafe_unretained MTLRenderPassColorAttachmentDescriptor *d = pass.colorAttachments[i];
                    __unsafe_unretained id<MTLTexture> ct = OBJ(c[0]);
                    d.texture = ct;
                    d.level = c[1] & 0xffff;
                    // A 3D texture's slices are its depth planes.
                    if (ct.textureType == MTLTextureType3D) d.depthPlane = c[1] >> 16 & 0xffff;
                    else d.slice = c[1] >> 16 & 0xffff;
                    d.loadAction = loads[(c[2] & 0xff) % 3];
                    d.storeAction = stores[(c[2] >> 8 & 0xff) % 2];
                    d.clearColor = make_clear_color(ct.pixelFormat, c[3], c[4]);
                }
                const u64 *dp = o + 40, *st = o + 44;
                if (dp[0]) {
                    __unsafe_unretained MTLRenderPassDepthAttachmentDescriptor *da = pass.depthAttachment;
                    da.texture = OBJ(dp[0]);
                    da.level = dp[1] & 0xffff;
                    da.slice = dp[1] >> 16 & 0xffff;
                    da.loadAction = loads[(dp[2] & 0xff) % 3];
                    da.storeAction = stores[(dp[2] >> 8 & 0xff) % 2];
                    da.clearDepth = as_float(dp[3]);
                }
                if (st[0]) {
                    __unsafe_unretained MTLRenderPassStencilAttachmentDescriptor *sa = pass.stencilAttachment;
                    sa.texture = OBJ(st[0]);
                    sa.level = st[1] & 0xffff;
                    sa.slice = st[1] >> 16 & 0xffff;
                    sa.loadAction = loads[(st[2] & 0xff) % 3];
                    sa.storeAction = stores[(st[2] >> 8 & 0xff) % 2];
                    sa.clearStencil = (uint32_t)st[3];
                }
                // A pass with no attachment (rasterizing for its side effects)
                // needs its size and sample count given.
                pass.renderTargetWidth = o[48];
                pass.renderTargetHeight = o[49];
                pass.defaultRasterSampleCount = o[50] ? o[50] : 1;
                if (o[51] > 1) pass.renderTargetArrayLength = o[51];
                int has_color_att = 0;
                for (int ci = 0; ci < 8; ci++) {
                    if (o[5 * ci]) { has_color_att = 1; break; }
                }
                if (gprof_sb && gprof_nsamp + 4 <= GPROF_MAX_SAMPLES && gprof_rc < GPROF_MAX_RECS) {
                    pass.sampleBufferAttachments[0].sampleBuffer = gprof_sb;
                    pass.sampleBufferAttachments[0].startOfVertexSampleIndex = (NSUInteger)gprof_nsamp;
                    pass.sampleBufferAttachments[0].endOfVertexSampleIndex = (NSUInteger)(gprof_nsamp + 1);
                    pass.sampleBufferAttachments[0].startOfFragmentSampleIndex = (NSUInteger)(gprof_nsamp + 2);
                    pass.sampleBufferAttachments[0].endOfFragmentSampleIndex = (NSUInteger)(gprof_nsamp + 3);
                    gprof_cur = (int)gprof_rc;
                    gprof_recs[gprof_rc++] = (struct gprof_rec){
                        .kind = 1, .flags = (uint16_t)(has_color_att ? 0 : 1),
                        .s0 = (uint16_t)gprof_nsamp, .s1 = (uint16_t)(gprof_nsamp + 1),
                        .s2 = (uint16_t)(gprof_nsamp + 2), .s3 = (uint16_t)(gprof_nsamp + 3),
                        .rw = (uint16_t)o[48], .rh = (uint16_t)o[49], .cpipe = 0,
                    };
                    gprof_nsamp += 4;
                } else {
                    gprof_cur = -1;
                }
                render = [commands renderCommandEncoderWithDescriptor:pass];
                if (!render) { ok = 0; break; }
                refresh_render_imps(render);
                st_renc++;
                cb_encoded = 1;
                RESET_RENDER_CACHE();
                [render waitForFence:fence beforeStages:ALL_RENDER];
                {
                    struct rgroup_att pass_atts[10];
                    int pass_att_n = 0;
                    int layered = o[51] > 1;
                    for (int ci = 0; ci < 8; ci++) {
                        const u64 *c = o + 5 * ci;
                        if (c[0]) pass_atts[pass_att_n++] = canonical_att_key(OBJ(c[0]), c[1] & 0xffff, (c[1] >> 16) & 0xffff, layered);
                    }
                    if (dp[0]) pass_atts[pass_att_n++] = canonical_att_key(OBJ(dp[0]), dp[1] & 0xffff, (dp[1] >> 16) & 0xffff, layered);
                    if (st[0] && st[0] != dp[0]) pass_atts[pass_att_n++] = canonical_att_key(OBJ(st[0]), st[1] & 0xffff, (st[1] >> 16) & 0xffff, layered);
                    if (rfence_count > 0) {
                        int can_par = parallel_render && !render_barrier_pending && !render_frag_barrier_pending
                            && pass_att_n > 0 && rgroup_att_n > 0 && rfence_count < RFENCE_POOL
                            && (rgroup_att_n + pass_att_n <= RGROUP_ATT_CAP);
                        for (int a_i = 0; can_par && a_i < pass_att_n; a_i++) {
                            for (int g_i = 0; g_i < rgroup_att_n; g_i++) {
                                if (rgroup_att_overlaps(&pass_atts[a_i], &rgroup_atts[g_i])) {
                                    can_par = 0;
                                    break;
                                }
                            }
                        }
                        if (can_par) {
                            st_rpar++;
                        } else {
                            if (render_barrier_pending || !tbdr_pipeline) {
                                wait_rfences_render(render, ALL_RENDER);
                            } else {
                                wait_rfences_render(render, MTLRenderStageFragment);
                                st_rpipe++;
                            }
                            clear_rfences();
                        }
                    }
                    if (rgroup_att_n + pass_att_n <= RGROUP_ATT_CAP) {
                        for (int a_i = 0; a_i < pass_att_n; a_i++) rgroup_atts[rgroup_att_n++] = pass_atts[a_i];
                    } else {
                        rgroup_att_n = RGROUP_ATT_CAP;
                    }
                }
                pass_w = o[48];
                pass_h = o[49];
                if (__builtin_expect(fg_fallback_enabled && !fg_temporal_seen && pass_w >= 1280 && pass_h >= 720 && o[51] <= 1, 0))
                    fg_pass = pass;
                memcpy(cur_pass_o, o, sizeof(cur_pass_o));
                has_cur_pass = 1;
                cur_pass_wrote_depth = (dp[0] != 0 && (dp[2] & 0xff) % 3 == 1);
                cur_dstate_writes_depth = 0;
                break;
            }
            case K_END_PASS:
                if (merge_passes && render && has_cur_pass && at + len < a->words) {
                    // Peek past intervening K_BARRIER words that cannot expose dirty
                    // compressed depth tiles to bindless sampling: color-only or
                    // read-only-depth passes can merge across segment-join barriers,
                    // while depth-writing passes only merge across barriers tagged
                    // `NO_RENDER`, `BUF_ONLY`, or `NO_ATT_HAZARD`.
                    int depth_written_in_pass = (cur_pass_o[40] != 0 && cur_pass_wrote_depth);
                    u64 peek = at + len;
                    while (peek < a->words) {
                        u64 ph = w[peek], pl = (ph >> 16) & 0xffff, pk = ph & 0xffff;
                        if (pk == K_BARRIER && pl > 0 && peek + pl <= a->words
                            && (!depth_written_in_pass
                                || (ph & (K_BARRIER_NO_RENDER | K_BARRIER_SCOPE_BUF_ONLY | K_BARRIER_NO_ATT_HAZARD)) != 0)) {
                            peek += pl;
                        } else {
                            break;
                        }
                    }
                    if (peek < a->words) {
                    u64 nh = w[peek], nl = (nh >> 16) & 0xffff, nk = nh & 0xffff;
                    if (nk == K_PASS && nl == 53 && peek + nl <= a->words) {
                        const u64 *no = w + peek + 1;
                        int same = (no[48] == cur_pass_o[48] && no[49] == cur_pass_o[49]
                                    && no[50] == cur_pass_o[50] && no[51] == cur_pass_o[51]);
                        for (int ci = 0; same && ci < 8; ci++) {
                            const u64 *nc = no + 5 * ci, *cc = cur_pass_o + 5 * ci;
                            if (nc[0] != cc[0]) { same = 0; break; }
                            if (nc[0] && (nc[1] != cc[1]
                                          || (nc[2] & 0xff) % 3 == 1
                                          || ((nc[2] >> 8) & 0xff) % 2 != ((cc[2] >> 8) & 0xff) % 2)) {
                                same = 0; break;
                            }
                        }
                        if (same) {
                            const u64 *nd = no + 40, *cd = cur_pass_o + 40;
                            if (nd[0] != cd[0] || (nd[0] && (nd[1] != cd[1]
                                || (nd[2] & 0xff) % 3 == 1
                                || ((nd[2] >> 8) & 0xff) % 2 != ((cd[2] >> 8) & 0xff) % 2))) same = 0;
                        }
                        if (same) {
                            const u64 *ns = no + 44, *cs = cur_pass_o + 44;
                            if (ns[0] != cs[0] || (ns[0] && (ns[1] != cs[1]
                                || (ns[2] & 0xff) % 3 == 1
                                || ((ns[2] >> 8) & 0xff) % 2 != ((cs[2] >> 8) & 0xff) % 2))) same = 0;
                        }
                        if (same && (clamped_at || rect_expands)) {
                            for (u64 i = peek + nl, k = indirect_seen; i < a->words;) {
                                u64 h = w[i], l = (h >> 16) & 0xffff, sk = h & 0xffff;
                                if (l == 0 || sk == K_END_PASS || sk == K_PASS) break;
                                if (sk == K_EXPAND_RECTS_INDIRECT) { same = 0; break; }
                                if (sk == K_INDIRECT && l == 17) {
                                    if (w[i + 1] != 2 && (!clamped_at || !clamped_at[k]) && w[i + 5] && w[i + 2]) { same = 0; break; }
                                    k++;
                                }
                                i += l;
                            }
                        }
                        if (same) {
                            skip_next_pass = 1;
                            break;
                        }
                    }
                    }
                }
                END_RENDER
                break;
            case K_RENDER_PIPELINE:
                if (len != 3 || !render) { ok = 0; break; }
                if (cur_rpipe != o[0]) {
                    __unsafe_unretained id pipeline = OBJ(o[0]);
                    R_PIPE(pipeline);
                    cur_rpipe = o[0];
                    if (__builtin_expect(fg_pass != nil, 0))
                        fg_pipeline_writes = (fg_pipeline_writes & FG_DEPTH_WRITE)
                            | [objc_getAssociatedObject(pipeline, &fg_color_writes_key) unsignedIntValue];
                }
                if (cur_rdstate != o[1]) {
                    __unsafe_unretained id state = o[1] ? OBJ(o[1]) : default_depth;
                    R_DEPTH(state);
                    cur_rdstate = o[1];
                    NSNumber *compare = o[1] ? objc_getAssociatedObject(state, &fg_depth_compare_key) : nil;
                    cur_dstate_writes_depth = (compare != nil);
                    if (__builtin_expect(fg_pass != nil, 0)) {
                        fg_pipeline_writes = (fg_pipeline_writes & ~FG_DEPTH_WRITE) | (compare ? FG_DEPTH_WRITE : 0);
                        fg_pipeline_reverse_z = compare ? fg_reverse_for_compare(compare.unsignedIntegerValue) : -1;
                    }
                }
                break;
            case K_RASTER:
                if (len != 8 || !render) { ok = 0; break; }
                if (!cur_has_raster || memcmp(cur_raster, o, sizeof(cur_raster)) != 0) {
                    memcpy(cur_raster, o, sizeof(cur_raster));
                    cur_has_raster = 1;
                    [render setCullMode:(MTLCullMode)o[0]];
                    [render setFrontFacingWinding:(MTLWinding)o[1]];
                    [render setTriangleFillMode:(MTLTriangleFillMode)o[2]];
                    [render setDepthBias:as_float(o[3]) slopeScale:as_float(o[4]) clamp:as_float(o[5])];
                    [render setDepthClipMode:(MTLDepthClipMode)o[6]];
                }
                break;
            case K_VIEWPORTS: {
                if (len < 2 || !render || len != 2 + 3 * o[0] || o[0] > 16) { ok = 0; break; }
                u64 vn = o[0];
                if (cur_vp_n == vn && memcmp(cur_vp, o + 1, vn * 3 * sizeof(u64)) == 0) break;
                cur_vp_n = vn;
                memcpy(cur_vp, o + 1, vn * 3 * sizeof(u64));
                MTLViewport v[16];
                for (u64 i = 0; i < vn; i++) {
                    const u64 *x = o + 1 + 3 * i;
                    v[i] = (MTLViewport){as_float(x[0]), as_float(x[0] >> 32), as_float(x[1]), as_float(x[1] >> 32),
                                         as_float(x[2]), as_float(x[2] >> 32)};
                }
                [render setViewports:v count:vn];
                break;
            }
            case K_SCISSORS: {
                if (len < 2 || !render || len != 2 + 2 * o[0] || o[0] > 16) { ok = 0; break; }
                u64 sn = o[0];
                if (cur_sc_n == sn && memcmp(cur_sc, o + 1, sn * 2 * sizeof(u64)) == 0) break;
                cur_sc_n = sn;
                memcpy(cur_sc, o + 1, sn * 2 * sizeof(u64));
                MTLScissorRect r[16];
                for (u64 i = 0; i < sn; i++) {
                    const u64 *x = o + 1 + 2 * i;
                    NSUInteger sx = (NSUInteger)(x[0] & 0xffffffff), sy = (NSUInteger)(x[0] >> 32);
                    NSUInteger sw = (NSUInteger)(x[1] & 0xffffffff), sh = (NSUInteger)(x[1] >> 32);
                    if (pass_w && sx > pass_w) sx = pass_w;
                    if (pass_h && sy > pass_h) sy = pass_h;
                    if (pass_w && sx + sw > pass_w) sw = pass_w - sx;
                    if (pass_h && sy + sh > pass_h) sh = pass_h - sy;
                    r[i] = (MTLScissorRect){sx, sy, sw, sh};
                }
                [render setScissorRects:r count:sn];
                break;
            }
            case K_BLEND_COLOR:
                if (len != 3 || !render) { ok = 0; break; }
                if (!cur_has_blend || cur_blend[0] != o[0] || cur_blend[1] != o[1]) {
                    cur_blend[0] = o[0]; cur_blend[1] = o[1]; cur_has_blend = 1;
                    [render setBlendColorRed:as_float(o[0]) green:as_float(o[0] >> 32) blue:as_float(o[1]) alpha:as_float(o[1] >> 32)];
                }
                break;
            case K_STENCIL_REF:
                if (len != 3 || !render) { ok = 0; break; }
                if (!cur_has_sref || cur_sref[0] != o[0] || cur_sref[1] != o[1]) {
                    cur_sref[0] = o[0]; cur_sref[1] = o[1]; cur_has_sref = 1;
                    [render setStencilFrontReferenceValue:(uint32_t)o[0] backReferenceValue:(uint32_t)o[1]];
                }
                break;
            case K_ARGS: {
                if (len != 6 || !render) { ok = 0; break; }
                const void *bytes = (const void *)(uintptr_t)o[1];
                int use_tlab = (tlab_ptr && o[2] && tlab_used + o[2] <= tlab_cap);
                u64 toff = 0;
                if (use_tlab) {
                    toff = tlab_used;
                    memcpy(tlab_ptr + toff, bytes, o[2]);
                    tlab_used += (o[2] + 15) & ~15ull;
                }
                switch (o[0]) {
                case 0:
                    if (o[3] && cur_rh[0][0] != o[3]) { R_VBUF(OBJ(o[3]), 0, 0); cur_rh[0][0] = o[3]; }
                    if (o[4] && cur_rh[0][1] != o[4]) { R_VBUF(OBJ(o[4]), 0, 1); cur_rh[0][1] = o[4]; }
                    if (use_tlab) {
                        if (!cur_rtlab[0]) { R_VBUF(tlab, toff, 2); cur_rtlab[0] = 1; }
                        else R_VBOFF(toff, 2);
                    } else { [render setVertexBytes:bytes length:o[2] atIndex:2]; cur_rtlab[0] = 0; }
                    break;
                case 1:
                    if (o[3] && cur_rh[1][0] != o[3]) { R_FBUF(OBJ(o[3]), 0, 0); cur_rh[1][0] = o[3]; }
                    if (o[4] && cur_rh[1][1] != o[4]) { R_FBUF(OBJ(o[4]), 0, 1); cur_rh[1][1] = o[4]; }
                    if (use_tlab) {
                        if (!cur_rtlab[1]) { R_FBUF(tlab, toff, 2); cur_rtlab[1] = 1; }
                        else R_FBOFF(toff, 2);
                    } else { [render setFragmentBytes:bytes length:o[2] atIndex:2]; cur_rtlab[1] = 0; }
                    break;
                case 2:
                    if (o[3] && cur_rh[2][0] != o[3]) { R_MBUF(OBJ(o[3]), 0, 0); cur_rh[2][0] = o[3]; }
                    if (o[4] && cur_rh[2][1] != o[4]) { R_MBUF(OBJ(o[4]), 0, 1); cur_rh[2][1] = o[4]; }
                    if (use_tlab) {
                        if (!cur_rtlab[2]) { R_MBUF(tlab, toff, 2); cur_rtlab[2] = 1; }
                        else R_MBOFF(toff, 2);
                    } else { [render setMeshBytes:bytes length:o[2] atIndex:2]; cur_rtlab[2] = 0; }
                    break;
                case 3:
                    if (o[3] && cur_rh[3][0] != o[3]) { R_OBUF(OBJ(o[3]), 0, 0); cur_rh[3][0] = o[3]; }
                    if (o[4] && cur_rh[3][1] != o[4]) { R_OBUF(OBJ(o[4]), 0, 1); cur_rh[3][1] = o[4]; }
                    if (use_tlab) {
                        if (!cur_rtlab[3]) { R_OBUF(tlab, toff, 2); cur_rtlab[3] = 1; }
                        else R_OBOFF(toff, 2);
                    } else { [render setObjectBytes:bytes length:o[2] atIndex:2]; cur_rtlab[3] = 0; }
                    break;
                default:
                    ok = 0;
                }
                break;
            }
            case K_DRAW:
                if (len != 6 || !render) { ok = 0; break; }
                render_dirty = 1;
                if (o[2] && o[3]) NOTE_FG_DRAW();
                st_draw++;
                R_DRAW((MTLPrimitiveType)o[0], o[1], o[2], o[3], o[4]);
                break;
            case K_DRAW_INDEXED:
                if (len != 9 || !render) { ok = 0; break; }
                render_dirty = 1;
                if (o[1] && o[5]) NOTE_FG_DRAW();
                st_draw++;
                R_DRAWI((MTLPrimitiveType)o[0], o[1], o[2] ? MTLIndexTypeUInt32 : MTLIndexTypeUInt16,
                        OBJ(o[3]), o[4], o[5], (NSInteger)o[6], o[7]);
                break;
            case K_UPLOAD:
                if (len != 14) { ok = 0; break; }
                BLIT
                GPROF_TAG(2);
                // A combined depth-stencil texture takes its depth plane
                // (the plane D3D12 copies as subresource plane 0).
                [blit copyFromBuffer:OBJ(o[0]) sourceOffset:o[1] sourceBytesPerRow:o[2] sourceBytesPerImage:o[3]
                          sourceSize:MTLSizeMake(o[10], o[11], o[12]) toTexture:OBJ(o[4]) destinationSlice:o[6]
                    destinationLevel:o[5] destinationOrigin:MTLOriginMake(o[7], o[8], o[9])
                             options:depth_plane_option(OBJ(o[4]))];
                break;
            case K_COPY_TEXTURE: {
                if (len != 16) { ok = 0; break; }
                int want_comp = (compute != nil);
                if (!want_comp && !blit && !render) {
                    u64 nk_pre = peek_after_barriers(w, a->words, at + len);
                    if (nk_pre == K_DISPATCH || nk_pre == K_CLEAR_UAV) want_comp = 1;
                }
                if (want_comp && o[0] && o[9] && o[11] == 0 && o[8] == 1 && o[6] > 0 && o[7] > 0) {
                    struct ctex_item {
                        __unsafe_unretained id<MTLTexture> st, dt;
                        uintptr_t st_base, dt_base;
                        u64 s_slice, d_slice, s_lvl;
                        uint32_t sx, sy, dx, dy, cw, ch;
                        int pso_idx, exact_2da_slices;
                    };
                    struct ctex_item batch[16];
                    u64 bn = 0, run_end = at;
                    int skipped_buf_bar = 0, skipped_ind_bar = 0;
                    while (run_end < a->words && bn < 16) {
                        u64 probe = run_end;
                        int p_buf = 0, p_ind = 0;
                        if (bn > 0) {
                            while (probe < a->words) {
                                u64 bh = w[probe], bk = bh & 0xffff, bl = (bh >> 16) & 0xffff;
                                if (bk == K_BARRIER && bl > 0 && probe + bl <= a->words) {
                                    if ((bh & (K_BARRIER_NO_COMPUTE | K_BARRIER_SCOPE_TEX_ONLY)) == 0) p_buf = 1;
                                    if ((bh & K_BARRIER_NO_IND) == 0) p_ind = 1;
                                    probe += bl;
                                } else {
                                    break;
                                }
                            }
                        }
                        if (probe >= a->words) break;
                        u64 ch = w[probe], ck = ch & 0xffff, clen = (ch >> 16) & 0xffff;
                        if (ck != K_COPY_TEXTURE || clen != 16 || probe + clen > a->words) break;
                        const u64 *co = w + probe + 1;
                        if (!co[0] || !co[9] || co[11] != 0 || co[8] != 1 || co[6] == 0 || co[7] == 0) break;
                        __unsafe_unretained id<MTLTexture> st = OBJ(co[0]);
                        __unsafe_unretained id<MTLTexture> dt = OBJ(co[9]);
                        int is_2d = (st.textureType == MTLTextureType2D && dt.textureType == MTLTextureType2D
                                     && co[1] == 0 && co[10] == 0);
                        int is_2da = (st.textureType == MTLTextureType2DArray && dt.textureType == MTLTextureType2DArray);
                        if ((!is_2d && !is_2da)
                            || st.pixelFormat != dt.pixelFormat
                            || (st.usage & MTLTextureUsageShaderRead) == 0
                            || (dt.usage & MTLTextureUsageShaderWrite) == 0) break;
                        int ckind = inline_copy_tex2d_kind(st.pixelFormat);
                        if (!ckind) break;
                        uintptr_t stb = (uintptr_t)(__bridge void *)(st.parentTexture ?: st);
                        uintptr_t dtb = (uintptr_t)(__bridge void *)(dt.parentTexture ?: dt);
                        int exact_2da = (is_2da && !st.parentTexture && !dt.parentTexture);
                        if (stb == dtb && (!exact_2da || co[1] == co[10])) break;
                        // Ensure this copy is completely hazard-free against all earlier
                        // copies in the batch (no RAW, WAW, or WAR on any (base, slice)).
                        int hazard = 0;
                        for (u64 pi = 0; pi < bn; pi++) {
                            int slice_aware = (exact_2da && batch[pi].exact_2da_slices);
                            int raw = (stb == batch[pi].dt_base) && (!slice_aware || co[1] == batch[pi].d_slice);
                            int waw = (dtb == batch[pi].dt_base) && (!slice_aware || co[10] == batch[pi].d_slice);
                            int war = (dtb == batch[pi].st_base) && (!slice_aware || co[10] == batch[pi].s_slice);
                            if (raw || waw || war) { hazard = 1; break; }
                        }
                        if (hazard) break;
                        int pso_idx = is_2da ? (ckind == 1 ? 17 : 18) : (ckind == 1 ? 15 : 16);
                        if (!clear_uav_pipeline((u64)pso_idx)) break;
                        batch[bn++] = (struct ctex_item){
                            .st = st, .dt = dt, .st_base = stb, .dt_base = dtb,
                            .s_slice = co[1], .d_slice = co[10], .s_lvl = co[2],
                            .sx = (uint32_t)co[3], .sy = (uint32_t)co[4],
                            .dx = (uint32_t)co[12], .dy = (uint32_t)co[13],
                            .cw = (uint32_t)co[6], .ch = (uint32_t)co[7],
                            .pso_idx = pso_idx, .exact_2da_slices = exact_2da,
                        };
                        skipped_buf_bar |= p_buf;
                        skipped_ind_bar |= p_ind;
                        run_end = probe + clen;
                    }
                    if (bn > 0) {
                        COMPUTE
                        if (skipped_ind_bar) ind_c_saw_barrier = 1;
                        FLUSH_C_BAR((compute_dirty & 2) | (skipped_buf_bar ? (compute_dirty & 1) : 0));
                        int last_pso = -1;
                        for (u64 bi = 0; bi < bn; bi++) {
                            if (batch[bi].pso_idx != last_pso) {
                                C_PIPE(clear_uav_pipeline((u64)batch[bi].pso_idx));
                                last_pso = batch[bi].pso_idx;
                            }
                            struct {
                                uint32_t sx, sy, dx, dy, w, h, s_slice, d_slice, s_lvl, _pad;
                            } cargs = {
                                batch[bi].sx, batch[bi].sy, batch[bi].dx, batch[bi].dy,
                                batch[bi].cw, batch[bi].ch, (uint32_t)batch[bi].s_slice,
                                (uint32_t)batch[bi].d_slice, (uint32_t)batch[bi].s_lvl, 0u,
                            };
                            [compute setTexture:batch[bi].st atIndex:0];
                            [compute setTexture:batch[bi].dt atIndex:1];
                            C_BYTES(&cargs, sizeof(cargs), 0);
                            C_DISP(MTLSizeMake((batch[bi].cw + 7) / 8, (batch[bi].ch + 7) / 8, 1), MTLSizeMake(8, 8, 1));
                        }
                        u64 nk_after = peek_after_barriers(w, a->words, run_end);
                        if (kind_ends_compute_unconditionally(nk_after) || nk_after == K_PASS) {
                            compute_dirty |= 2;
                        } else {
                            C_BAR(MTLBarrierScopeTextures);
                            compute_dirty &= ~2;
                        }
                        RESET_COMPUTE_CACHE();
                        compute_wrote_since_enc = 1;
                        at = run_end - len;
                        break;
                    }
                }
                BLIT
                GPROF_TAG(2);
                [blit copyFromTexture:OBJ(o[0]) sourceSlice:o[1] sourceLevel:o[2] sourceOrigin:MTLOriginMake(o[3], o[4], o[5])
                           sourceSize:MTLSizeMake(o[6], o[7], o[8]) toTexture:OBJ(o[9]) destinationSlice:o[10]
                     destinationLevel:o[11] destinationOrigin:MTLOriginMake(o[12], o[13], o[14])];
                break;
            }
            case K_DOWNLOAD:
                if (len != 14) { ok = 0; break; }
                BLIT
                GPROF_TAG(2);
                [blit copyFromTexture:OBJ(o[0]) sourceSlice:o[2] sourceLevel:o[1] sourceOrigin:MTLOriginMake(o[3], o[4], o[5])
                           sourceSize:MTLSizeMake(o[6], o[7], o[8]) toBuffer:OBJ(o[9]) destinationOffset:o[10]
               destinationBytesPerRow:o[11] destinationBytesPerImage:o[12]
                              options:depth_plane_option(OBJ(o[0]))];
                break;
            case K_VERTEX_BUFFERS: {
                if (len < 2 || !render || len != 2 + 4 * o[0]) { ok = 0; break; }
                for (u64 i = 0; i < o[0]; i++) {
                    const u64 *b = o + 1 + 4 * i;
                    u64 slot = b[0];
                    if (slot < 32 && cur_vb_set[slot] && cur_vb_buf[slot] == b[1]
                        && cur_vb_off[slot] == b[2] && cur_vb_str[slot] == b[3]) {
                        continue;
                    }
                    if (slot < 32) {
                        cur_vb_set[slot] = 1;
                        cur_vb_buf[slot] = b[1];
                        cur_vb_off[slot] = b[2];
                        cur_vb_str[slot] = b[3];
                    }
                    R_VBUFS(OBJ(b[1]), b[2], b[3], 6 + slot);
                }
                break;
            }
            case K_DRAW_GEOMETRY: {
                if (len != 11 || !render) { ok = 0; break; }
                uint32_t count = (uint32_t)o[2], instances = (uint32_t)o[3];
                uint32_t vertices = (uint32_t)o[7], prims = (uint32_t)o[8];
                if (!count || !instances || !vertices || !prims) break;
                // {count, instances, first, base instance} drawn, {count,
                // instances, first index, base vertex, base instance} indexed.
                uint32_t args[5] = {count, instances, (uint32_t)o[4], (uint32_t)(o[0] ? o[5] : o[6]), (uint32_t)(o[0] ? o[6] : 0)};
                struct draw_info info = {
                    .index_type = (uint16_t)o[0], .topology = 3,
                    .primitives_per_mesh_group = (uint16_t)prims, .object_group_vertices = (uint16_t)vertices,
                    .mesh_group_primitives = (uint16_t)prims, .geometry_instances = (uint16_t)(o[9] ? o[9] : 1),
                    .index_buffer = o[1],
                };
                [render setObjectBytes:args length:sizeof(args) atIndex:4];
                [render setObjectBytes:&info length:sizeof(info) atIndex:5];
                [render setMeshBytes:&info length:sizeof(info) atIndex:5];
                render_dirty = 1;
                NOTE_FG_DRAW();
                st_mesh++;
                R_MESH(MTLSizeMake((count + vertices - 1) / vertices, instances, 1),
                       MTLSizeMake(vertices, 1, 1),
                       MTLSizeMake(prims, 1, 1));
                break;
            }
            case K_DRAW_MESH:
                if (len != 7 || !render) { ok = 0; break; }
                render_dirty = 1;
                if (o[0] && o[1] && o[2]) NOTE_FG_DRAW();
                st_mesh++;
                R_MESH(MTLSizeMake(o[0], o[1], o[2]),
                       MTLSizeMake(1, 1, 1),
                       MTLSizeMake(o[3], o[4], o[5]));
                break;
            case K_SYNC_DEPTH: {
                if (len != 6) { ok = 0; break; }
                u64 mode = o[0];
                if (mode == 1 || mode == 3 || mode == 5) {
                    // Depth/stencil -> color uint twin: batch consecutive read-syncs
                    // across intervening K_BARRIER words so multi-slice shadow/depth
                    // transitions overlap in one concurrent compute wave.
                    struct dsync_r { u64 pidx, src, dst, dw, dh; };
                    struct dsync_r ritems[64];
                    u64 rn = 0, r_end = at;
                    int skipped_buf_bar = 0, skipped_ind_bar = 0;
                    while (r_end < a->words && rn < 64) {
                        u64 probe = r_end;
                        int p_buf = 0, p_ind = 0;
                        if (rn > 0) {
                            while (probe < a->words) {
                                u64 bh = w[probe], bk = bh & 0xffff, bl = (bh >> 16) & 0xffff;
                                if (bk == K_BARRIER && bl > 0 && probe + bl <= a->words) {
                                    if ((bh & (K_BARRIER_NO_COMPUTE | K_BARRIER_SCOPE_TEX_ONLY)) == 0) p_buf = 1;
                                    if ((bh & K_BARRIER_NO_IND) == 0) p_ind = 1;
                                    probe += bl;
                                } else {
                                    break;
                                }
                            }
                        }
                        if (probe >= a->words) break;
                        u64 rh = w[probe], rk = rh & 0xffff, rlen = (rh >> 16) & 0xffff;
                        if (rk != K_SYNC_DEPTH || rlen != 6 || probe + rlen > a->words) break;
                        const u64 *ro = w + probe + 1;
                        u64 rm = ro[0];
                        if (rm != 1 && rm != 3 && rm != 5) break;
                        if (!ro[1] || !ro[2] || !ro[3] || !ro[4]) {
                            skipped_buf_bar |= p_buf;
                            skipped_ind_bar |= p_ind;
                            r_end = probe + rlen;
                            continue;
                        }
                        int dup = 0;
                        for (u64 pi = 0; pi < rn; pi++) {
                            if (ro[2] == ritems[pi].dst || ro[1] == ritems[pi].dst || ro[2] == ritems[pi].src) {
                                dup = 1; break;
                            }
                        }
                        if (dup) break;
                        u64 pidx = rm == 1 ? 1 : (rm == 3 ? 2 : 3);
                        if (!sync_depth_pipeline(pidx)) break;
                        ritems[rn++] = (struct dsync_r){ pidx, ro[1], ro[2], ro[3], ro[4] };
                        st_sdepth++;
                        skipped_buf_bar |= p_buf;
                        skipped_ind_bar |= p_ind;
                        r_end = probe + rlen;
                    }
                    if (rn > 0) {
                        COMPUTE
                        if (skipped_ind_bar) ind_c_saw_barrier = 1;
                        FLUSH_C_BAR((compute_dirty & 2) | (skipped_buf_bar ? (compute_dirty & 1) : 0));
                        u64 last_pidx = ~0ull;
                        for (u64 ri = 0; ri < rn; ri++) {
                            if (ritems[ri].pidx != last_pidx) {
                                C_PIPE(sync_depth_pipeline(ritems[ri].pidx));
                                last_pidx = ritems[ri].pidx;
                            }
                            [compute setTexture:OBJ(ritems[ri].src) atIndex:0];
                            [compute setTexture:OBJ(ritems[ri].dst) atIndex:1];
                            C_DISP(MTLSizeMake((ritems[ri].dw + 7) / 8, (ritems[ri].dh + 7) / 8, 1), MTLSizeMake(8, 8, 1));
                        }
                        cur_cpipe = 0;
                        GPROF_TAG(4);
                        u64 nk_after = peek_after_barriers(w, a->words, r_end);
                        if (!kind_ends_compute_unconditionally(nk_after) && nk_after != K_PASS) {
                            C_BAR(MTLBarrierScopeTextures);
                        } else {
                            compute_dirty |= 2;
                        }
                    }
                    if (r_end > at) at = r_end - len;
                } else if (mode == 0 || mode == 2 || mode == 4) {
                    // Color uint twin -> depth/stencil: batch consecutive write-syncs
                    // (including runs separated only by K_BARRIERs, e.g. per-slice shadow
                    // cubemap barriers) into disjoint `depth_scratch` offsets so all
                    // source reads and all depth writes each share one encoder.
                    // Native write-syncs also inline their `sv -> depth_scratch` stage into
                    // `COMPUTE` (`u16/u32/u8_to_*_buf`) whenever compute is open or blit
                    // isn't already clean, eliminating the extra `BLIT #1 -> END_BLIT`
                    // encoder split and `MTLFence` drain.
                    struct dsync_item {
                        __unsafe_unretained id<MTLTexture> sv, st, dt;
                        NSUInteger sl, ss, dl, ds;
                        u64 dw, dh, bpr, bytes, off, elem_b;
                        MTLBlitOption bopt;
                        int upgraded;
                        int comp_mode; // -1 = blit fallback, 0/4/5/6 = sync_depth_pipeline
                    };
                    struct dsync_item items[64];
                    u64 n_items = 0, run_off = 0, run_end = at;
                    int any_upgraded = 0;
                    while (run_end < a->words && n_items < 64) {
                        u64 probe = run_end;
                        if (n_items > 0) {
                            while (probe < a->words) {
                                u64 bh = w[probe], bk = bh & 0xffff, bl = (bh >> 16) & 0xffff;
                                if (bk == K_BARRIER && bl > 0 && probe + bl <= a->words) probe += bl;
                                else break;
                            }
                        }
                        if (probe >= a->words) break;
                        u64 sh = w[probe], sk = sh & 0xffff, slen = (sh >> 16) & 0xffff;
                        if (sk != K_SYNC_DEPTH || slen != 6 || probe + slen > a->words) break;
                        const u64 *so = w + probe + 1;
                        u64 sm = so[0], sw = so[3], shh = so[4];
                        if (sm != 0 && sm != 2 && sm != 4) break;
                        if (!so[1] || !so[2] || !sw || !shh) {
                            run_end = probe + slen;
                            continue;
                        }
                        __unsafe_unretained id<MTLTexture> sv = OBJ(so[1]);
                        __unsafe_unretained id<MTLTexture> dv = OBJ(so[2]);
                        __unsafe_unretained id<MTLTexture> st = sv.parentTexture ?: sv;
                        NSUInteger sl = sv.parentTexture ? sv.parentRelativeLevel : 0;
                        NSUInteger ss = sv.parentTexture ? sv.parentRelativeSlice : 0;
                        __unsafe_unretained id<MTLTexture> dt = dv.parentTexture ?: dv;
                        NSUInteger dl = dv.parentTexture ? dv.parentRelativeLevel : 0;
                        NSUInteger ds = dv.parentTexture ? dv.parentRelativeSlice : 0;
                        int dup = 0;
                        for (u64 pi = 0; pi < n_items; pi++) {
                            if (dt == items[pi].dt && dl == items[pi].dl && ds == items[pi].ds) {
                                dup = 1; break;
                            }
                        }
                        if (dup) break;
                        MTLPixelFormat dfmt = dt.pixelFormat;
                        MTLBlitOption bopt = MTLBlitOptionNone;
                        if (dfmt == MTLPixelFormatDepth32Float_Stencil8) {
                            bopt = (sm == 4) ? MTLBlitOptionStencilFromDepthStencil : MTLBlitOptionDepthFromDepthStencil;
                        }
                        int upgraded = (sm == 0 && dfmt != MTLPixelFormatDepth16Unorm);
                        u64 bpp = upgraded ? 4 : ((sm == 0) ? 2 : (sm == 2 ? 4 : 1));
                        u64 bpr = ((sw * bpp) + 255ull) & ~255ull;
                        u64 bytes = bpr * shh;
                        u64 aligned_bytes = (bytes + 255ull) & ~255ull;
                        if (!depth_scratch || run_off + bytes > depth_scratch.length) break;
                        int comp_mode = -1;
                        if (upgraded) {
                            comp_mode = 0;
                        } else if (sv.textureType == MTLTextureType2D
                                   && (sv.usage & MTLTextureUsageShaderRead) != 0
                                   && sv.width == sw && sv.height == shh) {
                            int cand = (sm == 0) ? 4 : (sm == 2 ? 5 : 6);
                            if (sync_depth_pipeline((u64)cand) != nil) comp_mode = cand;
                        }
                        items[n_items++] = (struct dsync_item){
                            .sv = sv, .st = st, .dt = dt,
                            .sl = sl, .ss = ss, .dl = dl, .ds = ds,
                            .dw = sw, .dh = shh, .bpr = bpr, .bytes = bytes, .off = run_off, .elem_b = bpp,
                            .bopt = bopt, .upgraded = upgraded, .comp_mode = comp_mode,
                        };
                        run_off += aligned_bytes;
                        if (upgraded) any_upgraded = 1;
                        st_sdepth++;
                        run_end = probe + slen;
                    }
                    if (n_items > 0) {
                        // Keep native items inside an already-open clean blit encoder;
                        // otherwise inline them into COMPUTE to drop `BLIT #1 -> END_BLIT`.
                        int use_comp_native = !(blit != nil && !depth_scratch_dirty && !any_upgraded);
                        int any_comp = 0, any_blit_native = 0, any_ready = 0;
                        for (u64 k = 0; k < n_items; k++) {
                            if (items[k].upgraded) {
                                if (sync_depth_pipeline(0) != nil) { any_comp = 1; any_ready = 1; }
                            } else if (use_comp_native && items[k].comp_mode >= 0) {
                                any_comp = 1; any_ready = 1;
                            } else {
                                items[k].comp_mode = -1;
                                any_blit_native = 1; any_ready = 1;
                            }
                        }
                        if (any_comp) {
                            COMPUTE
                            FLUSH_C_BAR(compute_dirty & 2);
                            int last_cm = -1;
                            for (u64 k = 0; k < n_items; k++) {
                                int cm = items[k].comp_mode;
                                if (cm < 0) continue;
                                __unsafe_unretained id<MTLComputePipelineState> sp = sync_depth_pipeline((u64)cm);
                                if (!sp) continue;
                                if (cm != last_cm) {
                                    C_PIPE(sp);
                                    last_cm = cm;
                                }
                                uint32_t stride = (uint32_t)(items[k].bpr / items[k].elem_b);
                                [compute setTexture:items[k].sv atIndex:0];
                                C_BUF(depth_scratch, items[k].off, 0);
                                C_BYTES(&stride, sizeof(stride), 1);
                                C_DISP(MTLSizeMake((items[k].dw + 7) / 8, (items[k].dh + 7) / 8, 1), MTLSizeMake(8, 8, 1));
                            }
                            RESET_COMPUTE_CACHE();
                            GPROF_TAG(4);
                            compute_dirty |= 1;
                        }
                        if (any_blit_native) {
                            if (blit && depth_scratch_dirty) {
                                END_BLIT
                            }
                            BLIT
                            GPROF_TAG(1);
                            for (u64 k = 0; k < n_items; k++) {
                                if (items[k].comp_mode >= 0) continue;
                                [blit copyFromTexture:items[k].st sourceSlice:items[k].ss sourceLevel:items[k].sl
                                         sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(items[k].dw, items[k].dh, 1)
                                             toBuffer:depth_scratch destinationOffset:items[k].off
                                 destinationBytesPerRow:items[k].bpr destinationBytesPerImage:items[k].bytes];
                            }
                            // Separate write and read on the untracked scratch buffer via a fence.
                            END_BLIT
                        }
                        if (any_ready) {
                            BLIT
                            GPROF_TAG(1);
                            for (u64 k = 0; k < n_items; k++) {
                                if (items[k].upgraded && sync_depth_pipeline(0) == nil) continue;
                                [blit copyFromBuffer:depth_scratch sourceOffset:items[k].off
                                   sourceBytesPerRow:items[k].bpr sourceBytesPerImage:items[k].bytes
                                          sourceSize:MTLSizeMake(items[k].dw, items[k].dh, 1)
                                           toTexture:items[k].dt destinationSlice:items[k].ds destinationLevel:items[k].dl
                                   destinationOrigin:MTLOriginMake(0, 0, 0) options:items[k].bopt];
                            }
                            depth_scratch_dirty = 1;
                        }
                    }
                    if (run_end > at) at = run_end - len;
                }
                break;
            }
            case K_SPATIAL_UPSCALE: {
                if (len != 7) { ok = 0; break; }
                id<MTLTexture> src_tex = OBJ(o[0]);
                id<MTLTexture> dst_tex = OBJ(o[1]);
                if (!src_tex || !dst_tex) { ok = 0; break; }
                int dst_rgb9e5 = (dst_tex.pixelFormat == MTLPixelFormatR32Uint);
                id<MTLTexture> src_view = (src_tex.pixelFormat == MTLPixelFormatR32Uint)
                    ? [src_tex newTextureViewWithPixelFormat:MTLPixelFormatRGB9E5Float]
                    : src_tex;
                if (!src_view) { ok = 0; break; }
                if (src_view != src_tex) {
                    if (!cb_retain) cb_retain = [NSMutableArray new];
                    [cb_retain addObject:src_view];
                }
                id<MTLComputePipelineState> pipeline = spatial_upscale_pipeline(dst_rgb9e5);
                if (!pipeline) { ok = 0; break; }
                uint32_t sizes[] = { (uint32_t)o[2], (uint32_t)o[3], (uint32_t)o[4], (uint32_t)o[5] };
                COMPUTE
                FLUSH_C_BAR(compute_dirty);
                [compute setComputePipelineState:pipeline];
                RESET_COMPUTE_CACHE();
                [compute setTexture:src_view atIndex:0];
                [compute setTexture:dst_tex atIndex:1];
                [compute setBytes:sizes length:sizeof(sizes) atIndex:0];
                [compute dispatchThreadgroups:MTLSizeMake((sizes[2]+7)/8, (sizes[3]+7)/8, 1)
                        threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                [compute memoryBarrierWithScope:MTLBarrierScopeTextures];
                GPROF_TAG(4);
                compute_dirty = 0;
                break;
            }
            case K_TEMPORAL_UPSCALE: {
                if (len != 16) { ok = 0; break; }
                if (__builtin_expect(fg_fallback_enabled, 0)) fg_temporal_seen = 1;
                id<MTLTexture> color_tex = o[0] ? OBJ(o[0]) : nil;
                id<MTLTexture> depth_tex = o[1] ? OBJ(o[1]) : nil;
                id<MTLTexture> motion_tex = o[2] ? OBJ(o[2]) : nil;
                id<MTLTexture> exp_tex = o[3] ? OBJ(o[3]) : nil;
                id<MTLTexture> reactive_tex = o[4] ? OBJ(o[4]) : nil;
                id<MTLTexture> dst_tex = o[5] ? OBJ(o[5]) : nil;
                if (!color_tex || !dst_tex) { ok = 0; break; }
                uint32_t in_w = (uint32_t)(o[6] & 0xffffffffull);
                uint32_t in_h = (uint32_t)(o[6] >> 32);
                uint32_t out_w = (uint32_t)(o[7] & 0xffffffffull);
                uint32_t out_h = (uint32_t)(o[7] >> 32);
                float jx = as_float(o[9] & 0xffffffffull);
                float jy = as_float(o[9] >> 32);
                float mvx = as_float(o[10] & 0xffffffffull);
                float mvy = as_float(o[10] >> 32);
                float pre_exp = as_float(o[11] & 0xffffffffull);
                float sharpness = as_float(o[11] >> 32);
                u64 uflags = o[12];
                float cam_near = as_float(o[13] & 0xffffffffull);
                float cam_far = as_float(o[13] >> 32);
                float cam_fov = as_float(o[14] & 0xffffffffull);
                float cam_dt = as_float(o[14] >> 32);
                int umode = (int)((uflags >> 18) & 3ull); // 0=temporal, 1=spatial, 2=bilinear
                int reset = (uflags & (1ull << 16)) != 0;
                int enable_sharpen = (uflags & (1ull << 17)) != 0;
                static int env_init = 0;
                // Default jitter sign `-1` matches FidelityFX FSR -> MetalFX sign
                // convention (fixes subpixel shimmer and blocky DoF); set
                // `PALMERA_METALFX_JITTER_SIGN=1` (or `++`) to restore `+1, +1`.
                static float env_j_sign_x = -1.0f, env_j_sign_y = -1.0f;
                static float env_mv_sign_x = 1.0f, env_mv_sign_y = 1.0f;
                static float env_sharp = -1.0f;
                if (!env_init) {
                    env_init = 1;
                    const char *s = getenv("PALMERA_METALFX_SHARPNESS");
                    if (s && s[0]) env_sharp = strtof(s, NULL);
                    const char *js = getenv("PALMERA_METALFX_JITTER_SIGN");
                    if (js && js[0]) {
                        if (strcmp(js, "1") == 0 || strcmp(js, "+1") == 0 || strcmp(js, "++") == 0) { env_j_sign_x = 1.0f; env_j_sign_y = 1.0f; }
                        else if (strcmp(js, "-1") == 0 || strcmp(js, "--") == 0) { env_j_sign_x = -1.0f; env_j_sign_y = -1.0f; }
                        else if (strcmp(js, "+-") == 0) { env_j_sign_x = 1.0f; env_j_sign_y = -1.0f; }
                        else if (strcmp(js, "-+") == 0) { env_j_sign_x = -1.0f; env_j_sign_y = 1.0f; }
                    }
                    const char *ms = getenv("PALMERA_METALFX_MV_SIGN");
                    if (ms && ms[0]) {
                        if (strcmp(ms, "-1") == 0 || strcmp(ms, "--") == 0) { env_mv_sign_x = -1.0f; env_mv_sign_y = -1.0f; }
                        else if (strcmp(ms, "+-") == 0) { env_mv_sign_x = 1.0f; env_mv_sign_y = -1.0f; }
                        else if (strcmp(ms, "-+") == 0) { env_mv_sign_x = -1.0f; env_mv_sign_y = 1.0f; }
                    }
                }
                float use_sharp = (env_sharp >= 0.0f) ? env_sharp : (enable_sharpen ? sharpness : 0.35f);
                if (!isfinite(use_sharp) || use_sharp < 0.0f) use_sharp = 0.0f;
                if (use_sharp > 1.0f) use_sharp = 1.0f;
                int dst_rgb9e5 = (dst_tex.pixelFormat == MTLPixelFormatR32Uint);
                id<MTLTexture> color_view = (color_tex.pixelFormat == MTLPixelFormatR32Uint)
                    ? [color_tex newTextureViewWithPixelFormat:MTLPixelFormatRGB9E5Float]
                    : color_tex;
                if (!color_view) { ok = 0; break; }
                if (color_view != color_tex) {
                    if (!cb_retain) cb_retain = [NSMutableArray new];
                    [cb_retain addObject:color_view];
                }
                int did_mfx = 0;
                // Prefer MetalFX Temporal when depth & motion vectors are supplied.
                if (umode == 0 && depth_tex && motion_tex && [MTLFXTemporalScalerDescriptor supportsDevice:device]
                    && mfx_temporal_allowed()) {
                    // MetalFX temporal auto-exposure blacks out or corrupts frames whenever
                    // the HDR color buffer contains a +Inf texel; prefer an explicit 1x1
                    // R16Float exposure texture (title's or constant 1.0) unless opted in.
                    static int env_auto_exp = -1;
                    if (env_auto_exp < 0) {
                        const char *ae = getenv("PALMERA_METALFX_AUTO_EXP");
                        env_auto_exp = (ae && strcmp(ae, "1") == 0) ? 1 : 0;
                    }
                    int auto_exp = env_auto_exp && (((uflags & 0x20ull) != 0) || !exp_tex);
                    int disp_mv = (uflags & 0x2ull) != 0;
                    int jit_mv = (uflags & 0x4ull) != 0;
                    int dyn_res = ((uflags & 0x40ull) != 0) || in_w != color_view.width || in_h != color_view.height;
                    int use_reactive = reactive_tex != nil && reactive_tex.width >= in_w && reactive_tex.height >= in_h;
                    struct mfx_temporal_key want;
                    memset(&want, 0, sizeof(want));
                    want.color_fmt = color_view.pixelFormat;
                    want.depth_fmt = depth_tex.pixelFormat;
                    want.motion_fmt = motion_tex.pixelFormat;
                    want.reactive_fmt = use_reactive ? reactive_tex.pixelFormat : MTLPixelFormatInvalid;
                    want.in_w = color_view.width;
                    want.in_h = color_view.height;
                    want.out_w = out_w;
                    want.out_h = out_h;
                    want.cfg_flags = (uint64_t)((auto_exp ? 1u : 0u) | (disp_mv ? 2u : 0u) | (jit_mv ? 4u : 0u) | (dyn_res ? 8u : 0u) | (use_reactive ? 16u : 0u));
                    int just_created = 0;
                    if (!mfx_temporal || memcmp(&mfx_temporal_k, &want, sizeof(want)) != 0) {
                        if (mfx_temporal) {
                            if (!cb_retain) cb_retain = [NSMutableArray new];
                            [cb_retain addObject:mfx_temporal];
                            mfx_temporal = nil;
                        }
                        MTLFXTemporalScalerDescriptor *md = [MTLFXTemporalScalerDescriptor new];
                        md.colorTextureFormat = want.color_fmt;
                        md.depthTextureFormat = want.depth_fmt;
                        md.motionTextureFormat = want.motion_fmt;
                        md.outputTextureFormat = MTLPixelFormatRGBA16Float;
                        md.inputWidth = want.in_w;
                        md.inputHeight = want.in_h;
                        md.outputWidth = want.out_w;
                        md.outputHeight = want.out_h;
                        md.autoExposureEnabled = auto_exp ? YES : NO;
                        md.requiresSynchronousInitialization = YES;
                        if (dyn_res) {
                            md.inputContentPropertiesEnabled = YES;
                            float min_s = [MTLFXTemporalScalerDescriptor supportedInputContentMinScaleForDevice:device];
                            float max_s = [MTLFXTemporalScalerDescriptor supportedInputContentMaxScaleForDevice:device];
                            md.inputContentMinScale = min_s > 1.0f ? min_s : 1.0f;
                            md.inputContentMaxScale = max_s < 3.0f ? max_s : 3.0f;
                        }
                        if (use_reactive) {
                            md.reactiveMaskTextureEnabled = YES;
                            md.reactiveMaskTextureFormat = want.reactive_fmt;
                        }
                        if (disp_mv && [md respondsToSelector:@selector(setOutputResolutionMotionVectorsEnabled:)]) {
                            ((void (*)(id, SEL, BOOL))objc_msgSend)(md, @selector(setOutputResolutionMotionVectorsEnabled:), YES);
                        }
                        if (jit_mv && [md respondsToSelector:@selector(setJitteredMotionVectorsEnabled:)]) {
                            ((void (*)(id, SEL, BOOL))objc_msgSend)(md, @selector(setJitteredMotionVectorsEnabled:), YES);
                        }
                        mfx_temporal = [md newTemporalScalerWithDevice:device];
                        if (mfx_temporal) {
                            mfx_temporal_k = want;
                            just_created = 1;
                            fprintf(stderr, "palmera_metal: MetalFX temporal scaler created %lux%lu -> %lux%lu (cfmt=%lu dfmt=%lu mfmt=%lu rfmt=%lu auto_exp=%d dyn=%d)\n",
                                    (unsigned long)want.in_w, (unsigned long)want.in_h, (unsigned long)want.out_w, (unsigned long)want.out_h,
                                    (unsigned long)want.color_fmt, (unsigned long)want.depth_fmt, (unsigned long)want.motion_fmt,
                                    (unsigned long)want.reactive_fmt, auto_exp, dyn_res);
                        } else {
                            fprintf(stderr, "palmera_metal: MetalFX temporal scaler unsupported for cfmt=%lu dfmt=%lu mfmt=%lu %lux%lu->%lux%lu; falling back\n",
                                    (unsigned long)want.color_fmt, (unsigned long)want.depth_fmt, (unsigned long)want.motion_fmt,
                                    (unsigned long)want.in_w, (unsigned long)want.in_h, (unsigned long)want.out_w, (unsigned long)want.out_h);
                        }
                    }
                    if (mfx_temporal) {
                        MTLTextureUsage req_reactive = 0;
                        if (use_reactive) {
                            if ([mfx_temporal respondsToSelector:@selector(reactiveMaskTextureUsage)]) {
                                req_reactive = ((MTLTextureUsage (*)(id, SEL))objc_msgSend)(mfx_temporal, @selector(reactiveMaskTextureUsage));
                            } else if ([mfx_temporal respondsToSelector:@selector(reactiveTextureUsage)]) {
                                req_reactive = ((MTLTextureUsage (*)(id, SEL))objc_msgSend)(mfx_temporal, @selector(reactiveTextureUsage));
                            }
                        }
                        int usage_ok = ((color_view.usage & mfx_temporal.colorTextureUsage) == mfx_temporal.colorTextureUsage)
                            && ((depth_tex.usage & mfx_temporal.depthTextureUsage) == mfx_temporal.depthTextureUsage)
                            && ((motion_tex.usage & mfx_temporal.motionTextureUsage) == mfx_temporal.motionTextureUsage)
                            && (!use_reactive || (reactive_tex.usage & req_reactive) == req_reactive);
                        if (!cb_retain) cb_retain = [NSMutableArray new];
                        id<MTLTexture> out_tex = usage_ok ? ensure_mfx_out(out_w, out_h, mfx_temporal.outputTextureUsage, cb_retain) : nil;
                        if (out_tex) {
                            id<MTLTexture> exp_r16 = nil;
                            if (!auto_exp) {
                                if (exp_tex) {
                                    if (exp_tex.pixelFormat == MTLPixelFormatR16Float) {
                                        exp_r16 = exp_tex;
                                    } else {
                                        exp_r16 = ensure_mfx_exp();
                                        id<MTLComputePipelineState> ep = mfx_finish_pipeline(2);
                                        if (exp_r16 && ep) {
                                            COMPUTE
                                            FLUSH_C_BAR(compute_dirty);
                                            [compute setComputePipelineState:ep];
                                            RESET_COMPUTE_CACHE();
                                            [compute setTexture:exp_tex atIndex:0];
                                            [compute setTexture:exp_r16 atIndex:1];
                                            [compute dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
                                            compute_dirty = 1;
                                        }
                                    }
                                } else {
                                    exp_r16 = ensure_mfx_exp_one();
                                }
                            }
                            FLUSH_PRE_MFX();
                            mfx_temporal.colorTexture = color_view;
                            mfx_temporal.depthTexture = depth_tex;
                            mfx_temporal.motionTexture = motion_tex;
                            mfx_temporal.outputTexture = out_tex;
                            mfx_temporal.exposureTexture = auto_exp ? nil : exp_r16;
                            mfx_temporal.reactiveMaskTexture = use_reactive ? reactive_tex : nil;
                            mfx_temporal.inputContentWidth = in_w;
                            mfx_temporal.inputContentHeight = in_h;
                            mfx_temporal.jitterOffsetX = (isfinite(jx) ? jx : 0.0f) * env_j_sign_x;
                            mfx_temporal.jitterOffsetY = (isfinite(jy) ? jy : 0.0f) * env_j_sign_y;
                            mfx_temporal.motionVectorScaleX = (isfinite(mvx) ? mvx : 1.0f) * env_mv_sign_x;
                            mfx_temporal.motionVectorScaleY = (isfinite(mvy) ? mvy : 1.0f) * env_mv_sign_y;
                            mfx_temporal.depthReversed = (uflags & 0x8ull) != 0 ? YES : NO;
                            mfx_temporal.preExposure = (isfinite(pre_exp) && pre_exp > 0.0f) ? pre_exp : 1.0f;
                            mfx_temporal.reset = (reset || just_created) ? YES : NO;
                            mfx_temporal.fence = fence;
                            // Encode MetalFX into its own retained command buffer so MetalFX's
                            // internal resources, ANE handoff, and completion handler are isolated
                            // from the title's unretained multi-pass command buffers.
                            id<MTLCommandBuffer> mfx_cb = [queue commandBuffer];
                            [mfx_temporal encodeToCommandBuffer:mfx_cb];
                            [mfx_cb addCompletedHandler:^(id<MTLCommandBuffer> done) {
                                if (done.status == MTLCommandBufferStatusError) {
                                    if (error_word) atomic_fetch_add(error_word, 1);
                                    static _Atomic u64 mfx_err_said;
                                    if (atomic_fetch_add(&mfx_err_said, 1) < 8) {
                                        say_memory("a MetalFX temporal GPU error");
                                        fprintf(stderr, "palmera_metal: MetalFX temporal command buffer failed: code %ld, %s\n",
                                                (long)done.error.code, done.error.localizedDescription.UTF8String ?: "?");
                                    }
                                } else if (gpu_word && done.status == MTLCommandBufferStatusCompleted
                                           && done.GPUEndTime > done.GPUStartTime && (done.GPUEndTime - done.GPUStartTime) < 60.0) {
                                    u64 cb_ns = (u64)((done.GPUEndTime - done.GPUStartTime) * 1e9);
                                    atomic_fetch_add(gpu_word, cb_ns);
                                    if (gprof_sb) {
                                        atomic_fetch_add(&gprof_accum[GPROF_CB_WALL_NS], cb_ns);
                                        atomic_fetch_add(&gprof_accum[GPROF_MFX_WALL_NS], cb_ns);
                                    }
                                    if (st_on) stats_note_gpu_span(done.GPUStartTime, done.GPUEndTime);
                                }
                            }];
                            attach_residency(mfx_cb);
                            [mfx_cb commit];
                            sub_cb_committed = 1;
                            st_extra_cbs++;
                            // Copy / sharpen / RGB9E5-pack MetalFX output into the title's destination texture.
                            id<MTLComputePipelineState> fp = mfx_finish_pipeline(dst_rgb9e5 ? 1 : 0);
                            if (fp) {
                                struct mfx_finish_args fa = { out_w, out_h, use_sharp, 0.0f };
                                COMPUTE
                                [compute setComputePipelineState:fp];
                                RESET_COMPUTE_CACHE();
                                [compute setTexture:out_tex atIndex:0];
                                [compute setTexture:dst_tex atIndex:1];
                                [compute setBytes:&fa length:sizeof(fa) atIndex:0];
                                [compute dispatchThreadgroups:MTLSizeMake((out_w + 7) / 8, (out_h + 7) / 8, 1)
                                        threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                                [compute memoryBarrierWithScope:MTLBarrierScopeTextures];
                                GPROF_TAG(4);
                                compute_dirty = 0;
                                did_mfx = 1;
                            }
                        }
                    }
                }
                // Snapshot active-rect depth (as R32Float) and sanitized motion vectors
                // in a single compute pass for live MetalFX Frame Interpolation
                // (`PALMERA_METALFX_FG=1`) before later passes can reuse or clear those
                // transient textures. Keep snapshot textures at fixed `depth_tex`
                // dimensions and resample active DRS `sw x sh` inside the shader so DRS
                // changes never trigger texture reallocation, residency commits, or
                // MTLFXFrameInterpolator recreation. Keep the largest viewport per frame.
                if (mfx_fg_enabled && mfx_fg_ok && depth_tex && motion_tex
                    && depth_tex.width == motion_tex.width && depth_tex.height == motion_tex.height
                    && (depth_tex.usage & MTLTextureUsageShaderRead) != 0
                    && (motion_tex.usage & MTLTextureUsageShaderRead) != 0) {
                    NSUInteger dw = depth_tex.width, dh = depth_tex.height;
                    NSUInteger sw = (in_w > 0 && (NSUInteger)in_w <= dw) ? (NSUInteger)in_w : dw;
                    NSUInteger sh = (in_h > 0 && (NSUInteger)in_h <= dh) ? (NSUInteger)in_h : dh;
                    int depth_is_r32f = (depth_tex.pixelFormat == MTLPixelFormatR32Float);
                    int depth_ok = depth_is_r32f || mfx_is_depth_format(depth_tex.pixelFormat);
                    int snap_active = atomic_load_explicit(&fg_snap_valid, memory_order_acquire);
                    if (depth_ok && sw >= 64 && sh >= 64
                        && (!snap_active || (u64)dw * (u64)dh >= (u64)fg_snap_w * (u64)fg_snap_h)) {
                        id<MTLComputePipelineState> spso = mfx_fg_snap_pipeline(depth_is_r32f);
                        if (spso) {
                            if (!cb_retain) cb_retain = [NSMutableArray new];
                            int sslot = fg_snap_slot & 1;
                            id<MTLTexture> snap_d = mfx_ensure_private_tex(
                                &fg_depth_r32f[sslot], &fg_depth_w[sslot], &fg_depth_h[sslot],
                                &fg_depth_fmt[sslot], &fg_depth_usage[sslot],
                                dw, dh, MTLPixelFormatR32Float,
                                MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite, cb_retain);
                            id<MTLTexture> snap_m = mfx_ensure_private_tex(
                                &fg_motion_snap[sslot], &fg_mv_w[sslot], &fg_mv_h[sslot],
                                &fg_mv_fmt[sslot], &fg_mv_usage[sslot],
                                dw, dh, motion_tex.pixelFormat,
                                MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite, cb_retain);
                            if (snap_d && snap_m) {
                                float smv_sx = (isfinite(mvx) ? mvx : 1.0f) * env_mv_sign_x;
                                float smv_sy = (isfinite(mvy) ? mvy : 1.0f) * env_mv_sign_y;
                                struct fg_snap_args sa = {
                                    (uint32_t)dw, (uint32_t)dh, (uint32_t)sw, (uint32_t)sh,
                                    fg_mv_scale_custom ? fg_mv_sx : smv_sx,
                                    fg_mv_scale_custom ? fg_mv_sy : smv_sy,
                                    (uflags & 0x8ull) != 0 ? 1u : 0u, 0u,
                                };
                                COMPUTE
                                FLUSH_C_BAR(compute_dirty & 2);
                                C_PIPE(spso);
                                RESET_COMPUTE_CACHE();
                                [compute setTexture:depth_tex atIndex:0];
                                [compute setTexture:motion_tex atIndex:1];
                                [compute setTexture:snap_d atIndex:2];
                                [compute setTexture:snap_m atIndex:3];
                                C_BYTES(&sa, sizeof(sa), 0);
                                C_DISP(MTLSizeMake((dw + 15) / 16, (dh + 15) / 16, 1), MTLSizeMake(16, 16, 1));
                                GPROF_TAG(4);
                                [cb_retain addObject:snap_d];
                                [cb_retain addObject:snap_m];
                                // snap_d / snap_m are private bridge textures read only by present()
                                // behind `fence`; the title never reads them, so don't dirty compute.
                                fg_snap_w = dw;
                                fg_snap_h = dh;
                                fg_snap_mv_sx = smv_sx * ((float)dw / (float)sw);
                                fg_snap_mv_sy = smv_sy * ((float)dh / (float)sh);
                                fg_snap_near = cam_near;
                                fg_snap_far = cam_far;
                                fg_snap_fov = cam_fov;
                                fg_snap_dt = cam_dt;
                                fg_snap_depth_rev = (uflags & 0x8ull) != 0 ? 1 : 0;
                                fg_snap_reset = reset ? 1 : 0;
                                fg_snap_from_fallback = 0;
                                atomic_store_explicit(&fg_snap_valid, 1, memory_order_release);
                            }
                        }
                    }
                }
                // MetalFX Spatial fallback (when mode == 1 or temporal unavailable/unsupported).
                if (!did_mfx && umode != 2 && [MTLFXSpatialScalerDescriptor supportsDevice:device]) {
                    MTLFXSpatialScalerColorProcessingMode cm = (uflags & 1ull)
                        ? MTLFXSpatialScalerColorProcessingModeHDR
                        : MTLFXSpatialScalerColorProcessingModePerceptual;
                    struct mfx_spatial_key want;
                    memset(&want, 0, sizeof(want));
                    want.color_fmt = color_view.pixelFormat;
                    want.in_w = color_view.width;
                    want.in_h = color_view.height;
                    want.out_w = out_w;
                    want.out_h = out_h;
                    want.mode = cm;
                    if (!mfx_spatial || memcmp(&mfx_spatial_k, &want, sizeof(want)) != 0) {
                        if (mfx_spatial) {
                            if (!cb_retain) cb_retain = [NSMutableArray new];
                            [cb_retain addObject:mfx_spatial];
                            mfx_spatial = nil;
                        }
                        MTLFXSpatialScalerDescriptor *sd = [MTLFXSpatialScalerDescriptor new];
                        sd.colorTextureFormat = want.color_fmt;
                        sd.outputTextureFormat = MTLPixelFormatRGBA16Float;
                        sd.inputWidth = want.in_w;
                        sd.inputHeight = want.in_h;
                        sd.outputWidth = want.out_w;
                        sd.outputHeight = want.out_h;
                        sd.colorProcessingMode = want.mode;
                        mfx_spatial = [sd newSpatialScalerWithDevice:device];
                        if (mfx_spatial) mfx_spatial_k = want;
                    }
                    if (mfx_spatial && (color_view.usage & mfx_spatial.colorTextureUsage) == mfx_spatial.colorTextureUsage) {
                        if (!cb_retain) cb_retain = [NSMutableArray new];
                        id<MTLTexture> out_tex = ensure_mfx_out(out_w, out_h, mfx_spatial.outputTextureUsage, cb_retain);
                        if (out_tex) {
                            FLUSH_PRE_MFX();
                            mfx_spatial.colorTexture = color_view;
                            mfx_spatial.outputTexture = out_tex;
                            mfx_spatial.inputContentWidth = in_w;
                            mfx_spatial.inputContentHeight = in_h;
                            mfx_spatial.fence = fence;
                            id<MTLCommandBuffer> mfx_cb = [queue commandBuffer];
                            [mfx_spatial encodeToCommandBuffer:mfx_cb];
                            [mfx_cb addCompletedHandler:^(id<MTLCommandBuffer> done) {
                                if (done.status == MTLCommandBufferStatusError) {
                                    if (error_word) atomic_fetch_add(error_word, 1);
                                    static _Atomic u64 mfx_sp_err_said;
                                    if (atomic_fetch_add(&mfx_sp_err_said, 1) < 8) {
                                        say_memory("a MetalFX spatial GPU error");
                                        fprintf(stderr, "palmera_metal: MetalFX spatial command buffer failed: code %ld, %s\n",
                                                (long)done.error.code, done.error.localizedDescription.UTF8String ?: "?");
                                    }
                                } else if (gpu_word && done.status == MTLCommandBufferStatusCompleted
                                           && done.GPUEndTime > done.GPUStartTime && (done.GPUEndTime - done.GPUStartTime) < 60.0) {
                                    u64 cb_ns = (u64)((done.GPUEndTime - done.GPUStartTime) * 1e9);
                                    atomic_fetch_add(gpu_word, cb_ns);
                                    if (gprof_sb) {
                                        atomic_fetch_add(&gprof_accum[GPROF_CB_WALL_NS], cb_ns);
                                        atomic_fetch_add(&gprof_accum[GPROF_MFX_WALL_NS], cb_ns);
                                    }
                                    if (st_on) stats_note_gpu_span(done.GPUStartTime, done.GPUEndTime);
                                }
                            }];
                            attach_residency(mfx_cb);
                            [mfx_cb commit];
                            sub_cb_committed = 1;
                            st_extra_cbs++;
                            id<MTLComputePipelineState> fp = mfx_finish_pipeline(dst_rgb9e5 ? 1 : 0);
                            if (fp) {
                                struct mfx_finish_args fa = { out_w, out_h, use_sharp, 0.0f };
                                COMPUTE
                                [compute setComputePipelineState:fp];
                                RESET_COMPUTE_CACHE();
                                [compute setTexture:out_tex atIndex:0];
                                [compute setTexture:dst_tex atIndex:1];
                                [compute setBytes:&fa length:sizeof(fa) atIndex:0];
                                [compute dispatchThreadgroups:MTLSizeMake((out_w + 7) / 8, (out_h + 7) / 8, 1)
                                        threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                                [compute memoryBarrierWithScope:MTLBarrierScopeTextures];
                                GPROF_TAG(4);
                                compute_dirty = 0;
                                did_mfx = 1;
                            }
                        }
                    }
                }
                // Bilinear fallback if MetalFX could not run.
                if (!did_mfx) {
                    id<MTLComputePipelineState> pipeline = spatial_upscale_pipeline(dst_rgb9e5);
                    if (!pipeline) { ok = 0; break; }
                    uint32_t sizes[] = { in_w, in_h, out_w, out_h };
                    COMPUTE
                    FLUSH_C_BAR(compute_dirty);
                    [compute setComputePipelineState:pipeline];
                    RESET_COMPUTE_CACHE();
                    [compute setTexture:color_view atIndex:0];
                    [compute setTexture:dst_tex atIndex:1];
                    [compute setBytes:sizes length:sizeof(sizes) atIndex:0];
                    [compute dispatchThreadgroups:MTLSizeMake((out_w + 7) / 8, (out_h + 7) / 8, 1)
                            threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                    [compute memoryBarrierWithScope:MTLBarrierScopeTextures];
                    GPROF_TAG(4);
                    compute_dirty = 0;
                }
                break;
            }
            case K_METALFX_INTERPOLATE: {
                if (len != 14) { ok = 0; break; }
                id<MTLTexture> color_t = o[1] ? OBJ(o[1]) : nil;
                id<MTLTexture> out_t = o[6] ? OBJ(o[6]) : nil;
                if (!color_t || !out_t) { ok = 0; break; }
                int encoded = 0;
#if PALMERA_HAVE_MFX_FG
                if (@available(macOS 26.0, *)) {
                    u64 fg_flags = o[0];
                    int reset_hist = (fg_flags & 1u) != 0;
                    int depth_rev = ((fg_flags >> 1) & 1u) != 0;
                    int ui_comp = ((fg_flags >> 2) & 1u) != 0;
                    id<MTLTexture> prev_t = o[2] ? OBJ(o[2]) : nil;
                    id<MTLTexture> depth_t = o[3] ? OBJ(o[3]) : nil;
                    id<MTLTexture> motion_t = o[4] ? OBJ(o[4]) : nil;
                    id<MTLTexture> ui_t = o[5] ? OBJ(o[5]) : nil;
                    if (mfx_fg_ok && prev_t && depth_t && motion_t
                        && prev_t.width == color_t.width && prev_t.height == color_t.height
                        && prev_t.pixelFormat == color_t.pixelFormat
                        && motion_t.width == depth_t.width && motion_t.height == depth_t.height
                        && out_t.storageMode == MTLStorageModePrivate) {
                        float cmd_mv_sx = as_float(o[7] & 0xffffffffu);
                        float cmd_mv_sy = as_float(o[7] >> 32);
                        id<MTLTexture> use_depth = depth_t;
                        id<MTLTexture> use_motion = motion_t;
                        int d_is_r32f = (depth_t.pixelFormat == MTLPixelFormatR32Float);
                        if ((d_is_r32f || mfx_is_depth_format(depth_t.pixelFormat))
                            && (depth_t.usage & MTLTextureUsageShaderRead) != 0
                            && (motion_t.usage & MTLTextureUsageShaderRead) != 0) {
                            id<MTLComputePipelineState> spso = mfx_fg_snap_pipeline(d_is_r32f);
                            if (spso) {
                                if (!cb_retain) cb_retain = [NSMutableArray new];
                                id<MTLTexture> sd = mfx_ensure_private_tex(
                                    &fg_cmd_depth, &fg_cmd_depth_w, &fg_cmd_depth_h, &fg_cmd_depth_fmt, &fg_cmd_depth_usage,
                                    depth_t.width, depth_t.height, MTLPixelFormatR32Float,
                                    MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite, cb_retain);
                                id<MTLTexture> sm = mfx_ensure_private_tex(
                                    &fg_cmd_motion, &fg_cmd_mv_w, &fg_cmd_mv_h, &fg_cmd_mv_fmt, &fg_cmd_mv_usage,
                                    motion_t.width, motion_t.height, motion_t.pixelFormat,
                                    MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite, cb_retain);
                                if (sd && sm) {
                                    struct fg_snap_args sa = {
                                        (uint32_t)depth_t.width, (uint32_t)depth_t.height,
                                        (uint32_t)depth_t.width, (uint32_t)depth_t.height,
                                        isfinite(cmd_mv_sx) ? cmd_mv_sx : 1.0f,
                                        isfinite(cmd_mv_sy) ? cmd_mv_sy : 1.0f,
                                        depth_rev ? 1u : 0u, 0u,
                                    };
                                    COMPUTE
                                    FLUSH_C_BAR(compute_dirty & 2);
                                    C_PIPE(spso);
                                    RESET_COMPUTE_CACHE();
                                    [compute setTexture:depth_t atIndex:0];
                                    [compute setTexture:motion_t atIndex:1];
                                    [compute setTexture:sd atIndex:2];
                                    [compute setTexture:sm atIndex:3];
                                    C_BYTES(&sa, sizeof(sa), 0);
                                    C_DISP(MTLSizeMake((depth_t.width + 15) / 16, (depth_t.height + 15) / 16, 1), MTLSizeMake(16, 16, 1));
                                    compute_dirty |= 2;
                                    use_depth = sd;
                                    use_motion = sm;
                                }
                            }
                        }
                        MTLPixelFormat uifmt = ui_t ? ui_t.pixelFormat : MTLPixelFormatInvalid;
                        id<MTLFXFrameInterpolator> fg = mfx_get_frame_interpolator(
                            color_t.pixelFormat, use_depth.pixelFormat, use_motion.pixelFormat,
                            uifmt, out_t.pixelFormat,
                            use_depth.width, use_depth.height, out_t.width, out_t.height);
                        if (fg
                            && (color_t.usage & fg.colorTextureUsage) == fg.colorTextureUsage
                            && (use_depth.usage & fg.depthTextureUsage) == fg.depthTextureUsage
                            && (use_motion.usage & fg.motionTextureUsage) == fg.motionTextureUsage
                            && (out_t.usage & fg.outputTextureUsage) == fg.outputTextureUsage
                            && (!ui_t || (ui_t.usage & fg.uiTextureUsage) == fg.uiTextureUsage)) {
                            FLUSH_PRE_MFX();
                            fg.colorTexture = color_t;
                            fg.prevColorTexture = prev_t;
                            fg.depthTexture = use_depth;
                            fg.motionTexture = use_motion;
                            if (ui_t) {
                                fg.uiTexture = ui_t;
                                fg.uiTextureComposited = ui_comp ? YES : NO;
                            } else {
                                fg.uiTexture = nil;
                                fg.uiTextureComposited = NO;
                            }
                            fg.outputTexture = out_t;
                            fg.motionVectorScaleX = as_float(o[7] & 0xffffffffu);
                            fg.motionVectorScaleY = as_float(o[7] >> 32);
                            fg.jitterOffsetX = as_float(o[8] & 0xffffffffu);
                            fg.jitterOffsetY = as_float(o[8] >> 32);
                            float dt = as_float(o[9] & 0xffffffffu);
                            float near_p = as_float(o[9] >> 32);
                            float far_p = as_float(o[10] & 0xffffffffu);
                            float fov = as_float(o[10] >> 32);
                            float aspect = as_float(o[11] & 0xffffffffu);
                            fg.deltaTime = dt > 0.0f ? dt : (1.0f / 30.0f);
                            fg.nearPlane = near_p > 0.0f ? near_p : 0.1f;
                            fg.farPlane = far_p > 0.0f ? far_p : 1000.0f;
                            fg.fieldOfView = fov > 0.0f ? fov : 60.0f;
                            fg.aspectRatio = aspect > 0.0f ? aspect : ((float)out_t.width / (float)out_t.height);
                            fg.shouldResetHistory = reset_hist ? YES : NO;
                            fg.depthReversed = depth_rev ? YES : NO;
                            fg.fence = fence;
                            id<MTLCommandBuffer> mfx_cb = [queue commandBuffer];
                            [fg encodeToCommandBuffer:mfx_cb];
                            fg.colorTexture = nil;
                            fg.prevColorTexture = nil;
                            fg.depthTexture = nil;
                            fg.motionTexture = nil;
                            fg.uiTexture = nil;
                            fg.outputTexture = nil;
                            [mfx_cb addCompletedHandler:^(id<MTLCommandBuffer> done) {
                                (void)fg;
                                if (done.status == MTLCommandBufferStatusError) {
                                    if (error_word) atomic_fetch_add(error_word, 1);
                                    static _Atomic u64 fg_err_said;
                                    if (atomic_fetch_add(&fg_err_said, 1) < 8) {
                                        say_memory("a MetalFX frame interpolator GPU error");
                                        fprintf(stderr, "palmera_metal: MetalFX frame interpolator failed: code %ld, %s\n",
                                                (long)done.error.code, done.error.localizedDescription.UTF8String ?: "?");
                                    }
                                } else if (gpu_word && done.status == MTLCommandBufferStatusCompleted
                                           && done.GPUEndTime > done.GPUStartTime && (done.GPUEndTime - done.GPUStartTime) < 60.0) {
                                    u64 cb_ns = (u64)((done.GPUEndTime - done.GPUStartTime) * 1e9);
                                    atomic_fetch_add(gpu_word, cb_ns);
                                    if (gprof_sb) {
                                        atomic_fetch_add(&gprof_accum[GPROF_CB_WALL_NS], cb_ns);
                                        atomic_fetch_add(&gprof_accum[GPROF_MFX_WALL_NS], cb_ns);
                                    }
                                    if (st_on) stats_note_gpu_span(done.GPUStartTime, done.GPUEndTime);
                                }
                            }];
                            attach_residency(mfx_cb);
                            [mfx_cb commit];
                            sub_cb_committed = 1;
                            st_extra_cbs++;
                            encoded = 1;
                        }
                    }
                }
#endif
                if (!encoded) {
                    if (color_t.pixelFormat == out_t.pixelFormat
                        && color_t.width == out_t.width && color_t.height == out_t.height) {
                        BLIT
                        [blit copyFromTexture:color_t sourceSlice:0 sourceLevel:0
                                 sourceOrigin:MTLOriginMake(0, 0, 0)
                                   sourceSize:MTLSizeMake(color_t.width, color_t.height, 1)
                                    toTexture:out_t destinationSlice:0 destinationLevel:0
                            destinationOrigin:MTLOriginMake(0, 0, 0)];
                    } else {
                        ok = 0;
                    }
                }
                break;
            }
            case K_CLEAR_UAV: {
                if (len != 8) { ok = 0; break; }
                u64 mode = o[0];
                __unsafe_unretained id<MTLComputePipelineState> cp = clear_uav_pipeline(mode);
                if (!cp || !o[1]) break;
                st_cuav++;
                struct clear_uav_args ca = {
                    .v = { (uint32_t)o[5], (uint32_t)(o[5] >> 32), (uint32_t)o[6], (uint32_t)(o[6] >> 32) },
                    .x0 = (uint32_t)o[2],
                    .y0 = (uint32_t)(o[2] >> 32),
                    .w = (uint32_t)o[3],
                    .h = (uint32_t)(o[3] >> 32),
                    .slices = (uint32_t)o[4],
                    .channels = (uint32_t)(o[3] >> 32),
                    .z0 = (uint32_t)(o[4] >> 32),
                    ._pad = 0,
                };
                if (mode == 0) {
                    if (!ca.w) break;
                    COMPUTE
                    FLUSH_C_BAR(compute_dirty & 1);
                    C_PIPE(cp);
                    RESET_COMPUTE_CACHE();
                    C_BUF(OBJ(o[1]), o[2], 0);
                    C_BYTES(&ca, sizeof(ca), 1);
                    C_DISP(MTLSizeMake((ca.w + 63) / 64, 1, 1), MTLSizeMake(64, 1, 1));
                    GPROF_TAG(4);
                    int next_disjoint = 0;
                    if (at + len < a->words) {
                        u64 nh = w[at + len];
                        if ((nh & 0xffff) == K_CLEAR_UAV && ((nh >> 16) & 0xffff) == 8
                            && w[at + len + 1] == 0 && w[at + len + 2] != o[1]) {
                            next_disjoint = 1;
                        }
                    }
                    if (!next_disjoint) {
                        u64 nk_after = peek_after_barriers(w, a->words, at + len);
                        if (kind_ends_compute_unconditionally(nk_after) || nk_after == K_PASS) {
                            compute_dirty |= 1;
                        } else {
                            C_BAR(MTLBarrierScopeBuffers);
                            compute_dirty &= ~1;
                        }
                    }
                } else if (mode <= 10) {
                    if (!ca.w || !ca.h) break;
                    u64 z = (mode >= 4) ? (ca.slices ? ca.slices : 1) : 1;
                    COMPUTE
                    FLUSH_C_BAR(compute_dirty & 2);
                    C_PIPE(cp);
                    RESET_COMPUTE_CACHE();
                    [compute setTexture:OBJ(o[1]) atIndex:0];
                    C_BYTES(&ca, sizeof(ca), 0);
                    if (mode <= 3) {
                        C_DISP(MTLSizeMake((ca.w + 7) / 8, (ca.h + 7) / 8, 1), MTLSizeMake(8, 8, 1));
                    } else {
                        C_DISP(MTLSizeMake((ca.w + 7) / 8, (ca.h + 7) / 8, z), MTLSizeMake(8, 8, 1));
                    }
                    GPROF_TAG(4);
                    int next_disjoint = 0;
                    if (at + len < a->words) {
                        u64 nh = w[at + len];
                        if ((nh & 0xffff) == K_CLEAR_UAV && ((nh >> 16) & 0xffff) == 8
                            && w[at + len + 1] >= 1 && w[at + len + 1] <= 10 && w[at + len + 2] != o[1]) {
                            next_disjoint = 1;
                        }
                    }
                    if (!next_disjoint) {
                        u64 nk_after = peek_after_barriers(w, a->words, at + len);
                        if (kind_ends_compute_unconditionally(nk_after) || nk_after == K_PASS) {
                            compute_dirty |= 2;
                        } else {
                            C_BAR(MTLBarrierScopeTextures);
                            compute_dirty &= ~2;
                        }
                    }
                }
                break;
            }
            case K_EXPAND_RECTS_INDIRECT: {
                if (len < 9 || !render) { ok = 0; break; }
                if (rect_scratch && rect_offs && rect_seen < rect_expands) {
                    u64 rslot = o[0] & 0xffffffffu;
                    if (rslot < 32) cur_vb_set[rslot] = 0;
                    [render setVertexBuffer:rect_scratch
                                     offset:rect_offs[rect_seen++]
                            attributeStride:(o[3] & 0xffffffffu)
                                    atIndex:6 + rslot];
                    rect_expanded_next = 1;
                }
                break;
            }
            case K_RESOLVE: {
                if (len != 7) { ok = 0; break; }
                if (!o[0] || !o[2]) break;
                END_COMPUTE
                END_BLIT
                END_RENDER
                id<MTLTexture> src_t = OBJ(o[0]);
                id<MTLTexture> dst_t = OBJ(o[2]);
                NSUInteger slvl = (NSUInteger)(o[1] & 0xffff), sslc = (NSUInteger)((o[1] >> 16) & 0xffff);
                NSUInteger dlvl = (NSUInteger)(o[3] & 0xffff), dslc = (NSUInteger)((o[3] >> 16) & 0xffff);
                if (slvl >= src_t.mipmapLevelCount || sslc >= src_t.arrayLength
                    || dlvl >= dst_t.mipmapLevelCount || dslc >= dst_t.arrayLength) break;
                NSUInteger sw = src_t.width >> slvl; if (!sw) sw = 1;
                NSUInteger sh = src_t.height >> slvl; if (!sh) sh = 1;
                NSUInteger dw = dst_t.width >> dlvl; if (!dw) dw = 1;
                NSUInteger dh = dst_t.height >> dlvl; if (!dh) dh = 1;
                if (src_t.sampleCount <= 1) {
                    id<MTLTexture> copy_src = src_t;
                    if (src_t.pixelFormat != dst_t.pixelFormat) {
                        if (src_t.usage & MTLTextureUsagePixelFormatView) {
                            id<MTLTexture> v = [src_t newTextureViewWithPixelFormat:dst_t.pixelFormat];
                            if (!v) break;
                            if (!cb_retain) cb_retain = [NSMutableArray new];
                            [cb_retain addObject:v];
                            copy_src = v;
                        } else {
                            break;
                        }
                    }
                    NSUInteger cw = sw < dw ? sw : dw, ch = sh < dh ? sh : dh;
                    BLIT
                    [blit copyFromTexture:copy_src sourceSlice:sslc sourceLevel:slvl
                             sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(cw, ch, 1)
                                toTexture:dst_t destinationSlice:dslc destinationLevel:dlvl
                        destinationOrigin:MTLOriginMake(0, 0, 0)];
                    GPROF_TAG(2);
                    break;
                }
                if (dst_t.sampleCount != 1 || !(src_t.usage & MTLTextureUsageRenderTarget)) break;
                MTLPixelFormat fmt = o[4] ? (MTLPixelFormat)o[4] : src_t.pixelFormat;
                id<MTLTexture> src_v = src_t;
                if (src_t.pixelFormat != fmt && (src_t.usage & MTLTextureUsagePixelFormatView)) {
                    id<MTLTexture> v = [src_t newTextureViewWithPixelFormat:fmt];
                    if (v) {
                        if (!cb_retain) cb_retain = [NSMutableArray new];
                        [cb_retain addObject:v];
                        src_v = v;
                    } else {
                        fmt = src_t.pixelFormat;
                    }
                } else {
                    fmt = src_t.pixelFormat;
                }
                id<MTLTexture> tmp_t = nil;
                id<MTLTexture> blit_src = nil;
                id<MTLTexture> target_dst = dst_t;
                NSUInteger target_lvl = dlvl, target_slc = dslc;
                int direct_ok = ((dst_t.usage & MTLTextureUsageRenderTarget) != 0) && (sw == dw && sh == dh);
                if (direct_ok && dst_t.pixelFormat != fmt) {
                    if (dst_t.usage & MTLTextureUsagePixelFormatView) {
                        id<MTLTexture> v = [dst_t newTextureViewWithPixelFormat:fmt];
                        if (v) {
                            if (!cb_retain) cb_retain = [NSMutableArray new];
                            [cb_retain addObject:v];
                            target_dst = v;
                        } else {
                            direct_ok = 0;
                        }
                    } else {
                        direct_ok = 0;
                    }
                }
                if (!direct_ok) {
                    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt
                                                                                                  width:sw height:sh mipmapped:NO];
                    td.storageMode = MTLStorageModePrivate;
                    td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead
                        | (dst_t.pixelFormat != fmt ? MTLTextureUsagePixelFormatView : 0);
                    td.hazardTrackingMode = MTLHazardTrackingModeUntracked;
                    tmp_t = [device newTextureWithDescriptor:td];
                    if (!tmp_t) break;
                    blit_src = tmp_t;
                    if (dst_t.pixelFormat != fmt) {
                        id<MTLTexture> v = [tmp_t newTextureViewWithPixelFormat:dst_t.pixelFormat];
                        if (!v) break;
                        blit_src = v;
                    }
                    if (!cb_retain) cb_retain = [NSMutableArray new];
                    [cb_retain addObject:tmp_t];
                    if (blit_src != tmp_t) [cb_retain addObject:blit_src];
                    target_dst = tmp_t;
                    target_lvl = 0;
                    target_slc = 0;
                }
                MTLRenderPassDescriptor *rpd = [MTLRenderPassDescriptor renderPassDescriptor];
                if (o[5] & 1) {
                    rpd.depthAttachment.texture = src_v;
                    rpd.depthAttachment.level = slvl;
                    rpd.depthAttachment.slice = sslc;
                    rpd.depthAttachment.loadAction = MTLLoadActionLoad;
                    rpd.depthAttachment.resolveTexture = target_dst;
                    rpd.depthAttachment.resolveLevel = target_lvl;
                    rpd.depthAttachment.resolveSlice = target_slc;
                    rpd.depthAttachment.depthResolveFilter = MTLMultisampleDepthResolveFilterSample0;
                    rpd.depthAttachment.storeAction = MTLStoreActionStoreAndMultisampleResolve;
                } else {
                    rpd.colorAttachments[0].texture = src_v;
                    rpd.colorAttachments[0].level = slvl;
                    rpd.colorAttachments[0].slice = sslc;
                    rpd.colorAttachments[0].loadAction = MTLLoadActionLoad;
                    rpd.colorAttachments[0].resolveTexture = target_dst;
                    rpd.colorAttachments[0].resolveLevel = target_lvl;
                    rpd.colorAttachments[0].resolveSlice = target_slc;
                    rpd.colorAttachments[0].storeAction = MTLStoreActionStoreAndMultisampleResolve;
                }
                if (gprof_sb && gprof_nsamp + 4 <= GPROF_MAX_SAMPLES && gprof_rc < GPROF_MAX_RECS) {
                    rpd.sampleBufferAttachments[0].sampleBuffer = gprof_sb;
                    rpd.sampleBufferAttachments[0].startOfVertexSampleIndex = (NSUInteger)gprof_nsamp;
                    rpd.sampleBufferAttachments[0].endOfVertexSampleIndex = (NSUInteger)(gprof_nsamp + 1);
                    rpd.sampleBufferAttachments[0].startOfFragmentSampleIndex = (NSUInteger)(gprof_nsamp + 2);
                    rpd.sampleBufferAttachments[0].endOfFragmentSampleIndex = (NSUInteger)(gprof_nsamp + 3);
                    gprof_recs[gprof_rc++] = (struct gprof_rec){
                        .kind = 1, .flags = (uint16_t)(o[5] & 1),
                        .s0 = (uint16_t)gprof_nsamp, .s1 = (uint16_t)(gprof_nsamp + 1),
                        .s2 = (uint16_t)(gprof_nsamp + 2), .s3 = (uint16_t)(gprof_nsamp + 3),
                        .rw = (uint16_t)sw, .rh = (uint16_t)sh,
                    };
                    gprof_nsamp += 4;
                }
                id<MTLRenderCommandEncoder> renc = [commands renderCommandEncoderWithDescriptor:rpd];
                if (!renc) { ok = 0; break; }
                [renc waitForFence:fence beforeStages:ALL_RENDER];
                wait_rfences_render(renc, ALL_RENDER);
                [renc updateFence:fence afterStages:ALL_RENDER];
                [renc endEncoding];
                clear_rfences();
                st_renc++;
                cb_encoded = 1;
                if (blit_src) {
                    NSUInteger cw = sw < dw ? sw : dw, ch = sh < dh ? sh : dh;
                    BLIT
                    [blit copyFromTexture:blit_src sourceSlice:0 sourceLevel:0
                             sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(cw, ch, 1)
                                toTexture:dst_t destinationSlice:dslc destinationLevel:dlvl
                        destinationOrigin:MTLOriginMake(0, 0, 0)];
                    GPROF_TAG(2);
                }
                break;
            }
            default:
                ok = 0;
            }
            if (!ok) break;
            at += len;
        }
        END_COMPUTE
        END_BLIT
        END_RENDER
#undef C_PIPE
#undef C_BUF
#undef C_BOFF
#undef C_BYTES
#undef C_DISP
#undef C_DISP_IND
#undef C_BAR
#undef FLUSH_C_BAR
#undef R_PIPE
#undef R_DEPTH
#undef R_BAR
#undef R_VBUF
#undef R_VBOFF
#undef R_VBUFS
#undef R_FBUF
#undef R_FBOFF
#undef R_MBUF
#undef R_MBOFF
#undef R_OBUF
#undef R_OBOFF
#undef R_DRAW
#undef R_DRAWI
#undef R_DRAW_IND
#undef R_DRAWI_IND
#undef R_MESH
#undef R_MESH_IND
#undef NOTE_FG_DRAW
#undef GPROF_CPIPE
#undef GPROF_TAG
#undef RESET_COMPUTE_CACHE
#undef RESET_RENDER_CACHE
#undef END_COMPUTE
#undef END_BLIT
#undef END_RENDER
#undef FLUSH_PRE_MFX
#undef FLUSH_RESIDENCY
#undef COMPUTE
#undef BLIT
        if (!ok) {
            if (fg_fallback_enabled) {
                fg_reset_fallback_frame();
                atomic_store_explicit(&fg_snap_valid, 0, memory_order_release);
            }
            if (!sub_cb_committed) {
                rfence_count = saved_rfence_count;
                render_barrier_pending = saved_render_barrier;
                render_frag_barrier_pending = saved_render_frag_barrier;
                rgroup_att_n = saved_rgroup_att_n;
            }
            if (gprof_slot >= 0) atomic_store(&gprof_ring_busy[gprof_slot], 0);
            a->bad = at;
            pthread_mutex_unlock(&submit_lock);
            return 0;
        }
        if (__builtin_expect(fg_fallback_enabled, 0))
            atomic_store_explicit(&fg_fallback_ready, !fg_temporal_seen && fg_find_targets(nil) != NULL, memory_order_release);
        commit_residency_added(st_on, &st_rcom, &st_rcom_ns);
        commit_residency_fg();
        if (st_on) {
            gstats.cbs += 1 + st_extra_cbs;
            gstats.words += a->words;
            gstats.tlab_bytes += tlab_used;
            gstats.compute_enc += st_cenc;
            gstats.render_enc += st_renc;
            gstats.render_pipelined += st_rpipe;
            gstats.render_parallel += st_rpar;
            gstats.render_merged += st_rmerge;
            gstats.blit_enc += st_benc;
            gstats.dispatches += st_disp;
            gstats.draws += st_draw;
            gstats.mesh_draws += st_mesh;
            gstats.ind_c_batches += st_icb;
            gstats.ind_c_calls += st_icc;
            gstats.ind_c_u1 += st_icu1;
            gstats.ind_r_batches += st_irb;
            gstats.ind_r_calls += st_irc;
            gstats.barriers_c += st_bc;
            gstats.barriers_c_imp += st_bc_imp;
            gstats.barriers_c_narrow += st_bc_narrow;
            gstats.barriers_c_skip += st_bc_skip;
            gstats.barriers_r += st_br;
            gstats.sync_depth += st_sdepth;
            gstats.clear_uav += st_cuav;
            gstats.res_commits += st_rcom;
            gstats.res_commit_ns += st_rcom_ns;
            gstats.enc_cpu_ns += now_ns() - st_enc_t0;
        }
        u64 serial = ++last_serial;
        if (scratch_slot >= 0) { scratch_serial[scratch_slot] = serial; scratch_frame[scratch_slot] = present_frame_seq; }
        if (tlab_slot >= 0) { tlab_serial[tlab_slot] = serial; tlab_frame[tlab_slot] = present_frame_seq; }
        if (rect_slot >= 0) { rect_ring_serial[rect_slot] = serial; rect_ring_frame[rect_slot] = present_frame_seq; }
        if (depth_slot >= 0) { depth_ring_serial[depth_slot] = serial; depth_ring_frame[depth_slot] = present_frame_seq; }
        struct gprof_rec *recs_heap = NULL;
        if (gprof_sb && gprof_rc > 0 && gprof_nsamp > 0) {
            recs_heap = malloc(gprof_rc * sizeof(struct gprof_rec));
            if (recs_heap) memcpy(recs_heap, gprof_recs, gprof_rc * sizeof(struct gprof_rec));
        }
        if (gprof_slot >= 0 && !recs_heap) {
            atomic_store(&gprof_ring_busy[gprof_slot], 0);
            gprof_slot = -1;
            gprof_sb = nil;
        }
        u64 recs_count = recs_heap ? gprof_rc : 0;
        u64 nsamp_cap = recs_heap ? gprof_nsamp : 0;
        double committed = CACurrentMediaTime(), prev_committed = last_commit_at;
        last_commit_at = committed;
        [commands encodeSignalEvent:event value:serial];
        [commands addCompletedHandler:^(id<MTLCommandBuffer> done) {
            // Keep pooled scratch, TLAB, rect-expand, depth-sync, and transient view objects alive until the GPU finishes.
            if (scratch && done.status == MTLCommandBufferStatusCompleted) {
                const uint32_t *hdr = (const uint32_t *)scratch.contents;
                uint32_t cuts = hdr[1], m2d = hdr[2];
                if (cuts) {
                    atomic_fetch_add(&gstats_ind_budget_cuts, cuts);
                    static _Atomic u64 cut_warn;
                    if (atomic_fetch_add(&cut_warn, 1) < 4) {
                        fprintf(stderr, "palmera_metal: indirect clamp budget cut %u record(s) in serial %llu (used=%u)\n",
                                cuts, serial, hdr[0]);
                    }
                }
                if (m2d) {
                    atomic_fetch_add(&gstats_ind_mesh_2d, m2d);
                    static _Atomic u64 m2d_warn;
                    if (atomic_fetch_add(&m2d_warn, 1) < 4) {
                        fprintf(stderr, "palmera_metal: indirect mesh dispatch had non-1 y/z in %u record(s) (clamped 1D)\n", m2d);
                    }
                }
            }
            (void)scratch;
            (void)tlab;
            (void)rect_scratch;
            (void)depth_scratch;
            (void)cb_retain;
            if (done.status == MTLCommandBufferStatusError && error_word) {
                atomic_fetch_add(error_word, 1);
                report_error(done, serial);
            }
            if (gpu_word && done.status == MTLCommandBufferStatusCompleted
                && done.GPUEndTime > done.GPUStartTime && (done.GPUEndTime - done.GPUStartTime) < 60.0) {
                u64 cb_ns = (u64)((done.GPUEndTime - done.GPUStartTime) * 1e9);
                atomic_fetch_add(gpu_word, cb_ns);
                if (gprof_sb && recs_heap) atomic_fetch_add(&gprof_accum[GPROF_CB_WALL_NS], cb_ns);
                if (st_on) note_gpu_gap(done, "serial", serial, committed, prev_committed);
            }
            if (gprof_sb && recs_heap) {
                if (done.status == MTLCommandBufferStatusCompleted && nsamp_cap > 0) {
                    NSData *resolved = [gprof_sb resolveCounterRange:NSMakeRange(0, (NSUInteger)nsamp_cap)];
                    if (resolved && resolved.length >= nsamp_cap * sizeof(MTLCounterResultTimestamp)) {
                        const MTLCounterResultTimestamp *ts = (const MTLCounterResultTimestamp *)resolved.bytes;
                        u64 loc[GPROF_BUCKETS] = {0};
                        struct gprof_chot lchot[256];
                        struct gprof_rhot lrhot[32];
                        u64 lcn = 0, lrn = 0;
                        for (u64 ri = 0; ri < recs_count; ri++) {
                            struct gprof_rec rec = recs_heap[ri];
                            if (rec.kind == 0) {
                                u64 a0 = ts[rec.s0].timestamp, a1 = ts[rec.s1].timestamp;
                                if (a0 != 0 && a1 != 0 && a0 != MTLCounterErrorValue && a1 != MTLCounterErrorValue
                                    && a0 >= gprof_min_ts && a1 >= a0) {
                                    u64 dt = a1 - a0;
                                    int b = GPROF_COMP_AUX;
                                    if ((rec.flags & 3) == 3) b = GPROF_COMP_MIX;
                                    else if (rec.flags & 1) b = GPROF_COMP_TITLE;
                                    else if (rec.flags & 2) b = GPROF_COMP_CLAMP;
                                    loc[b] += dt;
                                    if (rec.cpipe) {
                                        u64 found = lcn;
                                        for (u64 ci = 0; ci < lcn; ci++) if (lchot[ci].cpipe == rec.cpipe) { found = ci; break; }
                                        if (found < lcn) { lchot[found].ticks += dt; lchot[found].encs++; }
                                        else if (lcn < 256) lchot[lcn++] = (struct gprof_chot){ rec.cpipe, dt, 1 };
                                    }
                                }
                            } else if (rec.kind == 1) {
                                u64 v0 = ts[rec.s0].timestamp, v1 = ts[rec.s1].timestamp;
                                u64 f0 = ts[rec.s2].timestamp, f1 = ts[rec.s3].timestamp;
                                int v_ok = (v0 != 0 && v1 != 0 && v0 != MTLCounterErrorValue && v1 != MTLCounterErrorValue
                                            && v0 >= gprof_min_ts && v1 >= v0);
                                int f_ok = (f0 != 0 && f1 != 0 && f0 != MTLCounterErrorValue && f1 != MTLCounterErrorValue
                                            && f0 >= gprof_min_ts && f1 >= f0);
                                if (v_ok) loc[GPROF_REND_VTX] += (v1 - v0);
                                if (f_ok) loc[GPROF_REND_FRAG] += (f1 - f0);
                                u64 span = 0;
                                if (v_ok && f_ok) {
                                    u64 lo = v0 < f0 ? v0 : f0;
                                    u64 hi = v1 > f1 ? v1 : f1;
                                    if (hi >= lo) span = hi - lo;
                                } else if (v_ok) span = v1 - v0;
                                else if (f_ok) span = f1 - f0;
                                uint16_t d_only = (uint16_t)(rec.flags & 1);
                                loc[d_only ? GPROF_REND_DEPTH : GPROF_REND_COLOR] += span;
                                if (span && rec.rw && rec.rh) {
                                    u64 found = lrn;
                                    for (u64 ri2 = 0; ri2 < lrn; ri2++) {
                                        if (lrhot[ri2].w == rec.rw && lrhot[ri2].h == rec.rh && lrhot[ri2].depth_only == d_only) {
                                            found = ri2; break;
                                        }
                                    }
                                    if (found < lrn) { lrhot[found].ticks += span; lrhot[found].encs++; }
                                    else if (lrn < 32) lrhot[lrn++] = (struct gprof_rhot){ rec.rw, rec.rh, d_only, span, 1 };
                                }
                            } else if (rec.kind == 2) {
                                u64 a0 = ts[rec.s0].timestamp, a1 = ts[rec.s1].timestamp;
                                if (a0 != 0 && a1 != 0 && a0 != MTLCounterErrorValue && a1 != MTLCounterErrorValue
                                    && a0 >= gprof_min_ts && a1 >= a0) {
                                    loc[(rec.flags & 1) ? GPROF_BLIT_SDEPTH : GPROF_BLIT_OTHER] += (a1 - a0);
                                }
                            }
                        }
                        for (int b = 0; b < GPROF_CB_WALL_NS; b++) {
                            if (loc[b]) atomic_fetch_add(&gprof_accum[b], loc[b]);
                        }
                        if (lcn || lrn) {
                            os_unfair_lock_lock(&gprof_hot_lock);
                            for (u64 ci = 0; ci < lcn; ci++) {
                                u64 f2 = gprof_chot_n;
                                for (u64 g = 0; g < gprof_chot_n; g++) if (gprof_chot_tab[g].cpipe == lchot[ci].cpipe) { f2 = g; break; }
                                if (f2 < gprof_chot_n) { gprof_chot_tab[f2].ticks += lchot[ci].ticks; gprof_chot_tab[f2].encs += lchot[ci].encs; }
                                else if (gprof_chot_n < 512) gprof_chot_tab[gprof_chot_n++] = lchot[ci];
                            }
                            for (u64 ri2 = 0; ri2 < lrn; ri2++) {
                                u64 f2 = gprof_rhot_n;
                                for (u64 g = 0; g < gprof_rhot_n; g++) {
                                    if (gprof_rhot_tab[g].w == lrhot[ri2].w && gprof_rhot_tab[g].h == lrhot[ri2].h && gprof_rhot_tab[g].depth_only == lrhot[ri2].depth_only) {
                                        f2 = g; break;
                                    }
                                }
                                if (f2 < gprof_rhot_n) { gprof_rhot_tab[f2].ticks += lrhot[ri2].ticks; gprof_rhot_tab[f2].encs += lrhot[ri2].encs; }
                                else if (gprof_rhot_n < 64) gprof_rhot_tab[gprof_rhot_n++] = lrhot[ri2];
                            }
                            os_unfair_lock_unlock(&gprof_hot_lock);
                        }
                    }
                }
                free(recs_heap);
                if (gprof_slot >= 0) atomic_store(&gprof_ring_busy[gprof_slot], 0);
            }
            if (!completion_word) return;
            u64 seen = atomic_load(completion_word);
            while (seen < serial && !atomic_compare_exchange_weak(completion_word, &seen, serial)) {}
        }];
        attach_residency(commands);
        u64 sub_pre_commit_ns = sub_enter_ns ? now_ns() : 0;
        [commands commit];
        if (sub_enter_ns) {
            u64 sub_done_ns = now_ns();
            u64 sub_tot = sub_done_ns - sub_enter_ns;
            if (sub_tot >= 50000000ull) {
                fprintf(stderr,
                        "palmera_metal: slow_submit serial=%llu total=%.1fms (lock=%.1fms enc=%.1fms res=%.1fms commit=%.1fms words=%llu)\n",
                        serial, sub_tot * 1e-6, (sub_locked_ns - sub_enter_ns) * 1e-6,
                        (sub_pre_commit_ns - sub_locked_ns) * 1e-6, st_rcom_ns * 1e-6,
                        (sub_done_ns - sub_pre_commit_ns) * 1e-6, a->words);
            }
        }
        pthread_mutex_unlock(&submit_lock);
        a->serial = serial;
        a->ok = 1;
    }
    return 0;
}

// 8: waits until the GPU has finished serial `serial` or `timeout_ms` passed;
// `done` is the last serial finished.
struct wait_args { u64 serial, timeout_ms, done; };
static NTSTATUS wait_serial(void *p)
{
    struct wait_args *a = p;
    @autoreleasepool {
        [event waitUntilSignaledValue:a->serial timeoutMS:a->timeout_ms];
        a->done = event.signaledValue;
    }
    return 0;
}

// Private texture heap pools: separate render/depth targets (16 MiB heaps for
// large RTs, 4 MiB heaps for <= 512 KiB RTs like shadow maps) from streamed
// textures (8 MiB heaps for <= 8 MiB, 4 MiB heaps for <= 512 KiB). Allocations
// larger than their pool's heap size stay standalone so one small texture can
// never pin an oversized 16–64 MiB heap after the large texture is freed.
static NSMutableArray<id<MTLHeap>> *tex_heaps;
static NSMutableArray<id<MTLHeap>> *tex_heaps_small;
static NSMutableArray<id<MTLHeap>> *rt_heaps;
static NSMutableArray<id<MTLHeap>> *rt_heaps_small;
static NSMutableArray<id<MTLHeap>> *buf_heaps;
static os_unfair_lock tex_heap_lock = OS_UNFAIR_LOCK_INIT;
static os_unfair_lock buf_heap_lock = OS_UNFAIR_LOCK_INIT;
static const NSUInteger TEX_HEAP_BYTES = 8ull << 20;
static const NSUInteger TEX_SMALL_HEAP_BYTES = 4ull << 20;
static const NSUInteger TEX_SMALL_MAX_ALLOC = 512ull << 10;
static const NSUInteger RT_HEAP_BYTES = 16ull << 20;

static void prune_heap_pool_locked(NSMutableArray<id<MTLHeap>> *pool, NSUInteger keep, _Atomic u64 *cnt_p, _Atomic u64 *bytes_p)
{
    if (!pool || pool.count <= keep) return;
    for (NSInteger k = (NSInteger)pool.count - 1; k >= 0 && pool.count > keep; k--) {
        id<MTLHeap> eh = pool[(NSUInteger)k];
        if (eh.usedSize == 0) {
            u64 sz = (u64)eh.allocatedSize;
            atomic_fetch_sub(cnt_p, 1);
            atomic_fetch_sub(bytes_p, sz);
            os_unfair_lock_lock(&residency_lock);
            [residency removeAllocation:eh];
            residency_removed++;
            residency_removed_bytes += sz;
            os_unfair_lock_unlock(&residency_lock);
            [pool removeObjectAtIndex:(NSUInteger)k];
        }
    }
}

static void tex_heap_used_bytes(u64 *th_out, u64 *rh_out)
{
    u64 th = 0, rh = 0;
    os_unfair_lock_lock(&tex_heap_lock);
    for (id<MTLHeap> h in tex_heaps) th += (u64)h.usedSize;
    for (id<MTLHeap> h in tex_heaps_small) th += (u64)h.usedSize;
    for (id<MTLHeap> h in rt_heaps) rh += (u64)h.usedSize;
    for (id<MTLHeap> h in rt_heaps_small) rh += (u64)h.usedSize;
    os_unfair_lock_unlock(&tex_heap_lock);
    *th_out = th;
    *rh_out = rh;
}

static void prune_empty_tex_heaps(void)
{
    int low = low_ram_mode();
    os_unfair_lock_lock(&tex_heap_lock);
    prune_heap_pool_locked(tex_heaps, low ? 0 : 1, &res_th_cnt, &res_th_bytes);
    prune_heap_pool_locked(tex_heaps_small, 0, &res_th_cnt, &res_th_bytes);
    prune_heap_pool_locked(rt_heaps, low ? 0 : 1, &res_rh_cnt, &res_rh_bytes);
    prune_heap_pool_locked(rt_heaps_small, 0, &res_rh_cnt, &res_rh_bytes);
    os_unfair_lock_unlock(&tex_heap_lock);
    os_unfair_lock_lock(&buf_heap_lock);
    prune_heap_pool_locked(buf_heaps, 0, &res_bh_cnt, &res_bh_bytes);
    os_unfair_lock_unlock(&buf_heap_lock);
}

static id<MTLTexture> alloc_private_texture(MTLTextureDescriptor *d)
{
    MTLSizeAndAlign sa = [device heapTextureSizeAndAlignWithDescriptor:d];
    int is_rt = (d.usage & MTLTextureUsageRenderTarget) != 0;
    int is_small = sa.size <= TEX_SMALL_MAX_ALLOC;
    int low = low_ram_mode();
    NSUInteger small_sz = low ? (2ull << 20) : TEX_SMALL_HEAP_BYTES;
    NSUInteger tex_sz = low ? (4ull << 20) : TEX_HEAP_BYTES;
    NSUInteger rt_sz = low ? (8ull << 20) : RT_HEAP_BYTES;
    NSUInteger heap_bytes = is_small ? small_sz : (is_rt ? rt_sz : tex_sz);
    // Allocations larger than their pool's heap size stay standalone: identical
    // 1 residency allocation, zero heap fragmentation, immediate VRAM return.
    if (sa.size == 0 || sa.size > heap_bytes) return nil;
    os_unfair_lock_lock(&tex_heap_lock);
    if (!tex_heaps) tex_heaps = [NSMutableArray new];
    if (!tex_heaps_small) tex_heaps_small = [NSMutableArray new];
    if (!rt_heaps) rt_heaps = [NSMutableArray new];
    if (!rt_heaps_small) rt_heaps_small = [NSMutableArray new];
    NSMutableArray<id<MTLHeap>> *pool = is_rt
        ? (is_small ? rt_heaps_small : rt_heaps)
        : (is_small ? tex_heaps_small : tex_heaps);
    id<MTLTexture> t = nil;
    NSUInteger count = pool.count;
    // First-fit from oldest heap so long-lived textures pack into early heaps
    // and newer heaps empty out cleanly after loading bursts.
    for (NSUInteger k = 0; k < count; k++) {
        id<MTLHeap> h = pool[k];
        if ([h maxAvailableSizeWithAlignment:sa.align] >= sa.size) {
            t = [h newTextureWithDescriptor:d];
            if (t) break;
        }
    }
    if (!t) {
        NSUInteger keep = low_ram_mode() ? 0 : (is_small ? 0 : 1);
        prune_heap_pool_locked(pool, keep, is_rt ? &res_rh_cnt : &res_th_cnt, is_rt ? &res_rh_bytes : &res_th_bytes);
        MTLHeapDescriptor *hd = [MTLHeapDescriptor new];
        hd.type = MTLHeapTypeAutomatic;
        hd.storageMode = MTLStorageModePrivate;
        hd.cpuCacheMode = MTLCPUCacheModeDefaultCache;
        hd.hazardTrackingMode = MTLHazardTrackingModeUntracked;
        hd.size = heap_bytes;
        id<MTLHeap> h = [device newHeapWithDescriptor:hd];
        if (h) {
            make_resident(h);
            if (is_rt) {
                atomic_fetch_add(&res_rh_cnt, 1);
                atomic_fetch_add(&res_rh_bytes, (u64)h.allocatedSize);
            } else {
                atomic_fetch_add(&res_th_cnt, 1);
                atomic_fetch_add(&res_th_bytes, (u64)h.allocatedSize);
            }
            [pool addObject:h];
            t = [h newTextureWithDescriptor:d];
        }
    }
    os_unfair_lock_unlock(&tex_heap_lock);
    return t;
}

// 9: a texture, made resident. `usage` and `storage` are MTLTextureUsage and
// MTLStorageMode values; `resource_id` is its gpuResourceID for heap entries.
struct texture_args { u64 type, format, width, height, depth, layers, levels, samples, usage, storage, ok, handle, resource_id; };

static NTSTATUS make_texture(void *p)
{
    struct texture_args *a = p;
    @autoreleasepool {
        MTLTextureDescriptor *d = [MTLTextureDescriptor new];
        d.textureType = (MTLTextureType)a->type;
        d.pixelFormat = (MTLPixelFormat)a->format;
        d.width = a->width;
        d.height = a->height;
        d.depth = a->depth ? a->depth : 1;
        d.arrayLength = a->layers ? a->layers : 1;
        d.mipmapLevelCount = a->levels ? a->levels : 1;
        d.sampleCount = a->samples ? a->samples : 1;
        d.usage = (MTLTextureUsage)a->usage;
        d.storageMode = (MTLStorageMode)a->storage;
        d.cpuCacheMode = MTLCPUCacheModeDefaultCache;
        d.hazardTrackingMode = MTLHazardTrackingModeUntracked;
        id<MTLTexture> t = nil;
        int pooled = 0;
        // Keep small/medium private textures in pooled heaps by default (avoiding
        // 40k+ individual residency-set allocations that inflate enc_cpu/present_ms),
        // while large standalone textures live in residency_recent (`make_resident_wrap`).
        // Set PALMERA_METAL_TEX_HEAPS=0 to allocate every private texture standalone.
        static int tex_heaps_on = -1;
        if (tex_heaps_on < 0) {
            const char *v = getenv("PALMERA_METAL_TEX_HEAPS");
            tex_heaps_on = !(v && strcmp(v, "0") == 0);
        }
        if (a->storage == MTLStorageModePrivate && tex_heaps_on) {
            t = alloc_private_texture(d);
            pooled = (t != nil);
        }
        if (!t) t = [device newTextureWithDescriptor:d];
        if (!t) return 0;
        if (!pooled) {
            make_resident_wrap(t);
            atomic_fetch_add(&res_stex_cnt, 1);
            atomic_fetch_add(&res_stex_bytes, (u64)t.allocatedSize);
        }
        a->resource_id = t.gpuResourceID._impl;
        a->handle = hand_out(t);
        a->ok = 1;
    }
    return 0;
}

// 10: a sampler that heaps can hold. Filters, address modes and the compare
// function are MTLSampler* values; LOD clamps are float bits.
struct sampler_args { u64 min, mag, mip, u, v, w, compare, anisotropy, lod_min, lod_max, border, normalized, ok, handle, resource_id; };
static NTSTATUS make_sampler(void *p)
{
    struct sampler_args *a = p;
    @autoreleasepool {
        MTLSamplerDescriptor *d = [MTLSamplerDescriptor new];
        d.minFilter = (MTLSamplerMinMagFilter)a->min;
        d.magFilter = (MTLSamplerMinMagFilter)a->mag;
        d.mipFilter = (MTLSamplerMipFilter)a->mip;
        d.sAddressMode = (MTLSamplerAddressMode)a->u;
        d.tAddressMode = (MTLSamplerAddressMode)a->v;
        d.rAddressMode = (MTLSamplerAddressMode)a->w;
        d.compareFunction = (MTLCompareFunction)a->compare;
        d.maxAnisotropy = a->anisotropy ? a->anisotropy : 1;
        float lod_min, lod_max;
        uint32_t bits = (uint32_t)a->lod_min;
        memcpy(&lod_min, &bits, 4);
        bits = (uint32_t)a->lod_max;
        memcpy(&lod_max, &bits, 4);
        d.lodMinClamp = lod_min;
        d.lodMaxClamp = lod_max;
        d.borderColor = (MTLSamplerBorderColor)a->border;
        d.normalizedCoordinates = a->normalized != 0;
        d.supportArgumentBuffers = YES;
        id<MTLSamplerState> s = [device newSamplerStateWithDescriptor:d];
        if (!s) return 0;
        a->resource_id = s.gpuResourceID._impl;
        a->handle = hand_out(s);
        a->ok = 1;
    }
    return 0;
}

// 11: copies bytes between PE memory and a region of a shared texture on the
// CPU: `write` 1 uploads from `memory`, 0 reads into it. For tests and shots;
// the GPU must not be using the texture.
struct region_args { u64 texture, write, level, slice, x, y, z, width, height, depth, memory, row_bytes, image_bytes, ok; };
static NTSTATUS texture_region(void *p)
{
    struct region_args *a = p;
    @autoreleasepool {
        id<MTLTexture> t = OBJ(a->texture);
        MTLRegion r = MTLRegionMake3D(a->x, a->y, a->z, a->width, a->height, a->depth ? a->depth : 1);
        if (a->write)
            [t replaceRegion:r mipmapLevel:a->level slice:a->slice withBytes:(const void *)(uintptr_t)a->memory
                 bytesPerRow:a->row_bytes bytesPerImage:a->image_bytes];
        else
            [t getBytes:(void *)(uintptr_t)a->memory bytesPerRow:a->row_bytes bytesPerImage:a->image_bytes
                fromRegion:r mipmapLevel:a->level slice:a->slice];
        a->ok = 1;
    }
    return 0;
}

// 14: a view of a texture in another format, type, range of levels and
// slices, or channel order (`swizzle`: MTLTextureSwizzle red, green, blue,
// alpha in bytes 0-3; 0 keeps the identity).
struct view_args { u64 texture, format, type, level, levels, slice, slices, swizzle, ok, handle, resource_id; };
static NTSTATUS make_view(void *p)
{
    struct view_args *a = p;
    @autoreleasepool {
        id<MTLTexture> t = OBJ(a->texture);
        MTLTextureSwizzleChannels s = MTLTextureSwizzleChannelsDefault;
        if (a->swizzle)
            s = MTLTextureSwizzleChannelsMake(a->swizzle & 0xff, a->swizzle >> 8 & 0xff, a->swizzle >> 16 & 0xff, a->swizzle >> 24 & 0xff);
        id<MTLTexture> v = [t newTextureViewWithPixelFormat:(MTLPixelFormat)a->format textureType:(MTLTextureType)a->type
                                                     levels:NSMakeRange(a->level, a->levels)
                                                     slices:NSMakeRange(a->slice, a->slices)
                                                    swizzle:s];
        if (!v) return 0;
        a->resource_id = v.gpuResourceID._impl;
        a->handle = hand_out(v);
        a->ok = 1;
    }
    return 0;
}

// 15: a typed buffer view: a texture buffer of `width` texels of `format`
// over `buffer` from byte `offset` (16-byte aligned), read and written by
// shaders. The converter takes a typed view's heap entry as {address,
// the texture buffer's resource id, length}; it applies no element offset
// of its own, so the view starts where the title's does.
struct buffer_view_args { u64 buffer, offset, width, format, bytes_per_texel, ok, handle, resource_id; };
static NTSTATUS make_buffer_view(void *p)
{
    struct buffer_view_args *a = p;
    @autoreleasepool {
        id<MTLBuffer> b = OBJ(a->buffer);
        MTLTextureUsage usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
        switch (a->format) {
        // Non-writable Metal pixel formats (A8, sRGB, packed 16-bit, RGB9E5):
        // requesting ShaderWrite makes newTextureWithDescriptor return nil.
        case 1: case 11: case 31: case 40: case 41: case 42: case 43: case 71: case 81: case 93:
            usage = MTLTextureUsageShaderRead;
            break;
        default:
            break;
        }
        MTLTextureDescriptor *d = [MTLTextureDescriptor textureBufferDescriptorWithPixelFormat:(MTLPixelFormat)a->format
                                                                                         width:a->width
                                                                               resourceOptions:b.resourceOptions
                                                                                         usage:usage];
        id<MTLTexture> t = [b newTextureWithDescriptor:d offset:a->offset bytesPerRow:a->width * a->bytes_per_texel];
        if (!t && (usage & MTLTextureUsageShaderWrite)) {
            d.usage = MTLTextureUsageShaderRead;
            t = [b newTextureWithDescriptor:d offset:a->offset bytesPerRow:a->width * a->bytes_per_texel];
        }
        if (!t) return 0;
        a->resource_id = t.gpuResourceID._impl;
        a->handle = hand_out(t);
        a->ok = 1;
    }
    return 0;
}

// Shared buffer heap pool for PhysicalHeap/staging sections <= 8 MiB (64 KiB
// aligned), keeping the residency set small while oversized allocations stay
// standalone with zero fragmentation.
static const NSUInteger BUF_HEAP_BYTES = 8ull << 20;
static const NSUInteger BUF_HEAP_MAX_ALLOC = 8ull << 20;

// 16: allocates a shared, untracked Metal buffer of `len` bytes (zeroed unless
// `flags & 1`, for overwrite-only staging/copy buffers) for backing a
// physical-page section or staging chunk, made resident (directly or via its heap).
struct new_buffer_args { u64 len, flags, ok, handle, gpu, cpu; };
static NTSTATUS make_buffer(void *p)
{
    struct new_buffer_args *a = p;
    @autoreleasepool {
        if (a->len == 0) return 0;
        MTLResourceOptions opts = MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;
        id<MTLBuffer> b = nil;
        int pooled = 0;
        // Suballocate 64 KiB-multiple sections up to 32 MiB from 256 MiB shared
        // heaps; verify 16 KiB page alignment required by mach_vm_remap.
        if (a->len <= BUF_HEAP_MAX_ALLOC && (a->len & 0xffffull) == 0) {
            MTLSizeAndAlign sa = [device heapBufferSizeAndAlignWithLength:a->len options:opts];
            if (sa.size > 0 && sa.size <= BUF_HEAP_BYTES) {
                os_unfair_lock_lock(&buf_heap_lock);
                if (!buf_heaps) buf_heaps = [NSMutableArray new];
                NSUInteger count = buf_heaps.count;
                for (NSUInteger k = 0; k < count; k++) {
                    id<MTLHeap> h = buf_heaps[k];
                    if ([h maxAvailableSizeWithAlignment:sa.align] >= sa.size) {
                        id<MTLBuffer> cand = [h newBufferWithLength:a->len options:opts];
                        if (cand && ((uintptr_t)cand.contents & 0x3fffull) == 0) {
                            b = cand;
                            pooled = 1;
                            break;
                        }
                    }
                }
                if (!b) {
                    prune_heap_pool_locked(buf_heaps, low_ram_mode() ? 0 : 1, &res_bh_cnt, &res_bh_bytes);
                    MTLHeapDescriptor *hd = [MTLHeapDescriptor new];
                    hd.type = MTLHeapTypeAutomatic;
                    hd.storageMode = MTLStorageModeShared;
                    hd.cpuCacheMode = MTLCPUCacheModeDefaultCache;
                    hd.hazardTrackingMode = MTLHazardTrackingModeUntracked;
                    hd.size = BUF_HEAP_BYTES;
                    id<MTLHeap> h = [device newHeapWithDescriptor:hd];
                    if (h) {
                        make_resident(h);
                        atomic_fetch_add(&res_bh_cnt, 1);
                        atomic_fetch_add(&res_bh_bytes, (u64)h.allocatedSize);
                        [buf_heaps addObject:h];
                        id<MTLBuffer> cand = [h newBufferWithLength:a->len options:opts];
                        if (cand && ((uintptr_t)cand.contents & 0x3fffull) == 0) {
                            b = cand;
                            pooled = 1;
                        }
                    }
                }
                os_unfair_lock_unlock(&buf_heap_lock);
            }
        }
        if (pooled) {
            // Reused heap regions are not guaranteed zeroed by Metal; skip
            // zero-fill when the caller will overwrite all bytes (`flags & 1`).
            if ((a->flags & 1) == 0) {
                memset(b.contents, 0, a->len);
            }
        } else {
            b = [device newBufferWithLength:a->len options:opts];
            if (!b) return 0;
            make_resident(b);
            atomic_fetch_add(&res_sbuf_cnt, 1);
            atomic_fetch_add(&res_sbuf_bytes, (u64)b.allocatedSize);
        }
        a->handle = hand_out(b);
        a->gpu = b.gpuAddress;
        a->cpu = (u64)(uintptr_t)b.contents;
        a->ok = 1;
    }
    return 0;
}

// 17: the pipeline archive's counters; with `flush`, first waits for queued
// registrations and writes the shard if it changed.
struct archive_stats_args { u64 flush, enabled, hits, misses, shards_loaded, shards_written, add_failures, save_failures, rename_failures; };
static NTSTATUS archive_stats(void *p)
{
    struct archive_stats_args *a = p;
    if (a->flush && archive_save_queue) {
        dispatch_sync(archive_save_queue, ^{
            @autoreleasepool {
                save_archive_on_queue();
                archive_trim_on_queue();
            }
        });
    }
    a->enabled = archive_write_enabled();
    a->hits = atomic_load(&archive_hits);
    a->misses = atomic_load(&archive_misses);
    a->shards_loaded = atomic_load(&archive_shards_loaded);
    a->shards_written = atomic_load(&archive_shards_written);
    a->add_failures = atomic_load(&archive_add_failures);
    a->save_failures = atomic_load(&archive_save_failures);
    a->rename_failures = atomic_load(&archive_rename_failures);
    return 0;
}

// 18: polls accumulated native AppKit relative mouse motion, scroll wheel,
// and latched mouse buttons (LMB=bit0, RMB=bit1).
struct poll_mouse_args { double dx, dy, scroll_y; u64 buttons, captured, ok; };
static NTSTATUS poll_mouse(void *p)
{
    struct poll_mouse_args *a = p;
    os_unfair_lock_lock(&mouse_lock);
    a->dx = mouse_dx;
    a->dy = mouse_dy;
    a->scroll_y = mouse_scroll_y;
    a->buttons = (u64)(mouse_held | mouse_pressed);
    a->captured = (u64)mouse_captured;
    mouse_dx = 0.0;
    mouse_dy = 0.0;
    mouse_scroll_y = 0.0;
    mouse_pressed = 0;
    os_unfair_lock_unlock(&mouse_lock);
    a->ok = mouse_monitor_installed ? 1 : 0;
    return 0;
}

// Polls native macOS GameController.framework (DualShock 4, DualSense, Xbox)
// over Bluetooth or USB for slot `a->slot`.
struct poll_gamepad_args {
    u64 slot, buttons, connected;
    double lt, rt, lx, ly, rx, ry;
};
static int gc_inited = 0;
static NTSTATUS poll_gamepad(void *p)
{
    struct poll_gamepad_args *a = p;
    a->connected = 0;
    a->buttons = 0;
    a->lt = a->rt = a->lx = a->ly = a->rx = a->ry = 0.0;
    @autoreleasepool {
        if (!gc_inited) {
            gc_inited = 1;
            if ([GCController respondsToSelector:@selector(setShouldMonitorBackgroundEvents:)]) {
                GCController.shouldMonitorBackgroundEvents = YES;
            }
        }
        NSArray<GCController *> *list = [GCController controllers];
        u64 idx = 0;
        for (GCController *ctrl in list) {
            GCExtendedGamepad *gp = ctrl.extendedGamepad;
            if (!gp) continue;
            if (idx++ != a->slot) continue;
            u64 b = 0;
            if (gp.buttonMenu.pressed) b |= 0x1;
            if (gp.buttonOptions.pressed) b |= 0x2;
            if ([gp isKindOfClass:[GCDualShockGamepad class]]) {
                if (((GCDualShockGamepad *)gp).touchpadButton.pressed) b |= 0x2;
            } else if ([gp isKindOfClass:[GCDualSenseGamepad class]]) {
                if (((GCDualSenseGamepad *)gp).touchpadButton.pressed) b |= 0x2;
            }
            if (gp.buttonA.pressed) b |= 0x4;
            if (gp.buttonB.pressed) b |= 0x8;
            if (gp.buttonX.pressed) b |= 0x10;
            if (gp.buttonY.pressed) b |= 0x20;
            if (gp.dpad.up.pressed) b |= 0x40;
            if (gp.dpad.down.pressed) b |= 0x80;
            if (gp.dpad.left.pressed) b |= 0x100;
            if (gp.dpad.right.pressed) b |= 0x200;
            if (gp.leftShoulder.pressed) b |= 0x400;
            if (gp.rightShoulder.pressed) b |= 0x800;
            if (gp.leftThumbstickButton.pressed) b |= 0x1000;
            if (gp.rightThumbstickButton.pressed) b |= 0x2000;
            a->buttons = b;
            a->lt = (double)gp.leftTrigger.value;
            a->rt = (double)gp.rightTrigger.value;
            a->lx = (double)gp.leftThumbstick.xAxis.value;
            a->ly = (double)gp.leftThumbstick.yAxis.value;
            a->rx = (double)gp.rightThumbstick.xAxis.value;
            a->ry = (double)gp.rightThumbstick.yAxis.value;
            a->connected = 1;
            break;
        }
    }
    return 0;
}

// 20: promotes the calling pthread to a macOS QoS class (P-core scheduling)
// and optional Mach real-time time-constraint policy for audio/render workers.
struct thread_qos_args { u64 qos, realtime, period_us, computation_us, constraint_us, ok; };
static NTSTATUS set_thread_qos(void *p)
{
    struct thread_qos_args *a = p;
    qos_class_t qc = QOS_CLASS_USER_INTERACTIVE;
    switch (a->qos) {
    case 0: qc = QOS_CLASS_USER_INTERACTIVE; break;
    case 1: qc = QOS_CLASS_USER_INITIATED; break;
    case 2: qc = QOS_CLASS_DEFAULT; break;
    case 3: qc = QOS_CLASS_UTILITY; break;
    default: qc = QOS_CLASS_USER_INTERACTIVE; break;
    }
    int ok = apply_thread_qos_self(qc);
    if (a->realtime) {
        mach_timebase_info_data_t tb = {0, 0};
        if (mach_timebase_info(&tb) == KERN_SUCCESS && tb.numer > 0) {
            u64 per_us = a->period_us ? a->period_us : 5333ull;
            u64 comp_us = a->computation_us ? a->computation_us : 2000ull;
            u64 cons_us = a->constraint_us ? a->constraint_us : 4000ull;
            double ticks_per_us = ((double)tb.denom / (double)tb.numer) * 1000.0;
            thread_time_constraint_policy_data_t pol;
            pol.period = (uint32_t)(per_us * ticks_per_us);
            pol.computation = (uint32_t)(comp_us * ticks_per_us);
            pol.constraint = (uint32_t)(cons_us * ticks_per_us);
            pol.preemptible = 1;
            thread_policy_set(mach_thread_self(), THREAD_TIME_CONSTRAINT_POLICY,
                              (thread_policy_t)&pol, THREAD_TIME_CONSTRAINT_POLICY_COUNT);
        }
    }
    a->ok = ok ? 1 : 0;
    return 0;
}

__attribute__((visibility("default"))) const void *__wine_unix_call_funcs[] = {
    init,
    nop,
    make_layer,
    present,
    wrap,
    release_handle,
    make_pipeline,
    submit,
    wait_serial,
    make_texture,
    make_sampler,
    texture_region,
    make_graphics,
    make_depth,
    make_view,
    make_buffer_view,
    make_buffer,
    archive_stats,
    poll_mouse,
    poll_gamepad,
    set_thread_qos,
};
OBJC
codesign -s - -f "$so_tmp" 2>/dev/null

"$cc" -O2 -shared -o "$dll_tmp" -x c - <<'C'
/* The PE side of the Metal bridge: nothing but a module for Wine to bind
   palmera_metal.so to. Palmera finds the library's calls through ntdll. */
#include <windows.h>
BOOL WINAPI DllMain(HINSTANCE instance, DWORD reason, LPVOID reserved)
{
    (void)instance; (void)reason; (void)reserved;
    return TRUE;
}
C
# Wine treats a PE file as builtin when "Wine builtin DLL" and a NUL are at
# offset 0x40 (server/mapping.c). That is in the DOS stub, before the PE
# header (its offset is the 32-bit word at 0x3c), which must start at 0x60
# or later for the 32 bytes to fit.
pe=$(od -An -t u4 -j 60 -N 4 "$dll_tmp" | tr -d ' ')
[ "$pe" -ge 96 ] || { echo "$dll: PE header at $pe, inside the builtin mark" >&2; exit 1; }
{ printf 'Wine builtin DLL'; head -c 16 /dev/zero; } | dd of="$dll_tmp" bs=1 seek=64 conv=notrunc 2>/dev/null
nm -gU "$so_tmp" | grep -q ___wine_unix_call_funcs || { echo "$so: no __wine_unix_call_funcs" >&2; exit 1; }
mv -f "$so_tmp" "$so"
mv -f "$dll_tmp" "$dll"
