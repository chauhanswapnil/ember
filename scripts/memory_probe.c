// Finds how much memory a program really takes on macOS, GPU memory included.
//
// macOS leaves anonymous memory that only the GPU has used out of a process's
// footprint, and neither its resident size nor vmmap shows it. This library is
// loaded into the program. Ten times a second it asks the kernel which pages of the
// program's own regions are in memory, and it keeps the sample with the largest
// total. Slows the program down, so don't time the same run.
//
//     clang -O2 -dynamiclib scripts/memory_probe.c -o probe.dylib
//     PROBE_OUT=memory.txt DYLD_INSERT_LIBRARIES=$PWD/probe.dylib program ...
//
// Programs that macOS protects, such as /bin/sh and /usr/bin/time, drop the
// variable, so none of them can stand between it and the program.
#include <libproc.h>
#include <mach/mach.h>
#include <mach/mach_vm.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

// Memory that Metal allocates itself. The footprint has it, under "graphics".
#define TAG_IOACCELERATOR 100

// System libraries, shared with every other process.
#define SHARED_CACHE_START 0x180000000ull
#define SHARED_CACHE_END 0x300000000ull

#define PAGES_PER_CALL 65536
static char states[PAGES_PER_CALL];

static double bytes_in_memory(mach_vm_address_t start, mach_vm_size_t size) {
    size_t page = getpagesize(), pages = 0;
    for (mach_vm_size_t done = 0; done < size; done += PAGES_PER_CALL * page) {
        size_t length = size - done;
        if (length > PAGES_PER_CALL * page) length = PAGES_PER_CALL * page;
        if (mincore((void *)(start + done), length, states)) continue;
        for (size_t i = 0; i < length / page; i++) pages += states[i] & MINCORE_INCORE;
    }
    return (double)pages * page;
}

static int is_model_file(mach_vm_address_t address) {
    char name[1024] = {0};
    return proc_regionfilename(getpid(), address, name, sizeof name) > 0 &&
           (strstr(name, ".gguf") || strstr(name, ".safetensors"));
}

static void *sample(void *path) {
    for (double largest = 0;; usleep(100000)) {
        double anonymous = 0, weights = 0;
        mach_vm_address_t address = 0;
        mach_vm_size_t size;
        for (;; address += size) {
            vm_region_submap_info_data_64_t region;
            mach_msg_type_number_t count = VM_REGION_SUBMAP_INFO_COUNT_64;
            natural_t depth = 0;
            if (mach_vm_region_recurse(mach_task_self(), &address, &size, &depth,
                                       (vm_region_recurse_info_t)&region, &count))
                break;
            if (region.is_submap || size > 1ull << 36 ||
                (address >= SHARED_CACHE_START && address < SHARED_CACHE_END))
                continue;
            if (region.external_pager) {
                if (is_model_file(address)) weights += bytes_in_memory(address, size);
            } else if (region.protection & VM_PROT_WRITE && region.user_tag != TAG_IOACCELERATOR) {
                anonymous += bytes_in_memory(address, size);
            }
        }
        task_vm_info_data_t info = {0};
        mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
        if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&info, &count)) continue;
        double footprint = info.phys_footprint;
        // Off by a few MB either way, so it can come out just below zero.
        double uncounted =
            anonymous + info.ledger_tag_graphics_footprint + info.compressed - footprint;
        if (uncounted < 0) uncounted = 0;
        double total = footprint + uncounted + weights;
        if (total <= largest) continue;
        FILE *file = fopen(path, "w");
        if (!file) continue;
        largest = total;
        fprintf(file,
                "all memory %.0f MB: footprint %.0f, left out of it %.0f, mapped weights %.0f\n",
                total / 1e6, footprint / 1e6, uncounted / 1e6, weights / 1e6);
        fclose(file);
    }
}

__attribute__((constructor)) static void start(void) {
    char *path = getenv("PROBE_OUT");
    pthread_t thread;
    if (path) pthread_create(&thread, NULL, sample, path);
}
