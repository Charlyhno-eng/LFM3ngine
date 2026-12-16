#pragma once

// Optional, private, single-calibration cache. Each worker owns a disjoint
// range of rows, including the corresponding slice of the correction vector.
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

struct mini_q3_disk {
    int dir;
    void *crypto;
    unsigned char *(*sha256)(const unsigned char *, size_t, unsigned char *);
};

static void mini_q3_disk_open(struct mini_q3_disk *disk) {
    const char *path = getenv("MINI_Q3_CACHE");
    if (!path || path[0] != '/') {
        return;
    }
    int dir = open(path, O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW);
    struct stat st;
    if (dir < 0) {
        return;
    }
    if (!fstat(dir, &st) && st.st_uid == geteuid() && !(st.st_mode & 077)) {
        // Keep OpenSSL optional and out of the normal engine path.
        void *lib = dlopen("libcrypto.so.3", RTLD_LOCAL | RTLD_NOW);
        if (lib) {
            void *symbol = dlsym(lib, "SHA256");
            _Static_assert(sizeof(symbol) == sizeof(disk->sha256), "Unexpected dlsym ABI");
            memcpy(&disk->sha256, &symbol, sizeof(symbol));
            if (disk->sha256) {
                disk->dir = dir;
                disk->crypto = lib;
                return;
            }
            dlclose(lib);
        }
    }
    close(dir);
}

struct mini_q3_record {
    int width, rows, type;
    unsigned char weights[32], importance[32], mean[32];
    unsigned char tiles[32], bias[32];
};

struct mini_q3_part {
    char name[48];
    struct mini_q3_record key;
    void *tiles, *bias;
    size_t bytes, bias_bytes;
    bool save;
};

static bool mini_q3_digest(const struct mini_q3_disk *disk, const void *data, size_t bytes,
                           unsigned char digest[32]) {
    return disk->sha256(data, bytes, digest) != NULL;
}

// Bump the filename version whenever packing, fitting or bias arithmetic changes.
static bool mini_q3_restore(const struct mini_q3_disk *disk, struct mini_q3_part *part,
                            int index, int worker, const struct ggml_tensor *weights,
                            const float *importance, const float *mean, void *tiles, float *bias,
                            struct mini_q3_view *view) {
    struct mini_q3_record *key = &part->key;
    key->width = weights->ne[0];
    key->rows = weights->ne[1] / 4;
    key->type = weights->type;
    const size_t width = key->width * sizeof(float);
    const size_t source = ggml_nbytes(weights) / 4;
    part->bytes = key->rows * (size_t)key->width / 512 * sizeof(struct mini_q3_tile);
    part->bias_bytes = key->rows * sizeof(float);
    part->tiles = (char *)tiles + worker * part->bytes;
    part->bias = bias + worker * key->rows;
    snprintf(part->name, sizeof(part->name), "lfm3-q3-v1-%03d-%d", index, worker);

    int fd = openat(disk->dir, part->name, O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
    struct mini_q3_record record;
    struct stat st;
    bool missing = fd < 0 && errno == ENOENT;
    if (!missing && (fd < 0 || fstat(fd, &st) || !S_ISREG(st.st_mode) ||
        st.st_uid != geteuid() || (st.st_mode & 077) ||
        read(fd, &record, sizeof(record)) != sizeof(record))) {
        if (fd >= 0) {
            close(fd);
        }
        return false;
    }
    bool ready = mini_q3_digest(disk, importance, width, key->importance) &&
                 mini_q3_digest(disk, mean, width, key->mean) &&
                 (missing || (!memcmp(key->importance, record.importance, 32) &&
                              !memcmp(key->mean, record.mean, 32))) &&
                 mini_q3_digest(disk, (const char *)weights->data + worker * source, source, key->weights);
    if (missing) {
        part->save = ready;
        return false;
    }
    const size_t length = sizeof(record) + part->bytes + part->bias_bytes;
    if (!ready || st.st_size != (off_t)length ||
        memcmp(key, &record, offsetof(struct mini_q3_record, tiles))) {
        close(fd);
        return false;
    }
    void *mapping = mmap(NULL, length, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (mapping == MAP_FAILED) {
        return false;
    }
    const char *data = (const char *)mapping + sizeof(record);
    if (!mini_q3_digest(disk, data, part->bytes, key->tiles) ||
        !mini_q3_digest(disk, data + part->bytes, part->bias_bytes, key->bias) ||
        memcmp(key, &record, sizeof(record))) {
        munmap(mapping, length);
        return false;
    }
    view->mapping = mapping;
    view->length = length;
    view->tiles = (const struct mini_q3_tile *)data;
    view->bias = (const float *)(data + part->bytes);
    return true;
}

static void mini_q3_save(const struct mini_q3_disk *disk, struct mini_q3_part *part) {
    if (!mini_q3_digest(disk, part->tiles, part->bytes, part->key.tiles) ||
        !mini_q3_digest(disk, part->bias, part->bias_bytes, part->key.bias)) {
        return;
    }
    int fd = openat(disk->dir, part->name, O_CREAT | O_EXCL | O_WRONLY | O_CLOEXEC, 0600);
    if (fd >= 0) {
        bool ok = write(fd, &part->key, sizeof(part->key)) == sizeof(part->key) &&
                  write(fd, part->tiles, part->bytes) == (ssize_t)part->bytes &&
                  write(fd, part->bias, part->bias_bytes) == (ssize_t)part->bias_bytes;
        if (close(fd) || !ok) {
            unlinkat(disk->dir, part->name, 0);
        }
    }
}
