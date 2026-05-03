#include "llama-kv-cache-ssd.h"

#include <cstdio>
#include <cstring>
#include <chrono>
#include <filesystem>
#include <stdexcept>

#ifdef _WIN32
#include <windows.h>
#include <io.h>
#include <fcntl.h>
#else
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>
#endif

// ─────────────────────────────────────────────
//  내부 헬퍼
// ─────────────────────────────────────────────
uint64_t llama_kv_ssd_offloader::now_ms() const {
    using namespace std::chrono;
    return duration_cast<milliseconds>(
        steady_clock::now().time_since_epoch()).count();
}

std::string llama_kv_ssd_offloader::slot_path(int cell_idx) const {
    return offload_dir + "/kv_slot_" + std::to_string(cell_idx) + ".kvc";
}

// ─────────────────────────────────────────────
//  초기화
// ─────────────────────────────────────────────
bool llama_kv_ssd_offloader::init(const std::string & dir, size_t max_slots) {
    offload_dir   = dir;
    max_mem_slots = max_slots;
    enabled       = true;

    // 디렉터리 생성
    try {
        std::filesystem::create_directories(dir);
    } catch (...) {
        fprintf(stderr, "[kv-ssd] 디렉터리 생성 실패: %s\n", dir.c_str());
        enabled = false;
        return false;
    }

    fprintf(stderr, "[kv-ssd] 초기화 완료: dir=%s max_slots=%zu\n",
            dir.c_str(), max_slots);
    return true;
}

// ─────────────────────────────────────────────
//  write_slot: 메모리 → SSD
// ─────────────────────────────────────────────
bool llama_kv_ssd_offloader::write_slot(
        int cell_idx, int seq_id, int n_tokens,
        const void * data, size_t data_size)
{
    if (!enabled) return false;

    const std::string path = slot_path(cell_idx);

    // 헤더 구성
    llama_kv_ssd_header hdr{};
    hdr.seq_id    = seq_id;
    hdr.cell_idx  = cell_idx;
    hdr.n_tokens  = n_tokens;
    hdr.data_size = data_size;

#ifdef _WIN32
    // Windows: CreateFile로 직접 쓰기
    HANDLE hFile = CreateFileA(
        path.c_str(),
        GENERIC_WRITE,
        0, NULL,
        CREATE_ALWAYS,
        FILE_ATTRIBUTE_NORMAL | FILE_FLAG_WRITE_THROUGH,
        NULL);

    if (hFile == INVALID_HANDLE_VALUE) {
        fprintf(stderr, "[kv-ssd] 파일 열기 실패: %s\n", path.c_str());
        return false;
    }

    DWORD written = 0;
    bool ok = WriteFile(hFile, &hdr,  sizeof(hdr),  &written, NULL)
           && WriteFile(hFile, data,  (DWORD)data_size, &written, NULL);

    FlushFileBuffers(hFile);
    CloseHandle(hFile);
#else
    // Linux: O_DIRECT + fsync
    int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) {
        fprintf(stderr, "[kv-ssd] 파일 열기 실패: %s\n", path.c_str());
        return false;
    }

    bool ok = (::write(fd, &hdr, sizeof(hdr)) == (ssize_t)sizeof(hdr))
           && (::write(fd, data, data_size)    == (ssize_t)data_size);
    ::fsync(fd);
    ::close(fd);
#endif

    if (!ok) {
        fprintf(stderr, "[kv-ssd] write 실패: cell=%d\n", cell_idx);
        return false;
    }

    // 메타 갱신
    {
        std::lock_guard<std::mutex> lock(mtx);
        slot_map[cell_idx] = llama_kv_ssd_meta{
            cell_idx, seq_id, n_tokens,
            llama_kv_ssd_state::ON_DISK,
            path, now_ms()
        };
        n_writes++;
        bytes_written += sizeof(hdr) + data_size;
    }

    fprintf(stderr, "[kv-ssd] WRITE cell=%d seq=%d tokens=%d  %.2f MB → %s\n",
            cell_idx, seq_id, n_tokens,
            (sizeof(hdr) + data_size) / 1048576.0, path.c_str());
    return true;
}

// ─────────────────────────────────────────────
//  read_slot: SSD → 메모리
// ─────────────────────────────────────────────
bool llama_kv_ssd_offloader::read_slot(
        int cell_idx,
        void * out_buf, size_t buf_cap,
        size_t & out_size)
{
    if (!enabled) return false;

    std::string path;
    {
        std::lock_guard<std::mutex> lock(mtx);
        auto it = slot_map.find(cell_idx);
        if (it == slot_map.end() ||
            it->second.state != llama_kv_ssd_state::ON_DISK) {
            return false;
        }
        path = it->second.path;
        it->second.state = llama_kv_ssd_state::LOADING;
    }

    llama_kv_ssd_header hdr{};
    bool ok = false;

#ifdef _WIN32
    HANDLE hFile = CreateFileA(
        path.c_str(),
        GENERIC_READ, FILE_SHARE_READ, NULL,
        OPEN_EXISTING,
        FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN,
        NULL);

    if (hFile == INVALID_HANDLE_VALUE) {
        fprintf(stderr, "[kv-ssd] 파일 열기 실패: %s\n", path.c_str());
        goto fail;
    }

    DWORD nread = 0;
    if (!ReadFile(hFile, &hdr, sizeof(hdr), &nread, NULL) ||
        nread != sizeof(hdr)) {
        CloseHandle(hFile);
        goto fail;
    }
    if (hdr.magic != 0x4B565344u) {
        fprintf(stderr, "[kv-ssd] magic 불일치: %s\n", path.c_str());
        CloseHandle(hFile);
        goto fail;
    }
    if (hdr.data_size > buf_cap) {
        fprintf(stderr, "[kv-ssd] 버퍼 부족: need=%llu cap=%zu\n",
                hdr.data_size, buf_cap);
        CloseHandle(hFile);
        goto fail;
    }

    ok = ReadFile(hFile, out_buf, (DWORD)hdr.data_size, &nread, NULL)
      && (nread == (DWORD)hdr.data_size);
    CloseHandle(hFile);
#else
    {
        int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) goto fail;
        ok = (::read(fd, &hdr, sizeof(hdr)) == (ssize_t)sizeof(hdr));
        if (ok && hdr.data_size <= buf_cap)
            ok = (::read(fd, out_buf, hdr.data_size) == (ssize_t)hdr.data_size);
        else ok = false;
        ::close(fd);
    }
#endif

    if (!ok) goto fail;

    out_size = hdr.data_size;

    // 파일 삭제 + 메타 갱신
    std::filesystem::remove(path);
    {
        std::lock_guard<std::mutex> lock(mtx);
        slot_map[cell_idx].state       = llama_kv_ssd_state::IN_MEMORY;
        slot_map[cell_idx].last_access = now_ms();
        n_reads++;
        bytes_read += sizeof(hdr) + hdr.data_size;
    }

    fprintf(stderr, "[kv-ssd] READ  cell=%d seq=%d tokens=%d  %.2f MB\n",
            cell_idx, hdr.seq_id, hdr.n_tokens,
            (sizeof(hdr) + hdr.data_size) / 1048576.0);
    return true;

fail:
    std::lock_guard<std::mutex> lock(mtx);
    if (slot_map.count(cell_idx))
        slot_map[cell_idx].state = llama_kv_ssd_state::ON_DISK;
    return false;
}

// ─────────────────────────────────────────────
//  remove_slot: SSD 파일 삭제
// ─────────────────────────────────────────────
bool llama_kv_ssd_offloader::remove_slot(int cell_idx) {
    std::string path;
    {
        std::lock_guard<std::mutex> lock(mtx);
        auto it = slot_map.find(cell_idx);
        if (it == slot_map.end()) return false;
        path = it->second.path;
        slot_map.erase(it);
    }
    return std::filesystem::remove(path);
}

// ─────────────────────────────────────────────
//  is_on_disk
// ─────────────────────────────────────────────
bool llama_kv_ssd_offloader::is_on_disk(int cell_idx) const {
    std::lock_guard<std::mutex> lock(mtx);
    auto it = slot_map.find(cell_idx);
    return it != slot_map.end() &&
           it->second.state == llama_kv_ssd_state::ON_DISK;
}

// ─────────────────────────────────────────────
//  list_disk_slots
// ─────────────────────────────────────────────
std::vector<llama_kv_ssd_meta>
llama_kv_ssd_offloader::list_disk_slots() const {
    std::lock_guard<std::mutex> lock(mtx);
    std::vector<llama_kv_ssd_meta> out;
    for (auto & [_, meta] : slot_map) {
        if (meta.state == llama_kv_ssd_state::ON_DISK)
            out.push_back(meta);
    }
    return out;
}

// ─────────────────────────────────────────────
//  print_stats
// ─────────────────────────────────────────────
void llama_kv_ssd_offloader::print_stats() const {
    fprintf(stderr, "\n=== KV SSD Offload 통계 ===\n");
    fprintf(stderr, "  쓰기: %llu 회  (%.2f MB)\n",
            (unsigned long long)n_writes, bytes_written / 1048576.0);
    fprintf(stderr, "  읽기: %llu 회  (%.2f MB)\n",
            (unsigned long long)n_reads, bytes_read / 1048576.0);
    fprintf(stderr, "  현재 디스크 슬롯: %zu 개\n",
            list_disk_slots().size());
}