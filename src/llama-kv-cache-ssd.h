#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>
#include <mutex>

// SSD에 저장되는 KV 슬롯 파일 헤더
struct llama_kv_ssd_header {
    uint32_t magic   = 0x4B565344; // "KVSD"
    uint32_t version = 1;
    int32_t  n_layer;
    int32_t  n_head;
    int32_t  n_embd_head;
    int32_t  n_tokens;   // 이 슬롯의 토큰 수
    int32_t  seq_id;
    int32_t  cell_idx;
    uint64_t data_size;  // 직렬화된 KV 데이터 크기
    uint8_t  _pad[20];
};
static_assert(sizeof(llama_kv_ssd_header) == 64, "header size mismatch");

// 슬롯 상태
enum class llama_kv_ssd_state {
    IN_MEMORY,
    ON_DISK,
    LOADING,
};

// 슬롯 메타데이터
struct llama_kv_ssd_meta {
    int                  cell_idx;
    int                  seq_id;
    int                  n_tokens;
    llama_kv_ssd_state   state;
    std::string          path;
    uint64_t             last_access;
};

// SSD 오프로더 메인 클래스
struct llama_kv_ssd_offloader {
    std::string offload_dir   = "";
    size_t      max_mem_slots = 16;
    bool        enabled       = false;

    mutable std::mutex                           mtx;
    std::unordered_map<int, llama_kv_ssd_meta>  slot_map;

    // 통계
    uint64_t n_writes      = 0;
    uint64_t n_reads       = 0;
    uint64_t bytes_written = 0;
    uint64_t bytes_read    = 0;

    // 초기화
    bool init(const std::string & dir, size_t max_slots);

    // 슬롯 → SSD 기록
    bool write_slot(int cell_idx, int seq_id, int n_tokens,
                    const void * data, size_t data_size);

    // SSD → 슬롯 읽기
    bool read_slot(int cell_idx, void * out_buf, size_t buf_cap,
                   size_t & out_size);

    // SSD 슬롯 삭제
    bool remove_slot(int cell_idx);

    // 슬롯이 SSD에 있는지
    bool is_on_disk(int cell_idx) const;

    // 오프로딩된 슬롯 목록
    std::vector<llama_kv_ssd_meta> list_disk_slots() const;

    // 통계 출력
    void print_stats() const;

private:
    std::string slot_path(int cell_idx) const;
    uint64_t    now_ms()                const;
};