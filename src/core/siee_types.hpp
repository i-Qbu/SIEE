#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>

namespace field {

using U = uint32_t;
using K = uint64_t;
using B = uint8_t;

constexpr int ABC = 256;
constexpr int NumHeads = 64;
constexpr int MaxVotes = 64;
constexpr int Dim = 7;
constexpr size_t MiB = size_t(1) << 20;
constexpr double tail = 0x1p-20;
constexpr double price = 1.e-5;

struct Tariff {
    double serial = 0.75;
    double probe = 0.125;
    double slot = 0.0625;
    double scan = 0.125;
    double unit_price = price;
};

constexpr Tariff kTariff{};

inline K mix(K x) {
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

inline K pairkey(K a, K b) {
    return mix((a + 0x9e3779b97f4a7c15ULL) ^ mix(b + 1)) | 1ULL;
}

inline K hashmem(const void* p, size_t n) {
    const auto* b = static_cast<const B*>(p);
    K h = static_cast<K>(n);
    while (n >= 8) {
        K word = 0;
        std::memcpy(&word, b, 8);
        h = ((h ^ word) << 13 | (h ^ word) >> (64 - 13)) * 0xa5a3564e27f88621ULL;
        b += 8;
        n -= 8;
    }
    while (n--) {
        h = pairkey(h, *b++);
    }
    return mix(h);
}

inline void require(bool ok, const char* msg) {
    if (!ok) throw std::runtime_error(msg);
}

enum class Mode { Ordinary, Drop, Permute };

// Content-addressed integrity stamp; never stores physical slot indices.
struct Stamp {
    K key{};
    K proof{};
    U support{};
    B answer{};
    B padding[3]{};

    void set(K p, B y, U n) {
        key = p;
        answer = y;
        support = n;
        proof = pairkey(p, K(n) * ABC + y);
    }

    bool valid() const {
        return key ? (proof == pairkey(key, K(support) * ABC + answer)) : (proof == 0);
    }
};

struct Bill {
    double search{};
    double hold{};
    double protect{};
    double reconstruct{};
    double read{};
    double quote{};
    double credit{};
    double future{};
    K births{};
    K reuse{};
    K retire{};
    K broken{};
    K opens{};
    K chain{};
    K depth{};

    double actual() const {
        return search + hold + protect + reconstruct + read;
    }
};

struct Trace {
    double search{};
    double hold{};
    double protect{};
    double reconstruct{};
    double read{};
    double credit{};
    double future{};
    K births{};
    K reuse{};
    K retire{};
    K broken{};
    K opens{};
    K chain{};
    K depth{};
    K route{};
    K parent{};
    K path{};
    K last{};
    int proposed{};
    int tried{};
    int back{};
    int age{};
    int peers{};
    int flags{};
    int repeat{};
    int offered{-1};
    int bestDirect{-1};
    int bestDeep{-1};
    int winner{-1};
    int birth{};
    int ask{-1};
    double quote{};
    double gain{};
    double gain2{};
    double variance{};
    double alpha{};
    double effort{};
    double correction{};
    double surface{};
    double share{};
};

struct Memory {
    size_t persistent{};
    size_t peak{};
};

struct AgentMemory {
    size_t persistent{};
    size_t peak{};
    size_t field_bytes{};
    size_t theta_bytes{};
    size_t judge_bytes{};
    size_t tape_bytes{};
    size_t market_bytes{};

    Memory to_memory() const { return {persistent, peak}; }
};

// Frozen transport layout shared between M1 (CPU reference) and M2 (P40 CUDA).
struct alignas(16) VoteTransport {
    uint16_t head_id{};
    uint16_t pad0{};
    float weight{};
    float x[Dim]{};
    float step[Dim]{};
    float p[ABC]{};
};
static_assert(offsetof(VoteTransport, p) == 64, "VoteTransport::p must be 16-byte aligned");
static_assert(sizeof(VoteTransport) % 16 == 0, "VoteTransport size must be 16-byte aligned");

struct alignas(16) MultiWire {
    double prior[ABC]{};
    uint32_t n_votes{};
    uint32_t pad[3]{};
    VoteTransport votes[MaxVotes]{};
};

struct alignas(16) Cloud {
    double p[ABC]{};
};

inline double half_brier(const double* p, B y) {
    double ss = 0.0;
    for (int i = 0; i < ABC; ++i) ss += p[i] * p[i];
    return 0.5 * (1.0 + ss) - p[y];
}

}  // namespace field
