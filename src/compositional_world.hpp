#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

#include "arena/api.hpp"

// Clean generator for the 5-step compositional order benchmark and its
// header-order swap diagnostic (Standard: [task_id, x_0, ops[0..4], y],
// Swapped: [x_0, task_id, ops[0..4], y]).
namespace siee::demo {

using Byte = e7::B;
using Key = e7::Key;
using Tape = e7::Tape;
using Doc = std::array<Byte, 8>;
using Lex = std::array<Byte, 256>;
using Ops = std::array<int, 5>;

enum class HeaderOrder {
    Standard,
    Swapped,
};

struct Rng {
    std::mt19937_64 engine;
    explicit Rng(Key seed) : engine(e7::mix(seed)) {}
    int pick(int n) { return static_cast<int>(engine() % static_cast<Key>(n)); }
    template <class Container>
    void permute(Container& a) {
        for (size_t i = a.size(); i > 1; --i) {
            std::swap(a[i - 1], a[engine() % i]);
        }
    }
};

inline bool adjacent_pair(int a, int b) {
    return a >= 0 && a < 8 && b >= 0 && b < 8 &&
           ((a + 1) % 8 == b || (b + 1) % 8 == a);
}

struct World {
    std::array<std::array<int, 16>, 8> f{};

    bool non_commuting(int a, int b) const {
        for (int x = 0; x < 16; ++x) {
            if (f[a][f[b][x]] == f[b][f[a][x]]) {
                return false;
            }
        }
        return true;
    }

    explicit World(Key seed) {
        Rng r(seed);
        for (int i = 0; i < 8; ++i) {
            std::iota(f[i].begin(), f[i].end(), 0);
            do {
                r.permute(f[i]);
            } while ((i > 0 && !non_commuting(i - 1, i)) ||
                     (i == 7 && !non_commuting(7, 0)));
        }
    }
};

struct CompositionalWorld {
    int id;
    Key base;
    bool hierarchical;
    HeaderOrder header_order;
    Lex lex{};
    Lex inv{};
    World goal;
    std::array<int, 8> order{};

    CompositionalWorld(int world_id,
                       bool is_hierarchical,
                       HeaderOrder hdr = HeaderOrder::Standard)
        : id(world_id),
          base(static_cast<Key>(world_id) * 10000ULL),
          hierarchical(is_hierarchical),
          header_order(hdr),
          goal(base + 1) {
        if (world_id <= 0) {
            throw std::runtime_error("world id must be positive");
        }
        std::iota(lex.begin(), lex.end(), Byte(0));
        Rng(base).permute(lex);
        for (int i = 0; i < 256; ++i) {
            inv[lex[i]] = static_cast<Byte>(i);
        }
        std::iota(order.begin(), order.end(), 0);
        Rng(base + 99).permute(order);
    }

    World world_for_slot(int slot, int k) const {
        if (slot >= 8 || order[slot] < k) {
            return goal;
        }
        return World(base + 2 + static_cast<Key>(slot));
    }

    Doc make_doc(const World& w, int task, int x, const Ops& ops) const {
        Doc d{lex[32 + task], lex[x], 0, 0, 0, 0, 0, 0};
        for (size_t j = 0; j < ops.size(); ++j) {
            d[j + 2] = lex[16 + ops[j]];
            if (ops[j] != 8 && (hierarchical || j + 1 == ops.size())) {
                x = w.f[ops[j]][x];
            }
        }
        d.back() = lex[x];
        if (header_order == HeaderOrder::Swapped) {
            std::swap(d[0], d[1]);
        }
        return d;
    }

    static void append_doc(Tape& t, const Doc& d) {
        t.beg.insert(t.beg.end(), d.size(), Byte(0));
        t.beg[t.x.size()] = Byte(1);
        t.x.insert(t.x.end(), d.begin(), d.end());
    }

    Tape block(int slot, int k) const {
        const World w = world_for_slot(slot, k);
        const int task = std::min(slot, 8);
        Rng r(base + 20 + static_cast<Key>(slot));
        std::vector<Doc> docs;
        docs.reserve(512);
        for (int a = 0; a < 8; ++a) {
            for (int x = 0; x < 16; ++x) {
                docs.push_back(make_doc(w, task, x, {8, 8, 8, 8, a}));
            }
        }
        while (docs.size() < 512) {
            Ops ops{8, 8, 8, 8, 8};
            const int first = r.pick(4);
            for (int j = first; j < 5; ++j) {
                do {
                    ops[j] = r.pick(8);
                } while (j > 0 && adjacent_pair(ops[j - 1], ops[j]));
            }
            docs.push_back(make_doc(w, task, r.pick(16), ops));
        }
        r.permute(docs);
        Tape t;
        for (const auto& d : docs) {
            append_doc(t, d);
        }
        return t;
    }

    std::array<Tape, 2> probe(bool old_task, int k) const {
        const World w = world_for_slot(old_task ? 0 : 8, k);
        Rng r(base + 100 + (old_task ? 1ULL : 0ULL));
        std::vector<std::array<Doc, 2>> pairs;
        pairs.reserve(128);
        for (int a = 0; a < 8; ++a) {
            for (int x = 0; x < 16; ++x) {
                Ops ops{a, (a + 1) % 8, 0, 0, 0};
                for (int j = 2; j < 5; ++j) {
                    do {
                        ops[j] = r.pick(8);
                    } while (adjacent_pair(ops[j - 1], ops[j]) ||
                             (j == 2 && adjacent_pair(a, ops[j])));
                }
                const Doc d = make_doc(w, old_task ? 0 : 8, x, ops);
                std::swap(ops[0], ops[1]);
                const Doc e = make_doc(w, old_task ? 0 : 8, x, ops);
                if ((d.back() != e.back()) != hierarchical) {
                    throw std::runtime_error("degenerate order pair");
                }
                pairs.push_back({d, e});
            }
        }
        r.permute(pairs);
        std::array<Tape, 2> sides;
        for (const auto& p : pairs) {
            append_doc(sides[0], p[0]);
            append_doc(sides[1], p[1]);
        }
        return sides;
    }
};

struct ProbeResult {
    int hits{};
    int both{};
    int first16{};
    int states_pred{};
    int ops_pred{};
    int ties{};
    double answer_bpb{};
    double probe_seconds{};
    e7::Key retire{};
    e7::Key broken{};
};

inline ProbeResult evaluate_probe(e7::Agent& agent,
                                  const CompositionalWorld& world,
                                  const std::array<Tape, 2>& sides) {
    ProbeResult res{};
    const Key saved_hash = agent.hash();
    std::array<std::array<Byte, 128>, 2> top{};
    double answer_bits = 0.0;

    for (int side = 0; side < 2; ++side) {
        const auto& t = sides[side];
        size_t seen = 0;
        const double t0 = e7::now();
        agent.save();
        agent.train(t.x, t.beg, {}, [&](size_t i, const double* p, const e7::Trace& tr) {
            if (i != seen++ || i >= t.x.size()) {
                throw std::runtime_error("non-causal callback order");
            }
            e7::proper(p);
            res.retire += tr.retire;
            res.broken += tr.broken;
            if (i % 8 != 7) {
                return;
            }
            const Byte y = t.x[i];
            answer_bits += -std::log2(p[y]);
            const auto best = static_cast<Byte>(std::max_element(p, p + 256) - p);
            top[side][i / 8] = best;
            res.hits += (best == y);
            res.ties += (std::count(p, p + 256, p[best]) > 1);
            res.first16 += (best == y && i < 128);
            const Byte sym = world.inv[best];
            res.states_pred += (sym < 16);
            res.ops_pred += (sym >= 16 && sym < 25);
        });
        agent.sync();
        agent.restore();
        agent.sync();
        res.probe_seconds += e7::now() - t0;
        if (seen != 1024 || agent.hash() != saved_hash) {
            throw std::runtime_error("probe size or restore hash mismatch");
        }
    }

    for (size_t i = 0; i < 128; ++i) {
        res.both += (top[0][i] == sides[0].x[8 * i + 7] &&
                     top[1][i] == sides[1].x[8 * i + 7]);
    }
    res.answer_bpb = answer_bits / 256.0;
    return res;
}

}  // namespace siee::demo
