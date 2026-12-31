#pragma once
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <vector>
#include "siee_market.hpp"

namespace field {

// Invertible byte bijection mod 256 for Mode::Permute (SHUFFLE).
inline B permute_byte(B v, Mode m, U t) {
    if (m != Mode::Permute) return v;
    const U a = ((mix(t + 17ULL) << 1) | 1ULL) & 255ULL;
    const U b = mix(t + 31ULL) & 255ULL;
    return static_cast<B>((static_cast<U>(v) * a + b) & 255u);
}

// Strict 64-bit invertible ARX bijection for Mode::Permute (SHUFFLE).
inline K permute_key(K k, Mode m, U t) {
    if (m != Mode::Permute) return k;
    K x = k ^ mix(t + 97ULL);
    x *= 0x9e3779b97f4a7c15ULL;
    x = (x << 29) | (x >> 35);
    x ^= (x >> 31);
    x *= 0xbf58476d1ce4e5b9ULL;
    return x;
}

struct Link {
    U prev1{};
    U prev2{};
    B symbol{};
    B boundary{};
    B spare[2]{};
};
static_assert(sizeof(Link) == 12, "Link must be 12 bytes");

struct Walk {
    U at{};
    U length{};
};
static_assert(sizeof(Walk) == 8, "Walk must be 8 bytes");

struct Record {
    U t{};
    U start{};
    U records{};
    U freq[ABC]{};
    U edges[ABC]{};
    U pairs[ABC][ABC]{};
    // Raw exposure is not a learned response. Delegating a write must not
    // change which transitions the exploration rule has actually observed.
    U learned[ABC]{};
    U direct[ABC][ABC]{};
};

// Pure content-addressed circular Tape with 2B and 1B match chains (wave).
struct Tape {
    Record r{};
    std::vector<U> last1;
    std::vector<U> last2;
    std::vector<Link> data;
    std::vector<Walk> wave;
    U used{};

    explicit Tape(size_t n_tape)
        : last1(ABC, 0),
          last2(ABC * ABC, 0),
          data(n_tape),
          wave(n_tape / 32u + 1u) {}

    size_t space() const {
        return last1.capacity() * sizeof(U) +
               last2.capacity() * sizeof(U) +
               data.capacity() * sizeof(Link) +
               wave.capacity() * sizeof(Walk);
    }

    K hash() const {
        K h = hashmem(&r, sizeof(r));
        h = pairkey(h, hashmem(last1.data(), last1.size() * sizeof(U)));
        h = pairkey(h, hashmem(last2.data(), last2.size() * sizeof(U)));
        h = pairkey(h, hashmem(data.data(), data.size() * sizeof(Link)));
        h = pairkey(h, pairkey(used, hashmem(wave.data(), used * sizeof(Walk))));
        return h;
    }

    U length() const { return r.t - r.start; }

    bool live(U k) const { return k < r.t && (r.t - k) <= data.size(); }

    B get(U index) const { return data[index % data.size()].symbol; }

    B from(U offset) const { return get(r.t - offset); }

    void append(B y, bool learn_pair = true) {
        const size_t cap = data.size();
        Link& slot = data[r.t % cap];
        const U len = length();
        U p2 = 0;
        U k2 = 0;
        if (len > 0) {
            const B prev = from(1);
            ++r.pairs[prev][y];
            ++r.edges[prev];
            if (learn_pair) {
                ++r.direct[prev][y];
                ++r.learned[prev];
            }
            k2 = (U(prev) << 8) | U(y);
            p2 = last2[k2];
        }
        slot = {last1[y], p2, y, static_cast<B>(len == 0), {0, 0}};
        ++r.t;
        last1[y] = r.t;
        if (len > 0) last2[k2] = r.t;
        ++r.freq[y];
    }

    void begin() {
        r.start = r.t;
        ++r.records;
        used = 0;
    }

    struct RawVote {
        U family{};
        K key{};
        K key_role{};
        bool returns{};
        double strength{};
        double charge{};
        std::array<double, ABC> p{};
        V axis{};
    };

    void look(Mode m, std::vector<Walk>& next, std::vector<RawVote>& pool, Bill& bill) const {
        next.clear();
        if (!length()) return;
        const U last = r.t - 1;
        const B y = get(last);
        const U q1_head = data[last % data.size()].prev1;
        const U q2_head = data[last % data.size()].prev2;

        std::array<double, ABC> base{};
        base.fill(1.0 / ABC);
        const double z = static_cast<double>(r.learned[y]);
        if (z > 0.0) {
            auto& a = pool.emplace_back();
            a.family = 1;
            a.key = pairkey(10ULL, y);
            a.key_role = 1;
            a.strength = z;
            a.charge = price;
            a.axis = direction(a.key);
            for (U i = 0; i < ABC; ++i) a.p[i] = static_cast<double>(r.direct[y][i]) / z;
            base = a.p;
        }

        const auto cap = static_cast<U>(std::ceil(std::sqrt(r.edges[y] + 1.0)));

        // 2-byte anchor chain (s_{t-2}, s_{t-1}).
        if (length() >= 2 && q2_head != 0) {
            U q2 = q2_head;
            U seen2 = 0;
            U distinct2 = 0;
            U votes2[ABC]{};
            const U cap2 = std::max<U>(cap, 16u);
            while (q2 && q2 >= 1 && live(q2 - 1) && seen2 < cap2) {
                if (!data[q2 % data.size()].boundary) {
                    if (!votes2[get(q2)]++) ++distinct2;
                    if (m != Mode::Drop && next.size() < wave.size()) {
                        next.push_back({q2, 2});
                    }
                    ++seen2;
                }
                q2 = data[(q2 - 1) % data.size()].prev2;
                bill.search += price;
            }
            if (seen2 > 0) {
                auto& a = pool.emplace_back();
                a.family = 3;
                a.key = pairkey(12ULL, (K(from(2)) << 8) | y);
                a.key_role = 3;
                a.strength = static_cast<double>(seen2) * 2.0;
                a.charge = price;
                a.axis = direction(a.key);
                for (U i = 0; i < ABC; ++i) {
                    a.p[i] = (votes2[i] + base[i] * distinct2) / (seen2 + distinct2);
                }
            }
        }

        // 1-byte anchor chain s_{t-1}.
        if (q1_head != 0) {
            U q = q1_head;
            U seen = 0;
            U distinct = 0;
            U votes[ABC]{};
            while (q && q >= 1 && live(q - 1) && seen < cap) {
                if (!data[q % data.size()].boundary) {
                    if (!votes[get(q)]++) ++distinct;
                    if (m != Mode::Drop && next.size() < wave.size()) {
                        next.push_back({q, 1});
                    }
                    ++seen;
                }
                q = data[(q - 1) % data.size()].prev1;
                bill.search += price;
            }
            if (seen > 0) {
                auto& a = pool.emplace_back();
                a.family = 2;
                a.key = pairkey(11ULL, y);
                a.key_role = 2;
                a.strength = static_cast<double>(seen);
                a.charge = price;
                a.axis = direction(a.key);
                for (U i = 0; i < ABC; ++i) {
                    a.p[i] = (votes[i] + base[i] * distinct) / (seen + distinct);
                }
            }
        }

        if (m == Mode::Drop || !used) return;

        std::array<double, ABC> dist = base;
        std::array<U, ABC> tally{};
        U touched[ABC]{};
        U nz = 0;
        U n = 0;
        U depth = 0;
        U visits = 0;
        double scale = 1.0;

        auto fold = [&]() {
            if (!n) return;
            const double leak = static_cast<double>(nz) / static_cast<double>(n + nz);
            if (nz == ABC || scale * leak < 1.e-50) {
                for (auto& x : dist) x *= scale;
                scale = 1.0;
            }
            scale *= leak;
            for (U j = 0; j < nz; ++j) {
                const U b = touched[j];
                dist[b] += static_cast<double>(tally[b]) / (nz * (scale / leak));
                tally[b] = 0;
            }
            nz = 0;
            n = 0;
        };

        for (U i = 0; i < used; ++i) {
            const Walk v = wave[i];
            ++visits;
            if (!live(v.at + 1) || data[(v.at + 1) % data.size()].boundary) continue;
            if (v.length + 1 != depth) {
                fold();
                depth = v.length + 1;
            }
            const B b = permute_byte(get(v.at + 1), m, r.t);
            if (!tally[b]++) touched[nz++] = b;
            ++n;
            if (next.size() < wave.size()) next.push_back({v.at + 1, depth});
        }
        fold();
        bill.search += price * visits;
        bill.chain += visits;
        bill.depth = std::max<K>(bill.depth, depth);
        if (depth > 0) {
            auto& a = pool.emplace_back();
            a.family = 4u + std::min<U>(15u, std::bit_width(depth));
            a.key = permute_key(pairkey(13ULL, depth), m, r.t);
            a.key_role = 4;
            a.strength = static_cast<double>(depth);
            a.returns = true;
            a.charge = price;
            a.axis = direction(a.key);
            double sum = 0.0;
            for (U i = 0; i < ABC; ++i) {
                a.p[i] = dist[i] * scale;
                sum += a.p[i];
            }
            if (sum > 0.0) {
                const double inv_s = 1.0 / sum;
                for (U i = 0; i < ABC; ++i) a.p[i] *= inv_s;
            } else {
                a.p.fill(1.0 / ABC);
            }
        }
    }

    void move(const std::vector<Walk>& next, B y, Mode m, std::vector<U>& index) {
        used = 0;
        if (m == Mode::Drop) return;
        for (auto it = next.rbegin(); it != next.rend(); ++it) {
            const Walk v = *it;
            U& seen = index[v.at % data.size()];
            const B sym = (v.length > 1) ? permute_byte(get(v.at), m, r.t) : get(v.at);
            if (!seen && sym == y) {
                seen = 1;
                wave[used++] = v;
            }
        }
        std::reverse(wave.begin(), wave.begin() + used);
        for (U i = 0; i < used; ++i) index[wave[i].at % data.size()] = 0;
    }
};

// Pure partitioned W = 8 {Hold, Bind, Apply} working-set (NO format filters, NO age cliff).
struct Carrier {
    K sym{};
    K ctx{};
    K chain_hash{};
    K last_key{};
    U depth{};
    U age{};
    U last_step{};
    U support{};
    bool pinned{};
    bool active{};
    double purity{};
    double mean_credit{};
    double sign{1.0};
    Turn pose{};
    std::array<K, 4> trail{};
    std::array<B, 4> trail_out{};
    U trail_len{};
    std::array<float, ABC> last_p{};
};

struct WorkingSet {
    static constexpr size_t W = 8;
    // Slots 0..1: pinned opening anchors; 2..3: recent distinct Bind/Hold; 4..7: active Apply chains.
    std::array<Carrier, W> slots{};
    K ctx{};
    U doc_offset{};
    B s0{};
    B prev_byte{};
    bool has_s0{};
    bool has_s1{};
    bool has_prev{};

    void reset() {
        slots = {};
        ctx = 0;
        doc_offset = 0;
        s0 = 0;
        prev_byte = 0;
        has_s0 = false;
        has_s1 = false;
        has_prev = false;
    }

    static K ctx_anchor(B s0_tok) { return pairkey(100ULL, s0_tok); }

    static K edge_direct(K c, B op, B z) {
        return pairkey(c ? 201ULL : 202ULL, pairkey(c, (K(op) << 8) | z));
    }

    static double score_of(const Carrier& c, U) {
        const double exposure = c.purity / (1.0 + c.age);
        const double evidence = double(c.support)/(1.0+c.support);
        return c.depth * (exposure * (0.5*c.purity*evidence + value(0.5,1.0/(1.0+c.support))
                              + c.mean_credit) - price);
    }

    static bool better_carrier(const Carrier& a, const Carrier& b, U step_t) {
        const double sa = score_of(a, step_t);
        const double sb = score_of(b, step_t);
        if (sa != sb) return sa > sb;
        if (a.depth != b.depth) return a.depth > b.depth;
        if (a.sym != b.sym) return a.sym < b.sym;
        return a.chain_hash < b.chain_hash;
    }

    static bool carrier_order(const Carrier& a, const Carrier& b, U step_t) {
        if (a.active != b.active) return a.active;
        if (!a.active) return false;
        const double sa = score_of(a, step_t);
        const double sb = score_of(b, step_t);
        if (sa != sb) return sa > sb;
        if (a.depth != b.depth) return a.depth > b.depth;
        if (a.sym != b.sym) return a.sym < b.sym;
        if (a.chain_hash != b.chain_hash) return a.chain_hash < b.chain_hash;
        const bool a_neg = (a.sign < 0.0);
        const bool b_neg = (b.sign < 0.0);
        if (a_neg != b_neg) return !a_neg;
        if (a.last_step != b.last_step) return a.last_step > b.last_step;
        if (a.last_key != b.last_key) return a.last_key < b.last_key;
        if (a.support != b.support) return a.support > b.support;
        if (a.age != b.age) return a.age < b.age;
        if (a.ctx != b.ctx) return a.ctx < b.ctx;
        if (a.purity != b.purity) return a.purity > b.purity;
        if (a.mean_credit != b.mean_credit) return a.mean_credit > b.mean_credit;
        if (a.trail_len != b.trail_len) return a.trail_len < b.trail_len;
        const U tlen = std::min<U>(a.trail_len, 4u);
        for (U i = 0; i < tlen; ++i) {
            if (a.trail[i] != b.trail[i]) return a.trail[i] < b.trail[i];
            if (a.trail_out[i] != b.trail_out[i]) return a.trail_out[i] < b.trail_out[i];
        }
        for (int j = 0; j < ABC; ++j) {
            if (a.last_p[j] != b.last_p[j]) return a.last_p[j] < b.last_p[j];
        }
        return false;
    }

    double exposure(const Record* observed,B y) const {
        if (!observed || !ctx || !observed->edges[s0]) return 1.;
        return (observed->pairs[s0][y]+1./ABC)/(1.+observed->edges[s0]);
    }
    double route(const Record* observed,B z,const Item& item,U j) const {
        return exposure(observed,z)*exposure(observed,item.outcome[j])*item.merit(j);
    }
    int best_route(const Record* observed,B z,const Item& item) const {
        int winner=-1;
        double score=price;
        for(U j=0;j<Item::Slots;++j){
            const double v=route(observed,z,item,j);
            if(v>score){score=v;winner=int(j);}
        }
        return winner;
    }
    void on_observe(B y_obs, U r_t_next, Mode mode, const Market& market, Bill& bill, const Record* observed=nullptr) {
        // Advance Apply reentry chains (Slots 4..7) when mode != Mode::Drop.
        if (mode != Mode::Drop && has_prev) {
            std::array<Carrier, 24> cand{};
            size_t n_cand = 0;

            // The next edge is useful in proportion to observed reuse in this context.
            // The same initiator s0 already defines the context of edge_direct.
            auto emit_from_item = [&](const Carrier& z_car, const Item& chosen, U slot_idx) {
                if (n_cand >= cand.size()) return;
                B out_tok = chosen.outcome[slot_idx];
                if (mode == Mode::Permute) out_tok = permute_byte(out_tok, mode, r_t_next + 7u);

                Carrier nxt{};
                nxt.sym = out_tok;
                nxt.ctx = z_car.ctx;
                nxt.depth = z_car.depth + 1u;
                nxt.age = 0;
                nxt.last_step = r_t_next;
                nxt.support = chosen.mass[slot_idx];
                const U zsum = chosen.total_mass();
                const U denom = std::max(zsum, chosen.count);
                const double edge_pur = denom ? static_cast<double>(chosen.mass[slot_idx]) / static_cast<double>(denom) : 0.0;
                nxt.purity = (z_car.depth == 0u)
                                 ? edge_pur
                                 : (z_car.purity * static_cast<double>(z_car.depth) + edge_pur) /
                                       static_cast<double>(z_car.depth + 1u);
                nxt.mean_credit = static_cast<double>(chosen.out_credit[slot_idx]) /
                                  static_cast<double>(std::max<U>(1u, chosen.mass[slot_idx]));
                nxt.sign = z_car.sign * chosen.sign;
                nxt.chain_hash = pairkey(z_car.chain_hash, permute_key(chosen.id, mode, r_t_next));
                nxt.last_key = chosen.id;
                nxt.active = true;
                nxt.trail = {};
                nxt.trail_out = {};
                nxt.trail_len = 0;
                for (U j = 0; j < z_car.trail_len && j < 4u; ++j) {
                    const K e = z_car.trail[j];
                    if (!e || e == chosen.id) continue;
                    bool dup = false;
                    for (U q = 0; q < nxt.trail_len; ++q) {
                        if (nxt.trail[q] == e) {
                            dup = true;
                            break;
                        }
                    }
                    if (!dup && nxt.trail_len < 4u) {
                        nxt.trail[nxt.trail_len] = e;
                        nxt.trail_out[nxt.trail_len] = z_car.trail_out[j];
                        ++nxt.trail_len;
                    }
                }
                if (chosen.id) {
                    if (nxt.trail_len < 4u) {
                        nxt.trail[nxt.trail_len] = chosen.id;
                        nxt.trail_out[nxt.trail_len] = chosen.outcome[slot_idx];
                        ++nxt.trail_len;
                    } else {
                        for (U j = 0; j < 3u; ++j) {
                            nxt.trail[j] = nxt.trail[j + 1u];
                            nxt.trail_out[j] = nxt.trail_out[j + 1u];
                        }
                        nxt.trail[3] = chosen.id;
                        nxt.trail_out[3] = chosen.outcome[slot_idx];
                    }
                }
                if (denom > 0) {
                    const B chosen_raw = chosen.outcome[slot_idx];
                    for (int j = 0; j < Item::Slots; ++j) {
                        if (chosen.mass[j]) {
                            nxt.last_p[chosen.outcome[j]] +=
                                0.5f * static_cast<float>(static_cast<double>(chosen.mass[j]) / denom);
                        }
                    }
                    nxt.last_p[chosen_raw] += 0.5f;
                    if (mode == Mode::Permute) {
                        std::array<float, ABC> perm_p{};
                        for (int j = 0; j < ABC; ++j) {
                            perm_p[permute_byte(static_cast<B>(j), mode, r_t_next + 7u)] = nxt.last_p[j];
                        }
                        nxt.last_p = perm_p;
                    }
                }
                cand[n_cand++] = nxt;
            };

            auto try_apply = [&](const Carrier& z_car) -> bool {
                if (!z_car.active || n_cand >= cand.size()) return false;
                const B z_tok=static_cast<B>(z_car.sym);
                Item chosen{};
                int chosen_slot = -1;
                if (ctx) {
                    const K k_ctx = edge_direct(ctx, y_obs, z_tok);
                    const Item it = market.lookup(k_ctx, bill);
                    if (it.id) {
                        const int bj = best_route(observed,z_tok,it);
                        if (bj >= 0) {
                            chosen = it;
                            chosen_slot = bj;
                        }
                    }
                }
                if (!chosen.id) {
                    const K k_raw = edge_direct(0ULL, y_obs, z_tok);
                    const Item it = market.lookup(k_raw, bill);
                    if (it.id) {
                        const int bj = best_route(observed,z_tok,it);
                        if (bj >= 0) {
                            chosen = it;
                            chosen_slot = bj;
                        }
                    }
                }
                if (!chosen.id || chosen_slot < 0) return false;

                const U b0 = static_cast<U>(chosen_slot);
                emit_from_item(z_car, chosen, b0);

                for (U j=0; j<Item::Slots; ++j) {
                    if (j != b0 && route(observed,z_tok,chosen,j) == route(observed,z_tok,chosen,b0)) {
                        emit_from_item(z_car,chosen,j);
                        break;
                    }
                }
                return true;
            };

            std::array<bool, W> did_advance{};
            for (size_t i = 0; i < 4; ++i) {
                did_advance[i] = try_apply(slots[i]);
            }
            std::array<size_t, 4> apply_order = {4, 5, 6, 7};
            const U prev_t = (r_t_next > 0u) ? (r_t_next - 1u) : 0u;
            std::sort(apply_order.begin(), apply_order.end(), [&](size_t ia, size_t ib) {
                return carrier_order(slots[ia], slots[ib], prev_t);
            });
            for (size_t idx : apply_order) {
                did_advance[idx] = try_apply(slots[idx]);
            }

            // Retain unadvanced Apply chains (Hold) without duplicating already-advanced parents.
            for (size_t idx : apply_order) {
                if (!did_advance[idx] && slots[idx].active && n_cand < cand.size()) {
                    Carrier held = slots[idx];
                    ++held.age;
                    cand[n_cand++] = held;
                }
            }

            // Continuous E_Staton value ranking (no magic +100 constant, no age cutoff).
            // Signed credit and option value with age-adjusted exposure.
            std::sort(cand.begin(), cand.begin() + static_cast<ptrdiff_t>(n_cand),
                      [&](const Carrier& a, const Carrier& b) {
                          return carrier_order(a, b, r_t_next);
                      });

            for (size_t i = 4; i < W; ++i) slots[i] = {};
            size_t out_idx = 4;
            for (size_t i = 0; i < n_cand && out_idx < W; ++i) {
                bool dup = false;
                for (size_t j = 4; j < out_idx; ++j) {
                    // Preserve distinct twist sign and origin lineage!
                    if (slots[j].sym == cand[i].sym &&
                        slots[j].depth == cand[i].depth &&
                        (slots[j].sign < 0.0) == (cand[i].sign < 0.0) &&
                        slots[j].chain_hash == cand[i].chain_hash) {
                        dup = true;
                        break;
                    }
                }
                if (!dup) slots[out_idx++] = cand[i];
            }
        }

        // Bind Slots 0..1 (pinned opening anchors) and 2..3 (recent distinct Bind/Hold).
        if (!has_s0) {
            s0 = y_obs;
            has_s0 = true;
            ctx = ctx_anchor(s0);
            slots[0] = {};
            slots[0].sym = y_obs;
            slots[0].ctx = ctx;
            slots[0].depth = 0;
            slots[0].pinned = true;
            slots[0].active = true;
        } else if (!has_s1 && y_obs != s0) {
            has_s1 = true;
            slots[1] = {};
            slots[1].sym = y_obs;
            slots[1].ctx = ctx;
            slots[1].depth = 0;
            slots[1].pinned = true;
            slots[1].active = true;
        } else if (!has_prev || y_obs != prev_byte) {
            const bool already_pinned =
                (slots[0].active && slots[0].sym == y_obs) ||
                (slots[1].active && slots[1].sym == y_obs);
            if (!already_pinned) {
                if (slots[2].active && slots[2].sym == y_obs) {
                    slots[2].age = 0;
                } else if (slots[3].active && slots[3].sym == y_obs) {
                    Carrier tmp = slots[3];
                    tmp.age = 0;
                    slots[3] = slots[2];
                    slots[2] = tmp;
                } else {
                    slots[3] = slots[2];
                    slots[2] = {};
                    slots[2].sym = y_obs;
                    slots[2].ctx = ctx;
                    slots[2].depth = 0;
                    slots[2].active = true;
                }
            }
        }

        ++doc_offset;
        prev_byte = y_obs;
        has_prev = true;
    }
};

struct History {
    Lens f{};
    double sum{};
    double miss{};
    U n{};
    float eff_n{};
};

struct Vote {
    U family{};
    U head_id{};
    K key{};
    K key_role{};
    bool returns{};
    // Fit the exact write-price inputs in the existing padding. For u=UINT32_MAX
    // the denominator is 2^32, so even the largest product is below 2^48.
    uint16_t write_bytes{};
    U write_uses{};
    constexpr bool cheaper_write(const Vote& other) const {
        return K(write_bytes) * (K{1} + other.write_uses)
             < K(other.write_bytes) * (K{1} + write_uses);
    }
    double strength{};
    double charge{};
    std::array<double, ABC> p{};
    V axis{};
    V x{};
    V v{};
    V step{};
    double d{};
    double weight{};
    double receipt{};
    double standalone{};
    size_t rival{MaxVotes};
    double net{};
    double option{};
    std::array<K, 4> trail{};
    std::array<B, 4> trail_out{};
    U trail_len{};
};

struct Judge {
    static constexpr size_t num = 512;
    History paths[num]{};
    Lens P_dec[NumHeads]{};
    Turn surface{};

    void reset() {
        for (auto& h : paths) {
            h.f.reset();
            h.sum = 0.0;
            h.miss = 0.0;
            h.n = 0;
            h.eff_n = 0.0f;
        }
        for (auto& l : P_dec) l.reset();
        surface = {};
    }

    static U compute_head_id(U family, K key_role) {
        return static_cast<U>(mix(pairkey(family, key_role)) % NumHeads);
    }

    static void weigh(Vote& a, const History& hist, Turn pose, Bill& bill) {
        if (a.returns) pose.flip();
        const double certainty = a.strength / (1.0 + a.strength);
        const V raw = pose.value();
        for (int i = 0; i < Dim; ++i) {
            a.x[i] = (raw[i] + a.axis[i]) * certainty;
        }
        a.x[0] += 1.0;
        a.x[1] += certainty;
        a.x = soft_cap_norm(a.x, 16.0);
        a.v = hist.f.act(a.x);
        a.d = std::max(0.0, dot(a.x, a.v));
        const double en = static_cast<double>(hist.eff_n);
        const double forecast = (dot(hist.f.mean, a.x) + hist.sum / (en + 1.0)) * 0.5;
        const double eff_d = (forecast > 0.002 && (en < 8.0 || hist.sum > 0.0))
                                 ? a.d
                                 : std::min(a.d, 1.0 / (1.0 + 0.5 * en));
        a.option = value(0.5, eff_d);
        a.standalone = forecast + a.option - a.charge;
        bill.future += a.option;
        bill.read += a.charge;
    }

    void predict(std::vector<Vote>& pool, const std::array<double, ABC>& prior,
                 MultiWire& wire, Bill& bill, double lambda_dec_lens) {
        require(pool.size() <= MaxVotes, "wire overflow would invalidate request tickets");
        size_t first = MaxVotes, second = MaxVotes;
        for (size_t i = 0; i < pool.size(); ++i) {
            auto& a = pool[i];
            a.head_id = compute_head_id(a.family, a.key_role);
            weigh(a, paths[a.family % num], surface, bill);
            if (a.strength <= 0 || a.standalone <= 0) continue;
            if (first == MaxVotes || a.standalone > pool[first].standalone) {
                second = first;
                first = i;
            } else if (second == MaxVotes || a.standalone > pool[second].standalone) {
                second = i;
            }
        }
        for (size_t i = 0; i < pool.size(); ++i) {
            auto& a = pool[i];
            a.rival = i == first ? second : first;
            const double outside = a.rival == MaxVotes ? 0.0 : pool[a.rival].standalone;
            a.net = a.standalone - outside;
            bill.quote += a.net;
            // Regularized share against the best *other* feasible offer.
            // A close second keeps a voice, including an exact tie.
            const auto& h = paths[a.family % num];
            const double en = h.eff_n;
            const double s = std::max(0.0, a.standalone);
            a.weight = ((en+1.0)/(1.0+h.miss)) * (a.strength/(1.0+a.strength))
                     * (s / (s + outside + std::max(0.05,1.0/(1.0+en))));
            a.step = P_dec[a.head_id].preview_step(a.x, lambda_dec_lens);
        }

        wire.n_votes = static_cast<uint32_t>(pool.size());
        for (int j = 0; j < ABC; ++j) wire.prior[j] = prior[j];
        for (size_t k = 0; k < pool.size(); ++k) {
            const Vote& a = pool[k];
            VoteTransport& vt = wire.votes[k];
            vt.head_id = static_cast<uint16_t>(a.head_id);
            vt.pad0 = 0;
            vt.weight = static_cast<float>(a.weight);
            for (int i = 0; i < Dim; ++i) {
                vt.x[i] = static_cast<float>(a.x[i]);
                vt.step[i] = static_cast<float>(a.step[i]);
            }
            for (int j = 0; j < ABC; ++j) {
                vt.p[j] = static_cast<float>(a.p[j]);
            }
        }
    }

    void learn(std::vector<Vote>& pool, const double* receipts, B y_obs, Bill& bill,
               double lambda_lens, double lambda_dec_lens) {
        bool head_touched[NumHeads]{};
        for (size_t k = 0; k < pool.size(); ++k) {
            Vote& a = pool[k];
            a.receipt = receipts[k];
            History& h = paths[a.family % num];
            h.f.deposit(a.x, a.receipt, lambda_lens);
            ++h.n;
            h.eff_n = h.eff_n * 0.99f + 1.0f;
            h.sum = h.sum * 0.99 + a.receipt;
            double l = 0.0;
            for (int j = 0; j < ABC; ++j) {
                const double z = a.p[j] - static_cast<double>(j == y_obs);
                l += z * z;
            }
            h.miss = h.miss * 0.99 + 0.5 * l;
            bill.credit += a.receipt;
            if (a.weight > 0.0) head_touched[a.head_id] = true;
        }
        if (lambda_dec_lens < 1.0) {
            for (int h = 0; h < NumHeads; ++h) {
                if (head_touched[h]) P_dec[h].forget_step(lambda_dec_lens);
            }
        }
        for (size_t k = 0; k < pool.size(); ++k) {
            const Vote& a = pool[k];
            if (a.weight > 0.0) {
                P_dec[a.head_id].deposit_stationary(a.x, 0.0);
            }
        }
    }
};

struct Request {
    K key{};
    U family{};
    K key_role{};
    Stamp witness{};
    double parent_sign{1.0};
    bool in_market{};
    bool is_workingset{};
    bool is_apply_cont{};
    size_t ticket{~size_t(0)};
};

struct Scratch {
    std::vector<U> index;
    std::vector<Tape::RawVote> raw_votes;
    std::vector<Vote> pool;
    std::vector<Walk> next;
    std::vector<Request> requests;

    explicit Scratch(size_t tape_size) : index(tape_size, 0) {}

    size_t space() const {
        return index.capacity() * sizeof(U) +
               raw_votes.capacity() * sizeof(Tape::RawVote) +
               pool.capacity() * sizeof(Vote) +
               next.capacity() * sizeof(Walk) +
               requests.capacity() * sizeof(Request);
    }

    void start() {
        raw_votes.clear();
        pool.clear();
        next.clear();
        requests.clear();
    }
};

struct Field {
    Mode mode{Mode::Ordinary};
    int scale{0};
    double lambda_lens{0.995};
    double lambda_dec_lens{0.9995};
    double ema_loss{0.0};
    double arrears{0.0};
    double carry_sign{1.0};
    B prev_carry_ans{0};
    U past{0};
    K history{0};
    Stamp carry{};
    Contact contact{};
    WorkingSet ws{};
    Judge judge{};
    Tape tape;
    Market market;

    static size_t tape_cap_for_scale(int s) {
        return (s != 0) ? size_t(262144) : size_t(65536);
    }

    static size_t compute_market_bytes(int s, size_t theta_bytes, const Tape& t) {
        const size_t cap = (s ? size_t(16) : size_t(4)) * MiB;
        const size_t fixed_and_tape = sizeof(Field) + theta_bytes + t.space();
        require(cap > fixed_and_tape + Market::row_byte_size(), "persistent budget too small");
        return cap - fixed_and_tape;
    }

    Field(Mode m, int s, size_t theta_bytes, double l_lens = 0.995, double l_dec_lens = 0.9995)
        : mode(m),
          scale(s),
          lambda_lens(l_lens),
          lambda_dec_lens(l_dec_lens),
          tape(tape_cap_for_scale(s)),
          market(compute_market_bytes(s, theta_bytes, tape)) {}

    size_t persistent_bytes(size_t theta_bytes) const {
        return sizeof(Field) + theta_bytes + tape.space() + market.space();
    }

    K hash() const {
        K k = pairkey(tape.hash(), market.hash());
        k = pairkey(k, hashmem(&judge, sizeof(judge)));
        k = pairkey(k, hashmem(&ws, sizeof(ws)));
        k = pairkey(k, hashmem(&contact, sizeof(contact)));
        k = pairkey(k, hashmem(&carry, sizeof(carry)));
        k = pairkey(k, hashmem(&carry_sign, sizeof(carry_sign)));
        k = pairkey(k, pairkey(prev_carry_ans, pairkey(history, past)));
        k = pairkey(k, hashmem(&ema_loss, sizeof(ema_loss)));
        k = pairkey(k, hashmem(&arrears, sizeof(arrears)));
        return pairkey(k, pairkey(market.fullBirth, pairkey(market.active, market.stored)));
    }

    static U ws_family(U role_kind, U chain_depth, U doc_off) {
        if (role_kind >= 10u && role_kind < 14u) {
            // Slots 0..3 (ws.ctx): 64..127 (4 slots x 16 doc_off buckets, 0 collisions)
            return 64u + (role_kind - 10u) * 16u + std::min<U>(doc_off, 15u);
        }
        if (role_kind >= 14u && role_kind < 18u) {
            // Slots 0..3 (0ULL): 320..383 (4 slots x 16 doc_off buckets, 0 collisions)
            return 320u + (role_kind - 14u) * 16u + std::min<U>(doc_off, 15u);
        }
        if (role_kind == 30u) {
            // Pooled Apply across Slots 4..7: 128..255 (8 depths x 16 doc_off buckets, 0 collisions)
            return 128u + std::min<U>(chain_depth, 7u) * 16u + std::min<U>(doc_off, 15u);
        }
        if (role_kind == 32u) {
            // Apply continuation (0ULL) pooled across Slots 4..7: 256..319 (8 depths x 8 doc_off buckets, 0 collisions)
            return 256u + std::min<U>(chain_depth, 7u) * 8u + std::min<U>(doc_off, 7u);
        }
        // Apply continuation (ws.ctx) pooled across Slots 4..7: 384..511 (16 depths x 8 doc_off buckets, 0 collisions)
        return 384u + std::min<U>(chain_depth, 15u) * 8u + std::min<U>(doc_off, 7u);
    }

    void add_open_request(Scratch& sc, K id, U family, K key_role, Bill& b,
                          Stamp parent = {}, double parent_sign = 1.0,
                          bool is_ws = false, bool is_apply = false,
                          const std::array<K, 4>* extra_trail = nullptr,
                          const std::array<B, 4>* extra_out = nullptr,
                          U extra_len = 0, U chain_depth = 0, B operand = 0) {
        auto& req = sc.requests.emplace_back();
        req.key = id;
        req.family = family;
        req.key_role = key_role;
        req.witness = parent;
        req.parent_sign = parent_sign;
        req.is_workingset = is_ws;
        req.is_apply_cont = is_apply;

        V axis{};
        Item u{};
        u = market.lookup(id, b, &axis);
        req.in_market = (u.id != 0);
        if (!u.id) return;
        if(is_apply && ws.best_route(&tape.r,operand,u)<0) return;
        const U z = u.total_mass();
        if (!z) return;

        const auto count = u.count, uses = u.uses;
        req.ticket = sc.pool.size();
        auto& v = sc.pool.emplace_back();
        v.family = family;
        v.key = id;
        v.key_role = key_role;
        v.returns = (u.sign * parent_sign) < 0.0;
        for (U i = 0; i < Item::Slots; ++i) {
            if (u.mass[i]) v.p[is_apply ? permute_byte(u.outcome[i],mode,tape.r.t+7u) : u.outcome[i]] += static_cast<double>(u.mass[i]) / z;
        }
        const V c_off = contact.read_offset(axis, u.state);
        for (int i = 0; i < Dim; ++i) v.axis[i] = axis[i] + c_off[i];
        v.strength = static_cast<double>(z) * z / static_cast<double>((count ? count : 1u));
        v.charge = price * (1.0 + static_cast<double>(sizeof(Place)) / (1.0 + uses) / sizeof(Item));
        v.write_bytes = uint16_t{sizeof(Place)};
        v.write_uses = uses;

        // Single-credit attribution: v.trail ONLY receives unique, distinct upstream constituent edges (edge != id).
        if (extra_trail && extra_out) {
            for (U j = 0; j < extra_len && v.trail_len < 4u; ++j) {
                const K e = (*extra_trail)[j];
                if (!e || e == id) continue;
                bool dup = false;
                for (U q = 0; q < v.trail_len; ++q) {
                    if (v.trail[q] == e) {
                        dup = true;
                        break;
                    }
                }
                if (!dup) {
                    v.trail[v.trail_len] = e;
                    v.trail_out[v.trail_len] = (*extra_out)[j];
                    ++v.trail_len;
                }
            }
        }
        if (chain_depth > 0) {
            b.chain += chain_depth;
            b.depth = std::max<K>(b.depth, chain_depth);
        }
    }

    void ask(bool initial, MultiWire& wire, Scratch& sc, Bill& b) {
        sc.start();
        if (initial) {
            // Boundary ONLY resets working-state context (no delayed format commit).
            tape.begin();
            ws.reset();
            carry = {};
            carry_sign = 1.0;
            prev_carry_ans = 0;
            past = 0;
            history = 0;
            judge.surface = {};
        }

        std::array<double, ABC> prior{};
        for (int j = 0; j < ABC; ++j) {
            prior[j] = (tape.r.freq[j] + 1.0) / (ABC + static_cast<double>(tape.r.t));
        }

        tape.look(mode, sc.next, sc.raw_votes, b);
        for (const auto& rv : sc.raw_votes) {
            Vote& v = sc.pool.emplace_back();
            v.family = rv.family;
            v.key = rv.key;
            v.key_role = rv.key_role;
            v.returns = rv.returns;
            v.strength = rv.strength;
            v.charge = rv.charge;
            if (rv.key_role == 1) {
                v.write_bytes = uint16_t{sizeof(tape.r.direct[0]) + sizeof(U)};
                v.write_uses = tape.r.edges[tape.from(1)];
                v.charge += price * (sizeof(tape.r.direct[0]) + sizeof(U))
                            / (1.0 + tape.r.edges[tape.from(1)]) / sizeof(Item);
            }
            v.p = rv.p;
            v.axis = rv.axis;
        }

        const U n = tape.length();
        add_open_request(sc, pairkey(1ULL, n), (n == 0) ? 48u : 40u, 10ULL, b);

        if (n > 0) {
            const B x1 = tape.from(1);
            const U prev = tape.data[(tape.r.t - 1) % tape.data.size()].prev1;
            add_open_request(sc, pairkey(2ULL, pairkey(x1, n)), 41u, 11ULL, b);
            if (n > 1) {
                add_open_request(sc, pairkey(3ULL, pairkey(tape.from(2), x1)), 42u, 12ULL, b);
            }
            if (n > 2) {
                add_open_request(sc, pairkey(8ULL, pairkey(tape.from(3), x1)), 43u, 13ULL, b);
            }
            if (prev && prev >= 1 && tape.live(prev - 1)) {
                const U lag = tape.r.t - prev;
                const U log_lag = static_cast<U>(std::bit_width(lag));
                add_open_request(sc, pairkey(4ULL, pairkey(x1, log_lag)), 44u, 14ULL, b);
                if (lag < n) {
                    add_open_request(sc, pairkey(5ULL, pairkey(tape.from(lag), x1)), 45u, 15ULL, b);
                }
            }
            if (mode != Mode::Drop && carry.key) {
                require(carry.valid(), "carried response integrity");
                const B token = permute_byte(carry.answer, mode, tape.r.t);
                const K kc0 = permute_key(pairkey(6ULL, pairkey(token, x1)), mode, tape.r.t);
                const K kc1 = permute_key(pairkey(7ULL, pairkey(token, history)), mode, tape.r.t);
                add_open_request(sc, kc0, 46u, 16ULL, b, carry, carry_sign);
                add_open_request(sc, kc1, 47u, 17ULL, b, carry, carry_sign);
                b.chain += 2;
                b.depth = std::max<K>(b.depth, 2);
            }

            // WorkingSet {Hold, Bind, Apply} Statrion votes — continuous at every step.
            for (size_t i = 0; i < 4; ++i) {
                const Carrier& c = ws.slots[i];
                if (!c.active) continue;
                const B z_tok = static_cast<B>(c.sym);
                const U fam_ctx = ws_family(10u + static_cast<U>(i), 0u, ws.doc_offset);
                const U fam_unscoped = ws_family(14u + static_cast<U>(i), 0u, ws.doc_offset);
                if (ws.ctx) {
                    add_open_request(sc, WorkingSet::edge_direct(ws.ctx, x1, z_tok),
                                     fam_ctx, 20ULL + i, b, {}, c.sign, true, false);
                }
                add_open_request(sc, WorkingSet::edge_direct(0ULL, x1, z_tok),
                                 fam_unscoped, 24ULL + i, b, {}, c.sign, true, false);
            }

            if (mode != Mode::Drop) {
                std::array<size_t, 4> apply_order = {4, 5, 6, 7};
                std::sort(apply_order.begin(), apply_order.end(), [&](size_t ia, size_t ib) {
                    return WorkingSet::carrier_order(ws.slots[ia], ws.slots[ib], tape.r.t);
                });
                for (size_t idx : apply_order) {
                    const Carrier& c = ws.slots[idx];
                    if (!c.active) continue;
                    if (c.last_step == tape.r.t) {
                        // Just advanced by s_{t-1}: emit distribution directly as Apply vote (fully pooled across Slots 4..7).
                        Vote& v = sc.pool.emplace_back();
                        v.family = ws_family(30u, c.depth, ws.doc_offset);
                        v.key = permute_key(c.last_key, mode, tape.r.t);
                        v.key_role = 30ULL;
                        v.returns = (c.sign < 0.0);
                        v.strength = static_cast<double>(c.support) * static_cast<double>(1u + c.depth) * c.purity;
                        v.charge = price * (1.0 + 0.25 * c.depth);
                        double psum = 0.0;
                        for (int j = 0; j < ABC; ++j) {
                            v.p[j] = static_cast<double>(c.last_p[j]);
                            psum += v.p[j];
                        }
                        if (psum > 0.0) {
                            const double inv_s = 1.0 / psum;
                            for (int j = 0; j < ABC; ++j) v.p[j] *= inv_s;
                        } else {
                            v.p.fill(1.0 / ABC);
                        }
                        const V base_ax = direction(c.chain_hash);
                        const V off_ax = contact.read_offset(base_ax, direction(c.sym));
                        for (int j = 0; j < Dim; ++j) v.axis[j] = base_ax[j] + off_ax[j];
                        v.trail = {};
                        v.trail_out = {};
                        v.trail_len = 0;
                        for (U j = 0; j < c.trail_len && v.trail_len < 4u; ++j) {
                            const K e = c.trail[j];
                            if (!e) continue;
                            bool dup = false;
                            for (U q = 0; q < v.trail_len; ++q) {
                                if (v.trail[q] == e) {
                                    dup = true;
                                    break;
                                }
                            }
                            if (!dup) {
                                v.trail[v.trail_len] = e;
                                v.trail_out[v.trail_len] = c.trail_out[j];
                                ++v.trail_len;
                            }
                        }
                        b.chain += c.depth;
                        b.depth = std::max<K>(b.depth, c.depth);
                    } else {
                        const B z_tok = static_cast<B>(c.sym);
                        const U fam_a = ws_family(31u, c.depth + 1u, ws.doc_offset);
                        const U fam_a0 = ws_family(32u, c.depth + 1u, ws.doc_offset);
                        if (ws.ctx) {
                            add_open_request(sc, WorkingSet::edge_direct(ws.ctx, x1, z_tok),
                                             fam_a, 40ULL, b, {}, c.sign,
                                             true, true, &c.trail, &c.trail_out, c.trail_len, c.depth + 1u, z_tok);
                        }
                        add_open_request(sc, WorkingSet::edge_direct(0ULL, x1, z_tok),
                                         fam_a0, 50ULL, b, {}, c.sign,
                                         true, true, &c.trail, &c.trail_out, c.trail_len, c.depth + 1u, z_tok);
                    }
                }
            }
        }

        judge.predict(sc.pool, prior, wire, b, lambda_dec_lens);
    }

    void observe(B y, const MultiWire& wire, const Cloud& p, const double* receipts,
                 Scratch& sc, Bill& b, Trace* tr = nullptr) {
        (void)wire;
        judge.learn(sc.pool, receipts, y, b, lambda_lens, lambda_dec_lens);

        // Credit distinct upstream constituent edges in v.trail for active votes only (r.key never in v.trail, each edge at most once).
        for (const auto& v : sc.pool) {
            if (v.weight <= 0.0 || v.trail_len == 0) continue;
            U uniq_len = 0;
            std::array<K, 4> uniq_id{};
            std::array<B, 4> uniq_out{};
            for (U i = 0; i < v.trail_len && i < 4u; ++i) {
                const K e = v.trail[i];
                if (!e) continue;
                bool dup = false;
                for (U q = 0; q < uniq_len; ++q) {
                    if (uniq_id[q] == e) {
                        dup = true;
                        break;
                    }
                }
                if (!dup) {
                    uniq_id[uniq_len] = e;
                    uniq_out[uniq_len] = v.trail_out[i];
                    ++uniq_len;
                }
            }
            if (uniq_len == 0) continue;
            const double share = v.receipt / static_cast<double>(uniq_len);
            for (U i = 0; i < uniq_len; ++i) {
                market.reward(uniq_id[i], tape.r.t, share, b, static_cast<int>(uniq_out[i]));
            }
        }

        // Final-prediction-error arrears exploration trigger.
        const double final_loss = half_brier(p.p, y);
        const double excess = std::max(0.0, final_loss - 0.85 * ema_loss);
        arrears += excess;
        const bool explore = (arrears >= kTariff.scan);
        if (explore) arrears = 0.0;
        ema_loss += 0.02 * (final_loss - ema_loss);

        bool apply_deep_hit = false;
        for (const auto& v : sc.pool) {
            if (v.key_role >= 30ULL && v.weight > 0.0 && v.receipt + v.option > v.charge) {
                const B top_b = static_cast<B>(std::max_element(v.p.begin(), v.p.end()) - v.p.begin());
                if (top_b == y) {
                    apply_deep_hit = true;
                    break;
                }
            }
        }

        const V obs_vec = direction(y);
        // Compare only offers that can actually take this write. No unpriced
        // baseline, read-only votes, missing predictions or future contacts.
        std::array<bool,MaxVotes> writable{};
        size_t direct = MaxVotes;
        for (size_t k=0; k<sc.pool.size(); ++k) {
            if (sc.pool[k].key_role == 1) { direct=k; writable[k]=true; }
        }
        auto exposed = [&](const Request& r) {
            if (!r.is_workingset || r.is_apply_cont || !ws.ctx || !tape.r.edges[ws.s0]) return true;
            const B z=static_cast<B>(ws.slots[(r.key_role-20)%4].sym);
            return ws.exposure(&tape.r,z)*ws.exposure(&tape.r,y)*value(0.5,0.5)>price;
        };
        for (const auto& r : sc.requests) {
            if (r.ticket>=sc.pool.size() || !r.in_market || r.is_apply_cont || !exposed(r)) continue;
            const auto& p0=sc.pool[r.ticket].p;
            writable[r.ticket] = !r.is_workingset || !apply_deep_hit ||
                p0[y] >= *std::max_element(p0.begin(),p0.end())-1e-9;
        }
        // Delay only duplicate writes. A cheaper route may have all eight
        // outcomes protected, or fail promotion from the cold store.
        std::array<bool,MaxVotes> attempted{};
        std::array<const Request*,MaxVotes> pending{};
        size_t n_pending=0;
        auto cheaper = [&](size_t i, bool require_commit) {
            const auto& a = sc.pool[i];
            for (size_t j=0; j<sc.pool.size(); ++j) {
                const auto& other=sc.pool[j];
                if (!writable[j] || other.weight<=0.0 || !other.cheaper_write(a) ||
                    other.p!=a.p) continue;
                // Direct counters have room for every outcome. A market
                // vote must also demonstrate storage, not just an ID hit.
                if (!require_commit || j==direct) return true;
                if (!attempted[j]) continue;
                const Item saved=market.lookup(other.key,b);
                for (int s=0; s<Item::Slots; ++s)
                    if (saved.mass[s] && saved.outcome[s]==y) return true;
            }
            return false;
        };
        auto write = [&](const Request& r) {
            market.learn(r.key,y,tape.r.t,sc.pool[r.ticket].receipt,b,r.witness,
                         r.parent_sign,&obs_vec,explore);
            attempted[r.ticket]=true;
        };
        double carry_receipt_sum = 0.0;
        for (const auto& r : sc.requests) {
            const bool has_ticket = (r.ticket < sc.pool.size());
            const double gain = has_ticket ? sc.pool[r.ticket].receipt : 0.0;
            if (r.key_role == 16ULL || r.key_role == 17ULL) carry_receipt_sum += gain;

            // Strict birth invariant: new contact births ONLY when explore == true (allow_create = explore)!
            // Bid for a reusable edge with the observed endpoint marginals.
            // The stored query role, not the byte value, identifies its input.
            if (!exposed(r)) {
                if(has_ticket) market.reward(r.key,tape.r.t,gain,b);
                continue;
            }
            if (!r.in_market) {
                if (!explore) continue;
                if (!r.is_apply_cont) {
                    market.learn(r.key, y, tape.r.t, gain, b, r.witness, r.parent_sign, &obs_vec, explore);
                }
                continue;
            }

            // Existing contact reinforcement (single-credit via Market::learn, allow_create = explore prevents re-birth after same-step eviction).
            if (has_ticket && writable[r.ticket]) {
                if (!cheaper(r.ticket,false)) {
                    write(r);
                } else {
                    size_t pos=n_pending++;
                    while (pos && sc.pool[r.ticket].cheaper_write(sc.pool[pending[pos-1]->ticket])) {
                        pending[pos]=pending[pos-1];
                        --pos;
                    }
                    pending[pos]=&r;
                }
            } else if (has_ticket) {
                // Account once; skipped writes do not evict an existing record.
                market.reward(r.key, tape.r.t, gain, b);
            }
        }

        for (size_t i=0;i<n_pending;++i) {
            const Request& r=*pending[i];
            if (cheaper(r.ticket,true)) market.reward(r.key,tape.r.t,sc.pool[r.ticket].receipt,b);
            else write(r);
        }
        const bool write_direct = direct==MaxVotes || !cheaper(direct,true);

        // Update Contact QR subspace from winning vote.
        if (!sc.pool.empty()) {
            size_t best_k = 0;
            for (size_t k = 1; k < sc.pool.size(); ++k) {
                if (sc.pool[k].weight > sc.pool[best_k].weight) best_k = k;
            }
            const Vote& win = sc.pool[best_k];
            if (win.key && win.weight > 0.) {
                contact.update(direction(win.key), win.axis, obs_vec);
            }
        }

        // Update carry & 7D Turn surface with closed-loop Mobius twist sign propagation.
        K fingerprint = 0;
        U pop = 0;
        const double best = *std::max_element(p.p, p.p + ABC);
        B token = 0;
        for (U i = 0; i < ABC; ++i) {
            if (p.p[i] == best) {
                fingerprint ^= mix(i + 1ULL);
                token = static_cast<B>(i);
                ++pop;
            }
        }
        if (mode != Mode::Drop) {
            const B next_ans = (pop == 1u) ? token : static_cast<B>(fingerprint);
            if (carry.key && (carry_receipt_sum < -1e-6 || (pop == 1u && next_ans == prev_carry_ans))) {
                carry_sign = -carry_sign;
            }
            prev_carry_ans = next_ans;
            carry.set(permute_key(pairkey(fingerprint, pop), mode, tape.r.t), next_ans, pop);

            Turn old = judge.surface;
            old.flip();
            V ctx_v = direction(history);
            const V obs_v = direction(y);
            V pred_v = direction(pairkey(fingerprint, pop));
            if (mode == Mode::Permute) {
                pred_v = direction(pairkey(fingerprint ^ permute_byte(0, mode, tape.r.t), pop));
            }
            const V reflected = old.value();
            const double span = std::sqrt(1.0 + dot(reflected, reflected));
            for (int i = 0; i < Dim; ++i) ctx_v[i] = (ctx_v[i] + reflected[i]) / (1.0 + span);
            judge.surface.triad(ctx_v, pred_v, obs_v, carry_sign);
        } else {
            carry = {};
            carry_sign = 1.0;
            prev_carry_ans = 0;
            judge.surface.triad(direction(history), direction(past), direction(y), 1.0);
        }

        past = y;
        history = pairkey(y, tape.length() ? tape.from(1) : K(ABC));
        tape.move(sc.next, y, mode, sc.index);
        tape.append(y, write_direct);
        ws.on_observe(y, tape.r.t, mode, market, b, &tape.r);
        b.hold = price * (static_cast<double>(market.active) +
                          static_cast<double>(market.stored) * sizeof(Packed) / sizeof(Place));

        if (tr) {
            tr->search = b.search;
            tr->hold = b.hold;
            tr->protect = b.protect;
            tr->reconstruct = b.reconstruct;
            tr->read = b.read;
            tr->quote = b.quote;
            tr->credit = b.credit;
            tr->future = b.future;
            tr->births = b.births;
            tr->reuse = b.reuse;
            tr->retire = b.retire;
            tr->broken = b.broken;
            tr->opens = b.opens;
            tr->chain = b.chain;
            tr->depth = b.depth;
            if (explore) tr->flags |= 1;
        }
    }
};

}  // namespace field
