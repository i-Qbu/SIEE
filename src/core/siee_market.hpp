#pragma once
#include <algorithm>
#include <cmath>
#include <vector>
#include "siee_math.hpp"

namespace field {

struct Item {
    static constexpr int Slots = 8;

    K id{};
    U birth{};
    U touched{};
    U uses{};
    U count{};
    B outcome[Slots]{};
    U mass[Slots]{};
    float out_credit[Slots]{};
    double credit{};
    double sign{1.0};
    V state{};
    Stamp witness{};

    U best() const {
        U m = 0;
        for (U i = 1; i < Slots; ++i) {
            if (mass[i] > mass[m] ||
                (mass[i] == mass[m] && out_credit[i] > out_credit[m])) {
                m = i;
            }
        }
        return m;
    }

    // N includes rejected observations. Hidden value and signed realized return
    // are distinct. A bad receipt cannot erase an untested option.
    double option(U m) const {
        return (double(m) / std::max(1u, count)) * value(0.5, 1.0 / (1.0 + m));
    }
    double merit(U m, float oc) const {
        if (!m) return 0.0;
        const double repeat=double(m-1)/double(count>1?count-1:1);
        const double n=std::max(1u,count);
        // Half-Brier sampling variance of the single-outcome estimate.
        return option(m) + (0.5*m*repeat + double(oc) - 0.5*(1.-m/n)) / n;
    }
    double merit(U i) const { return merit(mass[i],out_credit[i]); }
    B top() const { return outcome[best()]; }

    U top_mass() const { return mass[best()]; }

    U total_mass() const {
        U z = 0;
        for (U d : mass) z += d;
        return z;
    }

    double purity() const {
        const U z = total_mass();
        return z ? static_cast<double>(top_mass()) / static_cast<double>(z) : 0.0;
    }

    void add(B y, U t, double gain, const V* observed = nullptr) {
        touched = t;
        ++uses;
        const double prev_credit = credit;
        credit += gain;
        ++count;
        if ((prev_credit >= -0.005 && credit < -0.005) || (gain < -0.05 && credit < 0.0)) {
            sign = -sign;
        }
        if (observed != nullptr) {
            const double eta = 1.0 / static_cast<double>(uses);
            for (int i = 0; i < Dim; ++i) {
                state[i] += eta * ((*observed)[i] - state[i]);
            }
        }
        int min_at = -1;
        double worst = merit(1u, static_cast<float>(gain));
        for (int i = 0; i < Slots; ++i) {
            if (mass[i] && outcome[i] == y) {
                ++mass[i];
                out_credit[i] += static_cast<float>(gain);
                return;
            }
            if (!mass[i]) { min_at = i; break; } // contiguous from first slot
            const double j = option(mass[i]);
            if (j >= price) continue;
            const double v = merit(i);
            if (v < price && v < worst) { worst = v; min_at = i; }
        }
        if (min_at < 0 || (mass[min_at] && merit(1u,static_cast<float>(gain)) <= price)) return;
        outcome[min_at] = y;
        mass[min_at] = 1;
        out_credit[min_at] = static_cast<float>(gain);
    }

    void reward_outcome(B y, double gain) {
        for (int i = 0; i < Slots; ++i) {
            if (mass[i] && outcome[i] == y) {
                out_credit[i] += static_cast<float>(gain);
                return;
            }
        }
    }
};

struct Packed {
    K id{};
    U birth{};
    U touched{};
    U uses{};
    U count{};
    double credit{};
    double sign{1.0};
    V state{};
    B y{};
    B padding[3]{};
    U balance{};
    float out_credit0{};
    Stamp witness{};

    Item rebuild() const {
        Item v{};
        v.id = id;
        v.birth = birth;
        v.touched = touched;
        v.uses = uses;
        v.count = count;
        v.credit = credit;
        v.sign = sign ? sign : 1.0;
        v.state = state;
        v.mass[0] = balance;
        v.outcome[0] = y;
        v.out_credit[0] = out_credit0;
        v.witness = witness;
        return v;
    }
};

struct Place {
    Item item{};
    V orientation{};

    void load(const Item& v) {
        item = v;
        orientation = direction(v.id);
    }
};

struct Value {
    double option{};
    double net{};
};

struct Market {
    static constexpr size_t ways = 8;
    std::vector<Place> hot;
    std::vector<Packed> cold;
    size_t active{};
    size_t stored{};
    size_t fullBirth{};

    explicit Market(size_t bytes) {
        const size_t row_bytes = ways * sizeof(Place) + 2 * sizeof(Packed);
        const size_t rows = bytes / row_bytes;
        require(rows > 0, "market too small");
        hot.resize(ways * rows);
        cold.resize(2 * rows);
    }

    static constexpr size_t row_byte_size() {
        return ways * sizeof(Place) + 2 * sizeof(Packed);
    }

    size_t space() const {
        return hot.capacity() * sizeof(Place) + cold.capacity() * sizeof(Packed);
    }

    size_t start(K id) const {
        return (mix(id) % (hot.size() / ways)) * ways;
    }

    size_t lower(K id) const {
        return mix(id + 11ULL) % cold.size();
    }

    Value estimate(const Item& v, U t, double rent = price) const {
        if (!v.id) return {};
        const double raw_age = static_cast<double>(t >= v.touched ? (t - v.touched) : 0u);
        const double horizon = 32.0 * std::sqrt(static_cast<double>(hot.size()));
        const double age = (raw_age > horizon)
            ? (raw_age + (raw_age - horizon) * (raw_age - horizon) / horizon)
            : raw_age;
        const double demand = (v.uses + 1.0) / (age + std::sqrt(static_cast<double>(hot.size())) + v.uses);
        const double j = demand * value(0.5, 1.0 / (1.0 + v.uses));
        return {j, j + demand * v.credit / (v.uses + 1.0) - rent};
    }

    void test(const Item& item, Bill& b) const {
        if (!item.witness.valid()) {
            ++b.broken;
            require(false, "witness integrity");
        }
    }

    Item lookup(K id, Bill& b, V* axis = nullptr) const {
        if (!id) return {};
        const size_t s = start(id);
        b.search += ways * price;
        for (size_t j = s; j < s + ways; ++j) {
            if (hot[j].item.id == id) {
                const auto& v = hot[j].item;
                test(v, b);
                if (axis) *axis = hot[j].orientation;
                b.read += price;
                return v;
            }
        }
        const auto& p = cold[lower(id)];
        b.search += price;
        if (p.id == id) {
            auto v = p.rebuild();
            test(v, b);
            if (axis) *axis = direction(id);
            b.reconstruct += price;
            b.read += price;
            return v;
        }
        return {};
    }

    bool probe_exists(K id, Bill& b) const {
        if (!id) return false;
        const size_t s = start(id);
        b.search += ways * price;
        for (size_t j = s; j < s + ways; ++j) {
            if (hot[j].item.id == id) {
                b.read += price;
                return true;
            }
        }
        b.search += price;
        return cold[lower(id)].id == id;
    }

    void reward(K id, U t, double gain, Bill& b, int out_hint = -1) {
        if (!id) return;
        const size_t s = start(id);
        b.search += ways * price;
        for (size_t j = s; j < s + ways; ++j) {
            if (hot[j].item.id == id) {
                auto& v = hot[j].item;
                const double prev_credit = v.credit;
                v.credit += gain;
                v.touched = t;
                ++v.uses;
                if ((prev_credit >= -0.005 && v.credit < -0.005) || (gain < -0.05 && v.credit < 0.0)) {
                    v.sign = -v.sign;
                }
                if (out_hint >= 0) v.reward_outcome(static_cast<B>(out_hint), gain);
                b.read += price;
                return;
            }
        }
        auto& p = cold[lower(id)];
        b.search += price;
        if (p.id == id) {
            const double prev_credit = p.credit;
            p.credit += gain;
            p.touched = t;
            ++p.uses;
            if ((prev_credit >= -0.005 && p.credit < -0.005) || (gain < -0.05 && p.credit < 0.0)) {
                p.sign = -p.sign;
            }
            if (out_hint >= 0 && p.y == static_cast<B>(out_hint)) {
                p.out_credit0 += static_cast<float>(gain);
            }
            b.protect += price;
        }
    }

    bool learn(K id, B y, U t, double credit, Bill& b, Stamp parent = {},
               double parent_sign = 1.0, const V* observed = nullptr,
               bool allow_create = true) {
        if (!id) return false;
        const size_t s = start(id);
        b.search += ways * price;
        for (size_t j = s; j < s + ways; ++j) {
            if (hot[j].item.id == id) {
                auto& v = hot[j].item;
                test(v, b);
                v.add(y, t, credit, observed);
                b.read += price;
                return true;
            }
        }
        auto& source = cold[lower(id)];
        b.search += price;
        const bool back = (source.id == id);
        if (!back && !allow_create) {
            return false;
        }
        Item cand{};
        if (back) {
            cand = source.rebuild();
            b.reconstruct += price;
        } else {
            cand.id = id;
            cand.birth = t;
            cand.sign = (parent_sign < 0.0) ? -1.0 : 1.0;
            cand.state = {};
            cand.witness = parent;
        }
        cand.add(y, t, credit, observed);
        test(cand, b);
        ++b.opens;

        const double offer = estimate(cand, t).net - price;
        // Bill::quote is strictly pre-observation inside ask() — never mutate b.quote here.

        double best = 0.0;
        size_t where = s;
        bool delegate = false;
        const double coldRent = price * static_cast<double>(sizeof(Packed)) / static_cast<double>(sizeof(Place));

        for (size_t j = s; j < s + ways; ++j) {
            const auto& old = hot[j].item;
            if (!old.id) {
                best = offer;
                where = j;
                delegate = false;
                break;
            }
            const Value keep = estimate(old, t);
            const double remove = offer - keep.net - price;
            if (keep.option < price && remove > best) {
                best = remove;
                where = j;
                delegate = false;
            }
            if (old.count != old.mass[0]) continue;
            const auto& dest = cold[lower(old.id)];
            b.search += price;
            const auto loss = estimate(dest.rebuild(), t, coldRent);
            if (dest.id != id && loss.option >= coldRent) continue;
            const double assign = offer - keep.net + estimate(old, t, coldRent).net -
                                  std::max(0.0, loss.net) - price * (1.0 + 1.0 / (old.uses + 1.0));
            if (assign > best) {
                best = assign;
                where = j;
                delegate = true;
            }
        }

        if (best <= 0.0) {
            if (back) {
                if (y == source.y) {
                    ++source.balance;
                    ++source.count;
                    source.out_credit0 += static_cast<float>(credit);
                    source.touched = t;
                    ++source.uses;
                    const double prev_credit = source.credit;
                    source.credit += credit;
                    if ((prev_credit >= -0.005 && source.credit < -0.005) || (credit < -0.05 && source.credit < 0.0)) {
                        source.sign = -source.sign;
                    }
                    if (observed != nullptr) {
                        const double eta = 1.0 / static_cast<double>(source.uses);
                        for (int i = 0; i < Dim; ++i) {
                            source.state[i] += eta * ((*observed)[i] - source.state[i]);
                        }
                    }
                }
                // If y != source.y and promotion failed (best <= 0.0):
                // non-destructively preserve source.y, source.balance, source.count (always count == balance).
                b.protect += price;
            }
            return false;
        }

        if (back) {
            source = {};
            --stored;
        }
        const auto old = hot[where].item;
        if (old.id) {
            test(old, b);
            if (delegate) {
                auto& d = cold[lower(old.id)];
                if (!d.id) {
                    ++stored;
                } else {
                    ++b.retire;
                }
                d = {old.id, old.birth, old.touched, old.uses, old.count, old.credit, old.sign,
                     old.state, old.outcome[0], {}, old.mass[0], old.out_credit[0], old.witness};
                b.protect += price;
            } else {
                ++b.retire;
                b.read += price;
            }
            ++b.reuse;
        } else {
            ++active;
        }
        if (!back) {
            ++b.births;
            if (active == hot.size()) ++fullBirth;
        }
        hot[where].load(cand);
        b.read += price;
        return true;
    }

    K hash() const {
        return pairkey(hashmem(hot.data(), hot.size() * sizeof(Place)),
                       hashmem(cold.data(), cold.size() * sizeof(Packed)));
    }
};

}  // namespace field
