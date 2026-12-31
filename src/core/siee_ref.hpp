#pragma once
#include <algorithm>
#include <array>
#include <cstring>
#include <memory>
#include <span>
#include <vector>
#include "siee_core.hpp"

namespace field {

// CPU mixed-precision reference decoder matching CUDA equations identically (with true counterfactual LOO).
struct RefDecoder {
    float theta[NumHeads][ABC][8]{};
    double lambda_dec{0.9995};

    struct Cache {
        std::array<std::array<float, ABC>, MaxVotes> dot_tx{};
        std::array<std::array<float, ABC>, MaxVotes> z_k{};
        std::array<float, ABC> u{};
        double U_sum{};
        Cloud p_final{};
        uint32_t n_votes{};
        bool valid{};
    };

    std::unique_ptr<Cache> cache;

    RefDecoder() : cache(std::make_unique<Cache>()) { reset(0.9995); }

    RefDecoder(const RefDecoder& o) : lambda_dec(o.lambda_dec), cache(std::make_unique<Cache>()) {
        std::memcpy(theta, o.theta, sizeof(theta));
    }

    RefDecoder& operator=(const RefDecoder& o) {
        if (this != &o) {
            std::memcpy(theta, o.theta, sizeof(theta));
            lambda_dec = o.lambda_dec;
            if (!cache) cache = std::make_unique<Cache>();
            cache->valid = false;
        }
        return *this;
    }

    void reset(double lambda = 0.9995) {
        std::memset(theta, 0, sizeof(theta));
        lambda_dec = lambda;
        if (!cache) cache = std::make_unique<Cache>();
        cache->valid = false;
    }

    static constexpr size_t theta_bytes() { return sizeof(theta); }

    size_t transient_bytes() const { return sizeof(Cache); }

    K hash() const { return hashmem(theta, sizeof(theta)); }

    void save_to(void* dst) const { std::memcpy(dst, theta, sizeof(theta)); }

    void restore_from(const void* src) {
        std::memcpy(theta, src, sizeof(theta));
        if (cache) cache->valid = false;
    }

    static double sum256(const float* x) {
        double lanes[32]{};
        for(int i=0;i<ABC;++i) lanes[i%32]+=x[i];
        for(int d=16;d;d/=2) for(int i=0;i<d;++i) lanes[i]+=lanes[i+d];
        return lanes[0];
    }
    static double loss(const float* u, B y, double inv) {
        double lanes[32]{};
        for(int i=0;i<ABC;++i) {
            const double p=(1-tail)*(double(u[i])*inv)+tail/ABC;
            lanes[i%32]+=p*p;
        }
        for(int d=16;d;d/=2) for(int i=0;i<d;++i) lanes[i]+=lanes[i+d];
        return 0.5*(1+lanes[0])-((1-tail)*(double(u[y])*inv)+tail/ABC);
    }
    // Replay with the same ordered FP32 additions, including the base cloud.
    void replay(const MultiWire& w, int toggle, float* u) {
        Cache& c=*cache;
        constexpr float w0=1.f/ABC;
        float W=w0,b[ABC],weights[MaxVotes];
        for(int i=0;i<ABC;++i) u[i]=b[i]=w0*float(w.prior[i]);
        for(int k=0;k<int(c.n_votes);++k) {
            float wk=w.votes[k].weight;
            if(k==toggle) wk=wk>0.f?0.f:1.f;
            weights[k]=wk;
            if(wk<=0.f) continue;
            W+=wk;
            for(int i=0;i<ABC;++i) b[i]+=wk*w.votes[k].p[i];
        }
        const float inv=1.f/W;
        for(unsigned k=0;k<c.n_votes;++k) {
            const float wk=weights[k];
            if(wk<=0.f) continue;
            for(int i=0;i<ABC;++i) {
                const float z=b[i]*inv+c.dot_tx[k][i];
                if(toggle<0) c.z_k[k][i]=z;
                u[i]+=wk*(w.votes[k].p[i]+(z>0.f?z:0.f));
            }
        }
    }
    void predict(const MultiWire& wire, Cloud& out) {
        Cache& c=*cache;
        c.n_votes=std::min<uint32_t>(wire.n_votes,MaxVotes);
        for(unsigned k=0;k<c.n_votes;++k) {
            const auto& v=wire.votes[k];
            for(int i=0;i<ABC;++i) {
                float d=0;
                for(int j=0;j<Dim;++j) d+=theta[v.head_id%NumHeads][i][j]*v.x[j];
                c.dot_tx[k][i]=d;
            }
        }
        replay(wire,-1,c.u.data());
        c.U_sum=sum256(c.u.data());
        const double inv=1.0/c.U_sum;
        for(int i=0;i<ABC;++i)
            c.p_final.p[i]=out.p[i]=(1-tail)*(double(c.u[i])*inv)+tail/ABC;
        c.valid=true;
    }
    void observe(const MultiWire& wire, B y_obs, double* receipts_out) {
        if(!cache->valid) { Cloud tmp{}; predict(wire,tmp); }
        Cache& c=*cache;
        const uint32_t K_votes=c.n_votes;
        const double hb_final=loss(c.u.data(),y_obs,1.0/c.U_sum);
        float cf[ABC];
        for(unsigned k=0;k<K_votes;++k) {
            replay(wire,int(k),cf);
            const double h=loss(cf,y_obs,1.0/sum256(cf));
            receipts_out[k]=wire.votes[k].weight>0.f?h-hb_final:hb_final-h;
        }

        // 2. Apply forgetting once per distinct touched head per step.
        bool touched[NumHeads]{};
        for (uint32_t k = 0; k < K_votes; ++k) {
            if (wire.votes[k].weight > 0.0f) {
                touched[wire.votes[k].head_id % NumHeads] = true;
            }
        }
        if (lambda_dec < 1.0) {
            for (int h = 0; h < NumHeads; ++h) {
                if (!touched[h]) continue;
                for (int y = 0; y < ABC; ++y) {
                    for (int i = 0; i < Dim; ++i) {
                        theta[h][y][i] = theta[h][y][i] * float(lambda_dec);
                    }
                }
            }
        }

        // 3. Deterministic k = 0..K-1 online weight update.
        for (uint32_t k = 0; k < K_votes; ++k) {
            const VoteTransport& vt = wire.votes[k];
            if (vt.weight <= 0.0f) continue;
            const uint32_t h = vt.head_id % NumHeads;
            for (int y = 0; y < ABC; ++y) {
                const float target = (y == y_obs) ? 1.f : 0.f;
                const float err = target - c.z_k[k][y];
                for (int i = 0; i < Dim; ++i) {
                    theta[h][y][i] += vt.step[i] * err;
                }
            }
        }
        c.valid = false;
    }
};

struct RefEngine {
    Field field_state;
    Scratch scratch;
    RefDecoder decoder;
    MultiWire wire{};
    Cloud cloud{};
    Bill bill_total{};
    double receipts[MaxVotes]{};

    struct Snapshot {
        bool valid{};
        double ema_loss{};
        double arrears{};
        double carry_sign{1.0};
        B prev_carry_ans{};
        U past{};
        K history{};
        Stamp carry{};
        Contact contact{};
        WorkingSet ws{};
        Judge judge{};
        Record tape_r{};
        std::vector<U> tape_last1;
        std::vector<U> tape_last2;
        std::vector<Link> tape_data;
        std::vector<Walk> tape_wave;
        U tape_used{};
        std::vector<Place> market_hot;
        std::vector<Packed> market_cold;
        size_t market_active{};
        size_t market_stored{};
        size_t market_fullBirth{};
        float theta[NumHeads][ABC][8]{};
        Bill bill_total{};
    };

    std::unique_ptr<Snapshot> backup;

    explicit RefEngine(Mode m = Mode::Ordinary, int scale = 0,
                       double lambda_dec = 0.9995,
                       double lambda_lens = 0.995,
                       double lambda_dec_lens = 0.9995)
        : field_state(m, scale, RefDecoder::theta_bytes(), lambda_lens, lambda_dec_lens),
          scratch(Field::tape_cap_for_scale(scale)) {
        decoder.lambda_dec = lambda_dec;
    }

    const Cloud& predict_step(bool initial) {
        Bill step_bill{};
        field_state.ask(initial, wire, scratch, step_bill);
        decoder.predict(wire, cloud);
        bill_total.search += step_bill.search;
        bill_total.quote += step_bill.quote;
        bill_total.future += step_bill.future;
        bill_total.read += step_bill.read;
        bill_total.reconstruct += step_bill.reconstruct;
        bill_total.chain += step_bill.chain;
        bill_total.depth = std::max(bill_total.depth, step_bill.depth);
        last_ask_bill = step_bill;
        return cloud;
    }

    void observe_step(B y_obs, Trace* tr_out = nullptr) {
        decoder.observe(wire, y_obs, receipts);
        Bill step_bill = last_ask_bill;
        Trace tr{};
        field_state.observe(y_obs, wire, cloud, receipts, scratch, step_bill, &tr);

        bill_total.search += (step_bill.search - last_ask_bill.search);
        bill_total.hold += step_bill.hold;
        bill_total.protect += step_bill.protect;
        bill_total.reconstruct += (step_bill.reconstruct - last_ask_bill.reconstruct);
        bill_total.read += (step_bill.read - last_ask_bill.read);
        bill_total.quote += (step_bill.quote - last_ask_bill.quote);
        bill_total.credit += step_bill.credit;
        bill_total.future += (step_bill.future - last_ask_bill.future);
        bill_total.births += step_bill.births;
        bill_total.reuse += step_bill.reuse;
        bill_total.retire += step_bill.retire;
        bill_total.broken += step_bill.broken;
        bill_total.opens += step_bill.opens;
        bill_total.chain += (step_bill.chain - last_ask_bill.chain);
        bill_total.depth = std::max(bill_total.depth, step_bill.depth);

        if (tr_out) *tr_out = tr;
    }

    void observe(B y_obs, Trace* tr_out = nullptr) { observe_step(y_obs, tr_out); }

    template <class Callback>
    void predict(std::span<const B> bytes, std::span<const B> starts, Callback&& cb) {
        require(bytes.size() == starts.size(), "bytes/starts size mismatch");
        std::array<double, ABC> p_copy{};
        for (size_t i = 0; i < bytes.size(); ++i) {
            predict_step(starts[i] != 0);
            std::memcpy(p_copy.data(), cloud.p, sizeof(p_copy));
            Trace tr{};
            observe_step(bytes[i], &tr);
            cb(i, p_copy.data(), tr);
        }
    }

    template <class Callback>
    void predict(const B* bytes, const B* starts, size_t n, Callback&& cb) {
        predict(std::span<const B>(bytes, n), std::span<const B>(starts, n),
                std::forward<Callback>(cb));
    }

    void save() {
        if (!backup) backup = std::make_unique<Snapshot>();
        Snapshot& s = *backup;
        s.valid = true;
        s.ema_loss = field_state.ema_loss;
        s.arrears = field_state.arrears;
        s.carry_sign = field_state.carry_sign;
        s.prev_carry_ans = field_state.prev_carry_ans;
        s.past = field_state.past;
        s.history = field_state.history;
        s.carry = field_state.carry;
        s.contact = field_state.contact;
        s.ws = field_state.ws;
        s.judge = field_state.judge;
        s.tape_r = field_state.tape.r;
        s.tape_last1 = field_state.tape.last1;
        s.tape_last2 = field_state.tape.last2;
        s.tape_data = field_state.tape.data;
        s.tape_wave = field_state.tape.wave;
        s.tape_used = field_state.tape.used;
        s.market_hot = field_state.market.hot;
        s.market_cold = field_state.market.cold;
        s.market_active = field_state.market.active;
        s.market_stored = field_state.market.stored;
        s.market_fullBirth = field_state.market.fullBirth;
        decoder.save_to(s.theta);
        s.bill_total = bill_total;
    }

    void restore() {
        require(backup && backup->valid, "restore called before save");
        const Snapshot& s = *backup;
        field_state.ema_loss = s.ema_loss;
        field_state.arrears = s.arrears;
        field_state.carry_sign = s.carry_sign;
        field_state.prev_carry_ans = s.prev_carry_ans;
        field_state.past = s.past;
        field_state.history = s.history;
        field_state.carry = s.carry;
        field_state.contact = s.contact;
        field_state.ws = s.ws;
        field_state.judge = s.judge;
        field_state.tape.r = s.tape_r;
        field_state.tape.last1 = s.tape_last1;
        field_state.tape.last2 = s.tape_last2;
        field_state.tape.data = s.tape_data;
        field_state.tape.wave = s.tape_wave;
        field_state.tape.used = s.tape_used;
        field_state.market.hot = s.market_hot;
        field_state.market.cold = s.market_cold;
        field_state.market.active = s.market_active;
        field_state.market.stored = s.market_stored;
        field_state.market.fullBirth = s.market_fullBirth;
        decoder.restore_from(s.theta);
        bill_total = s.bill_total;
        last_ask_bill = {};
    }

    K hash() const {
        return pairkey(field_state.hash(), decoder.hash());
    }

    AgentMemory agent_memory() const {
        AgentMemory am{};
        am.theta_bytes = RefDecoder::theta_bytes();
        am.judge_bytes = sizeof(Judge);
        am.tape_bytes = field_state.tape.space();
        am.market_bytes = field_state.market.space();
        am.field_bytes = sizeof(Field);
        am.persistent = field_state.persistent_bytes(am.theta_bytes);
        am.peak = am.persistent + scratch.space() + decoder.transient_bytes() +
                  sizeof(MultiWire) + sizeof(Cloud);
        return am;
    }

    Memory memory() const { return agent_memory().to_memory(); }

    const Bill& bill() const { return bill_total; }
    const MultiWire& last_wire() const { return wire; }
    const Cloud& last_cloud() const { return cloud; }

private:
    Bill last_ask_bill{};
};

}  // namespace field
