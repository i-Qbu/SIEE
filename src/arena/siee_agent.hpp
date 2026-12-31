#pragma once
#include "api.hpp"
#include "../core/siee_ref.hpp"
#include "../cuda/siee_decoder.cuh"
#include <cstdlib>
#include <string_view>

namespace e7 {

class SieeAgent final : public Agent {
    Config cfg_{};
    field::Mode mode_{field::Mode::Ordinary};
    bool use_cuda_{true};
    bool use_resident_{true};
    void* cuda_{nullptr};
    size_t theta_bytes_{field::RefDecoder::theta_bytes()};
    std::unique_ptr<field::Field> field_;
    field::Scratch scratch_;
    std::unique_ptr<field::RefDecoder> cpu_dec_;
    field::MultiWire wire_{};
    field::Cloud cloud_{};
    double receipts_[field::MaxVotes]{};
    std::vector<uint8_t> theta_shadow_;
    bool theta_dirty_{false};

    struct Snapshot {
        bool valid{false};
        double ema_loss{};
        double arrears{};
        double carry_sign{1.0};
        field::B prev_carry_ans{};
        field::U past{};
        field::K history{};
        field::Stamp carry{};
        field::Contact contact{};
        field::WorkingSet ws{};
        field::Judge judge{};
        field::Record tape_r{};
        std::vector<field::U> tape_last1;
        std::vector<field::U> tape_last2;
        std::vector<field::Link> tape_data;
        std::vector<field::Walk> tape_wave;
        field::U tape_used{};
        std::vector<field::Place> market_hot;
        std::vector<field::Packed> market_cold;
        size_t market_active{};
        size_t market_stored{};
        size_t market_fullBirth{};
        std::vector<uint8_t> theta;
    };
    Snapshot backup_{};

    static field::Mode parse_mode(const std::string& arm) {
        if (arm == "SIEE") return field::Mode::Ordinary;
        if (arm == "OFF") return field::Mode::Drop;
        if (arm == "SHUFFLE") return field::Mode::Permute;
        throw std::runtime_error("unknown SIEE arm: " + arm);
    }

    void sync_theta_shadow() const {
        if (!theta_dirty_) return;
        auto* self = const_cast<SieeAgent*>(this);
        if (use_cuda_) {
            siee_cuda_save(cuda_, self->theta_shadow_.data(), theta_bytes_);
        } else {
            cpu_dec_->save_to(self->theta_shadow_.data());
        }
        self->theta_dirty_ = false;
    }

public:
    SieeAgent(const Config& cfg, bool use_cuda = true, bool use_resident = true)
        : cfg_(cfg),
          mode_(parse_mode(cfg.arm)),
          use_cuda_(use_cuda),
          use_resident_(use_resident),
          scratch_(field::Field::tape_cap_for_scale(cfg.scale)),
          theta_shadow_(theta_bytes_, 0) {
        check(cfg.scale == 0 || cfg.scale == 1, "invalid SIEE scale");
        check(cfg.gpu == 0 || cfg.gpu == 1, "invalid SIEE gpu");
        if (use_cuda_) {
            cuda_ = siee_cuda_create(cfg.gpu, use_resident_ ? 1 : 0, 0.9995);
            if (use_resident_) {
                siee_cuda_resident_stop(cuda_);
            }
            theta_bytes_ = siee_cuda_snapshot_bytes(cuda_);
            check(theta_bytes_ == field::RefDecoder::theta_bytes(), "theta size mismatch");
        } else {
            cpu_dec_ = std::make_unique<field::RefDecoder>();
        }
        field_ = std::make_unique<field::Field>(mode_, cfg.scale, theta_bytes_, 0.995, 0.9995);
        const size_t cap = (cfg_.scale ? 16 : 4) * MiB;
        check(field_->persistent_bytes(theta_bytes_) <= cap, "SIEE persistent budget exceeded");
    }

    ~SieeAgent() override {
        if (cuda_) {
            siee_cuda_destroy(cuda_);
            cuda_ = nullptr;
        }
    }

    SieeAgent(const SieeAgent&) = delete;
    SieeAgent& operator=(const SieeAgent&) = delete;

    void census() const {
        const auto& m = field_->market;
        std::cerr << "arena " << field_->tape.r.t << " " << m.active << " " << m.hot.size()
                  << " " << m.stored << " " << m.cold.size() << " " << m.fullBirth << "\n";
    }

    void save() override {
        check(!backup_.valid, "nested SIEE save");
        sync_theta_shadow();
        backup_.valid = true;
        backup_.ema_loss = field_->ema_loss;
        backup_.arrears = field_->arrears;
        backup_.carry_sign = field_->carry_sign;
        backup_.prev_carry_ans = field_->prev_carry_ans;
        backup_.past = field_->past;
        backup_.history = field_->history;
        backup_.carry = field_->carry;
        backup_.contact = field_->contact;
        backup_.ws = field_->ws;
        backup_.judge = field_->judge;
        backup_.tape_r = field_->tape.r;
        backup_.tape_last1 = field_->tape.last1;
        backup_.tape_last2 = field_->tape.last2;
        backup_.tape_data = field_->tape.data;
        backup_.tape_wave = field_->tape.wave;
        backup_.tape_used = field_->tape.used;
        backup_.market_hot = field_->market.hot;
        backup_.market_cold = field_->market.cold;
        backup_.market_active = field_->market.active;
        backup_.market_stored = field_->market.stored;
        backup_.market_fullBirth = field_->market.fullBirth;
        backup_.theta = theta_shadow_;
    }

    void restore() override {
        check(backup_.valid, "missing SIEE save");
        field_->ema_loss = backup_.ema_loss;
        field_->arrears = backup_.arrears;
        field_->carry_sign = backup_.carry_sign;
        field_->prev_carry_ans = backup_.prev_carry_ans;
        field_->past = backup_.past;
        field_->history = backup_.history;
        field_->carry = backup_.carry;
        field_->contact = backup_.contact;
        field_->ws = backup_.ws;
        field_->judge = backup_.judge;
        field_->tape.r = backup_.tape_r;
        field_->tape.last1 = backup_.tape_last1;
        field_->tape.last2 = backup_.tape_last2;
        field_->tape.data = backup_.tape_data;
        field_->tape.wave = backup_.tape_wave;
        field_->tape.used = backup_.tape_used;
        field_->market.hot = backup_.market_hot;
        field_->market.cold = backup_.market_cold;
        field_->market.active = backup_.market_active;
        field_->market.stored = backup_.market_stored;
        field_->market.fullBirth = backup_.market_fullBirth;
        theta_shadow_ = backup_.theta;
        if (use_cuda_) {
            siee_cuda_restore(cuda_, theta_shadow_.data(), theta_bytes_);
        } else {
            cpu_dec_->restore_from(theta_shadow_.data());
        }
        theta_dirty_ = false;
        backup_.valid = false;
    }

    void train(Bytes x, Bytes starts, Bytes, const Score& score) override {
        check(x.size() == starts.size(), "SIEE input/starts size mismatch");
        if (!backup_.valid) census();
        struct ResidentGuard {
            void* handle{nullptr};
            bool active{false};
            ResidentGuard(void* h, bool start) : handle(h), active(h && start) {
                if (active) siee_cuda_resident_start(handle);
            }
            ~ResidentGuard() {
                if (active) siee_cuda_resident_stop(handle);
            }
        } guard(cuda_, use_cuda_ && use_resident_);
        std::array<double, field::ABC> p_out{};
        for (size_t i = 0; i < x.size(); ++i) {
            check(starts[i] <= 1, "invalid boundary flag");
            field::Bill step_bill{};
            field_->ask(starts[i] != 0, wire_, scratch_, step_bill);

            if (use_cuda_) {
                siee_cuda_step_predict(cuda_, &wire_, cloud_.p);
            } else {
                cpu_dec_->predict(wire_, cloud_);
            }
            std::memcpy(p_out.data(), cloud_.p, sizeof(p_out));

            if (use_cuda_) {
                siee_cuda_step_observe(cuda_, x[i], receipts_);
            } else {
                cpu_dec_->observe(wire_, x[i], receipts_);
            }
            theta_dirty_ = true;

            field::Trace ftr{};
            field_->observe(x[i], wire_, cloud_, receipts_, scratch_, step_bill, &ftr);

            Trace tr{};
            tr.search = ftr.search;
            tr.hold = ftr.hold;
            tr.protect = ftr.protect;
            tr.reconstruct = ftr.reconstruct;
            tr.read = ftr.read;
            tr.credit = ftr.credit;
            tr.future = ftr.future;
            tr.births = ftr.births;
            tr.reuse = ftr.reuse;
            tr.retire = ftr.retire;
            tr.broken = ftr.broken;
            tr.opens = ftr.opens;
            tr.chain = ftr.chain;
            tr.depth = ftr.depth;
            tr.quote = ftr.quote;
            tr.flags = ftr.flags;
            score(i, p_out.data(), tr);
        }
    }

    void eval(Bytes x, Bytes starts, const Score& score,
              Intervention how = Intervention::None, Key = 0) override {
        check(how == Intervention::None, "use arms for causal intervention");
        save();
        train(x, starts, {}, score);
        restore();
    }

    Key hash() const override {
        sync_theta_shadow();
        const field::K th = field::hashmem(theta_shadow_.data(), theta_bytes_);
        return field::pairkey(field_->hash(), th);
    }

    Memory memory() const override {
        const size_t pers = field_->persistent_bytes(theta_bytes_);
        const size_t transient = scratch_.space() + sizeof(field::MultiWire) + sizeof(field::Cloud) +
                                 theta_bytes_ + (backup_.valid ? pers : 0) +
                                 (cpu_dec_ ? cpu_dec_->transient_bytes() : 0);
        return {pers, pers + transient};
    }

    void finish() override {
        if (!backup_.valid) census();
        if (cuda_) {
            siee_cuda_resident_stop(cuda_);
        }
    }

    void sync() override {}

    const field::Field& field() const { return *field_; }
};

inline std::unique_ptr<Agent> make_pure(const Config& c) {
    const char* sync_env = std::getenv("SIEE_CUDA_SYNC");
    const bool use_resident = !(sync_env && std::string_view(sync_env) == "1");
    return std::make_unique<SieeAgent>(c, true, use_resident);
}

}  // namespace e7
