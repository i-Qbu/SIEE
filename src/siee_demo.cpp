#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "arena/siee_agent.hpp"
#include "compositional_world.hpp"

namespace {

using e7::B;
using e7::Config;
using e7::Key;
using e7::Memory;
using e7::MiB;
using e7::SieeAgent;
using e7::Tape;
using siee::demo::CompositionalWorld;
using siee::demo::HeaderOrder;
using siee::demo::ProbeResult;

struct Options {
    int world_id = 301;
    int budget_mib = 16;
    bool use_cuda = false;
    bool all_k = false;
    int gpu_id = 0;
    std::string file_path;
};

int parse_int(const std::string& val, const char* name) {
    size_t pos = 0;
    const int parsed = std::stoi(val, &pos);
    if (pos != val.size()) {
        throw std::runtime_error(std::string("invalid integer for ") + name + ": " + val);
    }
    return parsed;
}

int budget_to_scale(int budget_mib) {
    if (budget_mib == 4) return 0;
    if (budget_mib == 16) return 1;
    throw std::runtime_error("--budget-mib must be 4 or 16");
}

std::unique_ptr<SieeAgent> make_agent(const Options& opt) {
#ifndef SIEE_WITH_CUDA
    if (opt.use_cuda) {
        throw std::runtime_error("this binary was built CPU-only; rebuild with `make cuda`");
    }
#endif
    Config cfg{};
    cfg.arm = "SIEE";
    cfg.scale = budget_to_scale(opt.budget_mib);
    cfg.gpu = opt.gpu_id;
    return std::make_unique<SieeAgent>(cfg, opt.use_cuda, /*use_resident=*/true);
}

std::vector<B> read_all_bytes(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("failed to open file: " + path);
    }
    return std::vector<B>(std::istreambuf_iterator<char>(in),
                          std::istreambuf_iterator<char>());
}

std::string hex64(Key v) {
    std::ostringstream oss;
    oss << "0x" << std::hex << std::setw(16) << std::setfill('0') << v;
    return oss.str();
}

void print_usage(std::ostream& out) {
    out << "Usage:\n"
        << "  siee_demo stream <file> [--budget-mib 4|16] [--cuda] [--gpu 0]\n"
        << "  siee_demo reversal [--world 301] [--budget-mib 4|16] [--all-k] [--cuda] [--gpu 0]\n"
        << "  siee_demo header-swap [--world 301] [--budget-mib 4|16] [--cuda] [--gpu 0]\n";
}

Options parse_flags(int argc, char** argv, int start_idx) {
    Options opt{};
    for (int i = start_idx; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--budget-mib" && i + 1 < argc) {
            opt.budget_mib = parse_int(argv[++i], "--budget-mib");
        } else if (arg == "--world" && i + 1 < argc) {
            opt.world_id = parse_int(argv[++i], "--world");
        } else if (arg == "--gpu" && i + 1 < argc) {
            opt.gpu_id = parse_int(argv[++i], "--gpu");
        } else if (arg == "--all-k") {
            opt.all_k = true;
        } else if (arg == "--cuda") {
            opt.use_cuda = true;
        } else if (arg == "--help" || arg == "-h") {
            print_usage(std::cout);
            std::exit(0);
        } else {
            throw std::runtime_error("unknown or incomplete argument: " + arg);
        }
    }
    return opt;
}

int cmd_stream(const Options& opt) {
    const std::vector<B> data = read_all_bytes(opt.file_path);
    if (data.empty()) {
        throw std::runtime_error("input file is empty: " + opt.file_path);
    }

    auto agent = make_agent(opt);
    const size_t n = data.size();
    const bool do_snapshot = (n >= 64);
    const size_t split = do_snapshot ? (n * 9) / 10 : n;
    const size_t tail_n = n - split;

    std::vector<B> head_starts(split, B(0));
    head_starts[0] = B(1);

    double total_bits = 0.0;
    double total_brier = 0.0;
    e7::Key retire = 0;

    const double t0 = e7::now();
    agent->train(std::span<const B>(data.data(), split), head_starts, {},
                 [&](size_t i, const double* p, const e7::Trace& tr) {
                     e7::proper(p);
                     total_bits += -std::log2(p[data[i]]);
                     total_brier += e7::half(p, data[i]);
                     retire += tr.retire;
                 });
    const double head_s = e7::now() - t0;

    double save_ms = 0.0;
    double restore_ms = 0.0;
    double tail_s = 0.0;
    Key saved_hash = 0;
    Key restored_hash = 0;
    Key tail_pred_hash_1 = 0;
    Key tail_pred_hash_2 = 0;

    if (do_snapshot) {
        std::vector<B> tail_starts(tail_n, B(0));
        tail_starts[0] = B(1);
        const auto tail_bytes = std::span<const B>(data.data() + split, tail_n);

        const double s0 = e7::now();
        agent->save();
        save_ms = (e7::now() - s0) * 1000.0;
        saved_hash = agent->hash();

        const double p0 = e7::now();
        agent->train(tail_bytes, tail_starts, {},
                     [&](size_t i, const double* p, const e7::Trace& tr) {
                         e7::proper(p);
                         total_bits += -std::log2(p[tail_bytes[i]]);
                         total_brier += e7::half(p, tail_bytes[i]);
                         retire += tr.retire;
                         tail_pred_hash_1 = e7::pred_hash(tail_pred_hash_1, p);
                     });
        tail_s = e7::now() - p0;

        const double r0 = e7::now();
        agent->restore();
        restore_ms = (e7::now() - r0) * 1000.0;
        restored_hash = agent->hash();

        agent->train(tail_bytes, tail_starts, {},
                     [&](size_t, const double* p, const e7::Trace&) {
                         e7::proper(p);
                         tail_pred_hash_2 = e7::pred_hash(tail_pred_hash_2, p);
                     });
    }

    const Memory mem = agent->memory();
    agent->finish();

    const double elapsed_s = head_s + tail_s;
    const double bpb = total_bits / static_cast<double>(n);
    const double mean_brier = total_brier / static_cast<double>(n);

    std::cout << std::fixed << std::setprecision(4);
    std::cout << "=== SIEE Online Stream Demo ===\n";
    std::cout << "Backend          : " << (opt.use_cuda ? "CUDA" : "CPU (reference core)") << "\n";
    std::cout << "Input file       : " << opt.file_path << " (" << n << " bytes)\n";
    std::cout << "State budget     : " << opt.budget_mib << " MiB (constant-size, no KV cache)\n";
    std::cout << "Persistent state : " << mem.persistent << " bytes ("
              << (static_cast<double>(mem.persistent) / static_cast<double>(MiB)) << " MiB)\n";
    std::cout << "Peak memory      : " << mem.peak << " bytes ("
              << (static_cast<double>(mem.peak) / static_cast<double>(MiB)) << " MiB)\n";
    std::cout << "Online BPB       : " << bpb << " bits/byte\n";
    std::cout << "Mean half-Brier  : " << mean_brier << "\n";
    std::cout << "Retirements      : " << retire << "\n";
    std::cout << "Elapsed time     : " << elapsed_s << " s ("
              << (elapsed_s > 0.0 ? static_cast<double>(n) / elapsed_s : 0.0) << " B/s)\n";
    if (do_snapshot) {
        const bool state_ok = (saved_hash == restored_hash);
        const bool replay_ok = (tail_pred_hash_1 == tail_pred_hash_2);
        std::cout << std::setprecision(2);
        std::cout << "Snapshot save    : " << save_ms << " ms (" << hex64(saved_hash) << ")\n";
        std::cout << "Snapshot restore : " << restore_ms << " ms (" << hex64(restored_hash) << ")\n";
        std::cout << "Exact replay     : "
                  << ((state_ok && replay_ok) ? "PASS (0 bit-diff)" : "FAIL")
                  << " [state=" << (state_ok ? "ok" : "mismatch")
                  << ", tail_pred=" << (replay_ok ? "ok" : "mismatch") << "]\n";
        if (!(state_ok && replay_ok)) {
            return 1;
        }
    }
    return 0;
}

struct CurveRow {
    int hits{};
    int both{};
    int first16{};
    int states_pred{};
    int ops_pred{};
    int ties{};
    double answer_bpb{};
    Key retire{};
    Key broken{};
};

struct CurveRun {
    std::array<CurveRow, 5> steps{};
    double train_s{};
    double probe_s{};
    Memory mem{};
};

CurveRun run_curve(const Options& opt,
                   int k,
                   bool hierarchical,
                   HeaderOrder order) {
    CompositionalWorld world(opt.world_id, hierarchical, order);
    auto agent = make_agent(opt);
    CurveRun out{};
    Key total_retire = 0;
    Key total_broken = 0;

    auto consume = [&](const Tape& t) {
        const double t0 = e7::now();
        agent->train(t.x, t.beg, {}, [&](size_t, const double* p, const e7::Trace& tr) {
            e7::proper(p);
            total_retire += tr.retire;
            total_broken += tr.broken;
        });
        agent->sync();
        out.train_s += e7::now() - t0;
    };

    // 8 prior blocks (32 KiB) before evaluating the target task.
    for (int slot = 0; slot < 8; ++slot) {
        consume(world.block(slot, k));
    }
    const auto eval_sides = world.probe(/*old_task=*/false, k);

    for (int step = 0; step <= 4; ++step) {
        if (step > 0) {
            consume(world.block(7 + step, k));
        }
        const ProbeResult pr = siee::demo::evaluate_probe(*agent, world, eval_sides);
        out.probe_s += pr.probe_seconds;
        out.steps[step] = {
            pr.hits, pr.both, pr.first16, pr.states_pred, pr.ops_pred,
            pr.ties, pr.answer_bpb, total_retire + pr.retire, total_broken + pr.broken
        };
    }

    out.mem = agent->memory();
    agent->finish();
    return out;
}

int cmd_reversal(const Options& opt) {
    const std::vector<int> ks = opt.all_k ? std::vector<int>{0, 1, 2, 4, 8}
                                          : std::vector<int>{0, 8};

    std::cout << "=== SIEE 5-Step Compositional Order Reversal Demo ===\n";
    std::cout << "Backend      : " << (opt.use_cuda ? "CUDA" : "CPU (reference core)") << "\n";
    std::cout << "World        : " << opt.world_id << " (Standard Header Order [task_id, x_0, ops, y])\n";
    std::cout << "State budget : " << opt.budget_mib << " MiB (32 KiB prior + 0..16 KiB target)\n\n";

    std::cout << "  k |   0 KiB |   4 KiB |   8 KiB |  12 KiB |  16 KiB | End Both |  Retire |   Time\n";
    std::cout << "----+---------+---------+---------+---------+---------+----------+---------+-------\n";

    CurveRun run_k0{};
    CurveRun run_k8{};
    double total_s = 0.0;

    for (int k : ks) {
        const CurveRun r = run_curve(opt, k, /*hierarchical=*/true, HeaderOrder::Standard);
        const double secs = r.train_s + r.probe_s;
        total_s += secs;
        std::cout << std::setw(3) << k << " |";
        for (int s = 0; s <= 4; ++s) {
            std::cout << std::setw(4) << r.steps[s].hits << "/256 |";
        }
        std::cout << std::setw(5) << r.steps[4].both << "/128 |"
                  << std::setw(8) << r.steps[4].retire << " |"
                  << std::fixed << std::setprecision(1) << std::setw(5) << secs << "s\n";
        if (k == 0) run_k0 = r;
        if (k == 8) run_k8 = r;
    }

    std::cout << "\nDelta (k=8 minus k=0):";
    for (int s = 0; s <= 4; ++s) {
        const int d = run_k8.steps[s].hits - run_k0.steps[s].hits;
        std::cout << " " << (s * 4) << "KiB=" << (d >= 0 ? "+" : "") << d;
    }
    std::cout << "\n";
    std::cout << "Note: Positive delta at 8 KiB flipping negative at 12-16 KiB reproduces the\n"
              << "Paper 5 experience-reversal effect (4-world total: 414 vs 84 -> 543 vs 922).\n";
    std::cout << std::fixed << std::setprecision(2)
              << "Total wall time: " << total_s << " s\n";
    return 0;
}

int cmd_header_swap(const Options& opt) {
    std::cout << "=== SIEE Header-Order Swap Diagnostic ===\n";
    std::cout << "Backend      : " << (opt.use_cuda ? "CUDA" : "CPU (reference core)") << "\n";
    std::cout << "World        : " << opt.world_id << " (k=0, 48 KiB online)\n";
    std::cout << "State budget : " << opt.budget_mib << " MiB\n\n";

    const CurveRun std_run = run_curve(opt, 0, /*hierarchical=*/true, HeaderOrder::Standard);
    const CurveRun swp_run = run_curve(opt, 0, /*hierarchical=*/true, HeaderOrder::Swapped);

    auto print_row = [](const char* label, const CurveRun& r) {
        const auto& e = r.steps[4];
        std::cout << std::left << std::setw(22) << label << std::right
                  << " | " << std::setw(3) << e.hits << "/256 ("
                  << std::fixed << std::setprecision(1) << std::setw(5)
                  << (100.0 * static_cast<double>(e.hits) / 256.0) << "%)"
                  << " | " << std::setw(3) << e.both << "/128"
                  << " | " << std::setw(2) << e.first16 << "/32"
                  << " | " << std::setw(3) << e.states_pred
                  << " | " << std::setw(3) << e.ops_pred
                  << " | " << std::setw(5) << (r.train_s + r.probe_s) << "s\n";
    };

    std::cout << "Header Order           | Comp. Hits       |    Both | Fst16 | St. | Ops |   Time\n";
    std::cout << "-----------------------+------------------+---------+-------+-----+-----+-------\n";
    print_row("Standard [id, x, ...]", std_run);
    print_row("Swapped  [x, id, ...]", swp_run);
    std::cout << "\nColumns St./Ops count top-1 predictions falling in state vs. operation symbols.\n"
              << "This exposes SIEE's strong input-order dependence (Paper 5 4-world: 922 -> 2,\n"
              << "with 995/1,024 top-1 predictions landing on operation symbols).\n";
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 2) {
            print_usage(std::cerr);
            return 1;
        }
        const std::string cmd = argv[1];
        if (cmd == "stream") {
            if (argc < 3) {
                print_usage(std::cerr);
                return 1;
            }
            Options opt = parse_flags(argc, argv, 3);
            opt.file_path = argv[2];
            return cmd_stream(opt);
        }
        if (cmd == "reversal") {
            return cmd_reversal(parse_flags(argc, argv, 2));
        }
        if (cmd == "header-swap") {
            return cmd_header_swap(parse_flags(argc, argv, 2));
        }
        if (cmd == "--help" || cmd == "-h") {
            print_usage(std::cout);
            return 0;
        }
        throw std::runtime_error("unknown command: " + cmd);
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
}
