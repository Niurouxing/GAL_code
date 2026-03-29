#include "sim_core.hpp"

#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

void print_usage() {
    std::cout
    << "Usage: gal_sim [options]\n"
    << "Core options:\n"
    << "  --quota N                 (global_saios_per_year, default 50)\n"
    << "  --approval X              (p_approval, default 0.5)\n"
    << "  --steps N                 (sim_steps, default 5000)\n"
    << "  --seed N                  (rng seed, default 12345)\n"
    << "\n"
    << "Population & economy:\n"
    << "  --num-lands N             (default 500)\n"
    << "  --initial-families N      (default 500)\n"
    << "  --start-wealth X          (default 2000)\n"
    << "  --income-per-land X       (default 2000)\n"
    << "  --kuge-upkeep X       (default 50)\n"
    << "\n"
    << "Courtship & market:\n"
    << "  --saio-cost X              (default 500)\n"
    << "  --courtship-time N        (default 10)\n"
    << "  --p-male X                (default 0.5)\n"
    << "  --adult-age N             (default 16)\n"
    << "  --ema-alpha X             (default 0.1)\n"
    << "  --urgency-markup X        (default 0.1)\n"
    << "  --wealth-flex X           (default 0.02)\n"
    << "\n"
    << "Beauty & genetics:\n"
    << "  --initial-beauty-mean X   (default 50)\n"
    << "  --beauty-std X            (default 10)\n"
    << "  --saio-selectivity N       (default 30)\n"
    << "  --beauty-mutation X       (default 2.0)\n"
    << "  --gene-mixing-rate X      (default 0.002)\n";
    std::cout
        << "\n"
        << "Output control:\n"
        << "  --summary-only            (print summary JSON only)\n";
}

}  // namespace

int main(int argc, char** argv) {
    SimConfig config;
    std::uint64_t seed = 12345;
    bool summary_only = false;

    try {
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            auto need_value = [&](const std::string& name) -> std::string {
                if (i + 1 >= argc) {
                    throw std::runtime_error("missing value for " + name);
                }
                return argv[++i];
            };

            if (arg == "--quota") {
                config.global_saios_per_year = std::stoi(need_value(arg));
            } else if (arg == "--approval") {
                config.p_approval = std::stod(need_value(arg));
            } else if (arg == "--steps") {
                config.sim_steps = std::stoi(need_value(arg));
            } else if (arg == "--seed") {
                seed = static_cast<std::uint64_t>(std::stoull(need_value(arg)));
            } else if (arg == "--num-lands") {
                config.num_lands = std::stoi(need_value(arg));
            } else if (arg == "--initial-families") {
                config.initial_families = std::stoi(need_value(arg));
            } else if (arg == "--start-wealth") {
                config.start_wealth = std::stod(need_value(arg));
            } else if (arg == "--income-per-land") {
                config.gross_income_per_land = std::stod(need_value(arg));
            } else if (arg == "--kuge-upkeep") {
                config.gardener_upkeep = std::stod(need_value(arg));
            } else if (arg == "--saio-cost") {
                config.saio_cost = std::stod(need_value(arg));
            } else if (arg == "--courtship-time") {
                config.courtship_time = std::stoi(need_value(arg));
            } else if (arg == "--p-male") {
                config.p_male = std::stod(need_value(arg));
            } else if (arg == "--adult-age") {
                config.adult_age = std::stoi(need_value(arg));
            } else if (arg == "--ema-alpha") {
                config.ema_alpha = std::stod(need_value(arg));
            } else if (arg == "--urgency-markup") {
                config.urgency_markup = std::stod(need_value(arg));
            } else if (arg == "--wealth-flex") {
                config.wealth_flex = std::stod(need_value(arg));
            } else if (arg == "--initial-beauty-mean") {
                config.initial_beauty_mean = std::stod(need_value(arg));
            } else if (arg == "--beauty-std") {
                config.beauty_std = std::stod(need_value(arg));
            } else if (arg == "--saio-selectivity") {
                config.saio_selectivity = std::stoi(need_value(arg));
            } else if (arg == "--beauty-mutation") {
                config.beauty_mutation = std::stod(need_value(arg));
            } else if (arg == "--gene-mixing-rate") {
                config.gene_mixing_rate = std::stod(need_value(arg));
            } else if (arg == "--summary-only") {
                summary_only = true;
            } else if (arg == "--help" || arg == "-h") {
                print_usage();
                return 0;
            } else {
                throw std::runtime_error("unknown argument: " + arg);
            }
        }

        if (config.initial_families <= 0) {
            throw std::runtime_error("--initial-families must be > 0");
        }
        if (config.num_lands < config.initial_families) {
            throw std::runtime_error("--num-lands must be >= --initial-families");
        }
        if (config.sim_steps <= 0) {
            throw std::runtime_error("--steps must be > 0");
        }
        if (config.global_saios_per_year < 0) {
            throw std::runtime_error("--quota must be >= 0");
        }
        if (config.saio_selectivity <= 0) {
            throw std::runtime_error("--saio-selectivity must be > 0");
        }
        if (config.courtship_time <= 0) {
            throw std::runtime_error("--courtship-time must be > 0");
        }
    } catch (const std::exception& e) {
        std::cerr << "Argument error: " << e.what() << "\n";
        print_usage();
        return 2;
    }

    Simulator sim(config, seed);
    if (summary_only) {
        const SimSummary summary = sim.run();
        std::cout << summary_to_json(summary) << "\n";
    } else {
        const SimResult result = sim.run_detailed();
        std::cout << result_to_json(result) << "\n";
    }
    return 0;
}
