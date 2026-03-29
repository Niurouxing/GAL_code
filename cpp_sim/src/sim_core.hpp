#pragma once

#include <cstdint>
#include <optional>
#include <random>
#include <string>
#include <vector>

struct SimConfig {
    int num_lands = 500;
    int initial_families = 500;
    double start_wealth = 2000.0;

    double gross_income_per_land = 2000.0;
    double gardener_upkeep = 50.0;

    double saio_cost = 500.0;
    int courtship_time = 10;
    int global_saios_per_year = 50;

    double p_approval = 0.5;
    double p_male = 0.5;
    int adult_age = 16;

    int sim_steps = 5000;

    double ema_alpha = 0.1;
    double urgency_markup = 0.1;
    double wealth_flex = 0.02;

    double initial_beauty_mean = 50.0;
    double beauty_std = 10.0;
    int saio_selectivity = 30;
    double beauty_mutation = 2.0;
    double gene_mixing_rate = 0.002;
};

struct SimSummary {
    int quota = 0;
    double approval = 0.0;
    int steps = 0;
    double avg_gini_last500 = 0.0;
    int active_fams_end = 0;
    int extinct_family_count = 0;
    std::optional<double> mean_extinct_family_lifespan;
    double final_saio_price = 0.0;
    double final_reserve_ratio = 0.0;
    double final_noble_beauty = 50.0;
    double final_commoner_beauty = 50.0;
    double runtime_s = 0.0;
};

struct SimResult {
    SimSummary summary;

    std::vector<double> history_gini;
    std::vector<int> history_active_fams;
    std::vector<double> history_saio_price;
    std::vector<double> history_wealth_income_ratio;
    std::vector<double> history_noble_beauty;
    std::vector<double> history_commoner_beauty;
    std::vector<int> dead_family_lifespans;

    std::vector<int> top_family_ids;
    std::vector<std::vector<int>> top_family_histories;
    std::vector<int> top_family_birth_year;
    std::vector<int> top_family_death_year;
    std::vector<int> top_family_is_dead;
    std::vector<int> top_family_lifespan;
    std::vector<int> top_family_max_lands;
};

class Simulator {
public:
    Simulator(SimConfig config, std::uint64_t seed);
    SimSummary run();
    SimResult run_detailed();

private:
    struct Kuge {
        int id = 0;
        int age = 0;
        double beauty = 50.0;
        int lifespan = 65;
        bool is_alive = true;
        bool is_courting = false;
    };

    struct Courtship {
        int gardener_id = 0;
        double investment = 0.0;
        int time_remaining = 0;
    };

    struct Family {
        int id = 0;
        double wealth = 0.0;
        int lands = 0;

        bool is_dead = false;
        int total_born_boys = 0;
        int birth_year = 0;
        std::optional<int> death_year;
        int courtship_penalty_count = 0;

        std::vector<Kuge> kuges;
        std::vector<Courtship> active_courtships;
        std::vector<int> history_lands;
    };

    struct Bid {
        int family_idx = -1;
        int gardener_id = -1;
        double price = 0.0;
    };

    SimConfig config_;
    std::mt19937_64 rng_;

    int current_step_ = 0;
    int next_family_id_ = 0;
    int global_gardener_counter_ = 0;

    int unowned_lands_ = 0;
    double ema_price_ = 0.0;
    double commoner_beauty_mean_ = 50.0;

    std::vector<Family> families_;
    std::vector<int> dead_family_lifespans_;

    std::vector<double> history_gini_;
    std::vector<int> history_active_fams_;
    std::vector<double> history_saio_price_;
    std::vector<double> history_wealth_income_ratio_;
    std::vector<double> history_noble_beauty_;
    std::vector<double> history_commoner_beauty_;

    int randint(int low_inclusive, int high_inclusive);
    double rand_uniform(double low, double high);
    double rand_normal(double mean, double stddev);
    bool bernoulli(double p);

    Kuge make_gardener(int age, double beauty);
    int alive_gardener_count(const Family& f) const;
    int adult_alive_gardener_count(const Family& f) const;

    void process_aging_and_death(Family& f);
    void collect_income(Family& f);
    void process_courtships(Family& f);
    std::vector<Bid> generate_bids(const Family& f, int family_idx);

    void step();
    double compute_avg_last(const std::vector<double>& series, int last_n) const;
};

std::string summary_to_json(const SimSummary& s);
std::string result_to_json(const SimResult& r);
