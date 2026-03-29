#include "sim_core.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <numeric>
#include <sstream>

namespace {

double clamp(double x, double lo, double hi) {
    if (x < lo) return lo;
    if (x > hi) return hi;
    return x;
}

}  // namespace

Simulator::Simulator(SimConfig config, std::uint64_t seed)
    : config_(std::move(config)), rng_(seed) {
    unowned_lands_ = config_.num_lands;
    ema_price_ = config_.saio_cost;
    commoner_beauty_mean_ = config_.initial_beauty_mean;

    families_.reserve(static_cast<std::size_t>(config_.initial_families * 2));

    for (int i = 0; i < config_.initial_families; ++i) {
        Family f;
        f.id = i;
        f.wealth = config_.start_wealth;

        const int lands_to_give = config_.num_lands / config_.initial_families;
        f.lands = lands_to_give;
        unowned_lands_ -= lands_to_give;

        for (int j = 0; j < f.lands; ++j) {
            const int age = randint(config_.adult_age, 40);
            f.kuges.push_back(make_gardener(age, config_.initial_beauty_mean));
        }

        families_.push_back(std::move(f));
    }

    next_family_id_ = config_.initial_families;
}

int Simulator::randint(int low_inclusive, int high_inclusive) {
    std::uniform_int_distribution<int> dist(low_inclusive, high_inclusive);
    return dist(rng_);
}

double Simulator::rand_uniform(double low, double high) {
    std::uniform_real_distribution<double> dist(low, high);
    return dist(rng_);
}

double Simulator::rand_normal(double mean, double stddev) {
    std::normal_distribution<double> dist(mean, stddev);
    return dist(rng_);
}

bool Simulator::bernoulli(double p) {
    const double q = clamp(p, 0.0, 1.0);
    std::bernoulli_distribution dist(q);
    return dist(rng_);
}

Simulator::Kuge Simulator::make_gardener(int age, double beauty) {
    Kuge g;
    g.id = ++global_gardener_counter_;
    g.age = age;
    g.beauty = beauty;
    g.lifespan = std::max(20, static_cast<int>(std::floor(rand_normal(65.0, 10.0))));
    g.is_alive = true;
    g.is_courting = false;
    return g;
}

int Simulator::alive_gardener_count(const Family& f) const {
    int count = 0;
    for (const auto& g : f.kuges) {
        if (g.is_alive) {
            ++count;
        }
    }
    return count;
}

int Simulator::adult_alive_gardener_count(const Family& f) const {
    int count = 0;
    for (const auto& g : f.kuges) {
        if (g.is_alive && g.age >= config_.adult_age) {
            ++count;
        }
    }
    return count;
}

void Simulator::process_aging_and_death(Family& f) {
    for (auto& g : f.kuges) {
        if (!g.is_alive) {
            continue;
        }
        g.age += 1;
        if (g.age >= g.lifespan) {
            g.is_alive = false;
            g.is_courting = false;
        }
    }

    f.kuges.erase(
        std::remove_if(
            f.kuges.begin(),
            f.kuges.end(),
            [](const Kuge& g) { return !g.is_alive; }),
        f.kuges.end());
}

void Simulator::collect_income(Family& f) {
    const double income = static_cast<double>(f.lands) * config_.gross_income_per_land;
    const double expenses = static_cast<double>(f.kuges.size()) * config_.gardener_upkeep;
    f.wealth += income - expenses;
    if (f.wealth < 0.0) {
        f.wealth = 0.0;
    }
}

void Simulator::process_courtships(Family& f) {
    std::vector<Courtship> surviving;
    surviving.reserve(f.active_courtships.size());

    for (auto c : f.active_courtships) {
        auto it = std::find_if(
            f.kuges.begin(),
            f.kuges.end(),
            [&](const Kuge& g) { return g.id == c.gardener_id; });

        if (it == f.kuges.end() || !it->is_alive) {
            continue;
        }

        c.time_remaining -= 1;
        if (c.time_remaining > 0) {
            surviving.push_back(c);
            continue;
        }

        it->is_courting = false;
        double prob_approval = config_.p_approval;
        if (f.courtship_penalty_count > 0) {
            prob_approval *= 0.5;
            f.courtship_penalty_count -= 1;
        }

        if (!bernoulli(prob_approval) || !bernoulli(config_.p_male)) {
            continue;
        }

        double saio_beauty = -1e9;
        for (int i = 0; i < config_.saio_selectivity; ++i) {
            saio_beauty = std::max(saio_beauty, rand_normal(commoner_beauty_mean_, config_.beauty_std));
        }

        double child_beauty = (it->beauty + saio_beauty) / 2.0 + rand_normal(0.0, config_.beauty_mutation);
        child_beauty = clamp(child_beauty, 0.0, 100.0);
        f.kuges.push_back(make_gardener(0, child_beauty));
        f.total_born_boys += 1;
    }

    f.active_courtships = std::move(surviving);
}

std::vector<Simulator::Bid> Simulator::generate_bids(const Family& f, int family_idx) {
    if (f.is_dead) {
        return {};
    }

    std::vector<int> available_indices;
    available_indices.reserve(f.kuges.size());
    for (std::size_t i = 0; i < f.kuges.size(); ++i) {
        const auto& g = f.kuges[i];
        if (g.is_alive && g.age >= config_.adult_age && !g.is_courting) {
            available_indices.push_back(static_cast<int>(i));
        }
    }

    if (available_indices.empty()) {
        return {};
    }

    std::vector<Bid> bids;
    bids.reserve(available_indices.size());

    const int target_gardeners = f.lands + 2;
    const int current_gardeners = static_cast<int>(f.kuges.size());
    const int deficit = target_gardeners - current_gardeners;

    double safe_wealth = std::max(0.0, f.wealth - (static_cast<double>(f.kuges.size()) * config_.gardener_upkeep));

    std::vector<int> used;
    used.reserve(available_indices.size());

    if (deficit > 0) {
        const double danger_level = (f.lands > 0) ? (static_cast<double>(deficit) / static_cast<double>(f.lands + 1)) : static_cast<double>(deficit);
        const double urgency_multiplier = 1.0 + (config_.urgency_markup * danger_level);

        const double denom = std::max(1e-9, config_.p_approval * config_.p_male);
        const int attempts_needed = static_cast<int>(std::floor(static_cast<double>(deficit) / denom));
        const int num_bids = std::min(attempts_needed, static_cast<int>(available_indices.size()));

        if (num_bids > 0) {
            const double surplus_wealth_per_bid = safe_wealth / static_cast<double>(num_bids);
            const double wealth_premium = surplus_wealth_per_bid * config_.wealth_flex;
            const double ideal_bid = (ema_price_ * urgency_multiplier) + wealth_premium;
            const double actual_bid = std::min(ideal_bid, surplus_wealth_per_bid);

            if (actual_bid >= config_.saio_cost) {
                for (int i = 0; i < num_bids; ++i) {
                    const double noisy_bid = actual_bid * (1.0 + rand_uniform(-0.1, 0.1));
                    const double final_bid = std::max(config_.saio_cost, noisy_bid);
                    bids.push_back(Bid{family_idx, f.kuges[available_indices[i]].id, final_bid});
                    used.push_back(available_indices[i]);
                    safe_wealth -= final_bid;
                }
            }
        }
    }

    if (safe_wealth > config_.saio_cost) {
        const double res_bid = ema_price_ * 1.05;
        for (const int idx : available_indices) {
            if (std::find(used.begin(), used.end(), idx) != used.end()) {
                continue;
            }
            const double noisy_bid = res_bid * (1.0 + rand_uniform(-0.05, 0.05));
            const double actual_res_bid = std::max(config_.saio_cost, noisy_bid);
            if (safe_wealth >= actual_res_bid) {
                bids.push_back(Bid{family_idx, f.kuges[idx].id, actual_res_bid});
                safe_wealth -= actual_res_bid;
            }
        }
    }

    return bids;
}

void Simulator::step() {
    for (auto& f : families_) {
        if (f.is_dead) {
            continue;
        }
        process_aging_and_death(f);
        collect_income(f);
        process_courtships(f);
    }

    for (auto& f : families_) {
        if (f.is_dead) {
            continue;
        }

        const int legal_capacity = alive_gardener_count(f);
        if (f.lands > legal_capacity) {
            unowned_lands_ += (f.lands - legal_capacity);
            f.lands = legal_capacity;
        }

        if (f.lands == 0 && legal_capacity == 0) {
            f.is_dead = true;
            f.death_year = current_step_;
            dead_family_lifespans_.push_back(current_step_ - f.birth_year);
        }
    }

    std::vector<int> active_idxs;
    active_idxs.reserve(families_.size());
    for (std::size_t i = 0; i < families_.size(); ++i) {
        if (!families_[i].is_dead) {
            active_idxs.push_back(static_cast<int>(i));
        }
    }

    std::sort(active_idxs.begin(), active_idxs.end(), [&](int a, int b) {
        return families_[a].wealth > families_[b].wealth;
    });

    for (const int idx : active_idxs) {
        auto& f = families_[idx];
        const int adult_count = adult_alive_gardener_count(f);
        const int extra = adult_count - f.lands;
        if (extra <= 0 || unowned_lands_ <= 0) {
            continue;
        }
        const int take = std::min(extra, unowned_lands_);
        f.lands += take;
        unowned_lands_ -= take;
    }
    

    if (unowned_lands_ > 0) {
        double total_active_wealth = 0.0;
        for (const int idx : active_idxs) {
            total_active_wealth += families_[idx].wealth;
        }

        if (total_active_wealth >= config_.start_wealth && total_active_wealth > 0.0) {
            for (const int idx : active_idxs) {
                auto& f = families_[idx];
                f.wealth -= config_.start_wealth * (f.wealth / total_active_wealth);
                if (f.wealth < 0.0) {
                    f.wealth = 0.0;
                }
            }

            Family newcomer;
            newcomer.id = next_family_id_++;
            newcomer.wealth = config_.start_wealth;
            newcomer.birth_year = current_step_;
            newcomer.courtship_penalty_count = 3;
            newcomer.lands = 1;
            newcomer.kuges.push_back(make_gardener(20, config_.initial_beauty_mean));
            families_.push_back(std::move(newcomer));
            unowned_lands_ -= 1;
        }
    }

    std::vector<Bid> all_bids;
    for (std::size_t i = 0; i < families_.size(); ++i) {
        auto bids = generate_bids(families_[i], static_cast<int>(i));
        all_bids.insert(all_bids.end(), bids.begin(), bids.end());
    }

    std::sort(all_bids.begin(), all_bids.end(), [](const Bid& a, const Bid& b) {
        return a.price > b.price;
    });

    const int winners = std::min(config_.global_saios_per_year, static_cast<int>(all_bids.size()));
    std::vector<double> prices;
    prices.reserve(static_cast<std::size_t>(winners));

    for (int i = 0; i < winners; ++i) {
        const Bid& bid = all_bids[static_cast<std::size_t>(i)];
        auto& fam = families_[bid.family_idx];
        if (fam.is_dead) {
            continue;
        }

        auto it = std::find_if(
            fam.kuges.begin(),
            fam.kuges.end(),
            [&](const Kuge& g) { return g.id == bid.gardener_id && g.is_alive && !g.is_courting; });
        if (it == fam.kuges.end()) {
            continue;
        }

        if (fam.wealth < bid.price) {
            continue;
        }

        fam.wealth -= bid.price;
        it->is_courting = true;

        Courtship c;
        c.gardener_id = bid.gardener_id;
        c.investment = bid.price;
        c.time_remaining = config_.courtship_time;
        fam.active_courtships.push_back(c);
        prices.push_back(bid.price);
    }

    if (!prices.empty()) {
        std::sort(prices.begin(), prices.end());
        const std::size_t mid = prices.size() / 2;
        double clearing_price = prices[mid];
        if (prices.size() % 2 == 0 && mid > 0) {
            clearing_price = 0.5 * (prices[mid - 1] + prices[mid]);
        }
        ema_price_ = (config_.ema_alpha * clearing_price) + ((1.0 - config_.ema_alpha) * ema_price_);
    } else {
        ema_price_ = std::max(config_.saio_cost, ema_price_ * 0.95);
    }
    history_saio_price_.push_back(ema_price_);

    int current_active = 0;
    for (const auto& f : families_) {
        if (!f.is_dead && f.lands > 0) {
            ++current_active;
        }
    }
    history_active_fams_.push_back(current_active);

    double total_wealth = 0.0;
    double total_income = 0.0;
    for (const auto& f : families_) {
        if (f.is_dead) {
            continue;
        }
        total_wealth += f.wealth;
        total_income += static_cast<double>(f.lands) * config_.gross_income_per_land;
    }
    history_wealth_income_ratio_.push_back(total_income > 0.0 ? total_wealth / total_income : 0.0);

    std::vector<int> lands_dist;
    for (const auto& f : families_) {
        if (!f.is_dead && f.lands > 0) {
            lands_dist.push_back(f.lands);
        }
    }

    if (!lands_dist.empty()) {
        std::sort(lands_dist.begin(), lands_dist.end());
        const int n = static_cast<int>(lands_dist.size());
        const double sum_lands = static_cast<double>(std::accumulate(lands_dist.begin(), lands_dist.end(), 0));
        double weighted = 0.0;
        for (int i = 0; i < n; ++i) {
            weighted += static_cast<double>(i + 1) * static_cast<double>(lands_dist[static_cast<std::size_t>(i)]);
        }
        const double gini = (2.0 * weighted) / (static_cast<double>(n) * sum_lands) - (static_cast<double>(n + 1) / static_cast<double>(n));
        history_gini_.push_back(gini);
    } else {
        history_gini_.push_back(0.0);
    }

    double beauty_sum = 0.0;
    int beauty_count = 0;
    for (const auto& f : families_) {
        if (f.is_dead) {
            continue;
        }
        for (const auto& g : f.kuges) {
            if (g.is_alive) {
                beauty_sum += g.beauty;
                beauty_count += 1;
            }
        }
    }

    if (beauty_count > 0) {
        const double avg_noble_beauty = beauty_sum / static_cast<double>(beauty_count);
        history_noble_beauty_.push_back(avg_noble_beauty);
        commoner_beauty_mean_ = (1.0 - config_.gene_mixing_rate) * commoner_beauty_mean_ + (config_.gene_mixing_rate * avg_noble_beauty);
    } else {
        const double fallback = history_noble_beauty_.empty() ? 50.0 : history_noble_beauty_.back();
        history_noble_beauty_.push_back(fallback);
    }
    history_commoner_beauty_.push_back(commoner_beauty_mean_);

    for (auto& f : families_) {
        f.history_lands.push_back(f.lands);
    }

    current_step_ += 1;
}

double Simulator::compute_avg_last(const std::vector<double>& series, int last_n) const {
    if (series.empty()) {
        return 0.0;
    }
    const int n = static_cast<int>(series.size());
    const int begin = std::max(0, n - last_n);
    double sum = 0.0;
    for (int i = begin; i < n; ++i) {
        sum += series[static_cast<std::size_t>(i)];
    }
    return sum / static_cast<double>(n - begin);
}

std::string summary_to_json(const SimSummary& s) {
    std::ostringstream out;
    out.setf(std::ios::fixed);
    out.precision(6);

    out << "{";
    out << "\"quota\":" << s.quota << ",";
    out << "\"approval\":" << s.approval << ",";
    out << "\"steps\":" << s.steps << ",";
    out << "\"avg_gini_last500\":" << s.avg_gini_last500 << ",";
    out << "\"active_fams_end\":" << s.active_fams_end << ",";
    out << "\"extinct_family_count\":" << s.extinct_family_count << ",";
    out << "\"mean_extinct_family_lifespan\":";
    if (s.mean_extinct_family_lifespan.has_value()) {
        out << *s.mean_extinct_family_lifespan;
    } else {
        out << "null";
    }
    out << ",";
    out << "\"final_saio_price\":" << s.final_saio_price << ",";
    out << "\"final_reserve_ratio\":" << s.final_reserve_ratio << ",";
    out << "\"final_noble_beauty\":" << s.final_noble_beauty << ",";
    out << "\"final_commoner_beauty\":" << s.final_commoner_beauty << ",";
    out << "\"runtime_s\":" << s.runtime_s;
    out << "}";
    return out.str();
}

SimResult Simulator::run_detailed() {
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < config_.sim_steps; ++i) {
        step();
    }
    const auto t1 = std::chrono::steady_clock::now();
    const std::chrono::duration<double> dt = t1 - t0;

    SimResult result;
    SimSummary& s = result.summary;
    s.quota = config_.global_saios_per_year;
    s.approval = config_.p_approval;
    s.steps = config_.sim_steps;
    s.avg_gini_last500 = compute_avg_last(history_gini_, 500);
    s.active_fams_end = history_active_fams_.empty() ? 0 : history_active_fams_.back();
    s.extinct_family_count = static_cast<int>(dead_family_lifespans_.size());

    if (!dead_family_lifespans_.empty()) {
        const int total = std::accumulate(dead_family_lifespans_.begin(), dead_family_lifespans_.end(), 0);
        s.mean_extinct_family_lifespan = static_cast<double>(total) / static_cast<double>(dead_family_lifespans_.size());
    }

    s.final_saio_price = history_saio_price_.empty() ? config_.saio_cost : history_saio_price_.back();
    s.final_reserve_ratio = history_wealth_income_ratio_.empty() ? 0.0 : history_wealth_income_ratio_.back();
    s.final_noble_beauty = history_noble_beauty_.empty() ? config_.initial_beauty_mean : history_noble_beauty_.back();
    s.final_commoner_beauty = history_commoner_beauty_.empty() ? config_.initial_beauty_mean : history_commoner_beauty_.back();
    s.runtime_s = dt.count();

    result.history_gini = history_gini_;
    result.history_active_fams = history_active_fams_;
    result.history_saio_price = history_saio_price_;
    result.history_wealth_income_ratio = history_wealth_income_ratio_;
    result.history_noble_beauty = history_noble_beauty_;
    result.history_commoner_beauty = history_commoner_beauty_;
    result.dead_family_lifespans = dead_family_lifespans_;

    std::vector<int> fam_indices(families_.size());
    std::iota(fam_indices.begin(), fam_indices.end(), 0);
    std::sort(fam_indices.begin(), fam_indices.end(), [&](int a, int b) {
        const auto& fa = families_[static_cast<std::size_t>(a)];
        const auto& fb = families_[static_cast<std::size_t>(b)];
        const int max_a = fa.history_lands.empty() ? 0 : *std::max_element(fa.history_lands.begin(), fa.history_lands.end());
        const int max_b = fb.history_lands.empty() ? 0 : *std::max_element(fb.history_lands.begin(), fb.history_lands.end());
        return max_a > max_b;
    });

    const int top_n = std::min(5, static_cast<int>(fam_indices.size()));
    for (int i = 0; i < top_n; ++i) {
        const auto& f = families_[static_cast<std::size_t>(fam_indices[static_cast<std::size_t>(i)])];

        std::vector<int> hist;
        hist.reserve(static_cast<std::size_t>(config_.sim_steps));
        for (int k = 0; k < f.birth_year; ++k) {
            hist.push_back(0);
        }
        hist.insert(hist.end(), f.history_lands.begin(), f.history_lands.end());
        if (static_cast<int>(hist.size()) < config_.sim_steps) {
            hist.insert(hist.end(), static_cast<std::size_t>(config_.sim_steps - static_cast<int>(hist.size())), 0);
        }

        result.top_family_ids.push_back(f.id);
        result.top_family_histories.push_back(std::move(hist));
        result.top_family_birth_year.push_back(f.birth_year);
        result.top_family_death_year.push_back(f.death_year.has_value() ? *f.death_year : -1);
        result.top_family_is_dead.push_back(f.is_dead ? 1 : 0);
        result.top_family_lifespan.push_back(f.death_year.has_value() ? (*f.death_year - f.birth_year) : (config_.sim_steps - f.birth_year));
        const int max_lands = f.history_lands.empty() ? 0 : *std::max_element(f.history_lands.begin(), f.history_lands.end());
        result.top_family_max_lands.push_back(max_lands);
    }

    return result;
}

SimSummary Simulator::run() {
    return run_detailed().summary;
}

namespace {

template <typename T>
void append_json_array(std::ostringstream& out, const std::vector<T>& v) {
    out << "[";
    for (std::size_t i = 0; i < v.size(); ++i) {
        if (i > 0) out << ",";
        out << v[i];
    }
    out << "]";
}

void append_json_array_2d(std::ostringstream& out, const std::vector<std::vector<int>>& vv) {
    out << "[";
    for (std::size_t i = 0; i < vv.size(); ++i) {
        if (i > 0) out << ",";
        append_json_array(out, vv[i]);
    }
    out << "]";
}

}  // namespace

std::string result_to_json(const SimResult& r) {
    std::ostringstream out;
    out.setf(std::ios::fixed);
    out.precision(6);

    out << "{";
    out << "\"summary\":" << summary_to_json(r.summary) << ",";
    out << "\"raw\":{";

    out << "\"history_gini\":";
    append_json_array(out, r.history_gini);
    out << ",\"history_active_fams\":";
    append_json_array(out, r.history_active_fams);
    out << ",\"history_saio_price\":";
    append_json_array(out, r.history_saio_price);
    out << ",\"history_wealth_income_ratio\":";
    append_json_array(out, r.history_wealth_income_ratio);
    out << ",\"history_noble_beauty\":";
    append_json_array(out, r.history_noble_beauty);
    out << ",\"history_commoner_beauty\":";
    append_json_array(out, r.history_commoner_beauty);
    out << ",\"dead_family_lifespans\":";
    append_json_array(out, r.dead_family_lifespans);

    out << ",\"top_family_ids\":";
    append_json_array(out, r.top_family_ids);
    out << ",\"top_family_histories\":";
    append_json_array_2d(out, r.top_family_histories);
    out << ",\"top_family_birth_year\":";
    append_json_array(out, r.top_family_birth_year);
    out << ",\"top_family_death_year\":";
    append_json_array(out, r.top_family_death_year);
    out << ",\"top_family_is_dead\":";
    append_json_array(out, r.top_family_is_dead);
    out << ",\"top_family_lifespan\":";
    append_json_array(out, r.top_family_lifespan);
    out << ",\"top_family_max_lands\":";
    append_json_array(out, r.top_family_max_lands);

    out << "}";
    out << "}";
    return out.str();
}
