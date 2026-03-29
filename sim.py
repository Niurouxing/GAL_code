import csv
import hashlib
import multiprocessing
import json
import os
import platform
import random
import socket
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

# ===========================
# 1. Minimal parameter configuration (KISS MVM)
# ===========================
@dataclass
class SimConfig:
    NUM_LANDS: int = 500             # fixed total number of lands globally
    INITIAL_FAMILIES: int = 500      # initial number of families
    START_WEALTH: float = 2000       # initial wealth per family
    
    GROSS_INCOME_PER_LAND: float = 1000 # gross income per land
    GARDENER_UPKEEP: float = 500     # annual upkeep cost per gardener (including infants)
    
    SAIO_COST: float = 10            # fixed entry cost for the Saio event
    COURTSHIP_TIME: int = 10         # fixed duration (years) of the courtship event
    
    # === Absolute capacity constraints ===
    GLOBAL_SAIOS_PER_YEAR: int = 50

    P_APPROVAL: float = 0.5          # probability the Saio woman consents upon adulthood
    P_MALE: float = 0.5              # biological probability of giving birth to a male child
    ADULT_AGE: int = 16              # adult age for gardeners (eligible to claim land and courtship)
    
    SIM_STEPS: int = 5000            # total simulation years

    # behavioral economics parameters
    EMA_ALPHA: float = 0.1           
    URGENCY_MARKUP: float = 0.1      
    WEALTH_FLEX: float = 0.01        

    # === Biopolitics and beauty evolution parameters ===
    INITIAL_BEAUTY_MEAN: float = 50.0  # initial global mean beauty at genesis
    BEAUTY_STD: float = 10.0           # standard deviation of beauty distribution
    SAIO_SELECTIVITY: int = 30         # Saio selection pressure (sample size of commoner girls to pick the most beautiful)
    BEAUTY_MUTATION: float = 2.0       # standard deviation of intergenerational beauty mutation
    GENE_MIXING_RATE: float = 0.002    # gene backflow rate: proportion of noble bastards/bankrupt genes entering commoner pool each year

# ===========================
# 2. Base entities instantiation (Entities)
# ===========================
class Land:
    def __init__(self, land_id: int):
        self.id = land_id
        self.owner_id: Optional[int] = None

class Kuge:
    def __init__(self, g_id: int, age: int = 0, beauty: float = 50.0):
        self.id = g_id
        self.age = age
        self.beauty = beauty
        # lifespan follows a normal distribution, mean 65, std 10 (ensures varied lifespans to avoid simultaneous deaths)
        self.lifespan = max(20, int(np.random.normal(65, 10)))
        self.is_alive = True
        self.is_courting = False     # whether currently courting

class Courtship:
    def __init__(self, kuge: Kuge, investment: float, config: SimConfig):
        self.kuge = kuge
        self.investment = investment
        self.time_remaining = config.COURTSHIP_TIME
        kuge.is_courting = True

# ===========================
# 3. Family agent (Family Agent)
# ===========================
class Family:
    def __init__(self, f_id: int, config: SimConfig):
        self.id = f_id
        self.config = config
        self.wealth = config.START_WEALTH
        self.lands: List[Land] = []
        self.kuges: List[Kuge] = []
        self.active_courtships: List[Courtship] =[]
        
        # for statistics
        self.is_dead = False
        self.total_born_boys = 0
        self.birth_year = 0
        self.death_year: Optional[int] = None
        self.courtship_penalty_count = 0
        self.history_lands = [] # record family's land count over years

    @property
    def alive_gardeners(self):
        return[g for g in self.kuges if g.is_alive]

    @property
    def free_adult_gardeners(self):
        return[g for g in self.kuges if g.is_alive and g.age >= self.config.ADULT_AGE and not g.is_courting]

    def process_aging_and_death(self):
        # 1. Gardener aging and death
        for g in self.kuges:
            if g.is_alive:
                g.age += 1
                if g.age >= g.lifespan:
                    g.is_alive = False
                    g.is_courting = False # dead gardeners automatically exit courtship
        
        # clean up corpses
        self.kuges = self.alive_gardeners

    def collect_income(self):
        # income = land output - population consumption
        income = len(self.lands) * self.config.GROSS_INCOME_PER_LAND
        expenses = len(self.kuges) * self.config.GARDENER_UPKEEP
        self.wealth += (income - expenses)
        
        # prevent infinite operation of negative assets due to deficits
        if self.wealth < 0:
            self.wealth = 0

    def process_courtships(self, world):
        surviving_courtships =[]
        for c in self.active_courtships:
            # gardener may die unexpectedly within a 10-year span, leaving both person and wealth gone
            if not c.kuge.is_alive:
                continue
            
            c.time_remaining -= 1
            if c.time_remaining <= 0:
                c.kuge.is_courting = False
                # settlement: requires both Saio woman's consent and birth of a male child
                prob_approval = self.config.P_APPROVAL
                
                # newly elevated families (commoner -> noble) face early class barriers: courtship success rate halved
                if self.courtship_penalty_count > 0:
                    prob_approval *= 0.5
                    self.courtship_penalty_count -= 1

                if random.random() <= prob_approval:
                    if random.random() <= self.config.P_MALE:
                        # ==== Core: gene purification and inheritance ====
                        # 1. Saio selects the most beautiful woman from the commoner pool (sample N, pick highest beauty)
                        commoner_samples = np.random.normal(world.commoner_beauty_mean, world.config.BEAUTY_STD, world.config.SAIO_SELECTIVITY)
                        saio_beauty = max(commoner_samples)
                        
                        # 2. Inheritance: (noble father + Saio mother)/2 + mutation
                        child_beauty = (c.kuge.beauty + saio_beauty) / 2.0 + np.random.normal(0, world.config.BEAUTY_MUTATION)
                        # clamp beauty to the intuitive range 0~100
                        child_beauty = min(100.0, max(0.0, child_beauty))
                        
                        # 3. Birth of a new legitimate male heir (gardener), instantiate and add to the family
                        world.global_gardener_counter[0] += 1
                        new_g = Kuge(g_id=world.global_gardener_counter[0], age=0, beauty=child_beauty)
                        self.kuges.append(new_g)
                        self.total_born_boys += 1
                # on failure nothing happens, noble becomes free again and can try again next turn if affordable
            else:
                surviving_courtships.append(c)
                
        self.active_courtships = surviving_courtships

    def generate_bids(self, market_reference_price: float):
        """
        优雅的有限理性报价策略：基于锚定效应、紧迫度与财富溢出
        分为刚需层(Layer 1 保命)和战略储备层(Layer 2 占坑)
        """
        if self.is_dead: return []
        bids = []
        
        # 1. Calculate demand and urgency
        # target safe population = number of lands + 2 (buffer against sudden deaths)
        target_gardeners = len(self.lands) + 2
        current_gardeners = len(self.kuges)
        deficit = target_gardeners - current_gardeners
        
        available_males = self.free_adult_gardeners
        if not available_males: return []
        
        base_price = market_reference_price
        safe_wealth = max(0, self.wealth - (len(self.kuges) * self.config.GARDENER_UPKEEP))
        
        # 2. Layer 1: essential demand pool (high premium under extinction risk)
        if deficit > 0:
            danger_level = deficit / (len(self.lands) + 1) if len(self.lands) > 0 else deficit
            urgency_multiplier = 1.0 + (self.config.URGENCY_MARKUP * danger_level)
            
            attempts_needed = int(deficit / (self.config.P_APPROVAL * self.config.P_MALE))
            num_bids = min(attempts_needed, len(available_males))
            
            if num_bids > 0:
                surplus_wealth_per_bid = safe_wealth / num_bids
                wealth_premium = surplus_wealth_per_bid * self.config.WEALTH_FLEX
                ideal_bid = (base_price * urgency_multiplier) + wealth_premium
                
                # regardless of desire, bid cannot exceed equally divided available cash
                actual_bid = min(ideal_bid, surplus_wealth_per_bid)
                
                if actual_bid >= self.config.SAIO_COST:
                    for i in range(num_bids):
                        noisy_bid = actual_bid * (1 + random.uniform(-0.1, 0.1))
                        final_bid = max(self.config.SAIO_COST, noisy_bid)
                        bids.append({
                            'family': self,
                            'kuge': available_males[i],
                            'price': final_bid
                        })
                        safe_wealth -= final_bid

        # 3. Layer 2: strategic reserve pool (even without shortage, if wealthy, bid at lower premium to reserve lineage)
        remaining_males = [m for m in available_males if m not in [b['kuge'] for b in bids]]
        if remaining_males and safe_wealth > self.config.SAIO_COST:
            # strategic investment expected bid is conservative
            res_bid = base_price * 1.05
            num_res_bids = min(len(remaining_males), int(safe_wealth / res_bid))
            
            for i in range(num_res_bids):
                noisy_bid = res_bid * (1 + random.uniform(-0.05, 0.05))
                actual_res_bid = max(self.config.SAIO_COST, noisy_bid)
                if safe_wealth >= actual_res_bid:
                    bids.append({
                        'family': self,
                        'kuge': remaining_males[i],
                        'price': actual_res_bid
                    })
                    safe_wealth -= actual_res_bid
            
        return bids

# ===========================
# 4. World environment (World / Engine)
# ===========================
class World:
    def __init__(self, config: SimConfig):
        self.config = config
        self.global_gardener_counter = [0] # wrapped in list to allow pass-by-reference in functions
        
        # instantiate global lands
        self.all_lands = [Land(i) for i in range(config.NUM_LANDS)]
        self.unowned_lands = list(self.all_lands) # initially all lands unowned
        
        # instantiate initial families
        self.families =[]
        for i in range(config.INITIAL_FAMILIES):
            f = Family(i, config)
            # initial land allocation
            lands_to_give = config.NUM_LANDS // config.INITIAL_FAMILIES
            for _ in range(lands_to_give):
                land = self.unowned_lands.pop()
                land.owner_id = f.id
                f.lands.append(land)
            
            # initial instantiation of gardener individuals (randomize ages to avoid simultaneous deaths of first generation)
            for _ in range(len(f.lands)):
                self.global_gardener_counter[0] += 1
                age = random.randint(self.config.ADULT_AGE, 40)
                f.kuges.append(Kuge(self.global_gardener_counter[0], age))
                
            self.families.append(f)
            
        self.next_family_id = config.INITIAL_FAMILIES
        self.ema_price = config.SAIO_COST # initial perceived market price equals cost
        
        # data recording
        self.history_active_fams = []
        self.history_gini = []
        self.history_saio_price = []
        self.history_wealth_income_ratio = []  # record ratio of total societal wealth reserves to annual land income
        self.dead_family_lifespans = []
        self.current_step = 0

        self.commoner_beauty_mean = config.INITIAL_BEAUTY_MEAN
        self.history_noble_beauty =[]     # record mean noble beauty
        self.history_commoner_beauty =[]  # record mean commoner beauty

    def step(self):
        # 1. Births, aging, illness, death and settlement
        for f in self.families:
            if f.is_dead: continue
            f.process_aging_and_death()
            f.collect_income()
            f.process_courtships(self)
            
        # 2. Legal checks and land forfeiture
        for f in self.families:
            if f.is_dead: continue
            # legal shield capacity = number of living biological members
            legal_capacity = len(f.alive_gardeners)
            while len(f.lands) > legal_capacity:
                lost_land = f.lands.pop()
                lost_land.owner_id = None
                self.unowned_lands.append(lost_land)
                
            if len(f.lands) == 0 and len(f.alive_gardeners) == 0:
                f.is_dead = True # complete extinction and bankruptcy
                f.death_year = self.current_step
                self.dead_family_lifespans.append(self.current_step - f.birth_year)
                
        # 3. Oligarchic consolidation (adult population bonus and forced acquisition)
        # sort by wealth; richer families claim lands first (simulate real-world power)
        active_fams = [f for f in self.families if not f.is_dead]
        active_fams.sort(key=lambda x: x.wealth, reverse=True)
        
        for f in active_fams:
            adult_count = len([g for g in f.kuges if g.is_alive and g.age >= self.config.ADULT_AGE])
            # if adult population exceeds current lands and there are unowned lands, immediately annex
            while adult_count > len(f.lands) and len(self.unowned_lands) > 0:
                new_land = self.unowned_lands.pop()
                new_land.owner_id = f.id
                f.lands.append(new_land)
                
                
        # 3. New family class ascension (commoners may rise if unowned lands exist)
        # deduct from total societal wealth to represent effort by commoners and avoid 'money creation' breaking economic closure
        if len(self.unowned_lands) > 0:
            total_active_wealth = sum(f.wealth for f in active_fams)
            if total_active_wealth >= self.config.START_WEALTH:
                # society-wide wealth is proportionally reduced to account for the wealth taken by ascending commoners
                for f in active_fams:
                    f.wealth -= self.config.START_WEALTH * (f.wealth / total_active_wealth)
                    
                new_fam = Family(self.next_family_id, self.config)
                new_fam.birth_year = self.current_step
                new_fam.courtship_penalty_count = 3  # class barrier for non-assimilated families: first three courtships restricted
                self.next_family_id += 1
                
                land = self.unowned_lands.pop()
                land.owner_id = new_fam.id
                new_fam.lands.append(land)
                
                self.global_gardener_counter[0] += 1
                new_fam.kuges.append(Kuge(self.global_gardener_counter[0], age=20))
                self.families.append(new_fam)
            
        # 4. === Elegant market clearing mechanism: real auction ===
        all_bids = []
        for f in self.families:
            # pass the current perceived world price into families
            all_bids.extend(f.generate_bids(self.ema_price))
            
        # sort bids from highest to lowest
        all_bids.sort(key=lambda x: x['price'], reverse=True)
        
        # only the top GLOBAL_SAIOS_PER_YEAR winners succeed
        winning_bids = all_bids[:self.config.GLOBAL_SAIOS_PER_YEAR]
        
        for bid in winning_bids:
            fam = bid['family']
            kuge = bid['kuge']
            price = bid['price']
            
            # deduct funds and initiate courtship
            fam.wealth -= price
            fam.active_courtships.append(Courtship(kuge, price, self.config))
            
        # dynamically update perceived market price (EMA - Exponential Moving Average)
        # if there are transactions, use the lowest成交 price (threshold) as this year's clearing price
        if winning_bids:
            prices = [bid['price'] for bid in winning_bids]
            clearing_price = np.median(prices)  # use median to reduce impact of outliers
            # update society's expected price using exponential smoothing to reflect information lag
            self.ema_price = (self.config.EMA_ALPHA * clearing_price) + ((1 - self.config.EMA_ALPHA) * self.ema_price)
        else:
            # if auctions fail this year, perceived price slowly decays
            self.ema_price = max(self.config.SAIO_COST, self.ema_price * 0.95)
            
        self.history_saio_price.append(self.ema_price)
            
        # 5. Collect macro statistics
        current_active = len([f for f in self.families if not f.is_dead and len(f.lands) > 0])
        self.history_active_fams.append(current_active)
        
        # compute wealth-to-income ratio
        total_wealth = sum(f.wealth for f in self.families if not f.is_dead)
        total_income = sum(len(f.lands) * self.config.GROSS_INCOME_PER_LAND for f in self.families if not f.is_dead)
        ratio = total_wealth / total_income if total_income > 0 else 0
        self.history_wealth_income_ratio.append(ratio)
        
        lands_dist =[len(f.lands) for f in self.families if not f.is_dead and len(f.lands) > 0]
        if len(lands_dist) > 0:
            lands_dist.sort()
            n = len(lands_dist)
            gini = (2.0 * sum((i + 1) * y for i, y in enumerate(lands_dist))) / (n * sum(lands_dist)) - (n + 1.0) / n
            self.history_gini.append(gini)
        else:
            self.history_gini.append(0)
            
        # 6. Gene statistics and class backflow mechanism
        all_alive_gardeners =[g for f in self.families if not f.is_dead for g in f.kuges if g.is_alive]
        if all_alive_gardeners:
            avg_noble_beauty = np.mean([g.beauty for g in all_alive_gardeners])
            self.history_noble_beauty.append(avg_noble_beauty)
            
            # gene drip: due to bankrupt families sliding down and the large population of 'warriors' (bastards) reproducing among commoners
            # commoner gene pool is slightly 'enriched/contaminated' each year by high-beauty noble genes
            self.commoner_beauty_mean = (1 - self.config.GENE_MIXING_RATE) * self.commoner_beauty_mean + (self.config.GENE_MIXING_RATE * avg_noble_beauty)
        else:
            self.history_noble_beauty.append(self.history_noble_beauty[-1] if self.history_noble_beauty else 50)
            
        self.history_commoner_beauty.append(self.commoner_beauty_mean)
        
        for f in self.families:
            f.history_lands.append(len(f.lands))
            
        self.current_step += 1

# ===========================
# 5. Running and visualization
# ===========================
def _seed_everything(seed: int) -> Tuple[int, int]:
    """Seed both Python's and NumPy's RNG for reproducibility."""
    seed_py = int(seed) & 0xFFFFFFFF
    seed_np = (int(seed) + 1) & 0xFFFFFFFF
    random.seed(seed_py)
    np.random.seed(seed_np)
    return seed_py, seed_np


def _safe_float_tag(x: float) -> str:
    # 0.1 -> "0p1" to keep paths sortable & filesystem-friendly
    s = f"{x:.1f}"
    return s.replace(".", "p")


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _write_json(path: Path, payload: Dict) -> None:
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, sort_keys=True)


def _try_get_git_info(repo_root: Path) -> Dict[str, Optional[str]]:
    """Best-effort git metadata for reproducibility tracking."""
    info: Dict[str, Optional[str]] = {
        "is_repo": None,
        "branch": None,
        "commit": None,
        "dirty": None,
    }
    try:
        p = subprocess.run(
            ["git", "rev-parse", "--is-inside-work-tree"],
            cwd=str(repo_root),
            check=False,
            capture_output=True,
            text=True,
        )
        if p.returncode != 0 or p.stdout.strip().lower() != "true":
            info["is_repo"] = False
            return info

        info["is_repo"] = True

        p_branch = subprocess.run(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            cwd=str(repo_root),
            check=False,
            capture_output=True,
            text=True,
        )
        if p_branch.returncode == 0:
            info["branch"] = p_branch.stdout.strip() or None

        p_commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_root),
            check=False,
            capture_output=True,
            text=True,
        )
        if p_commit.returncode == 0:
            info["commit"] = p_commit.stdout.strip() or None

        p_dirty = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=str(repo_root),
            check=False,
            capture_output=True,
            text=True,
        )
        if p_dirty.returncode == 0:
            info["dirty"] = bool(p_dirty.stdout.strip())
    except Exception:
        pass

    return info


def _collect_run_context() -> Dict:
    """Collect environment context for reproducibility."""
    script_path = Path(__file__).resolve()
    repo_root = script_path.parent
    return {
        "script": str(script_path),
        "cwd": str(Path.cwd().resolve()),
        "hostname": socket.gethostname(),
        "pid": int(os.getpid()),
        "python_executable": sys.executable,
        "argv": list(sys.argv),
        "git": _try_get_git_info(repo_root),
    }


def _config_fingerprint(cfg: Dict) -> str:
    payload = json.dumps(cfg, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _compute_avg_last(series: Sequence[float], last_n: int = 500) -> float:
    if not series:
        return 0.0
    if len(series) <= last_n:
        return float(np.mean(series))
    return float(np.mean(series[-last_n:]))


_CPP_SIM_BIN_CACHE: Optional[Path] = None


def _ensure_cpp_sim_binary() -> Path:
    global _CPP_SIM_BIN_CACHE
    if _CPP_SIM_BIN_CACHE is not None and _CPP_SIM_BIN_CACHE.exists():
        return _CPP_SIM_BIN_CACHE

    root = Path(__file__).resolve().parent
    cpp_dir = root / "cpp_sim"
    if not cpp_dir.exists():
        raise RuntimeError(f"C++ simulator project not found: {cpp_dir}")

    build_dir = cpp_dir / "build"
    exe_name = "gal_sim.exe" if platform.system().lower().startswith("win") else "gal_sim"
    exe_path = build_dir / exe_name

    if exe_path.exists():
        _CPP_SIM_BIN_CACHE = exe_path
        return exe_path

    cfg = subprocess.run(
        ["cmake", "-S", str(cpp_dir), "-B", str(build_dir)],
        check=False,
        capture_output=True,
        text=True,
    )
    if cfg.returncode != 0:
        raise RuntimeError(f"Failed to configure C++ simulator:\n{cfg.stderr or cfg.stdout}")

    build = subprocess.run(
        ["cmake", "--build", str(build_dir), "-j"],
        check=False,
        capture_output=True,
        text=True,
    )
    if build.returncode != 0:
        raise RuntimeError(f"Failed to build C++ simulator:\n{build.stderr or build.stdout}")

    if not exe_path.exists():
        raise RuntimeError(f"C++ simulator executable missing after build: {exe_path}")

    _CPP_SIM_BIN_CACHE = exe_path
    return exe_path


def _run_one_grid_case(task: Dict) -> Dict:
    scenario_name = str(task["scenario_name"])
    scenario_dir = Path(str(task["scenario_dir"]))
    quota = int(task["quota"])
    approval = float(task["approval"])
    steps = int(task["steps"])
    seed = int(task["scenario_seed"])
    replicate = int(task["replicate"])

    config, raw, summary = run_single_simulation(
        quota=quota,
        approval=approval,
        steps=steps,
        seed=seed,
    )
    _save_scenario(scenario_dir, config, raw, summary)

    row = dict(summary)
    row["replicate"] = replicate
    row["scenario_dir"] = scenario_name
    row["approval"] = float(approval)
    row["quota"] = int(quota)
    row["scenario_seed"] = int(seed)

    cfg_dict = asdict(config)
    for k, v in cfg_dict.items():
        row[f"cfg_{k.lower()}"] = v
    row["cfg_fingerprint"] = _config_fingerprint(cfg_dict)

    return {
        "scenario_name": scenario_name,
        "row": row,
        "config": cfg_dict,
    }


def run_single_simulation(
    quota: int,
    approval: float,
    *,
    steps: Optional[int] = None,
    seed: int = 12345,
) -> Tuple[SimConfig, Dict, Dict]:
    """Run one scenario and return (config, raw_timeseries, summary)."""
    seed_py = int(seed) & 0xFFFFFFFF
    seed_np = (int(seed) + 1) & 0xFFFFFFFF
    config = SimConfig(GLOBAL_SAIOS_PER_YEAR=int(quota), P_APPROVAL=float(approval))
    if steps is not None:
        config.SIM_STEPS = int(steps)

    exe = _ensure_cpp_sim_binary()
    cmd = [
        str(exe),
        "--quota", str(config.GLOBAL_SAIOS_PER_YEAR),
        "--approval", str(config.P_APPROVAL),
        "--steps", str(config.SIM_STEPS),
        "--seed", str(int(seed)),
        "--num-lands", str(config.NUM_LANDS),
        "--initial-families", str(config.INITIAL_FAMILIES),
        "--start-wealth", str(config.START_WEALTH),
        "--income-per-land", str(config.GROSS_INCOME_PER_LAND),
        "--kuge-upkeep", str(config.GARDENER_UPKEEP),
        "--saio-cost", str(config.SAIO_COST),
        "--courtship-time", str(config.COURTSHIP_TIME),
        "--p-male", str(config.P_MALE),
        "--adult-age", str(config.ADULT_AGE),
        "--ema-alpha", str(config.EMA_ALPHA),
        "--urgency-markup", str(config.URGENCY_MARKUP),
        "--wealth-flex", str(config.WEALTH_FLEX),
        "--initial-beauty-mean", str(config.INITIAL_BEAUTY_MEAN),
        "--beauty-std", str(config.BEAUTY_STD),
        "--saio-selectivity", str(config.SAIO_SELECTIVITY),
        "--beauty-mutation", str(config.BEAUTY_MUTATION),
        "--gene-mixing-rate", str(config.GENE_MIXING_RATE),
    ]
    proc = subprocess.run(cmd, check=False, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"C++ simulation failed (code={proc.returncode}):\n{proc.stderr or proc.stdout}")

    payload_text = ""
    for line in reversed(proc.stdout.splitlines()):
        if line.strip():
            payload_text = line.strip()
            break
    if not payload_text:
        raise RuntimeError("C++ simulation returned empty output")

    payload = json.loads(payload_text)
    raw_json = payload.get("raw", {})
    summary_json = payload.get("summary", {})

    top_hist = raw_json.get("top_family_histories", [])
    top_hist_arr = np.asarray(top_hist, dtype=int) if top_hist else np.zeros((0, config.SIM_STEPS), dtype=int)
    raw = {
        "history_gini": np.asarray(raw_json.get("history_gini", []), dtype=float),
        "history_active_fams": np.asarray(raw_json.get("history_active_fams", []), dtype=int),
        "history_saio_price": np.asarray(raw_json.get("history_saio_price", []), dtype=float),
        "history_wealth_income_ratio": np.asarray(raw_json.get("history_wealth_income_ratio", []), dtype=float),
        "history_noble_beauty": np.asarray(raw_json.get("history_noble_beauty", []), dtype=float),
        "history_commoner_beauty": np.asarray(raw_json.get("history_commoner_beauty", []), dtype=float),
        "dead_family_lifespans": np.asarray(raw_json.get("dead_family_lifespans", []), dtype=int),
        "top_family_ids": np.asarray(raw_json.get("top_family_ids", []), dtype=int),
        "top_family_histories": top_hist_arr,
        "top_family_birth_year": np.asarray(raw_json.get("top_family_birth_year", []), dtype=int),
        "top_family_death_year": np.asarray(raw_json.get("top_family_death_year", []), dtype=int),
        "top_family_is_dead": np.asarray(raw_json.get("top_family_is_dead", []), dtype=int),
        "top_family_lifespan": np.asarray(raw_json.get("top_family_lifespan", []), dtype=int),
        "top_family_max_lands": np.asarray(raw_json.get("top_family_max_lands", []), dtype=int),
    }

    summary = {
        "quota": int(summary_json.get("quota", quota)),
        "approval": float(summary_json.get("approval", approval)),
        "steps": int(summary_json.get("steps", config.SIM_STEPS)),
        "seed_py": int(seed_py),
        "seed_np": int(seed_np),
        "avg_gini_last500": float(summary_json.get("avg_gini_last500", 0.0)),
        "active_fams_end": int(summary_json.get("active_fams_end", 0)),
        "extinct_family_count": int(summary_json.get("extinct_family_count", 0)),
        "mean_extinct_family_lifespan": summary_json.get("mean_extinct_family_lifespan", None),
        "final_saio_price": float(summary_json.get("final_saio_price", config.SAIO_COST)),
        "final_reserve_ratio": float(summary_json.get("final_reserve_ratio", 0.0)),
        "final_noble_beauty": float(summary_json.get("final_noble_beauty", config.INITIAL_BEAUTY_MEAN)),
        "final_commoner_beauty": float(summary_json.get("final_commoner_beauty", config.INITIAL_BEAUTY_MEAN)),
        "runtime_s": float(summary_json.get("runtime_s", 0.0)),
    }
    return config, raw, summary


def _plot_scenario(out_dir: Path, config: SimConfig, raw: Dict, summary: Dict) -> None:
    _ensure_dir(out_dir)

    # Use a non-interactive backend when saving lots of figures.
    matplotlib.use("Agg", force=True)

    years = np.arange(config.SIM_STEPS)
    fig = plt.figure(figsize=(16, 18))

    # 1. Active families
    ax = fig.add_subplot(3, 2, 1)
    ax.plot(years, raw["history_active_fams"], linewidth=1)
    ax.set_title("Active Families Count")
    ax.set_xlabel("Years")
    ax.set_ylabel("Number of Families")
    ax.grid(True, linestyle="--", alpha=0.3)

    # 2. Gini
    ax = fig.add_subplot(3, 2, 2)
    ax.plot(years, raw["history_gini"], linewidth=1)
    ax.set_title("Land Gini Coefficient")
    ax.set_xlabel("Years")
    ax.set_ylabel("Gini Index")
    ax.grid(True, linestyle="--", alpha=0.3)

    # 3. Extinct lifespans
    ax = fig.add_subplot(3, 2, 3)
    lifespans = raw["dead_family_lifespans"]
    if lifespans.size > 0:
        ax.hist(lifespans, bins=30)
    ax.set_title("Extinct Family Lifespans (Histogram)")
    ax.set_xlabel("Lifespan (Years)")
    ax.set_ylabel("Count")
    ax.grid(True, linestyle="--", alpha=0.3)

    # 4. Saio price
    ax = fig.add_subplot(3, 2, 4)
    ax.plot(years, raw["history_saio_price"], linewidth=1)
    ax.set_title("Market Saio Price (EMA)")
    ax.set_xlabel("Years")
    ax.set_ylabel("Price")
    ax.grid(True, linestyle="--", alpha=0.3)

    # 5. Reserve ratio
    ax = fig.add_subplot(3, 2, 5)
    ax.plot(years, raw["history_wealth_income_ratio"], linewidth=1)
    ax.set_title("Total Wealth / Annual Land Income Ratio")
    ax.set_xlabel("Years")
    ax.set_ylabel("Reserve Ratio")
    ax.grid(True, linestyle="--", alpha=0.3)

    # 6. Beauty evolution
    ax = fig.add_subplot(3, 2, 6)
    ax.plot(years, raw["history_noble_beauty"], color="red", linewidth=1, label="Noble")
    ax.plot(years, raw["history_commoner_beauty"], color="blue", linewidth=1, label="Commoner")
    ax.set_title("Class and Genetics (Beauty Mean)")
    ax.set_xlabel("Years")
    ax.set_ylabel("Beauty Score")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.3)

    fig.suptitle(
        f"Scenario: approval={summary['approval']:.1f}, quota={summary['quota']} | avg_gini_last500={summary['avg_gini_last500']:.3f}",
        y=0.995,
        fontsize=12,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    fig.savefig(out_dir / "timeseries.png", dpi=150)
    plt.close(fig)

    # Top families
    fig = plt.figure(figsize=(16, 10))
    ax = fig.add_subplot(1, 1, 1)
    fam_ids = raw["top_family_ids"].tolist()
    fam_hist = raw["top_family_histories"]
    for i, fam_id in enumerate(fam_ids):
        ax.plot(years, fam_hist[i], label=f"Family {fam_id}")
    ax.set_title("Rise and Fall of Top Families")
    ax.set_xlabel("Years")
    ax.set_ylabel("Land Holdings")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "top_families.png", dpi=150)
    plt.close(fig)


def _save_scenario(out_dir: Path, config: SimConfig, raw: Dict, summary: Dict) -> None:
    _ensure_dir(out_dir)
    _write_json(out_dir / "config.json", asdict(config))
    _write_json(out_dir / "summary.json", summary)

    # Human-readable analysis for top families
    top_records: List[Dict] = []
    for idx, fam_id in enumerate(raw["top_family_ids"].tolist()):
        top_records.append(
            {
                "family_id": int(fam_id),
                "birth_year": int(raw["top_family_birth_year"][idx]),
                "death_year": int(raw["top_family_death_year"][idx]),
                "is_dead": bool(int(raw["top_family_is_dead"][idx])),
                "lifespan": int(raw["top_family_lifespan"][idx]),
                "max_lands": int(raw["top_family_max_lands"][idx]),
            }
        )
    _write_json(out_dir / "top_families_analysis.json", {"top_families": top_records})

    top_csv = out_dir / "top_families_analysis.csv"
    with top_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["family_id", "birth_year", "death_year", "is_dead", "lifespan", "max_lands"],
        )
        writer.writeheader()
        for rec in top_records:
            writer.writerow(rec)

    np.savez_compressed(
        out_dir / "raw_timeseries.npz",
        history_gini=raw["history_gini"],
        history_active_fams=raw["history_active_fams"],
        history_saio_price=raw["history_saio_price"],
        history_wealth_income_ratio=raw["history_wealth_income_ratio"],
        history_noble_beauty=raw["history_noble_beauty"],
        history_commoner_beauty=raw["history_commoner_beauty"],
        dead_family_lifespans=raw["dead_family_lifespans"],
        top_family_ids=raw["top_family_ids"],
        top_family_histories=raw["top_family_histories"],
        top_family_birth_year=raw["top_family_birth_year"],
        top_family_death_year=raw["top_family_death_year"],
        top_family_is_dead=raw["top_family_is_dead"],
        top_family_lifespan=raw["top_family_lifespan"],
        top_family_max_lands=raw["top_family_max_lands"],
    )

    _plot_scenario(out_dir, config, raw, summary)

def run_mvm_simulation():
    print("Initializing Multi-Scenario MVM Simulation for JASSS...")
    quotas = [10, 30, 50, 100]
    results = {}
    
    for q in quotas:
        print(f"Running simulation with GLOBAL_SAIOS_PER_YEAR = {q}...")
        _, raw, summary = run_single_simulation(q, approval=SimConfig.P_APPROVAL)
        # Back-compat tuple layout used by the original plotting code
        results[q] = (
            raw["history_gini"].tolist(),
            raw["history_active_fams"].tolist(),
            summary["avg_gini_last500"],
            raw["dead_family_lifespans"].tolist(),
            raw["history_noble_beauty"].tolist(),
            raw["history_commoner_beauty"].tolist(),
            raw["history_wealth_income_ratio"].tolist(),
            list(zip(raw["top_family_ids"].tolist(), raw["top_family_histories"].tolist())),
        )
        
    print("Simulations Complete! Generating JASSS Sensitivity Analysis Plots...")
    
    plt.figure(figsize=(16, 18))
    
    # 1. Sensitivity: number of families
    plt.subplot(3, 2, 1)
    for q in quotas:
        plt.plot(results[q][1], label=f"Quota={q}")
    plt.title("Active Families Count (Sensitivity)")
    plt.xlabel("Years")
    plt.ylabel("Number of Families")
    plt.legend()
    
    # 2. Sensitivity: Gini coefficient
    plt.subplot(3, 2, 2)
    for q in quotas:
        plt.plot(results[q][0], label=f"Quota={q}")
    plt.title("Land Gini Coefficient (Sensitivity)")
    plt.xlabel("Years")
    plt.ylabel("Gini Index (0=Equality, 1=Monopoly)")
    plt.legend()
    
    # 3. Distribution of lifespans for extinct families (boxplot comparison)
    plt.subplot(3, 2, 3)
    lifespans_data = [results[q][3] for q in quotas]
    plt.boxplot(lifespans_data, labels=[f"Q={q}" for q in quotas], tick_labels=[f"Q={q}" for q in quotas])
    plt.title("Extinct Family Lifespans Distribution")
    plt.xlabel("GLOBAL_SAIOS_PER_YEAR")
    plt.ylabel("Lifespan (Years)")
    
    # 4. Final equilibrium mean Gini coefficient
    plt.subplot(3, 2, 4)
    avg_ginis = [results[q][2] for q in quotas]
    bars = plt.bar([str(q) for q in quotas], avg_ginis, color='coral')
    plt.title("Average Gini Coefficient (Last 500 Years)")
    plt.xlabel("GLOBAL_SAIOS_PER_YEAR")
    plt.ylabel("Average Gini")
    
    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2, yval + 0.01, f"{yval:.3f}", ha='center', va='bottom')

    # 5. Ratio of societal wealth to annual income
    plt.subplot(3, 2, 5)
    for q in quotas:
        series = results[q][6]
        burn_in = 1000
        start_idx = burn_in if len(series) > burn_in else 0
        x = range(start_idx, len(series))
        plt.plot(x, series[start_idx:], label=f"Quota={q}")
    plt.title("Total Wealth / Annual Land Income Ratio")
    plt.xlabel("Years")
    plt.ylabel("Reserve Ratio (Years of Income)")
    plt.legend()

    # 6. Biological byproduct: co-evolution of class and genes (shown in final subplot; default uses quota 30 data)
    plt.subplot(3, 2, 6)
    q_target = 30 if 30 in quotas else quotas[0]
    noble_beauty = results[q_target][4]
    commoner_beauty = results[q_target][5]
    
    plt.plot(noble_beauty, color='red', label="Noble's Beauty Mean")
    plt.plot(commoner_beauty, color='blue', label="Commoner's Beauty Mean")
    plt.title(f"Biological Byproduct: Class and Genetics (Quota={q_target})")
    plt.xlabel("Years")
    plt.ylabel("Beauty Score")
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)

    plt.tight_layout()
    plt.show()

    # ===========================
    # Extra plots: rise/fall history of top families under different quotas
    # ===========================
    plt.figure(figsize=(16, 12))
    
    # because there are 4 quotas, generate a 2x2 grid of plots
    for idx, q in enumerate(quotas):
        plt.subplot(2, 2, idx + 1)
        top_fams_histories = results[q][7]
        for f_id, hist in top_fams_histories:
            plt.plot(hist, label=f"Family {f_id}")
        plt.title(f"Rise and Fall of Top Families (Quota={q})")
        plt.xlabel("Years")
        plt.ylabel("Land Holdings")
        plt.legend()
        plt.grid(True, linestyle='--', alpha=0.7)

    plt.tight_layout()
    plt.show()


def run_grid_simulation(
    *,
    approvals: Sequence[float],
    quotas: Sequence[int],
    steps: int,
    base_seed: int,
    replicates: int,
    output_root: Path,
    max_workers: Optional[int] = None,
) -> Path:
    """Run full-factorial grid and save images + raw data for every scenario."""
    run_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = output_root / f"grid_{run_tag}"
    _ensure_dir(run_dir)
    cases_dir = run_dir / "cases"
    _ensure_dir(cases_dir)

    base_cfg = asdict(SimConfig())
    scenario_cfg_template = dict(base_cfg)
    scenario_cfg_template["SIM_STEPS"] = int(steps)

    run_meta = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "approvals": [float(x) for x in approvals],
        "quotas": [int(x) for x in quotas],
        "steps": int(steps),
        "replicates": int(replicates),
        "base_seed": int(base_seed),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "matplotlib": matplotlib.__version__,
        "platform": platform.platform(),
        "grid_parallel": True,
        "max_workers": int(max_workers) if max_workers is not None else None,
        "run_context": _collect_run_context(),
        "sim_config_default": base_cfg,
        "scenario_config_template": scenario_cfg_template,
        "scenario_overrides": {
            "GLOBAL_SAIOS_PER_YEAR": "from quotas",
            "P_APPROVAL": "from approvals",
            "SIM_STEPS": int(steps),
        },
        "seed_derivation": "scenario_seed = base_seed + quota*1000 + round(approval*100)*10 + replicate",
        "config_fingerprint_default": _config_fingerprint(base_cfg),
    }
    summary_csv = run_dir / "summary.csv"
    manifest_jsonl = run_dir / "manifest.jsonl"

    headers = [
        "approval",
        "quota",
        "replicate",
        "scenario_seed",
        "steps",
        "seed_py",
        "seed_np",
        "avg_gini_last500",
        "active_fams_end",
        "extinct_family_count",
        "mean_extinct_family_lifespan",
        "final_saio_price",
        "final_reserve_ratio",
        "final_noble_beauty",
        "final_commoner_beauty",
        "runtime_s",
        "scenario_dir",
    ]

    for k in asdict(SimConfig()).keys():
        headers.append(f"cfg_{k.lower()}")
    headers.append("cfg_fingerprint")
    with summary_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()

    total = len(approvals) * len(quotas) * int(replicates)
    if total == 0:
        print(f"Grid simulation complete. Results saved to: {run_dir}")
        return run_dir

    if max_workers is None:
        cpu = os.cpu_count() or 1
        max_workers = max(1, cpu - 1)
    max_workers = max(1, min(int(max_workers), total))

    run_meta["max_workers"] = int(max_workers)
    _write_json(run_dir / "run_metadata.json", run_meta)

    _ensure_cpp_sim_binary()

    tasks: List[Dict] = []
    for approval in approvals:
        for quota in quotas:
            for r in range(int(replicates)):
                scenario_name = f"approval_{_safe_float_tag(float(approval))}__quota_{int(quota):03d}__rep_{r:02d}"
                scenario_seed = int(base_seed + (int(quota) * 1000) + int(round(float(approval) * 100)) * 10 + r)
                tasks.append(
                    {
                        "scenario_name": scenario_name,
                        "scenario_dir": str(cases_dir / scenario_name),
                        "approval": float(approval),
                        "quota": int(quota),
                        "replicate": int(r),
                        "steps": int(steps),
                        "scenario_seed": int(scenario_seed),
                    }
                )

    done = 0
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=max_workers, mp_context=ctx) as pool:
        future_to_scenario = {pool.submit(_run_one_grid_case, task): task["scenario_name"] for task in tasks}

        for fut in as_completed(future_to_scenario):
            scenario_name = future_to_scenario[fut]
            try:
                result = fut.result()
            except Exception as e:
                raise RuntimeError(f"Grid case failed: {scenario_name}") from e

            done += 1
            print(f"[{done}/{total}] Finished {result['scenario_name']} ...")

            row = result["row"]
            with summary_csv.open("a", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=headers)
                writer.writerow(row)

            with manifest_jsonl.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"scenario": result["scenario_name"], **row}, ensure_ascii=False) + "\n")

    print(f"Grid simulation complete. Results saved to: {run_dir}")
    return run_dir


def main() -> None:
    # ===========================
    # Runtime parameters (edit here directly)
    # ===========================
    MODE = "grid"  # "grid" 或 "mvm"

    # simulation length
    STEPS = SimConfig.SIM_STEPS

    # root directory for batch outputs (will create grid_YYYYMMDD_HHMMSS/ beneath it)
    OUTPUT_ROOT = Path("results")

    # reproducibility: each scenario derives deterministic seeds from base_seed
    BASE_SEED = 12345

    # number of replicates per (approval, quota) scenario for robust statistics
    REPLICATES = 10

    # 
    APPROVALS = [x / 100 for x in range(5, 101, 5)]

    # 10 - 100, step 5,
    QUOTAS = list(range(5, 101, 5))

    _ensure_dir(OUTPUT_ROOT)

    if MODE == "mvm":
        run_mvm_simulation()
        return

    if MODE != "grid":
        raise ValueError(f"Unknown MODE: {MODE}")

    run_grid_simulation(
        approvals=APPROVALS,
        quotas=QUOTAS,
        steps=int(STEPS),
        base_seed=int(BASE_SEED),
        replicates=int(REPLICATES),
        output_root=OUTPUT_ROOT,
    )

if __name__ == "__main__":
    main()