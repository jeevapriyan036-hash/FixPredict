"""Synthetic dataset generator for FixPredict AI.

Generates >= 5,500 realistic apartment maintenance records over a 24-month window.
All records are SYNTHETIC and simulate noisy post-hoc escalation outcomes from
latent risk processes rather than deterministic rules.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config import Config

CATEGORY_BASE_RISK = {
    "Plumbing": -0.35,
    "Water Leakage": 0.45,
    "Lift Malfunction": 0.70,
    "Electrical": 0.55,
    "Structural": 0.35,
    "Security": 0.50,
    "Waste Management": -0.65,
    "Other": -0.55,
}

CATEGORY_AVG_RES_HOURS = {
    "Plumbing": 16.0,
    "Water Leakage": 11.0,
    "Lift Malfunction": 7.5,
    "Electrical": 10.0,
    "Structural": 36.0,
    "Security": 5.5,
    "Waste Management": 18.0,
    "Other": 24.0,
}

DESCRIPTION_TEMPLATES = {
    "Plumbing": {
        "normal": [
            "Slow kitchen sink drainage in apartment bathroom.",
            "Minor tap dripping continuously in utility area.",
            "Flush tank refill valve making light noise.",
            "Bathroom washbasin pipe needs tightening.",
        ],
        "risky": [
            "Main bathroom drain blocked and water backing up onto floor.",
            "Burst supply valve under sink leaking into lower apartment.",
            "Sewage smell and clogged toilet riser pipe across two floors.",
            "Hot water pipe joint ruptured near utility shaft.",
        ],
    },
    "Water Leakage": {
        "normal": [
            "Slight dampness near balcony window corner after rain.",
            "Minor seepage spot on utility ceiling corner.",
            "Small puddle near AC condensate drain outlet.",
        ],
        "risky": [
            "Ceiling dripping steadily onto electrical light fixture.",
            "Water flooding corridor from overhead tank supply line.",
            "Active pipe leakage soaking bedroom wall and wooden cabinet.",
            "Heavy seepage causing plaster flaking near main riser.",
        ],
    },
    "Lift Malfunction": {
        "normal": [
            "Lift door sensor pausing slightly longer before closing.",
            "Floor indicator LED flickering inside passenger elevator.",
            "Elevator button on 4th floor requires firm press.",
        ],
        "risky": [
            "Lift stuck between 3rd and 4th floor with sudden jerk.",
            "Service elevator stopped working during peak morning hours.",
            "Unusual grinding noise and sudden drop alarm in tower lift.",
            "Passengers briefly trapped inside elevator after power trip.",
        ],
    },
    "Electrical": {
        "normal": [
            "Corridor tube light flickering on second floor.",
            "Intercom buzzer volume low in lobby panel.",
            "Exhaust fan switch loose in common restroom.",
        ],
        "risky": [
            "Sparking inside main distribution board with burning smell.",
            "Frequent short circuit tripping entire floor MCB breaker.",
            "Exposed live wire near basement parking pillar.",
            "Electric shock felt on metal staircase railing near meter box.",
        ],
    },
    "Structural": {
        "normal": [
            "Hairline plaster crack near bedroom window frame.",
            "Loose floor tile near lobby entrance.",
            "Balcony railing paint peeling near corner.",
        ],
        "risky": [
            "Deep diagonal crack in load-bearing beam near basement.",
            "Ceiling plaster chunk fell down in common hallway.",
            "Wide crack in wall expanding near stairwell landing.",
            "Concrete spalling exposing rusted rebar on podium slab.",
        ],
    },
    "Security": {
        "normal": [
            "Basement pedestrian gate latch requires lubrication.",
            "CCTV camera angle slightly shifted near rear lawn.",
            "Visitor intercom screen dim at Block B entrance.",
        ],
        "risky": [
            "Main perimeter gate motor failed leaving entry unlocked overnight.",
            "Multiple lobby access doors not locking after power fluctuation.",
            "Emergency exit fire door alarm disabled and lock broken.",
            "Basement CCTV NVR offline across entire parking wing.",
        ],
    },
    "Waste Management": {
        "normal": [
            "Wet waste bin lid hinge broken near service shaft.",
            "Garbage chute door handle slightly stiff on 5th floor.",
            "Collection cart wheel squeaking in basement bay.",
        ],
        "risky": [
            "Garbage chute blocked on 3rd floor causing foul overflow.",
            "Waste compactor jammed with leachate leaking onto parking floor.",
            "Uncollected medical and wet waste attracting pests in shaft.",
        ],
    },
    "Other": {
        "normal": [
            "Park bench wooden slat loose near children play area.",
            "Mailbox lock needs replacement in Block C lobby.",
            "Notice board glass latch loose near clubhouse.",
        ],
        "risky": [
            "Fallen tree branch blocking emergency fire tender driveway.",
            "Basement ventilation fan failed causing heavy exhaust buildup.",
            "Broken glass panel near main atrium walkway.",
        ],
    },
}

URGENCY_MODIFIERS = [
    "",
    "Reported again after previous temporary patch.",
    "Affecting multiple neighboring apartments since morning.",
    "Situation worsening quickly over the past few hours.",
    "Requires urgent technician inspection.",
    "Resident requested callback when technician arrives.",
]


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))


def generate_synthetic_dataset(n_rows: int = 5500, seed: int = 42) -> pd.DataFrame:
    """Generate a synthetic maintenance dataset with realistic noise and timestamps."""
    rng = np.random.default_rng(seed)
    end_date = datetime(2026, 12, 15, 12, 0, tzinfo=timezone.utc)
    start_date = end_date - timedelta(days=730)  # 24 months

    categories = rng.choice(
        Config.CATEGORIES,
        size=n_rows,
        p=[0.18, 0.16, 0.10, 0.15, 0.08, 0.09, 0.13, 0.11],
    )
    severities = rng.choice(
        Config.SEVERITIES,
        size=n_rows,
        p=[0.28, 0.40, 0.23, 0.09],
    )
    blocks = rng.choice(Config.BLOCKS, size=n_rows)

    # Random timestamps sorted chronologically for realistic time-based split
    offsets_sec = rng.integers(0, int((end_date - start_date).total_seconds()), size=n_rows)
    offsets_sec.sort()
    reported_dates = [
        (start_date + timedelta(seconds=int(s))).strftime("%Y-%m-%d %H:%M:%S")
        for s in offsets_sec
    ]

    # Pending hours right-skewed depending slightly on category & severity
    sev_hour_scale = np.array([{"Low": 1.15, "Medium": 1.0, "High": 0.9, "Severe": 0.75}[s] for s in severities])
    pending_hours = np.round(rng.lognormal(mean=2.1, sigma=0.95, size=n_rows) * sev_hour_scale, 2)
    pending_hours = np.clip(pending_hours, 0.2, 240.0)

    sla_hours = np.array([Config.CATEGORY_SLA_HOURS[c] for c in categories], dtype=float)
    sla_elapsed_ratio = np.round(pending_hours / sla_hours, 3)

    previous_similar_count = rng.poisson(
        lam=np.where(np.isin(categories, ["Plumbing", "Water Leakage", "Waste Management"]), 2.8, 1.4)
    )
    open_complaints_in_block = rng.poisson(lam=5.5, size=n_rows)
    open_complaints_in_block = np.clip(open_complaints_in_block, 0, 28)

    # Residents affected depends on category
    shared_infra = np.isin(categories, ["Lift Malfunction", "Water Leakage", "Security", "Waste Management"])
    residents_affected = np.where(
        shared_infra,
        rng.integers(2, 48, size=n_rows),
        rng.integers(1, 6, size=n_rows),
    )

    # Historical average resolution time of OTHER similar complaints in category (last 180d)
    base_avg_res = np.array([CATEGORY_AVG_RES_HOURS[c] for c in categories], dtype=float)
    avg_past_resolution_hours = np.round(
        base_avg_res * rng.normal(loc=1.0, scale=0.18, size=n_rows) + open_complaints_in_block * 0.35,
        2,
    )
    avg_past_resolution_hours = np.clip(avg_past_resolution_hours, 1.5, 96.0)

    # Maintenance technician availability drops when workload in block is high
    avail_prob = np.clip(0.84 - 0.025 * open_complaints_in_block, 0.2, 0.92)
    maintenance_available = (rng.random(n_rows) < avail_prob).astype(int)

    # Recurrence in same flat + category within 60 days
    rec_prob = np.where(np.isin(categories, ["Plumbing", "Water Leakage", "Lift Malfunction"]), 0.24, 0.12)
    is_recurrence = (rng.random(n_rows) < rec_prob).astype(int)

    # Latent escalation risk (unobserved ground-truth propensity + noise)
    cat_effect = np.array([CATEGORY_BASE_RISK[c] for c in categories])
    sev_num = np.array([{"Low": 0.0, "Medium": 0.55, "High": 1.35, "Severe": 2.35}[s] for s in severities])

    latent_z = (
        -3.55
        + cat_effect
        + sev_num
        + 0.45 * np.log1p(pending_hours)
        + 0.80 * np.clip(sla_elapsed_ratio, 0.0, 4.0)
        + 1.05 * is_recurrence
        + 0.20 * np.clip(previous_similar_count, 0, 10)
        + 0.09 * open_complaints_in_block
        - 0.85 * maintenance_available
        + 0.22 * np.log1p(residents_affected)
        + 0.03 * (avg_past_resolution_hours - 15.0)
        + rng.normal(0.0, 0.55, size=n_rows)
    )
    true_prob = _sigmoid(latent_z)

    # Generate realistic text correlated with latent risk (not 1-to-1)
    descriptions = []
    for i in range(n_rows):
        cat = categories[i]
        use_risky = rng.random() < (0.12 + 0.72 * true_prob[i])
        pool = DESCRIPTION_TEMPLATES[cat]["risky" if use_risky else "normal"]
        base_txt = rng.choice(pool)
        mod = rng.choice(URGENCY_MODIFIERS, p=[0.42, 0.14, 0.12, 0.12, 0.12, 0.08])
        descriptions.append(f"{base_txt} {mod}".strip())

    # Post-hoc outcomes (recorded AFTER complaint completes, NOT available at prediction time)
    was_escalated = (rng.random(n_rows) < np.clip(true_prob * 0.42, 0.005, 0.90)).astype(int)
    breached_sla_over_100pct = (
        rng.random(n_rows) < np.clip(true_prob * 0.40 + 0.05 * (sla_elapsed_ratio > 1.2), 0.005, 0.90)
    ).astype(int)
    was_reopened = (rng.random(n_rows) < np.clip(true_prob * 0.22 + 0.07 * is_recurrence, 0.005, 0.80)).astype(int)
    caused_secondary_damage = (rng.random(n_rows) < np.clip(true_prob * 0.14, 0.002, 0.70)).astype(int)

    escalation_risk = (
        (was_escalated == 1)
        | (breached_sla_over_100pct == 1)
        | (was_reopened == 1)
        | (caused_secondary_damage == 1)
    ).astype(int)

    # Inject ~5% label noise so outcomes reflect real-world ambiguity
    flip_mask = rng.random(n_rows) < 0.05
    escalation_risk = np.where(flip_mask, 1 - escalation_risk, escalation_risk)

    df = pd.DataFrame(
        {
            "is_synthetic": "SYNTHETIC",
            "reported_date": reported_dates,
            "block": blocks,
            "category": categories,
            "severity": severities,
            "description": descriptions,
            "pending_hours": pending_hours,
            "previous_similar_count": previous_similar_count,
            "residents_affected": residents_affected,
            "avg_past_resolution_hours": avg_past_resolution_hours,
            "sla_elapsed_ratio": sla_elapsed_ratio,
            "open_complaints_in_block": open_complaints_in_block,
            "maintenance_available": maintenance_available,
            "is_recurrence": is_recurrence,
            # Post-hoc outcomes (for auditability/target provenance; never used as features)
            "was_escalated": was_escalated,
            "breached_sla_over_100pct": breached_sla_over_100pct,
            "was_reopened": was_reopened,
            "caused_secondary_damage": caused_secondary_damage,
            "escalation_risk": escalation_risk,
        }
    )

    # Inject realistic missing/inconsistent entries (~1-2%) for preprocessing.clean_dataframe() to handle & log
    miss_idx_hours = rng.choice(n_rows, size=max(10, int(0.015 * n_rows)), replace=False)
    df.loc[miss_idx_hours[: len(miss_idx_hours) // 2], "pending_hours"] = np.nan
    df.loc[miss_idx_hours[len(miss_idx_hours) // 2 :], "pending_hours"] = -1.5

    miss_idx_sev = rng.choice(n_rows, size=max(10, int(0.02 * n_rows)), replace=False)
    df.loc[miss_idx_sev[: len(miss_idx_sev) // 2], "severity"] = "high "
    df.loc[miss_idx_sev[len(miss_idx_sev) // 2 :], "severity"] = np.nan

    miss_idx_cat = rng.choice(n_rows, size=max(8, int(0.01 * n_rows)), replace=False)
    df.loc[miss_idx_cat[: len(miss_idx_cat) // 2], "category"] = "plumbing "
    df.loc[miss_idx_cat[len(miss_idx_cat) // 2 :], "category"] = np.nan

    miss_idx_sla = rng.choice(n_rows, size=max(8, int(0.01 * n_rows)), replace=False)
    df.loc[miss_idx_sla, "sla_elapsed_ratio"] = np.nan

    miss_idx_txt = rng.choice(n_rows, size=max(5, int(0.005 * n_rows)), replace=False)
    df.loc[miss_idx_txt, "description"] = np.nan

    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate SYNTHETIC FixPredict dataset.")
    parser.add_argument("--rows", type=int, default=5500, help="Number of synthetic rows (>= 5000).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--out", type=str, default=Config.DATASET_PATH, help="Output CSV path.")
    args = parser.parse_args()

    if args.rows < 5000:
        raise ValueError("Dataset must contain at least 5,000 rows.")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    df = generate_synthetic_dataset(n_rows=args.rows, seed=args.seed)
    df.to_csv(out_path, index=False)

    notice_path = out_path.parent / "SYNTHETIC_DATA_NOTICE.txt"
    notice_path.write_text(
        "NOTICE: dataset/maintenance_complaints.csv contains 100% SYNTHETIC data generated by\n"
        "ml/generate_dataset.py for demonstration and baseline training only.\n"
        "Metrics on synthetic data do not establish real-world accuracy.\n",
        encoding="utf-8",
    )

    pos_rate = float(df["escalation_risk"].mean())
    print(f"Generated SYNTHETIC dataset: {len(df)} rows -> {out_path} (positive rate={pos_rate:.3f})")


if __name__ == "__main__":
    main()
