import pandas as pd
import math
import numpy as np
from pathlib import Path

# Resolve project paths relative to this script.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
INPUT_FILE = PROJECT_ROOT / "data" / "processed_matches.csv"
OUTPUT_FILE = PROJECT_ROOT / "data" / "processed_matches_with_elo.csv"

# Load dataset
df = pd.read_csv(INPUT_FILE)
df['Date'] = pd.to_datetime(df['Date'])
df = df.sort_values('Date').reset_index(drop=True)

# Calculate league average goals for Berrar normalization
league_avg_goals = df["FTHG"].mean()
print(f"League average goals per match: {league_avg_goals:.2f}")

# Dictionary to store team Elo ratings
elo_ratings = {}
last_elo_update = {}  # Track date of last rating update for season reset

# Dictionary to store team Pi ratings
pi_ratings = {}

# Dictionaries to store team Berrar ratings
berrar_attack = {}
berrar_defense = {}

# Elo constant
K = 20

# Pi learning rate and scale (improved logistic expectation)
PI_K = 0.03  # Tuned learning rate for better Pi updates
PI_SCALE = 400.0

# Berrar learning rate (tuned)
BERRAR_K = 0.02  # Tuned for stability

# Lists to store rating values
home_elo_list = []
away_elo_list = []
home_pi_list = []
away_pi_list = []
attack_home_list = []
defense_home_list = []
attack_away_list = []
defense_away_list = []

def detect_season_boundary(current_date, last_update_date):
    """Detect if we've crossed a season boundary (summer reset)."""
    if last_update_date is None:
        return False
    prev_month = last_update_date.month
    curr_month = current_date.month
    return (prev_month <= 7 and curr_month >= 8)

def reset_team_ratings(team, is_new_season):
    """Reset ratings for a team at season start."""
    if is_new_season:
        elo_ratings[team] *= 0.7          # Decay old strength (regression to mean)
        pi_ratings[team] *= 0.7
        berrar_attack[team] = 1.0         # Reset attack/defense to neutral
        berrar_defense[team] = 1.0

for index, row in df.iterrows():
    home = row['HomeTeam']
    away = row['AwayTeam']
    match_date = row['Date']
    
    # Check for season boundary
    home_new_season = detect_season_boundary(match_date, last_elo_update.get(home))
    away_new_season = detect_season_boundary(match_date, last_elo_update.get(away))
    
    # Apply season reset if boundary crossed
    if home_new_season:
        reset_team_ratings(home, True)
    if away_new_season:
        reset_team_ratings(away, True)

    # Assign initial ratings if team appears first time
    if home not in elo_ratings:
        elo_ratings[home] = 1500
    if away not in elo_ratings:
        elo_ratings[away] = 1500

    if home not in pi_ratings:
        pi_ratings[home] = 1500.0
    if away not in pi_ratings:
        pi_ratings[away] = 1500.0

    if home not in berrar_attack:
        berrar_attack[home] = 1.0
    if away not in berrar_attack:
        berrar_attack[away] = 1.0
    if home not in berrar_defense:
        berrar_defense[home] = 1.0
    if away not in berrar_defense:
        berrar_defense[away] = 1.0

    # Get pre-match ratings (CRITICAL: no leakage)
    home_elo = elo_ratings[home]
    away_elo = elo_ratings[away]
    home_elo_list.append(home_elo)
    away_elo_list.append(away_elo)

    home_pi = pi_ratings[home]
    away_pi = pi_ratings[away]
    home_pi_list.append(home_pi)
    away_pi_list.append(away_pi)

    attack_home = berrar_attack[home]
    defense_home = berrar_defense[home]
    attack_away = berrar_attack[away]
    defense_away = berrar_defense[away]
    attack_home_list.append(attack_home)
    defense_home_list.append(defense_home)
    attack_away_list.append(attack_away)
    defense_away_list.append(defense_away)

    # Elo update
    expected_home = 1 / (1 + 10 ** ((away_elo - home_elo) / 400))
    expected_away = 1 - expected_home

    if row['FTR'] == 'H':
        score_home, score_away = 1.0, 0.0
    elif row['FTR'] == 'A':
        score_home, score_away = 0.0, 1.0
    else:
        score_home, score_away = 0.5, 0.5

    elo_ratings[home] = home_elo + K * (score_home - expected_home)
    elo_ratings[away] = away_elo + K * (score_away - expected_away)

    # Pi update (IMPROVED: logistic expectation like Elo)
    expected_home_pi = 1 / (1 + 10 ** ((away_pi - home_pi) / PI_SCALE))
    expected_gd_pi = expected_home_pi * 2 - 1
    actual_gd = row['FTHG'] - row['FTAG']
    actual_gd_scaled = np.clip(actual_gd / 5.0, -1, 1)
    
    gd_delta = PI_K * (actual_gd_scaled - expected_gd_pi)
    pi_ratings[home] = home_pi + gd_delta
    pi_ratings[away] = away_pi - gd_delta

    # Berrar update (IMPROVED: normalized with league average)
    actual_home_goals = row['FTHG']
    actual_away_goals = row['FTAG']

    # Normalize expected goals with league average
    exp_home = (attack_home * defense_away) * league_avg_goals
    exp_away = (attack_away * defense_home) * league_avg_goals
    
    # Clip to prevent blow-up
    exp_home = np.clip(exp_home, 0.0, 10.0)
    exp_away = np.clip(exp_away, 0.0, 10.0)

    new_attack_home = attack_home + BERRAR_K * (actual_home_goals - exp_home)
    new_attack_away = attack_away + BERRAR_K * (actual_away_goals - exp_away)

    new_defense_home = defense_home + BERRAR_K * (exp_away - actual_away_goals)
    new_defense_away = defense_away + BERRAR_K * (exp_home - actual_home_goals)

    # Ensure finite values
    new_attack_home = new_attack_home if np.isfinite(new_attack_home) else 1.0
    new_attack_away = new_attack_away if np.isfinite(new_attack_away) else 1.0
    new_defense_home = new_defense_home if np.isfinite(new_defense_home) else 1.0
    new_defense_away = new_defense_away if np.isfinite(new_defense_away) else 1.0

    # Update with bounds
    berrar_attack[home] = np.clip(new_attack_home, 0.3, 3.0)
    berrar_attack[away] = np.clip(new_attack_away, 0.3, 3.0)
    berrar_defense[home] = np.clip(new_defense_home, 0.3, 3.0)
    berrar_defense[away] = np.clip(new_defense_away, 0.3, 3.0)
    
    # Update last match dates for season detection
    last_elo_update[home] = match_date
    last_elo_update[away] = match_date

# Add ratings to dataframe
df['Home_Elo'] = home_elo_list
df['Away_Elo'] = away_elo_list
df['Elo_Diff'] = df['Home_Elo'] - df['Away_Elo']

df['Pi_home'] = home_pi_list
df['Pi_away'] = away_pi_list
df['Pi_diff'] = df['Pi_home'] - df['Pi_away']

df['Attack_home'] = attack_home_list
df['Defense_home'] = defense_home_list
df['Attack_away'] = attack_away_list
df['Defense_away'] = defense_away_list

# Add interaction features (CRITICAL for model)
df['Attack_diff'] = df['Attack_home'] - df['Attack_away']
df['Defense_diff'] = df['Defense_home'] - df['Defense_away']
df['Home_Attack_vs_Away_Def'] = df['Attack_home'] * df['Defense_away']
df['Away_Attack_vs_Home_Def'] = df['Attack_away'] * df['Defense_home']

# Add home advantage feature
df['Home_advantage'] = 1  # Constant home advantage

# Save enhanced dataset
df.to_csv(OUTPUT_FILE, index=False)

print(f"\n✅ Elo, Pi, and Berrar ratings calculated with improvements:")
print(f"   - Season reset enabled (decay factor: 0.7)")
print(f"   - Pi ratings: improved logistic expectation")
print(f"   - Berrar ratings: normalized with league average ({league_avg_goals:.2f})")
print(f"   - Interaction features added")
print(f"   - Home advantage feature added")
print(f"\nFile saved: {OUTPUT_FILE}")
