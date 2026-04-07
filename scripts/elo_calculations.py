import pandas as pd
import math
from pathlib import Path

# Resolve project paths relative to this script.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
INPUT_FILE = PROJECT_ROOT / "data" / "processed_matches.csv"
OUTPUT_FILE = PROJECT_ROOT / "data" / "processed_matches_with_elo.csv"

# Load dataset
df = pd.read_csv(INPUT_FILE)
df['Date'] = pd.to_datetime(df['Date'])
df = df.sort_values('Date').reset_index(drop=True)

# Dictionary to store team Elo ratings
elo_ratings = {}

# Dictionary to store team Pi ratings
pi_ratings = {}

# Dictionaries to store team Berrar ratings
berrar_attack = {}
berrar_defense = {}

# Elo constant
K = 20

# Pi learning rate and scale used to convert rating diff into expected goal diff
PI_K = 0.05
PI_SCALE = 400.0

# Berrar learning rate
BERRAR_K = 0.05

# Lists to store Elo values
home_elo_list = []
away_elo_list = []

# Lists to store Pi values
home_pi_list = []
away_pi_list = []

# Lists to store Berrar values
attack_home_list = []
defense_home_list = []
attack_away_list = []
defense_away_list = []

for index, row in df.iterrows():

    home = row['HomeTeam']
    away = row['AwayTeam']

    # Assign initial Elo if team appears first time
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

    home_elo = elo_ratings[home]
    away_elo = elo_ratings[away]

    home_elo_list.append(home_elo)
    away_elo_list.append(away_elo)

    home_pi = pi_ratings[home]
    away_pi = pi_ratings[away]

    # Store pre-match Pi ratings (no leakage)
    home_pi_list.append(home_pi)
    away_pi_list.append(away_pi)

    attack_home = berrar_attack[home]
    defense_home = berrar_defense[home]
    attack_away = berrar_attack[away]
    defense_away = berrar_defense[away]

    # Store pre-match Berrar ratings (no leakage)
    attack_home_list.append(attack_home)
    defense_home_list.append(defense_home)
    attack_away_list.append(attack_away)
    defense_away_list.append(defense_away)

    # Expected scores
    expected_home = 1 / (1 + 10 ** ((away_elo - home_elo) / 400))
    expected_away = 1 - expected_home

    # Actual match result
    if row['FTR'] == 'H':
        score_home = 1
        score_away = 0
    elif row['FTR'] == 'A':
        score_home = 0
        score_away = 1
    else:
        score_home = 0.5
        score_away = 0.5

    # Update Elo ratings
    elo_ratings[home] = home_elo + K * (score_home - expected_home)
    elo_ratings[away] = away_elo + K * (score_away - expected_away)

    # Update Pi ratings from expected vs actual goal difference
    expected_goal_diff = (home_pi - away_pi) / PI_SCALE
    actual_goal_diff = row['FTHG'] - row['FTAG']
    delta = PI_K * (actual_goal_diff - expected_goal_diff)

    pi_ratings[home] = home_pi + delta
    pi_ratings[away] = away_pi - delta

    # Update Berrar ratings using expected vs actual goals
    actual_home_goals = row['FTHG']
    actual_away_goals = row['FTAG']

    # Stabilize expected goals to avoid numerical blow-up in long sequences.
    expected_home_goals = min(max(attack_home * defense_away, 0.0), 10.0)
    expected_away_goals = min(max(attack_away * defense_home, 0.0), 10.0)

    new_attack_home = attack_home + BERRAR_K * (actual_home_goals - expected_home_goals)
    new_attack_away = attack_away + BERRAR_K * (actual_away_goals - expected_away_goals)

    new_defense_home = defense_home + BERRAR_K * (expected_away_goals - actual_away_goals)
    new_defense_away = defense_away + BERRAR_K * (expected_home_goals - actual_home_goals)

    home_attack_val = new_attack_home if math.isfinite(new_attack_home) else 1.0
    away_attack_val = new_attack_away if math.isfinite(new_attack_away) else 1.0
    home_defense_val = new_defense_home if math.isfinite(new_defense_home) else 1.0
    away_defense_val = new_defense_away if math.isfinite(new_defense_away) else 1.0

    berrar_attack[home] = min(max(home_attack_val, 0.01), 5.0)
    berrar_attack[away] = min(max(away_attack_val, 0.01), 5.0)
    berrar_defense[home] = min(max(home_defense_val, 0.01), 5.0)
    berrar_defense[away] = min(max(away_defense_val, 0.01), 5.0)

# Add Elo columns to dataset
df['Home_Elo'] = home_elo_list
df['Away_Elo'] = away_elo_list
df['Elo_Diff'] = df['Home_Elo'] - df['Away_Elo']
df['Home_Pi'] = home_pi_list
df['Away_Pi'] = away_pi_list
df['Pi_Diff'] = df['Home_Pi'] - df['Away_Pi']
df['Pi_home'] = df['Home_Pi']
df['Pi_away'] = df['Away_Pi']
df['Pi_diff'] = df['Pi_Diff']
df['Attack_Home'] = attack_home_list
df['Defense_Home'] = defense_home_list
df['Attack_Away'] = attack_away_list
df['Defense_Away'] = defense_away_list
df['Attack_Diff'] = df['Attack_Home'] - df['Attack_Away']
df['Defense_Diff'] = df['Defense_Home'] - df['Defense_Away']
df['Attack_vs_Defense'] = df['Attack_Home'] * df['Defense_Away']
df['Attack_home'] = df['Attack_Home']
df['Defense_home'] = df['Defense_Home']
df['Attack_away'] = df['Attack_Away']
df['Defense_away'] = df['Defense_Away']
df['Attack_diff'] = df['Attack_Diff']
df['Defense_diff'] = df['Defense_Diff']

# Save new dataset
df.to_csv(OUTPUT_FILE, index=False)

print(f"Elo, Pi, and Berrar calculation completed. File saved as {OUTPUT_FILE}")