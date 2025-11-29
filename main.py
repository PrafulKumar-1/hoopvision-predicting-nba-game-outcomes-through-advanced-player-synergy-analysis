import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from datetime import datetime, timedelta

# Generate synthetic NBA game data
def generate_synthetic_data(num_games=100):
    data = []
    for i in range(num_games):
        # Team names
        team1 = f"Team_{i % 10 + 1}"
        team2 = f"Team_{(i + 1) % 10 + 1}"

        # Player synergy scores (offensive and defensive) - random values
        team1_player1_off = np.random.uniform(0.7, 0.9)
        team1_player1_def = np.random.uniform(0.6, 0.8)
        team1_player2_off = np.random.uniform(0.65, 0.85)
        team1_player2_def = np.random.uniform(0.55, 0.75)
        team2_player1_off = np.random.uniform(0.6, 0.8)
        team2_player1_def = np.random.uniform(0.5, 0.7)
        team2_player2_off = np.random.uniform(0.55, 0.75)
        team2_player2_def = np.random.uniform(0.45, 0.65)

        # Overall team synergy (average of player synergies)
        team1_off_synergy = (team1_player1_off + team1_player2_off) / 2
        team1_def_synergy = (team1_player1_def + team1_player2_def) / 2
        team2_off_synergy = (team2_player1_off + team2_player2_off) / 2
        team2_def_synergy = (team2_player1_def + team2_player2_def) / 2

        # Simulate scores based on synergy (with some randomness)
        team1_score = int(team1_off_synergy * 100 + np.random.normal(0, 5))
        team2_score = int(team2_off_synergy * 100 + np.random.normal(0, 5))

        # Determine winner
        winner = 1 if team1_score > team2_score else 0  # 1 if team1 wins, 0 if team2 wins

        # Game date
        game_date = datetime.now() - timedelta(days=i)

        data.append([game_date, team1, team2, team1_off_synergy, team1_def_synergy,
                     team2_off_synergy, team2_def_synergy, team1_score, team2_score, winner])

    df = pd.DataFrame(data, columns=['Date', 'Team1', 'Team2', 'Team1_Off_Synergy',
                                       'Team1_Def_Synergy', 'Team2_Off_Synergy', 'Team2_Def_Synergy',
                                       'Team1_Score', 'Team2_Score', 'Winner'])
    return df

# Create the synthetic data
df = generate_synthetic_data()

# Feature Engineering (example: synergy difference)
df['Off_Synergy_Diff'] = df['Team1_Off_Synergy'] - df['Team2_Off_Synergy']
df['Def_Synergy_Diff'] = df['Team1_Def_Synergy'] - df['Team2_Def_Synergy']
df['Score_Diff'] = df['Team1_Score'] - df['Team2_Score']

# Prepare data for modeling
X = df[['Off_Synergy_Diff', 'Def_Synergy_Diff']]  # Features
y = df['Winner']  # Target variable (1 for Team1 win, 0 for Team2 win)

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train a Logistic Regression model
model = LogisticRegression()
model.fit(X_train, y_train)

# Make predictions on the test set
y_pred = model.predict(X_test)

# Evaluate the model
accuracy = accuracy_score(y_test, y_pred)
report = classification_report(y_test, y_pred)

print(f"Accuracy: {accuracy}")
print(f"Classification Report:\n{report}")

# Example prediction for a new game
new_game_data = pd.DataFrame({
    'Off_Synergy_Diff': [0.15],
    'Def_Synergy_Diff': [0.05]
})

prediction = model.predict(new_game_data)
print(f"Prediction for new game (1=Team1 wins, 0=Team2 wins): {prediction[0]}")