const modelSelect = document.getElementById('modelSelect');
const predictBtn = document.getElementById('predictBtn');
const resultText = document.getElementById('resultText');
const confidenceText = document.getElementById('confidenceText');
const probabilitiesBox = document.getElementById('probabilities');
const scoreResultText = document.getElementById('scoreResultText');
const homeTeamInput = document.getElementById('homeTeam');
const awayTeamInput = document.getElementById('awayTeam');
const playerNameInput = document.getElementById('playerName');
const playerTeamInput = document.getElementById('playerTeam');
const opponentTeamInput = document.getElementById('opponentTeam');
const predictScoreBtn = document.getElementById('predictScoreBtn');

let featureNames = [];

function getFeatureValues() {
  const values = {};
  for (const feature of featureNames) {
    // Keep sensible baseline ratings without exposing raw model features in UI.
    if (feature === 'Home_Elo' || feature === 'Away_Elo') {
      values[feature] = 1500;
      continue;
    }

    if (feature.includes('Close')) {
      values[feature] = 15;
      continue;
    }

    if (feature.includes('WinRate') || feature.includes('Rate')) {
      values[feature] = 0.33;
      continue;
    }

    values[feature] = 0;
  }
  return values;
}

function renderProbabilities(probabilities) {
  probabilitiesBox.innerHTML = '';
  const entries = Object.entries(probabilities || {});
  if (!entries.length) {
    return;
  }

  entries
    .sort((a, b) => b[1] - a[1])
    .forEach(([label, value]) => {
      const item = document.createElement('div');
      item.className = 'prob-item';
      item.textContent = `${label}: ${value.toFixed(2)}%`;
      probabilitiesBox.appendChild(item);
    });
}

async function loadMeta() {
  const response = await fetch('/api/meta');
  if (!response.ok) {
    throw new Error('Failed to load model metadata.');
  }

  const data = await response.json();
  featureNames = data.feature_names || [];

  modelSelect.innerHTML = '';
  for (const modelName of data.models || []) {
    const option = document.createElement('option');
    option.value = modelName;
    option.textContent = modelName;
    modelSelect.appendChild(option);
  }
}

async function predict() {
  const payload = {
    model_name: modelSelect.value,
    features: getFeatureValues(),
  };

  const response = await fetch('/api/predict', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });

  const data = await response.json();
  if (!response.ok) {
    throw new Error(data.error || 'Prediction failed.');
  }

  const home = homeTeamInput.value.trim() || 'Home Team';
  const away = awayTeamInput.value.trim() || 'Away Team';
  resultText.textContent = `${home} vs ${away}: ${data.prediction}`;

  confidenceText.textContent =
    data.confidence === null || data.confidence === undefined
      ? ''
      : `Confidence: ${Number(data.confidence).toFixed(2)}%`;

  renderProbabilities(data.class_probabilities);
}

async function predictExactScore() {
  const playerName = playerNameInput.value.trim();
  const playerTeam = playerTeamInput.value.trim();
  const opponentTeam = opponentTeamInput.value.trim();

  if (!playerName || !playerTeam || !opponentTeam) {
    throw new Error('Please enter player name, player team, and opponent team.');
  }

  const response = await fetch('/api/predict-score', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      player_name: playerName,
      team_name: playerTeam,
      opponent_name: opponentTeam,
    }),
  });

  const data = await response.json();
  if (!response.ok) {
    throw new Error(data.error || 'Score prediction failed.');
  }

  scoreResultText.textContent =
    `Predicted score (${data.team} vs ${data.opponent}): ${data.team_goals}-${data.opponent_goals}` +
    ` (xG: ${Number(data.expected_team_goals).toFixed(2)} - ${Number(data.expected_opponent_goals).toFixed(2)})`;
}

predictBtn.addEventListener('click', async () => {
  resultText.textContent = 'Predicting...';
  confidenceText.textContent = '';
  probabilitiesBox.innerHTML = '';
  try {
    await predict();
  } catch (error) {
    resultText.textContent = 'Prediction error';
    confidenceText.textContent = error.message;
  }
});

predictScoreBtn.addEventListener('click', async () => {
  scoreResultText.textContent = 'Predicting exact score...';
  try {
    await predictExactScore();
  } catch (error) {
    scoreResultText.textContent = `Score prediction error: ${error.message}`;
  }
});

loadMeta().catch((error) => {
  resultText.textContent = 'Startup error';
  confidenceText.textContent = error.message;
});
