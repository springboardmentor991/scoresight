const featuresGrid = document.getElementById('featuresGrid');
const modelSelect = document.getElementById('modelSelect');
const predictBtn = document.getElementById('predictBtn');
const balancedPresetBtn = document.getElementById('balancedPresetBtn');
const resultText = document.getElementById('resultText');
const confidenceText = document.getElementById('confidenceText');
const probabilitiesBox = document.getElementById('probabilities');
const homeTeamInput = document.getElementById('homeTeam');
const awayTeamInput = document.getElementById('awayTeam');

let featureNames = [];

function createFeatureInput(name) {
  const wrapper = document.createElement('label');
  wrapper.className = 'feature-field';

  const caption = document.createElement('span');
  caption.textContent = name;

  const input = document.createElement('input');
  input.type = 'number';
  input.step = 'any';
  input.value = '0';
  input.dataset.feature = name;

  wrapper.appendChild(caption);
  wrapper.appendChild(input);
  return wrapper;
}

function getFeatureValues() {
  const values = {};
  for (const input of featuresGrid.querySelectorAll('input[data-feature]')) {
    values[input.dataset.feature] = Number(input.value || 0);
  }
  return values;
}

function applyBalancedPreset() {
  for (const input of featuresGrid.querySelectorAll('input[data-feature]')) {
    const feature = input.dataset.feature;
    if (feature === 'Home_Elo' || feature === 'Away_Elo') {
      input.value = '1500';
      continue;
    }

    if (feature.includes('Close')) {
      input.value = '15';
      continue;
    }

    if (feature.includes('WinRate') || feature.includes('Rate')) {
      input.value = '0.33';
      continue;
    }

    input.value = '0';
  }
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

  featuresGrid.innerHTML = '';
  for (const name of featureNames) {
    featuresGrid.appendChild(createFeatureInput(name));
  }

  applyBalancedPreset();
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

balancedPresetBtn.addEventListener('click', () => {
  applyBalancedPreset();
});

loadMeta().catch((error) => {
  resultText.textContent = 'Startup error';
  confidenceText.textContent = error.message;
});
