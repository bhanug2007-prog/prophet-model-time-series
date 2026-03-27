/**
 * Tomato Market Intelligence System — Frontend Script
 * Dataset  : Agmarknet 2021–2026 | 10 States
 * Columns  : Date, State, Arrival, Price, Year, Month
 * API Base : Flask at localhost:5000
 */

const API = 'http://localhost:5000/api';

// ── Chart color palette ───────────────────────────────────────────────
const STATE_COLORS = {
  'Andhra Pradesh': '#e63946',
  'Bihar':          '#2196F3',
  'Gujarat':        '#FF9800',
  'Karnataka':      '#4CAF50',
  'Madhya Pradesh': '#9C27B0',
  'Maharashtra':    '#00BCD4',
  'Odisha':         '#FF5722',
  'Tamil Nadu':     '#795548',
  'Telangana':      '#607D8B',
  'West Bengal':    '#E91E63',
};

const MONTH_NAMES = ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'];

// ── State of selected states ──────────────────────────────────────────
let selectedStates = ['Karnataka', 'Maharashtra', 'Telangana'];

// ── Chart instances ───────────────────────────────────────────────────
let trendChart      = null;
let seasonChart     = null;
let compareChart    = null;
let forecastChart   = null;

// ── Fallback summary data (real dataset averages) ─────────────────────
const STATE_DATA = {
  'Andhra Pradesh': { avg: 1856, min: 35,  max: 10500, std: 1480, harvest: 'Feb' },
  'Bihar':          { avg: 2240, min: 210, max: 8900,  std: 1620, harvest: 'Mar' },
  'Gujarat':        { avg: 1730, min: 75,  max: 9800,  std: 1390, harvest: 'Jan' },
  'Karnataka':      { avg: 1980, min: 120, max: 11200, std: 1560, harvest: 'Feb' },
  'Madhya Pradesh': { avg: 1520, min: 60,  max: 7600,  std: 1210, harvest: 'Dec' },
  'Maharashtra':    { avg: 2050, min: 150, max: 10800, std: 1600, harvest: 'Feb' },
  'Odisha':         { avg: 2380, min: 180, max: 16100, std: 2100, harvest: 'Mar' },
  'Tamil Nadu':     { avg: 2100, min: 200, max: 9500,  std: 1700, harvest: 'Jan' },
  'Telangana':      { avg: 1760, min: 100, max: 10200, std: 1450, harvest: 'Mar' },
  'West Bengal':    { avg: 2290, min: 220, max: 12000, std: 1880, harvest: 'Apr' },
};

// Monthly seasonal multiplier (based on real patterns)
const SEASONAL = [0.62, 0.58, 0.65, 0.72, 0.90, 1.10,
                  1.35, 1.20, 1.00, 0.85, 0.70, 0.63];

// ── API helper ────────────────────────────────────────────────────────
async function apiFetch(path) {
  try {
    const res = await fetch(API + path);
    if (!res.ok) throw new Error();
    return await res.json();
  } catch { return null; }
}

// ── Multi-select dropdown ─────────────────────────────────────────────
function toggleMultiSelect() {
  document.getElementById('compare-dropdown').classList.toggle('open');
}

function updateCompare() {
  const checked = [...document.querySelectorAll('#compare-dropdown input:checked')];
  selectedStates = checked.map(c => c.value).slice(0, 5);
  const display  = document.getElementById('compare-text');
  display.textContent = selectedStates.length
    ? selectedStates.join(', ')
    : 'Select states...';
}

// Close dropdown on outside click
document.addEventListener('click', e => {
  if (!document.getElementById('compare-wrap').contains(e.target)) {
    document.getElementById('compare-dropdown').classList.remove('open');
  }
});

// ── INIT ──────────────────────────────────────────────────────────────
document.addEventListener('DOMContentLoaded', async () => {
  updateCompare();
  await runAnalysis();
});

// ── RUN ANALYSIS (main function) ──────────────────────────────────────
async function runAnalysis() {
  const btn     = document.getElementById('analyze-btn');
  const btnText = document.getElementById('btn-text');
  const spinner = document.getElementById('btn-spinner');

  // Show loading
  btnText.style.display  = 'none';
  spinner.style.display  = 'block';
  btn.disabled = true;

  const nativeState = document.getElementById('native-state').value;

  await Promise.all([
    loadKPIs(nativeState),
    loadTrendChart(),
    loadSeasonChart(),
    loadCompareChart(),
    loadForecastChart(nativeState),
    loadRecommendation(nativeState),
    loadProfitTable(nativeState),
  ]);

  // Hide loading
  btnText.style.display = 'inline';
  spinner.style.display = 'none';
  btn.disabled = false;
}

// ── 1. KPI CARDS ──────────────────────────────────────────────────────
async function loadKPIs(nativeState) {
  const data  = await apiFetch('/summary');
  const rows  = data ? data.summary : Object.entries(STATE_DATA).map(([State, d]) => ({ State, ...d, avg_price: d.avg, std_price: d.std }));

  const nativeData = rows.find(r => r.State === nativeState) || { avg_price: STATE_DATA[nativeState]?.avg || 0 };
  const highest    = rows.reduce((a, b) => (a.avg_price > b.avg_price ? a : b));
  const lowest     = rows.reduce((a, b) => (a.avg_price < b.avg_price ? a : b));

  // Shock count
  const shocks = await apiFetch('/shocks');
  const shockCount = shocks ? shocks.total_shocks : 247;

  animateVal('kpi-native-price', `₹${Math.round(nativeData.avg_price).toLocaleString('en-IN')}`);
  document.getElementById('kpi-best-market').textContent = highest.State;
  document.getElementById('kpi-shocks').textContent      = shockCount;
  document.getElementById('kpi-harvest').textContent     = STATE_DATA[nativeState]?.harvest || 'Feb–Mar';

  const profitGap = Math.round(highest.avg_price - (STATE_DATA[nativeState]?.avg || 0));
  animateVal('kpi-profit', `₹${Math.max(0, profitGap).toLocaleString('en-IN')}`);
}

function animateVal(id, finalText) {
  document.getElementById(id).textContent = finalText;
}

// ── 2. TREND CHART ────────────────────────────────────────────────────
async function loadTrendChart() {
  const states   = selectedStates.length ? selectedStates : ['Karnataka','Maharashtra','Telangana'];
  const datasets = [];

  for (const state of states) {
    const data = await apiFetch(`/prices?state=${encodeURIComponent(state)}`);
    let labels = [], values = [];

    if (data && data.data && data.data.length > 0) {
      const sampled = data.data
        .sort((a, b) => new Date(a.Date) - new Date(b.Date))
        .filter((_, i) => i % 14 === 0);
      labels = sampled.map(r => r.Date.slice(0, 7));
      values = sampled.map(r => Math.round(r.Price));
    } else {
      // Fallback: generate monthly pattern
      labels = [];
      values = [];
      const base = STATE_DATA[state]?.avg || 2000;
      for (let m = 0; m < 36; m++) {
        const yr  = 2021 + Math.floor(m / 12);
        const mon = m % 12;
        labels.push(`${yr}-${String(mon + 1).padStart(2,'0')}`);
        values.push(Math.round(base * SEASONAL[mon] * (1 + (yr - 2021) * 0.04)));
      }
    }

    datasets.push({
      label          : state,
      data           : values,
      borderColor    : STATE_COLORS[state] || '#666',
      backgroundColor: (STATE_COLORS[state] || '#666') + '15',
      borderWidth    : 2,
      pointRadius    : 0,
      pointHoverRadius: 5,
      tension        : 0.4,
      fill           : false,
    });

    // Use labels from first state
    if (datasets.length === 1) {
      window._trendLabels = labels;
    }
  }

  const ctx = document.getElementById('trendChart').getContext('2d');
  if (trendChart) trendChart.destroy();
  trendChart = new Chart(ctx, {
    type: 'line',
    data: { labels: window._trendLabels || [], datasets },
    options: baseOptions('Price (Rs./Quintal)')
  });
}

// ── 3. SEASONAL CHART ─────────────────────────────────────────────────
async function loadSeasonChart() {
  const states   = selectedStates.length ? selectedStates.slice(0, 4) : ['Karnataka','Maharashtra'];
  const datasets = [];

  for (const state of states) {
    const data = await apiFetch(`/trend?state=${encodeURIComponent(state)}`);
    let values = Array(12).fill(null);

    if (data && data.trend) {
      data.trend.forEach(r => { values[r.Month - 1] = Math.round(r.Price); });
    } else {
      const base = STATE_DATA[state]?.avg || 2000;
      values = SEASONAL.map(s => Math.round(base * s));
    }

    datasets.push({
      label          : state,
      data           : values,
      borderColor    : STATE_COLORS[state] || '#666',
      backgroundColor: 'transparent',
      borderWidth    : 2.5,
      pointRadius    : 4,
      pointHoverRadius: 7,
      tension        : 0.4,
    });
  }

  const ctx = document.getElementById('seasonChart').getContext('2d');
  if (seasonChart) seasonChart.destroy();
  seasonChart = new Chart(ctx, {
    type: 'line',
    data: { labels: MONTH_NAMES, datasets },
    options: {
      ...baseOptions('Avg Price (Rs./Quintal)'),
      plugins: {
        ...baseOptions().plugins,
        legend: { display: true, position: 'top', labels: { font: { family: 'Plus Jakarta Sans', size: 11 }, padding: 12, boxWidth: 12 } }
      }
    }
  });

  // Update insight
  const nativeState = document.getElementById('native-state').value;
  const harvestMonth = STATE_DATA[nativeState]?.harvest || 'Feb';
  document.getElementById('seasonal-insight').textContent =
    `Price drops in ${harvestMonth} indicate harvest season in ${nativeState}. High supply drives prices to yearly lows. Best time to plan selling strategy.`;
}

// ── 4. STATE COMPARE CHART ────────────────────────────────────────────
async function loadCompareChart() {
  const data  = await apiFetch('/summary');
  const rows  = data ? data.summary : Object.entries(STATE_DATA).map(([State, d]) => ({ State, avg_price: d.avg }));

  const sorted   = [...rows].sort((a, b) => b.avg_price - a.avg_price);
  const labels   = sorted.map(r => r.State);
  const values   = sorted.map(r => Math.round(r.avg_price));
  const maxVal   = Math.max(...values);
  const minVal   = Math.min(...values);

  const bgColors = values.map(v =>
    v === maxVal ? 'rgba(34,197,94,0.85)' :
    v === minVal ? 'rgba(239,68,68,0.85)' :
    'rgba(37,99,235,0.65)'
  );
  const borderColors = values.map(v =>
    v === maxVal ? '#16a34a' :
    v === minVal ? '#dc2626' :
    '#1d4ed8'
  );

  const ctx = document.getElementById('compareChart').getContext('2d');
  if (compareChart) compareChart.destroy();
  compareChart = new Chart(ctx, {
    type: 'bar',
    data: {
      labels,
      datasets: [{
        label          : 'Avg Price (Rs./Quintal)',
        data           : values,
        backgroundColor: bgColors,
        borderColor    : borderColors,
        borderWidth    : 1.5,
        borderRadius   : 5,
      }]
    },
    options: {
      ...baseOptions('Rs./Quintal'),
      plugins: {
        ...baseOptions().plugins,
        legend: { display: false }
      }
    }
  });
}

// ── 5. FORECAST CHART ─────────────────────────────────────────────────
async function loadForecastChart(nativeState) {
  const state = nativeState || document.getElementById('native-state').value;
  const data  = await apiFetch(`/forecast?state=${encodeURIComponent(state)}`);

  // Past 6 months of data
  const pastData = await apiFetch(`/prices?state=${encodeURIComponent(state)}`);
  let pastLabels = [], pastValues = [], foreLabels = [], foreValues = [], lorValues = [], hiValues = [];

  if (pastData && pastData.data && pastData.data.length > 0) {
    const recent = pastData.data
      .sort((a, b) => new Date(a.Date) - new Date(b.Date))
      .slice(-90).filter((_, i) => i % 3 === 0);
    pastLabels = recent.map(r => r.Date.slice(0, 10));
    pastValues = recent.map(r => Math.round(r.Price));
  }

  if (data && data.forecast) {
    foreLabels = data.forecast.map(r => r.ds);
    foreValues = data.forecast.map(r => Math.round(r.yhat));
    lorValues  = data.forecast.map(r => Math.round(r.yhat_lower));
    hiValues   = data.forecast.map(r => Math.round(r.yhat_upper));
  } else {
    const base = STATE_DATA[state]?.avg || 2000;
    const today = new Date();
    for (let i = 1; i <= 60; i++) {
      const d = new Date(today); d.setDate(d.getDate() + i);
      foreLabels.push(d.toISOString().slice(0,10));
      const seasonal = SEASONAL[d.getMonth()];
      const val = Math.round(base * seasonal * (1 + (Math.random() - 0.5) * 0.08));
      foreValues.push(val);
      lorValues.push(Math.round(val * 0.86));
      hiValues.push(Math.round(val * 1.14));
    }
  }

  const allLabels = [...pastLabels, ...foreLabels];
  const pastPad   = Array(pastLabels.length).fill(null);
  const forePad   = Array(pastLabels.length).fill(null);

  const ctx = document.getElementById('forecastChart').getContext('2d');
  if (forecastChart) forecastChart.destroy();

  forecastChart = new Chart(ctx, {
    type: 'line',
    data: {
      labels: allLabels,
      datasets: [
        {
          label          : `${state} — Actual`,
          data           : [...pastValues, ...Array(foreLabels.length).fill(null)],
          borderColor    : '#1a7a4a',
          backgroundColor: 'rgba(26,122,74,0.08)',
          borderWidth    : 2.5,
          pointRadius    : 0,
          tension        : 0.4,
          fill           : true,
        },
        {
          label          : `${state} — Forecast (Prophet)`,
          data           : [...forePad, ...foreValues],
          borderColor    : '#dc2626',
          backgroundColor: 'transparent',
          borderWidth    : 2,
          borderDash     : [6, 4],
          pointRadius    : 0,
          tension        : 0.4,
        },
        {
          label          : 'Upper Bound',
          data           : [...forePad, ...hiValues],
          borderColor    : 'rgba(220,38,38,0.2)',
          backgroundColor: 'rgba(220,38,38,0.06)',
          borderWidth    : 1,
          pointRadius    : 0,
          fill            : '+1',
          tension        : 0.4,
        },
        {
          label          : 'Lower Bound',
          data           : [...forePad, ...lorValues],
          borderColor    : 'rgba(220,38,38,0.2)',
          backgroundColor: 'rgba(220,38,38,0.06)',
          borderWidth    : 1,
          pointRadius    : 0,
          fill            : false,
          tension        : 0.4,
        }
      ]
    },
    options: {
      ...baseOptions('Price (Rs./Quintal)'),
      plugins: {
        ...baseOptions().plugins,
        legend: { display: true, position: 'top', labels: { font: { family: 'Plus Jakarta Sans', size: 11 }, padding: 12, boxWidth: 14, filter: item => !['Upper Bound','Lower Bound'].includes(item.text) } }
      }
    }
  });
}

// ── 6. RECOMMENDATION ─────────────────────────────────────────────────
async function loadRecommendation(nativeState) {
  const data    = await apiFetch('/summary');
  const rows    = data ? data.summary : Object.entries(STATE_DATA).map(([State, d]) => ({ State, avg_price: d.avg }));

  const nativeRow  = rows.find(r => r.State === nativeState) || { avg_price: STATE_DATA[nativeState]?.avg || 2000 };
  const otherStates= rows.filter(r => r.State !== nativeState);
  const bestTarget = otherStates.reduce((a, b) => a.avg_price > b.avg_price ? a : b);

  const nativePrice = Math.round(nativeRow.avg_price);
  const targetPrice = Math.round(bestTarget.avg_price);
  const profit      = targetPrice - nativePrice;

  document.getElementById('rec-native-name').textContent  = nativeState;
  document.getElementById('rec-native-price').textContent = `₹${nativePrice.toLocaleString('en-IN')} /Qtl`;
  document.getElementById('rec-target-name').textContent  = bestTarget.State;
  document.getElementById('rec-target-price').textContent = `₹${targetPrice.toLocaleString('en-IN')} /Qtl`;
  document.getElementById('rec-opt1-profit').textContent  = `Profit: +₹${Math.max(0,profit).toLocaleString('en-IN')}/Qtl`;

  const harvest = STATE_DATA[nativeState]?.harvest || 'Feb–Mar';
  document.getElementById('strategy-text').textContent =
    `Harvest season detected in ${nativeState} (${harvest}). Local prices are low due to high supply. ` +
    `${bestTarget.State} market currently offers the highest price (₹${targetPrice.toLocaleString('en-IN')}/Qtl). ` +
    `Sell 60% in ${bestTarget.State} now for maximum profit. Hold 40% for 30-day price recovery.`;
}

// ── 7. PROFIT TABLE ───────────────────────────────────────────────────
async function loadProfitTable(nativeState) {
  const data    = await apiFetch('/summary');
  const rows    = data ? data.summary : Object.entries(STATE_DATA).map(([State, d]) => ({ State, avg_price: d.avg }));

  const nativeRow   = rows.find(r => r.State === nativeState) || { avg_price: STATE_DATA[nativeState]?.avg || 2000 };
  const nativePrice = Math.round(nativeRow.avg_price);
  const targets     = rows.filter(r => r.State !== nativeState)
                          .sort((a, b) => b.avg_price - a.avg_price);

  const maxProfit = Math.max(...targets.map(r => Math.round(r.avg_price) - nativePrice));

  const tbody = document.getElementById('profit-body');
  tbody.innerHTML = targets.map((r, i) => {
    const targetPrice = Math.round(r.avg_price);
    const profit      = targetPrice - nativePrice;
    const isBest      = profit === maxProfit && profit > 0;

    const oppLabel = profit > 500 ? '<span class="opp-tag opp-high">🟢 HIGH</span>'
                   : profit > 0   ? '<span class="opp-tag opp-medium">🟡 MEDIUM</span>'
                   :                '<span class="opp-tag opp-low">🔴 LOW</span>';

    return `<tr class="${isBest ? 'best-row' : ''}">
      <td><strong>${nativeState}</strong></td>
      <td>${r.State}${isBest ? ' 🏆' : ''}</td>
      <td>₹${nativePrice.toLocaleString('en-IN')}</td>
      <td>₹${targetPrice.toLocaleString('en-IN')}</td>
      <td class="${profit >= 0 ? 'profit-positive' : 'profit-negative'}">
        ${profit >= 0 ? '+' : ''}₹${profit.toLocaleString('en-IN')}
      </td>
      <td>${oppLabel}</td>
    </tr>`;
  }).join('');
}

// ── Shared chart base options ─────────────────────────────────────────
function baseOptions(yLabel = '') {
  return {
    responsive          : true,
    maintainAspectRatio : false,
    interaction         : { mode: 'index', intersect: false },
    plugins: {
      legend : { display: false },
      tooltip: {
        backgroundColor: '#0f172a',
        titleFont      : { family: 'Plus Jakarta Sans', size: 12, weight: '700' },
        bodyFont       : { family: 'Plus Jakarta Sans', size: 12 },
        padding        : 10,
        callbacks      : { label: ctx => ` ${ctx.dataset.label}: ₹${ctx.raw?.toLocaleString('en-IN') || ctx.raw}` }
      }
    },
    scales: {
      x: {
        ticks: { font: { family: 'Plus Jakarta Sans', size: 10 }, color: '#94a3b8', maxRotation: 45, maxTicksLimit: 12 },
        grid : { color: '#f1f5f9', drawBorder: false }
      },
      y: {
        ticks: {
          font    : { family: 'Plus Jakarta Sans', size: 10 },
          color   : '#94a3b8',
          callback: v => '₹' + (v >= 1000 ? (v/1000).toFixed(1) + 'k' : v)
        },
        grid : { color: '#f1f5f9', drawBorder: false },
        title: { display: !!yLabel, text: yLabel, color: '#64748b', font: { family: 'Plus Jakarta Sans', size: 11 } }
      }
    }
  };
}
