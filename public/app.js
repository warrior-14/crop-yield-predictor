/* AgriYield AI — Vanilla JS Frontend */
(() => {
  'use strict';

  const state = {
    meta: null,
    currency: 'INR',
    sweepKey: 'rainfall_mm',
    lastDetail: null,
    scenarioA: null,
    batchResults: [],
    form: {
      crop: 'Rice',
      region: 'Indo-Gangetic Plain',
      soil_type: 'Alluvial',
      season: 'Kharif',
      area_ha: 2.5,
      rainfall_mm: 1150,
      temperature_c: 26.5,
      humidity_pct: 74,
      soil_ph: 6.2,
      nitrogen_kg_ha: 110,
      phosphorus_kg_ha: 50,
      potassium_kg_ha: 45,
      irrigation_pct: 70,
      model_id: 'ensemble',
    },
  };

  let predictTimer = null;
  let whatIfTimer = null;

  const $ = (id) => document.getElementById(id);

  function fmtCurrency(inr, usd) {
    if (state.currency === 'USD') {
      return '$' + Math.round(usd).toLocaleString('en-US');
    }
    if (inr >= 10000000) return '₹' + (inr / 10000000).toFixed(2) + ' Cr';
    if (inr >= 100000) return '₹' + (inr / 100000).toFixed(2) + ' L';
    return '₹' + Math.round(inr).toLocaleString('en-IN');
  }

  function scoreColor(score) {
    if (score >= 78) return 'var(--good)';
    if (score >= 52) return 'var(--accent)';
    return 'var(--danger)';
  }

  async function init() {
    try {
      const res = await fetch('/api/metadata');
      state.meta = await res.json();
    } catch (err) {
      console.error('Failed to load metadata:', err);
      return;
    }

    const ens = state.meta.metrics.models.find((m) => m.id === 'ensemble');
    if (ens) {
      $('header-r2').textContent = ens.r2_tonnes.toFixed(3);
      $('hero-r2-tonnes').textContent = `R² ${ens.r2_tonnes.toFixed(3)}`;
    }
    $('hero-rows').textContent = state.meta.metrics.dataset.total_rows.toLocaleString();
    $('cv-pill').textContent = `5-Fold CV R²: ${state.meta.metrics.cv_5fold_r2_mean.toFixed(3)} ± ${state.meta.metrics.cv_5fold_r2_std.toFixed(3)}`;

    populateSelect($('input-region'), state.meta.regions, state.form.region);
    populateSelect($('input-soil'), state.meta.soil_types, state.form.soil_type);
    populateSelect($('input-season'), state.meta.seasons, state.form.season);
    renderCropChips();
    syncFormInputs();
    updateOptimaHints();
    renderInsights();
    bindEvents();

    state.scenarioA = { ...state.form };
    syncWhatIfControlsFromA();
    await runPrediction();
    await updateWhatIf();
  }

  function populateSelect(el, items, selected) {
    el.innerHTML = '';
    items.forEach((item) => {
      const opt = document.createElement('option');
      opt.value = item;
      opt.textContent = item;
      if (item === selected) opt.selected = true;
      el.appendChild(opt);
    });
  }

  function renderCropChips() {
    const wrap = $('crop-chips');
    wrap.innerHTML = '';
    state.meta.crops.forEach((crop) => {
      const p = state.meta.crop_profiles[crop];
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = `crop-chip${state.form.crop === crop ? ' active' : ''}`;
      btn.dataset.crop = crop;
      btn.innerHTML = `<span class="crop-chip-name">${crop}</span><span class="crop-chip-meta">avg ${p.regional_avg_t_ha} t/ha</span>`;
      btn.addEventListener('click', () => {
        state.form.crop = crop;
        // Nudge defaults toward reasonable crop profile while keeping user exploration smooth
        applyOptimalPreset(false);
        renderCropChips();
        updateOptimaHints();
        schedulePrediction();
      });
      wrap.appendChild(btn);
    });
  }

  function applyOptimalPreset(withToast = true) {
    const p = state.meta.crop_profiles[state.form.crop];
    const bestSoil = Object.entries(p.preferred_soils).sort((a, b) => b[1] - a[1])[0][0];
    const bestSeason = Object.entries(p.preferred_seasons).sort((a, b) => b[1] - a[1])[0][0];
    state.form.soil_type = bestSoil;
    state.form.season = bestSeason;
    state.form.rainfall_mm = Math.round(p.rain_opt / 10) * 10;
    state.form.temperature_c = Math.round(p.temp_opt * 2) / 2;
    state.form.humidity_pct = Math.round(p.hum_opt);
    state.form.soil_ph = Number(p.ph_opt.toFixed(1));
    state.form.nitrogen_kg_ha = Math.round(p.n_opt / 5) * 5;
    state.form.phosphorus_kg_ha = Math.round(p.p_opt / 2) * 2;
    state.form.potassium_kg_ha = Math.round(p.k_opt / 5) * 5;
    state.form.irrigation_pct = 90;
    syncFormInputs();
    if (withToast) schedulePrediction();
  }

  function applyDroughtPreset() {
    const p = state.meta.crop_profiles[state.form.crop];
    state.form.rainfall_mm = Math.max(180, Math.round((p.rain_opt * 0.42) / 10) * 10);
    state.form.temperature_c = Math.min(41, Math.round((p.temp_opt + 6.5) * 2) / 2);
    state.form.humidity_pct = Math.max(24, Math.round(p.hum_opt - 24));
    state.form.irrigation_pct = 20;
    syncFormInputs();
    schedulePrediction();
  }

  function updateOptimaHints() {
    const p = state.meta.crop_profiles[state.form.crop];
    $('opt-climate-hint').textContent = `Optimal: ${Math.round(p.rain_opt)} mm · ${p.temp_opt}°C · pH ${p.ph_opt}`;
    $('opt-npk-hint').textContent = `Target N ${Math.round(p.n_opt)} · P ${Math.round(p.p_opt)} · K ${Math.round(p.k_opt)}`;
  }

  function syncFormInputs() {
    $('model-select').value = state.form.model_id;
    $('input-region').value = state.form.region;
    $('input-soil').value = state.form.soil_type;
    $('input-season').value = state.form.season;
    $('input-area').value = state.form.area_ha;
    $('input-irrigation').value = state.form.irrigation_pct;

    $('slide-rainfall').value = state.form.rainfall_mm;
    $('slide-temp').value = state.form.temperature_c;
    $('slide-humidity').value = state.form.humidity_pct;
    $('slide-ph').value = state.form.soil_ph;
    $('slide-n').value = state.form.nitrogen_kg_ha;
    $('slide-p').value = state.form.phosphorus_kg_ha;
    $('slide-k').value = state.form.potassium_kg_ha;
    $('slide-irr').value = state.form.irrigation_pct;

    $('val-rainfall').textContent = `${state.form.rainfall_mm} mm`;
    $('val-temp').textContent = `${Number(state.form.temperature_c).toFixed(1)} °C`;
    $('val-humidity').textContent = `${state.form.humidity_pct}%`;
    $('val-ph').textContent = Number(state.form.soil_ph).toFixed(1);
    $('val-n').textContent = `${state.form.nitrogen_kg_ha} kg/ha`;
    $('val-p').textContent = `${state.form.phosphorus_kg_ha} kg/ha`;
    $('val-k').textContent = `${state.form.potassium_kg_ha} kg/ha`;
    $('val-irr').textContent = `${state.form.irrigation_pct}%`;
  }

  function bindEvents() {
    // Tabs
    document.querySelectorAll('.nav-tab').forEach((tab) => {
      tab.addEventListener('click', () => {
        document.querySelectorAll('.nav-tab').forEach((t) => t.classList.remove('active'));
        document.querySelectorAll('.view').forEach((v) => v.classList.remove('active'));
        tab.classList.add('active');
        $(`view-${tab.dataset.tab}`).classList.add('active');
      });
    });

    // Model + selects
    $('model-select').addEventListener('change', (e) => {
      state.form.model_id = e.target.value;
      schedulePrediction();
    });
    $('input-region').addEventListener('change', (e) => {
      state.form.region = e.target.value;
      schedulePrediction();
    });
    $('input-soil').addEventListener('change', (e) => {
      state.form.soil_type = e.target.value;
      schedulePrediction();
    });
    $('input-season').addEventListener('change', (e) => {
      state.form.season = e.target.value;
      schedulePrediction();
    });
    $('input-area').addEventListener('input', (e) => {
      state.form.area_ha = Math.max(0.1, Number(e.target.value) || 0.1);
      schedulePrediction();
    });
    $('input-irrigation').addEventListener('input', (e) => {
      const val = Math.min(100, Math.max(0, Number(e.target.value) || 0));
      state.form.irrigation_pct = val;
      $('slide-irr').value = val;
      $('val-irr').textContent = `${val}%`;
      schedulePrediction();
    });

    // Sliders
    const sliderBindings = [
      ['slide-rainfall', 'rainfall_mm', 'val-rainfall', (v) => `${v} mm`],
      ['slide-temp', 'temperature_c', 'val-temp', (v) => `${Number(v).toFixed(1)} °C`],
      ['slide-humidity', 'humidity_pct', 'val-humidity', (v) => `${v}%`],
      ['slide-ph', 'soil_ph', 'val-ph', (v) => Number(v).toFixed(1)],
      ['slide-n', 'nitrogen_kg_ha', 'val-n', (v) => `${v} kg/ha`],
      ['slide-p', 'phosphorus_kg_ha', 'val-p', (v) => `${v} kg/ha`],
      ['slide-k', 'potassium_kg_ha', 'val-k', (v) => `${v} kg/ha`],
      ['slide-irr', 'irrigation_pct', 'val-irr', (v) => `${v}%`],
    ];
    sliderBindings.forEach(([id, key, labelId, fmt]) => {
      $(id).addEventListener('input', (e) => {
        const val = Number(e.target.value);
        state.form[key] = val;
        $(labelId).textContent = fmt(val);
        if (key === 'irrigation_pct') $('input-irrigation').value = val;
        schedulePrediction();
      });
    });

    // Presets
    $('btn-apy-predict').addEventListener('click', runAPYPrediction);
    $('btn-optimal-preset').addEventListener('click', () => applyOptimalPreset(true));
    $('btn-drought-preset').addEventListener('click', applyDroughtPreset);
    $('btn-save-baseline').addEventListener('click', () => {
      state.scenarioA = { ...state.form };
      syncWhatIfControlsFromA();
      updateWhatIf();
      document.querySelector('[data-tab="whatif"]').click();
    });
    $('btn-currency').addEventListener('click', () => {
      state.currency = state.currency === 'INR' ? 'USD' : 'INR';
      $('btn-currency').textContent = state.currency;
      if (state.lastDetail) renderPrediction(state.lastDetail);
      updateWhatIf();
    });

    // Sensitivity curve switcher
    document.querySelectorAll('.seg-btn[data-sweep]').forEach((btn) => {
      btn.addEventListener('click', () => {
        document.querySelectorAll('.seg-btn[data-sweep]').forEach((b) => b.classList.remove('active'));
        btn.classList.add('active');
        state.sweepKey = btn.dataset.sweep;
        if (state.lastDetail) renderSensitivityChart(state.lastDetail);
      });
    });

    // What-If controls
    $('btn-sync-scenarios').addEventListener('click', () => {
      state.scenarioA = { ...state.form };
      syncWhatIfControlsFromA();
      updateWhatIf();
    });
    $('btn-whatif-reset').addEventListener('click', () => {
      const p = state.meta.crop_profiles[state.scenarioA.crop];
      $('wi-rain').value = 0;
      $('wi-temp').value = 0;
      $('wi-n').value = Math.round(p.n_opt / 5) * 5;
      $('wi-irr').value = 90;
      $('wi-ph').value = Number(p.ph_opt.toFixed(1));
      $('wi-k').value = Math.round(p.k_opt / 5) * 5;
      updateWhatIf();
    });
    ['wi-rain', 'wi-temp', 'wi-n', 'wi-irr', 'wi-ph', 'wi-k'].forEach((id) => {
      $(id).addEventListener('input', () => {
        clearTimeout(whatIfTimer);
        whatIfTimer = setTimeout(updateWhatIf, 90);
      });
    });

    // Batch CSV
    const dz = $('csv-dropzone');
    const fi = $('csv-file-input');
    dz.addEventListener('click', () => fi.click());
    dz.addEventListener('dragover', (e) => { e.preventDefault(); dz.classList.add('dragover'); });
    dz.addEventListener('dragleave', () => dz.classList.remove('dragover'));
    dz.addEventListener('drop', (e) => {
      e.preventDefault();
      dz.classList.remove('dragover');
      if (e.dataTransfer.files[0]) uploadCsv(e.dataTransfer.files[0]);
    });
    fi.addEventListener('change', (e) => {
      if (e.target.files[0]) uploadCsv(e.target.files[0]);
    });
    $('btn-export-batch').addEventListener('click', exportBatchCsv);
  }

  function schedulePrediction() {
    clearTimeout(predictTimer);
    predictTimer = setTimeout(runPrediction, 80);
  }

  async function runPrediction() {
    try {
      const res = await fetch('/api/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(state.form),
      });
      if (!res.ok) return;
      const data = await res.json();
      state.lastDetail = data;
      renderPrediction(data);
      renderSensitivityChart(data);
    } catch (err) {
      console.error('Prediction request failed:', err);
    }
  }

  function renderPrediction(data) {
    const pred = data.prediction;
    const pot = data.crop_profile.base_potential_t_ha;
    const modelNames = {
      ensemble: 'Per-Crop Ensemble',
      gbr: 'Global Gradient Boosting',
      rf: 'Global Random Forest',
      ridge: 'Ridge Linear Baseline',
    };

    $('result-crop-subtitle').textContent = `Predicted ${pred.crop} Yield · ${modelNames[data.model_used] || data.model_used}`;
    $('out-yield').textContent = pred.predicted_yield_t_ha.toFixed(2);
    $('out-ci').textContent = `${pred.ci80_low_t_ha.toFixed(2)} – ${pred.ci80_high_t_ha.toFixed(2)} t/ha`;

    const vsAvg = pred.vs_regional_avg_pct;
    const pill = $('out-vs-avg');
    pill.textContent = `${vsAvg >= 0 ? '+' : ''}${vsAvg.toFixed(1)}% vs avg`;
    pill.className = `delta-pill ${vsAvg >= 0 ? 'up' : 'down'}`;

    const scaleMax = pot * 1.15;
    const leftPct = Math.max(0, Math.min(100, (pred.ci80_low_t_ha / scaleMax) * 100));
    const rightPct = Math.max(0, Math.min(100, (pred.ci80_high_t_ha / scaleMax) * 100));
    const pointPct = Math.max(0, Math.min(100, (pred.predicted_yield_t_ha / scaleMax) * 100));
    const avgPct = Math.max(0, Math.min(100, (pred.regional_avg_t_ha / scaleMax) * 100));
    $('ci-range').style.left = `${leftPct}%`;
    $('ci-range').style.width = `${Math.max(2, rightPct - leftPct)}%`;
    $('ci-marker').style.left = `${pointPct}%`;
    $('ci-avg-marker').style.left = `${avgPct}%`;

    $('out-total-harvest').textContent = `${pred.total_harvest_tonnes.toFixed(1)} t`;
    $('out-potential-pct').textContent = `${pred.yield_potential_pct.toFixed(0)}%`;
    $('out-revenue').textContent = fmtCurrency(pred.est_revenue_inr, pred.est_revenue_usd);

    // Factors
    $('factor-list').innerHTML = data.factor_scores
      .map(
        (f) => `
      <div>
        <div class="factor-item-head">
          <span class="factor-name">${f.label}</span>
          <span class="factor-detail">${f.detail} · ${f.score}%</span>
        </div>
        <div class="bar-track">
          <div class="bar-fill" style="width:${f.score}%;background:${scoreColor(f.score)};"></div>
        </div>
      </div>`
      )
      .join('');

    // Recommendations
    const recList = $('rec-list');
    if (!data.recommendations.length) {
      recList.innerHTML = `<div style="padding:0.75rem 0;color:var(--good);font-weight:500;font-size:0.9rem;">All controllable inputs are well-aligned with the crop's optimal range.</div>`;
    } else {
      recList.innerHTML = '';
      data.recommendations.forEach((rec) => {
        const div = document.createElement('div');
        div.className = 'rec-item';
        div.innerHTML = `
          <div>
            <div class="rec-factor">${rec.factor}</div>
            <div class="rec-action">${rec.action}</div>
          </div>
          <div class="rec-right">
            <span class="rec-gain">+${rec.gain_t_ha.toFixed(2)} t/ha</span>
            <button type="button" class="btn btn-sm">Apply</button>
          </div>
        `;
        div.querySelector('button').addEventListener('click', () => {
          Object.assign(state.form, rec.target_patch);
          syncFormInputs();
          schedulePrediction();
        });
        recList.appendChild(div);
      });
    }
  }

  function renderSensitivityChart(data) {
    const key = state.sweepKey;
    const pts = data.sensitivity_curves[key] || [];
    if (!pts.length) return;

    const w = 780;
    const h = 230;
    const pad = { top: 20, right: 28, bottom: 38, left: 56 };
    const cw = w - pad.left - pad.right;
    const ch = h - pad.top - pad.bottom;

    const xs = pts.map((p) => p.x);
    const ys = pts.map((p) => p.y);
    const minX = Math.min(...xs);
    const maxX = Math.max(...xs);
    const minY = Math.max(0, Math.min(...ys) * 0.88);
    const maxY = Math.max(...ys, data.prediction.regional_avg_t_ha) * 1.08;

    const sx = (x) => pad.left + ((x - minX) / (maxX - minX || 1)) * cw;
    const sy = (y) => pad.top + ch - ((y - minY) / (maxY - minY || 1)) * ch;

    const pathD = pts.map((p, i) => `${i === 0 ? 'M' : 'L'}${sx(p.x).toFixed(1)},${sy(p.y).toFixed(1)}`).join(' ');
    const areaD = `${pathD} L${sx(maxX).toFixed(1)},${(pad.top + ch).toFixed(1)} L${sx(minX).toFixed(1)},${(pad.top + ch).toFixed(1)} Z`;

    const currX = Math.max(minX, Math.min(maxX, state.form[key]));
    const currY = data.prediction.predicted_yield_t_ha;
    const avgY = data.prediction.regional_avg_t_ha;
    const units = { rainfall_mm: 'mm', temperature_c: '°C', nitrogen_kg_ha: 'kg/ha' }[key];

    const yTicks = [0, 0.25, 0.5, 0.75, 1].map((t) => minY + (maxY - minY) * t);
    const xTicks = [0, 0.25, 0.5, 0.75, 1].map((t) => minX + (maxX - minX) * t);

    $('sensitivity-chart-wrap').innerHTML = `
      <svg viewBox="0 0 ${w} ${h}" class="svg-chart" role="img" aria-label="Yield sensitivity curve for ${key}">
        <defs>
          <linearGradient id="curveFill" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stop-color="hsl(148, 45%, 23%)" stop-opacity="0.18"/>
            <stop offset="100%" stop-color="hsl(148, 45%, 23%)" stop-opacity="0.01"/>
          </linearGradient>
        </defs>
        ${yTicks.map((v) => `
          <line x1="${pad.left}" x2="${w - pad.right}" y1="${sy(v).toFixed(1)}" y2="${sy(v).toFixed(1)}" stroke="#e6e3d8" stroke-width="1"/>
          <text x="${pad.left - 8}" y="${(sy(v) + 4).toFixed(1)}" text-anchor="end" fill="#556158" font-size="11" font-family="JetBrains Mono, monospace">${v.toFixed(1)}</text>
        `).join('')}
        ${xTicks.map((v) => `
          <text x="${sx(v).toFixed(1)}" y="${h - 12}" text-anchor="middle" fill="#556158" font-size="11" font-family="JetBrains Mono, monospace">${Math.round(v)}${units === '°C' ? '°' : ''}</text>
        `).join('')}
        <line x1="${pad.left}" x2="${w - pad.right}" y1="${sy(avgY).toFixed(1)}" y2="${sy(avgY).toFixed(1)}" stroke="#b87a24" stroke-dasharray="5 5" stroke-width="1.5"/>
        <text x="${w - pad.right - 4}" y="${(sy(avgY) - 6).toFixed(1)}" text-anchor="end" fill="#9a6318" font-size="11" font-family="DM Sans, sans-serif">Regional avg (${avgY} t/ha)</text>
        <path d="${areaD}" fill="url(#curveFill)"/>
        <path d="${pathD}" fill="none" stroke="hsl(148, 45%, 23%)" stroke-width="2.6" stroke-linejoin="round"/>
        <line x1="${sx(currX).toFixed(1)}" x2="${sx(currX).toFixed(1)}" y1="${pad.top}" y2="${pad.top + ch}" stroke="hsl(148, 45%, 23%)" stroke-dasharray="3 3" stroke-width="1.2" opacity="0.65"/>
        <circle cx="${sx(currX).toFixed(1)}" cy="${sy(currY).toFixed(1)}" r="6" fill="hsl(148, 45%, 23%)" stroke="#fff" stroke-width="2.5"/>
        <text x="${(sx(currX) + (currX > (minX + maxX) * 0.72 ? -10 : 10)).toFixed(1)}" y="${Math.max(pad.top + 14, sy(currY) - 10).toFixed(1)}" text-anchor="${currX > (minX + maxX) * 0.72 ? 'end' : 'start'}" fill="#1b241e" font-size="12" font-weight="600" font-family="JetBrains Mono, monospace">${currX} ${units} → ${currY.toFixed(2)} t/ha</text>
      </svg>`;
  }

  function syncWhatIfControlsFromA() {
    const a = state.scenarioA;
    $('wi-rain').value = 0;
    $('wi-temp').value = 0;
    $('wi-n').value = a.nitrogen_kg_ha;
    $('wi-irr').value = a.irrigation_pct;
    $('wi-ph').value = a.soil_ph;
    $('wi-k').value = a.potassium_kg_ha;
  }

  async function updateWhatIf() {
    if (!state.scenarioA) return;
    const a = state.scenarioA;
    const dRain = Number($('wi-rain').value);
    const dTemp = Number($('wi-temp').value);
    const nVal = Number($('wi-n').value);
    const irrVal = Number($('wi-irr').value);
    const phVal = Number($('wi-ph').value);
    const kVal = Number($('wi-k').value);

    $('wi-val-rain').textContent = `${dRain >= 0 ? '+' : ''}${dRain} mm`;
    $('wi-val-temp').textContent = `${dTemp >= 0 ? '+' : ''}${dTemp.toFixed(1)} °C`;
    $('wi-val-n').textContent = `${nVal} kg/ha`;
    $('wi-val-irr').textContent = `${irrVal}%`;
    $('wi-val-ph').textContent = phVal.toFixed(1);
    $('wi-val-k').textContent = `${kVal} kg/ha`;

    const b = {
      ...a,
      rainfall_mm: Math.max(80, Math.min(2400, a.rainfall_mm + dRain)),
      temperature_c: Math.max(7, Math.min(43, a.temperature_c + dTemp)),
      nitrogen_kg_ha: nVal,
      irrigation_pct: irrVal,
      soil_ph: phVal,
      potassium_kg_ha: kVal,
    };

    try {
      const res = await fetch('/api/batch-predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ records: [a, b], model_id: a.model_id }),
      });
      const data = await res.json();
      const [ra, rb] = data.results;
      const diffT = rb.predicted_yield_t_ha - ra.predicted_yield_t_ha;
      const diffPct = (diffT / Math.max(0.1, ra.predicted_yield_t_ha)) * 100;
      const diffInr = rb.est_revenue_inr - ra.est_revenue_inr;
      const diffUsd = rb.est_revenue_usd - ra.est_revenue_usd;

      $('sc-a-yield').textContent = `${ra.predicted_yield_t_ha.toFixed(2)} t/ha`;
      $('sc-a-meta').textContent = `${ra.crop} · ${ra.total_harvest_tonnes.toFixed(1)} t total`;
      $('sc-b-yield').textContent = `${rb.predicted_yield_t_ha.toFixed(2)} t/ha`;
      $('sc-b-meta').textContent = `${rb.crop} · ${rb.total_harvest_tonnes.toFixed(1)} t total`;

      $('sc-delta-yield').textContent = `${diffT >= 0 ? '+' : ''}${diffT.toFixed(2)} t/ha`;
      $('sc-delta-yield').style.color = diffT >= 0 ? 'var(--good)' : 'var(--danger)';
      $('sc-delta-rev').textContent = `${diffPct >= 0 ? '+' : ''}${diffPct.toFixed(1)}% · ${diffInr >= 0 ? '+' : '-'}${fmtCurrency(Math.abs(diffInr), Math.abs(diffUsd))}`;

      $('scenario-a-summary').innerHTML = `
        <table>
          <tbody>
            <tr><td><strong>Crop / Season</strong></td><td>${a.crop} · ${a.season}</td></tr>
            <tr><td><strong>Region / Soil</strong></td><td>${a.region} · ${a.soil_type}</td></tr>
            <tr><td><strong>Area</strong></td><td class="mono">${a.area_ha} ha</td></tr>
            <tr><td><strong>Rainfall / Temp</strong></td><td class="mono">${a.rainfall_mm} mm · ${a.temperature_c}°C</td></tr>
            <tr><td><strong>Humidity / pH</strong></td><td class="mono">${a.humidity_pct}% · pH ${a.soil_ph}</td></tr>
            <tr><td><strong>NPK</strong></td><td class="mono">${a.nitrogen_kg_ha} / ${a.phosphorus_kg_ha} / ${a.potassium_kg_ha} kg/ha</td></tr>
            <tr><td><strong>Irrigation</strong></td><td class="mono">${a.irrigation_pct}%</td></tr>
          </tbody>
        </table>`;
    } catch (err) {
      console.error('What-If update failed:', err);
    }
  }

  async function uploadCsv(file) {
    $('batch-error').style.display = 'none';
    const fd = new FormData();
    fd.append('file', file);
    try {
      const res = await fetch('/api/batch-csv', { method: 'POST', body: fd });
      const data = await res.json();
      if (!res.ok) {
        $('batch-error').textContent = data.detail || 'Could not process CSV file.';
        $('batch-error').style.display = 'block';
        return;
      }
      state.batchResults = data.results;
      $('batch-results-area').style.display = 'block';
      $('btn-export-batch').disabled = false;
      const totalHarvest = data.results.reduce((s, r) => s + r.total_harvest_tonnes, 0);
      $('batch-summary-heading').textContent = `${data.count} Field Plots Forecasted`;
      $('batch-total-harvest').textContent = `Total harvest: ${totalHarvest.toFixed(1)} tonnes`;
      $('batch-table-wrap').innerHTML = `
        <table>
          <thead>
            <tr>
              <th>Crop</th><th>Region</th><th>Soil</th><th>Season</th>
              <th>Area (ha)</th><th>Pred. Yield (t/ha)</th><th>80% Range</th><th>Total (t)</th><th>vs Avg</th>
            </tr>
          </thead>
          <tbody>
            ${data.results.map((r) => `
              <tr>
                <td><strong>${r.crop}</strong></td>
                <td>${r.region}</td>
                <td>${r.soil_type}</td>
                <td>${r.season}</td>
                <td class="mono">${r.area_ha}</td>
                <td class="mono"><strong>${r.predicted_yield_t_ha.toFixed(2)}</strong></td>
                <td class="mono">${r.ci80_low_t_ha.toFixed(2)}–${r.ci80_high_t_ha.toFixed(2)}</td>
                <td class="mono">${r.total_harvest_tonnes.toFixed(1)}</td>
                <td class="mono" style="color:${r.vs_regional_avg_pct >= 0 ? 'var(--good)' : 'var(--danger)'};">${r.vs_regional_avg_pct >= 0 ? '+' : ''}${r.vs_regional_avg_pct.toFixed(1)}%</td>
              </tr>`).join('')}
          </tbody>
        </table>`;
    } catch (err) {
      $('batch-error').textContent = 'Upload failed: ' + err.message;
      $('batch-error').style.display = 'block';
    }
  }

  function exportBatchCsv() {
    if (!state.batchResults.length) return;
    const cols = ['crop', 'region', 'soil_type', 'season', 'area_ha', 'rainfall_mm', 'temperature_c', 'soil_ph', 'nitrogen_kg_ha', 'phosphorus_kg_ha', 'potassium_kg_ha', 'irrigation_pct', 'predicted_yield_t_ha', 'ci80_low_t_ha', 'ci80_high_t_ha', 'total_harvest_tonnes', 'vs_regional_avg_pct', 'est_revenue_inr', 'est_revenue_usd'];
    const lines = [cols.join(',')];
    state.batchResults.forEach((r) => lines.push(cols.map((c) => JSON.stringify(r[c] ?? '')).join(',')));
    const blob = new Blob([lines.join('\n')], { type: 'text/csv;charset=utf-8;' });
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = 'crop_yield_predictions.csv';
    a.click();
  }

  function renderInsights() {
    const m = state.meta.metrics;
    $('benchmark-table-wrap').innerHTML = `
      <table>
        <thead>
          <tr><th>Model Architecture</th><th>R² (Yield Ratio)</th><th>R² (t/ha)</th><th>RMSE (t/ha)</th><th>MAE (t/ha)</th><th>MAPE (%)</th></tr>
        </thead>
        <tbody>
          ${m.models.map((row) => `
            <tr class="${row.id === 'ensemble' ? 'highlight-row' : ''}">
              <td>${row.name}</td>
              <td class="mono">${row.r2_ratio.toFixed(4)}</td>
              <td class="mono">${row.r2_tonnes.toFixed(4)}</td>
              <td class="mono">${row.rmse_t_ha.toFixed(3)}</td>
              <td class="mono">${row.mae_t_ha.toFixed(3)}</td>
              <td class="mono">${row.mape_pct.toFixed(2)}%</td>
            </tr>`).join('')}
        </tbody>
      </table>`;

    const maxImp = Math.max(...m.feature_importance.map((f) => f.importance));
    $('importance-list').innerHTML = m.feature_importance
      .slice(0, 9)
      .map((f) => `
        <div>
          <div class="factor-item-head">
            <span class="factor-name">${f.feature}</span>
            <span class="factor-detail">${f.importance.toFixed(1)}%</span>
          </div>
          <div class="bar-track">
            <div class="bar-fill" style="width:${(f.importance / maxImp) * 100}%;background:var(--primary);"></div>
          </div>
        </div>`)
      .join('');

    // Scatter plot
    const pts = m.actual_vs_pred_sample.slice(0, 80);
    const w = 440, h = 290;
    const pad = { top: 18, right: 20, bottom: 38, left: 48 };
    const cw = w - pad.left - pad.right;
    const ch = h - pad.top - pad.bottom;
    const lo = 0.05, hi = 1.15;
    const sx = (v) => pad.left + ((v - lo) / (hi - lo)) * cw;
    const sy = (v) => pad.top + ch - ((v - lo) / (hi - lo)) * ch;
    const ticks = [0.2, 0.4, 0.6, 0.8, 1.0];

    $('scatter-chart-wrap').innerHTML = `
      <svg viewBox="0 0 ${w} ${h}" class="svg-chart" role="img" aria-label="Actual vs predicted yield ratio scatter plot">
        ${ticks.map((t) => `
          <line x1="${pad.left}" x2="${w - pad.right}" y1="${sy(t)}" y2="${sy(t)}" stroke="#e6e3d8"/>
          <line y1="${pad.top}" y2="${pad.top + ch}" x1="${sx(t)}" x2="${sx(t)}" stroke="#f0ede4"/>
          <text x="${pad.left - 8}" y="${sy(t) + 4}" text-anchor="end" fill="#556158" font-size="11" font-family="JetBrains Mono, monospace">${Math.round(t * 100)}%</text>
          <text x="${sx(t)}" y="${h - 14}" text-anchor="middle" fill="#556158" font-size="11" font-family="JetBrains Mono, monospace">${Math.round(t * 100)}%</text>
        `).join('')}
        <line x1="${sx(lo)}" y1="${sy(lo)}" x2="${sx(hi)}" y2="${sy(hi)}" stroke="#b87a24" stroke-dasharray="4 4" stroke-width="1.6"/>
        ${pts.map((p) => `<circle cx="${sx(Math.min(hi, Math.max(lo, p.actual_ratio))).toFixed(1)}" cy="${sy(Math.min(hi, Math.max(lo, p.pred_ratio))).toFixed(1)}" r="4" fill="hsl(148, 45%, 23%)" opacity="0.72"><title>${p.crop}: actual ${p.actual_t} t/ha vs pred ${p.pred_t} t/ha</title></circle>`).join('')}
        <text x="${pad.left + cw / 2}" y="${h - 1}" text-anchor="middle" fill="#556158" font-size="11">Actual Yield (% of potential)</text>
      </svg>`;

    $('per-crop-table-wrap').innerHTML = `
      <table>
        <thead>
          <tr><th>Crop</th><th>Test Plots</th><th>Test R² (ratio)</th><th>5-Fold CV R²</th><th>RMSE (t/ha)</th><th>MAE (t/ha)</th><th>MAPE (%)</th></tr>
        </thead>
        <tbody>
          ${m.per_crop_metrics.map((c) => `
            <tr>
              <td><strong>${c.crop}</strong></td>
              <td class="mono">${c.test_samples}</td>
              <td class="mono">${c.r2_ratio.toFixed(4)}</td>
              <td class="mono">${c.cv_r2.toFixed(4)}</td>
              <td class="mono">${c.rmse_t_ha.toFixed(3)}</td>
              <td class="mono">${c.mae_t_ha.toFixed(3)}</td>
              <td class="mono">${c.mape_pct.toFixed(2)}%</td>
            </tr>`).join('')}
        </tbody>
      </table>`;
  }
  async function runAPYPrediction() {
  const result = $('apy-result');
  result.textContent = 'Loading prediction...';

  const payload = {
    State: $('apy-state').value,
    District: $('apy-district').value,
    Crop_Year: Number($('apy-year').value),
    Season: $('apy-season').value,
    Crop: $('apy-crop').value,
    Area: Number($('apy-area').value),
  };

  try {
    const response = await fetch('/api/predict-apy', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });

    const data = await response.json();

    if (!response.ok) {
      throw new Error(data.detail || 'Prediction failed');
    }

    result.textContent =
      `Predicted yield: ${Number(data.predicted_yield).toFixed(3)} ` +
      `${data.unit} · Model: ${data.model}`;
  } catch (error) {
    result.textContent = `Error: ${error.message}`;
  }
}

  document.addEventListener('DOMContentLoaded', init);
})();
