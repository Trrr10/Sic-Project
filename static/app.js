// SomniQ Sleep Intelligence — Full-Stack SPA + Interactive SVG Charts

const state = {
  user: null,
  overview: null,
  models: null,
  meta: null,
  activeTaskKey: 'trouble_sleeping',
  cohortPage: 1,
  cohortTotalPages: 1,
};

const COLORS = ['#6366f1', '#22d3ee', '#10b981', '#f59e0b', '#f43f5e', '#a855f7'];
const DOMAIN_COLORS = {
  'Mental Health': '#a855f7',
  'Actigraphy': '#22d3ee',
  'Body Measures': '#f59e0b',
  'Cardiovascular': '#f43f5e',
  'Physical Activity': '#10b981',
  'Nutrition': '#eab308',
  'Demographics': '#6366f1',
};

const tooltip = document.getElementById('tooltip');
function showTooltip(evt, html) {
  tooltip.innerHTML = html;
  tooltip.style.display = 'block';
  tooltip.style.left = `${Math.min(evt.clientX + 14, window.innerWidth - 260)}px`;
  tooltip.style.top = `${Math.min(evt.clientY + 14, window.innerHeight - 120)}px`;
}
function hideTooltip() {
  tooltip.style.display = 'none';
}

function el(tag, attrs = {}, children = []) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === 'class') node.className = v;
    else if (k === 'html') node.innerHTML = v;
    else node.setAttribute(k, v);
  }
  for (const c of children) {
    if (typeof c === 'string') node.appendChild(document.createTextNode(c));
    else if (c) node.appendChild(c);
  }
  return node;
}

function svgEl(tag, attrs = {}) {
  const node = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  return node;
}

// ---------- AUTHENTICATION & HISTORY ----------

function openAuthModal(mode = 'login') {
  const modal = document.getElementById('authModal');
  modal.classList.add('open');
  document.getElementById('authErrorMsg').style.display = 'none';
  setAuthTab(mode);
}

function closeAuthModal() {
  document.getElementById('authModal').classList.remove('open');
}

function setAuthTab(mode) {
  const isLogin = mode === 'login';
  document.getElementById('authTabLogin').classList.toggle('active', isLogin);
  document.getElementById('authTabSignup').classList.toggle('active', !isLogin);
  document.getElementById('loginForm').style.display = isLogin ? 'block' : 'none';
  document.getElementById('signupForm').style.display = isLogin ? 'none' : 'block';
  document.getElementById('authErrorMsg').style.display = 'none';
}

function showAuthError(msg) {
  const err = document.getElementById('authErrorMsg');
  err.textContent = msg;
  err.style.display = 'block';
}

function renderAuthUI() {
  const authArea = document.getElementById('authArea');
  const navHist = document.getElementById('navHistoryBtn');
  const heroActions = document.getElementById('heroAuthActions');
  authArea.innerHTML = '';

  if (state.user) {
    const initials = state.user.full_name.split(/\s+/).map((w) => w[0]).join('').slice(0, 2).toUpperCase();
    authArea.appendChild(el('div', { class: 'user-pill' }, [
      el('span', { class: 'user-avatar' }, [initials || 'U']),
      el('span', {}, [state.user.full_name]),
    ]));
    const outBtn = el('button', { class: 'btn btn-secondary btn-sm' }, ['Sign Out']);
    outBtn.addEventListener('click', async () => {
      await fetch('/api/auth/logout', { method: 'POST' });
      state.user = null;
      renderAuthUI();
      switchTab('home');
    });
    authArea.appendChild(outBtn);
    navHist.style.display = 'inline-block';

    if (heroActions) {
      heroActions.innerHTML = '';
      const b1 = el('button', { class: 'btn' }, ['Open Live Predictor']);
      b1.addEventListener('click', () => switchTab('predictor'));
      const b2 = el('button', { class: 'btn btn-secondary' }, ['My Saved History']);
      b2.addEventListener('click', () => { switchTab('history'); loadHistory(); });
      const b3 = el('button', { class: 'btn btn-secondary' }, ['Explore Cohort Analytics']);
      b3.addEventListener('click', () => switchTab('overview'));
      heroActions.appendChild(b1);
      heroActions.appendChild(b2);
      heroActions.appendChild(b3);
    }
  } else {
    const inBtn = el('button', { class: 'btn btn-secondary btn-sm' }, ['Sign In']);
    inBtn.addEventListener('click', () => openAuthModal('login'));
    const upBtn = el('button', { class: 'btn btn-sm' }, ['Create Account']);
    upBtn.addEventListener('click', () => openAuthModal('signup'));
    authArea.appendChild(inBtn);
    authArea.appendChild(upBtn);
    navHist.style.display = 'none';

    if (heroActions) {
      heroActions.innerHTML = '';
      const h1 = el('button', { class: 'btn' }, ['Get Started Free']);
      h1.addEventListener('click', () => openAuthModal('signup'));
      const h2 = el('button', { class: 'btn btn-secondary' }, ['Sign In']);
      h2.addEventListener('click', () => openAuthModal('login'));
      const h3 = el('button', { class: 'btn btn-secondary' }, ['1-Click Demo Account']);
      h3.addEventListener('click', demoSignIn);
      const h4 = el('button', { class: 'btn btn-secondary' }, ['Explore Analytics']);
      h4.addEventListener('click', () => switchTab('overview'));
      heroActions.appendChild(h1);
      heroActions.appendChild(h2);
      heroActions.appendChild(h3);
      heroActions.appendChild(h4);
    }
  }
}

async function demoSignIn() {
  const resp = await fetch('/api/auth/demo', { method: 'POST' });
  const data = await resp.json();
  if (resp.ok) {
    state.user = data.user;
    closeAuthModal();
    renderAuthUI();
    loadHistory();
    switchTab('predictor');
  }
}

async function loadHistory() {
  if (!state.user) return;
  const resp = await fetch('/api/history');
  if (!resp.ok) return;
  const data = await resp.json();
  const tbody = document.querySelector('#historyTable tbody');
  tbody.innerHTML = '';
  if (!data.items.length) {
    tbody.innerHTML = '<tr><td colspan="8" style="color:var(--text-muted);">No saved assessments yet. Run a prediction in the Live Predictor tab!</td></tr>';
    return;
  }
  data.items.forEach((item) => {
    const p = item.predictions;
    const dt = new Date(item.created_at).toLocaleString();
    const row = el('tr', {}, [
      el('td', {}, [dt]),
      el('td', { html: `<strong>${item.label}</strong>` }),
      el('td', {}, [`${p.trouble_sleeping_prob}% (${p.trouble_sleeping_tier})`]),
      el('td', {}, [`${p.sleep_disorder_prob}% (${p.sleep_disorder_tier})`]),
      el('td', {}, [`${p.short_sleep_prob}%`]),
      el('td', {}, [`${p.predicted_sleep_hours}h`]),
      el('td', { html: `<span class="badge badge-purple">${p.cluster_name}</span>` }),
      el('td', {}),
    ]);
    const loadBtn = el('button', { class: 'btn btn-secondary btn-sm', style: 'margin-right:6px;' }, ['Load']);
    loadBtn.addEventListener('click', () => {
      fillPredictForm({ ...getMedianDefaults(), ...item.inputs });
      document.getElementById('assessmentLabel').value = item.label;
      switchTab('predictor');
      runPrediction(null, false);
    });
    const delBtn = el('button', { class: 'btn btn-secondary btn-sm' }, ['Delete']);
    delBtn.addEventListener('click', async () => {
      await fetch(`/api/history/${item.id}`, { method: 'DELETE' });
      loadHistory();
    });
    row.lastChild.appendChild(loadBtn);
    row.lastChild.appendChild(delBtn);
    tbody.appendChild(row);
  });
}

// ---------- SVG CHART RENDERERS ----------

function renderComboBarLineChart(containerId, labels, barValues, line1Values, line2Values, barLabel, line1Label, line2Label) {
  const box = document.getElementById(containerId);
  box.innerHTML = '';
  const W = 580, H = 260, pad = { t: 22, r: 48, b: 42, l: 48 };
  const cw = W - pad.l - pad.r, ch = H - pad.t - pad.b;

  const svg = svgEl('svg', { viewBox: `0 0 ${W} ${H}`, style: 'width:100%;height:auto;' });
  const maxBar = Math.max(...barValues, 1) * 1.12;
  const maxLine = Math.max(...line1Values, ...line2Values, 10) * 1.15;

  for (let i = 0; i <= 4; i++) {
    const y = pad.t + ch - (i / 4) * ch;
    svg.appendChild(svgEl('line', { x1: pad.l, x2: pad.l + cw, y1: y, y2: y, stroke: 'rgba(148,163,200,0.16)' }));
    const lblL = svgEl('text', { x: pad.l - 6, y: y + 4, 'text-anchor': 'end', fill: '#94a3c8', 'font-size': 10 });
    lblL.textContent = Math.round((maxBar * i) / 4);
    svg.appendChild(lblL);
    const lblR = svgEl('text', { x: pad.l + cw + 6, y: y + 4, 'text-anchor': 'start', fill: '#94a3c8', 'font-size': 10 });
    lblR.textContent = `${Math.round((maxLine * i) / 4)}%`;
    svg.appendChild(lblR);
  }

  const step = cw / labels.length;
  const barW = step * 0.54;
  const pts1 = [], pts2 = [];

  labels.forEach((lbl, i) => {
    const cx = pad.l + step * i + step / 2;
    const bh = (barValues[i] / maxBar) * ch;
    const rect = svgEl('rect', {
      x: cx - barW / 2, y: pad.t + ch - bh, width: barW, height: bh, rx: 4,
      fill: 'rgba(99,102,241,0.58)', stroke: '#6366f1',
    });
    rect.addEventListener('mousemove', (e) => showTooltip(e, `<strong>${lbl}</strong><br/>${barLabel}: ${barValues[i]}<br/>${line1Label}: ${line1Values[i]}%<br/>${line2Label}: ${line2Values[i]}%`));
    rect.addEventListener('mouseleave', hideTooltip);
    svg.appendChild(rect);

    const xText = svgEl('text', { x: cx, y: H - 14, 'text-anchor': 'middle', fill: '#94a3c8', 'font-size': 10 });
    xText.textContent = lbl;
    svg.appendChild(xText);

    pts1.push([cx, pad.t + ch - (line1Values[i] / maxLine) * ch]);
    pts2.push([cx, pad.t + ch - (line2Values[i] / maxLine) * ch]);
  });

  const drawLine = (pts, color, lName, vals) => {
    const d = pts.map((p, i) => `${i === 0 ? 'M' : 'L'}${p[0]},${p[1]}`).join(' ');
    svg.appendChild(svgEl('path', { d, fill: 'none', stroke: color, 'stroke-width': 2.5 }));
    pts.forEach((p, i) => {
      const c = svgEl('circle', { cx: p[0], cy: p[1], r: 4, fill: color, stroke: '#0b1020', 'stroke-width': 1.5 });
      c.addEventListener('mousemove', (e) => showTooltip(e, `<strong>${labels[i]}</strong><br/>${lName}: ${vals[i]}%`));
      c.addEventListener('mouseleave', hideTooltip);
      svg.appendChild(c);
    });
  };
  drawLine(pts1, '#f59e0b', line1Label, line1Values);
  drawLine(pts2, '#f43f5e', line2Label, line2Values);

  box.appendChild(svg);
  box.appendChild(el('div', { class: 'chart-legend' }, [
    el('span', { class: 'legend-item', html: `<span class="legend-dot" style="background:#6366f1"></span>${barLabel}` }),
    el('span', { class: 'legend-item', html: `<span class="legend-dot" style="background:#f59e0b"></span>${line1Label}` }),
    el('span', { class: 'legend-item', html: `<span class="legend-dot" style="background:#f43f5e"></span>${line2Label}` }),
  ]));
}

function renderGroupedBarChart(containerId, categories, seriesList, ySuffix = '%') {
  const box = document.getElementById(containerId);
  box.innerHTML = '';
  const W = 580, H = 250, pad = { t: 18, r: 18, b: 48, l: 44 };
  const cw = W - pad.l - pad.r, ch = H - pad.t - pad.b;

  const allVals = seriesList.flatMap((s) => s.values);
  const maxVal = Math.max(...allVals, 1) * 1.15;
  const svg = svgEl('svg', { viewBox: `0 0 ${W} ${H}`, style: 'width:100%;height:auto;' });

  for (let i = 0; i <= 4; i++) {
    const y = pad.t + ch - (i / 4) * ch;
    svg.appendChild(svgEl('line', { x1: pad.l, x2: pad.l + cw, y1: y, y2: y, stroke: 'rgba(148,163,200,0.16)' }));
    const lbl = svgEl('text', { x: pad.l - 6, y: y + 4, 'text-anchor': 'end', fill: '#94a3c8', 'font-size': 10 });
    lbl.textContent = `${((maxVal * i) / 4).toFixed(maxVal <= 12 ? 1 : 0)}${ySuffix}`;
    svg.appendChild(lbl);
  }

  const groupW = cw / categories.length;
  const subW = (groupW * 0.72) / seriesList.length;

  categories.forEach((cat, gi) => {
    const gx = pad.l + gi * groupW + groupW * 0.14;
    seriesList.forEach((s, si) => {
      const val = s.values[gi] ?? 0;
      const bh = (val / maxVal) * ch;
      const rect = svgEl('rect', {
        x: gx + si * subW, y: pad.t + ch - bh, width: Math.max(subW - 3, 4), height: bh, rx: 3, fill: s.color,
      });
      rect.addEventListener('mousemove', (e) => showTooltip(e, `<strong>${cat}</strong><br/>${s.name}: ${val}${ySuffix}`));
      rect.addEventListener('mouseleave', hideTooltip);
      svg.appendChild(rect);
    });
    const xLbl = svgEl('text', { x: pad.l + gi * groupW + groupW / 2, y: H - 16, 'text-anchor': 'middle', fill: '#94a3c8', 'font-size': 9.5 });
    xLbl.textContent = cat.length > 18 ? cat.slice(0, 17) + '…' : cat;
    svg.appendChild(xLbl);
  });

  box.appendChild(svg);
  box.appendChild(el('div', { class: 'chart-legend' }, seriesList.map((s) =>
    el('span', { class: 'legend-item', html: `<span class="legend-dot" style="background:${s.color}"></span>${s.name}` })
  )));
}

function renderHorizontalBarChart(containerId, items) {
  const box = document.getElementById(containerId);
  box.innerHTML = '';
  const top = items.slice(0, 14);
  const W = 580, rowH = 22, pad = { t: 10, r: 46, b: 14, l: 195 };
  const H = pad.t + pad.b + top.length * rowH;
  const cw = W - pad.l - pad.r;
  const maxV = Math.max(...top.map((i) => i.importance), 0.01);

  const svg = svgEl('svg', { viewBox: `0 0 ${W} ${H}`, style: 'width:100%;height:auto;' });
  top.forEach((it, idx) => {
    const y = pad.t + idx * rowH;
    const bw = (it.importance / maxV) * cw;
    const col = DOMAIN_COLORS[it.domain] || '#6366f1';

    const lbl = svgEl('text', { x: pad.l - 8, y: y + 14, 'text-anchor': 'end', fill: '#cbd5e1', 'font-size': 10.5 });
    lbl.textContent = it.label.length > 29 ? it.label.slice(0, 28) + '…' : it.label;
    svg.appendChild(lbl);

    const rect = svgEl('rect', { x: pad.l, y: y + 3, width: bw, height: 14, rx: 4, fill: col });
    rect.addEventListener('mousemove', (e) => showTooltip(e, `<strong>${it.label}</strong><br/>Domain: ${it.domain}<br/>Importance: ${(it.importance * 100).toFixed(2)}%`));
    rect.addEventListener('mouseleave', hideTooltip);
    svg.appendChild(rect);

    const vTxt = svgEl('text', { x: pad.l + bw + 6, y: y + 14, fill: '#94a3c8', 'font-size': 10 });
    vTxt.textContent = `${(it.importance * 100).toFixed(1)}%`;
    svg.appendChild(vTxt);
  });
  box.appendChild(svg);

  const domainsUsed = [...new Set(top.map((i) => i.domain))];
  box.appendChild(el('div', { class: 'chart-legend' }, domainsUsed.map((d) =>
    el('span', { class: 'legend-item', html: `<span class="legend-dot" style="background:${DOMAIN_COLORS[d] || '#6366f1'}"></span>${d}` })
  )));
}

function renderRocChart(containerId, models) {
  const box = document.getElementById(containerId);
  box.innerHTML = '';
  const W = 540, H = 280, pad = { t: 18, r: 22, b: 38, l: 44 };
  const cw = W - pad.l - pad.r, ch = H - pad.t - pad.b;
  const svg = svgEl('svg', { viewBox: `0 0 ${W} ${H}`, style: 'width:100%;height:auto;' });

  for (let i = 0; i <= 4; i++) {
    const p = i / 4;
    const x = pad.l + p * cw, y = pad.t + ch - p * ch;
    svg.appendChild(svgEl('line', { x1: pad.l, x2: pad.l + cw, y1: y, y2: y, stroke: 'rgba(148,163,200,0.14)' }));
    svg.appendChild(svgEl('line', { x1: x, x2: x, y1: pad.t, y2: pad.t + ch, stroke: 'rgba(148,163,200,0.14)' }));
  }
  svg.appendChild(svgEl('line', { x1: pad.l, y1: pad.t + ch, x2: pad.l + cw, y2: pad.t, stroke: '#475569', 'stroke-dasharray': '4,4' }));

  models.forEach((m, idx) => {
    const color = COLORS[idx % COLORS.length];
    const d = m.roc_curve.map((pt, i) => `${i === 0 ? 'M' : 'L'}${pad.l + pt.x * cw},${pad.t + ch - pt.y * ch}`).join(' ');
    svg.appendChild(svgEl('path', { d, fill: 'none', stroke: color, 'stroke-width': idx === 0 ? 2.8 : 1.8, opacity: idx === 0 ? 1 : 0.8 }));
  });

  const xLbl = svgEl('text', { x: pad.l + cw / 2, y: H - 8, 'text-anchor': 'middle', fill: '#94a3c8', 'font-size': 11 });
  xLbl.textContent = 'False Positive Rate (1 - Specificity)';
  svg.appendChild(xLbl);
  const yLbl = svgEl('text', { x: 14, y: pad.t + ch / 2, transform: `rotate(-90 14 ${pad.t + ch / 2})`, 'text-anchor': 'middle', fill: '#94a3c8', 'font-size': 11 });
  yLbl.textContent = 'True Positive Rate (Sensitivity)';
  svg.appendChild(yLbl);

  box.appendChild(svg);
  box.appendChild(el('div', { class: 'chart-legend' }, models.map((m, i) =>
    el('span', { class: 'legend-item', html: `<span class="legend-dot" style="background:${COLORS[i % COLORS.length]}"></span>${m.model} (AUC ${m.test_roc_auc})` })
  )));
}

function renderScatterChart(containerId, points, xKey, yKey, colorFn, xLabel, yLabel, legendItems = []) {
  const box = document.getElementById(containerId);
  box.innerHTML = '';
  const W = 540, H = 270, pad = { t: 18, r: 22, b: 38, l: 46 };
  const cw = W - pad.l - pad.r, ch = H - pad.t - pad.b;

  const xs = points.map((p) => p[xKey]), ys = points.map((p) => p[yKey]);
  const minX = Math.min(...xs), maxX = Math.max(...xs);
  const minY = Math.min(...ys), maxY = Math.max(...ys);
  const sx = (v) => pad.l + ((v - minX) / Math.max(maxX - minX, 1e-6)) * cw;
  const sy = (v) => pad.t + ch - ((v - minY) / Math.max(maxY - minY, 1e-6)) * ch;

  const svg = svgEl('svg', { viewBox: `0 0 ${W} ${H}`, style: 'width:100%;height:auto;' });
  svg.appendChild(svgEl('rect', { x: pad.l, y: pad.t, width: cw, height: ch, fill: 'rgba(11,16,32,0.4)', stroke: 'rgba(148,163,200,0.2)' }));

  points.forEach((p) => {
    const c = svgEl('circle', { cx: sx(p[xKey]), cy: sy(p[yKey]), r: 3.4, fill: colorFn(p), opacity: 0.78 });
    c.addEventListener('mousemove', (e) => showTooltip(e, p.cluster_name ? `<strong>${p.cluster_name}</strong><br/>Sleep: ${p.sleep_hours ?? '--'}h<br/>PCA: (${p[xKey]}, ${p[yKey]})` : `Actual: ${p[xKey]}h<br/>Predicted: ${p[yKey]}h`));
    c.addEventListener('mouseleave', hideTooltip);
    svg.appendChild(c);
  });

  const xl = svgEl('text', { x: pad.l + cw / 2, y: H - 8, 'text-anchor': 'middle', fill: '#94a3c8', 'font-size': 11 });
  xl.textContent = xLabel;
  svg.appendChild(xl);
  const yl = svgEl('text', { x: 14, y: pad.t + ch / 2, transform: `rotate(-90 14 ${pad.t + ch / 2})`, 'text-anchor': 'middle', fill: '#94a3c8', 'font-size': 11 });
  yl.textContent = yLabel;
  svg.appendChild(yl);

  box.appendChild(svg);
  if (legendItems.length) {
    box.appendChild(el('div', { class: 'chart-legend' }, legendItems.map((it) =>
      el('span', { class: 'legend-item', html: `<span class="legend-dot" style="background:${it.color}"></span>${it.label}` })
    )));
  }
}

function renderCorrelationHeatmap(containerId, labels, matrix) {
  const box = document.getElementById(containerId);
  box.innerHTML = '';
  const n = labels.length;
  const grid = el('div', { class: 'heatmap-grid', style: `grid-template-columns: 115px repeat(${n}, minmax(48px, 1fr));` });

  grid.appendChild(el('div', {}));
  labels.forEach((l) => grid.appendChild(el('div', { style: 'text-align:center;color:#94a3c8;font-weight:600;padding:4px;' }, [l])));

  matrix.forEach((row, i) => {
    grid.appendChild(el('div', { style: 'color:#cbd5e1;font-weight:600;padding:6px 4px;text-align:right;padding-right:8px;' }, [labels[i]]));
    row.forEach((v, j) => {
      const absV = Math.min(Math.abs(v), 1);
      const bg = i === j ? 'rgba(99,102,241,0.45)' : v >= 0 ? `rgba(16, 185, 129, ${0.1 + absV * 0.78})` : `rgba(244, 63, 94, ${0.1 + absV * 0.78})`;
      const cell = el('div', { class: 'hm-cell', style: `background:${bg}` }, [v.toFixed(2)]);
      cell.addEventListener('mousemove', (e) => showTooltip(e, `<strong>${labels[i]} × ${labels[j]}</strong><br/>Pearson r = ${v.toFixed(3)}`));
      cell.addEventListener('mouseleave', hideTooltip);
      grid.appendChild(cell);
    });
  });
  box.appendChild(grid);
}

// ---------- POPULATE SECTIONS ----------

function renderOverview() {
  const ov = state.overview;
  const k = ov.kpis;
  const kpis = [
    { label: 'Sleep Cohort Size', value: k.total_participants.toLocaleString(), sub: `${k.total_engineered_features} features from 9 datasets`, color: '#6366f1' },
    { label: 'Actigraphy Days', value: k.total_actigraphy_days.toLocaleString(), sub: 'PAXDAY_H objective wear records', color: '#22d3ee' },
    { label: 'Mean Sleep (Self / Act)', value: `${k.mean_sleep_hours}h / ${k.mean_actigraphy_sleep_hours}h`, sub: `Short sleep (<7h): ${k.short_sleep_pct}%`, color: '#10b981' },
    { label: 'Trouble Sleeping', value: `${k.trouble_sleeping_pct}%`, sub: 'Reported to doctor (SLQ050)', color: '#f59e0b' },
    { label: 'Sleep Disorder', value: `${k.sleep_disorder_pct}%`, sub: 'Clinical diagnosis (SLQ060)', color: '#f43f5e' },
    { label: 'Mean PHQ-9 / BMI', value: `${k.mean_phq9} / ${k.mean_bmi}`, sub: 'Mental & cardiometabolic baseline', color: '#a855f7' },
  ];

  const kpiWrap = document.getElementById('overviewKpis');
  kpiWrap.innerHTML = '';
  kpis.forEach((item) => {
    kpiWrap.appendChild(el('div', { class: 'kpi-card', style: `border-top: 3px solid ${item.color}` }, [
      el('div', { class: 'kpi-label' }, [item.label]),
      el('div', { class: 'kpi-value' }, [item.value]),
      el('div', { class: 'kpi-sub' }, [item.sub]),
    ]));
  });

  const d = ov.sleep_distribution;
  renderComboBarLineChart(
    'chartSleepDist',
    d.map((r) => r.hours),
    d.map((r) => r.count),
    d.map((r) => r.trouble_pct),
    d.map((r) => r.disorder_pct),
    'Participants',
    'Trouble Sleeping %',
    'Sleep Disorder %'
  );

  const act = ov.actigraphy_insights;
  renderGroupedBarChart(
    'chartActigraphyGap',
    act.by_sleep_cat.map((r) => r.category),
    [
      { name: 'Self-Reported (SLD010H hrs)', values: act.by_sleep_cat.map((r) => r.self_sleep_hrs), color: '#6366f1' },
      { name: 'Actigraphy (PAXSWMD hrs)', values: act.by_sleep_cat.map((r) => r.act_sleep_hrs), color: '#22d3ee' },
    ],
    'h'
  );
  document.getElementById('actigraphyHighlights').innerHTML = `
    <strong>Actigraphy Findings (${act.n_with_actigraphy.toLocaleString()} participants):</strong>
    Weekday sleep averages <strong>${act.mean_weekday_sleep_hrs}h</strong> vs. Weekend <strong>${act.mean_weekend_sleep_hrs}h</strong>
    (Social Jetlag: <strong>+${act.mean_social_jetlag_mins} min</strong>) • Mean Daily MIMS: <strong>${act.mean_mims_daily.toLocaleString()}</strong> • Mean Self vs. Objective Gap: <strong>${act.mean_self_vs_act_gap_hrs}h</strong>.
  `;

  const tbody = document.querySelector('#datasetInventoryTable tbody');
  tbody.innerHTML = '';
  ov.dataset_inventory.forEach((ds) => {
    tbody.appendChild(el('tr', {}, [
      el('td', { html: `<strong>${ds.name}</strong>` }),
      el('td', {}, [ds.rows.toLocaleString()]),
      el('td', {}, [String(ds.cols)]),
      el('td', {}, [ds.unique_participants.toLocaleString()]),
      el('td', {}, [ds.cohort_overlap.toLocaleString()]),
      el('td', { html: `<span class="badge badge-info">${ds.overlap_pct}%</span>` }),
      el('td', {}, [ds.description]),
    ]));
  });
}

function renderAnalysis() {
  const ov = state.overview;
  renderGroupedBarChart('chartPhq9', ov.mental_health_tiers.map((r) => r.tier), [
    { name: 'Trouble Sleeping %', values: ov.mental_health_tiers.map((r) => r.trouble_pct), color: '#f59e0b' },
    { name: 'Sleep Disorder %', values: ov.mental_health_tiers.map((r) => r.disorder_pct), color: '#f43f5e' },
    { name: 'Short Sleep <7h %', values: ov.mental_health_tiers.map((r) => r.short_sleep_pct), color: '#22d3ee' },
  ], '%');

  renderGroupedBarChart('chartBmi', ov.bmi_tiers.map((r) => r.category), [
    { name: 'Trouble Sleeping %', values: ov.bmi_tiers.map((r) => r.trouble_pct), color: '#6366f1' },
    { name: 'Sleep Disorder %', values: ov.bmi_tiers.map((r) => r.disorder_pct), color: '#f43f5e' },
    { name: 'Short Sleep <7h %', values: ov.bmi_tiers.map((r) => r.short_sleep_pct), color: '#10b981' },
  ], '%');

  renderGroupedBarChart('chartCaffeine', ov.caffeine_tiers.map((r) => r.tier), [
    { name: 'Trouble Sleeping %', values: ov.caffeine_tiers.map((r) => r.trouble_pct), color: '#eab308' },
    { name: 'Short Sleep <7h %', values: ov.caffeine_tiers.map((r) => r.short_sleep_pct), color: '#22d3ee' },
  ], '%');

  renderGroupedBarChart('chartAge', ov.age_tiers.map((r) => r.band), [
    { name: 'Trouble Sleeping %', values: ov.age_tiers.map((r) => r.trouble_pct), color: '#a855f7' },
    { name: 'Sleep Disorder %', values: ov.age_tiers.map((r) => r.disorder_pct), color: '#f43f5e' },
    { name: 'Short Sleep <7h %', values: ov.age_tiers.map((r) => r.short_sleep_pct), color: '#10b981' },
  ], '%');

  renderCorrelationHeatmap('corrHeatmap', ov.correlation_matrix.labels, ov.correlation_matrix.matrix);
}

function renderMlLab() {
  const tasks = state.models.tasks;
  const pills = document.getElementById('mlTaskPills');
  pills.innerHTML = '';
  Object.entries(tasks).forEach(([key, t]) => {
    const btn = el('button', { class: `pill-btn ${key === state.activeTaskKey ? 'active' : ''}` }, [t.task_name]);
    btn.addEventListener('click', () => {
      state.activeTaskKey = key;
      renderMlLab();
    });
    pills.appendChild(btn);
  });

  const task = tasks[state.activeTaskKey];
  const isReg = task.target_col === 'sleep_hours';
  document.getElementById('mlTableTitle').textContent = `${task.task_name} — Model Benchmark`;
  document.getElementById('mlTableSub').textContent = `Trained on ${task.n_train.toLocaleString()} samples, evaluated on ${task.n_test.toLocaleString()} held-out test samples. Best model: ${task.best_model}.`;

  const thead = document.querySelector('#mlBenchmarkTable thead');
  const tbody = document.querySelector('#mlBenchmarkTable tbody');
  thead.innerHTML = '';
  tbody.innerHTML = '';

  if (isReg) {
    thead.appendChild(el('tr', {}, ['Model', 'Test MAE (hrs)', 'Test RMSE (hrs)', 'Test R²', 'Status'].map((h) => el('th', {}, [h]))));
    task.models.forEach((m, idx) => {
      tbody.appendChild(el('tr', {}, [
        el('td', { html: `<strong>${m.model}</strong>` }),
        el('td', {}, [String(m.test_mae)]),
        el('td', {}, [String(m.test_rmse)]),
        el('td', {}, [String(m.test_r2)]),
        el('td', { html: idx === 0 ? '<span class="badge badge-low">Best</span>' : '<span class="badge badge-info">Candidate</span>' }),
      ]));
    });
    document.getElementById('mlCurveTitle').textContent = 'Predicted vs. Actual Sleep Hours (Test Sample)';
    document.getElementById('mlCurveSub').textContent = `Held-out scatter using ${task.best_model}.`;
    renderScatterChart('chartMlCurve', task.pred_vs_actual_sample, 'actual', 'predicted', () => '#22d3ee', 'Actual Sleep Hours', 'Predicted Sleep Hours');
    document.getElementById('cmCardTitle').textContent = 'Regression Error Summary';
    document.getElementById('cmCardSub').textContent = 'Average absolute prediction error on unseen participants.';
    document.getElementById('confusionMatrixBox').innerHTML = `
      <div class="cm-grid">
        <div class="cm-cell"><strong>${task.models[0].test_mae} h</strong><span>Mean Absolute Error</span></div>
        <div class="cm-cell"><strong>${task.models[0].test_rmse} h</strong><span>Root Mean Sq Error</span></div>
      </div>
    `;
  } else {
    thead.appendChild(el('tr', {}, ['Model', '5-Fold CV AUC', 'Test ROC-AUC', 'PR-AUC', 'F1', 'Accuracy', 'Recall', 'Precision'].map((h) => el('th', {}, [h]))));
    task.models.forEach((m, idx) => {
      tbody.appendChild(el('tr', {}, [
        el('td', { html: `<strong>${m.model}</strong> ${idx === 0 ? '<span class="badge badge-low">Best</span>' : ''}` }),
        el('td', {}, [`${m.cv_roc_auc_mean} ± ${m.cv_roc_auc_std}`]),
        el('td', { html: `<strong>${m.test_roc_auc}</strong>` }),
        el('td', {}, [String(m.test_pr_auc)]),
        el('td', {}, [String(m.test_f1)]),
        el('td', {}, [String(m.test_accuracy)]),
        el('td', {}, [String(m.test_recall)]),
        el('td', {}, [String(m.test_precision)]),
      ]));
    });
    document.getElementById('mlCurveTitle').textContent = 'ROC Curves (Held-Out Test Set)';
    document.getElementById('mlCurveSub').textContent = `Positive rate: ${(task.positive_rate * 100).toFixed(1)}% across ${task.n_samples.toLocaleString()} participants.`;
    renderRocChart('chartMlCurve', task.models);

    const best = task.models[0];
    const cm = best.confusion_matrix;
    document.getElementById('cmCardTitle').textContent = `Confusion Matrix (${best.model})`;
    document.getElementById('cmCardSub').textContent = `Decision threshold = ${best.threshold} | Test Brier score = ${best.test_brier}`;
    document.getElementById('confusionMatrixBox').innerHTML = `
      <div class="cm-grid">
        <div class="cm-cell"><strong>${cm[0][0]}</strong><span>True Negative</span></div>
        <div class="cm-cell"><strong style="color:var(--amber)">${cm[0][1]}</strong><span>False Positive</span></div>
        <div class="cm-cell"><strong style="color:var(--rose)">${cm[1][0]}</strong><span>False Negative</span></div>
        <div class="cm-cell"><strong style="color:var(--emerald)">${cm[1][1]}</strong><span>True Positive</span></div>
      </div>
    `;
  }

  renderHorizontalBarChart('chartFeatureImp', task.models[0].feature_importances);

  const pheno = state.models.phenotypes;
  const clusterColors = ['#10b981', '#f43f5e', '#f59e0b', '#22d3ee'];
  renderScatterChart(
    'chartPcaClusters',
    pheno.pca_points,
    'x', 'y',
    (p) => clusterColors[p.cluster_id % clusterColors.length],
    `PCA 1 (${(pheno.pca_explained_variance[0] * 100).toFixed(1)}% var)`,
    `PCA 2 (${(pheno.pca_explained_variance[1] * 100).toFixed(1)}% var)`,
    pheno.profiles.map((pr) => ({ label: pr.name, color: clusterColors[pr.cluster_id % clusterColors.length] }))
  );

  const cardsWrap = document.getElementById('phenotypeCards');
  cardsWrap.innerHTML = '';
  pheno.profiles.forEach((p) => {
    const c = clusterColors[p.cluster_id % clusterColors.length];
    cardsWrap.appendChild(el('div', { class: 'card', style: `border-left:4px solid ${c};margin-bottom:0;` }, [
      el('div', { style: 'display:flex;justify-content:space-between;align-items:center;gap:8px;' }, [
        el('h4', { style: 'margin:0;font-size:15.5px;' }, [p.name]),
        el('span', { class: 'badge badge-info' }, [`${p.count.toLocaleString()} (${p.pct}%)`]),
      ]),
      el('p', { style: 'margin:6px 0 10px;font-size:12.5px;color:var(--text-muted);' }, [p.description]),
      el('div', { style: 'display:grid;grid-template-columns:repeat(3,1fr);gap:8px;font-size:12px;' }, [
        el('div', { html: `Sleep: <strong>${p.mean_sleep_hours}h</strong> (Act ${p.mean_act_sleep_hours}h)` }),
        el('div', { html: `Trouble: <strong>${p.trouble_sleeping_pct}%</strong>` }),
        el('div', { html: `Disorder: <strong>${p.sleep_disorder_pct}%</strong>` }),
        el('div', { html: `BMI: <strong>${p.mean_bmi}</strong> | SBP: <strong>${p.mean_sbp}</strong>` }),
        el('div', { html: `PHQ-9 Mood: <strong>${p.mean_phq9_non_sleep}</strong>` }),
        el('div', { html: `Age: <strong>${p.mean_age}</strong> | Caff: <strong>${p.mean_caffeine_mg}mg</strong>` }),
      ]),
    ]));
  });
}

// ---------- LIVE PREDICTOR ----------

function fillPredictForm(values) {
  const form = document.getElementById('predictForm');
  for (const elInput of form.elements) {
    if (!elInput.name) continue;
    const v = values[elInput.name];
    if (v !== undefined && v !== null && !Number.isNaN(v)) {
      elInput.value = Number.isInteger(v) ? String(v) : Number(v).toFixed(2).replace(/\.?0+$/, '');
    }
  }
}

function getMedianDefaults() {
  const out = {};
  for (const [k, v] of Object.entries(state.meta.features)) out[k] = v.median;
  return out;
}

async function runPrediction(evt, saveHistory = true) {
  if (evt) evt.preventDefault();
  const form = document.getElementById('predictForm');
  const features = {};
  for (const input of form.elements) {
    if (!input.name) continue;
    const raw = String(input.value).trim();
    features[input.name] = raw === '' ? null : Number(raw);
  }
  const label = document.getElementById('assessmentLabel').value.trim() || 'Live Sleep Assessment';
  try {
    const resp = await fetch('/api/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ features, label, save_to_history: saveHistory && Boolean(evt) }),
    });
    if (!resp.ok) {
      const errText = await resp.text();
      document.getElementById('predSubtitle').textContent = `Prediction request failed (${resp.status}). Ensure uvicorn app:app is running.`;
      console.error('Prediction error:', resp.status, errText);
      return;
    }
    const data = await resp.json();
    const p = data.predictions;

  const badgeClass = (tier) => tier === 'Elevated' ? 'badge-high' : tier === 'Moderate' ? 'badge-mod' : 'badge-low';

  document.getElementById('resTroubleVal').textContent = `${p.trouble_sleeping_prob}%`;
  const tTier = document.getElementById('resTroubleTier');
  tTier.textContent = `${p.trouble_sleeping_tier} Risk`;
  tTier.className = `badge ${badgeClass(p.trouble_sleeping_tier)}`;
  document.getElementById('resTroubleBar').style.width = `${Math.min(p.trouble_sleeping_prob, 100)}%`;

  document.getElementById('resDisorderVal').textContent = `${p.sleep_disorder_prob}%`;
  const dTier = document.getElementById('resDisorderTier');
  dTier.textContent = `${p.sleep_disorder_tier} Risk`;
  dTier.className = `badge ${badgeClass(p.sleep_disorder_tier)}`;
  document.getElementById('resDisorderBar').style.width = `${Math.min(p.sleep_disorder_prob, 100)}%`;

  document.getElementById('resShortVal').textContent = `${p.short_sleep_prob}%`;
  const sTier = document.getElementById('resShortTier');
  sTier.textContent = `${p.short_sleep_tier} Risk`;
  sTier.className = `badge ${badgeClass(p.short_sleep_tier)}`;
  document.getElementById('resShortBar').style.width = `${Math.min(p.short_sleep_prob, 100)}%`;

  document.getElementById('resHoursVal').textContent = `${p.predicted_sleep_hours} hrs`;
  document.getElementById('resClusterBadge').textContent = p.cluster_name;
  document.getElementById('resHoursBar').style.width = `${Math.min((p.predicted_sleep_hours / 10) * 100, 100)}%`;
  document.getElementById('predSubtitle').textContent = `Assigned Phenotype: ${p.cluster_name}`;

  const saveNotice = document.getElementById('savedHistoryNotice');
  if (data.saved_assessment_id) {
    saveNotice.textContent = `Saved to your My History log (#${data.saved_assessment_id}).`;
    loadHistory();
  } else if (!state.user && evt) {
    saveNotice.textContent = 'Sign in to save assessments to your longitudinal history.';
  } else {
    saveNotice.textContent = '';
  }

  const fmtDelta = (val, suffix = '%') => `${val >= 0 ? '+' : ''}${val}${suffix}`;
  const dBody = document.querySelector('#driversTable tbody');
  dBody.innerHTML = '';
  if (!data.drivers.length) {
    dBody.innerHTML = '<tr><td colspan="5">Profile closely matches healthy NHANES baselines.</td></tr>';
  } else {
    data.drivers.forEach((d) => {
      dBody.appendChild(el('tr', {}, [
        el('td', { html: `<strong>${d.label}</strong><br/><span style="font-size:11px;color:var(--text-muted);">${d.domain}</span>` }),
        el('td', {}, [`${d.user_value} vs ${d.healthy_median}`]),
        el('td', { html: `<span class="badge ${d.delta_trouble_pct > 0.5 ? 'badge-mod' : 'badge-low'}">${fmtDelta(d.delta_trouble_pct)}</span>` }),
        el('td', { html: `<span class="badge ${d.delta_disorder_pct > 0.5 ? 'badge-high' : 'badge-low'}">${fmtDelta(d.delta_disorder_pct)}</span>` }),
        el('td', {}, [fmtDelta(d.delta_sleep_hrs, 'h')]),
      ]));
    });
  }

    const rList = document.getElementById('recList');
    rList.innerHTML = '';
    data.recommendations.forEach((r) => rList.appendChild(el('li', {}, [r])));
  } catch (err) {
    document.getElementById('predSubtitle').textContent = 'Network error reaching /api/predict. Make sure the FastAPI server is running.';
    console.error(err);
  }
}

// ---------- COHORT EXPLORER & BATCH ----------

async function loadCohort() {
  const params = new URLSearchParams({ page: state.cohortPage, limit: 15 });
  const q = document.getElementById('filterSeqn').value.trim();
  const cl = document.getElementById('filterCluster').value;
  const tr = document.getElementById('filterTrouble').value;
  const ds = document.getElementById('filterDisorder').value;
  const sc = document.getElementById('filterSleepCat').value;
  if (q) params.set('search', q);
  if (cl !== '') params.set('cluster_id', cl);
  if (tr !== '') params.set('trouble', tr);
  if (ds !== '') params.set('disorder', ds);
  if (sc !== '') params.set('sleep_cat', sc);

  const resp = await fetch(`/api/cohort?${params.toString()}`);
  const data = await resp.json();
  state.cohortTotalPages = data.total_pages;

  const s = data.summary;
  document.getElementById('cohortSliceSummary').textContent =
    `Matched ${s.filtered_count.toLocaleString()} participants • Mean Sleep: ${s.mean_sleep_hours ?? '--'}h • Trouble Sleeping: ${s.trouble_pct ?? '--'}% • Sleep Disorder: ${s.disorder_pct ?? '--'}% • Mean BMI: ${s.mean_bmi ?? '--'} • Mean PHQ-9: ${s.mean_phq9 ?? '--'}`;

  const tbody = document.querySelector('#cohortTable tbody');
  tbody.innerHTML = '';
  data.records.forEach((r) => {
    const trEl = el('tr', {}, [
      el('td', { html: `<strong>${r.SEQN}</strong>` }),
      el('td', {}, [`${r.age ?? '--'}y / ${r.female === 1 ? 'F' : 'M'}`]),
      el('td', {}, [`${r.sleep_hours ?? '--'}h / ${r.act_sleep_hours_mean ? r.act_sleep_hours_mean.toFixed(1) + 'h' : '--'}`]),
      el('td', { html: r.trouble_sleeping === 1 ? '<span class="badge badge-mod">Yes</span>' : 'No' }),
      el('td', { html: r.sleep_disorder === 1 ? '<span class="badge badge-high">Yes</span>' : 'No' }),
      el('td', {}, [r.phq9_total != null ? r.phq9_total.toFixed(0) : '--']),
      el('td', {}, [r.bmi != null ? r.bmi.toFixed(1) : '--']),
      el('td', {}, [r.sbp_mean != null ? r.sbp_mean.toFixed(0) : '--']),
      el('td', {}, [r.diet_caffeine_mg != null ? `${Math.round(r.diet_caffeine_mg)}mg` : '--']),
      el('td', {}, [String(r.sleep_health_index ?? '--')]),
      el('td', { html: `<span class="badge badge-purple">${r.cluster_name}</span>` }),
      el('td', {}),
    ]);
    const loadBtn = el('button', { class: 'btn btn-secondary btn-sm' }, ['Load in Predictor']);
    loadBtn.addEventListener('click', async () => {
      const pResp = await fetch(`/api/participant/${r.SEQN}`);
      const pData = await pResp.json();
      fillPredictForm({ ...getMedianDefaults(), ...pData.participant });
      document.getElementById('assessmentLabel').value = `NHANES Participant #${r.SEQN}`;
      switchTab('predictor');
      runPrediction(null, false);
    });
    trEl.lastChild.appendChild(loadBtn);
    tbody.appendChild(trEl);
  });

  document.getElementById('paginationInfo').textContent = `Page ${data.page} of ${data.total_pages} (${data.total.toLocaleString()} participants)`;
}

function switchTab(tabName) {
  document.querySelectorAll('.nav-btn').forEach((b) => b.classList.toggle('active', b.dataset.tab === tabName));
  document.querySelectorAll('.tab-panel').forEach((p) => p.classList.toggle('active', p.id === `tab-${tabName}`));
}

async function init() {
  document.querySelectorAll('.nav-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      switchTab(btn.dataset.tab);
      if (btn.dataset.tab === 'history') loadHistory();
    });
  });

  document.getElementById('brandHomeBtn').addEventListener('click', () => switchTab('home'));
  document.getElementById('homeGoPredictor').addEventListener('click', () => switchTab('predictor'));
  document.getElementById('homeGoMlLab').addEventListener('click', () => switchTab('ml'));
  document.getElementById('btnNewAssessmentFromHistory').addEventListener('click', () => switchTab('predictor'));

  // Auth modal wiring
  document.getElementById('btnCloseAuthModal').addEventListener('click', closeAuthModal);
  document.getElementById('authTabLogin').addEventListener('click', () => setAuthTab('login'));
  document.getElementById('authTabSignup').addEventListener('click', () => setAuthTab('signup'));
  document.getElementById('btnModalDemo').addEventListener('click', demoSignIn);

  document.getElementById('loginForm').addEventListener('submit', async (e) => {
    e.preventDefault();
    const email = document.getElementById('loginEmail').value;
    const password = document.getElementById('loginPassword').value;
    const resp = await fetch('/api/auth/login', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ email, password }),
    });
    const data = await resp.json();
    if (!resp.ok) { showAuthError(data.detail || 'Sign in failed.'); return; }
    state.user = data.user;
    closeAuthModal();
    renderAuthUI();
    loadHistory();
    switchTab('predictor');
  });

  document.getElementById('signupForm').addEventListener('submit', async (e) => {
    e.preventDefault();
    const full_name = document.getElementById('signupName').value;
    const email = document.getElementById('signupEmail').value;
    const password = document.getElementById('signupPassword').value;
    const resp = await fetch('/api/auth/signup', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ full_name, email, password }),
    });
    const data = await resp.json();
    if (!resp.ok) { showAuthError(data.detail || 'Account creation failed.'); return; }
    state.user = data.user;
    closeAuthModal();
    renderAuthUI();
    loadHistory();
    switchTab('predictor');
  });

  const [me, ov, mod, meta] = await Promise.all([
    fetch('/api/auth/me').then((r) => r.json()),
    fetch('/api/overview').then((r) => r.json()),
    fetch('/api/models').then((r) => r.json()),
    fetch('/api/feature-metadata').then((r) => r.json()),
  ]);

  state.user = me.user;
  state.overview = ov;
  state.models = mod;
  state.meta = meta;

  renderAuthUI();
  renderOverview();
  renderAnalysis();
  renderMlLab();
  if (state.user) loadHistory();

  const clSelect = document.getElementById('filterCluster');
  mod.phenotypes.profiles.forEach((p) => {
    clSelect.appendChild(el('option', { value: String(p.cluster_id) }, [p.name]));
  });

  fillPredictForm(getMedianDefaults());
  const formEl = document.getElementById('predictForm');
  const syncBmiFromWeightHeight = () => {
    const w = parseFloat(formEl.elements['weight_kg']?.value);
    const h = parseFloat(formEl.elements['height_cm']?.value);
    if (!Number.isNaN(w) && !Number.isNaN(h) && h > 0) {
      formEl.elements['bmi'].value = (w / ((h / 100) ** 2)).toFixed(1);
    }
  };
  formEl.elements['weight_kg']?.addEventListener('input', syncBmiFromWeightHeight);
  formEl.elements['height_cm']?.addEventListener('input', syncBmiFromWeightHeight);
  formEl.addEventListener('submit', (e) => runPrediction(e, true));
  document.getElementById('btnPresetMedian').addEventListener('click', () => {
    fillPredictForm(getMedianDefaults());
    runPrediction(null, false);
  });
  document.getElementById('btnPresetHealthy').addEventListener('click', () => {
    const healthy = {};
    for (const [k, v] of Object.entries(state.meta.features)) healthy[k] = v.healthy_median;
    healthy.dpq_fatigue = 0; healthy.dpq_depressed_mood = 0; healthy.dpq_anhedonia = 0;
    healthy.phq9_non_sleep_score = 0; healthy.bmi = 23.0; healthy.sbp_mean = 114; healthy.dbp_mean = 72;
    healthy.act_social_jetlag_mins = 15; healthy.paq_moderate_mins_wk = 210; healthy.sedentary_mins_day = 300;
    healthy.diet_caffeine_mg = 80;
    fillPredictForm(healthy);
    runPrediction(null, false);
  });
  document.getElementById('btnPresetHighRisk').addEventListener('click', () => {
    const hr = getMedianDefaults();
    hr.age = 54; hr.bmi = 35.8; hr.waist_cm = 116; hr.sbp_mean = 144; hr.dbp_mean = 90;
    hr.dpq_fatigue = 3; hr.dpq_depressed_mood = 2; hr.dpq_anhedonia = 2; hr.phq9_non_sleep_score = 12;
    hr.sedentary_mins_day = 660; hr.paq_vigorous_mins_wk = 0; hr.paq_moderate_mins_wk = 30;
    hr.diet_caffeine_mg = 380; hr.act_sleep_hours_mean = 5.4; hr.act_social_jetlag_mins = 95;
    hr.total_screen_hours_day = 7;
    fillPredictForm(hr);
    runPrediction(null, false);
  });
  runPrediction(null, false);

  document.getElementById('btnApplyFilter').addEventListener('click', () => { state.cohortPage = 1; loadCohort(); });
  document.getElementById('btnPrevPage').addEventListener('click', () => {
    if (state.cohortPage > 1) { state.cohortPage--; loadCohort(); }
  });
  document.getElementById('btnNextPage').addEventListener('click', () => {
    if (state.cohortPage < state.cohortTotalPages) { state.cohortPage++; loadCohort(); }
  });
  loadCohort();

  document.getElementById('btnDownloadTemplate').addEventListener('click', () => {
    const cols = ['age','female','bmi','waist_cm','sbp_mean','dbp_mean','pulse_bpm','dpq_fatigue','dpq_depressed_mood','phq9_non_sleep_score','act_sleep_hours_mean','act_social_jetlag_mins','paq_moderate_mins_wk','sedentary_mins_day','diet_caffeine_mg','diet_alcohol_g'];
    const row1 = cols.map((c) => state.meta.features[c]?.median ?? 0).join(',');
    const blob = new Blob([cols.join(',') + '\n' + row1 + '\n'], { type: 'text/csv' });
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = 'sleep_batch_template.csv';
    a.click();
  });

  document.getElementById('btnRunBatch').addEventListener('click', async () => {
    const fileInput = document.getElementById('batchFileInput');
    const status = document.getElementById('batchStatus');
    if (!fileInput.files.length) { status.textContent = 'Please select a CSV file first.'; return; }
    status.textContent = 'Scoring batch across all 4 ML models...';
    const fd = new FormData();
    fd.append('file', fileInput.files[0]);
    const resp = await fetch('/api/predict-batch', { method: 'POST', body: fd });
    if (!resp.ok) { status.textContent = 'Error scoring CSV.'; return; }
    const blob = await resp.blob();
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = 'sleep_predictions.csv';
    a.click();
    status.textContent = 'Done! Downloaded sleep_predictions.csv.';
  });
}

init();
