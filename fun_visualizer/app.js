const modes = ["baseline", "easy", "hard"];
const metrics = [
  { key: "recall10", label: "Recall@10" },
  { key: "ndcg10", label: "NDCG@10" },
  { key: "mrr", label: "MRR" },
];

const modelOrder = [
  "lightgbm_ranker",
  "hist_gradient_boosting",
  "mlp_reranker",
  "extra_trees_ranking",
  "pairwise_logistic_ranker",
  "structural_heuristic",
];

const displayNames = {
  lightgbm_ranker: "LightGBM LambdaRank",
  hist_gradient_boosting: "HistGradientBoosting",
  mlp_reranker: "MLP reranker",
  extra_trees_ranking: "ExtraTrees",
  pairwise_logistic_ranker: "Pairwise logistic",
  structural_heuristic: "Structural heuristic",
  lightgbm_conservative: "Regularized LightGBM",
  lightgbm_source_normalized: "LightGBM + source norm",
  lightgbm_conservative_source_normalized: "Reg. LightGBM + source norm",
  lightgbm_more_hard_negatives: "LightGBM + more hard negatives",
};

const colors = {
  lightgbm_ranker: "#54a8ff",
  hist_gradient_boosting: "#43d88f",
  mlp_reranker: "#e879f9",
  extra_trees_ranking: "#ffae45",
  pairwise_logistic_ranker: "#40d8e8",
  structural_heuristic: "#ffd166",
};

const candidateMix = {
  baseline: {
    label: "Baseline mode mix",
    purpose: "Random candidates create a clean sanity check: can the model avoid obviously unrelated non-follows?",
    parts: [
      { name: "random", value: 100, color: "#54a8ff" },
      { name: "popular", value: 0, color: "#ffae45" },
      { name: "same-feed", value: 0, color: "#43d88f" },
      { name: "two-hop", value: 0, color: "#e879f9" },
    ],
  },
  easy: {
    label: "Easy mode mix",
    purpose: "A middle setting: mostly random candidates with a small dose of plausible accounts.",
    parts: [
      { name: "random", value: 60, color: "#54a8ff" },
      { name: "popular", value: 20, color: "#ffae45" },
      { name: "same-feed", value: 15, color: "#43d88f" },
      { name: "two-hop", value: 5, color: "#e879f9" },
    ],
  },
  hard: {
    label: "Hard mode mix",
    purpose: "The final test: most candidates are plausible near-misses, so the ranker must make finer distinctions.",
    parts: [
      { name: "random", value: 10, color: "#54a8ff" },
      { name: "popular", value: 15, color: "#ffae45" },
      { name: "same-feed", value: 25, color: "#43d88f" },
      { name: "two-hop", value: 50, color: "#e879f9" },
    ],
  },
};

const rows = [
  { mode: "baseline", run: "extra_trees_ranking", title: "ExtraTrees Ranking Baseline", description: "Tree ensemble classifier trained on source-level hard candidate lists.", recall10: 0.852064, ndcg10: 0.670195, mrr: 0.631529, recall5: 0.730949, recall20: 0.950164 },
  { mode: "easy", run: "extra_trees_ranking", title: "ExtraTrees Ranking Baseline", description: "Tree ensemble classifier trained on source-level hard candidate lists.", recall10: 0.83447, ndcg10: 0.616804, mrr: 0.565815, recall5: 0.716083, recall20: 0.954593 },
  { mode: "hard", run: "extra_trees_ranking", title: "ExtraTrees Ranking Baseline", description: "Tree ensemble classifier trained on source-level hard candidate lists.", recall10: 0.686359, ndcg10: 0.409557, mrr: 0.352593, recall5: 0.476921, recall20: 0.875984 },
  { mode: "baseline", run: "hist_gradient_boosting", title: "HistGradientBoosting Baseline", description: "Scikit-learn histogram gradient boosting classifier over the same temporal pair features.", recall10: 0.874187, ndcg10: 0.642174, mrr: 0.585104, recall5: 0.753211, recall20: 0.950927 },
  { mode: "easy", run: "hist_gradient_boosting", title: "HistGradientBoosting Baseline", description: "Scikit-learn histogram gradient boosting classifier over the same temporal pair features.", recall10: 0.856972, ndcg10: 0.610409, mrr: 0.549799, recall5: 0.721581, recall20: 0.956161 },
  { mode: "hard", run: "hist_gradient_boosting", title: "HistGradientBoosting Baseline", description: "Scikit-learn histogram gradient boosting classifier over the same temporal pair features.", recall10: 0.720766, ndcg10: 0.46016, mrr: 0.407984, recall5: 0.538765, recall20: 0.891676 },
  { mode: "baseline", run: "lightgbm_ranker", title: "LightGBM LambdaRank", description: "LambdaRank trained directly on source-level candidate groups.", recall10: 0.849172, ndcg10: 0.606457, mrr: 0.547748, recall5: 0.698211, recall20: 0.94407 },
  { mode: "easy", run: "lightgbm_ranker", title: "LightGBM LambdaRank", description: "LambdaRank trained directly on source-level candidate groups.", recall10: 0.836722, ndcg10: 0.581053, mrr: 0.517441, recall5: 0.706826, recall20: 0.946625 },
  { mode: "hard", run: "lightgbm_ranker", title: "LightGBM LambdaRank", description: "LambdaRank trained directly on source-level candidate groups.", recall10: 0.725643, ndcg10: 0.456864, mrr: 0.400267, recall5: 0.534074, recall20: 0.901181 },
  { mode: "baseline", run: "mlp_reranker", title: "Neural MLP Reranker", description: "Small neural reranker over the same structural, temporal, feed, metadata, and embedding features.", recall10: 0.829027, ndcg10: 0.57131, mrr: 0.509896, recall5: 0.662059, recall20: 0.935801 },
  { mode: "easy", run: "mlp_reranker", title: "Neural MLP Reranker", description: "Small neural reranker over the same structural, temporal, feed, metadata, and embedding features.", recall10: 0.806264, ndcg10: 0.523223, mrr: 0.454578, recall5: 0.637841, recall20: 0.929309 },
  { mode: "hard", run: "mlp_reranker", title: "Neural MLP Reranker", description: "Small neural reranker over the same structural, temporal, feed, metadata, and embedding features.", recall10: 0.702463, ndcg10: 0.424044, mrr: 0.366848, recall5: 0.498997, recall20: 0.889348 },
  { mode: "baseline", run: "pairwise_logistic_ranker", title: "Pairwise Logistic Ranker", description: "Pairwise linear ranker trained on positive-minus-negative feature differences within each source group.", recall10: 0.836703, ndcg10: 0.604469, mrr: 0.547904, recall5: 0.698073, recall20: 0.93493 },
  { mode: "easy", run: "pairwise_logistic_ranker", title: "Pairwise Logistic Ranker", description: "Pairwise linear ranker trained on positive-minus-negative feature differences within each source group.", recall10: 0.822012, ndcg10: 0.556931, mrr: 0.489692, recall5: 0.671396, recall20: 0.927315 },
  { mode: "hard", run: "pairwise_logistic_ranker", title: "Pairwise Logistic Ranker", description: "Pairwise linear ranker trained on positive-minus-negative feature differences within each source group.", recall10: 0.681922, ndcg10: 0.393937, mrr: 0.32944, recall5: 0.467279, recall20: 0.863498 },
  { mode: "baseline", run: "structural_heuristic", title: "Structural Heuristic", description: "No-learning baseline combining common-neighbor, path-count, recency, popularity, reverse-follow, and feed-overlap signals.", recall10: 0.931719, ndcg10: 0.810992, mrr: 0.78218, recall5: 0.881792, recall20: 0.965377 },
  { mode: "easy", run: "structural_heuristic", title: "Structural Heuristic", description: "No-learning baseline combining common-neighbor, path-count, recency, popularity, reverse-follow, and feed-overlap signals.", recall10: 0.866797, ndcg10: 0.60623, mrr: 0.53502, recall5: 0.742004, recall20: 0.942158 },
  { mode: "hard", run: "structural_heuristic", title: "Structural Heuristic", description: "No-learning baseline combining common-neighbor, path-count, recency, popularity, reverse-follow, and feed-overlap signals.", recall10: 0.5425, ndcg10: 0.29468, mrr: 0.247627, recall5: 0.348386, recall20: 0.769057 },
];

const features = [
  ["v_posts", 1049],
  ["last_in_days_v", 1049],
  ["v_followers", 965],
  ["svd_transition_cosine", 892],
  ["v_follows", 861],
  ["svd_transition_reverse_cosine", 763],
  ["out_deg_v", 759],
  ["recent_in_30_v", 681],
  ["in_deg_v", 667],
  ["u_posts", 662],
  ["svd_undirected_cosine", 648],
  ["svd_transition_reverse_dot", 641],
  ["length3_uv", 628],
  ["svd_directed_cosine", 627],
  ["svd_transition_dot", 615],
];

let selectedMode = "hard";
let selectedMetric = "recall10";
let selectedModel = "lightgbm_ranker";

function fmt(value) {
  return value.toFixed(3);
}

function percent(value) {
  return `${Math.round(value * 100)}%`;
}

function rowFor(run, mode) {
  return rows.find((row) => row.run === run && row.mode === mode);
}

function mainRows(mode = selectedMode) {
  return modelOrder.map((run) => rowFor(run, mode)).filter(Boolean);
}

function renderButtons() {
  const modeBox = document.getElementById("mode-buttons");
  modeBox.innerHTML = "";
  modes.forEach((mode) => {
    const button = document.createElement("button");
    button.textContent = mode;
    button.className = mode === selectedMode ? "active" : "";
    button.addEventListener("click", () => {
      selectedMode = mode;
      render();
    });
    modeBox.appendChild(button);
  });

  const metricBox = document.getElementById("metric-buttons");
  metricBox.innerHTML = "";
  metrics.forEach((metric) => {
    const button = document.createElement("button");
    button.textContent = metric.label;
    button.className = metric.key === selectedMetric ? "active" : "";
    button.addEventListener("click", () => {
      selectedMetric = metric.key;
      render();
    });
    metricBox.appendChild(button);
  });
}

function renderHero() {
  const lightgbmHard = rowFor("lightgbm_ranker", "hard");
  const hardRows = mainRows("hard");
  const bestHard = hardRows.reduce((best, row) => (row.recall10 > best.recall10 ? row : best), hardRows[0]);
  const structuralDrop = rowFor("structural_heuristic", "baseline").recall10 - rowFor("structural_heuristic", "hard").recall10;
  const stats = [
    ["50", "sampled non-edge candidates per source"],
    [percent(lightgbmHard.recall10), "plain LightGBM Recall@10 on hard candidates"],
    [displayNames[bestHard.run], "best main model on hard Recall@10"],
    [percent(structuralDrop), "structural heuristic drop from baseline to hard"],
  ];

  document.getElementById("hero-stats").innerHTML = stats
    .map(([value, label]) => `<div class="stat-card"><span class="stat-label">${label}</span><span class="stat-value">${value}</span></div>`)
    .join("");
}

function renderBars() {
  const metricLabel = metrics.find((metric) => metric.key === selectedMetric).label;
  document.getElementById("bar-title").textContent = `${metricLabel} on ${selectedMode} candidates`;

  const data = mainRows().sort((a, b) => b[selectedMetric] - a[selectedMetric]);
  const best = data[0];
  document.getElementById("best-pill").textContent = `${displayNames[best.run]} ${fmt(best[selectedMetric])}`;

  const chart = document.getElementById("bar-chart");
  chart.innerHTML = "";

  data.forEach((row) => {
    const bar = document.createElement("div");
    bar.className = `bar-row ${row.run === selectedModel ? "selected" : ""}`;
    bar.addEventListener("click", () => {
      selectedModel = row.run;
      renderSpotlight();
      renderBars();
      renderLineChart();
    });

    const color = colors[row.run] || "#54a8ff";
    bar.innerHTML = `
      <div class="bar-label" title="${displayNames[row.run]}">${displayNames[row.run]}</div>
      <div class="bar-track"><div class="bar-fill" style="width:${row[selectedMetric] * 100}%; background:linear-gradient(90deg, ${color}, #43d88f)"></div></div>
      <div class="bar-value">${fmt(row[selectedMetric])}</div>
    `;
    chart.appendChild(bar);
  });
}

function renderMix() {
  const mix = candidateMix[selectedMode];
  document.getElementById("mix-title").textContent = mix.label;

  const stack = document.getElementById("mix-stack");
  stack.innerHTML = mix.parts
    .filter((part) => part.value > 0)
    .map((part) => `<div class="mix-segment" style="width:${part.value}%; background:${part.color}" title="${part.name}: ${part.value}%"></div>`)
    .join("");

  const chips = mix.parts
    .filter((part) => part.value > 0)
    .map((part) => `<div class="mix-chip"><span>${part.name}</span><strong>${part.value}%</strong></div>`)
    .join("");
  document.getElementById("mode-copy").innerHTML = chips + `<div class="mix-chip" style="grid-column:1/-1"><span>${mix.purpose}</span></div>`;

  const cloud = document.getElementById("candidate-cloud");
  cloud.innerHTML = "";
  const dots = [];
  mix.parts.forEach((part) => {
    const count = Math.round(part.value / 2);
    for (let i = 0; i < count; i += 1) dots.push(part);
  });

  dots.forEach((part, index) => {
    const dot = document.createElement("span");
    dot.className = "candidate-dot";
    dot.style.background = part.color;
    dot.style.color = part.color;
    const base = part.name === "random" ? 16 : part.name === "popular" ? 48 : part.name === "same-feed" ? 65 : 78;
    const jitter = Math.sin(index * 9.17) * 14;
    const y = 14 + ((index * 31) % 186);
    const x = Math.max(5, Math.min(92, base + jitter));
    dot.style.left = `${x}%`;
    dot.style.top = `${y}px`;
    dot.style.transform = `scale(${part.name === "two-hop" ? 1.18 : 1})`;
    cloud.appendChild(dot);
  });
}

function renderLineChart() {
  const svg = document.getElementById("line-chart");
  svg.innerHTML = "";
  const width = 760;
  const height = 390;
  const pad = { left: 56, right: 18, top: 18, bottom: 58 };
  const xFor = (i) => pad.left + i * ((width - pad.left - pad.right) / 2);
  const yFor = (v) => pad.top + (1 - (v - 0.5) / 0.46) * (height - pad.top - pad.bottom);

  [0.6, 0.7, 0.8, 0.9].forEach((tick) => {
    svg.insertAdjacentHTML("beforeend", `<line class="grid-line" x1="${pad.left}" x2="${width - pad.right}" y1="${yFor(tick)}" y2="${yFor(tick)}"></line>`);
    svg.insertAdjacentHTML("beforeend", `<text class="axis-label" x="12" y="${yFor(tick) + 4}">${tick.toFixed(1)}</text>`);
  });
  modes.forEach((mode, i) => {
    svg.insertAdjacentHTML("beforeend", `<text class="axis-label" text-anchor="middle" x="${xFor(i)}" y="${height - 22}">${mode}</text>`);
  });

  svg.insertAdjacentHTML("beforeend", `<line class="axis-line" x1="${pad.left}" x2="${width - pad.right}" y1="${height - pad.bottom}" y2="${height - pad.bottom}"></line>`);
  svg.insertAdjacentHTML("beforeend", `<line class="axis-line" x1="${pad.left}" x2="${pad.left}" y1="${pad.top}" y2="${height - pad.bottom}"></line>`);

  modelOrder.forEach((run) => {
    const points = modes.map((mode, i) => [xFor(i), yFor(rowFor(run, mode).recall10)]);
    const d = points.map((point, i) => `${i === 0 ? "M" : "L"}${point[0]},${point[1]}`).join(" ");
    const opacity = run === selectedModel ? 1 : 0.42;
    const strokeWidth = run === selectedModel ? 5 : 2.5;
    svg.insertAdjacentHTML("beforeend", `<path class="line-path" d="${d}" stroke="${colors[run]}" stroke-width="${strokeWidth}" opacity="${opacity}"></path>`);
    points.forEach(([x, y]) => {
      svg.insertAdjacentHTML("beforeend", `<circle class="point" cx="${x}" cy="${y}" r="${run === selectedModel ? 6 : 4}" fill="${colors[run]}" opacity="${opacity}"></circle>`);
    });
  });
}

function heatColor(value) {
  const min = 0.29;
  const max = 0.82;
  const t = Math.max(0, Math.min(1, (value - min) / (max - min)));
  const r = Math.round(84 + (67 - 84) * t);
  const g = Math.round(168 + (216 - 168) * t);
  const b = Math.round(255 + (143 - 255) * t);
  return `rgb(${r}, ${g}, ${b})`;
}

function renderHeatmap() {
  const heatmap = document.getElementById("heatmap");
  heatmap.innerHTML = `<div></div>${modes.map((mode) => `<div class="heat-header">${mode}</div>`).join("")}`;

  modelOrder.forEach((run) => {
    heatmap.insertAdjacentHTML("beforeend", `<div class="heat-model">${displayNames[run]}</div>`);
    modes.forEach((mode) => {
      const value = rowFor(run, mode).ndcg10;
      heatmap.insertAdjacentHTML("beforeend", `<div class="heat-cell" style="background:${heatColor(value)}">${fmt(value)}</div>`);
    });
  });
}

function renderSpotlight() {
  const selected = rowFor(selectedModel, selectedMode);
  document.getElementById("spotlight-title").textContent = displayNames[selectedModel];
  document.getElementById("spotlight-copy").textContent = selected.description;

  const values = [
    ["Baseline", rowFor(selectedModel, "baseline").recall10],
    ["Easy", rowFor(selectedModel, "easy").recall10],
    ["Hard", rowFor(selectedModel, "hard").recall10],
  ];

  document.getElementById("spotlight-metrics").innerHTML = values
    .map(([label, value]) => `<div class="mini-card"><span class="mini-label">${label} Recall@10</span><span class="mini-value">${fmt(value)}</span></div>`)
    .join("");
}

function renderFeatures() {
  const max = Math.max(...features.map(([, value]) => value));
  document.getElementById("feature-bars").innerHTML = features
    .map(([name, value]) => `
      <div class="feature-row">
        <div class="feature-name" title="${name}">${name}</div>
        <div class="feature-track"><div class="feature-fill" style="width:${(value / max) * 100}%"></div></div>
        <div class="feature-value">${value}</div>
      </div>
    `)
    .join("");
}

function render() {
  renderButtons();
  renderHero();
  renderBars();
  renderMix();
  renderLineChart();
  renderHeatmap();
  renderSpotlight();
  renderFeatures();
}

function animateBackground() {
  const canvas = document.getElementById("network-bg");
  const ctx = canvas.getContext("2d");
  let nodes = [];

  function resize() {
    canvas.width = window.innerWidth * devicePixelRatio;
    canvas.height = window.innerHeight * devicePixelRatio;
    canvas.style.width = `${window.innerWidth}px`;
    canvas.style.height = `${window.innerHeight}px`;
    ctx.setTransform(devicePixelRatio, 0, 0, devicePixelRatio, 0, 0);
    nodes = Array.from({ length: Math.min(90, Math.floor(window.innerWidth / 16)) }, (_, i) => ({
      x: Math.random() * window.innerWidth,
      y: Math.random() * window.innerHeight,
      vx: Math.sin(i * 4.1) * 0.18,
      vy: Math.cos(i * 3.2) * 0.18,
      r: 1.2 + Math.random() * 2.2,
    }));
  }

  function frame() {
    ctx.clearRect(0, 0, window.innerWidth, window.innerHeight);
    nodes.forEach((node) => {
      node.x += node.vx;
      node.y += node.vy;
      if (node.x < -20) node.x = window.innerWidth + 20;
      if (node.x > window.innerWidth + 20) node.x = -20;
      if (node.y < -20) node.y = window.innerHeight + 20;
      if (node.y > window.innerHeight + 20) node.y = -20;
    });

    for (let i = 0; i < nodes.length; i += 1) {
      for (let j = i + 1; j < nodes.length; j += 1) {
        const a = nodes[i];
        const b = nodes[j];
        const dx = a.x - b.x;
        const dy = a.y - b.y;
        const distance = Math.sqrt(dx * dx + dy * dy);
        if (distance < 145) {
          ctx.strokeStyle = `rgba(84, 168, 255, ${0.12 * (1 - distance / 145)})`;
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.moveTo(a.x, a.y);
          ctx.lineTo(b.x, b.y);
          ctx.stroke();
        }
      }
    }

    nodes.forEach((node, i) => {
      ctx.fillStyle = i % 7 === 0 ? "rgba(67, 216, 143, 0.72)" : "rgba(180, 211, 255, 0.62)";
      ctx.beginPath();
      ctx.arc(node.x, node.y, node.r, 0, Math.PI * 2);
      ctx.fill();
    });

    requestAnimationFrame(frame);
  }

  window.addEventListener("resize", resize);
  resize();
  frame();
}

render();
animateBackground();

