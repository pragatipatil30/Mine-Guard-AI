
import { useEffect, useMemo, useRef, useState } from "react";
import "./App.css";

const API = (import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:5000").replace(/\/+$/, "");

// These IDs are matched to the saved Colab report filenames and backend profile metadata.
const EXPERIMENT_PROFILE_IDS = {
  NEW_PROFILES_SAND_0_GRAD_KANISTER_LIEG_PLUS_0CM:
    "canister_sand/NEW_PROFILES_SAND_0_GRAD_KANISTER_LIEG_PLUS_0CM",
  NEW_PROFILES_SAND_0_GRAD_KANISTER_LIEG_PLUS_7CM:
    "canister_sand/NEW_PROFILES_SAND_0_GRAD_KANISTER_LIEG_PLUS_7CM",
  NEW_PROFILES_SAND_0_GRAD_KANISTER_LIEG_PLUS_16CM:
    "canister_sand/NEW_PROFILES_SAND_0_GRAD_KANISTER_LIEG_PLUS_16CM",
};

const fmt = (value, digits = 2) =>
  Number.isFinite(Number(value)) ? Number(value).toFixed(digits) : "â€”";

const isValidDistanceRange = (range) =>
  Array.isArray(range) &&
  range.length === 2 &&
  range.every((value) => typeof value === "number" && Number.isFinite(value)) &&
  range[0] < range[1];

function featureLabel(value) {
  if (typeof value === "string") return value.replaceAll("_", " ");
  if (value && typeof value === "object") {
    return String(
      value.name || value.feature || value.feature_name || "Signal feature"
    ).replaceAll("_", " ");
  }
  return "Signal feature";
}

function Icon({ name, size = 18 }) {
  const p = {
    width: size,
    height: size,
    viewBox: "0 0 24 24",
    fill: "none",
    stroke: "currentColor",
    strokeWidth: 1.7,
    strokeLinecap: "round",
    strokeLinejoin: "round",
    "aria-hidden": true,
  };

  if (name === "radar")
    return <svg {...p}><circle cx="12" cy="12" r="8"/><circle cx="12" cy="12" r="3"/><path d="M12 4v3m0 10v3M4 12h3m10 0h3m-8-1 5-5"/></svg>;

  if (name === "wave")
    return <svg {...p}><path d="M2 12h3l2-6 4 12 3-9 2 6 2-3h4"/></svg>;

  if (name === "layers")
    return <svg {...p}><path d="m12 3 9 5-9 5-9-5 9-5Zm-9 9 9 5 9-5m-18 4 9 5 9-5"/></svg>;

  if (name === "clock")
    return <svg {...p}><circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/></svg>;

  return <svg {...p}><circle cx="12" cy="12" r="9"/><path d="M12 11v5m0-8h.01"/></svg>;
}

function Radargram({
  title,
  subtitle,
  matrix,
  distance,
  time,
  original,
  candidateDistanceRange,
  anomalyTraces = [],
}) {
  const ref = useRef(null);

  useEffect(() => {
    const canvas = ref.current;

    if (!canvas || !matrix?.length || !distance?.length || !time?.length)
      return;

    const ctx = canvas.getContext("2d");
    const w = canvas.width;
    const h = canvas.height;

    const plot = {
      l: 57,
      r: w - 14,
      t: 15,
      b: h - 39,
    };

    const pw = plot.r - plot.l;
    const ph = plot.b - plot.t;

    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = "#142235";
    ctx.fillRect(plot.l, plot.t, pw, ph);

    const traces = matrix.length;
    const samples = matrix[0].length;

    let limit = 1;

    if (original) {
      limit = 0;

      for (const row of matrix) {
        for (const val of row) {
          limit = Math.max(limit, Math.abs(val));
        }
      }

      limit ||= 1;
    }

    const bitmap = document.createElement("canvas");
    bitmap.width = traces;
    bitmap.height = samples;

    const bctx = bitmap.getContext("2d");
    const pixels = bctx.createImageData(traces, samples);

    for (let tr = 0; tr < traces; tr++) {
      for (let sm = 0; sm < samples; sm++) {
        const v = Math.max(-1, Math.min(1, matrix[tr][sm] / limit));
        const o = (sm * traces + tr) * 4;

        const target =
          v < 0 ? [138, 180, 248] : [85, 214, 190];

        const base = [27, 41, 59];
        const strength = Math.abs(v);

        pixels.data[o] = Math.round(
          base[0] + (target[0] - base[0]) * strength
        );

        pixels.data[o + 1] = Math.round(
          base[1] + (target[1] - base[1]) * strength
        );

        pixels.data[o + 2] = Math.round(
          base[2] + (target[2] - base[2]) * strength
        );

        pixels.data[o + 3] = 255;
      }
    }

    bctx.putImageData(pixels, 0, 0);

    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(bitmap, plot.l, plot.t, pw, ph);

    const xmin = Number(distance[0]);
    const xmax = Number(distance.at(-1));
    const span = xmax - xmin || 1;

    if (isValidDistanceRange(candidateDistanceRange)) {
      const bx1 = plot.l + ((candidateDistanceRange[0] - xmin) / span) * pw;
      const bx2 = plot.l + ((candidateDistanceRange[1] - xmin) / span) * pw;

      ctx.fillStyle = "rgba(85,214,190,.10)";
      ctx.fillRect(bx1, plot.t, bx2 - bx1, ph);

      ctx.strokeStyle = "rgba(85,214,190,.78)";
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.moveTo(bx1, plot.t);
      ctx.lineTo(bx1, plot.b);
      ctx.moveTo(bx2, plot.t);
      ctx.lineTo(bx2, plot.b);
      ctx.stroke();
      ctx.setLineDash([]);
    }

    // Highlight the five highest-ranked traces.
    const highlighted = anomalyTraces.slice(0, 5);

    highlighted.forEach((trace, index) => {
      const traceNumber = Number(trace.trace_number);

      if (!Number.isFinite(traceNumber) || traceNumber < 1 || traceNumber > traces)
        return;

      const x = plot.l + ((traceNumber - 0.5) / traces) * pw;

      ctx.save();
      ctx.strokeStyle = index === 0 ? "#f0c681" : "#f4f7fb";
      ctx.lineWidth = index === 0 ? 2.5 : 1.5;
      ctx.setLineDash(index === 0 ? [] : [4, 4]);

      ctx.beginPath();
      ctx.moveTo(x, plot.t);
      ctx.lineTo(x, plot.b);
      ctx.stroke();

      ctx.fillStyle = index === 0 ? "#f0c681" : "#f4f7fb";
      ctx.font = "bold 10px system-ui";
      ctx.textAlign = "center";
      ctx.fillText(String(traceNumber), x, plot.t + 12);
      ctx.restore();
    });

    ctx.font = "11px system-ui";
    ctx.fillStyle = "#a9bbcf";
    ctx.strokeStyle = "rgba(170,195,220,.14)";

    for (let i = 0; i <= 4; i++) {
      const f = i / 4;
      const x = plot.l + f * pw;
      const y = plot.t + f * ph;

      ctx.beginPath();
      ctx.moveTo(x, plot.t);
      ctx.lineTo(x, plot.b);
      ctx.stroke();

      ctx.textAlign = "center";
      ctx.fillText((xmin + f * span).toFixed(1), x, h - 19);

      ctx.beginPath();
      ctx.moveTo(plot.l, y);
      ctx.lineTo(plot.r, y);
      ctx.stroke();

      ctx.textAlign = "right";
      ctx.fillText(
        (
          Number(time[0]) +
          f * (Number(time.at(-1)) - Number(time[0]))
        ).toFixed(0),
        plot.l - 8,
        y + 4
      );
    }

    ctx.strokeStyle = "#50647d";
    ctx.strokeRect(plot.l, plot.t, pw, ph);

    ctx.fillStyle = "#a9bbcf";
    ctx.textAlign = "center";
    ctx.fillText(
      "Distance along profile (m)",
      plot.l + pw / 2,
      h - 3
    );

    ctx.save();
    ctx.translate(13, plot.t + ph / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText("Two-way time (ns)", 0, 0);
    ctx.restore();
  }, [matrix, distance, time, original, candidateDistanceRange, anomalyTraces]);

  return (
    <article className="panel radar-panel">
      <div className="panel-heading">
        <div>
          <p className="eyebrow">{subtitle}</p>
          <h3>{title}</h3>
        </div>

        <span className={`amplitude-chip ${original ? "" : "processed"}`}>
          {original ? "Raw amplitude" : "Normalized Â· Â±1"}
        </span>
      </div>

      <div className="heatmap-wrap">
        <canvas
          ref={ref}
          width="900"
          height="330"
          role="img"
          aria-label={`${title} radargram heatmap`}
        />
      </div>

      <div className="heatmap-legend">
        <span>âˆ’{original ? "max" : "1"}</span>
        <i className="diverging-scale" />
        <span>+{original ? "max" : "1"}</span>

        <span className="legend-region">
          <i /> anomaly study region
        </span>
      </div>

      {anomalyTraces.length > 0 && (
        <div className="trace-highlight-note">
          <span className="highlight-dot" />
          Top-ranked traces highlighted:{" "}
          {anomalyTraces
            .slice(0, 5)
            .map((trace) => trace.trace_number)
            .join(", ")}
        </div>
      )}
    </article>
  );
}

function RmsChart({ rms, anomaly }) {
  const ref = useRef(null);

  useEffect(() => {
    const canvas = ref.current;

    if (!canvas || !rms?.distance?.length) return;

    const ctx = canvas.getContext("2d");
    const w = canvas.width;
    const h = canvas.height;

    const l = 55;
    const r = w - 15;
    const top = 20;
    const rh = 66;
    const gap = 29;

    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = "#142235";
    ctx.fillRect(0, 0, w, h);

    const xmin = Number(rms.distance[0]);
    const xmax = Number(rms.distance.at(-1));

    const x = (d) =>
      l + ((d - xmin) / (xmax - xmin || 1)) * (r - l);

    [
      {
        key: "original",
        title: "Original signal RMS",
        color: "#f0ae8a",
      },
      {
        key: "background_removed",
        title: "Background-removed RMS",
        color: "#55d6be",
      },
    ].forEach((series, row) => {
      const yt = top + row * (rh + gap);
      const yb = yt + rh;
      const values = rms[series.key];
      const vmax = Math.max(...values, 1e-12);

      const candidateRange = anomaly?.distance_range_m;

      ctx.fillStyle = "#a9bbcf";
      ctx.font = "11px system-ui";
      ctx.textAlign = "left";
      ctx.fillText(series.title, l, yt - 6);

      if (isValidDistanceRange(candidateRange)) {
        const x1 = x(candidateRange[0]);
        const x2 = x(candidateRange[1]);
        ctx.fillStyle = "rgba(85,214,190,.10)";
        ctx.fillRect(x1, yt, x2 - x1, rh);
      }

      ctx.strokeStyle = "rgba(170,195,220,.13)";

      for (let t = 0; t <= 4; t++) {
        const gx = l + (t / 4) * (r - l);

        ctx.beginPath();
        ctx.moveTo(gx, yt);
        ctx.lineTo(gx, yb);
        ctx.stroke();
      }

      ctx.strokeStyle = series.color;
      ctx.lineWidth = 2;
      ctx.beginPath();

      values.forEach((v, i) => {
        const px = x(Number(rms.distance[i]));
        const py = yb - (Number(v) / vmax) * (rh - 5);

        if (!i) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });

      ctx.stroke();
      ctx.strokeStyle = "#50647d";
      ctx.strokeRect(l, yt, r - l, rh);
    });

    ctx.fillStyle = "#a9bbcf";
    ctx.font = "11px system-ui";
    ctx.textAlign = "center";

    for (let t = 0; t <= 4; t++) {
      const d = xmin + (t / 4) * (xmax - xmin);
      ctx.fillText(d.toFixed(1), x(d), h - 7);
    }
  }, [rms, anomaly]);

  return (
    <canvas
      ref={ref}
      className="rms-canvas"
      width="900"
      height="220"
      role="img"
      aria-label="Per-trace RMS chart for original and background-removed signals"
    />
  );
}

function App() {
  const [profiles, setProfiles] = useState([]);
  const [selectedId, setSelectedId] = useState("0");
  const [analysis, setAnalysis] = useState(null);

  const [anomalyData, setAnomalyData] = useState(null);
  const [anomalyLoading, setAnomalyLoading] = useState(true);
  const [anomalyError, setAnomalyError] = useState("");
  const [pcaComponents, setPcaComponents] = useState(2);
  const [experimentData, setExperimentData] = useState(null);
  const [experimentLoading, setExperimentLoading] = useState(true);
  const [experimentError, setExperimentError] = useState("");
  const [experimentRetry, setExperimentRetry] = useState(0);
  const [showAllExperimentRanks, setShowAllExperimentRanks] = useState(false);

  const [profilesLoading, setProfilesLoading] = useState(true);
  const [analysisLoading, setAnalysisLoading] = useState(true);
  const [apiStatus, setApiStatus] = useState("checking");
  const [error, setError] = useState("");
  const [retryCount, setRetryCount] = useState(0);

  useEffect(() => {
    const c = new AbortController();

    fetch(`${API}/api/health`, { signal: c.signal })
      .then((r) => {
        if (!r.ok) throw Error();
        return r.json();
      })
      .then(() => setApiStatus("online"))
      .catch((e) => {
        if (e.name !== "AbortError") setApiStatus("offline");
      });

    fetch(`${API}/api/profiles`, { signal: c.signal })
      .then(async (r) => {
        if (!r.ok) throw Error("Could not load profiles");
        return r.json();
      })
      .then((d) => {
        setProfiles(d.profiles || []);
        setProfilesLoading(false);
      })
      .catch((e) => {
        if (e.name !== "AbortError") {
          setError(e.message || "Could not connect to the research API.");
          setProfilesLoading(false);
        }
      });

    return () => c.abort();
  }, [retryCount]);

  useEffect(() => {
    if (!selectedId) return undefined;

    const c = new AbortController();

    setAnalysisLoading(true);

    fetch(`${API}/api/analyze?profile=${encodeURIComponent(selectedId)}`, {
      signal: c.signal,
    })
      .then(async (r) => {
        const d = await r.json();

        if (!r.ok) {
          throw Error(d.error || "Analysis request failed.");
        }

        return d;
      })
      .then((d) => {
        setAnalysis(d);
        setError("");
        setAnalysisLoading(false);
      })
      .catch((e) => {
        if (e.name !== "AbortError") {
          setError(e.message || "Could not load profile analysis.");
          setAnalysisLoading(false);
        }
      });

    return () => c.abort();
  }, [selectedId, retryCount]);

  // Load the separate anomaly-analysis endpoint for the selected profile.
  useEffect(() => {
    if (!selectedId) return undefined;

    const c = new AbortController();

    setAnomalyLoading(true);
    setAnomalyError("");
    setAnomalyData(null);

    fetch(`${API}/api/anomaly?profile=${encodeURIComponent(selectedId)}&components=${pcaComponents}`, {
      signal: c.signal,
    })
      .then(async (r) => {
        const d = await r.json();

        if (!r.ok) {
          throw Error(d.error || "Anomaly analysis request failed.");
        }

        return d;
      })
      .then((d) => {
        setAnomalyData(d);
        setAnomalyLoading(false);
      })
      .catch((e) => {
        if (e.name !== "AbortError") {
          setAnomalyError(e.message || "Could not load anomaly analysis.");
          setAnomalyLoading(false);
        }
      });

    return () => c.abort();
  }, [selectedId, retryCount, pcaComponents]);

  const selected = useMemo(
    () => profiles.find((p) => String(p.id) === String(selectedId)),
    [profiles, selectedId]
  );

  const experimentProfileId =
    EXPERIMENT_PROFILE_IDS[selected?.file_identifier] || "";

  useEffect(() => {
    if (!selectedId) return undefined;

    const controller = new AbortController();
    setExperimentLoading(true);
    setExperimentError("");
    setExperimentData(null);
    setShowAllExperimentRanks(false);

    if (!experimentProfileId) {
      setExperimentError(
        "No saved Isolation Forest experiment is mapped to this selected profile."
      );
      setExperimentLoading(false);
      return () => controller.abort();
    }

    fetch(
      `${API}/api/experiment/isolation-forest?profile=${encodeURIComponent(experimentProfileId)}`,
      { signal: controller.signal }
    )
      .then(async (response) => {
        const result = await response.json();
        if (!response.ok) {
          throw Error(result.error || "Saved Isolation Forest results could not be loaded.");
        }
        if (result?.profile?.profile_id !== experimentProfileId || !Array.isArray(result.rankings)) {
          throw Error("The experiment response does not match the selected profile.");
        }
        return result;
      })
      .then((result) => {
        setExperimentData(result);
        setExperimentLoading(false);
      })
      .catch((requestError) => {
        if (requestError.name !== "AbortError") {
          setExperimentError(requestError.message || "Could not load saved experiment results.");
          setExperimentLoading(false);
        }
      });

    return () => controller.abort();
  }, [selectedId, experimentProfileId, experimentRetry]);

  const data =
    analysis && String(analysis.profile.id) === String(selectedId)
      ? analysis
      : null;

  const candidateDistanceRange = data?.candidate_region?.distance_range_m;
  const hasValidCandidateDistanceRange = isValidDistanceRange(candidateDistanceRange);

  const rankedTraces = useMemo(() => {
    if (!Array.isArray(anomalyData?.traces)) return [];

    return [...anomalyData.traces].sort(
      (a, b) =>
        Number(b.baseline_anomaly_score || 0) -
        Number(a.baseline_anomaly_score || 0)
    );
  }, [anomalyData]);

  const pcaRankedTraces = useMemo(() => {
    if (!Array.isArray(anomalyData?.traces)) return [];
    return [...anomalyData.traces].sort(
      (a, b) =>
        Number(b.pca_reconstruction_error || 0) -
        Number(a.pca_reconstruction_error || 0)
    );
  }, [anomalyData]);

  const isolationForestAvailable =
    anomalyData?.isolation_forest?.available === true;

  const experimentRankedTraces = useMemo(() => {
    if (!Array.isArray(experimentData?.rankings)) return [];
    return [...experimentData.rankings].sort(
      (a, b) => Number(a.isolation_forest_rank) - Number(b.isolation_forest_rank)
    );
  }, [experimentData]);

  const experimentComparisons = experimentData?.method_comparisons || [];
  const isolationForestBaselineComparison = experimentComparisons.find(
    (item) => item.method_a?.includes("Isolation Forest") && item.method_b?.toLowerCase().includes("baseline")
  );
  const isolationForestPcaComparison = experimentComparisons.find(
    (item) => item.method_a?.includes("Isolation Forest") && item.method_b?.toLowerCase().includes("pca")
  );

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <a className="sidebar-brand" href="#top">
          <span className="brand-mark">
            <Icon name="radar" size={21} />
          </span>

          <span>
            <strong>MineGuard AI</strong>
            <small>GPR RESEARCH PLATFORM</small>
          </span>
        </a>

        <p className="sidebar-label">WORKSPACE</p>

        <nav className="side-nav" aria-label="Main navigation">
          <a className="nav-item active" href="#overview">
            <Icon name="radar" />
            <span>Overview</span>
          </a>

          <a className="nav-item" href="#profiles">
            <Icon name="layers" />
            <span>Antenna profiles</span>
          </a>

          <a className="nav-item" href="#radargrams">
            <Icon name="wave" />
            <span>Radargram analysis</span>
          </a>

          <a className="nav-item" href="#signal-analysis">
            <Icon name="clock" />
            <span>Signal metrics</span>
          </a>

          <a className="nav-item" href="#anomaly-ranking">
            <Icon name="radar" />
            <span>Anomaly ranking</span>
          </a>
          <a className="nav-item" href="#processing-details">
            <Icon name="activity" />
            <span>Processing details</span>
          </a>
        </nav>

        <div className="sidebar-spacer" />

        <div className="sidebar-dataset">
          <span className="dataset-dot" />
          <div>
            <strong>Research dataset</strong>
            <small>Canister Â· sand</small>
          </div>
        </div>

        <div className="sidebar-foot">
          LOCAL ANALYSIS ENVIRONMENT
        </div>
      </aside>

      <div className="app-main">
        <header className="topbar">
          <div className="topbar-title">
            <span className="topbar-kicker">MINEGUARD AI</span>
            <strong>GPR signature analysis</strong>
          </div>

          <div className="topbar-right">
            <span className={`connection-pill ${apiStatus}`}>
              <i />
              {apiStatus === "online"
                ? "API connected"
                : apiStatus === "offline"
                  ? "API unavailable"
                  : "Connecting"}
            </span>

            <span className="header-separator" />
            <span className="prototype-label">RESEARCH PROTOTYPE</span>
          </div>
        </header>

        <main id="top" className="main-content">
          <section id="overview" className="intro-row">
            <div>
              <p className="eyebrow intro-eyebrow">
                GROUND PENETRATING RADAR Â· SANDBOX DATA
              </p>

              <h1>Signal research dashboard</h1>

              <p className="intro-copy">
                Explore how antenna elevation affects measured Ground Penetrating Radar
               (GPR) signals. Compare radargrams, signal features, and experimental
               anomaly rankings to support research and interpretation.

              </p>
            </div>

            <div className="dataset-badge">
              <span className="dataset-dot" />
              <span>
                <strong>Canister in sand</strong>
                <small>Stadler et al. research dataset</small>
              </span>
            </div>
          </section>

          <section id="profiles" className="profile-toolbar panel">
            <div className="selector-heading">
              <div className="selector-icon">
                <Icon name="radar" />
              </div>

              <div>
                <p className="eyebrow">PROFILE SELECTOR</p>
                <h2>Antenna height</h2>
              </div>
            </div>

            <div className="profile-options">
              {(profiles.length
                ? profiles
                : [0, 7, 16].map((id) => ({
                    id: String(id),
                    antenna_height_cm: id,
                  }))
              ).map((p) => {
                const id = String(p.id);

                return (
                  <button
                    key={id}
                    className={`profile-option ${
                      id === String(selectedId) ? "selected" : ""
                    }`}
                    onClick={() => {
                      setAnalysisLoading(true);
                      setAnomalyLoading(true);
                      setError("");
                      setAnomalyError("");

                      if (id === String(selectedId)) {
                        setRetryCount((v) => v + 1);
                      } else {
                        setSelectedId(id);
                      }
                    }}
                    aria-pressed={id === String(selectedId)}
                    disabled={
                      profilesLoading ||
                      Boolean(error && !profiles.length)
                    }
                  >
                    <span className="option-height">
                      {p.antenna_height_cm}
                      <small>cm</small>
                    </span>

                    <span className="option-caption">
                      {id === "0" ? "Ground level" : "Above ground"}
                    </span>

                    {id === String(selectedId) && (
                      <span className="selected-dot" />
                    )}
                  </button>
                );
              })}
            </div>
            <p className="profile-comparison-note">
              Same canister-in-sand dataset, measured at three antenna
              elevations. Select a height to compare its radargram and
              signal characteristics.
            </p>

            {selected?.file_identifier && (
              <div className="file-id">
                <span>PROFILE ID</span>
                <code>{selected.file_identifier}</code>
              </div>
            )}
          </section>

          {error && (
            <div className="error-banner" role="alert">
              <Icon name="info" />

              <div>
                <strong>Unable to load profile</strong>
                <span>{error}</span>
              </div>

              <button
                onClick={() => {
                  setProfilesLoading(true);
                  setAnalysisLoading(true);
                  setAnomalyLoading(true);
                  setError("");
                  setAnomalyError("");
                  setRetryCount((v) => v + 1);
                }}
              >
                Retry
              </button>
            </div>
          )}

          {analysisLoading && !data && (
            <section className="loading-card panel">
              <span className="spinner" />

              <div>
                <strong>Loading radar profile</strong>
                <span>
                  Reading scan data and preparing the visualizationâ€¦
                </span>
              </div>
            </section>
          )}

          {analysisLoading && data && (
            <div className="refresh-note">
              <span className="spinner small" />
              Loading selected profileâ€¦
            </div>
          )}

          {data && !error && (
            <>
              <section className="metrics-grid">
                <div className="metric-card">
                  <span className="metric-icon blue">
                    <Icon name="layers" />
                  </span>

                  <div>
                    <span className="metric-label">TRACE COUNT</span>
                    <strong>{data.dimensions.traces}</strong>
                    <small>across profile</small>
                  </div>
                </div>

                <div className="metric-card">
                  <span className="metric-icon green">
                    <Icon name="wave" />
                  </span>

                  <div>
                    <span className="metric-label">TIME SAMPLES</span>
                    <strong>
                      {data.dimensions.stored_time_samples.toLocaleString()}
                    </strong>
                    <small>stored per trace</small>
                  </div>
                </div>

                <div className="metric-card">
                  <span className="metric-icon amber">
                    <Icon name="radar" />
                  </span>

                  <div>
                    <span className="metric-label">PROFILE DISTANCE</span>
                    <strong>
                      {fmt(data.axes.distance_range[0])}â€“
                      {fmt(data.axes.distance_range[1])}
                      <em>m</em>
                    </strong>
                    <small>
                      {fmt(data.axes.trace_spacing, 3)} m trace spacing
                    </small>
                  </div>
                </div>

                <div className="metric-card">
                  <span className="metric-icon violet">
                    <Icon name="clock" />
                  </span>

                  <div>
                    <span className="metric-label">TIME WINDOW</span>
                    <strong>
                      {fmt(data.axes.time_range_ns[1])}
                      <em>ns</em>
                    </strong>
                    <small>two-way travel time</small>
                  </div>
                </div>
              </section>

              <section id="radargrams" className="section-heading">
                <div>
                  <p className="eyebrow">RADARGRAM VIEWER</p>
                  <h2>Amplitude by distance &amp; time</h2>
                </div>

                <span className="matrix-chip">
                  {data.dimensions.traces} Ã—{" "}
                  {data.dimensions.display_time_samples} display points
                </span>
              </section>

              <section className="radar-grid">
                <Radargram
                  title="Original signal"
                  subtitle="01 Â· UNPROCESSED"
                  matrix={data.amplitude_data.original}
                  distance={data.axes.distance}
                  time={data.axes.time_two_way_ns}
                  original
                  candidateDistanceRange={candidateDistanceRange}
                  anomalyTraces={rankedTraces}
                />

                <Radargram
                  title="Background-removed"
                  subtitle="02 Â· NORMALIZED"
                  matrix={data.amplitude_data.background_removed_normalized}
                  distance={data.axes.distance}
                  time={data.axes.time_two_way_ns}
                  candidateDistanceRange={candidateDistanceRange}
                  anomalyTraces={rankedTraces}
                />
              </section>

              <p className="decimation-note">
                Heatmaps use a time-decimated display matrix to keep the
                response quick. Dimensions and RMS calculations use all
                stored samples. Highlighted traces represent relative
                statistical rankings, not confirmed objects.
              </p>

              <section id="signal-analysis" className="analysis-grid">
                <article className="panel rms-panel">
                  <div className="panel-heading">
                    <div>
                      <p className="eyebrow">TRACE ANALYSIS</p>
                      <h3>Per-trace RMS energy</h3>
                    </div>

                    <span className="metric-subtitle">
                      Full-resolution samples
                    </span>
                  </div>

                  <RmsChart
                    rms={data.per_trace_rms}
                    anomaly={data.candidate_region}
                  />

                  <div className="chart-legend">
                    <span>
                      <i className="legend-line raw" />
                      Original
                    </span>

                    <span>
                      <i className="legend-line processed" />
                      Background-removed
                    </span>

                    <span className="band-key" />
                    Research region
                  </div>
                </article>

                <aside className="anomaly-card">
                  <div className="anomaly-top">
                    <span className="anomaly-icon">
                      <Icon name="wave" size={19} />
                    </span>

                    <span className="observation-tag">
                      RESEARCH OBSERVATION
                    </span>
                  </div>

                  <p className="eyebrow">EXPERIMENTAL SIGNAL ANOMALY</p>
                  <h3>Central profile region</h3>

                  <div className="distance-callout">
                    {hasValidCandidateDistanceRange ? (
                      <>
                        {fmt(candidateDistanceRange[0])} <span>to</span>{" "}
                        {fmt(candidateDistanceRange[1])} <small>m</small>
                      </>
                    ) : (
                      <span className="distance-unavailable">Region unavailable</span>
                    )}
                  </div>

                  <p className="anomaly-copy">
                    A region selected for signal comparison across antenna
                    heights. It is a research observation only; the data
                    does not establish an object or confirm a detection.
                  </p>

                  <div className="anomaly-stats">
                    <div>
                      <span>Central mean RMS</span>
                      <strong>
                        {fmt(
                          data.candidate_region.mean_background_removed_rms,
                          4
                        )}
                      </strong>
                    </div>

                    <div>
                      <span>Surrounding mean RMS</span>
                      <strong>
                        {fmt(
                          data.candidate_region
                            .surrounding_mean_background_removed_rms,
                          4
                        )}
                      </strong>
                    </div>
                  </div>

                  <div className="no-detection">
                    <Icon name="info" size={16} />
                    <span>Not a confirmed buried-object detection</span>
                  </div>
                </aside>
              </section>

              <section
                id="anomaly-ranking"
                className="panel anomaly-ranking"
              >
                <div className="anomaly-ranking-header">
                  <div>
                    <p className="eyebrow">STATISTICAL FEATURE ANALYSIS</p>
                    <h2>Relative anomaly ranking</h2>
                    <p className="anomaly-ranking-copy">
                      Traces are ranked using profile-relative signal
                      features. Higher scores indicate stronger statistical
                      deviation within this scan, not a probability of
                      detecting a mine or buried object.
                    </p>
                  </div>

                  <span className="ranking-count">
                    {rankedTraces.length} traces analysed
                  </span>
                </div>
                <div className="model-status-grid">
                  <div className="model-status-card">
                    <span className="model-status-label">
                      BASELINE STATISTICAL SCORING
                    </span>
                    <strong className="model-available">
                      {anomalyData ? "Available" : "Waiting"}
                    </strong>
                    <small>
                      Robust profile-relative feature scoring
                    </small>
                    <p className="model-method-note">
                        Uses robust signal-feature statistics to rank unusual traces
                        within the selected profile. No trained classifier is used.
                    </p>
                  </div>

                  <div className="model-status-card">
                    <span className="model-status-label">
                      ISOLATION FOREST
                    </span>
                    <strong
                      className={
                        isolationForestAvailable
                          ? "model-available"
                          : "model-unavailable"
                      }
                    >
                      {anomalyLoading
                        ? "Checkingâ€¦"
                        : isolationForestAvailable
                          ? "Available"
                          : "Not available"}
                    </strong>
                    <small>
                      {anomalyData?.isolation_forest?.note ||
                        "Optional machine-learning model"}
                    </small>
                  </div>
                </div>

                {anomalyLoading && (
                  <div className="anomaly-loading">
                    <span className="spinner small" />
                    Calculating relative trace rankingsâ€¦
                  </div>
                )}

                {anomalyError && (
                  <div className="anomaly-error" role="alert">
                    <Icon name="info" size={16} />
                    <span>{anomalyError}</span>
                  </div>
                )}

                {!anomalyLoading &&
                  !anomalyError &&
                  rankedTraces.length > 0 && (
                    <>
                      <div className="ranking-list-heading">
                        <span>RANK / TRACE</span>
                        <span>CONTRIBUTING FEATURES</span>
                        <span>PROFILE-RELATIVE BASELINE SCORE</span>
                      </div>

                      <div className="trace-ranking-list">
                        {rankedTraces.slice(0, 10).map((trace, index) => {
                          const score = trace.baseline_anomaly_score;
                          const safeScore =
                            typeof score === "number" && Number.isFinite(score)
                              ? Math.max(0, Math.min(1, score))
                              : null;

                          const rankPercentile =
                            rankedTraces.length <= 1
                             ? 100
                             : ((rankedTraces.length - index - 1) /
                                 (rankedTraces.length - 1)) * 100;

                          const contributors = Array.isArray(
                            trace.top_contributing_features
                          )
                            ? trace.top_contributing_features
                            : [];

                          return (
                            <div
                              className="trace-ranking-row"
                              key={trace.trace_number ?? index}
                            >
                              <div className="trace-rank">
                                <span>{String(index + 1).padStart(2, "0")}</span>
                                <div>
                                  <strong>
                                    Trace {trace.trace_number}
                                  </strong>
                                  <small>
                                    {fmt(trace.distance_m, 3)} m
                                  </small>
                                </div>
                              </div>

                              <div className="trace-details">
                                {contributors.length > 0 ? (
                                  contributors.slice(0, 3).map(
                                    (feature, featureIndex) => (
                                      <span
                                        className="feature-chip"
                                        key={`${featureLabel(feature)}-${featureIndex}`}
                                      >
                                        {featureLabel(feature)}
                                      </span>
                                    )
                                  )
                                ) : (
                                  <span className="feature-muted">
                                    Feature details unavailable
                                  </span>
                                )}
                              </div>

                              <div className="trace-score">
                                <strong>
                                  {safeScore === null ? "Unavailable" : safeScore.toFixed(3)}
                                </strong>
                                <div
                                  className="score-track"
                                  aria-label="Profile-relative baseline anomaly score, not a probability"
                                >
                                  <span
                                    style={{
                                      width: (safeScore === null ? 0 : safeScore * 100) + "%",
                                    }}
                                  />
                                </div>
                                <small>
                                  {rankPercentile.toFixed(0)}% rank percentile Â· not a probability
                                </small>
                              </div>
                            </div>
                          );
                        })}
                      </div>
                    </>
                  )}

                {!anomalyLoading &&
                  !anomalyError &&
                  rankedTraces.length === 0 && (
                    <div className="anomaly-empty">
                      No trace ranking data is available for this profile.
                    </div>
                  )}

                {anomalyData?.pca_anomaly && (
                  <div className="pca-ranking-panel">
                    <div className="pca-ranking-header">
                      <div>
                        <p className="eyebrow">NUMPY SVD MODEL Â· RAW PROFILE</p>
                        <h3>PCA-based experimental signal-novelty ranking for researcher review.</h3>
                        <p>
                          Reconstruction error measures how poorly each held-out trace's
                          features fit a PCA subspace learned from other spatial blocks.
                          It is not a target probability.
                        </p>
                      </div>
                      <label className="pca-component-control">
                        Components
                        <select
                          value={pcaComponents}
                          onChange={(event) => setPcaComponents(Number(event.target.value))}
                        >
                          {[1, 2, 3, 4, 5].map((count) => (
                            <option value={count} key={count}>{count}</option>
                          ))}
                        </select>
                      </label>
                    </div>

                    <div className="pca-summary-grid">
                      <div>
                        <span>BASELINE TOP 5 OVERLAP</span>
                        <strong>
                          {anomalyData.pca_anomaly.baseline_comparison?.top_five_overlap_count ?? "â€”"} / 5
                        </strong>
                      </div>
                      <div>
                        <span>RANK CORRELATION</span>
                        <strong>
                          {Number.isFinite(anomalyData.pca_anomaly.baseline_comparison?.spearman_rank_correlation)
                            ? anomalyData.pca_anomaly.baseline_comparison.spearman_rank_correlation.toFixed(2)
                            : "Unavailable"}
                        </strong>
                      </div>
                      <div>
                        <span>BLOCK HOLDOUTS</span>
                        <strong>
                          {anomalyData.pca_anomaly.cross_validation?.block_count ?? "â€”"} blocks
                        </strong>
                      </div>
                      <div>
                        <span>TRAINING BUFFER</span>
                        <strong>
                          {anomalyData.pca_anomaly.cross_validation?.buffer_traces ?? "â€”"} traces
                        </strong>
                      </div>
                    </div>

                    <div className="pca-sensitivity">
                      <span className="pca-sensitivity-label">COMPONENT SENSITIVITY</span>
                      {anomalyData.pca_anomaly.component_sensitivity?.map((item, index) => (
                        <span className="pca-sensitivity-chip" key={String(item.components) + "-" + index}>
                          {item.components} comp Â· top-5 overlap {item.top_five_overlap_with_selected}/5
                        </span>
                      ))}
                    </div>

                    <div className="pca-ranking-subheading">
                      <strong>Highest reconstruction errors</strong>
                      <span>Held-out traces Â· raw amplitudes</span>
                    </div>
                    <div className="pca-trace-list">
                      {pcaRankedTraces.slice(0, 5).map((trace, index) => (
                        <div className="pca-trace-row" key={trace.trace_number ?? index}>
                          <span className="pca-rank-number">{String(index + 1).padStart(2, "0")}</span>
                          <span className="pca-trace-location">
                            <strong>Trace {trace.trace_number}</strong>
                            <small>{fmt(trace.distance_m, 3)} m</small>
                          </span>
                          <span className="pca-error-value">
                            {Number(trace.pca_reconstruction_error).toFixed(4)}
                          </span>
                        </div>
                      ))}
                    </div>

                    <p className="pca-caveat">
                      Scores are profile-relative and depend on the selected component count.
                      Neighboring traces are correlated; this small dataset has no per-trace
                      ground truth or target-free measured baseline. No detection performance
                      is established.
                    </p>
                  </div>
                )}

                <section className="iforest-panel" aria-live="polite">
                  <div className="iforest-header">
                    <div>
                      <p className="eyebrow">SAVED BLOCKED-FOLD EXPERIMENT Â· RAW PROFILES</p>
                      <h3>Isolation Forest-based experimental signal-novelty ranking for researcher review.</h3>
                      <p>
                        Held-out trace percentiles come from the completed Colab experiment.
                        They are profile-relative novelty rankings, not classifications or probabilities.
                      </p>
                    </div>
                    <span className="iforest-status-tag">EXPERIMENTAL Â· HELD-OUT</span>
                  </div>

                  {experimentLoading && (
                    <div className="iforest-state">
                      <span className="spinner small" />
                      Loading saved Isolation Forest rankings for this profileâ€¦
                    </div>
                  )}

                  {!experimentLoading && experimentError && (
                    <div className="iforest-error" role="alert">
                      <span>{experimentError}</span>
                      <button onClick={() => setExperimentRetry((count) => count + 1)}>
                        Retry
                      </button>
                    </div>
                  )}

                  {!experimentLoading && !experimentError && experimentData && (
                    <>
                      <div className="iforest-meta-grid">
                        <div><span>PROFILE</span><strong>{experimentData.profile.filename}</strong></div>
                        <div><span>SPATIAL VALIDATION</span><strong>{experimentData.experiment.fold_count} contiguous folds</strong></div>
                        <div><span>BUFFER</span><strong>{experimentData.experiment.buffer_traces} traces</strong></div>
                        <div><span>PRIMARY RANDOM SEED</span><strong>{experimentData.experiment.random_seed}</strong></div>
                      </div>


                      <div className="iforest-comparisons">
                      {[
                          ["Isolation Forest vs robust baseline", isolationForestBaselineComparison],
                          ["Isolation Forest vs PCA", isolationForestPcaComparison],
                          [
                             "Robust baseline vs PCA",
                              experimentComparisons.find(
                               (item) =>
                                 item.method_a?.toLowerCase().includes("baseline") &&
                                 item.method_b?.toLowerCase().includes("pca")
                               ),
                           ],
                          ].map(([label, comparison]) => (
                            <div className="iforest-comparison-card" key={label}>
                              <span>{label}</span>
                              <strong>
                                {Number.isFinite(comparison?.spearman_rank_correlation)
                                  ? comparison.spearman_rank_correlation.toFixed(2)
                                  : "â€”"}
                                <small> rank correlation</small>
                              </strong>
                              <small>
                                 Top-five overlap: {Number.isInteger(comparison?.top_five_overlap_count)
                                 ? `${comparison.top_five_overlap_count} / 5`
                                 : "â€”"}
                              </small>
                            </div>
                         ))}
                      </div>


                      <div className="iforest-seeds">
                        <span className="iforest-subhead">SEED SENSITIVITY Â· compared with seed 42</span>
                        <div>
                          {(experimentData.seed_sensitivity || []).map((item) => (
                            <span className="iforest-seed-chip" key={item.seed}>
                              Seed {item.seed}: Ï {Number.isFinite(item.spearman_vs_primary_seed)
                                ? item.spearman_vs_primary_seed.toFixed(2)
                                : "â€”"} Â· top-5 {Number.isInteger(item.top_five_overlap_with_primary_seed)
                                ? `${item.top_five_overlap_with_primary_seed}/5`
                                : "â€”"} Â· Î” percentile {Number.isFinite(item.mean_absolute_percentile_change)
                                ? item.mean_absolute_percentile_change.toFixed(1)
                                : "â€”"}
                            </span>
                          ))}
                        </div>
                        <p className="iforest-seed-note">
                          Spearman (Ï) measures ranking agreement with seed 42.
                          Top-5 overlap counts shared traces among the five highest-ranked.
                          Î” percentile is the mean absolute change in novelty percentile.
                          These metrics describe ranking stability, not detection accuracy.
                        </p>
                      </div>

                      <div className="iforest-list-heading">
                        <strong>Held-out novelty rankings</strong>
                        <span>Showing {showAllExperimentRanks ? experimentRankedTraces.length : Math.min(10, experimentRankedTraces.length)} of {experimentRankedTraces.length} traces Â· higher percentile indicates a more unusual profile-relative score</span>
                      </div>
                      <div className="iforest-table-wrap">
                        <div className="iforest-table-head">
                          <span>RANK</span><span>TRACE / DISTANCE</span><span>NOVELTY PERCENTILE</span><span>ROBUST BASELINE SCORE</span><span>PCA RECONSTRUCTION ERROR</span>
                        </div>
                        <div className="iforest-table-body">
                          {experimentRankedTraces
                            .slice(0, showAllExperimentRanks ? undefined : 10)
                            .map((trace) => (
                              <div className="iforest-table-row" key={trace.trace_number}>
                                <strong>#{trace.isolation_forest_rank}</strong>
                                <span>Trace {trace.trace_number}<small>{fmt(trace.distance_m, 3)} m</small></span>
                                <span>{Number.isFinite(trace.isolation_forest_heldout_novelty_percentile)
                                  ? `${trace.isolation_forest_heldout_novelty_percentile.toFixed(1)}%`
                                  : "â€”"}</span>
                                <span>{Number.isFinite(trace.robust_baseline_score)
                                  ? trace.robust_baseline_score.toFixed(3)
                                  : "â€”"}</span>
                                <span>{Number.isFinite(trace.pca_reconstruction_error)
                                  ? trace.pca_reconstruction_error.toFixed(5)
                                  : "â€”"}</span>
                              </div>
                            ))}
                        </div>
                      </div>
                      {experimentRankedTraces.length > 10 && (
                        <button
                          className="iforest-expand-button"
                          onClick={() => setShowAllExperimentRanks((show) => !show)}
                        >
                          {showAllExperimentRanks ? "Show top 10" : "Show all 51 traces"}
                        </button>
                      )}

                      <p className="iforest-disclaimer">
                        {experimentData.disclaimer} Descriptive ranking agreement is not predictive evaluation; the experiment has no per-trace ground-truth labels.
                      </p>
                    </>
                  )}
                </section>

                <div className="ranking-disclaimer">
                  <Icon name="info" size={16} />
                  <p>
                    <strong>Research-only interpretation.</strong> These
                    scores are relative statistical rankings, not
                    probabilities, mine classifications, or confirmed
                    buried-object detections. The current baseline method
                    uses signal features and does not represent a trained
                    landmine-detection model.
                  </p>
                </div>
              </section>

              <section
                id="processing-details"
                className="details-grid"
              >
                <article className="panel detail-panel">
                  <div className="panel-heading">
                    <div>
                      <p className="eyebrow">PROCESSING PIPELINE</p>
                      <h3>How this view is prepared</h3>
                    </div>
                  </div>

                  <div className="process-steps">
                    <div>
                      <span>01</span>
                      <p>
                        <strong>Background removal</strong>
                        <small>
                          Subtracts the mean across traces at each time
                          sample.
                        </small>
                      </p>
                    </div>

                    <div>
                      <span>02</span>
                      <p>
                        <strong>Amplitude normalization</strong>
                        <small>
                          Scales the matrix by its maximum absolute
                          amplitude.
                        </small>
                      </p>
                    </div>

                    <div>
                      <span>03</span>
                      <p>
                        <strong>RMS summary</strong>
                        <small>
                          Measures average signal energy per trace over the
                          full record.
                        </small>
                      </p>
                    </div>
                  </div>
                </article>

                <article className="panel detail-panel">
                  <div className="panel-heading">
                    <div>
                      <p className="eyebrow">ACQUISITION DETAILS</p>
                      <h3>{data.profile.name}</h3>
                    </div>
                  </div>

                  <dl className="acquisition-list">
                    <div>
                      <dt>Distance axis</dt>
                      <dd>{data.axes.distance_unit}</dd>
                    </div>

                    <div>
                      <dt>Two-way time interval</dt>
                      <dd>{fmt(data.axes.time_interval_ns, 6)} ns</dd>
                    </div>

                    <div>
                      <dt>Matrix orientation</dt>
                      <dd>Traces Ã— time samples</dd>
                    </div>

                    <div>
                      <dt>Display decimation</dt>
                      <dd>
                        1:{data.processing.display_time_sample_stride} along
                        time
                      </dd>
                    </div>
                  </dl>
                </article>
              </section>
            </>
          )}

          {!profilesLoading && !data && !error && (
            <div className="empty-state panel">
              No profile data is available.
            </div>
          )}

          <footer className="research-footer">
            <span className="footer-mark">
              <Icon name="info" size={17} />
            </span>

            <p>
              <strong>
                Research prototype â€” not an operational detection system.
              </strong>
              <br />
              Visual patterns and signal-energy summaries are exploratory.
              They do not confirm the presence, identity, or location of a
              mine or other buried object.
            </p>

            <span className="footer-source">GPR Â· LAB VIEW</span>
          </footer>
        </main>
      </div>
    </div>
  );
}

export default App;
