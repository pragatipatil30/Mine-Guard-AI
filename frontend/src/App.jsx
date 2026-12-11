import { useEffect, useMemo, useRef, useState } from "react";
import "./App.css";

const API = "http://127.0.0.1:5000";
const fmt = (value, digits = 2) => Number.isFinite(Number(value)) ? Number(value).toFixed(digits) : "—";

function Icon({ name, size = 18 }) {
  const p = { width: size, height: size, viewBox: "0 0 24 24", fill: "none", stroke: "currentColor", strokeWidth: 1.7, strokeLinecap: "round", strokeLinejoin: "round", "aria-hidden": true };
  if (name === "radar") return <svg {...p}><circle cx="12" cy="12" r="8"/><circle cx="12" cy="12" r="3"/><path d="M12 4v3m0 10v3M4 12h3m10 0h3m-8-1 5-5"/></svg>;
  if (name === "wave") return <svg {...p}><path d="M2 12h3l2-6 4 12 3-9 2 6 2-3h4"/></svg>;
  if (name === "layers") return <svg {...p}><path d="m12 3 9 5-9 5-9-5 9-5Zm-9 9 9 5 9-5m-18 4 9 5 9-5"/></svg>;
  if (name === "clock") return <svg {...p}><circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/></svg>;
  return <svg {...p}><circle cx="12" cy="12" r="9"/><path d="M12 11v5m0-8h.01"/></svg>;
}

function Radargram({ title, subtitle, matrix, distance, time, original }) {
  const ref = useRef(null);
  useEffect(() => {
    const canvas = ref.current;
    if (!canvas || !matrix?.length || !distance?.length || !time?.length) return;
    const ctx = canvas.getContext("2d"), w = canvas.width, h = canvas.height;
    const plot = { l: 57, r: w - 14, t: 15, b: h - 39 }, pw = plot.r - plot.l, ph = plot.b - plot.t;
    ctx.clearRect(0, 0, w, h); ctx.fillStyle = "#142235"; ctx.fillRect(plot.l, plot.t, pw, ph);
    const traces = matrix.length, samples = matrix[0].length;
    let limit = 1;
    if (original) { limit = 0; for (const row of matrix) for (const val of row) limit = Math.max(limit, Math.abs(val)); limit ||= 1; }
    const bitmap = document.createElement("canvas"); bitmap.width = traces; bitmap.height = samples;
    const bctx = bitmap.getContext("2d"), pixels = bctx.createImageData(traces, samples);
    for (let tr = 0; tr < traces; tr++) for (let sm = 0; sm < samples; sm++) {
      const v = Math.max(-1, Math.min(1, matrix[tr][sm] / limit)), o = (sm * traces + tr) * 4;
      const target = v < 0 ? [138, 180, 248] : [85, 214, 190], base = [27, 41, 59], strength = Math.abs(v); pixels.data[o] = Math.round(base[0] + (target[0] - base[0]) * strength); pixels.data[o + 1] = Math.round(base[1] + (target[1] - base[1]) * strength); pixels.data[o + 2] = Math.round(base[2] + (target[2] - base[2]) * strength); pixels.data[o + 3] = 255;
    }
    bctx.putImageData(pixels, 0, 0); ctx.imageSmoothingEnabled = false; ctx.drawImage(bitmap, plot.l, plot.t, pw, ph);
    const xmin = Number(distance[0]), xmax = Number(distance.at(-1)), span = xmax - xmin || 1;
    const bx1 = plot.l + ((0.92 - xmin) / span) * pw, bx2 = plot.l + ((1.08 - xmin) / span) * pw;
    ctx.fillStyle = "rgba(85,214,190,.10)"; ctx.fillRect(bx1, plot.t, bx2 - bx1, ph);
    ctx.strokeStyle = "rgba(85,214,190,.78)"; ctx.setLineDash([4, 4]); ctx.beginPath(); ctx.moveTo(bx1, plot.t); ctx.lineTo(bx1, plot.b); ctx.moveTo(bx2, plot.t); ctx.lineTo(bx2, plot.b); ctx.stroke(); ctx.setLineDash([]);
    ctx.font = "11px system-ui"; ctx.fillStyle = "#a9bbcf"; ctx.strokeStyle = "rgba(170,195,220,.14)";
    for (let i = 0; i <= 4; i++) { const f = i / 4, x = plot.l + f * pw, y = plot.t + f * ph; ctx.beginPath(); ctx.moveTo(x, plot.t); ctx.lineTo(x, plot.b); ctx.stroke(); ctx.textAlign = "center"; ctx.fillText((xmin + f * span).toFixed(1), x, h - 19); ctx.beginPath(); ctx.moveTo(plot.l, y); ctx.lineTo(plot.r, y); ctx.stroke(); ctx.textAlign = "right"; ctx.fillText((Number(time[0]) + f * (Number(time.at(-1)) - Number(time[0]))).toFixed(0), plot.l - 8, y + 4); }
    ctx.strokeStyle = "#50647d"; ctx.strokeRect(plot.l, plot.t, pw, ph); ctx.fillStyle = "#a9bbcf"; ctx.textAlign = "center"; ctx.fillText("Distance along profile (m)", plot.l + pw / 2, h - 3); ctx.save(); ctx.translate(13, plot.t + ph / 2); ctx.rotate(-Math.PI / 2); ctx.fillText("Two-way time (ns)", 0, 0); ctx.restore();
  }, [matrix, distance, time, original]);
  return <article className="panel radar-panel"><div className="panel-heading"><div><p className="eyebrow">{subtitle}</p><h3>{title}</h3></div><span className={`amplitude-chip ${original ? "" : "processed"}`}>{original ? "Raw amplitude" : "Normalized · ±1"}</span></div><div className="heatmap-wrap"><canvas ref={ref} width="900" height="330" role="img" aria-label={`${title} radargram heatmap`}/></div><div className="heatmap-legend"><span>−{original ? "max" : "1"}</span><i className="diverging-scale"/><span>+{original ? "max" : "1"}</span><span className="legend-region"><i/> anomaly study region</span></div></article>;
}

function RmsChart({ rms, anomaly }) {
  const ref = useRef(null);
  useEffect(() => {
    const canvas = ref.current; if (!canvas || !rms?.distance?.length) return;
    const ctx = canvas.getContext("2d"), w = canvas.width, h = canvas.height, l = 55, r = w - 15, top = 20, rh = 66, gap = 29;
    ctx.clearRect(0, 0, w, h); ctx.fillStyle = "#142235"; ctx.fillRect(0, 0, w, h); const xmin = Number(rms.distance[0]), xmax = Number(rms.distance.at(-1)), x = d => l + (d - xmin) / (xmax - xmin || 1) * (r - l);
    [{ key: "original", title: "Original signal RMS", color: "#f0ae8a" }, { key: "background_removed", title: "Background-removed RMS", color: "#55d6be" }].forEach((series, row) => {
      const yt = top + row * (rh + gap), yb = yt + rh, values = rms[series.key], vmax = Math.max(...values, 1e-12), x1 = x(anomaly.distance_range_m[0]), x2 = x(anomaly.distance_range_m[1]);
      ctx.fillStyle = "#a9bbcf"; ctx.font = "11px system-ui"; ctx.textAlign = "left"; ctx.fillText(series.title, l, yt - 6); ctx.fillStyle = "rgba(85,214,190,.10)"; ctx.fillRect(x1, yt, x2 - x1, rh);
      ctx.strokeStyle = "rgba(170,195,220,.13)"; for (let t = 0; t <= 4; t++) { const gx = l + t / 4 * (r - l); ctx.beginPath(); ctx.moveTo(gx, yt); ctx.lineTo(gx, yb); ctx.stroke(); }
      ctx.strokeStyle = series.color; ctx.lineWidth = 2; ctx.beginPath(); values.forEach((v, i) => { const px = x(Number(rms.distance[i])), py = yb - Number(v) / vmax * (rh - 5); if (!i) ctx.moveTo(px, py); else ctx.lineTo(px, py); }); ctx.stroke(); ctx.strokeStyle = "#50647d"; ctx.strokeRect(l, yt, r - l, rh);
    });
    ctx.fillStyle = "#a9bbcf"; ctx.font = "11px system-ui"; ctx.textAlign = "center"; for (let t = 0; t <= 4; t++) { const d = xmin + t / 4 * (xmax - xmin); ctx.fillText(d.toFixed(1), x(d), h - 7); }
  }, [rms, anomaly]);
  return <canvas ref={ref} className="rms-canvas" width="900" height="220" role="img" aria-label="Per-trace RMS chart for original and background-removed signals"/>;
}

function App() {
  const [profiles, setProfiles] = useState([]), [selectedId, setSelectedId] = useState("0"), [analysis, setAnalysis] = useState(null);
  const [profilesLoading, setProfilesLoading] = useState(true), [analysisLoading, setAnalysisLoading] = useState(true), [apiStatus, setApiStatus] = useState("checking"), [error, setError] = useState(""), [retryCount, setRetryCount] = useState(0);
  useEffect(() => {
    const c = new AbortController();
    fetch(`${API}/api/health`, { signal: c.signal }).then(r => { if (!r.ok) throw Error(); return r.json(); }).then(() => setApiStatus("online")).catch(e => { if (e.name !== "AbortError") setApiStatus("offline"); });
    fetch(`${API}/api/profiles`, { signal: c.signal }).then(async r => { if (!r.ok) throw Error("Could not load profiles"); return r.json(); }).then(d => { setProfiles(d.profiles || []); setProfilesLoading(false); }).catch(e => { if (e.name !== "AbortError") { setError(e.message || "Could not connect to the research API."); setProfilesLoading(false); } });
    return () => c.abort();
  }, [retryCount]);
  useEffect(() => {
    if (!selectedId) return undefined; const c = new AbortController();
    fetch(`${API}/api/analyze?profile=${encodeURIComponent(selectedId)}`, { signal: c.signal }).then(async r => { const d = await r.json(); if (!r.ok) throw Error(d.error || "Analysis request failed."); return d; }).then(d => { setAnalysis(d); setError(""); setAnalysisLoading(false); }).catch(e => { if (e.name !== "AbortError") { setError(e.message || "Could not load profile analysis."); setAnalysisLoading(false); } });
    return () => c.abort();
  }, [selectedId, retryCount]);
  const selected = useMemo(() => profiles.find(p => String(p.id) === String(selectedId)), [profiles, selectedId]);
  const data = analysis && String(analysis.profile.id) === String(selectedId) ? analysis : null;
  return <div className="app-shell">
    <aside className="sidebar">
      <a className="sidebar-brand" href="#top"><span className="brand-mark"><Icon name="radar" size={21}/></span><span><strong>MineGuard AI</strong><small>GPR RESEARCH PLATFORM</small></span></a>
      <p className="sidebar-label">WORKSPACE</p>
      <nav className="side-nav" aria-label="Main navigation">
        <a className="nav-item active" href="#overview"><Icon name="radar"/><span>Overview</span></a>
        <a className="nav-item" href="#profiles"><Icon name="layers"/><span>Antenna profiles</span></a>
        <a className="nav-item" href="#radargrams"><Icon name="wave"/><span>Radargram analysis</span></a>
        <a className="nav-item" href="#signal-analysis"><Icon name="clock"/><span>Signal metrics</span></a>
      </nav>
      <div className="sidebar-spacer"/>
      <div className="sidebar-dataset"><span className="dataset-dot"/><div><strong>Research dataset</strong><small>Canister · sand</small></div></div>
      <div className="sidebar-foot">LOCAL ANALYSIS ENVIRONMENT</div>
    </aside>
    <div className="app-main">
      <header className="topbar"><div className="topbar-title"><span className="topbar-kicker">MINEGUARD AI</span><strong>GPR signature analysis</strong></div><div className="topbar-right"><span className={`connection-pill ${apiStatus}`}><i/>{apiStatus === "online" ? "API connected" : apiStatus === "offline" ? "API unavailable" : "Connecting"}</span><span className="header-separator"/><span className="prototype-label">RESEARCH PROTOTYPE</span></div></header>
      <main id="top" className="main-content">
      <section id="overview" className="intro-row"><div><p className="eyebrow intro-eyebrow">GROUND PENETRATING RADAR · SANDBOX DATA</p><h1>Signal research dashboard</h1><p className="intro-copy">Explore how antenna elevation changes a measured GPR profile. Choose a scan to inspect its radargram and signal energy.</p></div><div className="dataset-badge"><span className="dataset-dot"/><span><strong>Canister in sand</strong><small>Stadler et al. research dataset</small></span></div></section>
      <section id="profiles" className="profile-toolbar panel"><div className="selector-heading"><div className="selector-icon"><Icon name="radar"/></div><div><p className="eyebrow">PROFILE SELECTOR</p><h2>Antenna height</h2></div></div><div className="profile-options">{(profiles.length ? profiles : [0,7,16].map(id => ({ id: String(id), antenna_height_cm:id }))).map(p => { const id=String(p.id); return <button key={id} className={`profile-option ${id===String(selectedId)?"selected":""}`} onClick={()=>{setAnalysisLoading(true);setError("");if(id===String(selectedId))setRetryCount(v=>v+1);else setSelectedId(id)}} aria-pressed={id===String(selectedId)} disabled={profilesLoading || Boolean(error && !profiles.length)}><span className="option-height">{p.antenna_height_cm}<small>cm</small></span><span className="option-caption">{id==="0"?"Ground level":"Above ground"}</span>{id===String(selectedId)&&<span className="selected-dot"/>}</button>; })}</div>{selected?.file_identifier&&<div className="file-id"><span>PROFILE ID</span><code>{selected.file_identifier}</code></div>}</section>
      {error&&<div className="error-banner" role="alert"><Icon name="info"/><div><strong>Unable to load profile</strong><span>{error}</span></div><button onClick={()=>{setProfilesLoading(true);setAnalysisLoading(true);setError("");setRetryCount(v=>v+1)}}>Retry</button></div>}
      {analysisLoading&&!data&&<section className="loading-card panel"><span className="spinner"/><div><strong>Loading radar profile</strong><span>Reading scan data and preparing the visualization…</span></div></section>}{analysisLoading&&data&&<div className="refresh-note"><span className="spinner small"/> Loading selected profile…</div>}
      {data&&!error&&<>
        <section className="metrics-grid"><div className="metric-card"><span className="metric-icon blue"><Icon name="layers"/></span><div><span className="metric-label">TRACE COUNT</span><strong>{data.dimensions.traces}</strong><small>across profile</small></div></div><div className="metric-card"><span className="metric-icon green"><Icon name="wave"/></span><div><span className="metric-label">TIME SAMPLES</span><strong>{data.dimensions.stored_time_samples.toLocaleString()}</strong><small>stored per trace</small></div></div><div className="metric-card"><span className="metric-icon amber"><Icon name="radar"/></span><div><span className="metric-label">PROFILE DISTANCE</span><strong>{fmt(data.axes.distance_range[0])}–{fmt(data.axes.distance_range[1])}<em>m</em></strong><small>{fmt(data.axes.trace_spacing,3)} m trace spacing</small></div></div><div className="metric-card"><span className="metric-icon violet"><Icon name="clock"/></span><div><span className="metric-label">TIME WINDOW</span><strong>{fmt(data.axes.time_range_ns[1])}<em>ns</em></strong><small>two-way travel time</small></div></div></section>
        <section id="radargrams" className="section-heading"><div><p className="eyebrow">RADARGRAM VIEWER</p><h2>Amplitude by distance &amp; time</h2></div><span className="matrix-chip">{data.dimensions.traces} × {data.dimensions.display_time_samples} display points</span></section>
        <section className="radar-grid"><Radargram title="Original signal" subtitle="01 · UNPROCESSED" matrix={data.amplitude_data.original} distance={data.axes.distance} time={data.axes.time_two_way_ns} original/><Radargram title="Background-removed" subtitle="02 · NORMALIZED" matrix={data.amplitude_data.background_removed_normalized} distance={data.axes.distance} time={data.axes.time_two_way_ns}/></section>
        <p className="decimation-note">Heatmaps use a time-decimated display matrix to keep the response quick. Dimensions and RMS calculations use all stored samples.</p>
        <section id="signal-analysis" className="analysis-grid"><article className="panel rms-panel"><div className="panel-heading"><div><p className="eyebrow">TRACE ANALYSIS</p><h3>Per-trace RMS energy</h3></div><span className="metric-subtitle">Full-resolution samples</span></div><RmsChart rms={data.per_trace_rms} anomaly={data.candidate_region}/><div className="chart-legend"><span><i className="legend-line raw"/>Original</span><span><i className="legend-line processed"/>Background-removed</span><span className="band-key"/>Research region</div></article>
          <aside className="anomaly-card"><div className="anomaly-top"><span className="anomaly-icon"><Icon name="wave" size={19}/></span><span className="observation-tag">RESEARCH OBSERVATION</span></div><p className="eyebrow">EXPERIMENTAL SIGNAL ANOMALY</p><h3>Central profile region</h3><div className="distance-callout">0.92 <span>to</span> 1.08 <small>m</small></div><p className="anomaly-copy">A region selected for signal comparison across antenna heights. It is a research observation only; the data does not establish an object or confirm a detection.</p><div className="anomaly-stats"><div><span>Central mean RMS</span><strong>{fmt(data.candidate_region.mean_background_removed_rms,4)}</strong></div><div><span>Surrounding mean RMS</span><strong>{fmt(data.candidate_region.surrounding_mean_background_removed_rms,4)}</strong></div></div><div className="no-detection"><Icon name="info" size={16}/><span>Not a confirmed buried-object detection</span></div></aside></section>
        <section id="processing-details" className="details-grid"><article className="panel detail-panel"><div className="panel-heading"><div><p className="eyebrow">PROCESSING PIPELINE</p><h3>How this view is prepared</h3></div></div><div className="process-steps"><div><span>01</span><p><strong>Background removal</strong><small>Subtracts the mean across traces at each time sample.</small></p></div><div><span>02</span><p><strong>Amplitude normalization</strong><small>Scales the matrix by its maximum absolute amplitude.</small></p></div><div><span>03</span><p><strong>RMS summary</strong><small>Measures average signal energy per trace over the full record.</small></p></div></div></article><article className="panel detail-panel"><div className="panel-heading"><div><p className="eyebrow">ACQUISITION DETAILS</p><h3>{data.profile.name}</h3></div></div><dl className="acquisition-list"><div><dt>Distance axis</dt><dd>{data.axes.distance_unit}</dd></div><div><dt>Two-way time interval</dt><dd>{fmt(data.axes.time_interval_ns,6)} ns</dd></div><div><dt>Matrix orientation</dt><dd>Traces × time samples</dd></div><div><dt>Display decimation</dt><dd>1:{data.processing.display_time_sample_stride} along time</dd></div></dl></article></section>
      </>}
      {!profilesLoading&&!data&&!error&&<div className="empty-state panel">No profile data is available.</div>}
      <footer className="research-footer"><span className="footer-mark"><Icon name="info" size={17}/></span><p><strong>Research prototype — not an operational detection system.</strong><br/>Visual patterns and signal-energy summaries are exploratory. They do not confirm the presence, identity, or location of a mine or other buried object.</p><span className="footer-source">GPR · LAB VIEW</span></footer>
    </main>
    </div>
  </div>;
}
export default App;










