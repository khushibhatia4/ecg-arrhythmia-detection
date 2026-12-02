import { useEffect, useRef, useState } from "react";
import { extractSignalFromImageData } from "./imageDigitizer.js";

const CLASS_COLORS = {
  N: "var(--n)", S: "var(--s)", V: "var(--v)", F: "var(--f)", Q: "var(--q)",
};
const CLASS_HEX = { N: "#2e7d32", S: "#f9a825", V: "#c62828", F: "#6a1b9a", Q: "#546e7a" };
const ABNORMAL_BEAT_RATIO = 0.1;

export default function App() {
  const [health, setHealth] = useState(null);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [imagePreview, setImagePreview] = useState(null);
  const assessment = result ? getResultAssessment(result) : null;

  useEffect(() => {
    fetch("/api/health").then((r) => r.json()).then(setHealth).catch(() => setHealth(null));
  }, []);

  useEffect(() => {
    if (!imagePreview) return undefined;
    return () => URL.revokeObjectURL(imagePreview.src);
  }, [imagePreview]);

  async function analyzeFile(file) {
    setError(null);
    setResult(null);
    if (file.type.startsWith("image/") || /\.(png|jpe?g)$/i.test(file.name)) {
      setImagePreview({ src: URL.createObjectURL(file), name: file.name });
      return;
    }

    setImagePreview(null);
    setLoading(true);
    try {
      const form = new FormData();
      form.append("file", file);
      const res = await fetch("/api/analyze", { method: "POST", body: form });
      if (!res.ok) throw new Error((await res.json()).detail || res.statusText);
      setResult(await res.json());
    } catch (e) { setError(e.message); }
    finally { setLoading(false); }
  }

  async function analyzeRecord(record) {
    setImagePreview(null);
    setLoading(true); setError(null); setResult(null);
    try {
      const res = await fetch(`/api/analyze?record=${record}`, { method: "POST" });
      if (!res.ok) throw new Error((await res.json()).detail || res.statusText);
      setResult(await res.json());
    } catch (e) { setError(e.message); }
    finally { setLoading(false); }
  }

  async function analyzeExtractedSignal(signal) {
    setLoading(true);
    setError(null);
    setResult(null);
    try {
      const form = new FormData();
      form.append(
        "file",
        new Blob([signal.join("\n")], { type: "text/csv" }),
        "image-extracted-signal.csv",
      );
      const res = await fetch("/api/analyze", { method: "POST", body: form });
      if (!res.ok) throw new Error((await res.json()).detail || res.statusText);
      setResult(await res.json());
    } catch (e) { setError(e.message); }
    finally { setLoading(false); }
  }

  return (
    <div className="app-shell">
      <header className="topbar">
        <a className="brand" href="/" aria-label="ECG Rhythm Review home">
          <span className="brand-mark">ECG</span>
          <span>Rhythm Review</span>
        </a>
        <span className="demo-badge">EDUCATIONAL DEMO</span>
      </header>

      <main className="container">
        <section className="hero">
          <p className="eyebrow">SINGLE-LEAD ECG REVIEW</p>
          <h1>Make sense of an ECG signal.</h1>
          <p className="subtitle">
            Review a signal file, digitize one lead from an ECG image, or try the included demo record.
          </p>
        </section>

        <section className="card upload-card">
          <div className="section-heading">
            <div>
              <p className="eyebrow">START HERE</p>
              <h2>Choose an ECG file</h2>
            </div>
            <span className={`model-status ${health?.model_loaded ? "ready" : "unavailable"}`}>
              <span className="status-dot" />
              {health?.model_loaded ? "Experimental model ready" : "Model unavailable"}
            </span>
          </div>

          <div className="upload-options">
            <label className="filelabel">
              <span className="upload-icon" aria-hidden="true">↑</span>
              <span className="upload-title">Select a file</span>
              <span className="upload-help">CSV/TXT signal data · PNG/JPG image with one selectable lead</span>
              <input
                type="file"
                accept=".csv,.txt,.png,.jpg,.jpeg,image/png,image/jpeg"
                onChange={(e) => e.target.files[0] && analyzeFile(e.target.files[0])}
              />
            </label>
            <div className="demo-option">
              <span className="upload-help">No file available?</span>
              <button className="ghost" onClick={() => analyzeRecord(100)} disabled={loading}>
                Analyze demo record
              </button>
            </div>
          </div>

          <p className="privacy-note">
            Image traces are extracted in your browser and resampled for experimental analysis.
          </p>
          {loading && <p className="loading-note" role="status">Analyzing signal…</p>}
        </section>

      {error && <div className="card error">Error: {error}</div>}

      {imagePreview && (
        <ImageDigitizer
          key={imagePreview.src}
          image={imagePreview}
          disabled={loading}
          onAnalyze={analyzeExtractedSignal}
        />
      )}

      {result && (
        <>
          <section className="card waveform-card">
            <div className="section-heading">
              <div>
                <p className="eyebrow">SIGNAL OVERVIEW</p>
                <h2>ECG waveform</h2>
              </div>
              <span className="model-status">{result.summary.n_beats} beats assessed</span>
            </div>
            <ECGPlot signal={result.signal} beats={result.beats} sampleRate={result.sample_rate} />
            <div className="legend">
              {Object.entries(CLASS_COLORS).map(([k, v]) => (
                <span key={k}><span className="dot" style={{ background: v }} /> {k}</span>
              ))}
            </div>
          </section>

          <section className={`card result-summary ${assessment.tone}`} role="status" aria-live="polite">
            <p className="eyebrow">AUTOMATED SCREENING FLAG</p>
            <h2>{assessment.title}</h2>
            <p>{assessment.detail}</p>
            <p className="result-disclaimer">
              Experimental beat-level model only. It cannot diagnose or rule out a heart condition.
              Seek medical advice for health concerns.
            </p>
          </section>

          <section className="card details-card">
            <div className="section-heading">
              <div>
                <p className="eyebrow">BEAT BREAKDOWN</p>
                <h2>Classification details</h2>
              </div>
            </div>
            <div className="legend">
              {Object.entries(result.summary.class_counts).map(([k, n]) => (
                <span className="count-chip" key={k}>{k}<strong>{n}</strong></span>
              ))}
            </div>
            <BeatTable beats={result.beats} />
          </section>
        </>
      )}

        <footer className="footer-note">
          For educational use only · Not a medical device · Do not use for diagnosis or treatment decisions
        </footer>
      </main>
    </div>
  );
}

function ImageDigitizer({ image, disabled, onAnalyze }) {
  const imageRef = useRef(null);
  const stageRef = useRef(null);
  const dragStart = useRef(null);
  const [dimensions, setDimensions] = useState(null);
  const [selection, setSelection] = useState(null);
  const [duration, setDuration] = useState("");
  const [extractError, setExtractError] = useState(null);
  const [extracting, setExtracting] = useState(false);

  function imagePoint(event) {
    const bounds = stageRef.current.getBoundingClientRect();
    const img = imageRef.current;
    return {
      x: Math.max(0, Math.min(img.naturalWidth, (event.clientX - bounds.left) * img.naturalWidth / bounds.width)),
      y: Math.max(0, Math.min(img.naturalHeight, (event.clientY - bounds.top) * img.naturalHeight / bounds.height)),
    };
  }

  function startSelection(event) {
    if (!dimensions || disabled) return;
    event.currentTarget.setPointerCapture(event.pointerId);
    const point = imagePoint(event);
    dragStart.current = point;
    setSelection({ x: point.x, y: point.y, width: 0, height: 0 });
    setExtractError(null);
  }

  function updateSelection(event) {
    if (!dragStart.current) return;
    const point = imagePoint(event);
    const start = dragStart.current;
    setSelection({
      x: Math.min(start.x, point.x),
      y: Math.min(start.y, point.y),
      width: Math.abs(point.x - start.x),
      height: Math.abs(point.y - start.y),
    });
  }

  function finishSelection() {
    dragStart.current = null;
  }

  async function extractAndAnalyze() {
    setExtractError(null);
    if (!selection || selection.width < 20 || selection.height < 8) {
      setExtractError("Drag to select one ECG lead before continuing.");
      return;
    }
    if (!imageRef.current || !Number.isFinite(Number(duration))) {
      setExtractError("Enter the time span shown in your selected ECG strip.");
      return;
    }

    setExtracting(true);
    try {
      const canvas = document.createElement("canvas");
      canvas.width = Math.round(selection.width);
      canvas.height = Math.round(selection.height);
      const context = canvas.getContext("2d", { willReadFrequently: true });
      if (!context) throw new Error("Could not prepare the image for extraction.");
      context.drawImage(
        imageRef.current,
        selection.x, selection.y, selection.width, selection.height,
        0, 0, canvas.width, canvas.height,
      );
      const signal = extractSignalFromImageData(
        context.getImageData(0, 0, canvas.width, canvas.height),
        Number(duration),
      );
      await onAnalyze(signal);
    } catch (error) {
      setExtractError(error.message);
    } finally {
      setExtracting(false);
    }
  }

  const selectionStyle = selection && dimensions ? {
    left: `${selection.x / dimensions.width * 100}%`,
    top: `${selection.y / dimensions.height * 100}%`,
    width: `${selection.width / dimensions.width * 100}%`,
    height: `${selection.height / dimensions.height * 100}%`,
  } : undefined;

  return (
    <section className="card image-preview-card">
      <div className="section-heading">
        <div>
          <p className="eyebrow">IMAGE WAVEFORM EXTRACTION</p>
          <h2>{image.name}</h2>
        </div>
      </div>
      <p className="image-notice">
        Drag over one lead’s waveform, excluding labels where possible. Lead II is closest to the
        model’s training signal when available. Enter the time span covered by your selection.
        The extracted trace is approximate and must be checked visually.
      </p>
      <div
        ref={stageRef}
        className={`image-stage ${disabled ? "disabled" : ""}`}
        onPointerDown={startSelection}
        onPointerMove={updateSelection}
        onPointerUp={finishSelection}
        onPointerCancel={finishSelection}
      >
        <img
          ref={imageRef}
          src={image.src}
          alt={`ECG image ${image.name}; drag to select one lead`}
          onLoad={(event) => setDimensions({
            width: event.currentTarget.naturalWidth,
            height: event.currentTarget.naturalHeight,
          })}
          draggable="false"
        />
        {selection && <div className="crop-selection" style={selectionStyle} />}
      </div>
      <div className="digitizer-controls">
        <label className="duration-field">
          Selected strip duration (seconds)
          <input
            type="number"
            min="1"
            max="60"
            step="0.1"
            value={duration}
            onChange={(event) => setDuration(event.target.value)}
            placeholder="e.g. 2.5"
          />
        </label>
        <button onClick={extractAndAnalyze} disabled={disabled || extracting || !dimensions}>
          {extracting || disabled ? "Extracting and analyzing…" : "Extract waveform and analyze"}
        </button>
      </div>
      <p className="privacy-note">
        Resampled to 360 Hz for the single-lead experimental model. This cannot diagnose or rule out arrhythmia.
      </p>
      {extractError && <p className="error-note" role="alert">{extractError}</p>}
    </section>
  );
}

function getResultAssessment(result) {
  const counts = result.summary?.class_counts ?? {};
  const nBeats = result.summary?.n_beats ?? 0;
  const possibleAbnormalCount = (counts.S ?? 0) + (counts.V ?? 0) + (counts.F ?? 0);
  const abnormalBeatRatio = nBeats ? possibleAbnormalCount / nBeats : 0;

  if (nBeats === 0) {
    return {
      tone: "inconclusive",
      title: "No beats detected",
      detail: "This recording could not be assessed. Try a longer or clearer ECG sample.",
    };
  }
  if (abnormalBeatRatio >= ABNORMAL_BEAT_RATIO) {
    return {
      tone: "possible",
      title: "Possible ECG arrhythmia pattern flagged",
      detail: `${possibleAbnormalCount} of ${nBeats} beats (${(abnormalBeatRatio * 100).toFixed(1)}%) were classified as non-normal. This is an experimental flag, not a diagnosis.`,
    };
  }
  if ((counts.Q ?? 0) > 0) {
    return {
      tone: "inconclusive",
      title: "Some beats could not be classified",
      detail: "This result is inconclusive. A clinician can interpret the ECG in context.",
    };
  }
  return {
    tone: "clear",
    title: "Normal ECG pattern detected",
    detail: `Fewer than ${(ABNORMAL_BEAT_RATIO * 100).toFixed(0)}% of beats were classified as non-normal. This experimental result does not rule out arrhythmia.`,
  };
}

// Canvas ECG plot: draws a scrollable-free overview of the (possibly long)
// signal by downsampling to the canvas width, with a coloured tick at each
// classified beat.
function ECGPlot({ signal, beats, sampleRate }) {
  const canvasRef = useRef(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    const dpr = window.devicePixelRatio || 1;
    const w = canvas.clientWidth, h = canvas.clientHeight;
    canvas.width = w * dpr; canvas.height = h * dpr;
    const ctx = canvas.getContext("2d");
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, w, h);

    if (!signal?.length) return;
    const n = signal.length;
    let min = Infinity, max = -Infinity;
    for (const v of signal) { if (v < min) min = v; if (v > max) max = v; }
    const pad = 12;
    const yOf = (v) => pad + (1 - (v - min) / (max - min || 1)) * (h - 2 * pad);
    const xOf = (i) => (i / n) * w;

    // waveform
    ctx.strokeStyle = "#3f8ee6"; ctx.lineWidth = 1;
    ctx.beginPath();
    const step = Math.max(1, Math.floor(n / w));
    for (let i = 0; i < n; i += step) {
      const x = xOf(i), y = yOf(signal[i]);
      i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
    }
    ctx.stroke();

    // beat markers
    for (const b of beats) {
      ctx.strokeStyle = CLASS_HEX[b.label] || "#888";
      ctx.globalAlpha = b.label === "N" ? 0.35 : 0.9;
      ctx.lineWidth = b.label === "N" ? 1 : 2;
      const x = xOf(b.sample);
      ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, h); ctx.stroke();
    }
    ctx.globalAlpha = 1;
  }, [signal, beats]);

  return <canvas ref={canvasRef} />;
}

function BeatTable({ beats }) {
  // Show non-normal beats first (the clinically interesting ones), cap at 50 rows.
  const sorted = [...beats].sort((a, b) => (a.label === "N") - (b.label === "N"));
  const rows = sorted.slice(0, 20);
  return (
    <>
      <div className="table-scroll">
        <table>
          <thead>
            <tr><th>Time (s)</th><th>Predicted class</th><th>Model score*</th></tr>
          </thead>
          <tbody>
            {rows.map((b, i) => (
              <tr key={i}>
                <td>{b.time_s.toFixed(2)}</td>
                <td><span className="pill" style={{ background: CLASS_HEX[b.label] }}>
                  {b.label} — {b.label_name}</span></td>
                <td>{(b.confidence * 100).toFixed(1)}%</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {beats.length > rows.length && (
        <p className="table-note">Showing the first {rows.length} of {beats.length} beats.</p>
      )}
      <p className="table-note">* Model score is not a calibrated medical probability.</p>
    </>
  );
}
