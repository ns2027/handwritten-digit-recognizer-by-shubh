import { useEffect, useRef, useState, useCallback } from "react";
import axios from "axios";
import { toast } from "sonner";
import {
  Eraser,
  Upload,
  CpuIcon,
  History as HistoryIcon,
  Sparkles,
  Loader2,
  Trash2,
  ArrowRight,
  Binary,
  Hash,
} from "lucide-react";
import DrawingCanvas from "@/components/DrawingCanvas";
import ProbabilityChart from "@/components/ProbabilityChart";

const API = `${process.env.REACT_APP_BACKEND_URL}/api`;

function Card({ children, className = "", testId }) {
  return (
    <div
      data-testid={testId}
      className={`bg-white border border-[#111]/10 mv-shadow-hard p-6 flex flex-col ${className}`}
    >
      {children}
    </div>
  );
}

function Overline({ children, testId }) {
  return (
    <span
      data-testid={testId}
      className="text-[11px] tracking-[0.25em] uppercase font-bold text-[#666] font-mono"
    >
      {children}
    </span>
  );
}

export default function DigitRecognizer() {
  const canvasWrapperRef = useRef(null);
  const fileInputRef = useRef(null);

  const [mode, setMode] = useState("single"); // "single" | "multi"
  const [prediction, setPrediction] = useState(null);
  const [probabilities, setProbabilities] = useState(Array(10).fill(0));
  const [confidence, setConfidence] = useState(0);
  const [sourceLabel, setSourceLabel] = useState("awaiting input");
  const [loading, setLoading] = useState(false);
  const [history, setHistory] = useState([]);
  const [modelInfo, setModelInfo] = useState(null);
  const [modelReady, setModelReady] = useState(false);

  // Multi-digit state
  const [multiResult, setMultiResult] = useState(null); // { composite_number, overall_confidence, digits, thumbnail }
  const [selectedDigitIdx, setSelectedDigitIdx] = useState(0);
  const [multiHistory, setMultiHistory] = useState([]);
  const [historyTab, setHistoryTab] = useState("single"); // "single" | "multi"

  const loadHistory = useCallback(async () => {
    try {
      const res = await axios.get(`${API}/history`, { params: { limit: 12 } });
      setHistory(res.data || []);
    } catch (e) {
      console.error("history fetch failed", e);
    }
  }, []);

  const loadMultiHistory = useCallback(async () => {
    try {
      const res = await axios.get(`${API}/history/multi`, { params: { limit: 12 } });
      setMultiHistory(res.data || []);
    } catch (e) {
      console.error("multi-history fetch failed", e);
    }
  }, []);

  const loadModelInfo = useCallback(async () => {
    try {
      const res = await axios.get(`${API}/model-info`);
      setModelInfo(res.data);
      setModelReady(Boolean(res.data?.ready));
    } catch (e) {
      console.error("model-info fetch failed", e);
    }
  }, []);

  useEffect(() => {
    loadHistory();
    loadMultiHistory();
    loadModelInfo();
    const t = setInterval(() => {
      if (!modelReady) loadModelInfo();
    }, 5000);
    return () => clearInterval(t);
  }, [loadHistory, loadMultiHistory, loadModelInfo, modelReady]);

  const getCanvasDataURL = () => {
    const wrapper = canvasWrapperRef.current;
    if (!wrapper) return null;
    const canvas = wrapper.querySelector("canvas");
    if (!canvas) return null;
    return canvas.toDataURL("image/png");
  };

  const isCanvasEmpty = () => {
    const wrapper = canvasWrapperRef.current;
    if (!wrapper) return true;
    const canvas = wrapper.querySelector("canvas");
    if (!canvas) return true;
    return canvas.__isEmpty ? canvas.__isEmpty() : false;
  };

  const applyResult = (data, source) => {
    setPrediction(data.predicted_digit);
    setProbabilities(data.probabilities);
    setConfidence(data.confidence);
    setSourceLabel(source);
    setMultiResult(null);
  };

  const applyMultiResult = (data, source) => {
    setMultiResult(data);
    setSelectedDigitIdx(0);
    setSourceLabel(source);
    setPrediction(null);
    if (data.digits.length > 0) {
      setProbabilities(data.digits[0].probabilities);
    } else {
      setProbabilities(Array(10).fill(0));
    }
  };

  const predictCanvas = async () => {
    if (!modelReady) {
      toast.error("Model is still warming up. Please wait a moment.");
      return;
    }
    if (isCanvasEmpty()) {
      toast.error(mode === "multi" ? "Draw some digits first." : "Draw a digit first.");
      return;
    }
    const dataURL = getCanvasDataURL();
    if (!dataURL) return;
    setLoading(true);
    try {
      if (mode === "multi") {
        const res = await axios.post(`${API}/predict/multi`, {
          image_base64: dataURL,
          source: "canvas",
        });
        applyMultiResult(res.data, "canvas");
        toast.success(
          res.data.composite_number
            ? `Number: ${res.data.composite_number}`
            : "No digits detected — try drawing larger strokes."
        );
        loadMultiHistory();
      } else {
        const res = await axios.post(`${API}/predict`, {
          image_base64: dataURL,
          source: "canvas",
        });
        applyResult(res.data, "canvas");
        toast.success(`Prediction: ${res.data.predicted_digit}`);
        loadHistory();
      }
    } catch (e) {
      toast.error(e?.response?.data?.detail || "Prediction failed.");
    } finally {
      setLoading(false);
    }
  };

  const predictUpload = async (file) => {
    if (!modelReady) {
      toast.error("Model is still warming up.");
      return;
    }
    const form = new FormData();
    form.append("file", file);
    setLoading(true);
    try {
      if (mode === "multi") {
        const res = await axios.post(`${API}/predict/multi/upload`, form, {
          headers: { "Content-Type": "multipart/form-data" },
        });
        applyMultiResult(res.data, "upload");
        toast.success(
          res.data.composite_number
            ? `Number: ${res.data.composite_number}`
            : "No digits detected."
        );
        loadMultiHistory();
      } else {
        const res = await axios.post(`${API}/predict/upload`, form, {
          headers: { "Content-Type": "multipart/form-data" },
        });
        applyResult(res.data, "upload");
        toast.success(`Prediction: ${res.data.predicted_digit}`);
        loadHistory();
      }
    } catch (e) {
      toast.error(e?.response?.data?.detail || "Prediction failed.");
    } finally {
      setLoading(false);
    }
  };

  const onUploadClick = () => fileInputRef.current?.click();
  const onFileSelected = (e) => {
    const f = e.target.files?.[0];
    if (f) predictUpload(f);
    e.target.value = "";
  };

  const onDrop = (e) => {
    e.preventDefault();
    const f = e.dataTransfer.files?.[0];
    if (f) predictUpload(f);
  };

  const onClearHistory = async () => {
    try {
      if (historyTab === "multi") {
        await axios.delete(`${API}/history/multi`);
        setMultiHistory([]);
      } else {
        await axios.delete(`${API}/history`);
        setHistory([]);
      }
      toast.success("History cleared.");
    } catch (e) {
      toast.error("Could not clear history.");
    }
  };

  const onSelectDigit = (idx) => {
    if (!multiResult || idx < 0 || idx >= multiResult.digits.length) return;
    setSelectedDigitIdx(idx);
    setProbabilities(multiResult.digits[idx].probabilities);
  };

  const acc = modelInfo?.test_accuracy;
  const accPct = acc != null ? (acc * 100).toFixed(2) : "—";

  return (
    <div className="min-h-screen w-full bg-[#FAFAFA] mv-grid-bg">
      {/* ===== Header ===== */}
      <header className="max-w-7xl mx-auto px-4 md:px-8 pt-10 pb-6">
        <div className="flex flex-col md:flex-row md:items-end md:justify-between gap-4">
          <div>
            <div className="flex items-center gap-3">
              <div className="h-6 w-6 bg-[#E63946] rotate-45" />
              <Overline>Kaggle · MNIST · Digit Recognizer</Overline>
            </div>
            <h1
              className="mt-3 font-heading text-4xl sm:text-5xl lg:text-6xl tracking-tighter font-extrabold uppercase leading-[0.95]"
              style={{ fontFamily: "var(--font-heading)" }}
              data-testid="app-title"
            >
              MNIST Vision<span className="text-[#E63946]">.</span>
            </h1>
            <p className="mt-3 max-w-xl text-sm text-[#444]">
              A professional handwritten digit recognizer powered by a custom PyTorch CNN trained on 60,000
              MNIST samples. Draw or upload — single digits or full multi-digit numbers, segmented and
              classified per-digit.
            </p>
          </div>
          <div className="flex items-center gap-3">
            <div
              className="border border-[#111] px-4 py-2 bg-white font-mono text-xs uppercase tracking-widest"
              data-testid="model-status-badge"
            >
              <span
                className={`inline-block h-2 w-2 mr-2 ${
                  modelReady ? "bg-[#2a9d8f]" : "bg-[#E63946] animate-pulse"
                }`}
              />
              {modelReady ? "Model online" : "Warming up"}
            </div>
            <div className="border border-[#111] px-4 py-2 bg-[#111] text-white font-mono text-xs uppercase tracking-widest">
              acc · {accPct}%
            </div>
          </div>
        </div>
      </header>

      {/* ===== Bento grid ===== */}
      <main className="max-w-7xl mx-auto px-4 md:px-8 pb-16 grid grid-cols-1 md:grid-cols-12 gap-4 md:gap-6">
        {/* Canvas widget */}
        <Card testId="canvas-widget" className="md:col-span-7 lg:col-span-7">
          <div className="flex items-start justify-between mb-4 gap-4 flex-wrap">
            <div>
              <Overline>01 · Input</Overline>
              <h2
                className="text-2xl sm:text-3xl tracking-tight font-bold"
                style={{ fontFamily: "var(--font-heading)" }}
              >
                {mode === "multi" ? "Draw a number" : "Draw your digit"}
              </h2>
              {mode === "multi" && (
                <p className="text-xs font-mono text-[#666] mt-1">
                  Tip — leave a clear gap between digits for best segmentation.
                </p>
              )}
            </div>
            <div
              className="inline-flex border-2 border-[#111] bg-white"
              role="tablist"
              data-testid="mode-toggle"
            >
              <button
                type="button"
                onClick={() => setMode("single")}
                className={`px-3 py-2 font-mono text-[11px] uppercase tracking-widest font-bold transition-colors flex items-center gap-2 ${
                  mode === "single"
                    ? "bg-[#111] text-white"
                    : "text-[#111] hover:bg-[#f3f3f3]"
                }`}
                data-testid="mode-single-button"
              >
                <Hash size={12} strokeWidth={2.5} /> Single
              </button>
              <button
                type="button"
                onClick={() => setMode("multi")}
                className={`px-3 py-2 font-mono text-[11px] uppercase tracking-widest font-bold transition-colors flex items-center gap-2 border-l-2 border-[#111] ${
                  mode === "multi"
                    ? "bg-[#E63946] text-white"
                    : "text-[#111] hover:bg-[#f3f3f3]"
                }`}
                data-testid="mode-multi-button"
              >
                <Binary size={12} strokeWidth={2.5} /> Multi-digit
              </button>
            </div>
          </div>
          <div ref={canvasWrapperRef} className="flex-1 flex items-center">
            <DrawingCanvas size={480} />
          </div>
          <div className="flex flex-wrap gap-3 mt-6">
            <button
              type="button"
              onClick={predictCanvas}
              disabled={loading || !modelReady}
              className="inline-flex items-center gap-2 bg-[#E63946] text-white font-mono text-sm uppercase tracking-wider font-bold py-3 px-6 border border-[#E63946] hover:bg-[#111] hover:border-[#111] transition-colors disabled:opacity-60 disabled:cursor-not-allowed"
              data-testid="predict-button"
            >
              {loading ? (
                <Loader2 className="animate-spin" size={16} strokeWidth={2.5} />
              ) : (
                <Sparkles size={16} strokeWidth={2.5} />
              )}
              {mode === "multi" ? "Recognize number" : "Recognize digit"}
              <ArrowRight size={16} strokeWidth={2.5} />
            </button>
            <button
              type="button"
              onClick={onUploadClick}
              className="inline-flex items-center gap-2 bg-transparent text-[#111] font-mono text-sm uppercase tracking-wider font-bold py-3 px-6 border-2 border-[#111] hover:bg-[#111] hover:text-white transition-colors"
              data-testid="upload-button"
            >
              <Upload size={16} strokeWidth={2.5} /> Upload image
            </button>
            <input
              ref={fileInputRef}
              type="file"
              accept="image/*"
              className="hidden"
              onChange={onFileSelected}
              data-testid="file-input"
            />
          </div>
        </Card>

        {/* Prediction + probability widget */}
        <Card testId="prediction-widget" className="md:col-span-5 lg:col-span-5">
          <Overline>02 · Output</Overline>
          <h2
            className="text-2xl sm:text-3xl tracking-tight font-bold mt-1"
            style={{ fontFamily: "var(--font-heading)" }}
          >
            {mode === "multi" ? "Number" : "Prediction"}
          </h2>

          {mode === "single" && (
            <div className="mt-5 flex items-center gap-6">
              <div
                className="relative flex items-center justify-center w-32 h-32 bg-[#111] text-white border-2 border-[#111] mv-shadow-heavy"
                data-testid="predicted-digit-card"
              >
                <span
                  className="text-[88px] leading-none font-extrabold"
                  style={{ fontFamily: "var(--font-heading)" }}
                >
                  {prediction ?? "·"}
                </span>
                {prediction != null && (
                  <span className="absolute -top-3 -right-3 bg-[#E63946] text-white px-2 py-1 text-[10px] font-bold uppercase tracking-widest">
                    digit
                  </span>
                )}
              </div>
              <div className="flex-1">
                <Overline>Confidence</Overline>
                <div className="mt-1 text-4xl font-extrabold" style={{ fontFamily: "var(--font-heading)" }}>
                  {prediction != null ? `${(confidence * 100).toFixed(1)}%` : "—"}
                </div>
                <div className="mt-2 text-xs tracking-widest uppercase text-[#666]">
                  source · {sourceLabel}
                </div>
              </div>
            </div>
          )}

          {mode === "multi" && (
            <div className="mt-5" data-testid="multi-prediction-area">
              <div
                className="bg-[#111] text-white border-2 border-[#111] mv-shadow-heavy px-6 py-5 flex items-baseline gap-4 flex-wrap"
                data-testid="composite-number-card"
              >
                <Overline>
                  <span className="text-[#999]">composite</span>
                </Overline>
                <span
                  className="text-[64px] sm:text-[80px] leading-none font-extrabold tracking-tight break-all"
                  style={{ fontFamily: "var(--font-heading)" }}
                >
                  {multiResult?.composite_number || "·"}
                </span>
                <span className="ml-auto text-xs tracking-widest uppercase text-[#999]">
                  {multiResult ? `${multiResult.digits.length} digit${multiResult.digits.length === 1 ? "" : "s"}` : "—"}
                </span>
              </div>

              <div className="mt-4 flex items-center justify-between">
                <Overline>Per-digit segments</Overline>
                <span className="text-[11px] font-mono text-[#999]">
                  {multiResult ? `overall · ${(multiResult.overall_confidence * 100).toFixed(1)}%` : ""}
                </span>
              </div>

              <div className="mt-2 flex gap-2 overflow-x-auto py-2" data-testid="digit-segments">
                {multiResult && multiResult.digits.length > 0 ? (
                  multiResult.digits.map((d, idx) => (
                    <button
                      key={idx}
                      type="button"
                      onClick={() => onSelectDigit(idx)}
                      className={`flex-shrink-0 w-20 border-2 p-2 transition-colors text-left ${
                        idx === selectedDigitIdx
                          ? "border-[#E63946] bg-[#fff6f6]"
                          : "border-[#e5e5e5] bg-white hover:border-[#111]"
                      }`}
                      data-testid={`digit-segment-${idx}`}
                    >
                      <img
                        src={d.thumbnail}
                        alt={`segment ${idx}`}
                        className="w-full h-14 object-contain bg-white"
                      />
                      <div
                        className="mt-1 text-2xl font-extrabold leading-none text-[#111]"
                        style={{ fontFamily: "var(--font-heading)" }}
                      >
                        {d.digit}
                      </div>
                      <div className="text-[10px] font-mono text-[#666]">
                        {(d.confidence * 100).toFixed(0)}%
                      </div>
                    </button>
                  ))
                ) : (
                  <div className="text-xs font-mono text-[#999] py-4">
                    Draw or upload a multi-digit number, then hit recognize.
                  </div>
                )}
              </div>
              <div className="mt-2 text-xs tracking-widest uppercase text-[#666]">
                source · {sourceLabel}
              </div>
            </div>
          )}

          <div className="mt-6 border-t border-dashed border-[#e5e5e5] pt-5 flex-1">
            <div className="flex items-center justify-between mb-3">
              <Overline>
                {mode === "multi" && multiResult && multiResult.digits.length > 0
                  ? `Probabilities · segment #${selectedDigitIdx + 1}`
                  : "Class probabilities"}
              </Overline>
              <span className="text-[11px] text-[#999] font-mono">0–9 · softmax</span>
            </div>
            <ProbabilityChart
              probabilities={probabilities}
              prediction={
                mode === "multi"
                  ? multiResult?.digits?.[selectedDigitIdx]?.digit ?? null
                  : prediction
              }
            />
          </div>
        </Card>

        {/* Upload / drop zone widget */}
        <Card testId="upload-widget" className="md:col-span-6 lg:col-span-4">
          <Overline>03 · Upload</Overline>
          <h3
            className="text-xl sm:text-2xl tracking-tight font-semibold mt-1"
            style={{ fontFamily: "var(--font-heading)" }}
          >
            Drop an image
          </h3>
          <div
            onDragOver={(e) => e.preventDefault()}
            onDrop={onDrop}
            onClick={onUploadClick}
            className="mt-4 flex-1 border-2 border-dashed border-[#111]/40 hover:border-[#E63946] hover:bg-[#fff6f6] transition-colors p-6 flex flex-col items-center justify-center text-center cursor-pointer min-h-[160px]"
            data-testid="dropzone"
          >
            <Upload size={28} strokeWidth={2} className="text-[#111]" />
            <p className="mt-3 font-mono text-sm">Drag &amp; drop · or click to browse</p>
            <p className="mt-1 font-mono text-xs text-[#999]">PNG, JPEG · any size · ideally dark digit on light bg</p>
          </div>
        </Card>

        {/* Model info widget */}
        <Card testId="model-info-widget" className="md:col-span-6 lg:col-span-4">
          <div className="flex items-center justify-between">
            <Overline>04 · Architecture</Overline>
            <CpuIcon size={20} strokeWidth={2} className="text-[#666]" />
          </div>
          <h3
            className="text-xl sm:text-2xl tracking-tight font-semibold mt-1"
            style={{ fontFamily: "var(--font-heading)" }}
          >
            PyTorch CNN
          </h3>
          <pre className="mt-4 bg-[#111] text-[#f4f4f4] text-[11px] font-mono p-4 overflow-auto whitespace-pre-wrap leading-relaxed">
{modelInfo?.architecture || "Loading architecture…"}
          </pre>
          <dl className="mt-4 grid grid-cols-2 gap-x-4 gap-y-2 text-xs font-mono">
            <dt className="text-[#999] uppercase tracking-widest">Framework</dt>
            <dd className="text-right">{modelInfo?.framework?.replace("PyTorch ", "pt ") ?? "—"}</dd>
            <dt className="text-[#999] uppercase tracking-widest">Input</dt>
            <dd className="text-right">{modelInfo?.input_shape ?? "—"}</dd>
            <dt className="text-[#999] uppercase tracking-widest">Optimizer</dt>
            <dd className="text-right">{modelInfo?.optimizer ?? "—"}</dd>
            <dt className="text-[#999] uppercase tracking-widest">Train samples</dt>
            <dd className="text-right">{modelInfo?.train_samples?.toLocaleString() ?? "—"}</dd>
            <dt className="text-[#999] uppercase tracking-widest">Test acc</dt>
            <dd className="text-right text-[#E63946] font-bold">{accPct}%</dd>
          </dl>
        </Card>

        {/* History widget */}
        <Card testId="history-widget" className="md:col-span-12 lg:col-span-4">
          <div className="flex items-center justify-between">
            <div>
              <Overline>05 · Ledger</Overline>
              <h3
                className="text-xl sm:text-2xl tracking-tight font-semibold mt-1"
                style={{ fontFamily: "var(--font-heading)" }}
              >
                Recent predictions
              </h3>
            </div>
            <div className="flex items-center gap-2">
              <HistoryIcon size={20} strokeWidth={2} className="text-[#666]" />
              {((historyTab === "single" && history.length > 0) ||
                (historyTab === "multi" && multiHistory.length > 0)) && (
                <button
                  onClick={onClearHistory}
                  className="p-2 border border-transparent hover:border-[#111] transition-colors"
                  title="Clear history"
                  data-testid="clear-history-button"
                >
                  <Trash2 size={16} strokeWidth={2} className="text-[#E63946]" />
                </button>
              )}
            </div>
          </div>

          <div className="mt-3 inline-flex border-2 border-[#111] bg-white" data-testid="history-tabs">
            <button
              type="button"
              onClick={() => setHistoryTab("single")}
              className={`px-3 py-1.5 font-mono text-[11px] uppercase tracking-widest font-bold transition-colors ${
                historyTab === "single" ? "bg-[#111] text-white" : "text-[#111] hover:bg-[#f3f3f3]"
              }`}
              data-testid="history-tab-single"
            >
              Single · {history.length}
            </button>
            <button
              type="button"
              onClick={() => setHistoryTab("multi")}
              className={`px-3 py-1.5 font-mono text-[11px] uppercase tracking-widest font-bold transition-colors border-l-2 border-[#111] ${
                historyTab === "multi" ? "bg-[#E63946] text-white" : "text-[#111] hover:bg-[#f3f3f3]"
              }`}
              data-testid="history-tab-multi"
            >
              Multi · {multiHistory.length}
            </button>
          </div>

          <div className="mt-4 flex-1 overflow-y-auto max-h-[360px]" data-testid="history-list">
            {historyTab === "single" ? (
              history.length === 0 ? (
                <div className="h-full flex items-center justify-center text-[#999] font-mono text-xs uppercase tracking-widest py-8">
                  No predictions yet
                </div>
              ) : (
                <ul className="space-y-2">
                  {history.map((h) => (
                    <li
                      key={h.id}
                      className="flex items-center gap-3 border border-[#e5e5e5] p-2 bg-[#fafafa] hover:border-[#111] transition-colors"
                      data-testid={`history-item-${h.id}`}
                    >
                      <img
                        src={h.thumbnail}
                        alt={`digit ${h.predicted_digit}`}
                        className="w-12 h-12 bg-white border border-[#e5e5e5] object-contain"
                      />
                      <div className="flex-1">
                        <div className="flex items-baseline justify-between">
                          <span
                            className="text-2xl font-extrabold text-[#E63946]"
                            style={{ fontFamily: "var(--font-heading)" }}
                          >
                            {h.predicted_digit}
                          </span>
                          <span className="text-[11px] font-mono uppercase text-[#999]">{h.source}</span>
                        </div>
                        <div className="text-[11px] font-mono text-[#666]">
                          confidence · {(h.confidence * 100).toFixed(1)}%
                        </div>
                      </div>
                    </li>
                  ))}
                </ul>
              )
            ) : multiHistory.length === 0 ? (
              <div className="h-full flex items-center justify-center text-[#999] font-mono text-xs uppercase tracking-widest py-8">
                No multi-digit predictions yet
              </div>
            ) : (
              <ul className="space-y-2">
                {multiHistory.map((h) => (
                  <li
                    key={h.id}
                    className="flex items-center gap-3 border border-[#e5e5e5] p-2 bg-[#fafafa] hover:border-[#111] transition-colors"
                    data-testid={`multi-history-item-${h.id}`}
                  >
                    <img
                      src={h.thumbnail}
                      alt={`number ${h.composite_number}`}
                      className="w-16 h-12 bg-white border border-[#e5e5e5] object-contain"
                    />
                    <div className="flex-1">
                      <div className="flex items-baseline justify-between">
                        <span
                          className="text-2xl font-extrabold text-[#E63946] break-all"
                          style={{ fontFamily: "var(--font-heading)" }}
                        >
                          {h.composite_number || "—"}
                        </span>
                        <span className="text-[11px] font-mono uppercase text-[#999]">{h.source}</span>
                      </div>
                      <div className="text-[11px] font-mono text-[#666]">
                        {h.digits.length} digit{h.digits.length === 1 ? "" : "s"} · overall ·{" "}
                        {(h.overall_confidence * 100).toFixed(1)}%
                      </div>
                    </div>
                  </li>
                ))}
              </ul>
            )}
          </div>
        </Card>
      </main>

      <footer className="max-w-7xl mx-auto px-4 md:px-8 pb-10">
        <div className="border-t border-[#111]/10 pt-6 flex flex-col md:flex-row items-start md:items-center justify-between gap-4">
          <p className="text-xs font-mono text-[#666]">
            Trained on the Kaggle Digit Recognizer / MNIST dataset · Model runs locally on FastAPI + PyTorch.
          </p>
          <p className="text-xs font-mono text-[#999] uppercase tracking-widest">
            MNIST Vision · v1.0
          </p>
        </div>
      </footer>
    </div>
  );
}
