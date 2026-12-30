import { type ChangeEvent, useEffect, useMemo, useRef, useState } from 'react';
import { BarChart3, Download, Layers, Upload } from 'lucide-react';
import { assaylinkApi, downloadTextFile, SecBatchResult } from '../api/client';
import { arrayExtent, QcAlarmList, QcPill } from './QcBadge';

interface Props {
  lang: 'zh' | 'en';
  secData: SecBatchResult | null;
  sessionEpoch: number;
  onSecLoaded: (res: SecBatchResult) => void;
  onError: (msg: string | null) => void;
}

const SPECIES_COLOR: Record<string, string> = {
  HMW: '#D97706',
  Monomer: '#0F766E',
  LMW: '#64748B',
};

const METHOD_LABEL: Record<string, string> = {
  emg_deconvolution: 'EMG Deconv',
  gaussian_deconvolution: 'Gaussian Deconv',
  perpendicular_drop: 'Perp Drop',
};

export function SecPurityPanel({ lang, secData, sessionEpoch, onSecLoaded, onError }: Props) {
  const [busy, setBusy] = useState(false);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [showBaseline, setShowBaseline] = useState(false);
  const [deconvMode, setDeconvMode] = useState<'auto' | 'emg' | 'gaussian' | 'perpendicular'>('auto');
  const [baseMode, setBaseMode] = useState<'asls' | 'linear'>('asls');
  const reqGenRef = useRef(0);
  const epochRef = useRef(sessionEpoch);
  const abortRef = useRef<AbortController | null>(null);
  const fileRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    epochRef.current = sessionEpoch;
    abortRef.current?.abort();
    abortRef.current = null;
    reqGenRef.current += 1;
    setBusy(false);
  }, [sessionEpoch]);

  useEffect(() => {
    return () => {
      abortRef.current?.abort();
    };
  }, []);

  const focusSample = useMemo(() => {
    if (!secData?.samples.length) return null;
    return secData.samples.find((s) => s.sample_id === selectedId) ?? secData.samples[0];
  }, [secData, selectedId]);

  const loadDemo = async (sampleName: string, voidX?: number) => {
    const startEpoch = epochRef.current;
    const reqId = ++reqGenRef.current;
    abortRef.current?.abort();
    const ctrl = new AbortController();
    abortRef.current = ctrl;
    setBusy(true);
    onError(null);
    try {
      const txt = await assaylinkApi.getSample(sampleName);
      if (ctrl.signal.aborted || reqId !== reqGenRef.current || startEpoch !== epochRef.current) return;
      const res = await assaylinkApi.fitSec({
        text: txt,
        filename: sampleName,
        void_volume_x: voidX,
        baseline_mode: baseMode,
        deconvolution_mode: deconvMode,
        is_demo: true,
      });
      if (ctrl.signal.aborted || reqId !== reqGenRef.current || startEpoch !== epochRef.current) return;
      onSecLoaded(res);
      setSelectedId(res.samples[0]?.sample_id ?? null);
    } catch (e) {
      if (!ctrl.signal.aborted && reqId === reqGenRef.current && startEpoch === epochRef.current) {
        onError(e instanceof Error ? e.message : String(e));
      }
    } finally {
      if (reqId === reqGenRef.current && startEpoch === epochRef.current) setBusy(false);
    }
  };

  const handleDeconvSwitch = async (nextMode: 'auto' | 'emg' | 'gaussian' | 'perpendicular') => {
    const prevMode = deconvMode;
    setDeconvMode(nextMode);
    if (!secData) return;
    const startEpoch = epochRef.current;
    const reqId = ++reqGenRef.current;
    abortRef.current?.abort();
    const ctrl = new AbortController();
    abortRef.current = ctrl;
    setBusy(true);
    onError(null);
    try {
      const res = await assaylinkApi.refitSec({ deconvolution_mode: nextMode, baseline_mode: baseMode }, ctrl.signal);
      if (ctrl.signal.aborted || reqId !== reqGenRef.current || startEpoch !== epochRef.current) return;
      onSecLoaded(res);
    } catch (e) {
      if (!ctrl.signal.aborted && reqId === reqGenRef.current && startEpoch === epochRef.current) {
        setDeconvMode(prevMode);
        onError(e instanceof Error ? e.message : String(e));
      }
    } finally {
      if (reqId === reqGenRef.current && startEpoch === epochRef.current) setBusy(false);
    }
  };

  const handleBaselineSwitch = async (nextBase: 'asls' | 'linear') => {
    const prevBase = baseMode;
    setBaseMode(nextBase);
    if (!secData) return;
    const startEpoch = epochRef.current;
    const reqId = ++reqGenRef.current;
    abortRef.current?.abort();
    const ctrl = new AbortController();
    abortRef.current = ctrl;
    setBusy(true);
    onError(null);
    try {
      const res = await assaylinkApi.refitSec({ baseline_mode: nextBase, deconvolution_mode: deconvMode }, ctrl.signal);
      if (ctrl.signal.aborted || reqId !== reqGenRef.current || startEpoch !== epochRef.current) return;
      onSecLoaded(res);
    } catch (e) {
      if (!ctrl.signal.aborted && reqId === reqGenRef.current && startEpoch === epochRef.current) {
        setBaseMode(prevBase);
        onError(e instanceof Error ? e.message : String(e));
      }
    } finally {
      if (reqId === reqGenRef.current && startEpoch === epochRef.current) setBusy(false);
    }
  };

  const handleUpload = async (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const startEpoch = epochRef.current;
    const reqId = ++reqGenRef.current;
    abortRef.current?.abort();
    const ctrl = new AbortController();
    abortRef.current = ctrl;
    setBusy(true);
    onError(null);
    try {
      const res = (await assaylinkApi.uploadFile('sec', file, {
        baseline_mode: baseMode,
        deconvolution_mode: deconvMode,
        signal: ctrl.signal,
      })) as SecBatchResult;
      if (ctrl.signal.aborted || reqId !== reqGenRef.current || startEpoch !== epochRef.current) return;
      onSecLoaded(res);
      setSelectedId(res.samples[0]?.sample_id ?? null);
    } catch (err) {
      if (!ctrl.signal.aborted && reqId === reqGenRef.current && startEpoch === epochRef.current) {
        onError(err instanceof Error ? err.message : String(err));
      }
    } finally {
      if (reqId === reqGenRef.current && startEpoch === epochRef.current) setBusy(false);
      e.target.value = '';
    }
  };

  const handleExportSvg = async () => {
    if (!focusSample) return;
    try {
      const { svg } = await assaylinkApi.exportSvg({ modality: 'sec', sample_id: focusSample.sample_id });
      downloadTextFile(`${focusSample.sample_id}_sec.svg`, svg, 'image/svg+xml;charset=utf-8');
    } catch (err) {
      onError(err instanceof Error ? err.message : String(err));
    }
  };

  const chart = useMemo(() => {
    if (!focusSample) return null;
    const xs = focusSample.trace.x ?? [];
    const yCorr = focusSample.trace.corrected_signal ?? [];
    if (xs.length < 2 || yCorr.length !== xs.length) return null;
    const yRaw = focusSample.trace.raw_signal?.length === xs.length ? focusSample.trace.raw_signal : yCorr;
    const yBase = focusSample.trace.baseline?.length === xs.length ? focusSample.trace.baseline : xs.map(() => 0);
    const yFit = focusSample.trace.fitted_signal?.length === xs.length ? focusSample.trace.fitted_signal : yCorr;
    const residuals = focusSample.trace.residuals?.length === xs.length ? focusSample.trace.residuals : [];
    const rawComponents = focusSample.trace.components ?? [];
    const components = rawComponents.filter((c) => Array.isArray(c.y_fit) && c.y_fit.length === xs.length);
    const hasDeconv =
      components.length > 0 &&
      components.length === rawComponents.length &&
      residuals.length === xs.length &&
      (focusSample.integration_method === 'emg_deconvolution' ||
        focusSample.integration_method === 'gaussian_deconvolution');

    const W = 720;
    const H = hasDeconv ? 405 : 335;
    const ml = 58;
    const mr = 20;
    const mt = 18;
    const mainH = hasDeconv ? 245 : 282;
    const gap = 22;
    const resH = 74;
    const pw = W - ml - mr;
    const resTop = mt + mainH + gap;

    const [xmin, xmax] = arrayExtent(xs);
    let [yLo, yHi] = arrayExtent(yCorr, 0, 0);
    [yLo, yHi] = arrayExtent(yFit, yLo, yHi);
    if (showBaseline) {
      [yLo, yHi] = arrayExtent(yRaw, yLo, yHi);
    }
    const ymax = yHi > 0 ? yHi * 1.14 : 10;
    const ymin = Math.min(0, yLo);
    const [rLo, rHi] = arrayExtent(residuals, 0, 0);
    const rAbs = Math.max(Math.abs(rLo), Math.abs(rHi), 0.5) * 1.25;

    const sx = (v: number) => ml + ((v - xmin) / Math.max(xmax - xmin, 1e-6)) * pw;
    const sy = (v: number) => mt + mainH - ((v - ymin) / Math.max(ymax - ymin, 1e-6)) * mainH;
    const sr = (v: number) => resTop + resH / 2 - (v / rAbs) * (resH / 2);

    const step = Math.max(1, Math.floor(xs.length / 320));
    const sampledIdx: number[] = [];
    for (let i = 0; i < xs.length; i += step) sampledIdx.push(i);
    if (sampledIdx[sampledIdx.length - 1] !== xs.length - 1) sampledIdx.push(xs.length - 1);

    const tracePts = sampledIdx.map((i) => `${sx(xs[i]).toFixed(1)},${sy(yCorr[i]).toFixed(1)}`).join(' ');
    const fitPts = sampledIdx.map((i) => `${sx(xs[i]).toFixed(1)},${sy(yFit[i]).toFixed(1)}`).join(' ');
    const basePts = sampledIdx.map((i) => `${sx(xs[i]).toFixed(1)},${sy(yBase[i]).toFixed(1)}`).join(' ');
    const rawPts = sampledIdx.map((i) => `${sx(xs[i]).toFixed(1)},${sy(yRaw[i]).toFixed(1)}`).join(' ');
    const resPts = residuals.length
      ? sampledIdx
          .filter((i) => i < residuals.length)
          .map((i) => `${sx(xs[i]).toFixed(1)},${sr(residuals[i]).toFixed(1)}`)
          .join(' ')
      : '';

    const compShapes = hasDeconv
      ? components.map((comp) => {
          const pts: string[] = [`${sx(xs[0]).toFixed(1)},${sy(0).toFixed(1)}`];
          const linePts: string[] = [];
          for (const i of sampledIdx) {
            const px = sx(xs[i]).toFixed(1);
            const py = sy(comp.y_fit[i] ?? 0).toFixed(1);
            pts.push(`${px},${py}`);
            linePts.push(`${px},${py}`);
          }
          pts.push(`${sx(xs[xs.length - 1]).toFixed(1)},${sy(0).toFixed(1)}`);
          return {
            comp,
            poly: pts.join(' '),
            line: linePts.join(' '),
            color: SPECIES_COLOR[comp.species] || '#2563EB',
          };
        })
      : [];

    const perpPolygons = !hasDeconv
      ? focusSample.peaks.map((pk) => {
          const lb = Math.max(0, Math.min(xs.length - 1, pk.start_idx));
          const rb = Math.max(lb, Math.min(xs.length - 1, pk.end_idx));
          const pts: string[] = [`${sx(xs[lb]).toFixed(1)},${sy(0).toFixed(1)}`];
          for (let i = lb; i <= rb; i++) {
            pts.push(`${sx(xs[i]).toFixed(1)},${sy(yCorr[i]).toFixed(1)}`);
          }
          pts.push(`${sx(xs[rb]).toFixed(1)},${sy(0).toFixed(1)}`);
          return { pk, points: pts.join(' '), color: SPECIES_COLOR[pk.species] || '#2563EB' };
        })
      : [];

    return {
      W,
      H,
      ml,
      mt,
      pw,
      mainH,
      resTop,
      resH,
      hasDeconv,
      xmin,
      xmax,
      ymin,
      ymax,
      rAbs,
      sx,
      sy,
      sr,
      tracePts,
      fitPts,
      basePts,
      rawPts,
      resPts,
      compShapes,
      perpPolygons,
    };
  }, [focusSample, showBaseline]);

  const sm = focusSample?.summary;
  const dc = focusSample?.deconvolution;

  return (
    <div className="space-y-4">
      <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-2xl p-4 flex flex-wrap items-center justify-between gap-3 shadow-xs">
        <div>
          <h2 className="text-sm font-bold text-slate-900 dark:text-slate-100 flex items-center gap-2">
            <BarChart3 className="w-4 h-4 text-teal-600 dark:text-teal-400" />
            {lang === 'zh' ? 'SEC-HPLC / SEC-MALS 非对称 EMG 分峰去卷积与纯度质控' : 'SEC-HPLC / SEC-MALS EMG Peak Deconvolution & USP QC'}
            {focusSample?.integration_method && (
              <span className="px-2 py-0.5 rounded-md bg-teal-50 dark:bg-teal-950/60 text-teal-700 dark:text-teal-300 border border-teal-200 dark:border-teal-800 text-[10.5px] font-mono">
                {METHOD_LABEL[focusSample.integration_method] ?? focusSample.integration_method} · {(focusSample.baseline_mode ?? 'asls').toUpperCase()}
              </span>
            )}
          </h2>
          <p className="text-xs text-slate-500 dark:text-slate-400 mt-0.5">
            {lang === 'zh'
              ? '净室 SciPy EMG/高斯分峰去卷积 + -d²y/dx² 隐藏肩峰发现 · 全套 USP 拖尾因子 T_f、理论塔板数 N 与邻峰分离度 R_s'
              : 'Clean-room SciPy EMG/Gaussian deconvolution + hidden-shoulder discovery · USP T_f, Plates N & Resolution R_s'}
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <div className="inline-flex items-center rounded-xl border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-800 p-0.5">
            {(
              [
                ['auto', 'Auto'],
                ['emg', 'EMG'],
                ['gaussian', 'Gauss'],
                ['perpendicular', 'Perp'],
              ] as const
            ).map(([k, lbl]) => (
              <button
                key={k}
                data-testid={`sec-mode-${k}`}
                disabled={busy}
                onClick={() => void handleDeconvSwitch(k)}
                className={`px-2 py-1 rounded-lg text-[11px] font-semibold transition cursor-pointer disabled:opacity-45 ${
                  deconvMode === k
                    ? 'bg-slate-900 text-white dark:bg-slate-100 dark:text-slate-900'
                    : 'text-slate-600 dark:text-slate-300'
                }`}
              >
                {lbl}
              </button>
            ))}
          </div>

          <div className="inline-flex items-center rounded-xl border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-800 p-0.5">
            {(
              [
                ['asls', 'AsLS'],
                ['linear', 'Linear'],
              ] as const
            ).map(([k, lbl]) => (
              <button
                key={k}
                data-testid={`sec-base-${k}`}
                disabled={busy}
                onClick={() => void handleBaselineSwitch(k)}
                className={`px-2 py-1 rounded-lg text-[11px] font-semibold transition cursor-pointer disabled:opacity-45 ${
                  baseMode === k
                    ? 'bg-slate-900 text-white dark:bg-slate-100 dark:text-slate-900'
                    : 'text-slate-600 dark:text-slate-300'
                }`}
              >
                {lbl}
              </button>
            ))}
          </div>

          <button
            data-testid="sec-load-emg"
            disabled={busy}
            onClick={() => void loadDemo('sample_sec_emg_shoulder.csv')}
            className="px-3 py-1.5 rounded-xl text-xs font-semibold bg-amber-50 hover:bg-amber-100 text-amber-800 border border-amber-200 dark:bg-amber-950/60 dark:hover:bg-amber-950 dark:text-amber-300 dark:border-amber-800 flex items-center gap-1.5 transition cursor-pointer disabled:opacity-50"
          >
            <Layers className="w-3.5 h-3.5" />
            {lang === 'zh' ? 'mAb HMW 肩峰去卷积 (EMG)' : 'mAb HMW Shoulder (EMG)'}
          </button>
          <button
            data-testid="sec-load-demo"
            disabled={busy}
            onClick={() => void loadDemo('sample_sec_monomer_batch.csv', 8.3)}
            className="px-3 py-1.5 rounded-xl text-xs font-semibold bg-teal-600 hover:bg-teal-700 text-white transition cursor-pointer disabled:opacity-50"
          >
            {lang === 'zh' ? 'Superdex 200 样例' : 'Superdex 200 Demo'}
          </button>
          <input ref={fileRef} type="file" accept=".csv,.tsv,.txt,.xlsx,.json" onChange={handleUpload} className="hidden" />
          <button
            disabled={busy}
            onClick={() => fileRef.current?.click()}
            className="px-3 py-1.5 rounded-xl text-xs font-semibold bg-slate-100 hover:bg-slate-200 text-slate-700 dark:bg-slate-800 dark:text-slate-200 flex items-center gap-1.5 cursor-pointer"
          >
            <Upload className="w-3.5 h-3.5" />
            {lang === 'zh' ? '上传色谱' : 'Upload Trace'}
          </button>
          <button
            disabled={!focusSample}
            onClick={() => void handleExportSvg()}
            className="px-3 py-1.5 rounded-xl text-xs font-semibold bg-slate-900 hover:bg-slate-800 text-white dark:bg-slate-100 dark:text-slate-900 flex items-center gap-1.5 cursor-pointer disabled:opacity-40"
          >
            <Download className="w-3.5 h-3.5" />
            {lang === 'zh' ? '导出矢量 SVG' : 'Export SVG'}
          </button>
        </div>
      </div>

      {secData && focusSample && sm && chart && (
        <>
          {/* Sample selector strip */}
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex flex-wrap gap-2">
              {secData.samples.map((s) => (
                <button
                  key={s.sample_id}
                  onClick={() => setSelectedId(s.sample_id)}
                  className={`px-3 py-1.5 rounded-xl text-xs font-semibold flex items-center gap-2 border cursor-pointer transition ${
                    s.sample_id === focusSample.sample_id
                      ? 'bg-slate-900 text-white border-slate-900 dark:bg-slate-100 dark:text-slate-900'
                      : 'bg-white text-slate-700 border-slate-200 dark:bg-slate-900 dark:text-slate-300 dark:border-slate-800'
                  }`}
                >
                  <span>{s.sample_id}</span>
                  <span className="font-mono tabular-nums opacity-80">{s.summary.monomer_pct.toFixed(1)}%</span>
                  {(s.summary.shoulders_resolved ?? 0) > 0 && (
                    <span className="px-1.5 py-0.2 rounded bg-amber-100 text-amber-800 dark:bg-amber-900/70 dark:text-amber-200 text-[9.5px] font-bold">
                      {lang === 'zh' ? 'EMG肩峰' : 'EMG Shoulder'}
                    </span>
                  )}
                  <QcPill status={s.qc_status} size="xs" />
                </button>
              ))}
            </div>
            <label className="text-xs text-slate-600 dark:text-slate-300 flex items-center gap-1.5 cursor-pointer select-none">
              <input type="checkbox" checked={showBaseline} onChange={(e) => setShowBaseline(e.target.checked)} className="accent-teal-600" />
              {lang === 'zh' ? '叠加原始曲线与基线' : 'Overlay Raw & Baseline'}
            </label>
          </div>

          {/* 5 Industrial Chromatography KPI Cards */}
          <div className="grid grid-cols-2 lg:grid-cols-5 gap-3">
            <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-2xl p-3.5 shadow-xs">
              <div className="flex items-center justify-between text-[11px] font-semibold text-slate-500 dark:text-slate-400 uppercase tracking-wider">
                <span>Monomer Purity</span>
                <QcPill status={focusSample.qc_status} size="xs" />
              </div>
              <div className="mt-1.5 text-xl font-bold text-slate-900 dark:text-white tabular-nums">
                {sm.monomer_pct.toFixed(2)}%
              </div>
              <div className="text-[11px] text-slate-500 dark:text-slate-400 mt-1 font-mono tabular-nums">
                HMW {sm.hmw_pct.toFixed(1)}% · LMW {sm.lmw_pct.toFixed(1)}%
              </div>
            </div>

            <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-2xl p-3.5 shadow-xs">
              <div className="text-[11px] font-semibold text-slate-500 dark:text-slate-400 uppercase tracking-wider">USP Tailing T_f</div>
              <div className={`mt-1.5 text-xl font-bold tabular-nums ${sm.monomer_tailing_factor > 1.8 || sm.monomer_tailing_factor < 0.9 ? 'text-amber-600 dark:text-amber-400' : 'text-slate-900 dark:text-white'}`}>
                {sm.monomer_tailing_factor.toFixed(2)}
              </div>
              <div className="text-[11px] text-slate-500 dark:text-slate-400 mt-1 font-mono tabular-nums">
                Target: 0.90 – 1.80
              </div>
            </div>

            <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-2xl p-3.5 shadow-xs">
              <div className="text-[11px] font-semibold text-slate-500 dark:text-slate-400 uppercase tracking-wider">Plates N (USP)</div>
              <div className={`mt-1.5 text-xl font-bold tabular-nums ${sm.monomer_theoretical_plates < 1000 ? 'text-amber-600 dark:text-amber-400' : 'text-slate-900 dark:text-white'}`}>
                {sm.monomer_theoretical_plates.toFixed(0)}
              </div>
              <div className="text-[11px] text-slate-500 dark:text-slate-400 mt-1 font-mono tabular-nums">
                FWHM {sm.monomer_fwhm.toFixed(3)} {focusSample.x_unit}
              </div>
            </div>

            <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-2xl p-3.5 shadow-xs">
              <div className="text-[11px] font-semibold text-slate-500 dark:text-slate-400 uppercase tracking-wider">Resolution R_s</div>
              <div className={`mt-1.5 text-xl font-bold tabular-nums ${sm.monomer_adjacent_resolution !== null && sm.monomer_adjacent_resolution !== undefined && sm.monomer_adjacent_resolution < 1.5 ? 'text-amber-600 dark:text-amber-400' : 'text-slate-900 dark:text-white'}`}>
                {sm.monomer_adjacent_resolution !== null && sm.monomer_adjacent_resolution !== undefined
                  ? sm.monomer_adjacent_resolution.toFixed(2)
                  : 'Single'}
              </div>
              <div className="text-[11px] text-slate-500 dark:text-slate-400 mt-1 font-mono tabular-nums">
                Baseline sep: ≥ 1.50
              </div>
            </div>

            <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-2xl p-3.5 shadow-xs">
              <div className="text-[11px] font-semibold text-slate-500 dark:text-slate-400 uppercase tracking-wider">Deconv Fit</div>
              <div className="mt-1.5 text-xl font-bold text-slate-900 dark:text-white tabular-nums">
                {dc?.r_squared !== null && dc?.r_squared !== undefined ? `R² ${dc.r_squared.toFixed(4)}` : 'Perp Drop'}
              </div>
              <div className="text-[11px] text-slate-500 dark:text-slate-400 mt-1 font-mono tabular-nums">
                {dc?.shoulders_resolved && dc.perpendicular_monomer_pct != null
                  ? `Shoulder split · Perp ${dc.perpendicular_monomer_pct.toFixed(1)}%`
                  : dc?.rmsd !== null && dc?.rmsd !== undefined
                    ? `RMSD ${dc.rmsd.toFixed(2)} ${focusSample.y_unit}`
                    : `${sm.n_peaks} peaks`}
              </div>
            </div>
          </div>

          <div className="grid grid-cols-1 xl:grid-cols-12 gap-4">
            <div className="xl:col-span-8 bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-2xl p-4 shadow-xs">
              {/* Purity stacked bar */}
              <div className="mb-3">
                <div className="flex justify-between text-xs font-mono tabular-nums mb-1">
                  <span className="text-amber-600 dark:text-amber-400 font-semibold">HMW {sm.hmw_pct.toFixed(2)}%</span>
                  <span className="text-teal-700 dark:text-teal-400 font-bold">Monomer {sm.monomer_pct.toFixed(2)}%</span>
                  <span className="text-slate-500 font-semibold">LMW {sm.lmw_pct.toFixed(2)}%</span>
                </div>
                <div className="w-full h-2.5 rounded-full bg-slate-100 dark:bg-slate-800 overflow-hidden flex">
                  <div style={{ width: `${sm.hmw_pct}%` }} className="bg-amber-500 h-full" />
                  <div style={{ width: `${sm.monomer_pct}%` }} className="bg-teal-600 h-full" />
                  <div style={{ width: `${sm.lmw_pct}%` }} className="bg-slate-400 h-full" />
                </div>
              </div>

              <svg viewBox={`0 0 ${chart.W} ${chart.H}`} className="w-full h-auto select-none">
                <rect x={chart.ml} y={chart.mt} width={chart.pw} height={chart.mainH} className="fill-slate-50 dark:fill-slate-950/70 stroke-slate-200 dark:stroke-slate-800" rx="4" />
                {chart.hasDeconv && (
                  <rect x={chart.ml} y={chart.resTop} width={chart.pw} height={chart.resH} className="fill-slate-50 dark:fill-slate-950/70 stroke-slate-200 dark:stroke-slate-800" rx="4" />
                )}

                {[0, 0.25, 0.5, 0.75, 1].map((f) => {
                  const xv = chart.xmin + f * (chart.xmax - chart.xmin);
                  const yv = chart.ymin + f * (chart.ymax - chart.ymin);
                  const px = chart.sx(xv);
                  const py = chart.sy(yv);
                  const xLblY = (chart.hasDeconv ? chart.resTop + chart.resH : chart.mt + chart.mainH) + 15;
                  return (
                    <g key={f}>
                      <line x1={px} y1={chart.mt} x2={px} y2={chart.mt + chart.mainH} className="stroke-slate-200 dark:stroke-slate-800" />
                      {chart.hasDeconv && (
                        <line x1={px} y1={chart.resTop} x2={px} y2={chart.resTop + chart.resH} className="stroke-slate-200 dark:stroke-slate-800" />
                      )}
                      <line x1={chart.ml} y1={py} x2={chart.ml + chart.pw} y2={py} className="stroke-slate-200 dark:stroke-slate-800" />
                      <text x={px} y={xLblY} textAnchor="middle" className="fill-slate-500 text-[10px] font-mono">
                        {xv.toFixed(1)} {focusSample.x_unit}
                      </text>
                      <text x={chart.ml - 7} y={py + 3} textAnchor="end" className="fill-slate-500 text-[10px] font-mono">
                        {yv.toFixed(0)}
                      </text>
                    </g>
                  );
                })}

                {/* Deconvolved EMG/Gaussian filled components OR perpendicular drop polygons */}
                {chart.hasDeconv
                  ? chart.compShapes.map(({ comp, poly, line, color }) => (
                      <g key={`${comp.species}-${comp.retention_x}`}>
                        <polygon points={poly} fill={color} fillOpacity="0.24" />
                        <polyline
                          fill="none"
                          stroke={color}
                          strokeWidth="1.6"
                          strokeDasharray={comp.is_shoulder ? '4,2' : undefined}
                          points={line}
                        />
                      </g>
                    ))
                  : chart.perpPolygons.map(({ pk, points, color }) => (
                      <polygon key={`${pk.species}-${pk.retention_x}`} points={points} fill={color} fillOpacity="0.28" />
                    ))}

                {/* Peak labels (with clean leader-line offset for shoulders/adjacent peaks to avoid overlapping Monomer slope) */}
                {(() => {
                  const monoPx = chart.sx(sm.monomer_retention_x);
                  return focusSample.peaks.map((pk) => {
                    if (pk.area_pct < 0.8) return null;
                    const col = SPECIES_COLOR[pk.species] || '#2563EB';
                    const px = chart.sx(pk.retention_x);
                    const py = chart.sy(pk.height);
                    const lbl = `${pk.species}${pk.is_shoulder ? '*' : ''} (${pk.area_pct.toFixed(1)}%)`;
                    const nearLeft = pk.species === 'HMW' && (pk.is_shoulder || (monoPx - px > 0 && monoPx - px < 95));
                    const nearRight = pk.species === 'LMW' && (pk.is_shoulder || (px - monoPx > 0 && px - monoPx < 95));

                    if (nearLeft && px - 22 > chart.ml + 72) {
                      const lx = px - 20;
                      const ly = Math.max(chart.mt + 18, py - 18);
                      return (
                        <g key={`lbl-${pk.species}-${pk.retention_x}`}>
                          <line x1={px} y1={py - 2} x2={lx + 3} y2={ly + 2} stroke={col} strokeWidth="0.95" strokeOpacity="0.72" />
                          <circle cx={px} cy={py} r="2" fill={col} />
                          <text x={lx} y={ly} textAnchor="end" fill={col} className="text-[10px] font-bold">
                            {lbl}
                          </text>
                        </g>
                      );
                    }
                    if (nearRight && px + 22 < chart.ml + chart.pw - 72) {
                      const lx = px + 20;
                      const ly = Math.max(chart.mt + 18, py - 18);
                      return (
                        <g key={`lbl-${pk.species}-${pk.retention_x}`}>
                          <line x1={px} y1={py - 2} x2={lx - 3} y2={ly + 2} stroke={col} strokeWidth="0.95" strokeOpacity="0.72" />
                          <circle cx={px} cy={py} r="2" fill={col} />
                          <text x={lx} y={ly} textAnchor="start" fill={col} className="text-[10px] font-bold">
                            {lbl}
                          </text>
                        </g>
                      );
                    }
                    return (
                      <text
                        key={`lbl-${pk.species}-${pk.retention_x}`}
                        x={px}
                        y={Math.max(chart.mt + 13, py - 7)}
                        textAnchor="middle"
                        fill={col}
                        className="text-[10px] font-bold"
                      >
                        {lbl}
                      </text>
                    );
                  });
                })()}

                {showBaseline && (
                  <>
                    <polyline fill="none" stroke="#94A3B8" strokeWidth="1" strokeDasharray="3,3" points={chart.rawPts} />
                    <polyline fill="none" stroke="#F59E0B" strokeWidth="1.2" strokeDasharray="4,3" points={chart.basePts} />
                  </>
                )}

                {/* Observed corrected UV trace + composite fit */}
                <polyline fill="none" className="stroke-slate-900 dark:stroke-slate-100" strokeOpacity={chart.hasDeconv ? 0.65 : 1} strokeWidth="1.6" points={chart.tracePts} />
                {chart.hasDeconv && (
                  <polyline fill="none" className="stroke-slate-900 dark:stroke-white" strokeWidth="1.8" strokeDasharray="5,3" points={chart.fitPts} />
                )}

                {/* Residual strip */}
                {chart.hasDeconv && (
                  <g>
                    <line x1={chart.ml} y1={chart.sr(0)} x2={chart.ml + chart.pw} y2={chart.sr(0)} stroke="#94A3B8" strokeDasharray="4,3" strokeWidth="1" />
                    <text x={chart.ml - 7} y={chart.sr(chart.rAbs * 0.75) + 3} textAnchor="end" className="fill-slate-400 text-[9px] font-mono">
                      +{(chart.rAbs * 0.75).toFixed(1)}
                    </text>
                    <text x={chart.ml - 7} y={chart.sr(-chart.rAbs * 0.75) + 3} textAnchor="end" className="fill-slate-400 text-[9px] font-mono">
                      -{(chart.rAbs * 0.75).toFixed(1)}
                    </text>
                    <polyline fill="none" stroke="#0F766E" strokeWidth="1.2" points={chart.resPts} />
                    <text x={15} y={chart.resTop + chart.resH / 2} textAnchor="middle" transform={`rotate(-90 15 ${chart.resTop + chart.resH / 2})`} className="fill-slate-500 text-[10px] font-semibold">
                      Resid
                    </text>
                  </g>
                )}

                <text x={15} y={chart.mt + chart.mainH / 2} textAnchor="middle" transform={`rotate(-90 15 ${chart.mt + chart.mainH / 2})`} className="fill-slate-600 dark:fill-slate-400 text-[11px] font-semibold">
                  UV ({focusSample.y_unit})
                </text>
              </svg>
            </div>

            <div className="xl:col-span-4 space-y-4">
              <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-2xl p-4 shadow-xs">
                <h3 className="text-xs font-bold uppercase tracking-wider text-slate-700 dark:text-slate-300 mb-2">
                  {lang === 'zh' ? '去卷积色谱峰积分表' : 'Deconvolved Peak Table'}
                </h3>
                <div className="overflow-x-auto">
                  <table className="w-full text-xs font-mono tabular-nums">
                    <thead>
                      <tr className="text-left text-[11px] text-slate-500 border-b border-slate-200 dark:border-slate-800">
                        <th className="py-1">Species</th>
                        <th className="py-1">V_R</th>
                        <th className="py-1">Area%</th>
                        <th className="py-1">T_f</th>
                        <th className="py-1">R_s</th>
                      </tr>
                    </thead>
                    <tbody>
                      {focusSample.peaks.map((pk) => (
                        <tr key={`${pk.species}-${pk.retention_x}`} className="border-b border-slate-100 dark:border-slate-800/60">
                          <td className="py-1 font-bold flex items-center gap-1" style={{ color: SPECIES_COLOR[pk.species] }}>
                            <span>{pk.species}</span>
                            {pk.is_shoulder && (
                              <span className="px-1 rounded bg-amber-100 text-amber-800 dark:bg-amber-900/60 dark:text-amber-200 text-[9px] font-sans">
                                sh
                              </span>
                            )}
                          </td>
                          <td className="py-1">{pk.retention_x.toFixed(2)}</td>
                          <td className="py-1">{pk.area_pct.toFixed(1)}%</td>
                          <td className="py-1">{pk.usp_tailing_factor.toFixed(2)}</td>
                          <td className={`py-1 ${pk.resolution_to_prev !== null && pk.resolution_to_prev !== undefined && pk.resolution_to_prev < 1.5 ? 'text-amber-600 dark:text-amber-400 font-bold' : 'text-slate-500'}`}>
                            {pk.resolution_to_prev !== null && pk.resolution_to_prev !== undefined ? pk.resolution_to_prev.toFixed(2) : '—'}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>

              <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-2xl p-4 shadow-xs">
                <h3 className="text-xs font-bold uppercase tracking-wider text-slate-700 dark:text-slate-300 mb-2">
                  {lang === 'zh' ? 'SEC 工业级纯度与柱效质控' : 'Industrial SEC & Column QC'}
                </h3>
                <QcAlarmList alarms={focusSample.qc_alarms} />
              </div>
            </div>
          </div>
        </>
      )}
    </div>
  );
}
