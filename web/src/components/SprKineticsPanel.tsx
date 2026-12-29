import { type ChangeEvent, useMemo, useRef, useState } from 'react';
import { AlertTriangle, Download, FlaskConical, ShieldAlert, Upload } from 'lucide-react';
import { assaylinkApi, downloadTextFile, SprFitResult } from '../api/client';
import { arrayExtent, fmtSci, QcAlarmList, QcPill, SERIES_PALETTE } from './QcBadge';

interface Props {
  lang: 'zh' | 'en';
  sprData: SprFitResult | null;
  onSprLoaded: (res: SprFitResult) => void;
  onError: (msg: string | null) => void;
}

export function SprKineticsPanel({ lang, sprData, onSprLoaded, onError }: Props) {
  const [busy, setBusy] = useState(false);
  const [hoverTime, setHoverTime] = useState<number | null>(null);
  const [modelMode, setModelMode] = useState<'auto' | '1to1' | 'mtl' | 'two_state'>('auto');
  const reqGenRef = useRef(0);
  const fileRef = useRef<HTMLInputElement>(null);

  const loadSample = async (sampleName: string, modeOverride?: 'auto' | '1to1' | 'mtl' | 'two_state') => {
    const reqId = ++reqGenRef.current;
    const effectiveMode = modeOverride ?? modelMode;
    if (modeOverride) setModelMode(modeOverride);
    setBusy(true);
    onError(null);
    try {
      const txt = await assaylinkApi.getSample(sampleName);
      const fit = await assaylinkApi.fitSpr({
        text: txt,
        filename: sampleName,
        model_selection: effectiveMode,
        is_demo: true,
      });
      if (reqId !== reqGenRef.current) return;
      onSprLoaded(fit);
    } catch (e) {
      if (reqId === reqGenRef.current) onError(e instanceof Error ? e.message : String(e));
    } finally {
      if (reqId === reqGenRef.current) setBusy(false);
    }
  };

  const handleModelSwitch = async (nextMode: 'auto' | '1to1' | 'mtl' | 'two_state') => {
    setModelMode(nextMode);
    if (!sprData) return;
    const reqId = ++reqGenRef.current;
    setBusy(true);
    onError(null);
    try {
      const fit = await assaylinkApi.refitSpr({
        model_selection: nextMode,
        sample_id: sprData.sample_id,
      });
      if (reqId !== reqGenRef.current) return;
      onSprLoaded(fit);
    } catch (e) {
      if (reqId === reqGenRef.current) onError(e instanceof Error ? e.message : String(e));
    } finally {
      if (reqId === reqGenRef.current) setBusy(false);
    }
  };

  const handleUpload = async (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const reqId = ++reqGenRef.current;
    setBusy(true);
    onError(null);
    try {
      const fit = (await assaylinkApi.uploadFile('spr', file, { model_selection: modelMode })) as SprFitResult;
      if (reqId !== reqGenRef.current) return;
      onSprLoaded(fit);
    } catch (err) {
      if (reqId === reqGenRef.current) onError(err instanceof Error ? err.message : String(err));
    } finally {
      if (reqId === reqGenRef.current) setBusy(false);
      e.target.value = '';
    }
  };

  const handleExportSvg = async () => {
    if (!sprData) return;
    try {
      const { svg } = await assaylinkApi.exportSvg({ modality: 'spr', sample_id: sprData.sample_id });
      downloadTextFile(`${sprData.sample_id}_spr_kinetics.svg`, svg, 'image/svg+xml;charset=utf-8');
    } catch (err) {
      onError(err instanceof Error ? err.message : String(err));
    }
  };

  const chart = useMemo(() => {
    if (!sprData || !sprData.curves.length) return null;
    const W = 720;
    const H = 390;
    const ml = 60;
    const mr = 20;
    const mt = 18;
    const mainH = 240;
    const gap = 22;
    const resH = 74;
    const pw = W - ml - mr;
    const resTop = mt + mainH + gap;

    let tmin = Infinity;
    let tmax = -Infinity;
    let ymin = 0;
    let ymax = -Infinity;
    let rMin = 0;
    let rMax = 0;
    for (const c of sprData.curves) {
      [tmin, tmax] = arrayExtent(c.time_s, tmin, tmax);
      [ymin, ymax] = arrayExtent(c.response, ymin, ymax);
      [ymin, ymax] = arrayExtent(c.fitted, ymin, ymax);
      [rMin, rMax] = arrayExtent(c.residuals, rMin, rMax);
    }
    if (!Number.isFinite(tmin) || !Number.isFinite(tmax)) {
      tmin = 0;
      tmax = 1;
    }
    ymax = ymax > ymin ? ymax * 1.08 : ymin + 10;
    const rAbs = Math.max(Math.abs(rMin), Math.abs(rMax), 0.5) * 1.2;

    const sx = (v: number) => ml + ((v - tmin) / Math.max(tmax - tmin, 1e-6)) * pw;
    const sy = (v: number) => mt + mainH - ((v - ymin) / Math.max(ymax - ymin, 1e-6)) * mainH;
    const sr = (v: number) => resTop + resH / 2 - (v / rAbs) * (resH / 2);

    const series = sprData.curves.map((c, idx) => {
      const step = Math.max(1, Math.floor(c.time_s.length / 220));
      const rawPts: string[] = [];
      const fitPts: string[] = [];
      const resPts: string[] = [];
      for (let i = 0; i < c.time_s.length; i += step) {
        rawPts.push(`${sx(c.time_s[i]).toFixed(1)},${sy(c.response[i]).toFixed(1)}`);
        fitPts.push(`${sx(c.time_s[i]).toFixed(1)},${sy(c.fitted[i]).toFixed(1)}`);
        resPts.push(`${sx(c.time_s[i]).toFixed(1)},${sr(c.residuals[i]).toFixed(1)}`);
      }
      return {
        concentration_nm: c.concentration_nm,
        color: SERIES_PALETTE[idx % SERIES_PALETTE.length],
        rawPts: rawPts.join(' '),
        fitPts: fitPts.join(' '),
        resPts: resPts.join(' '),
        time_s: c.time_s,
        response: c.response,
        fitted: c.fitted,
      };
    });

    return { W, H, ml, mr, mt, mainH, resTop, resH, pw, tmin, tmax, ymin, ymax, rAbs, sx, sy, sr, series };
  }, [sprData]);

  const hoverReadout = useMemo(() => {
    if (!chart || hoverTime === null) return null;
    const rows = chart.series.map((s) => {
      let bestI = 0;
      let bestD = Infinity;
      for (let i = 0; i < s.time_s.length; i++) {
        const d = Math.abs(s.time_s[i] - hoverTime);
        if (d < bestD) {
          bestD = d;
          bestI = i;
        }
      }
      return {
        conc: s.concentration_nm,
        color: s.color,
        obs: s.response[bestI],
        fit: s.fitted[bestI],
      };
    });
    return { t: hoverTime, rows: rows.reverse() };
  }, [chart, hoverTime]);

  const p = sprData?.parameters;
  const g = sprData?.goodness_of_fit;

  return (
    <div className="space-y-4">
      {/* Control Toolbar */}
      <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-2xl p-4 flex flex-wrap items-center justify-between gap-3 shadow-xs">
        <div>
          <h2 className="text-sm font-bold text-slate-900 dark:text-slate-100 flex items-center gap-2">
            <FlaskConical className="w-4 h-4 text-teal-600 dark:text-teal-400" />
            {lang === 'zh' ? 'SPR / BLI 全局动力学拟合与机理选模' : 'SPR / BLI Global Kinetics & AICc Model Selection'}
            {sprData && (
              <span className="px-2 py-0.5 rounded-md bg-teal-50 dark:bg-teal-950/60 text-teal-700 dark:text-teal-300 border border-teal-200 dark:border-teal-800 text-[10.5px] font-mono">
                {sprData.model}
              </span>
            )}
          </h2>
          <p className="text-xs text-slate-500 dark:text-slate-400 mt-0.5">
            {lang === 'zh'
              ? '净室 SciPy/lmfit 1:1 / MTL 传质 / 两态构象 AICc 自动选模 · 5% 解离拦截、local Rmax >1.25x 与表面过载警报'
              : 'Clean-room SciPy/lmfit 1:1 / MTL / Two-State AICc selection · 5% decay gate, >1.25x local Rmax & overload checks'}
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            data-testid="spr-load-good"
            disabled={busy}
            onClick={() => loadSample('sample_spr_binder_good.csv')}
            className="px-3 py-1.5 rounded-xl text-xs font-semibold bg-teal-600 hover:bg-teal-700 text-white transition cursor-pointer disabled:opacity-50"
          >
            {lang === 'zh' ? '载入 1:1 样例 (PASS)' : '1:1 Good (PASS)'}
          </button>
          <button
            data-testid="spr-load-mtl"
            disabled={busy}
            onClick={() => loadSample('sample_spr_mtl_transport.csv', 'auto')}
            className="px-3 py-1.5 rounded-xl text-xs font-semibold bg-blue-50 hover:bg-blue-100 text-blue-700 border border-blue-200 dark:bg-blue-950/60 dark:hover:bg-blue-950 dark:text-blue-300 dark:border-blue-800 transition cursor-pointer disabled:opacity-50"
          >
            {lang === 'zh' ? '载入 MTL 传质样例 (AICc)' : 'MTL Demo (AICc)'}
          </button>
          <button
            data-testid="spr-load-trap"
            disabled={busy}
            onClick={() => loadSample('sample_spr_flat_dissociation_trap.csv')}
            className="px-3 py-1.5 rounded-xl text-xs font-semibold bg-rose-50 hover:bg-rose-100 text-rose-700 border border-rose-200 dark:bg-rose-950/60 dark:hover:bg-rose-950 dark:text-rose-300 dark:border-rose-800 flex items-center gap-1.5 transition cursor-pointer disabled:opacity-50"
          >
            <ShieldAlert className="w-3.5 h-3.5" />
            {lang === 'zh' ? '扁平解离陷阱 (<5% FAIL)' : 'Flat-Off Trap (<5% FAIL)'}
          </button>
          <input ref={fileRef} type="file" accept=".csv,.tsv,.txt,.xlsx,.json" onChange={handleUpload} className="hidden" />
          <button
            disabled={busy}
            onClick={() => fileRef.current?.click()}
            className="px-3 py-1.5 rounded-xl text-xs font-semibold bg-slate-100 hover:bg-slate-200 text-slate-700 dark:bg-slate-800 dark:hover:bg-slate-700 dark:text-slate-200 flex items-center gap-1.5 transition cursor-pointer"
          >
            <Upload className="w-3.5 h-3.5" />
            {lang === 'zh' ? '上传 CSV/XLSX/ASM' : 'Upload CSV/XLSX/ASM'}
          </button>
          <button
            disabled={!sprData}
            onClick={handleExportSvg}
            className="px-3 py-1.5 rounded-xl text-xs font-semibold bg-slate-900 hover:bg-slate-800 text-white dark:bg-slate-100 dark:hover:bg-white dark:text-slate-900 flex items-center gap-1.5 transition cursor-pointer disabled:opacity-40"
          >
            <Download className="w-3.5 h-3.5" />
            {lang === 'zh' ? '导出矢量 SVG' : 'Export SVG'}
          </button>
        </div>
      </div>

      {!sprData && (
        <div className="bg-white dark:bg-slate-900 border border-dashed border-slate-300 dark:border-slate-700 rounded-2xl p-8 text-center text-xs text-slate-500 dark:text-slate-400">
          {lang === 'zh'
            ? '尚未载入 SPR/BLI 传感图。请点击上方按钮载入示范样例或上传官方导出的 CSV / TSV / XLSX / ASM JSON 文件。'
            : 'No SPR/BLI sensorgram loaded. Click a demo preset above or upload an open CSV / TSV / XLSX / ASM JSON export.'}
        </div>
      )}

      {sprData && p && g && chart && (
        <>
          {/* KPI Parameter Cards */}
          <div className="grid grid-cols-2 lg:grid-cols-5 gap-3">
            <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-2xl p-3.5 shadow-xs">
              <div className="flex items-center justify-between text-[11px] font-semibold text-slate-500 dark:text-slate-400 uppercase tracking-wider">
                <span>
                  {p.k_off_identifiable
                    ? 'K_D (Global)'
                    : p.kd_nm_upper_bound !== null
                      ? 'K_D Upper Bound'
                      : 'K_D Unidentifiable'}
                </span>
                <QcPill status={sprData.qc_status} size="xs" />
              </div>
              <div className="mt-1.5 text-xl font-bold text-slate-900 dark:text-white tabular-nums">
                {p.k_off_identifiable
                  ? `${fmtSci(p.kd_nm, 3)} nM`
                  : p.kd_nm_upper_bound !== null
                    ? `≤ ${fmtSci(p.kd_nm_upper_bound, 3)} nM`
                    : lang === 'zh'
                      ? '不可辨识 (无上界)'
                      : 'Unidentifiable'}
              </div>
              <div className="text-[11px] text-slate-500 dark:text-slate-400 mt-1 font-mono tabular-nums">
                {p.k_off_identifiable && p.kd_nm_ci95[0] !== null
                  ? `95% CI: [${fmtSci(p.kd_nm_ci95[0], 3)}, ${fmtSci(p.kd_nm_ci95[1], 3)}]`
                  : p.kd_nm_upper_bound !== null
                    ? 'k_off unidentifiable (<5%)'
                    : `k_off unidentifiable (${p.k_off_status ?? 'no bound'})`}
              </div>
            </div>

            <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-2xl p-3.5 shadow-xs">
              <div className="text-[11px] font-semibold text-slate-500 dark:text-slate-400 uppercase tracking-wider">k_on (M⁻¹s⁻¹)</div>
              <div className="mt-1.5 text-xl font-bold text-slate-900 dark:text-white tabular-nums">{fmtSci(p.k_on_m_inv_s_inv, 3)}</div>
              <div className="text-[11px] text-slate-500 dark:text-slate-400 mt-1 font-mono tabular-nums">
                {p.k_on_ci95[0] !== null ? `[${fmtSci(p.k_on_ci95[0], 2)}, ${fmtSci(p.k_on_ci95[1], 2)}]` : 'CI N/A'}
              </div>
            </div>

            <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-2xl p-3.5 shadow-xs">
              <div className="text-[11px] font-semibold text-slate-500 dark:text-slate-400 uppercase tracking-wider">k_off (s⁻¹)</div>
              <div className="mt-1.5 text-xl font-bold text-slate-900 dark:text-white tabular-nums">
                {p.k_off_identifiable
                  ? fmtSci(p.k_off_s_inv, 3)
                  : p.k_off_upper_bound_s_inv !== null
                    ? `≤ ${fmtSci(p.k_off_upper_bound_s_inv, 2)}`
                    : lang === 'zh'
                      ? '不可辨识'
                      : 'Unidentifiable'}
              </div>
              <div className="text-[11px] text-slate-500 dark:text-slate-400 mt-1 font-mono tabular-nums">
                {lang === 'zh' ? '解离衰减' : 'Decay'}:{' '}
                {(sprData.diagnostics.top_curve_dissociation_decay_pct ?? sprData.diagnostics.observed_dissociation_decay_pct).toFixed(1)}%
              </div>
            </div>

            <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-2xl p-3.5 shadow-xs">
              <div className="text-[11px] font-semibold text-slate-500 dark:text-slate-400 uppercase tracking-wider">
                Rmax ({sprData.response_unit})
              </div>
              <div className="mt-1.5 text-xl font-bold text-slate-900 dark:text-white tabular-nums">{p.rmax.toFixed(2)}</div>
              <div className="text-[11px] text-slate-500 dark:text-slate-400 mt-1 font-mono tabular-nums">
                Local spread: {sprData.diagnostics.local_rmax.spread_ratio != null ? `${sprData.diagnostics.local_rmax.spread_ratio.toFixed(2)}×` : 'N/A'}
              </div>
            </div>

            <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-2xl p-3.5 shadow-xs">
              <div className="text-[11px] font-semibold text-slate-500 dark:text-slate-400 uppercase tracking-wider">Fit Quality</div>
              <div className="mt-1.5 text-xl font-bold text-slate-900 dark:text-white tabular-nums">R² {g.r_squared.toFixed(4)}</div>
              <div className="text-[11px] text-slate-500 dark:text-slate-400 mt-1 font-mono tabular-nums">
                χ²ᵥ {g.reduced_chi_squared.toFixed(3)} · RMSD {g.rmsd.toFixed(2)}
              </div>
            </div>
          </div>

          {/* Main Interactive Sensorgram + QC Sidebar */}
          <div className="grid grid-cols-1 xl:grid-cols-12 gap-4">
            <div className="xl:col-span-8 bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-2xl p-4 shadow-xs">
              <div className="flex flex-wrap items-center justify-between gap-2 mb-2">
                <div>
                  <span className="text-xs font-bold text-slate-900 dark:text-slate-100">{sprData.sample_id}</span>
                  <span className="ml-2 text-[11px] text-slate-500 dark:text-slate-400">
                    {sprData.n_curves} {lang === 'zh' ? '条浓度曲线' : 'concentrations'} · {sprData.blank_subtracted ? '0 nM blank-subtracted' : 'raw reference'}
                  </span>
                </div>
                <div className="flex flex-wrap items-center gap-2">
                  {[...chart.series].reverse().map((s) => (
                    <span key={s.concentration_nm} className="inline-flex items-center gap-1 text-[11px] font-mono text-slate-600 dark:text-slate-300">
                      <span className="w-2.5 h-2.5 rounded-full" style={{ backgroundColor: s.color }} />
                      {fmtSci(s.concentration_nm, 3)} nM
                    </span>
                  ))}
                </div>
              </div>

              <div className="relative">
                <svg
                  viewBox={`0 0 ${chart.W} ${chart.H}`}
                  className="w-full h-auto select-none"
                  onMouseMove={(e) => {
                    const rect = e.currentTarget.getBoundingClientRect();
                    const xSvg = ((e.clientX - rect.left) / rect.width) * chart.W;
                    if (xSvg >= chart.ml && xSvg <= chart.ml + chart.pw) {
                      const t = chart.tmin + ((xSvg - chart.ml) / chart.pw) * (chart.tmax - chart.tmin);
                      setHoverTime(t);
                    } else {
                      setHoverTime(null);
                    }
                  }}
                  onMouseLeave={() => setHoverTime(null)}
                >
                  {/* Plot backgrounds */}
                  <rect x={chart.ml} y={chart.mt} width={chart.pw} height={chart.mainH} className="fill-slate-50 dark:fill-slate-950/70 stroke-slate-200 dark:stroke-slate-800" strokeWidth="1" rx="4" />
                  <rect x={chart.ml} y={chart.resTop} width={chart.pw} height={chart.resH} className="fill-slate-50 dark:fill-slate-950/70 stroke-slate-200 dark:stroke-slate-800" strokeWidth="1" rx="4" />

                  {/* Gridlines */}
                  {[0, 0.25, 0.5, 0.75, 1].map((f) => {
                    const tv = chart.tmin + f * (chart.tmax - chart.tmin);
                    const yv = chart.ymin + f * (chart.ymax - chart.ymin);
                    const px = chart.sx(tv);
                    const py = chart.sy(yv);
                    return (
                      <g key={f}>
                        <line x1={px} y1={chart.mt} x2={px} y2={chart.mt + chart.mainH} className="stroke-slate-200 dark:stroke-slate-800" strokeWidth="1" />
                        <line x1={px} y1={chart.resTop} x2={px} y2={chart.resTop + chart.resH} className="stroke-slate-200 dark:stroke-slate-800" strokeWidth="1" />
                        <line x1={chart.ml} y1={py} x2={chart.ml + chart.pw} y2={py} className="stroke-slate-200 dark:stroke-slate-800" strokeWidth="1" />
                        <text x={px} y={chart.resTop + chart.resH + 15} textAnchor="middle" className="fill-slate-500 text-[10px] font-mono">
                          {tv.toFixed(0)}s
                        </text>
                        <text x={chart.ml - 7} y={py + 3} textAnchor="end" className="fill-slate-500 text-[10px] font-mono">
                          {yv.toFixed(0)}
                        </text>
                      </g>
                    );
                  })}

                  {/* Residual zero line */}
                  <line x1={chart.ml} y1={chart.sr(0)} x2={chart.ml + chart.pw} y2={chart.sr(0)} stroke="#94A3B8" strokeDasharray="4,3" strokeWidth="1" />
                  <text x={chart.ml - 7} y={chart.sr(chart.rAbs * 0.75) + 3} textAnchor="end" className="fill-slate-400 text-[9px] font-mono">
                    +{(chart.rAbs * 0.75).toFixed(1)}
                  </text>
                  <text x={chart.ml - 7} y={chart.sr(-chart.rAbs * 0.75) + 3} textAnchor="end" className="fill-slate-400 text-[9px] font-mono">
                    -{(chart.rAbs * 0.75).toFixed(1)}
                  </text>

                  {/* Dissociation divider */}
                  {sprData.dissociation_start_s > chart.tmin && sprData.dissociation_start_s < chart.tmax && (
                    <g>
                      <line
                        x1={chart.sx(sprData.dissociation_start_s)}
                        y1={chart.mt}
                        x2={chart.sx(sprData.dissociation_start_s)}
                        y2={chart.resTop + chart.resH}
                        stroke="#64748B"
                        strokeDasharray="5,4"
                        strokeWidth="1.2"
                      />
                      <text x={chart.sx(sprData.dissociation_start_s) + 5} y={chart.mt + 13} className="fill-slate-500 text-[10px] font-semibold">
                        Dissociation ({sprData.dissociation_start_s}s)
                      </text>
                    </g>
                  )}

                  {/* Curves */}
                  {chart.series.map((s) => (
                    <g key={s.concentration_nm}>
                      <polyline fill="none" stroke={s.color} strokeWidth="1.4" strokeOpacity="0.4" points={s.rawPts} />
                      <polyline fill="none" stroke={s.color} strokeWidth="2.1" points={s.fitPts} />
                      <polyline fill="none" stroke={s.color} strokeWidth="1.2" strokeOpacity="0.78" points={s.resPts} />
                    </g>
                  ))}

                  {/* Crosshair */}
                  {hoverTime !== null && (
                    <line
                      x1={chart.sx(hoverTime)}
                      y1={chart.mt}
                      x2={chart.sx(hoverTime)}
                      y2={chart.resTop + chart.resH}
                      stroke="#0F766E"
                      strokeWidth="1"
                      strokeDasharray="3,2"
                    />
                  )}

                  {/* Axis labels */}
                  <text x={15} y={chart.mt + chart.mainH / 2} textAnchor="middle" transform={`rotate(-90 15 ${chart.mt + chart.mainH / 2})`} className="fill-slate-600 dark:fill-slate-400 text-[11px] font-semibold">
                    Response ({sprData.response_unit})
                  </text>
                  <text x={15} y={chart.resTop + chart.resH / 2} textAnchor="middle" transform={`rotate(-90 15 ${chart.resTop + chart.resH / 2})`} className="fill-slate-500 text-[10px] font-semibold">
                    Resid
                  </text>
                </svg>

                {hoverReadout && (
                  <div className="mt-2 px-3 py-1.5 rounded-xl bg-slate-50 dark:bg-slate-800/70 border border-slate-200 dark:border-slate-700 flex flex-wrap items-center gap-3 text-[11px] font-mono tabular-nums">
                    <span className="font-bold text-slate-900 dark:text-slate-100">t = {hoverReadout.t.toFixed(1)} s</span>
                    {hoverReadout.rows.slice(0, 5).map((r) => (
                      <span key={r.conc} className="inline-flex items-center gap-1 text-slate-600 dark:text-slate-300">
                        <span className="w-2 h-2 rounded-full" style={{ backgroundColor: r.color }} />
                        {fmtSci(r.conc, 3)}nM: {r.obs.toFixed(1)} / {r.fit.toFixed(1)}
                      </span>
                    ))}
                  </div>
                )}
              </div>

              {/* AICc / BIC Model Comparison Card */}
              {sprData.model_comparison && (
                <div className="mt-4 pt-3 border-t border-slate-200 dark:border-slate-800">
                  <div className="flex flex-wrap items-center justify-between gap-2 mb-2">
                    <div className="text-xs font-bold text-slate-800 dark:text-slate-200">
                      {lang === 'zh' ? '机理模型对比 (AICc / BIC 自动选模)' : 'Mechanistic Model Comparison (AICc / BIC)'}
                    </div>
                    <div className="flex items-center gap-1">
                      {(
                        [
                          ['auto', 'Auto AICc'],
                          ['1to1', '1:1'],
                          ['mtl', 'MTL'],
                          ['two_state', '2-State'],
                        ] as const
                      ).map(([mKey, mLbl]) => (
                        <button
                          key={mKey}
                          data-testid={`spr-model-${mKey}`}
                          disabled={busy || !sprData}
                          onClick={() => void handleModelSwitch(mKey)}
                          className={`px-2 py-0.5 rounded-lg text-[10.5px] font-semibold cursor-pointer disabled:opacity-45 ${
                            modelMode === mKey
                              ? 'bg-slate-900 text-white dark:bg-slate-100 dark:text-slate-900'
                              : 'bg-slate-100 text-slate-600 dark:bg-slate-800 dark:text-slate-300'
                          }`}
                        >
                          {mLbl}
                        </button>
                      ))}
                    </div>
                  </div>
                  <p className="text-[11px] text-slate-500 dark:text-slate-400 mb-2">
                    {sprData.model_comparison.recommendation_reason}
                  </p>
                  <div className="overflow-x-auto">
                    <table className="w-full text-[11px] font-mono tabular-nums">
                      <thead>
                        <tr className="text-left text-slate-500 border-b border-slate-200 dark:border-slate-800">
                          <th className="py-1">Model</th>
                          <th className="py-1">AICc</th>
                          <th className="py-1">ΔAICc</th>
                          <th className="py-1">BIC</th>
                          <th className="py-1">R²</th>
                          <th className="py-1">RMSD</th>
                          <th className="py-1">Extra</th>
                        </tr>
                      </thead>
                      <tbody>
                        {Object.values(sprData.model_comparison.models).map((m) => {
                          const isRec = m.model_id === sprData.recommended_model;
                          const isSel = m.model_id === sprData.selected_model;
                          const extra =
                            m.parameters?.damkohler_number !== undefined
                              ? `Da=${Number(m.parameters.damkohler_number).toFixed(2)}`
                              : m.parameters?.ab_star_equilibrium_fraction !== undefined
                                ? `AB*=${(Number(m.parameters.ab_star_equilibrium_fraction) * 100).toFixed(0)}%`
                                : 'Baseline';
                          return (
                            <tr
                              key={m.model_id}
                              className={`border-b border-slate-100 dark:border-slate-800/60 ${
                                isSel ? 'bg-teal-50/60 dark:bg-teal-950/30 font-semibold' : ''
                              }`}
                            >
                              <td className="py-1.5 text-slate-900 dark:text-slate-100 flex items-center gap-1.5">
                                <span>{m.display_name}</span>
                                {isRec && (
                                  <span className="px-1.5 py-0.2 rounded bg-emerald-100 text-emerald-800 dark:bg-emerald-900/60 dark:text-emerald-300 text-[9.5px] font-sans font-bold">
                                    AICc★
                                  </span>
                                )}
                              </td>
                              <td className="py-1.5">{m.aicc.toFixed(1)}</td>
                              <td className="py-1.5">{m.delta_aicc.toFixed(1)}</td>
                              <td className="py-1.5">{m.bic.toFixed(1)}</td>
                              <td className="py-1.5">{m.r_squared.toFixed(4)}</td>
                              <td className="py-1.5">
                                {m.rmsd.toFixed(3)}
                                {m.residual_reduction_pct > 1 && (
                                  <span className="ml-1 text-emerald-600 dark:text-emerald-400">
                                    (-{m.residual_reduction_pct.toFixed(0)}%)
                                  </span>
                                )}
                              </td>
                              <td className="py-1.5 text-slate-500">{extra}</td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}
            </div>

            {/* Industrial QC Panel */}
            <div className="xl:col-span-4 bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-2xl p-4 shadow-xs flex flex-col gap-3">
              <div className="flex items-center justify-between">
                <h3 className="text-xs font-bold uppercase tracking-wider text-slate-700 dark:text-slate-300 flex items-center gap-1.5">
                  <AlertTriangle className="w-3.5 h-3.5 text-amber-500" />
                  {lang === 'zh' ? '工业级动力学质控灯号' : 'Industrial Kinetics QC Gates'}
                </h3>
                <QcPill status={sprData.qc_status} size="xs" />
              </div>

              <QcAlarmList alarms={sprData.qc_alarms} />

              <div className="border-t border-slate-200 dark:border-slate-800 pt-3">
                <div className="text-[11px] font-semibold text-slate-500 dark:text-slate-400 mb-1.5">
                  {lang === 'zh' ? '各浓度独立 Local Rmax 诊断表' : 'Per-Concentration Local Rmax Diagnostic'}
                </div>
                <div className="overflow-x-auto">
                  <table className="w-full text-[11px] font-mono tabular-nums">
                    <thead>
                      <tr className="text-left text-slate-500 border-b border-slate-200 dark:border-slate-800">
                        <th className="py-1">Conc (nM)</th>
                        <th className="py-1">Local Rmax</th>
                        <th className="py-1">In Spread</th>
                      </tr>
                    </thead>
                    <tbody>
                      {sprData.diagnostics.local_rmax.per_curve.map((row) => (
                        <tr key={row.concentration_nm} className="border-b border-slate-100 dark:border-slate-800/60">
                          <td className="py-1 text-slate-800 dark:text-slate-200">{fmtSci(row.concentration_nm, 3)}</td>
                          <td className="py-1 text-slate-700 dark:text-slate-300">{row.local_rmax?.toFixed(2) ?? '—'}</td>
                          <td className="py-1 text-slate-500">{row.included_in_spread ? 'Yes' : 'Low sig'}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            </div>
          </div>
        </>
      )}
    </div>
  );
}
