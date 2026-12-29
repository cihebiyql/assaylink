import { type ChangeEvent, useMemo, useRef, useState } from 'react';
import { Activity, Download, Upload } from 'lucide-react';
import { assaylinkApi, DoseResponseBatchResult, DoseResponseSampleResult, downloadTextFile } from '../api/client';
import { arrayExtent, fmtSci, QcAlarmList, QcPill, SERIES_PALETTE } from './QcBadge';

function formatPotencyLabel(s: DoseResponseSampleResult, includeMetric = true): string {
  const isIdentifiable = s.xc50_identifiable !== false && s.xc50_nm !== null;
  if (!isIdentifiable) {
    const prefix = includeMetric ? `${s.metric_name} ` : '';
    if (s.xc50_nm_lower_bound !== undefined && s.xc50_nm_lower_bound !== null) {
      return `${prefix}≥ ${fmtSci(s.xc50_nm_lower_bound, 3)} nM (censored)`;
    }
    if (s.xc50_nm_upper_bound !== undefined && s.xc50_nm_upper_bound !== null) {
      return `${prefix}≤ ${fmtSci(s.xc50_nm_upper_bound, 3)} nM (censored)`;
    }
    return includeMetric ? `${s.metric_name} censored` : 'Censored';
  }
  if (!s.statistics.fdr_pass) {
    return includeMetric ? 'Inactive (FDR NS)' : 'Inactive';
  }
  return includeMetric ? `${s.metric_name} = ${fmtSci(s.xc50_nm, 3)} nM` : `${fmtSci(s.xc50_nm, 3)} nM`;
}

interface Props {
  lang: 'zh' | 'en';
  elisaData: DoseResponseBatchResult | null;
  onElisaLoaded: (res: DoseResponseBatchResult) => void;
  onError: (msg: string | null) => void;
}

export function DoseResponsePanel({ lang, elisaData, onElisaLoaded, onError }: Props) {
  const [busy, setBusy] = useState(false);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [mode, setMode] = useState<'auto' | 'inhibition' | 'activation'>('auto');
  const reqGenRef = useRef(0);
  const fileRef = useRef<HTMLInputElement>(null);

  const focusSample = useMemo(() => {
    if (!elisaData?.samples.length) return null;
    return elisaData.samples.find((s) => s.sample_id === selectedId) ?? elisaData.samples[0];
  }, [elisaData, selectedId]);

  const loadDemo = async (sampleName = 'sample_elisa_4pl_plate.csv') => {
    const reqId = ++reqGenRef.current;
    setBusy(true);
    onError(null);
    try {
      const txt = await assaylinkApi.getSample(sampleName);
      const res = await assaylinkApi.fitDoseResponse({ text: txt, filename: sampleName, mode, is_demo: true });
      if (reqId !== reqGenRef.current) return;
      onElisaLoaded(res);
      setSelectedId(res.samples[0]?.sample_id ?? null);
    } catch (e) {
      if (reqId === reqGenRef.current) onError(e instanceof Error ? e.message : String(e));
    } finally {
      if (reqId === reqGenRef.current) setBusy(false);
    }
  };

  const handleModeChange = async (nextMode: 'auto' | 'inhibition' | 'activation') => {
    setMode(nextMode);
    if (!elisaData) return;
    const reqId = ++reqGenRef.current;
    setBusy(true);
    onError(null);
    try {
      const res = await assaylinkApi.refitDoseResponse({ mode: nextMode });
      if (reqId !== reqGenRef.current) return;
      onElisaLoaded(res);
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
      const res = (await assaylinkApi.uploadFile('dose_response', file, { mode })) as DoseResponseBatchResult;
      if (reqId !== reqGenRef.current) return;
      onElisaLoaded(res);
      setSelectedId(res.samples[0]?.sample_id ?? null);
    } catch (err) {
      if (reqId === reqGenRef.current) onError(err instanceof Error ? err.message : String(err));
    } finally {
      if (reqId === reqGenRef.current) setBusy(false);
      e.target.value = '';
    }
  };

  const handleExportSvg = async () => {
    if (!focusSample) return;
    try {
      const { svg } = await assaylinkApi.exportSvg({ modality: 'dose_response', sample_id: focusSample.sample_id });
      downloadTextFile(`${focusSample.sample_id}_4pl.svg`, svg, 'image/svg+xml;charset=utf-8');
    } catch (err) {
      onError(err instanceof Error ? err.message : String(err));
    }
  };

  const chart = useMemo(() => {
    if (!elisaData?.samples.length || !focusSample) return null;
    const W = 720;
    const H = 390;
    const ml = 58;
    const mr = 20;
    const mt = 18;
    const mainH = 240;
    const gap = 22;
    const resH = 74;
    const pw = W - ml - mr;
    const resTop = mt + mainH + gap;

    let xmin = Infinity;
    let xmax = -Infinity;
    let yLo = Infinity;
    let yHi = -Infinity;
    for (const s of elisaData.samples) {
      [xmin, xmax] = arrayExtent(s.curve_grid.log10_conc_nm, xmin, xmax);
      [yLo, yHi] = arrayExtent(s.points.response, yLo, yHi);
      [yLo, yHi] = arrayExtent(s.curve_grid.fitted, yLo, yHi);
    }
    if (!Number.isFinite(xmin) || !Number.isFinite(xmax)) {
      xmin = -1;
      xmax = 2;
    }
    if (!Number.isFinite(yLo) || !Number.isFinite(yHi)) {
      yLo = 0;
      yHi = 1;
    }
    const ypad = Math.max(0.05, (yHi - yLo) * 0.12);
    const ymin = yLo - ypad;
    const ymax = yHi + ypad;
    const [rLo, rHi] = arrayExtent(focusSample.points.residuals, 0, 0);
    const rAbs = Math.max(Math.abs(rLo), Math.abs(rHi), 0.05) * 1.25;

    const sx = (v: number) => ml + ((v - xmin) / Math.max(xmax - xmin, 1e-6)) * pw;
    const sy = (v: number) => mt + mainH - ((v - ymin) / Math.max(ymax - ymin, 1e-6)) * mainH;
    const sr = (v: number) => resTop + resH / 2 - (v / rAbs) * (resH / 2);

    const decades: number[] = [];
    for (let d = Math.ceil(xmin); d <= Math.floor(xmax); d++) decades.push(d);

    return { W, H, ml, mt, mainH, resTop, resH, pw, xmin, xmax, ymin, ymax, rAbs, sx, sy, sr, decades };
  }, [elisaData, focusSample]);

  return (
    <div className="space-y-4">
      <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-2xl p-4 flex flex-wrap items-center justify-between gap-3 shadow-xs">
        <div>
          <h2 className="text-sm font-bold text-slate-900 dark:text-slate-100 flex items-center gap-2">
            <Activity className="w-4 h-4 text-blue-600 dark:text-blue-400" />
            {lang === 'zh' ? 'ELISA / 细胞活性 4PL 剂量-响应拟合 + BH-FDR 质控' : 'ELISA / Cell Viability 4PL Dose-Response + BH-FDR QC'}
          </h2>
          <p className="text-xs text-slate-500 dark:text-slate-400 mt-0.5">
            {lang === 'zh'
              ? '净室 4PL 回归求解 IC50/EC50、Hill 斜率、Top/Bottom 与 95% CI，自动嵌套 F 检验 + Benjamini-Hochberg FDR 过滤无效曲线'
              : 'Clean-room 4PL regression (IC50/EC50, Hill, Top/Bottom, 95% CI) with nested F-test & Benjamini-Hochberg FDR'}
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <select
            data-testid="elisa-mode-select"
            disabled={busy}
            value={mode}
            onChange={(e) => void handleModeChange(e.target.value as 'auto' | 'inhibition' | 'activation')}
            className="px-2.5 py-1.5 rounded-xl text-xs font-semibold bg-slate-50 dark:bg-slate-800 border border-slate-200 dark:border-slate-700 text-slate-800 dark:text-slate-200 disabled:opacity-50"
          >
            <option value="auto">Auto (IC50/EC50)</option>
            <option value="inhibition">Inhibition (IC50)</option>
            <option value="activation">Activation (EC50)</option>
          </select>
          <button
            data-testid="elisa-load-demo"
            disabled={busy}
            onClick={() => loadDemo('sample_elisa_4pl_plate.csv')}
            className="px-3 py-1.5 rounded-xl text-xs font-semibold bg-teal-600 hover:bg-teal-700 text-white transition cursor-pointer"
          >
            {lang === 'zh' ? '6 变体 ELISA 样例' : '6-Variant Plate'}
          </button>
          <button
            data-testid="elisa-load-hook"
            disabled={busy}
            onClick={() => loadDemo('sample_elisa_hook_effect.csv')}
            className="px-3 py-1.5 rounded-xl text-xs font-semibold bg-amber-50 hover:bg-amber-100 text-amber-800 border border-amber-200 dark:bg-amber-950/60 dark:hover:bg-amber-950 dark:text-amber-300 dark:border-amber-800 transition cursor-pointer"
          >
            {lang === 'zh' ? 'Hook 钩状 + LOF 样例' : 'Hook + LOF Demo'}
          </button>
          <input ref={fileRef} type="file" accept=".csv,.tsv,.txt,.xlsx,.json" onChange={handleUpload} className="hidden" />
          <button
            disabled={busy}
            onClick={() => fileRef.current?.click()}
            className="px-3 py-1.5 rounded-xl text-xs font-semibold bg-slate-100 hover:bg-slate-200 text-slate-700 dark:bg-slate-800 dark:text-slate-200 flex items-center gap-1.5 cursor-pointer"
          >
            <Upload className="w-3.5 h-3.5" />
            {lang === 'zh' ? '上传数据' : 'Upload Data'}
          </button>
          <button
            disabled={!focusSample}
            onClick={handleExportSvg}
            className="px-3 py-1.5 rounded-xl text-xs font-semibold bg-slate-900 hover:bg-slate-800 text-white dark:bg-slate-100 dark:text-slate-900 flex items-center gap-1.5 cursor-pointer disabled:opacity-40"
          >
            <Download className="w-3.5 h-3.5" />
            {lang === 'zh' ? '导出矢量 SVG' : 'Export SVG'}
          </button>
        </div>
      </div>

      {elisaData && focusSample && chart && (
        <div className="grid grid-cols-1 xl:grid-cols-12 gap-4">
          <div className="xl:col-span-7 bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-2xl p-4 shadow-xs">
            <div className="flex flex-wrap items-center justify-between gap-2 mb-2">
              <div className="text-xs font-bold text-slate-900 dark:text-slate-100">
                {focusSample.sample_id} · {formatPotencyLabel(focusSample, true)}
                {focusSample.xc50_identifiable !== false && focusSample.xc50_nm !== null && focusSample.statistics.fdr_pass
                  ? ` · Hill = ${focusSample.hill_slope.toFixed(2)}`
                  : ''}
              </div>
              <span className="text-[11px] font-mono text-slate-500">
                BH FDR significant: {elisaData.fdr_significant_count}/{elisaData.n_samples} (α={elisaData.fdr_alpha})
              </span>
            </div>

            <svg viewBox={`0 0 ${chart.W} ${chart.H}`} className="w-full h-auto select-none">
              <rect x={chart.ml} y={chart.mt} width={chart.pw} height={chart.mainH} className="fill-slate-50 dark:fill-slate-950/70 stroke-slate-200 dark:stroke-slate-800" rx="4" />
              <rect x={chart.ml} y={chart.resTop} width={chart.pw} height={chart.resH} className="fill-slate-50 dark:fill-slate-950/70 stroke-slate-200 dark:stroke-slate-800" rx="4" />

              {chart.decades.map((d) => {
                const px = chart.sx(d);
                return (
                  <g key={d}>
                    <line x1={px} y1={chart.mt} x2={px} y2={chart.mt + chart.mainH} className="stroke-slate-200 dark:stroke-slate-800" />
                    <line x1={px} y1={chart.resTop} x2={px} y2={chart.resTop + chart.resH} className="stroke-slate-200 dark:stroke-slate-800" />
                    <text x={px} y={chart.resTop + chart.resH + 15} textAnchor="middle" className="fill-slate-500 text-[10px] font-mono">
                      10^{d} nM
                    </text>
                  </g>
                );
              })}

              {[0, 0.25, 0.5, 0.75, 1].map((f) => {
                const yv = chart.ymin + f * (chart.ymax - chart.ymin);
                const py = chart.sy(yv);
                return (
                  <g key={f}>
                    <line x1={chart.ml} y1={py} x2={chart.ml + chart.pw} y2={py} className="stroke-slate-200 dark:stroke-slate-800" />
                    <text x={chart.ml - 7} y={py + 3} textAnchor="end" className="fill-slate-500 text-[10px] font-mono">
                      {yv.toFixed(2)}
                    </text>
                  </g>
                );
              })}

              <line x1={chart.ml} y1={chart.sr(0)} x2={chart.ml + chart.pw} y2={chart.sr(0)} stroke="#94A3B8" strokeDasharray="4,3" />
              <text x={chart.ml - 7} y={chart.sr(chart.rAbs * 0.75) + 3} textAnchor="end" className="fill-slate-400 text-[9px] font-mono">
                +{(chart.rAbs * 0.75).toFixed(2)}
              </text>
              <text x={chart.ml - 7} y={chart.sr(-chart.rAbs * 0.75) + 3} textAnchor="end" className="fill-slate-400 text-[9px] font-mono">
                -{(chart.rAbs * 0.75).toFixed(2)}
              </text>
              <text x={15} y={chart.resTop + chart.resH / 2} textAnchor="middle" transform={`rotate(-90 15 ${chart.resTop + chart.resH / 2})`} className="fill-slate-500 text-[10px] font-semibold">
                Resid
              </text>

              {/* Focus IC50/EC50 CI shaded band */}
              {focusSample.statistics.fdr_pass &&
                focusSample.xc50_identifiable !== false &&
                focusSample.xc50_nm !== null &&
                focusSample.xc50_ci95_nm[0] !== null &&
                focusSample.xc50_ci95_nm[1] !== null &&
                focusSample.xc50_ci95_nm[0] > 0 &&
                focusSample.xc50_ci95_nm[1] > 0 &&
                (() => {
                  const x1 = Math.max(chart.ml, Math.min(chart.ml + chart.pw, chart.sx(Math.log10(focusSample.xc50_ci95_nm[0]!))));
                  const x2 = Math.max(chart.ml, Math.min(chart.ml + chart.pw, chart.sx(Math.log10(focusSample.xc50_ci95_nm[1]!))));
                  if (x2 <= x1 + 0.5) return null;
                  return <rect x={x1} y={chart.mt} width={x2 - x1} height={chart.mainH} fill="#0F766E" fillOpacity="0.12" />;
                })()}

              {elisaData.samples.map((s, idx) => {
                const col = SERIES_PALETTE[idx % SERIES_PALETTE.length];
                const isFocus = s.sample_id === focusSample.sample_id;
                const pts = s.curve_grid.log10_conc_nm
                  .map((lx, i) => `${chart.sx(lx).toFixed(1)},${chart.sy(s.curve_grid.fitted[i]).toFixed(1)}`)
                  .join(' ');
                return (
                  <g key={s.sample_id}>
                    <polyline
                      fill="none"
                      stroke={col}
                      strokeWidth={isFocus ? 2.5 : 1.3}
                      strokeOpacity={isFocus ? 1 : 0.45}
                      strokeDasharray={s.statistics.fdr_pass ? undefined : '4,3'}
                      points={pts}
                    />
                    {s.replicates.map((r) => (
                      <g key={`${s.sample_id}-${r.concentration_nm}`}>
                        {r.sd > 0 && (
                          <line
                            x1={chart.sx(r.log10_conc_nm)}
                            y1={chart.sy(r.mean + r.sd)}
                            x2={chart.sx(r.log10_conc_nm)}
                            y2={chart.sy(r.mean - r.sd)}
                            stroke={col}
                            strokeOpacity={isFocus ? 0.9 : 0.35}
                            strokeWidth="1.2"
                          />
                        )}
                        <circle
                          cx={chart.sx(r.log10_conc_nm)}
                          cy={chart.sy(r.mean)}
                          r={isFocus ? 3.8 : 2.5}
                          fill={col}
                          fillOpacity={isFocus ? 1 : 0.45}
                          stroke="#FFFFFF"
                          strokeWidth="0.9"
                        />
                      </g>
                    ))}
                  </g>
                );
              })}

              {/* Focus residuals */}
              {focusSample.points.log10_conc_nm.map((lx, i) => (
                <circle key={i} cx={chart.sx(lx)} cy={chart.sr(focusSample.points.residuals[i])} r="3" fill="#0F766E" fillOpacity="0.8" />
              ))}
            </svg>
            {focusSample.hook_effect?.detected && (
              <div className="mt-3 px-3 py-2 rounded-xl bg-amber-50/80 dark:bg-amber-950/40 border border-amber-200 dark:border-amber-800 text-[11px] flex flex-wrap items-center justify-between gap-2">
                <span className="font-semibold text-amber-900 dark:text-amber-200">
                  {lang === 'zh'
                    ? `高浓度钩状效应 (Hook/Prozone) 折返 ${focusSample.hook_effect.rebound_pct.toFixed(1)}%`
                    : `High-dose Hook/Prozone rebound (${focusSample.hook_effect.rebound_pct.toFixed(1)}%)`}
                </span>
                {focusSample.hook_effect.hook_trimmed_xc50_nm !== null && (
                  <span className="font-mono font-bold text-amber-800 dark:text-amber-300">
                    Trimmed {focusSample.metric_name} = {fmtSci(focusSample.hook_effect.hook_trimmed_xc50_nm, 3)} nM
                  </span>
                )}
              </div>
            )}
          </div>

          <div className="xl:col-span-5 space-y-4">
            <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-2xl p-4 shadow-xs">
              <h3 className="text-xs font-bold uppercase tracking-wider text-slate-700 dark:text-slate-300 mb-2">
                {lang === 'zh' ? '多变体 4PL + BH-FDR 汇总表' : 'Multi-Variant 4PL & BH-FDR Table'}
              </h3>
              <div className="overflow-x-auto">
                <table className="w-full text-xs tabular-nums">
                  <thead>
                    <tr className="text-left text-[11px] text-slate-500 border-b border-slate-200 dark:border-slate-800">
                      <th className="py-1.5">Variant</th>
                      <th className="py-1.5">IC50/EC50</th>
                      <th className="py-1.5">Hill</th>
                      <th className="py-1.5">BH q</th>
                      <th className="py-1.5">LOF p</th>
                      <th className="py-1.5">QC</th>
                    </tr>
                  </thead>
                  <tbody>
                    {elisaData.samples.map((s, idx) => (
                      <tr
                        key={s.sample_id}
                        onClick={() => setSelectedId(s.sample_id)}
                        className={`border-b border-slate-100 dark:border-slate-800/60 cursor-pointer ${
                          s.sample_id === focusSample.sample_id ? 'bg-teal-50/70 dark:bg-teal-950/30' : 'hover:bg-slate-50 dark:hover:bg-slate-800/50'
                        }`}
                      >
                        <td className="py-1.5 font-semibold text-slate-900 dark:text-slate-100 flex items-center gap-1.5">
                          <span className="w-2 h-2 rounded-full shrink-0" style={{ backgroundColor: SERIES_PALETTE[idx % SERIES_PALETTE.length] }} />
                          <span>{s.sample_id}</span>
                          {s.hook_effect?.detected && (
                            <span className="px-1 py-0.2 rounded bg-amber-100 text-amber-800 dark:bg-amber-900/60 dark:text-amber-300 text-[9px] font-bold">
                              HOOK
                            </span>
                          )}
                        </td>
                        <td className="py-1.5 font-mono">
                          {s.xc50_identifiable === false || s.xc50_nm === null ? (
                            <span className="text-amber-700 dark:text-amber-400">{formatPotencyLabel(s, false)}</span>
                          ) : s.statistics.fdr_pass ? (
                            `${fmtSci(s.xc50_nm, 3)} nM`
                          ) : (
                            <span className="text-slate-400">Inactive</span>
                          )}
                        </td>
                        <td className="py-1.5 font-mono">
                          {s.statistics.fdr_pass && s.xc50_identifiable !== false && s.xc50_nm !== null ? (
                            s.hill_slope.toFixed(2)
                          ) : (
                            <span className="text-slate-400">—</span>
                          )}
                        </td>
                        <td className="py-1.5 font-mono text-slate-500">{fmtSci(s.statistics.q_value_bh, 2)}</td>
                        <td className={`py-1.5 font-mono ${s.statistics.lack_of_fit_significant ? 'text-amber-700 dark:text-amber-400 font-bold' : 'text-slate-500'}`}>
                          {s.statistics.lack_of_fit_p !== undefined && s.statistics.lack_of_fit_p !== null
                            ? fmtSci(s.statistics.lack_of_fit_p, 2)
                            : '—'}
                        </td>
                        <td className="py-1.5"><QcPill status={s.qc_status} size="xs" /></td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-2xl p-4 shadow-xs">
              <h3 className="text-xs font-bold uppercase tracking-wider text-slate-700 dark:text-slate-300 mb-2">
                {lang === 'zh' ? '当前曲线 4PL 质控' : 'Active Curve QC'}
              </h3>
              <QcAlarmList alarms={focusSample.qc_alarms} />
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
