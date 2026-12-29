import { type ChangeEvent, useMemo, useRef, useState } from 'react';
import { Download, Flame, Upload } from 'lucide-react';
import { assaylinkApi, downloadTextFile, ThermalBatchResult } from '../api/client';
import { arrayExtent, QcAlarmList, QcPill, SERIES_PALETTE } from './QcBadge';

interface Props {
  lang: 'zh' | 'en';
  thermalData: ThermalBatchResult | null;
  onThermalLoaded: (res: ThermalBatchResult) => void;
  onError: (msg: string | null) => void;
}

export function ThermalDsfPanel({ lang, thermalData, onThermalLoaded, onError }: Props) {
  const [busy, setBusy] = useState(false);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [modelMode, setModelMode] = useState<'auto' | 'single' | 'dual'>('auto');
  const reqGenRef = useRef(0);
  const fileRef = useRef<HTMLInputElement>(null);

  const focusSample = useMemo(() => {
    if (!thermalData?.samples.length) return null;
    return thermalData.samples.find((s) => s.sample_id === selectedId) ?? thermalData.samples[0];
  }, [thermalData, selectedId]);

  const loadDemo = async (sampleName = 'sample_nanodsf_variants.csv', modeOverride?: 'auto' | 'single' | 'dual') => {
    const reqId = ++reqGenRef.current;
    const effMode = modeOverride ?? modelMode;
    if (modeOverride) setModelMode(modeOverride);
    setBusy(true);
    onError(null);
    try {
      const txt = await assaylinkApi.getSample(sampleName);
      const res = await assaylinkApi.fitThermal({
        text: txt,
        filename: sampleName,
        model_selection: effMode,
        is_demo: true,
      });
      if (reqId !== reqGenRef.current) return;
      onThermalLoaded(res);
      setSelectedId(res.samples[0]?.sample_id ?? null);
    } catch (e) {
      if (reqId === reqGenRef.current) onError(e instanceof Error ? e.message : String(e));
    } finally {
      if (reqId === reqGenRef.current) setBusy(false);
    }
  };

  const handleModelSwitch = async (nextMode: 'auto' | 'single' | 'dual') => {
    setModelMode(nextMode);
    if (!thermalData) return;
    const reqId = ++reqGenRef.current;
    setBusy(true);
    onError(null);
    try {
      const res = await assaylinkApi.refitThermal({ model_selection: nextMode });
      if (reqId !== reqGenRef.current) return;
      onThermalLoaded(res);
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
      const res = (await assaylinkApi.uploadFile('thermal', file, { model_selection: modelMode })) as ThermalBatchResult;
      if (reqId !== reqGenRef.current) return;
      onThermalLoaded(res);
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
      const { svg } = await assaylinkApi.exportSvg({ modality: 'thermal', sample_id: focusSample.sample_id });
      downloadTextFile(`${focusSample.sample_id}_nanodsf.svg`, svg, 'image/svg+xml;charset=utf-8');
    } catch (err) {
      onError(err instanceof Error ? err.message : String(err));
    }
  };

  const chart = useMemo(() => {
    if (!thermalData?.samples.length || !focusSample) return null;
    const W = 720;
    const H = 400;
    const ml = 60;
    const mr = 20;
    const mt = 18;
    const topH = 210;
    const gap = 24;
    const botH = 112;
    const pw = W - ml - mr;
    const botTop = mt + topH + gap;

    let tmin = Infinity;
    let tmax = -Infinity;
    let rLo = Infinity;
    let rHi = -Infinity;
    let dLo = Infinity;
    let dHi = -Infinity;
    for (const s of thermalData.samples) {
      [tmin, tmax] = arrayExtent(s.trace.temperature_c, tmin, tmax);
      [rLo, rHi] = arrayExtent(s.trace.ratio, rLo, rHi);
      [dLo, dHi] = arrayExtent(s.trace.first_derivative, dLo, dHi);
    }
    const rpad = Math.max(0.02, (rHi - rLo) * 0.1);
    const dpad = Math.max(1e-4, (dHi - dLo) * 0.12);
    const rmin = rLo - rpad;
    const rmax = rHi + rpad;
    const dmin = dLo - dpad;
    const dmax = dHi + dpad;

    const sx = (v: number) => ml + ((v - tmin) / Math.max(tmax - tmin, 1e-6)) * pw;
    const sy = (v: number) => mt + topH - ((v - rmin) / Math.max(rmax - rmin, 1e-6)) * topH;
    const sd = (v: number) => botTop + botH - ((v - dmin) / Math.max(dmax - dmin, 1e-6)) * botH;

    const series = thermalData.samples.map((s, idx) => {
      const ts = s.trace.temperature_c;
      const scat = s.trace.scattering_delta;
      let scatPts = '';
      if (scat && scat.length === ts.length) {
        const [sLo, sHi] = arrayExtent(scat, 0, 1);
        const sMin = Math.min(0, sLo);
        const sMax = Math.max(1, sHi) * 1.1;
        const ss = (v: number) => botTop + botH - ((v - sMin) / Math.max(sMax - sMin, 1e-6)) * botH;
        scatPts = ts.map((t, i) => `${sx(t).toFixed(1)},${ss(scat[i]).toFixed(1)}`).join(' ');
      }
      return {
        sample_id: s.sample_id,
        tm_c: s.tm_c,
        tm2_c: s.tm2_c,
        t_agg_c: s.t_agg_c,
        t_onset_c: s.t_onset_c,
        color: SERIES_PALETTE[idx % SERIES_PALETTE.length],
        rawPts: ts.map((t, i) => `${sx(t).toFixed(1)},${sy(s.trace.ratio[i]).toFixed(1)}`).join(' '),
        fitPts: ts.map((t, i) => `${sx(t).toFixed(1)},${sy(s.trace.fitted[i]).toFixed(1)}`).join(' '),
        derPts: ts.map((t, i) => `${sx(t).toFixed(1)},${sd(s.trace.first_derivative[i]).toFixed(1)}`).join(' '),
        scatPts,
      };
    });

    return { W, H, ml, mt, topH, botTop, botH, pw, tmin, tmax, rmin, rmax, dmin, dmax, sx, sy, sd, series };
  }, [thermalData, focusSample]);

  return (
    <div className="space-y-4">
      <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-2xl p-4 flex flex-wrap items-center justify-between gap-3 shadow-xs">
        <div>
          <h2 className="text-sm font-bold text-slate-900 dark:text-slate-100 flex items-center gap-2">
            <Flame className="w-4 h-4 text-amber-500" />
            {lang === 'zh' ? 'nanoDSF / DSF 热稳定性两态 Boltzmann 拟合' : 'nanoDSF / DSF Thermal Unfolding & Two-State Boltzmann'}
          </h2>
          <p className="text-xs text-slate-500 dark:text-slate-400 mt-0.5">
            {lang === 'zh'
              ? '350/330 nm 荧光比值 Savitzky-Golay 平滑求一阶导 + 斜基线两态拟合提取 T_m、ΔT_m、T_onset 与 95% CI'
              : 'F350/F330 Savitzky-Golay dR/dT peak + sloping-baseline two-state Boltzmann T_m, ΔT_m & T_onset (95% CI)'}
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <div className="inline-flex items-center rounded-xl border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-800 p-0.5">
            {(
              [
                ['auto', 'Auto'],
                ['single', 'Single'],
                ['dual', 'Dual'],
              ] as const
            ).map(([mKey, mLbl]) => (
              <button
                key={mKey}
                data-testid={`dsf-model-${mKey}`}
                disabled={busy}
                onClick={() => void handleModelSwitch(mKey)}
                className={`px-2 py-1 rounded-lg text-[11px] font-semibold transition cursor-pointer disabled:opacity-45 ${
                  modelMode === mKey
                    ? 'bg-slate-900 text-white dark:bg-slate-100 dark:text-slate-900'
                    : 'text-slate-600 dark:text-slate-300'
                }`}
              >
                {mLbl}
              </button>
            ))}
          </div>
          <button
            data-testid="dsf-load-demo"
            disabled={busy}
            onClick={() => void loadDemo('sample_nanodsf_variants.csv', 'auto')}
            className="px-3 py-1.5 rounded-xl text-xs font-semibold bg-teal-600 hover:bg-teal-700 text-white transition cursor-pointer disabled:opacity-50"
          >
            {lang === 'zh' ? '4 变体单域样例' : '4-Variant Single-Tm'}
          </button>
          <button
            data-testid="dsf-load-mab"
            disabled={busy}
            onClick={() => void loadDemo('sample_nanodsf_mab_dual_tm_tagg.csv', 'auto')}
            className="px-3 py-1.5 rounded-xl text-xs font-semibold bg-violet-50 hover:bg-violet-100 text-violet-700 border border-violet-200 dark:bg-violet-950/60 dark:hover:bg-violet-950 dark:text-violet-300 dark:border-violet-800 transition cursor-pointer disabled:opacity-50"
          >
            {lang === 'zh' ? 'mAb 双域 Tm + T_agg' : 'mAb Dual-Tm + T_agg'}
          </button>
          <input ref={fileRef} type="file" accept=".csv,.tsv,.txt,.xlsx,.json" onChange={handleUpload} className="hidden" />
          <button
            disabled={busy}
            onClick={() => fileRef.current?.click()}
            className="px-3 py-1.5 rounded-xl text-xs font-semibold bg-slate-100 hover:bg-slate-200 text-slate-700 dark:bg-slate-800 dark:hover:bg-slate-700 dark:text-slate-200 flex items-center gap-1.5 transition cursor-pointer"
          >
            <Upload className="w-3.5 h-3.5" />
            {lang === 'zh' ? '上传数据' : 'Upload Data'}
          </button>
          <button
            disabled={!focusSample}
            onClick={handleExportSvg}
            className="px-3 py-1.5 rounded-xl text-xs font-semibold bg-slate-900 hover:bg-slate-800 text-white dark:bg-slate-100 dark:text-slate-900 flex items-center gap-1.5 transition cursor-pointer disabled:opacity-40"
          >
            <Download className="w-3.5 h-3.5" />
            {lang === 'zh' ? '导出矢量 SVG' : 'Export SVG'}
          </button>
        </div>
      </div>

      {thermalData && focusSample && chart && (
        <div className="grid grid-cols-1 xl:grid-cols-12 gap-4">
          <div className="xl:col-span-8 bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-2xl p-4 shadow-xs">
            <div className="flex flex-wrap items-center justify-between gap-2 mb-2">
              <div className="text-xs font-bold text-slate-900 dark:text-slate-100 flex flex-wrap items-center gap-2">
                <span>
                  {focusSample.sample_id}: T_m1 = {focusSample.tm_c.toFixed(2)} °C
                  {focusSample.tm2_c !== null ? ` · T_m2 = ${focusSample.tm2_c.toFixed(2)} °C` : ''}
                  {focusSample.t_agg_c !== null ? ` · T_agg = ${focusSample.t_agg_c.toFixed(2)} °C` : ''}
                </span>
                {focusSample.selected_model === 'dual_domain_two_state' && (
                  <span className="px-1.5 py-0.5 rounded bg-violet-100 text-violet-800 dark:bg-violet-900/60 dark:text-violet-300 text-[10px] font-semibold">
                    Dual-Domain AICc (Δ={focusSample.model_comparison?.delta_aicc_single_minus_dual?.toFixed(0) ?? '—'})
                  </span>
                )}
                {focusSample.trace.scattering_delta && (
                  <span className="px-1.5 py-0.5 rounded bg-amber-50 text-amber-800 dark:bg-amber-950/60 dark:text-amber-300 border border-amber-200 dark:border-amber-800 text-[10px] font-mono">
                    --- ΔScattering (norm.)
                  </span>
                )}
              </div>
              <div className="flex flex-wrap gap-1.5">
                {thermalData.samples.map((s, idx) => (
                  <button
                    key={s.sample_id}
                    onClick={() => setSelectedId(s.sample_id)}
                    className={`px-2 py-0.5 rounded-lg text-[11px] font-semibold flex items-center gap-1 border cursor-pointer transition ${
                      s.sample_id === focusSample.sample_id
                        ? 'bg-slate-900 text-white border-slate-900 dark:bg-slate-100 dark:text-slate-900 dark:border-slate-100'
                        : 'bg-slate-50 text-slate-700 border-slate-200 dark:bg-slate-800 dark:text-slate-300 dark:border-slate-700'
                    }`}
                  >
                    <span className="w-2 h-2 rounded-full" style={{ backgroundColor: SERIES_PALETTE[idx % SERIES_PALETTE.length] }} />
                    {s.sample_id}
                  </button>
                ))}
              </div>
            </div>

            <svg viewBox={`0 0 ${chart.W} ${chart.H}`} className="w-full h-auto select-none">
              <rect x={chart.ml} y={chart.mt} width={chart.pw} height={chart.topH} className="fill-slate-50 dark:fill-slate-950/70 stroke-slate-200 dark:stroke-slate-800" strokeWidth="1" rx="4" />
              <rect x={chart.ml} y={chart.botTop} width={chart.pw} height={chart.botH} className="fill-slate-50 dark:fill-slate-950/70 stroke-slate-200 dark:stroke-slate-800" strokeWidth="1" rx="4" />

              {[0, 0.25, 0.5, 0.75, 1].map((f) => {
                const tv = chart.tmin + f * (chart.tmax - chart.tmin);
                const rv = chart.rmin + f * (chart.rmax - chart.rmin);
                const px = chart.sx(tv);
                const py = chart.sy(rv);
                return (
                  <g key={f}>
                    <line x1={px} y1={chart.mt} x2={px} y2={chart.mt + chart.topH} className="stroke-slate-200 dark:stroke-slate-800" />
                    <line x1={px} y1={chart.botTop} x2={px} y2={chart.botTop + chart.botH} className="stroke-slate-200 dark:stroke-slate-800" />
                    <line x1={chart.ml} y1={py} x2={chart.ml + chart.pw} y2={py} className="stroke-slate-200 dark:stroke-slate-800" />
                    <text x={px} y={chart.botTop + chart.botH + 15} textAnchor="middle" className="fill-slate-500 text-[10px] font-mono">
                      {tv.toFixed(0)}°C
                    </text>
                    <text x={chart.ml - 7} y={py + 3} textAnchor="end" className="fill-slate-500 text-[10px] font-mono">
                      {rv.toFixed(2)}
                    </text>
                  </g>
                );
              })}

              {chart.series.map((s) => {
                const isFocus = s.sample_id === focusSample.sample_id;
                return (
                  <g key={s.sample_id}>
                    <polyline fill="none" stroke={s.color} strokeWidth="1.2" strokeOpacity={isFocus ? 0.38 : 0.18} points={s.rawPts} />
                    <polyline fill="none" stroke={s.color} strokeWidth={isFocus ? 2.4 : 1.3} strokeOpacity={isFocus ? 1 : 0.45} points={s.fitPts} />
                    <polyline fill="none" stroke={s.color} strokeWidth={isFocus ? 2.2 : 1.2} strokeOpacity={isFocus ? 1 : 0.45} points={s.derPts} />
                    {isFocus && (
                      <>
                        {s.scatPts && (
                          <polyline fill="none" stroke="#D97706" strokeWidth="1.6" strokeDasharray="4,2" strokeOpacity="0.85" points={s.scatPts} />
                        )}
                        {(() => {
                          const xTm1 = chart.sx(s.tm_c);
                          const flipTm1 = xTm1 > chart.ml + chart.pw - 90;
                          const xOn = chart.sx(s.t_onset_c);
                          const flipOn = xOn > chart.ml + chart.pw - 95;
                          return (
                            <>
                              <line x1={xTm1} y1={chart.mt} x2={xTm1} y2={chart.botTop + chart.botH} stroke={s.color} strokeDasharray="5,3" strokeWidth="1.4" />
                              <text x={flipTm1 ? xTm1 - 5 : xTm1 + 5} y={chart.mt + 14} textAnchor={flipTm1 ? 'end' : 'start'} fill={s.color} className="text-[10px] font-bold">
                                T_m1 {s.tm_c.toFixed(1)}°C
                              </text>
                              {s.tm2_c !== null && (() => {
                                const xTm2 = chart.sx(s.tm2_c);
                                const flipTm2 = xTm2 > chart.ml + chart.pw - 90;
                                return (
                                  <>
                                    <line x1={xTm2} y1={chart.mt} x2={xTm2} y2={chart.botTop + chart.botH} stroke="#7C3AED" strokeDasharray="5,3" strokeWidth="1.4" />
                                    <text x={flipTm2 ? xTm2 - 5 : xTm2 + 5} y={chart.mt + 27} textAnchor={flipTm2 ? 'end' : 'start'} fill="#7C3AED" className="text-[10px] font-bold">
                                      T_m2 {s.tm2_c.toFixed(1)}°C
                                    </text>
                                  </>
                                );
                              })()}
                              {s.t_agg_c !== null && (() => {
                                const xAgg = chart.sx(s.t_agg_c);
                                const flipRight = xAgg < chart.ml + 95;
                                return (
                                  <>
                                    <line x1={xAgg} y1={chart.mt} x2={xAgg} y2={chart.botTop + chart.botH} stroke="#D97706" strokeDasharray="3,2" strokeWidth="1.4" />
                                    <text x={flipRight ? xAgg + 5 : xAgg - 5} y={chart.mt + 40} textAnchor={flipRight ? 'start' : 'end'} fill="#D97706" className="text-[9.5px] font-bold">
                                      T_agg {s.t_agg_c.toFixed(1)}°C
                                    </text>
                                  </>
                                );
                              })()}
                              <line x1={xOn} y1={chart.mt} x2={xOn} y2={chart.mt + chart.topH} stroke="#64748B" strokeDasharray="3,3" strokeWidth="1" />
                              <text x={flipOn ? xOn - 4 : xOn + 4} y={chart.mt + chart.topH - 7} textAnchor={flipOn ? 'end' : 'start'} className="fill-slate-500 text-[9.5px] font-mono">
                                T_onset {s.t_onset_c.toFixed(1)}°C
                              </text>
                            </>
                          );
                        })()}
                      </>
                    )}
                  </g>
                );
              })}

              <text x={15} y={chart.mt + chart.topH / 2} textAnchor="middle" transform={`rotate(-90 15 ${chart.mt + chart.topH / 2})`} className="fill-slate-600 dark:fill-slate-400 text-[11px] font-semibold">
                F350 / F330
              </text>
              <text x={15} y={chart.botTop + chart.botH / 2} textAnchor="middle" transform={`rotate(-90 15 ${chart.botTop + chart.botH / 2})`} className="fill-slate-500 text-[10px] font-semibold">
                dR/dT
              </text>
            </svg>
          </div>

          <div className="xl:col-span-4 space-y-4">
            <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-2xl p-4 shadow-xs">
              <h3 className="text-xs font-bold uppercase tracking-wider text-slate-700 dark:text-slate-300 mb-2">
                {lang === 'zh' ? '变体热稳定性排行 (ΔT_m vs WT)' : 'Thermal Stability Table (ΔT_m vs WT)'}
              </h3>
              <div className="overflow-x-auto">
                <table className="w-full text-xs tabular-nums">
                  <thead>
                    <tr className="text-left text-[11px] text-slate-500 border-b border-slate-200 dark:border-slate-800">
                      <th className="py-1.5">Variant</th>
                      <th className="py-1.5">T_m1</th>
                      <th className="py-1.5">T_m2</th>
                      <th className="py-1.5">T_agg</th>
                      <th className="py-1.5">QC</th>
                    </tr>
                  </thead>
                  <tbody>
                    {thermalData.samples.map((s) => (
                      <tr
                        key={s.sample_id}
                        onClick={() => setSelectedId(s.sample_id)}
                        className={`border-b border-slate-100 dark:border-slate-800/60 cursor-pointer ${
                          s.sample_id === focusSample.sample_id ? 'bg-teal-50/70 dark:bg-teal-950/30' : 'hover:bg-slate-50 dark:hover:bg-slate-800/50'
                        }`}
                      >
                        <td className="py-1.5 font-semibold text-slate-900 dark:text-slate-100">{s.sample_id}</td>
                        <td className="py-1.5 font-mono">{s.tm_c.toFixed(1)}°</td>
                        <td className="py-1.5 font-mono text-violet-700 dark:text-violet-300">{s.tm2_c !== null ? `${s.tm2_c.toFixed(1)}°` : '—'}</td>
                        <td className={`py-1.5 font-mono ${s.colloidal_stability_margin_c !== null && s.colloidal_stability_margin_c < -3 ? 'text-rose-600 dark:text-rose-400 font-bold' : 'text-amber-700 dark:text-amber-400'}`}>
                          {s.t_agg_c !== null ? `${s.t_agg_c.toFixed(1)}°` : '—'}
                        </td>
                        <td className="py-1.5"><QcPill status={s.qc_status} size="xs" /></td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <div className="mt-2.5 text-[11px] font-mono text-slate-500 dark:text-slate-400 space-y-0.5">
                <div>
                  {focusSample.sample_id} 95% CI: T_m1 [{focusSample.tm_ci95_c[0]?.toFixed(2) ?? '—'}, {focusSample.tm_ci95_c[1]?.toFixed(2) ?? '—'}] °C · R²={focusSample.goodness_of_fit.r_squared.toFixed(4)}
                </div>
                {focusSample.tm2_c !== null && (
                  <div>
                    T_m2 95% CI: [{focusSample.tm2_ci95_c?.[0]?.toFixed(2) ?? '—'}, {focusSample.tm2_ci95_c?.[1]?.toFixed(2) ?? '—'}] °C
                    {focusSample.colloidal_stability_margin_c !== null && (
                      <> · T_agg − T_m1 = {focusSample.colloidal_stability_margin_c >= 0 ? '+' : ''}{focusSample.colloidal_stability_margin_c.toFixed(1)} °C</>
                    )}
                  </div>
                )}
              </div>
            </div>

            <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-2xl p-4 shadow-xs">
              <h3 className="text-xs font-bold uppercase tracking-wider text-slate-700 dark:text-slate-300 mb-2">
                {lang === 'zh' ? '当前变体热力学质控' : 'Active Variant QC'}
              </h3>
              <QcAlarmList alarms={focusSample.qc_alarms} />
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
