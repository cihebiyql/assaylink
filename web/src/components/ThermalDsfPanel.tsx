import { type ChangeEvent, useMemo, useRef, useState } from 'react';
import { Download, Flame, Upload } from 'lucide-react';
import { assaylinkApi, downloadTextFile, ThermalBatchResult } from '../api/client';
import { QcAlarmList, QcPill, SERIES_PALETTE } from './QcBadge';

interface Props {
  lang: 'zh' | 'en';
  thermalData: ThermalBatchResult | null;
  onThermalLoaded: (res: ThermalBatchResult) => void;
  onError: (msg: string | null) => void;
}

export function ThermalDsfPanel({ lang, thermalData, onThermalLoaded, onError }: Props) {
  const [busy, setBusy] = useState(false);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const fileRef = useRef<HTMLInputElement>(null);

  const focusSample = useMemo(() => {
    if (!thermalData?.samples.length) return null;
    return thermalData.samples.find((s) => s.sample_id === selectedId) ?? thermalData.samples[0];
  }, [thermalData, selectedId]);

  const loadDemo = async () => {
    setBusy(true);
    onError(null);
    try {
      const txt = await assaylinkApi.getSample('sample_nanodsf_variants.csv');
      const res = await assaylinkApi.fitThermal({ text: txt, filename: 'sample_nanodsf_variants.csv', is_demo: true });
      onThermalLoaded(res);
      setSelectedId(res.samples[0]?.sample_id ?? null);
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  const handleUpload = async (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setBusy(true);
    onError(null);
    try {
      const res = (await assaylinkApi.uploadFile('thermal', file)) as ThermalBatchResult;
      onThermalLoaded(res);
      setSelectedId(res.samples[0]?.sample_id ?? null);
    } catch (err) {
      onError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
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

    const allT = thermalData.samples.flatMap((s) => s.trace.temperature_c);
    const allR = thermalData.samples.flatMap((s) => s.trace.ratio);
    const allD = thermalData.samples.flatMap((s) => s.trace.first_derivative);
    const tmin = Math.min(...allT);
    const tmax = Math.max(...allT);
    const rpad = Math.max(0.02, (Math.max(...allR) - Math.min(...allR)) * 0.1);
    const dpad = Math.max(1e-4, (Math.max(...allD) - Math.min(...allD)) * 0.12);
    const rmin = Math.min(...allR) - rpad;
    const rmax = Math.max(...allR) + rpad;
    const dmin = Math.min(...allD) - dpad;
    const dmax = Math.max(...allD) + dpad;

    const sx = (v: number) => ml + ((v - tmin) / Math.max(tmax - tmin, 1e-6)) * pw;
    const sy = (v: number) => mt + topH - ((v - rmin) / Math.max(rmax - rmin, 1e-6)) * topH;
    const sd = (v: number) => botTop + botH - ((v - dmin) / Math.max(dmax - dmin, 1e-6)) * botH;

    const series = thermalData.samples.map((s, idx) => {
      const ts = s.trace.temperature_c;
      return {
        sample_id: s.sample_id,
        tm_c: s.tm_c,
        t_onset_c: s.t_onset_c,
        color: SERIES_PALETTE[idx % SERIES_PALETTE.length],
        rawPts: ts.map((t, i) => `${sx(t).toFixed(1)},${sy(s.trace.ratio[i]).toFixed(1)}`).join(' '),
        fitPts: ts.map((t, i) => `${sx(t).toFixed(1)},${sy(s.trace.fitted[i]).toFixed(1)}`).join(' '),
        derPts: ts.map((t, i) => `${sx(t).toFixed(1)},${sd(s.trace.first_derivative[i]).toFixed(1)}`).join(' '),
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
          <button
            data-testid="dsf-load-demo"
            disabled={busy}
            onClick={loadDemo}
            className="px-3 py-1.5 rounded-xl text-xs font-semibold bg-teal-600 hover:bg-teal-700 text-white transition cursor-pointer"
          >
            {lang === 'zh' ? '载入 4 变体 nanoDSF 样例' : 'Load 4-Variant nanoDSF Demo'}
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
              <div className="text-xs font-bold text-slate-900 dark:text-slate-100">
                {focusSample.sample_id}: T_m = {focusSample.tm_c.toFixed(2)} °C · T_onset = {focusSample.t_onset_c.toFixed(2)} °C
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
                        <line x1={chart.sx(s.tm_c)} y1={chart.mt} x2={chart.sx(s.tm_c)} y2={chart.botTop + chart.botH} stroke={s.color} strokeDasharray="5,3" strokeWidth="1.4" />
                        <text x={chart.sx(s.tm_c) + 5} y={chart.mt + 14} fill={s.color} className="text-[10px] font-bold">
                          T_m {s.tm_c.toFixed(1)}°C
                        </text>
                        <line x1={chart.sx(s.t_onset_c)} y1={chart.mt} x2={chart.sx(s.t_onset_c)} y2={chart.mt + chart.topH} stroke="#64748B" strokeDasharray="3,3" strokeWidth="1" />
                        <text x={chart.sx(s.t_onset_c) + 4} y={chart.mt + chart.topH - 7} className="fill-slate-500 text-[9.5px] font-mono">
                          T_onset {s.t_onset_c.toFixed(1)}°C
                        </text>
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
                      <th className="py-1.5">T_m (°C)</th>
                      <th className="py-1.5">ΔT_m</th>
                      <th className="py-1.5">T_onset</th>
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
                        <td className="py-1.5 font-mono">{s.tm_c.toFixed(2)}</td>
                        <td className={`py-1.5 font-mono font-semibold ${s.delta_tm_c > 0.5 ? 'text-emerald-600 dark:text-emerald-400' : s.delta_tm_c < -0.5 ? 'text-rose-600 dark:text-rose-400' : 'text-slate-500'}`}>
                          {s.delta_tm_c >= 0 ? `+${s.delta_tm_c.toFixed(1)}` : s.delta_tm_c.toFixed(1)}
                        </td>
                        <td className="py-1.5 font-mono text-slate-600 dark:text-slate-400">{s.t_onset_c.toFixed(1)}</td>
                        <td className="py-1.5"><QcPill status={s.qc_status} size="xs" /></td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <div className="mt-2.5 text-[11px] font-mono text-slate-500 dark:text-slate-400">
                {focusSample.sample_id} 95% CI: T_m [{focusSample.tm_ci95_c[0]?.toFixed(2) ?? '—'}, {focusSample.tm_ci95_c[1]?.toFixed(2) ?? '—'}] °C · R²={focusSample.goodness_of_fit.r_squared.toFixed(4)}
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
