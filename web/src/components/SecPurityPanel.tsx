import { type ChangeEvent, useMemo, useRef, useState } from 'react';
import { BarChart3, Download, Upload } from 'lucide-react';
import { assaylinkApi, downloadTextFile, SecBatchResult } from '../api/client';
import { QcAlarmList, QcPill } from './QcBadge';

interface Props {
  lang: 'zh' | 'en';
  secData: SecBatchResult | null;
  onSecLoaded: (res: SecBatchResult) => void;
  onError: (msg: string | null) => void;
}

const SPECIES_COLOR: Record<string, string> = {
  HMW: '#D97706',
  Monomer: '#0F766E',
  LMW: '#64748B',
};

export function SecPurityPanel({ lang, secData, onSecLoaded, onError }: Props) {
  const [busy, setBusy] = useState(false);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [showBaseline, setShowBaseline] = useState(true);
  const fileRef = useRef<HTMLInputElement>(null);

  const focusSample = useMemo(() => {
    if (!secData?.samples.length) return null;
    return secData.samples.find((s) => s.sample_id === selectedId) ?? secData.samples[0];
  }, [secData, selectedId]);

  const loadDemo = async () => {
    setBusy(true);
    onError(null);
    try {
      const txt = await assaylinkApi.getSample('sample_sec_monomer_batch.csv');
      const res = await assaylinkApi.fitSec({ text: txt, filename: 'sample_sec_monomer_batch.csv', void_volume_x: 8.3, is_demo: true });
      onSecLoaded(res);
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
      const res = (await assaylinkApi.uploadFile('sec', file)) as SecBatchResult;
      onSecLoaded(res);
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
      const { svg } = await assaylinkApi.exportSvg({ modality: 'sec', sample_id: focusSample.sample_id });
      downloadTextFile(`${focusSample.sample_id}_sec.svg`, svg, 'image/svg+xml;charset=utf-8');
    } catch (err) {
      onError(err instanceof Error ? err.message : String(err));
    }
  };

  const chart = useMemo(() => {
    if (!focusSample) return null;
    const W = 720;
    const H = 330;
    const ml = 58;
    const mr = 20;
    const mt = 18;
    const mb = 34;
    const pw = W - ml - mr;
    const ph = H - mt - mb;
    const xs = focusSample.trace.x;
    const yCorr = focusSample.trace.corrected_signal;
    const yRaw = focusSample.trace.raw_signal;
    const yBase = focusSample.trace.baseline;

    const xmin = Math.min(...xs);
    const xmax = Math.max(...xs);
    const ymax = Math.max(...yCorr, ...(showBaseline ? yRaw : [0])) * 1.12 || 10;
    const ymin = Math.min(0, ...yCorr);

    const sx = (v: number) => ml + ((v - xmin) / Math.max(xmax - xmin, 1e-6)) * pw;
    const sy = (v: number) => mt + ph - ((v - ymin) / Math.max(ymax - ymin, 1e-6)) * ph;

    const tracePts = xs.map((x, i) => `${sx(x).toFixed(1)},${sy(yCorr[i]).toFixed(1)}`).join(' ');
    const basePts = xs.map((x, i) => `${sx(x).toFixed(1)},${sy(yBase[i]).toFixed(1)}`).join(' ');
    const rawPts = xs.map((x, i) => `${sx(x).toFixed(1)},${sy(yRaw[i]).toFixed(1)}`).join(' ');

    const polygons = focusSample.peaks.map((pk) => {
      const pts: string[] = [`${sx(xs[pk.start_idx]).toFixed(1)},${sy(0).toFixed(1)}`];
      for (let i = pk.start_idx; i <= pk.end_idx; i++) {
        pts.push(`${sx(xs[i]).toFixed(1)},${sy(yCorr[i]).toFixed(1)}`);
      }
      pts.push(`${sx(xs[pk.end_idx]).toFixed(1)},${sy(0).toFixed(1)}`);
      return { pk, points: pts.join(' '), color: SPECIES_COLOR[pk.species] || '#2563EB' };
    });

    return { W, H, ml, mt, pw, ph, xmin, xmax, ymin, ymax, sx, sy, tracePts, basePts, rawPts, polygons };
  }, [focusSample, showBaseline]);

  return (
    <div className="space-y-4">
      <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-2xl p-4 flex flex-wrap items-center justify-between gap-3 shadow-xs">
        <div>
          <h2 className="text-sm font-bold text-slate-900 dark:text-slate-100 flex items-center gap-2">
            <BarChart3 className="w-4 h-4 text-teal-600 dark:text-teal-400" />
            {lang === 'zh' ? 'SEC-HPLC / FPLC 聚集体与单体纯度自动积分' : 'SEC-HPLC / FPLC Aggregate & Monomer Purity Integration'}
          </h2>
          <p className="text-xs text-slate-500 dark:text-slate-400 mt-0.5">
            {lang === 'zh'
              ? 'AsLS 自动基线校正 + 峰谷垂直切分积分，精准计算 HMW / Monomer / LMW 面积百分比与 USP 拖尾因子'
              : 'AsLS baseline correction + perpendicular-drop peak integration for HMW / Monomer / LMW % & USP tailing'}
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <label className="text-xs text-slate-600 dark:text-slate-300 flex items-center gap-1.5 cursor-pointer select-none">
            <input type="checkbox" checked={showBaseline} onChange={(e) => setShowBaseline(e.target.checked)} className="accent-teal-600" />
            {lang === 'zh' ? '显示原始基线' : 'Show Raw & AsLS'}
          </label>
          <button
            data-testid="sec-load-demo"
            disabled={busy}
            onClick={loadDemo}
            className="px-3 py-1.5 rounded-xl text-xs font-semibold bg-teal-600 hover:bg-teal-700 text-white transition cursor-pointer"
          >
            {lang === 'zh' ? '载入 Superdex 200 SEC 样例' : 'Load Superdex 200 SEC Demo'}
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
            onClick={handleExportSvg}
            className="px-3 py-1.5 rounded-xl text-xs font-semibold bg-slate-900 hover:bg-slate-800 text-white dark:bg-slate-100 dark:text-slate-900 flex items-center gap-1.5 cursor-pointer disabled:opacity-40"
          >
            <Download className="w-3.5 h-3.5" />
            {lang === 'zh' ? '导出矢量 SVG' : 'Export SVG'}
          </button>
        </div>
      </div>

      {secData && focusSample && chart && (
        <>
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
                <QcPill status={s.qc_status} size="xs" />
              </button>
            ))}
          </div>

          <div className="grid grid-cols-1 xl:grid-cols-12 gap-4">
            <div className="xl:col-span-8 bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-2xl p-4 shadow-xs">
              {/* Purity stacked bar */}
              <div className="mb-3">
                <div className="flex justify-between text-xs font-mono tabular-nums mb-1">
                  <span className="text-amber-600 dark:text-amber-400 font-semibold">HMW {focusSample.summary.hmw_pct.toFixed(2)}%</span>
                  <span className="text-teal-700 dark:text-teal-400 font-bold">Monomer {focusSample.summary.monomer_pct.toFixed(2)}%</span>
                  <span className="text-slate-500 font-semibold">LMW {focusSample.summary.lmw_pct.toFixed(2)}%</span>
                </div>
                <div className="w-full h-2.5 rounded-full bg-slate-100 dark:bg-slate-800 overflow-hidden flex">
                  <div style={{ width: `${focusSample.summary.hmw_pct}%` }} className="bg-amber-500 h-full" />
                  <div style={{ width: `${focusSample.summary.monomer_pct}%` }} className="bg-teal-600 h-full" />
                  <div style={{ width: `${focusSample.summary.lmw_pct}%` }} className="bg-slate-400 h-full" />
                </div>
              </div>

              <svg viewBox={`0 0 ${chart.W} ${chart.H}`} className="w-full h-auto select-none">
                <rect x={chart.ml} y={chart.mt} width={chart.pw} height={chart.ph} className="fill-slate-50 dark:fill-slate-950/70 stroke-slate-200 dark:stroke-slate-800" rx="4" />
                {[0, 0.25, 0.5, 0.75, 1].map((f) => {
                  const xv = chart.xmin + f * (chart.xmax - chart.xmin);
                  const yv = chart.ymin + f * (chart.ymax - chart.ymin);
                  const px = chart.sx(xv);
                  const py = chart.sy(yv);
                  return (
                    <g key={f}>
                      <line x1={px} y1={chart.mt} x2={px} y2={chart.mt + chart.ph} className="stroke-slate-200 dark:stroke-slate-800" />
                      <line x1={chart.ml} y1={py} x2={chart.ml + chart.pw} y2={py} className="stroke-slate-200 dark:stroke-slate-800" />
                      <text x={px} y={chart.mt + chart.ph + 16} textAnchor="middle" className="fill-slate-500 text-[10px] font-mono">
                        {xv.toFixed(1)} {focusSample.x_unit}
                      </text>
                      <text x={chart.ml - 7} y={py + 3} textAnchor="end" className="fill-slate-500 text-[10px] font-mono">
                        {yv.toFixed(0)}
                      </text>
                    </g>
                  );
                })}

                {chart.polygons.map(({ pk, points, color }) => (
                  <g key={`${pk.species}-${pk.retention_x}`}>
                    <polygon points={points} fill={color} fillOpacity="0.28" />
                    {pk.area_pct >= 0.8 && (
                      <text x={chart.sx(pk.retention_x)} y={Math.max(chart.mt + 14, chart.sy(pk.height) - 7)} textAnchor="middle" fill={color} className="text-[10px] font-bold">
                        {pk.species} ({pk.area_pct.toFixed(1)}%)
                      </text>
                    )}
                  </g>
                ))}

                {showBaseline && (
                  <>
                    <polyline fill="none" stroke="#94A3B8" strokeWidth="1" strokeDasharray="3,3" points={chart.rawPts} />
                    <polyline fill="none" stroke="#F59E0B" strokeWidth="1.2" strokeDasharray="4,3" points={chart.basePts} />
                  </>
                )}
                <polyline fill="none" className="stroke-slate-900 dark:stroke-slate-100" strokeWidth="1.9" points={chart.tracePts} />
              </svg>
            </div>

            <div className="xl:col-span-4 space-y-4">
              <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-2xl p-4 shadow-xs">
                <h3 className="text-xs font-bold uppercase tracking-wider text-slate-700 dark:text-slate-300 mb-2">
                  {lang === 'zh' ? '色谱峰积分明细' : 'Integrated Peak Table'}
                </h3>
                <table className="w-full text-xs font-mono tabular-nums">
                  <thead>
                    <tr className="text-left text-[11px] text-slate-500 border-b border-slate-200 dark:border-slate-800">
                      <th className="py-1">Species</th>
                      <th className="py-1">V_R</th>
                      <th className="py-1">Area %</th>
                      <th className="py-1">T_f</th>
                    </tr>
                  </thead>
                  <tbody>
                    {focusSample.peaks.map((pk) => (
                      <tr key={`${pk.species}-${pk.retention_x}`} className="border-b border-slate-100 dark:border-slate-800/60">
                        <td className="py-1 font-bold" style={{ color: SPECIES_COLOR[pk.species] }}>{pk.species}</td>
                        <td className="py-1">{pk.retention_x.toFixed(2)} {focusSample.x_unit}</td>
                        <td className="py-1">{pk.area_pct.toFixed(2)}%</td>
                        <td className="py-1">{pk.usp_tailing_factor.toFixed(2)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-2xl p-4 shadow-xs">
                <h3 className="text-xs font-bold uppercase tracking-wider text-slate-700 dark:text-slate-300 mb-2">
                  {lang === 'zh' ? 'SEC 纯度质控' : 'SEC Purity QC'}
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
