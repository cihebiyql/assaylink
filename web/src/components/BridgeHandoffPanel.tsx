import { type ChangeEvent, Fragment, useEffect, useMemo, useRef, useState } from 'react';
import { Download, FileCheck2, FileJson, FileSpreadsheet, FileText, GitMerge, PlayCircle, Upload } from 'lucide-react';
import { assaylinkApi, BridgePackageResult, downloadTextFile } from '../api/client';
import { arrayExtent, fmtSci, QcPill } from './QcBadge';

interface Props {
  lang: 'zh' | 'en';
  bridgePkg: BridgePackageResult | null;
  calMetric: 'auto' | 'kd' | 'xc50' | 'tm';
  onRunFullDemo: () => Promise<void>;
  onRefreshBridge: (metric: 'auto' | 'kd' | 'xc50' | 'tm') => Promise<void>;
  onPlateMapUploaded: (res: { demo_cleared?: boolean }) => void;
  onError: (msg: string | null) => void;
}

const ROWS_96 = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H'];
const COLS_96 = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
const ROWS_384 = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 'N', 'O', 'P'];
const COLS_384 = Array.from({ length: 24 }, (_, i) => i + 1);

export function BridgeHandoffPanel({
  lang,
  bridgePkg,
  calMetric,
  onRunFullDemo,
  onRefreshBridge,
  onPlateMapUploaded,
  onError,
}: Props) {
  const [busy, setBusy] = useState(false);
  const [selectedWell, setSelectedWell] = useState<string | null>(null);
  const [activePlate, setActivePlate] = useState<string | null>(null);
  const fileRef = useRef<HTMLInputElement>(null);

  const plates = useMemo(() => {
    const seen = new Set<string>();
    const list: string[] = [];
    const fallbackPlate = bridgePkg?.overlay.plate_name || 'Plate_1';
    for (const c of bridgePkg?.overlay.constructs ?? []) {
      const pname = c.plate || fallbackPlate;
      if (!seen.has(pname)) {
        seen.add(pname);
        list.push(pname);
      }
    }
    return list;
  }, [bridgePkg]);

  const effectivePlate = activePlate && plates.includes(activePlate) ? activePlate : plates[0] ?? null;

  useEffect(() => {
    setSelectedWell(null);
  }, [effectivePlate, bridgePkg?.overlay.plate_name]);

  const wellIndex = useMemo(() => {
    const map = new Map<string, BridgePackageResult['overlay']['constructs'][number]>();
    const fallbackPlate = bridgePkg?.overlay.plate_name || 'Plate_1';
    for (const c of bridgePkg?.overlay.constructs ?? []) {
      const pname = c.plate || fallbackPlate;
      if (effectivePlate && pname !== effectivePlate) continue;
      if (c.well) map.set(c.well.toUpperCase(), c);
    }
    return map;
  }, [bridgePkg, effectivePlate]);

  const activeConstruct = selectedWell ? wellIndex.get(selectedWell) ?? null : null;

  const handleFullDemo = async () => {
    setBusy(true);
    try {
      await onRunFullDemo();
    } finally {
      setBusy(false);
    }
  };

  const handleMetricChange = async (m: 'auto' | 'kd' | 'xc50' | 'tm') => {
    setBusy(true);
    try {
      await onRefreshBridge(m);
    } finally {
      setBusy(false);
    }
  };

  const handleUploadPlateMap = async (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setBusy(true);
    onError(null);
    try {
      const res = (await assaylinkApi.uploadFile('plate_map', file)) as { demo_cleared?: boolean };
      onPlateMapUploaded(res);
      await onRefreshBridge(calMetric);
    } catch (err) {
      onError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
      e.target.value = '';
    }
  };

  const handleExportDossier = async (kind: 'html' | 'json') => {
    setBusy(true);
    onError(null);
    try {
      const dos = await assaylinkApi.buildDossier({
        sample_id: activeConstruct?.construct_id,
      });
      if (kind === 'html') {
        downloadTextFile(`${dos.filename_stem}_biophysical_dossier.html`, dos.html, 'text/html;charset=utf-8');
      } else {
        downloadTextFile(
          `${dos.filename_stem}_dossier_audit.json`,
          JSON.stringify(dos.audit_json, null, 2),
          'application/json;charset=utf-8',
        );
      }
    } catch (err) {
      onError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };

  const calChart = useMemo(() => {
    const cal = bridgePkg?.overlay.calibration;
    if (!cal || !cal.pairs.length) return null;
    const W = 540;
    const H = 310;
    const ml = 54;
    const mr = 24;
    const mt = 18;
    const mb = 38;
    const pw = W - ml - mr;
    const ph = H - mt - mb;
    const xs = cal.pairs.map((p) => p.predicted);
    const ys = cal.pairs.map((p) => p.measured);
    const [xLo, xHi] = arrayExtent(xs);
    const [lo, hi] = arrayExtent(ys, xLo, xHi);
    const pad = Math.max(0.3, (hi - lo) * 0.16);
    const minV = lo - pad;
    const maxV = hi + pad;
    const sx = (v: number) => ml + ((v - minV) / Math.max(maxV - minV, 1e-6)) * pw;
    const sy = (v: number) => mt + ph - ((v - minV) / Math.max(maxV - minV, 1e-6)) * ph;
    return { W, H, ml, mt, pw, ph, minV, maxV, sx, sy, cal };
  }, [bridgePkg]);

  return (
    <div className="space-y-4">
      <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-2xl p-4 flex flex-wrap items-center justify-between gap-3 shadow-xs">
        <div>
          <h2 className="text-sm font-bold text-slate-900 dark:text-slate-100 flex items-center gap-2">
            <GitMerge className="w-4 h-4 text-teal-600 dark:text-teal-400" />
            {lang === 'zh' ? '干湿闭环桥接 (SeqClone 96 孔板 → AssayLink 实测 → FigMOL 3D 回写)' : 'Dry-Wet Bridge (SeqClone Plate → AssayLink → FigMOL 3D Overlay)'}
          </h2>
          <p className="text-xs text-slate-500 dark:text-slate-400 mt-0.5">
            {lang === 'zh'
              ? '自动关联 SeqClone 孔板变体与四套湿实验拟合结果，导出 FigMOL wetlab_overlay.json、校准散点 SVG、防注入 CSV 与 methods.txt'
              : 'Join SeqClone plate coordinates with wet-lab fits and export FigMOL wetlab_overlay.json, calibration SVG, safe CSV & methods.txt'}
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            data-testid="bridge-run-full-demo"
            disabled={busy}
            onClick={handleFullDemo}
            className="px-3 py-1.5 rounded-xl text-xs font-semibold bg-teal-600 hover:bg-teal-700 text-white flex items-center gap-1.5 cursor-pointer disabled:opacity-50"
          >
            <PlayCircle className="w-3.5 h-3.5" />
            {lang === 'zh' ? '一键跑通全套干湿演示闭环' : 'Run Full 4-Assay Demo Pipeline'}
          </button>
          <input ref={fileRef} type="file" accept=".json" onChange={handleUploadPlateMap} className="hidden" />
          <button
            disabled={busy}
            onClick={() => fileRef.current?.click()}
            className="px-3 py-1.5 rounded-xl text-xs font-semibold bg-slate-100 hover:bg-slate-200 text-slate-700 dark:bg-slate-800 dark:text-slate-200 flex items-center gap-1.5 cursor-pointer"
          >
            <Upload className="w-3.5 h-3.5" />
            {lang === 'zh' ? '导入 SeqClone 孔板 JSON' : 'Import SeqClone Plate JSON'}
          </button>
        </div>
      </div>

      {bridgePkg && (
        <>
          {/* Export Action Bar */}
          <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-2xl p-3.5 flex flex-wrap items-center justify-between gap-3 shadow-xs">
            <div className="flex flex-wrap items-center gap-3 text-xs">
              <span className="font-bold text-slate-900 dark:text-slate-100">{bridgePkg.overlay.plate_name}</span>
              <span className="px-2 py-0.5 rounded-full bg-emerald-50 text-emerald-700 dark:bg-emerald-950/60 dark:text-emerald-300 font-semibold">
                PASS {bridgePkg.overlay.qc_counts.PASS}
              </span>
              <span className="px-2 py-0.5 rounded-full bg-amber-50 text-amber-800 dark:bg-amber-950/60 dark:text-amber-300 font-semibold">
                WARN {bridgePkg.overlay.qc_counts.WARN}
              </span>
              <span className="px-2 py-0.5 rounded-full bg-rose-50 text-rose-700 dark:bg-rose-950/60 dark:text-rose-300 font-semibold">
                FAIL {bridgePkg.overlay.qc_counts.FAIL}
              </span>
            </div>

            <div className="flex flex-wrap items-center gap-2">
              <button
                onClick={() =>
                  downloadTextFile(
                    `${bridgePkg.overlay.plate_name}_wetlab_overlay.json`,
                    JSON.stringify(bridgePkg.overlay, null, 2),
                    'application/json;charset=utf-8',
                  )
                }
                className="px-3 py-1.5 rounded-xl text-xs font-semibold bg-slate-900 hover:bg-slate-800 text-white dark:bg-teal-500 dark:hover:bg-teal-400 dark:text-slate-950 flex items-center gap-1.5 cursor-pointer"
              >
                <FileJson className="w-3.5 h-3.5" />
                FigMOL wetlab_overlay.json
              </button>
              {bridgePkg.triage_sidecar && (
                <button
                  onClick={() =>
                    downloadTextFile(
                      'assay_link.json',
                      JSON.stringify(bridgePkg.triage_sidecar, null, 2),
                      'application/json;charset=utf-8',
                    )
                  }
                  className="px-2.5 py-1.5 rounded-xl text-xs font-semibold bg-teal-50 hover:bg-teal-100 text-teal-800 border border-teal-200 dark:bg-teal-950/60 dark:text-teal-300 dark:border-teal-800 flex items-center gap-1.5 cursor-pointer"
                >
                  <FileJson className="w-3.5 h-3.5" />
                  assay_link.json
                </button>
              )}
              <button
                onClick={() =>
                  downloadTextFile(`${bridgePkg.overlay.plate_name}_calibration.svg`, bridgePkg.calibration_svg, 'image/svg+xml;charset=utf-8')
                }
                className="px-2.5 py-1.5 rounded-xl text-xs font-semibold bg-slate-100 hover:bg-slate-200 text-slate-800 dark:bg-slate-800 dark:text-slate-200 flex items-center gap-1.5 cursor-pointer"
              >
                <Download className="w-3.5 h-3.5" />
                Calibration SVG
              </button>
              <button
                onClick={() =>
                  downloadTextFile(`${bridgePkg.overlay.plate_name}_summary.csv`, bridgePkg.summary_csv, 'text/csv;charset=utf-8')
                }
                className="px-2.5 py-1.5 rounded-xl text-xs font-semibold bg-slate-100 hover:bg-slate-200 text-slate-800 dark:bg-slate-800 dark:text-slate-200 flex items-center gap-1.5 cursor-pointer"
              >
                <FileSpreadsheet className="w-3.5 h-3.5" />
                Safe CSV
              </button>
              <button
                data-testid="export-dossier-html"
                disabled={busy}
                onClick={() => void handleExportDossier('html')}
                className="px-2.5 py-1.5 rounded-xl text-xs font-semibold bg-indigo-600 hover:bg-indigo-700 text-white flex items-center gap-1.5 cursor-pointer disabled:opacity-50"
              >
                <FileCheck2 className="w-3.5 h-3.5" />
                {lang === 'zh' ? '全套质检报告 (.html)' : 'Biophysical Dossier'}
              </button>
              <button
                data-testid="export-dossier-json"
                disabled={busy}
                onClick={() => void handleExportDossier('json')}
                className="px-2.5 py-1.5 rounded-xl text-xs font-semibold bg-slate-100 hover:bg-slate-200 text-slate-800 dark:bg-slate-800 dark:text-slate-200 flex items-center gap-1.5 cursor-pointer disabled:opacity-50"
              >
                <FileJson className="w-3.5 h-3.5" />
                Audit JSON
              </button>
              <button
                onClick={() =>
                  downloadTextFile(`${bridgePkg.overlay.plate_name}_methods.txt`, bridgePkg.methods_txt, 'text/plain;charset=utf-8')
                }
                className="px-2.5 py-1.5 rounded-xl text-xs font-semibold bg-slate-100 hover:bg-slate-200 text-slate-800 dark:bg-slate-800 dark:text-slate-200 flex items-center gap-1.5 cursor-pointer"
              >
                <FileText className="w-3.5 h-3.5" />
                methods.txt
              </button>
            </div>
          </div>

          {/* 96/384-Well Plate Map + Calibration Scatter */}
          <div className="grid grid-cols-1 xl:grid-cols-12 gap-4">
            <div className="xl:col-span-6 bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-2xl p-4 shadow-xs">
              <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
                <h3 className="text-xs font-bold uppercase tracking-wider text-slate-700 dark:text-slate-300">
                  {lang === 'zh'
                    ? `SeqClone ${bridgePkg.overlay.plate_format} 孔板湿实验质控映射`
                    : `SeqClone ${bridgePkg.overlay.plate_format}-Well Wet-Lab QC Map`}
                </h3>
                {plates.length > 1 && (
                  <div className="flex flex-wrap gap-1">
                    {plates.map((pname) => (
                      <button
                        key={pname}
                        onClick={() => setActivePlate(pname)}
                        className={`px-2 py-0.5 rounded-lg text-[10.5px] font-mono font-semibold cursor-pointer ${
                          effectivePlate === pname
                            ? 'bg-slate-900 text-white dark:bg-slate-100 dark:text-slate-900'
                            : 'bg-slate-100 text-slate-600 dark:bg-slate-800 dark:text-slate-300'
                        }`}
                      >
                        {pname}
                      </button>
                    ))}
                  </div>
                )}
              </div>
              {(() => {
                const is384 = bridgePkg.overlay.plate_format === 384;
                const plateRows = is384 ? ROWS_384 : ROWS_96;
                const plateCols = is384 ? COLS_384 : COLS_96;
                return (
                  <div
                    className="grid gap-1 items-center text-center text-[10px] font-mono"
                    style={{ gridTemplateColumns: `repeat(${plateCols.length + 1}, minmax(0, 1fr))` }}
                  >
                    <div />
                    {plateCols.map((c) => (
                      <div key={c} className={`text-slate-400 font-semibold ${is384 ? 'text-[8px]' : ''}`}>{c}</div>
                    ))}
                    {plateRows.map((r) => (
                      <Fragment key={r}>
                        <div className={`text-slate-400 font-semibold ${is384 ? 'text-[8px]' : ''}`}>{r}</div>
                        {plateCols.map((c) => {
                          const wid = `${r}${c}`;
                          const item = wellIndex.get(wid);
                          const bg = !item
                            ? 'bg-slate-100 dark:bg-slate-800/50 border-slate-200 dark:border-slate-800 text-slate-300'
                            : item.overall_qc === 'PASS'
                              ? 'bg-emerald-500 text-white border-emerald-600'
                              : item.overall_qc === 'WARN'
                                ? 'bg-amber-400 text-slate-950 border-amber-500'
                                : item.overall_qc === 'FAIL'
                                  ? 'bg-rose-500 text-white border-rose-600'
                                  : 'bg-blue-500/70 text-white border-blue-600';
                          return (
                            <button
                              key={wid}
                              title={item ? `${wid}: ${item.construct_id} (${item.overall_qc})` : wid}
                              onClick={() => item && setSelectedWell(wid)}
                              className={`aspect-square rounded-full border ${is384 ? 'text-[6px]' : 'text-[9px]'} font-bold flex items-center justify-center transition ${bg} ${
                                item ? 'cursor-pointer hover:scale-110' : 'cursor-default'
                              } ${selectedWell === wid ? 'ring-2 ring-slate-900 dark:ring-white ring-offset-1' : ''}`}
                            >
                              {item && !is384 ? wid : ''}
                            </button>
                          );
                        })}
                      </Fragment>
                    ))}
                  </div>
                );
              })()}
              {activeConstruct && (
                <div className="mt-3 p-3 rounded-xl bg-slate-50 dark:bg-slate-800/60 border border-slate-200 dark:border-slate-700 text-xs flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <span className="font-bold text-slate-900 dark:text-slate-100">
                      {activeConstruct.plate ? `${activeConstruct.plate}:` : ''}
                      {activeConstruct.well} · {activeConstruct.construct_id}
                    </span>
                    <div className="text-[11px] font-mono text-slate-600 dark:text-slate-300 mt-0.5">
                      K_D=
                      {activeConstruct.kd_nm !== null
                        ? `${fmtSci(activeConstruct.kd_nm, 3)} nM`
                        : activeConstruct.kd_nm_upper_bound !== null
                          ? `≤${fmtSci(activeConstruct.kd_nm_upper_bound, 3)}* nM`
                          : '—'}{' '}
                      · T_m={activeConstruct.tm_c?.toFixed(1) ?? '—'} °C
                      {activeConstruct.tm2_c !== null && activeConstruct.tm2_c !== undefined ? ` / ${activeConstruct.tm2_c.toFixed(1)} °C` : ''}
                      {activeConstruct.t_agg_c !== null && activeConstruct.t_agg_c !== undefined ? ` (T_agg ${activeConstruct.t_agg_c.toFixed(1)}°C)` : ''}{' '}
                      · {activeConstruct.xc50_metric ?? 'IC50'}=
                      {activeConstruct.xc50_nm !== null
                        ? `${fmtSci(activeConstruct.xc50_nm, 3)} nM`
                        : activeConstruct.qc_alarms.some((a) => a.startsWith('4PL:CENSORED'))
                          ? 'Censored'
                          : activeConstruct.fdr_pass === false
                            ? 'NS'
                            : '—'}{' '}
                      · Monomer={activeConstruct.monomer_pct?.toFixed(1) ?? '—'}%
                    </div>
                  </div>
                  <QcPill status={activeConstruct.overall_qc} size="xs" />
                </div>
              )}
            </div>

            <div className="xl:col-span-6 bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-2xl p-4 shadow-xs">
              <div className="flex flex-wrap items-center justify-between gap-2 mb-2">
                <h3 className="text-xs font-bold uppercase tracking-wider text-slate-700 dark:text-slate-300">
                  {lang === 'zh' ? '预测 vs 实测干湿校准散点图' : 'Predicted vs Measured Calibration Scatter'}
                </h3>
                <div className="flex gap-1">
                  {(
                    [
                      ['xc50', 'pIC50 (4PL)'],
                      ['kd', 'pK_D (SPR)'],
                      ['tm', 'T_m (°C)'],
                    ] as const
                  ).map(([m, lbl]) => {
                    const active =
                      calMetric === m ||
                      (calMetric === 'auto' &&
                        ((m === 'xc50' && bridgePkg.overlay.calibration.metric.includes('xc50')) ||
                          (m === 'kd' && bridgePkg.overlay.calibration.metric.includes('kd')) ||
                          (m === 'tm' && bridgePkg.overlay.calibration.metric.includes('tm'))));
                    return (
                      <button
                        key={m}
                        disabled={busy}
                        onClick={() => void handleMetricChange(m)}
                        className={`px-2 py-0.5 rounded-lg text-[11px] font-semibold cursor-pointer disabled:opacity-45 ${
                          active ? 'bg-slate-900 text-white dark:bg-slate-100 dark:text-slate-900' : 'bg-slate-100 text-slate-600 dark:bg-slate-800 dark:text-slate-300'
                        }`}
                      >
                        {lbl}
                      </button>
                    );
                  })}
                </div>
              </div>

              {calChart ? (
                <>
                  <div className="text-[11px] font-mono text-slate-500 dark:text-slate-400 mb-2 tabular-nums">
                    Pearson r = {calChart.cal.pearson_r?.toFixed(3) ?? '—'} · Spearman ρ = {calChart.cal.spearman_rho?.toFixed(3) ?? '—'} · RMSE = {calChart.cal.rmse?.toFixed(3) ?? '—'} (n={calChart.cal.n_paired})
                  </div>
                  <svg viewBox={`0 0 ${calChart.W} ${calChart.H}`} className="w-full h-auto select-none">
                    <rect x={calChart.ml} y={calChart.mt} width={calChart.pw} height={calChart.ph} className="fill-slate-50 dark:fill-slate-950/70 stroke-slate-200 dark:stroke-slate-800" rx="4" />
                    {[0, 0.25, 0.5, 0.75, 1].map((f) => {
                      const v = calChart.minV + f * (calChart.maxV - calChart.minV);
                      const px = calChart.sx(v);
                      const py = calChart.sy(v);
                      return (
                        <g key={f}>
                          <line x1={px} y1={calChart.mt} x2={px} y2={calChart.mt + calChart.ph} className="stroke-slate-200 dark:stroke-slate-800" />
                          <line x1={calChart.ml} y1={py} x2={calChart.ml + calChart.pw} y2={py} className="stroke-slate-200 dark:stroke-slate-800" />
                          <text x={px} y={calChart.mt + calChart.ph + 15} textAnchor="middle" className="fill-slate-500 text-[10px] font-mono">{v.toFixed(1)}</text>
                          <text x={calChart.ml - 7} y={py + 3} textAnchor="end" className="fill-slate-500 text-[10px] font-mono">{v.toFixed(1)}</text>
                        </g>
                      );
                    })}
                    <line
                      x1={calChart.sx(calChart.minV)}
                      y1={calChart.sy(calChart.minV)}
                      x2={calChart.sx(calChart.maxV)}
                      y2={calChart.sy(calChart.maxV)}
                      stroke="#94A3B8"
                      strokeDasharray="5,4"
                      strokeWidth="1.2"
                    />
                    {calChart.cal.pairs.map((pt) => {
                      const cx = calChart.sx(pt.predicted);
                      const cy = calChart.sy(pt.measured);
                      const fill = pt.qc_status === 'FAIL' ? '#DC2626' : pt.qc_status === 'WARN' ? '#D97706' : '#059669';
                      const flipLeft = cx > calChart.ml + calChart.pw * 0.72;
                      return (
                        <g key={pt.construct_id}>
                          <circle cx={cx} cy={cy} r="5.5" fill={fill} stroke="#FFFFFF" strokeWidth="1.4" />
                          <text
                            x={flipLeft ? cx - 8 : cx + 8}
                            y={cy + 3}
                            textAnchor={flipLeft ? 'end' : 'start'}
                            className="fill-slate-700 dark:fill-slate-200 text-[10px] font-semibold"
                          >
                            {pt.construct_id.slice(0, 18)}
                          </text>
                        </g>
                      );
                    })}
                  </svg>
                </>
              ) : (
                <div className="h-56 flex items-center justify-center text-xs text-slate-400">
                  {lang === 'zh' ? '请先导入含预测值的孔板并拟合至少 2 个变体' : 'Load a plate map with predictions and fit at least 2 variants.'}
                </div>
              )}
            </div>
          </div>

          {/* Multi-Assay Construct Table */}
          <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-2xl p-4 shadow-xs overflow-x-auto">
            <h3 className="text-xs font-bold uppercase tracking-wider text-slate-700 dark:text-slate-300 mb-2">
              {lang === 'zh' ? '变体全维度湿实验聚合表 (FigMOL 3D 回写源)' : 'Construct Wet-Lab Summary Table (FigMOL 3D Overlay Source)'}
            </h3>
            <table className="w-full text-xs tabular-nums">
              <thead>
                <tr className="text-left text-[11px] text-slate-500 border-b border-slate-200 dark:border-slate-800">
                  <th className="py-1.5">Well</th>
                  <th className="py-1.5">Construct</th>
                  <th className="py-1.5">SPR K_D (nM)</th>
                  <th className="py-1.5">T_m (°C)</th>
                  <th className="py-1.5">4PL IC50 (nM)</th>
                  <th className="py-1.5">Monomer %</th>
                  <th className="py-1.5">QC</th>
                  <th className="py-1.5">Alarms</th>
                </tr>
              </thead>
              <tbody>
                {bridgePkg.overlay.constructs.map((c) => (
                  <tr key={`${c.plate ?? ''}-${c.construct_id}`} className="border-b border-slate-100 dark:border-slate-800/60">
                    <td className="py-1.5 font-mono text-slate-500">
                      {plates.length > 1 && c.plate ? `${c.plate}:` : ''}
                      {c.well ?? '—'}
                    </td>
                    <td className="py-1.5 font-semibold text-slate-900 dark:text-slate-100">{c.construct_id}</td>
                    <td className="py-1.5 font-mono">
                      {c.kd_nm !== null
                        ? fmtSci(c.kd_nm, 3)
                        : c.kd_nm_upper_bound !== null
                          ? `≤${fmtSci(c.kd_nm_upper_bound, 3)}*`
                          : '—'}
                    </td>
                    <td className="py-1.5 font-mono">{c.tm_c !== null ? c.tm_c.toFixed(1) : '—'}</td>
                    <td className="py-1.5 font-mono">
                      {c.xc50_nm !== null
                        ? fmtSci(c.xc50_nm, 3)
                        : c.qc_alarms.some((a) => a.startsWith('4PL:CENSORED'))
                          ? 'Censored'
                          : c.fdr_pass === false
                            ? 'NS'
                            : '—'}
                    </td>
                    <td className="py-1.5 font-mono">{c.monomer_pct !== null ? `${c.monomer_pct.toFixed(1)}%` : '—'}</td>
                    <td className="py-1.5"><QcPill status={c.overall_qc} size="xs" /></td>
                    <td className="py-1.5 text-[11px] font-mono text-slate-500">{c.qc_alarms.join(', ') || '—'}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}
    </div>
  );
}
