import { AlertTriangle, CheckCircle2, XCircle } from 'lucide-react';
import { QcAlarm } from '../api/client';

export const SERIES_PALETTE = [
  '#0F766E',
  '#2563EB',
  '#D97706',
  '#7C3AED',
  '#DC2626',
  '#0891B2',
  '#4F46E5',
  '#65A30D',
];

export function arrayExtent(
  arr: readonly number[],
  initMin = Infinity,
  initMax = -Infinity,
): [number, number] {
  let lo = initMin;
  let hi = initMax;
  for (let i = 0; i < arr.length; i++) {
    const v = arr[i];
    if (!Number.isFinite(v)) continue;
    if (v < lo) lo = v;
    if (v > hi) hi = v;
  }
  if (!Number.isFinite(lo) || !Number.isFinite(hi)) return [0, 1];
  return [lo, hi];
}

export function fmtSci(v: number | null | undefined, sig = 3): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return '—';
  if (v === 0) return '0';
  if (Math.abs(v) >= 1e4 || Math.abs(v) < 1e-2) return v.toExponential(Math.max(1, sig - 1));
  return Number(v.toPrecision(sig)).toString();
}

export function QcPill({ status, size = 'sm' }: { status: string; size?: 'xs' | 'sm' }) {
  const base =
    size === 'xs'
      ? 'inline-flex items-center gap-1 px-1.5 py-0.5 rounded-full text-[10px] font-bold tracking-wide border'
      : 'inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-xs font-bold tracking-wide border';
  if (status === 'PASS') {
    return (
      <span className={`${base} bg-emerald-50 text-emerald-700 border-emerald-200 dark:bg-emerald-950/60 dark:text-emerald-300 dark:border-emerald-800`}>
        <CheckCircle2 className={size === 'xs' ? 'w-3 h-3' : 'w-3.5 h-3.5'} />
        PASS
      </span>
    );
  }
  if (status === 'WARN') {
    return (
      <span className={`${base} bg-amber-50 text-amber-800 border-amber-200 dark:bg-amber-950/60 dark:text-amber-300 dark:border-amber-800`}>
        <AlertTriangle className={size === 'xs' ? 'w-3 h-3' : 'w-3.5 h-3.5'} />
        WARN
      </span>
    );
  }
  if (status === 'FAIL') {
    return (
      <span className={`${base} bg-rose-50 text-rose-700 border-rose-200 dark:bg-rose-950/60 dark:text-rose-300 dark:border-rose-800`}>
        <XCircle className={size === 'xs' ? 'w-3 h-3' : 'w-3.5 h-3.5'} />
        FAIL
      </span>
    );
  }
  return (
    <span className={`${base} bg-slate-100 text-slate-600 border-slate-200 dark:bg-slate-800 dark:text-slate-400 dark:border-slate-700`}>
      {status}
    </span>
  );
}

export function QcAlarmList({ alarms }: { alarms: QcAlarm[] }) {
  return (
    <div className="space-y-2">
      {alarms.map((a) => {
        const tone =
          a.severity === 'FAIL'
            ? 'border-rose-200 bg-rose-50/70 dark:border-rose-900/70 dark:bg-rose-950/30'
            : a.severity === 'WARN'
              ? 'border-amber-200 bg-amber-50/70 dark:border-amber-900/70 dark:bg-amber-950/30'
              : 'border-emerald-200/80 bg-emerald-50/40 dark:border-emerald-900/50 dark:bg-emerald-950/20';
        return (
          <div key={a.code} className={`rounded-xl border px-3 py-2.5 text-xs ${tone}`}>
            <div className="flex flex-wrap items-center justify-between gap-2 mb-1">
              <div className="flex items-center gap-2">
                <QcPill status={a.severity} size="xs" />
                <span className="font-mono font-semibold text-slate-900 dark:text-slate-100">{a.code}</span>
              </div>
              <span className="font-mono text-[11px] text-slate-600 dark:text-slate-400 tabular-nums">
                {a.metric} <span className="opacity-60">| target: {a.threshold}</span>
              </span>
            </div>
            <p className="text-slate-700 dark:text-slate-300 leading-relaxed">{a.message}</p>
          </div>
        );
      })}
    </div>
  );
}
