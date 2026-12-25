const TAB_SESSION_ID: string =
  typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function'
    ? crypto.randomUUID()
    : `tab_${Math.random().toString(36).slice(2, 12)}`;

function getToken(): string {
  const meta = document.querySelector('meta[name="assaylink-token"]');
  return meta?.getAttribute('content') ?? '';
}

function authHeaders(extra: Record<string, string> = {}): Record<string, string> {
  const tok = getToken();
  return {
    'X-AssayLink-Session': TAB_SESSION_ID,
    ...(tok ? { 'X-AssayLink-Token': tok } : {}),
    ...extra,
  };
}

async function apiJson<T>(url: string, init?: RequestInit): Promise<T> {
  const resp = await fetch(url, {
    ...init,
    headers: {
      'Content-Type': 'application/json',
      ...authHeaders(),
      ...(init?.headers as Record<string, string> | undefined),
    },
  });
  if (!resp.ok) {
    const body = await resp.text();
    let msg = body;
    try {
      msg = JSON.parse(body).detail || body;
    } catch {
      /* ignore */
    }
    throw new Error(msg || `HTTP ${resp.status}`);
  }
  return (await resp.json()) as T;
}

export function sanitizeFilename(raw: string, fallback = 'assaylink'): string {
  const cleaned = (raw || '').replace(/[^A-Za-z0-9._-]+/g, '_').replace(/^[._-]+|[._-]+$/g, '');
  return (cleaned || fallback).slice(0, 80);
}

export function downloadTextFile(filename: string, content: string, mime = 'text/plain;charset=utf-8'): void {
  const safeName = sanitizeFilename(filename, 'export.txt');
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = safeName;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  setTimeout(() => URL.revokeObjectURL(url), 500);
}

export interface QcAlarm {
  code: string;
  severity: 'PASS' | 'WARN' | 'FAIL';
  metric: string;
  threshold: string;
  message: string;
}

export interface SprFitResult {
  assay_type: string;
  model: string;
  sample_id: string;
  response_unit: string;
  blank_subtracted: boolean;
  association_start_s: number;
  dissociation_start_s: number;
  dissociation_window_s: number;
  n_curves: number;
  n_points: number;
  dof: number;
  source_format?: string;
  parameters: {
    k_on_m_inv_s_inv: number;
    k_on_ci95: [number | null, number | null];
    k_off_s_inv: number;
    k_off_ci95: [number | null, number | null];
    kd_m: number;
    kd_nm: number;
    kd_nm_ci95: [number | null, number | null];
    rmax: number;
    rmax_ci95: [number | null, number | null];
    k_off_identifiable: boolean;
    k_off_upper_bound_s_inv: number | null;
    kd_nm_upper_bound: number | null;
    covariance_available: boolean;
  };
  goodness_of_fit: {
    r_squared: number;
    chi_squared: number;
    reduced_chi_squared: number;
    rmsd: number;
    rel_rmsd_pct_rmax: number;
  };
  diagnostics: {
    observed_dissociation_decay_pct: number;
    model_dissociation_decay_pct: number;
    local_rmax: {
      spread_ratio: number;
      valid_count: number;
      per_curve: Array<{ concentration_nm: number; local_rmax: number | null; included_in_spread: boolean }>;
    };
    max_lag1_residual_autocorr: number;
  };
  qc_status: 'PASS' | 'WARN' | 'FAIL';
  qc_alarms: QcAlarm[];
  curves: Array<{
    concentration_nm: number;
    time_s: number[];
    response: number[];
    fitted: number[];
    residuals: number[];
    rmsd: number;
    dissociation_decay_pct: number | null;
  }>;
}

export interface ThermalSampleResult {
  sample_id: string;
  tm_c: number;
  tm_ci95_c: [number | null, number | null];
  tm_deriv_c: number;
  t_onset_c: number;
  t_onset_ci95_c: [number | null, number | null];
  delta_tm_c: number;
  cooperativity_k_c: number;
  delta_ratio: number;
  transition_snr: number;
  secondary_tm_peaks_c: number[];
  goodness_of_fit: { r_squared: number; reduced_chi_squared: number; rmsd: number; n_points: number; dof: number };
  qc_status: 'PASS' | 'WARN' | 'FAIL';
  qc_alarms: QcAlarm[];
  trace: {
    temperature_c: number[];
    ratio: number[];
    smoothed: number[];
    fitted: number[];
    first_derivative: number[];
    residuals: number[];
  };
}

export interface ThermalBatchResult {
  assay_type: string;
  reference_sample_id: string;
  reference_tm_c: number;
  n_samples: number;
  qc_summary: Record<'PASS' | 'WARN' | 'FAIL', number>;
  samples: ThermalSampleResult[];
}

export interface DoseResponseSampleResult {
  sample_id: string;
  well: string | null;
  mode: 'inhibition' | 'activation';
  metric_name: 'IC50' | 'EC50';
  xc50_nm: number;
  xc50_ci95_nm: [number | null, number | null];
  log10_xc50_nm: number;
  pxc50: number;
  hill_slope: number;
  hill_slope_magnitude: number;
  hill_ci95: [number | null, number | null];
  bottom: number;
  top: number;
  span: number;
  goodness_of_fit: { r_squared: number; reduced_chi_squared: number; rmsd: number; n_points: number; dof: number };
  statistics: { f_statistic: number; p_value: number; q_value_bh: number; fdr_pass: boolean };
  replicates: Array<{ concentration_nm: number; log10_conc_nm: number; mean: number; sd: number; n: number }>;
  points: { concentration_nm: number[]; log10_conc_nm: number[]; response: number[]; fitted: number[]; residuals: number[] };
  curve_grid: { log10_conc_nm: number[]; concentration_nm: number[]; fitted: number[] };
  qc_status: 'PASS' | 'WARN' | 'FAIL';
  qc_alarms: QcAlarm[];
}

export interface DoseResponseBatchResult {
  assay_type: string;
  fdr_alpha: number;
  response_label: string;
  n_samples: number;
  fdr_significant_count: number;
  qc_summary: Record<'PASS' | 'WARN' | 'FAIL', number>;
  samples: DoseResponseSampleResult[];
}

export interface SecSampleResult {
  sample_id: string;
  x_unit: string;
  y_unit: string;
  summary: {
    hmw_pct: number;
    monomer_pct: number;
    lmw_pct: number;
    total_area: number;
    monomer_retention_x: number;
    monomer_fwhm: number;
    monomer_tailing_factor: number;
    monomer_theoretical_plates: number;
    n_peaks: number;
    baseline_drift: number;
  };
  peaks: Array<{
    species: 'HMW' | 'Monomer' | 'LMW';
    retention_x: number;
    start_x: number;
    end_x: number;
    start_idx: number;
    end_idx: number;
    height: number;
    area: number;
    area_pct: number;
    fwhm: number;
    usp_tailing_factor: number;
  }>;
  qc_status: 'PASS' | 'WARN' | 'FAIL';
  qc_alarms: QcAlarm[];
  trace: { x: number[]; raw_signal: number[]; baseline: number[]; corrected_signal: number[] };
}

export interface SecBatchResult {
  assay_type: string;
  n_samples: number;
  qc_summary: Record<'PASS' | 'WARN' | 'FAIL', number>;
  samples: SecSampleResult[];
}

export interface BridgePackageResult {
  overlay: {
    schema: string;
    assaylink_version: string;
    plate_name: string;
    plate_format: number;
    target_structure: string | null;
    construct_count: number;
    qc_counts: Record<'PASS' | 'WARN' | 'FAIL' | 'UNMEASURED', number>;
    calibration: {
      metric: string;
      metric_label: string;
      n_paired: number;
      pearson_r: number | null;
      spearman_rho: number | null;
      rmse: number | null;
      mae: number | null;
      pairs: Array<{ construct_id: string; well: string | null; predicted: number; measured: number; qc_status: string }>;
    };
    residue_overlays: Array<{
      chain: string;
      residue_seq: number;
      mutation: string;
      construct_id: string;
      delta_pkd: number | null;
      delta_tm_c: number | null;
      monomer_pct: number | null;
      qc_status: string;
    }>;
    constructs: Array<{
      construct_id: string;
      well: string | null;
      overall_qc: 'PASS' | 'WARN' | 'FAIL' | 'UNMEASURED';
      kd_nm: number | null;
      kd_nm_upper_bound: number | null;
      k_off_identifiable: boolean;
      tm_c: number | null;
      delta_tm_c: number | null;
      xc50_nm: number | null;
      xc50_metric: string | null;
      fdr_q_value: number | null;
      fdr_pass: boolean | null;
      monomer_pct: number | null;
      hmw_pct: number | null;
      predicted_kd_nm: number | null;
      predicted_tm_c: number | null;
      mutations: string[];
      qc_alarms: string[];
    }>;
  };
  calibration_svg: string;
  summary_csv: string;
  methods_txt: string;
}

export const assaylinkApi = {
  getCatalog: () => apiJson<any>('/api/catalog'),
  resetSession: () => apiJson<{ ok: boolean }>('/api/session/reset', { method: 'POST' }),
  getSample: async (name: string): Promise<string> => {
    const resp = await fetch(`/api/sample/${encodeURIComponent(name)}`, { headers: authHeaders() });
    if (!resp.ok) throw new Error(await resp.text());
    return await resp.text();
  },
  fitSpr: (body: {
    text: string;
    filename?: string;
    sample_id?: string;
    association_start_s?: number;
    dissociation_start_s?: number;
    response_unit?: string;
    rmax_overload_threshold?: number;
    theoretical_rmax?: number;
    is_demo?: boolean;
  }) => apiJson<SprFitResult>('/api/spr/fit', { method: 'POST', body: JSON.stringify(body) }),
  fitThermal: (body: { text: string; filename?: string; reference_sample_id?: string; onset_fraction?: number; is_demo?: boolean }) =>
    apiJson<ThermalBatchResult>('/api/thermal/fit', { method: 'POST', body: JSON.stringify(body) }),
  fitDoseResponse: (body: { text: string; filename?: string; mode?: 'auto' | 'inhibition' | 'activation'; fdr_alpha?: number; is_demo?: boolean }) =>
    apiJson<DoseResponseBatchResult>('/api/dose-response/fit', { method: 'POST', body: JSON.stringify(body) }),
  fitSec: (body: { text: string; filename?: string; monomer_target_x?: number; void_volume_x?: number; salt_cutoff_x?: number; is_demo?: boolean }) =>
    apiJson<SecBatchResult>('/api/sec/fit', { method: 'POST', body: JSON.stringify(body) }),
  uploadFile: async (modality: 'spr' | 'thermal' | 'dose_response' | 'sec' | 'plate_map', file: File): Promise<any> => {
    const fd = new FormData();
    fd.append('modality', modality);
    fd.append('file', file);
    const resp = await fetch('/api/upload', { method: 'POST', headers: authHeaders(), body: fd });
    if (!resp.ok) {
      const txt = await resp.text();
      let msg = txt;
      try {
        msg = JSON.parse(txt).detail || txt;
      } catch {
        /* ignore */
      }
      throw new Error(msg || `HTTP ${resp.status}`);
    }
    return await resp.json();
  },
  importPlateMap: (payload: string | Record<string, unknown>, is_demo = false) =>
    apiJson<any>('/api/bridge/plate-map', { method: 'POST', body: JSON.stringify({ payload, is_demo }) }),
  buildBridgePackage: (calibration_metric: 'auto' | 'kd' | 'xc50' | 'tm' = 'auto') =>
    apiJson<BridgePackageResult>('/api/bridge/package', {
      method: 'POST',
      body: JSON.stringify({ calibration_metric }),
    }),
  exportSvg: (body: { modality: 'spr' | 'thermal' | 'dose_response' | 'sec' | 'calibration'; sample_id?: string; title?: string }) =>
    apiJson<{ svg: string }>('/api/export/svg', { method: 'POST', body: JSON.stringify(body) }),
};
