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

export interface SprModelSummary {
  model_id: string;
  display_name: string;
  n_params: number;
  dof: number;
  aic: number;
  aicc: number;
  bic: number;
  delta_aicc: number;
  akaike_weight: number;
  r_squared: number;
  reduced_chi_squared: number;
  rmsd: number;
  residual_reduction_pct: number;
  parameters: Record<string, any>;
}

export interface SprFitResult {
  assay_type: string;
  model: string;
  selected_model: 'langmuir_1to1' | 'mass_transport_limited' | 'two_state_conformational';
  recommended_model: 'langmuir_1to1' | 'mass_transport_limited' | 'two_state_conformational';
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
  synthetic_demo?: boolean;
  session_generation?: number;
  demo_cleared?: boolean;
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
    k_off_status?: 'resolved' | 'below_limit' | 'drift' | 'no_convergence' | 'unreported';
    kd_method?: 'kinetic' | 'steady_state' | 'equilibrium' | 'unreported';
    censor_reason?: string | null;
    k_off_eff_upper_bound_s_inv?: number | null;
    k_off_upper_bound_s_inv: number | null;
    kd_nm_upper_bound: number | null;
    covariance_available: boolean;
    k_t_unit_m_inv_s_inv?: number;
    damkohler_number?: number;
    k_a2_s_inv?: number;
    k_d2_s_inv?: number;
    ab_star_equilibrium_fraction?: number;
  };
  goodness_of_fit: {
    r_squared: number;
    chi_squared: number;
    reduced_chi_squared: number;
    rmsd: number;
    rel_rmsd_pct_rmax: number;
    aicc?: number;
    bic?: number;
  };
  model_comparison?: {
    criterion: string;
    recommended_model: string;
    selected_model: string;
    recommendation_reason: string;
    models: Record<string, SprModelSummary>;
  };
  diagnostics: {
    observed_dissociation_decay_pct: number;
    top_curve_dissociation_decay_pct?: number;
    model_dissociation_decay_pct: number;
    local_rmax: {
      spread_ratio: number | null;
      evaluated?: boolean;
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
  selected_model: 'single_two_state' | 'dual_domain_two_state';
  tm_c: number;
  tm_ci95_c: [number | null, number | null];
  tm2_c: number | null;
  tm2_ci95_c: [number | null, number | null] | null;
  tm_deriv_c: number;
  t_onset_c: number;
  t_onset_basis?: string;
  t_onset_ci95_c: [number | null, number | null];
  t_agg_c: number | null;
  colloidal_stability_margin_c: number | null;
  max_scattering_rise: number | null;
  delta_tm_c: number;
  cooperativity_k_c: number;
  delta_ratio: number;
  transition_snr: number;
  secondary_tm_peaks_c: number[];
  model_comparison?: {
    selected_model: string;
    aicc_single: number;
    bic_single: number;
    aicc_dual: number | null;
    bic_dual: number | null;
    delta_aicc_single_minus_dual: number | null;
    rmsd_reduction_pct: number;
  };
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
    scattering?: number[] | null;
    scattering_delta?: number[] | null;
  };
}

export interface ThermalBatchResult {
  assay_type: string;
  reference_sample_id: string;
  reference_tm_c: number;
  n_samples: number;
  synthetic_demo?: boolean;
  session_generation?: number;
  demo_cleared?: boolean;
  qc_summary: Record<'PASS' | 'WARN' | 'FAIL', number>;
  samples: ThermalSampleResult[];
}

export interface DoseResponseSampleResult {
  sample_id: string;
  well: string | null;
  mode: 'inhibition' | 'activation';
  metric_name: 'IC50' | 'EC50';
  xc50_nm: number | null;
  xc50_ci95_nm: [number | null, number | null];
  xc50_identifiable?: boolean;
  xc50_nm_lower_bound?: number | null;
  xc50_nm_upper_bound?: number | null;
  log10_xc50_nm: number;
  pxc50: number | null;
  hill_slope: number;
  hill_slope_magnitude: number;
  hill_ci95: [number | null, number | null];
  bottom: number;
  top: number;
  span: number;
  goodness_of_fit: { r_squared: number; reduced_chi_squared: number; rmsd: number; n_points: number; dof: number };
  censoring?: {
    n_censored: number;
    n_right_censored: number;
    n_left_censored: number;
    asymptote_unidentifiable: boolean;
    xc50_identifiable: boolean;
    xc50_nm_lower_bound: number | null;
    xc50_nm_upper_bound: number | null;
    censor_reason: string | null;
  };
  hook_effect?: {
    detected: boolean;
    rebound_pct: number;
    peak_conc_nm: number | null;
    affected_high_concs_nm: number[];
    hook_trimmed_xc50_nm: number | null;
  };
  statistics: {
    f_statistic: number;
    p_value: number;
    q_value_bh: number;
    fdr_pass: boolean;
    fdr_evaluable?: boolean;
    lack_of_fit_evaluated?: boolean;
    lack_of_fit_f?: number | null;
    lack_of_fit_p?: number | null;
    lack_of_fit_significant?: boolean;
  };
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
  synthetic_demo?: boolean;
  session_generation?: number;
  demo_cleared?: boolean;
  qc_summary: Record<'PASS' | 'WARN' | 'FAIL', number>;
  samples: DoseResponseSampleResult[];
}

export interface SecComponentTrace {
  species: 'HMW' | 'Monomer' | 'LMW';
  label: string;
  retention_x: number;
  area_pct: number;
  mu: number;
  sigma: number;
  tau: number;
  is_shoulder: boolean;
  y_fit: number[];
}

export interface SecSampleResult {
  sample_id: string;
  x_unit: string;
  y_unit: string;
  baseline_mode?: 'asls' | 'linear';
  integration_method?: 'emg_deconvolution' | 'gaussian_deconvolution' | 'perpendicular_drop';
  summary: {
    hmw_pct: number;
    monomer_pct: number;
    lmw_pct: number;
    total_area: number;
    monomer_retention_x: number;
    monomer_fwhm: number;
    monomer_tailing_factor: number;
    monomer_theoretical_plates: number;
    min_adjacent_resolution?: number | null;
    monomer_adjacent_resolution?: number | null;
    n_peaks: number;
    shoulders_resolved?: number;
    baseline_drift: number;
  };
  deconvolution?: {
    method: string;
    r_squared: number | null;
    rmsd: number | null;
    reduced_chi_squared: number | null;
    aicc: number | null;
    bic: number | null;
    n_components: number;
    shoulders_resolved: number;
    perpendicular_monomer_pct: number;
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
    theoretical_plates?: number;
    resolution_to_prev?: number | null;
    is_shoulder?: boolean;
  }>;
  qc_status: 'PASS' | 'WARN' | 'FAIL';
  qc_alarms: QcAlarm[];
  trace: {
    x: number[];
    raw_signal: number[];
    baseline: number[];
    corrected_signal: number[];
    fitted_signal?: number[];
    residuals?: number[];
    components?: SecComponentTrace[];
  };
}

export interface DossierResult {
  molecule_id: string;
  overall_qc: 'PASS' | 'WARN' | 'FAIL';
  filename_stem: string;
  html: string;
  audit_json: Record<string, unknown>;
}

export interface SecBatchResult {
  assay_type: string;
  n_samples: number;
  synthetic_demo?: boolean;
  session_generation?: number;
  demo_cleared?: boolean;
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
      pairs: Array<{ construct_id: string; plate?: string | null; well: string | null; predicted: number; measured: number; qc_status: string }>;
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
      plate?: string | null;
      well: string | null;
      overall_qc: 'PASS' | 'WARN' | 'FAIL' | 'UNMEASURED';
      kd_nm: number | null;
      kd_nm_upper_bound: number | null;
      kd_nm_replicates?: number[] | null;
      kd_nm_range?: [number, number] | null;
      replicate_n?: number | null;
      k_off_identifiable: boolean;
      k_off_status?: 'resolved' | 'below_limit' | 'drift' | 'no_convergence' | 'unreported';
      kd_method?: 'kinetic' | 'steady_state' | 'equilibrium' | 'unreported';
      kd_by_method?: Record<string, Record<string, unknown>> | null;
      censor_reason?: string | null;
      spr_recommended_model?: string | null;
      spr_damkohler_number?: number | null;
      tm_c: number | null;
      tm2_c?: number | null;
      t_agg_c?: number | null;
      delta_tm_c: number | null;
      xc50_nm: number | null;
      xc50_metric: string | null;
      fdr_q_value: number | null;
      fdr_pass: boolean | null;
      lack_of_fit_p?: number | null;
      hook_effect_detected?: boolean | null;
      monomer_pct: number | null;
      hmw_pct: number | null;
      predicted_kd_nm: number | null;
      predicted_tm_c: number | null;
      mutations: string[];
      qc_alarms: string[];
    }>;
  };
  triage_sidecar?: Record<string, unknown>;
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
    model_selection?: 'auto' | '1to1' | 'mtl' | 'two_state';
    is_demo?: boolean;
  }) => apiJson<SprFitResult>('/api/spr/fit', { method: 'POST', body: JSON.stringify(body) }),
  fitThermal: (body: {
    text: string;
    filename?: string;
    reference_sample_id?: string;
    onset_fraction?: number;
    model_selection?: 'auto' | 'single' | 'dual';
    is_demo?: boolean;
  }) => apiJson<ThermalBatchResult>('/api/thermal/fit', { method: 'POST', body: JSON.stringify(body) }),
  fitDoseResponse: (body: { text: string; filename?: string; mode?: 'auto' | 'inhibition' | 'activation'; fdr_alpha?: number; is_demo?: boolean }) =>
    apiJson<DoseResponseBatchResult>('/api/dose-response/fit', { method: 'POST', body: JSON.stringify(body) }),
  fitSec: (body: {
    text: string;
    filename?: string;
    monomer_target_x?: number;
    void_volume_x?: number;
    salt_cutoff_x?: number;
    baseline_mode?: 'asls' | 'linear';
    deconvolution_mode?: 'auto' | 'emg' | 'gaussian' | 'perpendicular';
    is_demo?: boolean;
  }) => apiJson<SecBatchResult>('/api/sec/fit', { method: 'POST', body: JSON.stringify(body) }),
  refitSpr: (body: { model_selection: 'auto' | '1to1' | 'mtl' | 'two_state'; sample_id?: string }) =>
    apiJson<SprFitResult>('/api/spr/refit', { method: 'POST', body: JSON.stringify(body) }),
  refitThermal: (body: { model_selection: 'auto' | 'single' | 'dual' }) =>
    apiJson<ThermalBatchResult>('/api/thermal/refit', { method: 'POST', body: JSON.stringify(body) }),
  refitDoseResponse: (body: { mode: 'auto' | 'inhibition' | 'activation'; fdr_alpha?: number }) =>
    apiJson<DoseResponseBatchResult>('/api/dose-response/refit', { method: 'POST', body: JSON.stringify(body) }),
  refitSec: (
    body: {
      baseline_mode?: 'asls' | 'linear';
      deconvolution_mode?: 'auto' | 'emg' | 'gaussian' | 'perpendicular';
      monomer_target_x?: number;
      void_volume_x?: number;
      salt_cutoff_x?: number;
      clear_monomer_target?: boolean;
      clear_void_volume?: boolean;
      clear_salt_cutoff?: boolean;
    },
    signal?: AbortSignal,
  ) => apiJson<SecBatchResult>('/api/sec/refit', { method: 'POST', body: JSON.stringify(body), signal }),
  buildDossier: (body?: { sample_id?: string; title?: string }, signal?: AbortSignal) =>
    apiJson<DossierResult>('/api/dossier/build', { method: 'POST', body: JSON.stringify(body ?? {}), signal }),
  uploadFile: async (
    modality: 'spr' | 'thermal' | 'dose_response' | 'sec' | 'plate_map',
    file: File,
    opts?: {
      model_selection?: string;
      mode?: 'auto' | 'inhibition' | 'activation';
      baseline_mode?: 'asls' | 'linear';
      deconvolution_mode?: 'auto' | 'emg' | 'gaussian' | 'perpendicular';
      monomer_target_x?: number;
      void_volume_x?: number;
      salt_cutoff_x?: number;
      signal?: AbortSignal;
    },
  ): Promise<any> => {
    const fd = new FormData();
    fd.append('modality', modality);
    if (opts?.model_selection) fd.append('model_selection', opts.model_selection);
    if (opts?.mode) fd.append('mode', opts.mode);
    if (opts?.baseline_mode) fd.append('baseline_mode', opts.baseline_mode);
    if (opts?.deconvolution_mode) fd.append('deconvolution_mode', opts.deconvolution_mode);
    if (opts?.monomer_target_x !== undefined) fd.append('monomer_target_x', String(opts.monomer_target_x));
    if (opts?.void_volume_x !== undefined) fd.append('void_volume_x', String(opts.void_volume_x));
    if (opts?.salt_cutoff_x !== undefined) fd.append('salt_cutoff_x', String(opts.salt_cutoff_x));
    fd.append('file', file);
    const resp = await fetch('/api/upload', { method: 'POST', headers: authHeaders(), body: fd, signal: opts?.signal });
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
  buildBridgePackage: (calibration_metric: 'auto' | 'kd' | 'xc50' | 'tm' = 'auto', signal?: AbortSignal) =>
    apiJson<BridgePackageResult>('/api/bridge/package', {
      method: 'POST',
      body: JSON.stringify({ calibration_metric }),
      signal,
    }),
  exportSvg: (body: { modality: 'spr' | 'thermal' | 'dose_response' | 'sec' | 'calibration'; sample_id?: string; title?: string }) =>
    apiJson<{ svg: string }>('/api/export/svg', { method: 'POST', body: JSON.stringify(body) }),
};
