import { useCallback, useEffect, useRef, useState } from 'react';
import { Activity, BarChart3, Flame, FlaskConical, GitMerge, Globe, Moon, RotateCcw, ShieldCheck, Sun } from 'lucide-react';
import {
  assaylinkApi,
  BridgePackageResult,
  DoseResponseBatchResult,
  SecBatchResult,
  SprFitResult,
  ThermalBatchResult,
} from '../api/client';
import { SprKineticsPanel } from './SprKineticsPanel';
import { ThermalDsfPanel } from './ThermalDsfPanel';
import { DoseResponsePanel } from './DoseResponsePanel';
import { SecPurityPanel } from './SecPurityPanel';
import { BridgeHandoffPanel } from './BridgeHandoffPanel';

type Tab = 'spr' | 'thermal' | 'elisa' | 'sec' | 'bridge';

export function AssayLinkApp() {
  const [lang, setLang] = useState<'zh' | 'en'>('zh');
  const [dark, setDark] = useState(false);
  const [tab, setTab] = useState<Tab>('spr');
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const [sprData, setSprData] = useState<SprFitResult | null>(null);
  const [thermalData, setThermalData] = useState<ThermalBatchResult | null>(null);
  const [elisaData, setElisaData] = useState<DoseResponseBatchResult | null>(null);
  const [secData, setSecData] = useState<SecBatchResult | null>(null);
  const [bridgePkg, setBridgePkg] = useState<BridgePackageResult | null>(null);
  const [calMetric, setCalMetric] = useState<'auto' | 'kd' | 'xc50' | 'tm'>('xc50');
  const [sessionEpoch, setSessionEpoch] = useState(0);

  const initializedRef = useRef(false);
  const sessionEpochRef = useRef(0);
  const bridgeReqRef = useRef(0);
  const bridgeAbortRef = useRef<AbortController | null>(null);

  const bumpEpoch = useCallback(() => {
    sessionEpochRef.current += 1;
    setSessionEpoch(sessionEpochRef.current);
    bridgeAbortRef.current?.abort();
    bridgeAbortRef.current = null;
    bridgeReqRef.current += 1;
    return sessionEpochRef.current;
  }, []);

  const refreshBridge = useCallback(async (metric: 'auto' | 'kd' | 'xc50' | 'tm' = 'auto') => {
    const startEpoch = sessionEpochRef.current;
    const reqId = ++bridgeReqRef.current;
    bridgeAbortRef.current?.abort();
    const ctrl = new AbortController();
    bridgeAbortRef.current = ctrl;
    try {
      const pkg = await assaylinkApi.buildBridgePackage(metric, ctrl.signal);
      if (reqId !== bridgeReqRef.current || startEpoch !== sessionEpochRef.current) return;
      setCalMetric(metric);
      setBridgePkg(pkg);
      setErrorMsg(null);
    } catch (e) {
      if (ctrl.signal.aborted || reqId !== bridgeReqRef.current || startEpoch !== sessionEpochRef.current) return;
      setErrorMsg(e instanceof Error ? e.message : String(e));
    }
  }, []);

  const handleResetSession = useCallback(async () => {
    setErrorMsg(null);
    bumpEpoch();
    try {
      await assaylinkApi.resetSession();
      setSprData(null);
      setThermalData(null);
      setElisaData(null);
      setSecData(null);
      setBridgePkg(null);
    } catch (e) {
      setErrorMsg(e instanceof Error ? e.message : String(e));
    }
  }, [bumpEpoch]);

  const runFullDemoPipeline = useCallback(async () => {
    setErrorMsg(null);
    try {
      await assaylinkApi.resetSession();
      const [sprTxt, trapTxt, dsfTxt, elisaTxt, secTxt, plateTxt] = await Promise.all([
        assaylinkApi.getSample('sample_spr_binder_good.csv'),
        assaylinkApi.getSample('sample_spr_flat_dissociation_trap.csv'),
        assaylinkApi.getSample('sample_nanodsf_variants.csv'),
        assaylinkApi.getSample('sample_elisa_4pl_plate.csv'),
        assaylinkApi.getSample('sample_sec_monomer_batch.csv'),
        assaylinkApi.getSample('sample_seqclone_plate_map.json'),
      ]);
      await assaylinkApi.importPlateMap(plateTxt, true);
      await assaylinkApi.fitSpr({ text: trapTxt, filename: 'sample_spr_flat_dissociation_trap.csv', is_demo: true });
      const [sprRes, dsfRes, elisaRes, secRes] = await Promise.all([
        assaylinkApi.fitSpr({ text: sprTxt, filename: 'sample_spr_binder_good.csv', is_demo: true }),
        assaylinkApi.fitThermal({ text: dsfTxt, filename: 'sample_nanodsf_variants.csv', is_demo: true }),
        assaylinkApi.fitDoseResponse({ text: elisaTxt, filename: 'sample_elisa_4pl_plate.csv', is_demo: true }),
        assaylinkApi.fitSec({ text: secTxt, filename: 'sample_sec_monomer_batch.csv', void_volume_x: 8.3, is_demo: true }),
      ]);
      setSprData(sprRes);
      setThermalData(dsfRes);
      setElisaData(elisaRes);
      setSecData(secRes);
      setCalMetric('xc50');
      const pkg = await assaylinkApi.buildBridgePackage('xc50');
      setBridgePkg(pkg);
    } catch (e) {
      setErrorMsg(e instanceof Error ? e.message : String(e));
    }
  }, []);

  useEffect(() => {
    if (initializedRef.current) return;
    initializedRef.current = true;
    void runFullDemoPipeline();
  }, [runFullDemoPipeline]);

  useEffect(() => {
    document.documentElement.classList.toggle('dark', dark);
  }, [dark]);

  useEffect(() => {
    document.documentElement.lang = lang === 'zh' ? 'zh-CN' : 'en';
  }, [lang]);

  const navItems: Array<[Tab, typeof FlaskConical, string]> = [
    ['spr', FlaskConical, lang === 'zh' ? 'SPR / BLI 动力学' : 'SPR / BLI Kinetics'],
    ['thermal', Flame, lang === 'zh' ? 'nanoDSF 热稳定' : 'nanoDSF Thermal'],
    ['elisa', Activity, lang === 'zh' ? 'ELISA 4PL + FDR' : 'ELISA 4PL + FDR'],
    ['sec', BarChart3, lang === 'zh' ? 'SEC 纯度积分' : 'SEC Purity'],
    ['bridge', GitMerge, lang === 'zh' ? '干湿回写 FigMOL' : 'Dry-Wet Bridge'],
  ];

  return (
    <div className="min-h-screen flex flex-col bg-[#F8FAFC] dark:bg-[#0B1120] text-slate-900 dark:text-slate-100 transition-colors">
      <header className="h-14 bg-white/95 dark:bg-slate-900/95 backdrop-blur border-b border-slate-200 dark:border-slate-800 px-4 flex items-center justify-between sticky top-0 z-30">
        <div className="flex items-center gap-3">
          <div className="flex items-center gap-2">
            <div className="w-7 h-7 rounded-lg bg-teal-700 dark:bg-teal-500 text-white dark:text-slate-950 flex items-center justify-center font-black text-xs tracking-tight">
              AL
            </div>
            <span className="font-bold text-sm tracking-tight">AssayLink</span>
            <span className="hidden md:inline px-1.5 py-0.5 rounded-md bg-emerald-50 dark:bg-emerald-950/60 text-emerald-700 dark:text-emerald-300 border border-emerald-200 dark:border-emerald-800 text-[10px] font-semibold">
              MIT · Zero GPL · 127.0.0.1
            </span>
          </div>

          <nav className="flex items-center gap-1 ml-1 overflow-x-auto">
            {navItems.map(([k, Icon, label]) => (
              <button
                key={k}
                data-testid={`nav-${k}`}
                onClick={() => setTab(k)}
                className={`px-2.5 py-1.5 rounded-xl text-xs font-semibold flex items-center gap-1.5 transition whitespace-nowrap cursor-pointer ${
                  tab === k
                    ? 'bg-slate-900 text-white dark:bg-slate-100 dark:text-slate-950 shadow-xs'
                    : 'text-slate-600 dark:text-slate-300 hover:bg-slate-100 dark:hover:bg-slate-800'
                }`}
              >
                <Icon className="w-3.5 h-3.5" />
                {label}
              </button>
            ))}
          </nav>
        </div>

        <div className="flex items-center gap-1.5">
          <span className="hidden lg:inline-flex items-center gap-1 text-[11px] text-slate-500 dark:text-slate-400 mr-1">
            <ShieldCheck className="w-3.5 h-3.5 text-emerald-600 dark:text-emerald-400" />
            {lang === 'zh' ? 'SciPy/lmfit 纯本地零泄密' : 'Local-First Sandbox'}
          </span>
          <button
            data-testid="reset-session"
            onClick={() => void handleResetSession()}
            aria-label={lang === 'zh' ? '清空当前会话数据' : 'Clear session data'}
            title={lang === 'zh' ? '清空当前会话数据 (避免演示数据与真实数据混淆)' : 'Clear session data'}
            className="px-2 py-1 rounded-xl text-xs font-semibold text-slate-600 dark:text-slate-300 hover:bg-slate-100 dark:hover:bg-slate-800 flex items-center gap-1 cursor-pointer"
          >
            <RotateCcw className="w-3.5 h-3.5" />
            <span className="hidden sm:inline">{lang === 'zh' ? '清空' : 'Reset'}</span>
          </button>
          <button
            data-testid="toggle-theme"
            onClick={() => setDark((d) => !d)}
            aria-label={dark ? 'Switch to Porcelain Light mode' : 'Switch to Obsidian Dark mode'}
            title={dark ? 'Switch to Porcelain Light' : 'Switch to Obsidian Dark'}
            className="p-1.5 rounded-xl text-slate-600 dark:text-slate-300 hover:bg-slate-100 dark:hover:bg-slate-800 transition cursor-pointer"
          >
            {dark ? <Sun className="w-4 h-4 text-amber-400" /> : <Moon className="w-4 h-4" />}
          </button>
          <button
            onClick={() => setLang((l) => (l === 'zh' ? 'en' : 'zh'))}
            aria-label="Toggle language"
            className="px-2 py-1 rounded-xl text-xs font-semibold text-slate-600 dark:text-slate-300 hover:bg-slate-100 dark:hover:bg-slate-800 flex items-center gap-1 cursor-pointer"
          >
            <Globe className="w-3.5 h-3.5" />
            {lang === 'zh' ? 'EN' : '中文'}
          </button>
        </div>
      </header>

      <main className="flex-1 max-w-7xl w-full mx-auto p-4">
        {errorMsg && (
          <div role="alert" aria-live="assertive" className="mb-4 px-4 py-2.5 rounded-xl bg-rose-50 dark:bg-rose-950/50 border border-rose-200 dark:border-rose-800 text-xs text-rose-700 dark:text-rose-300 flex items-center justify-between gap-2">
            <span>{errorMsg}</span>
            <button onClick={() => setErrorMsg(null)} aria-label="Dismiss error" className="font-bold hover:underline cursor-pointer">
              ×
            </button>
          </div>
        )}

        {tab === 'spr' && (
          <SprKineticsPanel
            lang={lang}
            sprData={sprData}
            onSprLoaded={(r) => {
              if (r.demo_cleared) {
                setThermalData(null);
                setElisaData(null);
                setSecData(null);
                setBridgePkg(null);
              }
              setSprData(r);
              void refreshBridge('auto');
            }}
            onError={setErrorMsg}
          />
        )}
        {tab === 'thermal' && (
          <ThermalDsfPanel
            lang={lang}
            thermalData={thermalData}
            onThermalLoaded={(r) => {
              if (r.demo_cleared) {
                setSprData(null);
                setElisaData(null);
                setSecData(null);
                setBridgePkg(null);
              }
              setThermalData(r);
              void refreshBridge('tm');
            }}
            onError={setErrorMsg}
          />
        )}
        {tab === 'elisa' && (
          <DoseResponsePanel
            lang={lang}
            elisaData={elisaData}
            onElisaLoaded={(r) => {
              if (r.demo_cleared) {
                setSprData(null);
                setThermalData(null);
                setSecData(null);
                setBridgePkg(null);
              }
              setElisaData(r);
              void refreshBridge('xc50');
            }}
            onError={setErrorMsg}
          />
        )}
        {tab === 'sec' && (
          <SecPurityPanel
            lang={lang}
            secData={secData}
            sessionEpoch={sessionEpoch}
            onSecLoaded={(r) => {
              if (r.demo_cleared) {
                bumpEpoch();
                setSprData(null);
                setThermalData(null);
                setElisaData(null);
                setBridgePkg(null);
              }
              setSecData(r);
              void refreshBridge('auto');
            }}
            onError={setErrorMsg}
          />
        )}
        {tab === 'bridge' && (
          <BridgeHandoffPanel
            lang={lang}
            bridgePkg={bridgePkg}
            calMetric={calMetric}
            onRunFullDemo={runFullDemoPipeline}
            onRefreshBridge={refreshBridge}
            onPlateMapUploaded={(res) => {
              if (res.demo_cleared) {
                setSprData(null);
                setThermalData(null);
                setElisaData(null);
                setSecData(null);
              }
            }}
            onError={setErrorMsg}
          />
        )}
      </main>
    </div>
  );
}
